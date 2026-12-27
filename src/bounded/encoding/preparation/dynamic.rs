//! Postorder map preparation with flat storage and no recursive
//! continuations: each unordered map's keys and values compacted over
//! their gaps, the map ordered by its encoded keys (or, drawn in canonical
//! order, checked), permuted in place, and completed.
use super::Preparation;
use crate::bounded::boundary::{Bound, Predicate, boundary, side};
use crate::bounded::decode::comparison::compare_step;
use crate::bounded::decode::construction::reclamation::Cleanup;
use crate::bounded::decode::construction::stable::QUANTUM;
use crate::bounded::decode::initialization::in_place;
use crate::bounded::decode::storage::{HeldPosition, Spare, Storage};
use crate::bounded::encoding::frame::{EntryPhase, Frame, MapState};
use crate::bounded::encoding::maps::OrderPosition;
use crate::bounded::encoding::maps::order::{Entry, Order};
use crate::bounded::encoding::permutation::{self, PermutationPosition};
use crate::bounded::encoding::shape::Measurement;
use crate::bounded::encoding::units::PreparationPlace;
use crate::bounded::{
    Allocator, BoundedError, BoundedResult, Capped, CustodySink, Origin, PermitsObserved, Unit, at,
    observed_all, widen,
};
use core::cmp::Ordering;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum DynamicPhase {
    #[default]
    Order,
    /// Entries a cursor yielded in canonical order: each key compared with
    /// the one before it, in place of sorting.
    Verify,
    CheckOrder,
    Assemble,
    Clear,
    Complete,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct DynamicPosition {
    /// Descriptor, merge-scratch and permutation-bitmap custody, including
    /// retained growth admissions and relocation stages, each as the
    /// preparation's cleanup reads it ([`HeldPosition`]).
    pub entry_storage: HeldPosition,
    pub merge_storage: HeldPosition,
    pub bitmap_storage: HeldPosition,
    pub merge_middle: usize,
    pub merge_end: usize,
    pub merge_forward: bool,
    pub permutation_saved: u8,
    /// None distinguishes an absent compaction from one starting at zero.
    pub compact_end: Option<usize>,
    pub entries: usize,
    pub phase: DynamicPhase,
    pub entry: usize,
    pub byte: usize,
    pub scratch: usize,
    pub compact_source: usize,
    pub compact_destination: usize,
    pub compact_gap: usize,
    pub ordering: OrderPosition,
    pub permutation: PermutationPosition,
}

/// A key's or value's compaction over its gaps: the next byte read, the
/// next byte written, the next gap, and the payload's end.
struct Compact {
    source: usize,
    destination: usize,
    gap: usize,
    end: usize,
}

/// Opening or closing one key's or value's compaction: one value and its
/// record's bytes.
pub(in crate::bounded::encoding) const COMPACT: Unit<PreparationPlace> =
    Unit::of::<Compact>(PreparationPlace::Compaction);

/// Removing one header gap from a compacted payload: its gap record read.
pub(in crate::bounded::encoding) const GAP: Unit<PreparationPlace> =
    Unit::of::<(usize, usize)>(PreparationPlace::Compaction);

/// Moving a run of compacted bytes: one value and at most a quantum.
pub(in crate::bounded::encoding) const MOVE: Capped<PreparationPlace> =
    Capped::new(PreparationPlace::Compaction, 1, QUANTUM as u64);

/// Checking one entry of a nested map's order, or its end.
pub(in crate::bounded::encoding) const CHECK: Unit<PreparationPlace> =
    Unit::new(PreparationPlace::Check, 1, 0);

/// Popping a completed map's frame.
pub(in crate::bounded::encoding) const COMPLETE: Unit<PreparationPlace> =
    Unit::of::<Frame<'static>>(PreparationPlace::Completion);

/// The unordered-map engine: the entry descriptors, the ordering, the
/// permutation, and the current map's compaction and phase.
pub(super) struct Dynamic<P, O: Origin> {
    entries: Storage<Entry, P, O>,
    order: Order<P, O>,
    permutation: permutation::Permutation<P, O>,
    compact: Option<Compact>,
    phase: DynamicPhase,
    entry: usize,
    byte: usize,
}

in_place! {
    /// The entry arena, the ordering and the permutation, each its own
    /// steps, then the scalar fields: the empty engine [`Dynamic::new`]
    /// builds.
    impl<P, O: Origin> InitSteps for Dynamic<P, O> {}
    // SAFETY: each unit is one admitted write through the slot's place, a
    // unit of a part or one scalar field by field syntax, the count advanced
    // by one after it; every factory builds resource-free metadata, so an
    // incomplete prefix owns nothing. Refused once built.
    unsafe impl<P, O: Origin, A: Allocator<Permit = P, Origin = O>> Initialize<A>
        for Dynamic<P, O>
    {
        fn initialize_step((): ()) {
            parts(entries = (), order = (), permutation = ());
            fields(
                compact = || None,
                phase = || DynamicPhase::Order,
                entry = || 0,
                byte = || 0,
            );
        }
    }
}

impl<P, O: Origin> Dynamic<P, O> {
    /// The entry descriptors held: the current maps' entries so far.
    pub(super) fn entry_count(&self) -> usize {
        self.entries.len()
    }

    /// The slot a scanning unordered map's next entry is pushed into,
    /// reserved before its source is asked for it; or, while the arena
    /// grows or relocates, one unit of that as the step's work and `None`.
    pub(super) fn reserve_entry<A: Allocator<Permit = P, Origin = O>>(
        &mut self,
        a: &mut A,
    ) -> BoundedResult<Option<Spare<'_, Entry, P>>, A> {
        let entries = &mut self.entries;
        at(PreparationPlace::EntryArena, || {
            entries.reserve_step(usize::MAX, a)
        })
    }

    /// Whether the entry descriptors and both scratch arenas hold nothing.
    pub(super) fn is_released(&self) -> bool {
        self.entries.is_released() && self.order.is_released() && self.permutation.is_released()
    }

    /// One admitted unit releasing the entry descriptors, then the ordering
    /// and permutation scratch. Called only while [`Self::is_released`] is
    /// false, under the cleanup capability.
    pub(super) fn reclaim_step<A: Allocator<Permit = P, Origin = O>>(
        &mut self,
        cleanup: &mut Cleanup<'_, A>,
    ) -> BoundedResult<(), A> {
        let place = PreparationPlace::Cleanup;
        if !self.entries.is_released() {
            at(place, || self.entries.reclaim_copy_step(cleanup))?;
        } else if !self.order.is_released() {
            at(place, || self.order.reclaim_step(cleanup))?;
        } else {
            at(place, || self.permutation.reclaim_step(cleanup))?;
        }
        Ok(())
    }

    /// The most calls [`Self::reclaim_step`] still takes until
    /// [`Self::is_released`]: each arena not yet released, its own count.
    /// `None` when the count does not fit in `u64`.
    pub(super) fn reclaim_remaining(&self) -> Option<u64> {
        self.entries
            .unreleased_remaining()?
            .checked_add(self.order.reclaim_remaining()?)?
            .checked_add(self.permutation.reclaim_remaining()?)
    }

    /// The engine's custody: its three owning components' groups, the
    /// descriptors, the merge scratch and the visited bitmap, in that order,
    /// siblings inside its holder's group, the engine having no owner of
    /// its own.
    pub(super) fn observe_custody(&self, sink: &mut dyn CustodySink<P>) -> PermitsObserved {
        observed_all([
            self.entries.observe_custody(sink),
            self.order.observe_custody(sink),
            self.permutation.observe_custody(sink),
        ])
    }

    pub(super) fn new() -> Self {
        Self {
            entries: Storage::new(),
            order: Order::new(),
            permutation: permutation::Permutation::new(),
            compact: None,
            phase: DynamicPhase::Order,
            entry: 0,
            byte: 0,
        }
    }

    pub(super) fn position(&self) -> DynamicPosition {
        let (merge_middle, merge_end, merge_forward) = self.order.merge();
        DynamicPosition {
            entry_storage: self.entries.held_position(),
            merge_storage: self.order.scratch_position(),
            bitmap_storage: self.permutation.visited_position(),
            merge_middle,
            merge_end,
            merge_forward,
            permutation_saved: self.permutation.saved(),
            compact_end: self.compact.as_ref().map(|compact| compact.end),
            entries: self.entries.len(),
            phase: self.phase,
            entry: self.entry,
            byte: self.byte,
            scratch: self.permutation.position().bitmap_bytes,
            compact_source: self.compact.as_ref().map_or(0, |c| c.source),
            compact_destination: self.compact.as_ref().map_or(0, |c| c.destination),
            compact_gap: self.compact.as_ref().map_or(0, |c| c.gap),
            ordering: self.order.position(),
            permutation: self.permutation.position(),
        }
    }
}

impl<P, O: Origin> Preparation<'_, P, O> {
    /// One unit of the top unordered map's own work, once a child frame has
    /// completed: a key or value compacted (or, measured, marked), or the
    /// map sorted, checked, permuted and completed. True when the step did
    /// work, a unit of an arena's relocation included; false when the top
    /// frame has no unordered map past its scan. Nested maps have already
    /// removed their descriptors, so the last descriptor belongs to this map.
    pub(super) fn dynamic_step<A: Allocator<Permit = P, Origin = O>>(
        &mut self,
        measurement: Option<&mut Measurement>,
        a: &mut A,
    ) -> BoundedResult<bool, A> {
        let frames = &mut self.frames;
        let Some(frames) = at(PreparationPlace::Frames, || frames.settle_step(a))? else {
            return Ok(true);
        };
        let Some(index) = frames.as_slice().last().and_then(|frame| frame.map) else {
            return Ok(false);
        };
        let maps = &mut self.maps;
        let Some(maps) = at(PreparationPlace::OpenMaps, || maps.settle_step(a))? else {
            return Ok(true);
        };
        let map = maps
            .as_slice()
            .get(index)
            .ok_or(BoundedError::PlanMismatch)?;
        let MapState::Dynamic { phase, .. } = map.state else {
            return Ok(false);
        };
        if phase == EntryPhase::Scan {
            // The next entry's slot is reserved with the instruction that
            // draws it (`dispatch`).
            return Ok(false);
        }
        let Some(measurement) = measurement else {
            match phase {
                EntryPhase::Key | EntryPhase::Value => self.compact_child(a)?,
                EntryPhase::Order => self.sort_map(a)?,
                EntryPhase::Scan => {}
            }
            return Ok(true);
        };
        let entries = &mut self.dynamic.entries;
        let Some(entries) = at(PreparationPlace::EntryArena, || entries.settle_step(a))? else {
            return Ok(true);
        };
        let map = maps
            .as_mut_slice()
            .get_mut(index)
            .ok_or(BoundedError::PlanMismatch)?;
        let MapState::Dynamic {
            start,
            phase,
            value,
            ..
        } = &mut map.state
        else {
            return Err(BoundedError::PlanMismatch);
        };
        match *phase {
            EntryPhase::Key => {
                COMPACT.admit(a)?;
                let entry = entries
                    .as_mut_slice()
                    .last_mut()
                    .ok_or(BoundedError::PlanMismatch)?;
                let end = measurement.extent()?;
                let key = end
                    .checked_sub(entry.start)
                    .ok_or(BoundedError::PlanMismatch)?;
                map.gaps_start = map
                    .gaps_start
                    .checked_add(key)
                    .ok_or(BoundedError::Overflow)?;
                entry.key_end = end;
                self.child = Some(value.take().ok_or(BoundedError::PlanMismatch)?);
                *phase = EntryPhase::Value;
            }
            EntryPhase::Value => {
                COMPACT.admit(a)?;
                *phase = EntryPhase::Scan;
            }
            EntryPhase::Order => {
                if entries.len() != *start {
                    let start = *start;
                    at(PreparationPlace::Completion, || {
                        self.dynamic.entries.truncate_copy_step(start, a)
                    })?;
                } else {
                    COMPLETE.admit(a)?;
                    frames.pop();
                    maps.pop();
                }
            }
            EntryPhase::Scan => {}
        }
        Ok(true)
    }

    /// One unit compacting the top map's current key or value over its
    /// gaps: opened at its first gap, its bytes moved up to the next gap,
    /// each gap removed, then the plan's bytes and gap records truncated to
    /// it, then closed.
    fn compact_child<A: Allocator<Permit = P, Origin = O>>(
        &mut self,
        a: &mut A,
    ) -> BoundedResult<(), A> {
        let frames = &mut self.frames;
        let Some(frames) = at(PreparationPlace::Frames, || frames.settle_step(a))? else {
            return Ok(());
        };
        let maps = &mut self.maps;
        let Some(maps) = at(PreparationPlace::OpenMaps, || maps.settle_step(a))? else {
            return Ok(());
        };
        let entries = &mut self.dynamic.entries;
        let Some(entries) = at(PreparationPlace::EntryArena, || entries.settle_step(a))? else {
            return Ok(());
        };
        let gaps = &mut self.gaps;
        let Some(gaps) = at(PreparationPlace::Gaps, || gaps.settle_step(a))? else {
            return Ok(());
        };
        let bytes = &mut self.bytes;
        let Some(bytes) = at(PreparationPlace::PlanBytes, || bytes.settle_step(a))? else {
            return Ok(());
        };
        let map = frames
            .as_slice()
            .last()
            .and_then(|frame| frame.map)
            .and_then(|index| maps.as_mut_slice().get_mut(index))
            .ok_or(BoundedError::PlanMismatch)?;
        let gaps_start = map.gaps_start;
        let MapState::Dynamic { phase, value, .. } = &mut map.state else {
            return Err(BoundedError::PlanMismatch);
        };
        let entry = entries
            .as_mut_slice()
            .last_mut()
            .ok_or(BoundedError::PlanMismatch)?;
        let Some(c) = &mut self.dynamic.compact else {
            COMPACT.admit(a)?;
            // Bytes before the first gap are already at their final
            // addresses. With no gaps, completion needs no payload scan.
            let start = gaps
                .as_slice()
                .get(gaps_start)
                .map_or(bytes.len(), |gap| gap.0);
            self.dynamic.compact = Some(Compact {
                source: start,
                destination: start,
                gap: gaps_start,
                end: bytes.len(),
            });
            return Ok(());
        };
        if Bound::new(Predicate::Payload, c.end).below(a, c.source) {
            if let Some(&(start, skip)) = gaps.as_slice().get(c.gap)
                && start == c.source
            {
                GAP.admit(a)?;
                c.source += skip;
                c.gap += 1;
                self.omitted = self
                    .omitted
                    .checked_sub(skip)
                    .ok_or(BoundedError::PlanMismatch)?;
            } else {
                // The run ends at the next gap or the payload's end, which
                // lies past the source: a gap before it is a plan whose gap
                // records do not account for its bytes.
                let boundary = gaps.as_slice().get(c.gap).map_or(c.end, |gap| gap.0);
                if Bound::new(Predicate::Payload, boundary).reached(a, c.source) {
                    return Err(BoundedError::PlanMismatch);
                }
                let count = Bound::new(Predicate::Quantum, QUANTUM).clamp(a, boundary - c.source);
                MOVE.admit(a, widen(count)?)?;
                bytes
                    .as_mut_slice()
                    .copy_within(c.source..c.source + count, c.destination);
                c.source += count;
                c.destination += count;
            }
        } else if Bound::new(Predicate::ArenaLength, bytes.len()).below(a, c.destination) {
            let destination = c.destination;
            let bytes = &mut self.bytes;
            at(PreparationPlace::Compaction, || {
                bytes.truncate_copy_step(destination, a)
            })?;
        } else if Bound::new(Predicate::ArenaLength, gaps.len()).below(a, gaps_start) {
            let gaps = &mut self.gaps;
            at(PreparationPlace::Compaction, || {
                gaps.truncate_copy_step(gaps_start, a)
            })?;
        } else {
            COMPACT.admit(a)?;
            if *phase == EntryPhase::Key {
                // The key is compacted: its value, held since the entry was
                // drawn, is the next child.
                let pending = value.take().ok_or(BoundedError::PlanMismatch)?;
                entry.key_end = bytes.len();
                self.child = Some(pending);
                *phase = EntryPhase::Value;
            } else {
                entry.end = bytes.len();
                *phase = EntryPhase::Scan;
            }
            self.dynamic.compact = None;
        }
        Ok(())
    }

    /// One unit ordering the top map: sorted by stable merge, or, drawn in
    /// canonical order, checked key by key; then checked in place and, when
    /// misordered, permuted; then its descriptors cleared and its frame
    /// completed.
    fn sort_map<A: Allocator<Permit = P, Origin = O>>(
        &mut self,
        a: &mut A,
    ) -> BoundedResult<(), A> {
        let frames = &mut self.frames;
        let Some(frames) = at(PreparationPlace::Frames, || frames.settle_step(a))? else {
            return Ok(());
        };
        let maps = &mut self.maps;
        let Some(maps) = at(PreparationPlace::OpenMaps, || maps.settle_step(a))? else {
            return Ok(());
        };
        let entries = &mut self.dynamic.entries;
        let Some(entries) = at(PreparationPlace::EntryArena, || entries.settle_step(a))? else {
            return Ok(());
        };
        let bytes = &mut self.bytes;
        let Some(bytes) = at(PreparationPlace::PlanBytes, || bytes.settle_step(a))? else {
            return Ok(());
        };
        let map = frames
            .as_slice()
            .last()
            .and_then(|frame| frame.map)
            .and_then(|index| maps.as_slice().get(index))
            .ok_or(BoundedError::PlanMismatch)?;
        let MapState::Dynamic {
            start, canonical, ..
        } = map.state
        else {
            return Err(BoundedError::PlanMismatch);
        };
        let data_start = map.data_start;
        // Each field the sort reads or advances, borrowed apart from the
        // entry arena held above.
        let order = &mut self.dynamic.order;
        let permutation = &mut self.dynamic.permutation;
        let phase = &mut self.dynamic.phase;
        let at_entry = &mut self.dynamic.entry;
        let byte = &mut self.dynamic.byte;
        match *phase {
            // A cursor yielding canonical order needs no sort: each key is
            // checked against the one before it.
            DynamicPhase::Order if canonical => {
                CHECK.admit(a)?;
                *phase = DynamicPhase::Verify;
                *at_entry = start + 1;
                *byte = 0;
            }
            DynamicPhase::Order => {
                if order.step(&mut entries.as_mut_slice()[start..], bytes.as_slice(), a)? {
                    // Every map, the root's included, is put in order in its
                    // own bytes: the plan is its encoding, gaps aside.
                    *phase = DynamicPhase::CheckOrder;
                    *at_entry = start;
                    *byte = data_start;
                }
            }
            DynamicPhase::Verify => {
                let entries = entries.as_slice();
                let previous = at_entry.checked_sub(1).and_then(|index| entries.get(index));
                match (previous, entries.get(*at_entry)) {
                    (Some(previous), Some(entry)) => {
                        let bytes = bytes.as_slice();
                        let (previous, entry) = (
                            &bytes[previous.start..previous.key_end],
                            &bytes[entry.start..entry.key_end],
                        );
                        if let Some(ordering) = at(PreparationPlace::Comparisons, || {
                            compare_step(previous, entry, byte, a)
                        })? {
                            // The ordering is the predecessor's against the
                            // key's: reversed, it is the key's against its
                            // predecessor.
                            boundary!(a, Predicate::KeyOrder => side(ordering.reverse()));
                            match ordering {
                                Ordering::Less => {
                                    *at_entry += 1;
                                    *byte = 0;
                                }
                                Ordering::Equal => return Err(BoundedError::DuplicateKey),
                                // A cursor claiming canonical order yielded
                                // keys out of it.
                                Ordering::Greater => return Err(BoundedError::PlanMismatch),
                            }
                        }
                    }
                    _ => {
                        CHECK.admit(a)?;
                        *phase = DynamicPhase::Clear;
                    }
                }
            }
            DynamicPhase::CheckOrder => {
                CHECK.admit(a)?;
                if let Some(entry) = entries.as_slice().get(*at_entry) {
                    if entry.start == *byte {
                        *byte = entry.end;
                        *at_entry += 1;
                    } else {
                        *phase = DynamicPhase::Assemble;
                        *at_entry = start;
                        *byte = 0;
                    }
                } else {
                    *phase = DynamicPhase::Clear;
                }
            }
            DynamicPhase::Assemble => {
                if permutation.step(
                    &mut entries.as_mut_slice()[start..],
                    bytes.as_mut_slice(),
                    data_start,
                    a,
                )? {
                    *phase = DynamicPhase::Clear;
                }
            }
            DynamicPhase::Clear => {
                if Bound::new(Predicate::ArenaLength, entries.len()).below(a, start) {
                    // Truncating plain descriptors is one unit; the entry
                    // arena is settled, so it truncates in this one.
                    let entries = &mut self.dynamic.entries;
                    at(PreparationPlace::Completion, || {
                        entries.truncate_copy_step(start, a)
                    })?;
                } else {
                    // Reset only ordering metadata; its flat scratch
                    // allocation is reused by the next completed map,
                    // including its parent.
                    order.reset(a)?;
                    *phase = DynamicPhase::Complete;
                }
            }
            DynamicPhase::Complete => {
                COMPLETE.admit(a)?;
                frames.pop();
                maps.pop();
                *phase = DynamicPhase::Order;
                *at_entry = 0;
                *byte = 0;
            }
        }
        Ok(())
    }
}
