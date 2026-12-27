//! The next instruction, dispatched: every arena it may read or extend is
//! settled, or grants a free slot, before it is requested, so a refusal
//! never replays a schema inspection; a unit of growth or relocation is the
//! step's work instead.
//!
//! Both passes dispatch alike, through this one function: what the
//! measurement counts and the plan pass writes is decided per instruction,
//! since the bound charges both passes by the same units
//! (`bounds::terms`, `Phases`).
use super::fetch::{Fetched, fetch, open_cursor};
use super::{CursorEntry, Preparation};
use crate::bounded::boundary::{Predicate, boundary};
use crate::bounded::decode::storage::{Spare, StorageStage};
#[cfg(any(feature = "hashbrown", feature = "custom-std-collections"))]
use crate::bounded::encoding::buckets::BucketPosition;
use crate::bounded::encoding::frame::{
    EntryPhase, Frame, MapFrame, MapHead, MapState, check_count,
};
use crate::bounded::encoding::maps::order;
use crate::bounded::encoding::plan::{Completed, PlanOwners};
use crate::bounded::encoding::schema::{CursorSlot, Instruction};
use crate::bounded::encoding::shape::{Measurement, levels};
use crate::bounded::encoding::text_scan::TextCheck;
use crate::bounded::encoding::units::{DONE, PreparationPlace};
use crate::bounded::encoding::window::{WINDOW_PARTS_CAP, invalidate_windows, windows_valid};
#[cfg(feature = "num-bigint")]
use crate::bounded::mul;
use crate::bounded::{
    Allocator, Argument, BoundedError, BoundedResult, MAX_HEAD_LEN, MajorType, Origin, Owned, add,
    at, item_len, widen, write_argument,
};

impl<'a, P, O: Origin> Preparation<'a, P, O> {
    /// Reserve every arena, fetch the top frame's next instruction, and act
    /// on it; with no frame open, complete the plan as `complete` does.
    pub(super) fn dispatch<T, A: Allocator<Permit = P, Origin = O>>(
        &mut self,
        mut measurement: Option<&mut Measurement>,
        complete: impl FnOnce(Completed<'_, P>) -> T,
        a: &mut A,
    ) -> BoundedResult<Option<T>, A> {
        let frames = &mut self.frames;
        let Some(frames) = at(PreparationPlace::Frames, || frames.settle_step(a))? else {
            return Ok(None);
        };
        let Some(frame) = frames.as_mut_slice().last_mut() else {
            return self.complete(complete, a);
        };
        let bytes = &mut self.bytes;
        let Some(bytes) = at(PreparationPlace::PlanBytes, || bytes.settle_step(a))? else {
            return Ok(None);
        };
        // Only map starts consume these slots.
        let gaps = &mut self.gaps;
        let Some(mut gaps) = at(PreparationPlace::Gaps, || gaps.reserve_step(usize::MAX, a))?
        else {
            return Ok(None);
        };
        let maps = &mut self.maps;
        let Some(mut maps) = at(PreparationPlace::OpenMaps, || {
            maps.reserve_step(usize::MAX, a)
        })?
        else {
            return Ok(None);
        };
        // Window adjacency is checked while it is still whole: growth may
        // return before relocation, so its ready boundary is checked too;
        // ordinary cursor turns validate only the pair they access.
        let window_position = self.windows.position();
        if (window_position.stage == StorageStage::Ready
            || (window_position.stage == StorageStage::Settled
                && window_position.initialized == window_position.reserved_capacity))
            && !windows_valid(&self.windows, self.cursors.len())
        {
            invalidate_windows(&self.owner);
            return Err(BoundedError::PlanMismatch);
        }
        // Only entry sources consume these slots.
        let cursors = &mut self.cursors;
        let Some(mut cursors) = at(PreparationPlace::Cursors, || {
            cursors.reserve_step(usize::MAX, a)
        })?
        else {
            return Ok(None);
        };
        // An even capacity and pairwise publication leave two free parts
        // whenever the reservation grants room.
        let windows = &mut self.windows;
        let Some(mut windows) = at(PreparationPlace::Cursors, || {
            windows.reserve_step(WINDOW_PARTS_CAP, a)
        })?
        else {
            return Ok(None);
        };
        let parts = cursors.len().checked_mul(2).ok_or(BoundedError::Overflow)?;
        let next = frame.next.checked_add(1).ok_or(BoundedError::Overflow)?;
        if windows.len() != parts || windows.room() < 2 {
            invalidate_windows(&self.owner);
            return Err(BoundedError::PlanMismatch);
        }
        let top = match frame.map {
            Some(index) => Some(
                maps.as_slice()
                    .get(index)
                    .ok_or(BoundedError::PlanMismatch)?,
            ),
            None => None,
        };
        let entry_count = self.dynamic.entry_count();
        let counted_end = top.is_some_and(|map| map.counted_complete(entry_count));
        // A scanning unordered map's next entry is pushed into a slot
        // reserved before the source is asked for it.
        let mut scan = None;
        if top.is_some_and(MapFrame::scanning) && !counted_end {
            let Some(spare) = self.dynamic.reserve_entry(a)? else {
                return Ok(None);
            };
            scan = Some(spare);
        }
        // A bucket cursor's transition is no instruction its measurement
        // counts: its calls are the bucket cursor's term.
        let bucket_transition = frame.cursor
            && !counted_end
            && cursors.as_slice().last().is_some_and(CursorEntry::buckets);
        let fetched = fetch(
            frame,
            counted_end,
            &mut windows,
            &mut cursors,
            &mut self.owner,
            measurement.as_deref_mut(),
            a,
        )?;
        let instruction = match fetched {
            Fetched::Moved => return Ok(None),
            Fetched::Transition => None,
            Fetched::Instruction(instruction) => Some(instruction),
        };
        frame.next = next;
        if let Some(measurement) = measurement.as_deref_mut()
            && !bucket_transition
        {
            measurement.instruction()?;
        }
        // A transition that yielded no entry is its own step's progress.
        let Some(instruction) = instruction else {
            return Ok(None);
        };
        match instruction {
            Instruction::Head(major, argument) => match measurement {
                Some(measurement) => {
                    let mut head = [0; MAX_HEAD_LEN];
                    let len = write_argument(major, argument, &mut head);
                    measurement.encoded(widen(len)?)?;
                }
                None => self.staged.head(major, argument),
            },
            // An inspection of no values announces nothing to admit: no unit
            // is ever empty.
            Instruction::Inspect(values) => self.inspect = (values > 0).then_some(values),
            #[cfg(feature = "num-bigint")]
            Instruction::Bignum {
                magnitude,
                negative,
            } => match measurement {
                Some(measurement) => {
                    let digits = widen(magnitude.iter_u64_digits().len())?;
                    let digit_bytes = mul(digits, 8)?;
                    measurement.bignum(
                        digits,
                        add(
                            item_len(crate::TAG_NEGATIVE_BIGNUM, 0)?,
                            item_len(digit_bytes, digit_bytes)?,
                        )?,
                    )?;
                }
                None => {
                    self.bignum = Some(crate::bounded::bigint::Bignum::new(
                        magnitude,
                        negative,
                        &mut self.staged,
                    ));
                }
            },
            Instruction::Text(text) => {
                // Measured, the text is scanned for its shape alone, with no
                // quick check and no continuation. Between texts no
                // continuation is held: one an unproven text needs is built
                // for it in place and destroyed at its publication
                // (`decode::initialization::InPlaceCell`).
                match measurement {
                    Some(measurement) => measurement.begin_text(),
                    None => self.text_check = Some(TextCheck::new()),
                }
                self.text_source = Some(text);
            }
            Instruction::Bytes(payload) => match measurement {
                Some(measurement) => {
                    measurement.encoded(widen(payload.len())?)?;
                }
                None => self.payload = payload,
            },
            Instruction::Child(child) => self.child = Some(child),
            Instruction::OutOfRange => return Err(BoundedError::OutOfRange),
            Instruction::Entries(source) => {
                *scanning_map(frame, maps.as_mut_slice(), entry_count)? = source.ordered();
                // The cursor starts with its first transition, whose node
                // moves are admitted with it. An entry cursor holds an empty
                // window pair.
                open_cursor(
                    windows,
                    cursors,
                    CursorEntry::Entries {
                        source,
                        slot: CursorSlot::new(),
                    },
                    &self.owner,
                )?;
                frame.cursor = true;
                frame.fresh = true;
            }
            #[cfg(any(feature = "hashbrown", feature = "custom-std-collections"))]
            Instruction::Buckets(table) => {
                if let Some(measurement) = measurement {
                    measurement.bucket_table(widen(table.num_buckets())?)?;
                }
                // A hash table's order is not canonical key order.
                *scanning_map(frame, maps.as_mut_slice(), entry_count)? = false;
                // The table and its cursor's position, retained in the cursor
                // arena, its window none until its first call: what each
                // step resumes from.
                open_cursor(
                    windows,
                    cursors,
                    CursorEntry::Buckets {
                        table,
                        position: BucketPosition::new(),
                    },
                    &self.owner,
                )?;
                frame.cursor = true;
                frame.fresh = false;
            }
            Instruction::Entry(key, value) => {
                // An entry is the instruction of a scanning unordered map,
                // whose slot was reserved for it; any other map's source
                // answered outside its contract.
                let slot = scan.ok_or(BoundedError::PlanMismatch)?;
                let map = frame
                    .map
                    .and_then(|index| maps.as_mut_slice().get_mut(index))
                    .ok_or(BoundedError::PlanMismatch)?;
                let MapState::Dynamic {
                    phase,
                    value: pending,
                    ..
                } = &mut map.state
                else {
                    return Err(BoundedError::PlanMismatch);
                };
                let start = match measurement {
                    Some(measurement) => measurement.entry()?,
                    None => bytes.len(),
                };
                slot.push(order::Entry {
                    start,
                    key_end: 0,
                    end: 0,
                    output: 0,
                });
                *phase = EntryPhase::Key;
                *pending = Some(value);
                self.child = Some(key);
            }
            Instruction::UnorderedMap
            | Instruction::Map
            | Instruction::CountedUnorderedMap(_)
            | Instruction::CountedMap(_) => {
                if frame.map.is_some() {
                    return Err(BoundedError::PlanMismatch);
                }
                let unordered = matches!(
                    instruction,
                    Instruction::UnorderedMap | Instruction::CountedUnorderedMap(_)
                );
                let declared = match instruction {
                    Instruction::CountedMap(count) | Instruction::CountedUnorderedMap(count) => {
                        Some(count)
                    }
                    _ => None,
                };
                let gap = gaps.len();
                let opened = match measurement {
                    Some(measurement) => {
                        let data_start = measurement.open_map(unordered)?;
                        MapFrame::open(
                            declared.map_or(MapHead::Gap(gap), MapHead::Counted),
                            0,
                            data_start,
                            unordered,
                            entry_count,
                        )
                    }
                    None => {
                        let (head, gaps_start) = match declared {
                            // The head is known: written at once, no gap.
                            Some(count) => {
                                self.staged.head(MajorType::Map, Argument::Shortest(count));
                                (MapHead::Counted(count), gap)
                            }
                            // The head waits for the count in a gap of the
                            // widest; the map's own gaps follow it.
                            None => {
                                gaps.push((bytes.len(), MAX_HEAD_LEN));
                                self.staged.gap();
                                (MapHead::Gap(gap), gap + 1)
                            }
                        };
                        // The map's payload starts after its staged head or
                        // gap.
                        let data_start = bytes
                            .len()
                            .checked_add(self.staged.staged())
                            .ok_or(BoundedError::Overflow)?;
                        MapFrame::open(head, gaps_start, data_start, unordered, entry_count)
                    }
                };
                frame.map = Some(maps.len());
                maps.push(opened);
            }
            Instruction::Field(key, value) => {
                let map = frame
                    .map
                    .and_then(|index| maps.as_mut_slice().get_mut(index))
                    .ok_or(BoundedError::PlanMismatch)?;
                let MapState::Schema { fields } = &mut map.state else {
                    return Err(BoundedError::PlanMismatch);
                };
                if let Some(value) = value {
                    *fields = add(*fields, 1)?;
                    self.child = Some(value);
                    match measurement {
                        Some(measurement) => measurement.encoded(item_len(key, 0)?)?,
                        None => self
                            .staged
                            .head(MajorType::Unsigned, Argument::Shortest(key)),
                    }
                }
            }
            Instruction::End => {
                let map = frame.map;
                let popped = match map {
                    Some(index) => end_map(
                        index,
                        &mut maps,
                        &mut gaps,
                        bytes,
                        measurement,
                        entry_count,
                        &mut self.omitted,
                        a,
                    )?,
                    None => true,
                };
                if popped {
                    frames.pop();
                }
            }
        }
        Ok(None)
    }

    /// Every frame is closed: the plan completes, its arenas settled, as
    /// `complete` takes them. Their owners are read from the owners their
    /// pending custodies store before the arenas are borrowed: an arena
    /// holding a permit acquired it under an owner made before that
    /// acquisition, and settling only finishes a growth already under way.
    fn complete<T, A: Allocator<Permit = P, Origin = O>>(
        &mut self,
        complete: impl FnOnce(Completed<'_, P>) -> T,
        a: &mut A,
    ) -> BoundedResult<Option<T>, A> {
        let owners = PlanOwners {
            bytes: self.bytes.owner_id(),
            gaps: self.gaps.owner_id(),
        };
        let bytes = &mut self.bytes;
        let Some(bytes) = at(PreparationPlace::PlanBytes, || bytes.settle_step(a))? else {
            return Ok(None);
        };
        let gaps = &mut self.gaps;
        let Some(gaps) = at(PreparationPlace::Gaps, || gaps.settle_step(a))? else {
            return Ok(None);
        };
        DONE.admit(a)?;
        // The published length: the plan's bytes less the gap bytes its
        // heads omitted, which never exceed them.
        let len = bytes
            .len()
            .checked_sub(self.omitted)
            .ok_or(BoundedError::PlanMismatch)?;
        Ok(Some(complete(Completed {
            bytes,
            gaps,
            len,
            owners,
        })))
    }
}

/// The open map of `frame`, which must be a scanning unordered map that has
/// drawn no entry and no cursor yet: the flag naming whether its entries
/// come in canonical order. Any other map is a source answering outside its
/// contract.
fn scanning_map<'m, R>(
    frame: &Frame<'_>,
    maps: &'m mut [MapFrame<'_>],
    entries: usize,
) -> Result<&'m mut bool, BoundedError<R>> {
    let map = frame
        .map
        .and_then(|index| maps.get_mut(index))
        .ok_or(BoundedError::PlanMismatch)?;
    let MapState::Dynamic {
        phase: EntryPhase::Scan,
        canonical,
        start,
        ..
    } = &mut map.state
    else {
        return Err(BoundedError::PlanMismatch);
    };
    if frame.cursor || entries != *start {
        return Err(BoundedError::PlanMismatch);
    }
    Ok(canonical)
}

/// A map's `End`: its count checked against a counted head, or written into
/// its gap; measured, its shape's counts added. True when its frame is
/// popped now; an unordered map's frame is popped by its own completion
/// (`dynamic_step`), once ordered.
#[expect(
    clippy::too_many_arguments,
    reason = "the arenas a map's end writes are disjoint borrows of the preparation's fields, \
              reserved together before the instruction was fetched"
)]
fn end_map<P, A: Allocator<Permit = P>>(
    index: usize,
    maps: &mut Spare<'_, MapFrame<'_>, P>,
    gaps: &mut Spare<'_, (usize, usize), P>,
    bytes: &mut Owned<u8, P>,
    measurement: Option<&mut Measurement>,
    entry_count: usize,
    omitted: &mut usize,
    a: &mut A,
) -> BoundedResult<bool, A> {
    let map = maps
        .as_mut_slice()
        .get_mut(index)
        .ok_or(BoundedError::PlanMismatch)?;
    let count = match &mut map.state {
        MapState::Schema { fields } => *fields,
        MapState::Dynamic { start, phase, .. } => {
            *phase = EntryPhase::Order;
            let yielded = entry_count
                .checked_sub(*start)
                .ok_or(BoundedError::PlanMismatch)?;
            widen(yielded)?
        }
    };
    let unordered = matches!(map.state, MapState::Dynamic { .. });
    if let Some(measurement) = measurement {
        if let MapHead::Counted(declared) = map.head {
            check_count(declared, count)?;
        }
        let ordering = match unordered {
            true => Some((map.data_start, map.gaps_start, levels(count)?)),
            false => None,
        };
        measurement.close_map(ordering, count, item_len(count, 0)?)?;
        if unordered {
            return Ok(false);
        }
        maps.pop();
        return Ok(true);
    }
    match map.head {
        // A counted head was written at the map's start; the source must
        // have visited exactly that many.
        MapHead::Counted(declared) => check_count(declared, count)?,
        MapHead::Gap(gap) => {
            let mut head = [0; MAX_HEAD_LEN];
            let len = write_argument(MajorType::Map, Argument::Shortest(count), &mut head);
            let hole = gaps
                .as_mut_slice()
                .get_mut(gap)
                .ok_or(BoundedError::PlanMismatch)?;
            hole.1 = MAX_HEAD_LEN - len;
            let start = hole.0 + hole.1;
            // The head ends within the plan's bytes: the gap was appended
            // whole before the map's payload.
            if boundary!(a, Predicate::Payload, start + len, bytes.len()).is_gt() {
                return Err(BoundedError::PlanMismatch);
            }
            bytes.as_mut_slice()[start..start + len].copy_from_slice(&head[..len]);
            *omitted = omitted.checked_add(hole.1).ok_or(BoundedError::Overflow)?;
        }
    }
    if unordered {
        return Ok(false);
    }
    maps.pop();
    Ok(true)
}
