//! In-place permutation of variable-sized encoded entries. A visited bitmap
//! replaces a second payload allocation. Each cycle retains its saved byte.
//!
//! The entries partition the original payload. Sorting changes only their
//! order, so their destination intervals also partition the payload. Mapping
//! each destination byte to the same offset in its entry's original interval
//! is therefore a bijection, even when entry lengths differ. A cycle saves its
//! first byte before overwriting any byte and closes using that saved byte.
//! Each destination is written once. Binary lookup costs O(log(entries)) per
//! moved byte; byte movement is linear, but total lookup work is not.
use super::maps::order::Entry;
use super::units::PreparationPlace;
use crate::bounded::boundary::{Bound, Predicate, boundary};
use crate::bounded::decode::construction::reclamation::{self, Cleanup};
use crate::bounded::decode::construction::stable::QUANTUM;
use crate::bounded::decode::initialization::in_place;
use crate::bounded::decode::storage::{Element, Storage};
use crate::bounded::{Allocator, BoundedError, BoundedResult, Capped, Origin, Owned, Unit, at};

#[cfg(test)]
mod tests;

/// Assigning one entry its output offset, or ending the pass: the offset and
/// the running total.
pub(super) const OFFSET: Unit<PreparationPlace> = Unit::new(
    PreparationPlace::Permutation,
    1,
    2 * core::mem::size_of::<usize>() as u64,
);

/// Filling the visited bitmap with zeros: one value and at most a quantum of
/// bytes; one unit of none once it is filled.
pub(super) const FILL: Capped<PreparationPlace> =
    Capped::new(PreparationPlace::Permutation, 1, QUANTUM as u64);

/// Scanning the bitmap for the next cycle's start: one value and at most a
/// quantum of bytes.
pub(super) const SCAN: Capped<PreparationPlace> =
    Capped::new(PreparationPlace::Permutation, 1, QUANTUM as u64);

/// One probe of a byte's source entry: the entry's start, end and output.
pub(super) const LOOKUP: Unit<PreparationPlace> = Unit::new(
    PreparationPlace::Permutation,
    1,
    3 * core::mem::size_of::<usize>() as u64,
);

/// Moving one byte: the source byte read and the destination written, and
/// its bitmap byte read and written.
pub(super) const MOVE: Unit<PreparationPlace> = Unit::new(PreparationPlace::Permutation, 1, 4);

/// Completing a permutation: its offset and entry reset.
pub(super) const PERMUTED: Unit<PreparationPlace> = Unit::new(
    PreparationPlace::Permutation,
    1,
    2 * core::mem::size_of::<usize>() as u64,
);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum PermutationPhase {
    #[default]
    Offsets,
    Bitmap,
    FindCycle,
    Lookup,
    Move,
    Clear,
    Release,
    Complete,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct PermutationPosition {
    pub phase: PermutationPhase,
    pub entry: usize,
    pub offset: usize,
    pub cycle: usize,
    pub current: usize,
    pub source: usize,
    pub low: usize,
    pub high: usize,
    pub bitmap_bytes: usize,
}

/// Eight payload positions' visited bits: bookkeeping, not payload bytes, so
/// its arena erases nothing ([`Element`]).
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(super) struct Visited(u8);

impl Element for Visited {}

/// The in-place permutation: its visited bitmap and its cycle's saved byte,
/// private to it, so only its own steps change them; its holder reads them
/// through [`Self::reclaim_remaining`], [`Self::observe_custody`],
/// [`Self::visited_position`] and [`Self::saved`].
pub(super) struct Permutation<P, O: Origin> {
    visited: Storage<Visited, P, O>,
    position: PermutationPosition,
    saved: u8,
}

in_place! {
    /// The bitmap arena, then each field of the position, which exceeds one
    /// admitted write, and the saved byte: the empty permutation
    /// [`Permutation::new`] builds.
    impl<P, O: Origin> InitSteps for Permutation<P, O> {}
    // SAFETY: each unit is one admitted write through the slot's place, a
    // unit of the bitmap arena or one field by field syntax, the count
    // advanced by one after it; every factory builds resource-free metadata,
    // so an incomplete prefix owns nothing. Refused once built.
    unsafe impl<P, O: Origin, A: Allocator<Permit = P, Origin = O>> Initialize<A>
        for Permutation<P, O>
    {
        fn initialize_step((): ()) {
            parts(visited = ());
            fields(
                position.phase = PermutationPhase::default,
                position.entry = || 0,
                position.offset = || 0,
                position.cycle = || 0,
                position.current = || 0,
                position.source = || 0,
                position.low = || 0,
                position.high = || 0,
                position.bitmap_bytes = || 0,
                saved = || 0,
            );
        }
    }
}

impl<P, O: Origin> Permutation<P, O> {
    /// Whether the visited bitmap holds nothing.
    pub fn is_released(&self) -> bool {
        self.visited.is_released()
    }

    /// One admitted unit releasing the visited bitmap; true once released.
    /// The caller supplies the place. Under the cleanup capability: every
    /// unit is admitted as cleanup, and no new allocation can be requested.
    pub fn reclaim_step<A: Allocator<Permit = P, Origin = O>>(
        &mut self,
        cleanup: &mut Cleanup<'_, A>,
    ) -> BoundedResult<bool, A> {
        self.visited.reclaim_copy_step(cleanup)
    }

    /// The calls releasing the visited bitmap still takes, none once
    /// released; `None` when the count does not fit in `u64`.
    pub fn reclaim_remaining(&self) -> Option<u64> {
        self.visited.unreleased_remaining()
    }

    /// The visited bitmap's custody, one group under its own owner.
    pub fn observe_custody(
        &self,
        sink: &mut dyn crate::bounded::CustodySink<P>,
    ) -> crate::bounded::PermitsObserved {
        self.visited.observe_custody(sink)
    }

    /// The visited bitmap's held storage, as its holder's position reports
    /// it.
    pub fn visited_position(&self) -> crate::bounded::decode::storage::HeldPosition {
        self.visited.held_position()
    }

    /// The current cycle's saved byte.
    pub fn saved(&self) -> u8 {
        self.saved
    }

    pub fn new() -> Self {
        Self {
            visited: Storage::new(),
            position: PermutationPosition::default(),
            saved: 0,
        }
    }

    pub fn position(&self) -> PermutationPosition {
        PermutationPosition {
            bitmap_bytes: self.visited.len(),
            ..self.position
        }
    }

    /// The visited bitmap, settled; or, while it relocates, one unit of its
    /// relocation as the step's work and `None`.
    fn settled<'s, A: Allocator<Permit = P, Origin = O>>(
        visited: &'s mut Storage<Visited, P, O>,
        a: &mut A,
    ) -> BoundedResult<Option<&'s mut Owned<Visited, P>>, A> {
        at(PreparationPlace::Visited, || visited.settle_step(a))
    }

    pub fn step<A: Allocator<Permit = P, Origin = O>>(
        &mut self,
        entries: &mut [Entry],
        bytes: &mut [u8],
        base: usize,
        a: &mut A,
    ) -> BoundedResult<bool, A> {
        let length = bytes
            .len()
            .checked_sub(base)
            .ok_or(BoundedError::PlanMismatch)?;
        let p = &mut self.position;
        match p.phase {
            PermutationPhase::Offsets => {
                OFFSET.admit(a)?;
                if let Some(entry) = entries.get_mut(p.entry) {
                    entry.output = base.checked_add(p.offset).ok_or(BoundedError::Overflow)?;
                    p.offset = p
                        .offset
                        .checked_add(entry.end - entry.start)
                        .ok_or(BoundedError::Overflow)?;
                    p.entry += 1;
                } else {
                    if p.offset != length {
                        return Err(BoundedError::PlanMismatch);
                    }
                    p.phase = PermutationPhase::Bitmap;
                }
            }
            PermutationPhase::Bitmap => {
                let count = length.div_ceil(8);
                if Bound::new(Predicate::ArenaLength, count).below(a, self.visited.len()) {
                    // Growth and relocation are turns of their own, capped at
                    // the bitmap's bytes; free bytes are zeroed in this one.
                    let visited = &mut self.visited;
                    let Some(spare) =
                        at(PreparationPlace::Visited, || visited.reserve_step(count, a))?
                    else {
                        return Ok(false);
                    };
                    // A grant holds fewer than `count`: the bitmap is short.
                    let amount =
                        Bound::new(Predicate::Quantum, QUANTUM).clamp(a, count - spare.len());
                    let amount = Bound::new(Predicate::ArenaLength, spare.room()).clamp(a, amount);
                    FILL.admit(a, amount as u64)?;
                    spare.extend(&[Visited(0); QUANTUM][..amount], a);
                } else {
                    FILL.admit(a, 0)?;
                    p.cycle = base;
                    p.phase = PermutationPhase::FindCycle;
                }
            }
            PermutationPhase::FindCycle => {
                let Some(visited) = Self::settled(&mut self.visited, a)? else {
                    return Ok(false);
                };
                let visited = visited.as_slice();
                // `p.cycle` starts at `base` and never passes the payload's
                // end: the window is at most a quantum of what remains.
                let count = Bound::new(Predicate::Quantum, QUANTUM).clamp(a, bytes.len() - p.cycle);
                SCAN.admit(a, count as u64)?;
                let end = p.cycle + count;
                for (cycle, &byte) in (p.cycle..end).zip(&bytes[p.cycle..end]) {
                    let bit = cycle - base;
                    if visited[bit / 8].0 & (1 << (bit % 8)) == 0 {
                        self.saved = byte;
                        p.cycle = cycle;
                        p.current = cycle;
                        p.low = 0;
                        p.high = entries.len();
                        p.phase = PermutationPhase::Lookup;
                        return Ok(false);
                    }
                }
                p.cycle = end;
                if p.cycle == bytes.len() {
                    p.phase = PermutationPhase::Clear;
                }
            }
            PermutationPhase::Lookup => {
                LOOKUP.admit(a)?;
                if p.low == p.high {
                    return Err(BoundedError::PlanMismatch);
                }
                let mid = p.low + (p.high - p.low) / 2;
                let entry = &entries[mid];
                let end = entry.output + (entry.end - entry.start);
                // Where the byte's source lies: before this entry's output,
                // after it, or within it at the offset its source is read at.
                if boundary!(a, Predicate::Payload, p.current, entry.output).is_lt() {
                    p.high = mid;
                } else if boundary!(a, Predicate::Payload, p.current, end).is_ge() {
                    p.low = mid + 1;
                } else {
                    p.source = entry.start + (p.current - entry.output);
                    p.phase = PermutationPhase::Move;
                }
            }
            PermutationPhase::Move => {
                let Some(visited) = Self::settled(&mut self.visited, a)? else {
                    return Ok(false);
                };
                MOVE.admit(a)?;
                let value = if p.source == p.cycle {
                    // The cycle closes: its saved byte is payload, moved out.
                    core::mem::take(&mut self.saved)
                } else {
                    bytes[p.source]
                };
                bytes[p.current] = value;
                let bit = p.current - base;
                visited.as_mut_slice()[bit / 8].0 |= 1 << (bit % 8);
                if p.source == p.cycle {
                    p.cycle += 1;
                    p.phase = PermutationPhase::FindCycle;
                } else {
                    p.current = p.source;
                    p.low = 0;
                    p.high = entries.len();
                    p.phase = PermutationPhase::Lookup;
                }
            }
            PermutationPhase::Clear => {
                let visited = &mut self.visited;
                if at(PreparationPlace::Permutation, || {
                    visited.truncate_copy_step(0, a)
                })? {
                    p.phase = PermutationPhase::Release;
                }
            }
            PermutationPhase::Release => {
                // The bitmap's releases were paid for by the growths that
                // acquired it; the unit that finds it released admits the
                // transition, admitted under the cleanup capability.
                let visited = &mut self.visited;
                if at(PreparationPlace::Permutation, || {
                    reclamation::with_cleanup(a, |cleanup| visited.reclaim_copy_step(cleanup))
                })? {
                    p.phase = PermutationPhase::Complete;
                }
            }
            PermutationPhase::Complete => {
                PERMUTED.admit(a)?;
                p.phase = PermutationPhase::Offsets;
                p.entry = 0;
                p.offset = 0;
                return Ok(true);
            }
        }
        Ok(false)
    }
}
