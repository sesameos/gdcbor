//! The record of an owned preparation: the published value it encodes, held
//! in custody until the record is reclaimed, and the preparation over that
//! value, whose arenas hold the plan in place once it completes.
//!
//! The preparation is built in place in the record's cell ([`InPlaceCell`]),
//! present exactly while the cell's count says so: the cell, not a phase
//! predicate, is what every read of it consults. The preparation's borrow of
//! the source value (`'s`) is valid because the record holds the value's
//! handle until the preparation is retired.
mod task;

pub use task::{
    OwnedPreparation, OwnedPrepared, PlanClass, PlanDetail, PlanStage, Prepare, SourceObservation,
    ValueObservation,
};

use super::plan::PlanView;
use super::preparation::Preparation;
use super::schema::TransferableSchema;
use super::units::PLAN_TRANSITION;
use crate::bounded::boundary::{Bound, Predicate};
use crate::bounded::decode::construction::in_place::{InPlace, Transferable};
use crate::bounded::decode::construction::reclamation::{
    self, Cleanup, PeekSlot, Prefix, Reclaim, Reclaimed,
};
use crate::bounded::decode::construction::{DecodeInput, InputObservation, TypedValue};
use crate::bounded::decode::initialization::{InPlaceCell, InitSteps};
use crate::bounded::{
    Allocator, BoundedError, BoundedResult, Budget, Custodial, CustodySink, PermitsObserved,
    Releasing, observed_all,
};
use core::ptr::addr_of_mut;

/// Where an owned preparation is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PlanPhase {
    Prepare,
    Published,
    ReclaimPreparation,
    ReclaimSource,
    Done,
}

/// The record of an owned preparation. Public only as the unnameable state
/// of [`OwnedPreparation`].
///
/// Its fields are what the record's unsafe initialization and cleanup rely
/// on, so they are private to this module and its task (`owned/task.rs`),
/// which builds and publishes the record; every other reader goes through
/// its methods.
pub struct Planned<'s, I: DecodeInput<A>, T: InPlace<A>, A: Allocator> {
    source: Option<TypedValue<'s, I, T, A>>,
    phase: PlanPhase,
    /// Built by the record's prefix, unit by unit in place; retired once its
    /// cleanup reports `Done` ([`InPlaceCell::retire`]), since the record's
    /// block runs no destructor and each of its arenas keeps a pending whose
    /// owner holds its session's store.
    preparation: PreparationCell<'s, A>,
}

/// The cell a plan record holds its preparation in: a preparation over the
/// record's own source value, under the record's policy.
pub(super) type PreparationCell<'s, A> =
    InPlaceCell<Preparation<'s, <A as Releasing>::Permit, <A as Budget>::Origin>>;

/// The record's prefix units, in order: the source handle, the phase, the
/// preparation's cell, then the preparation's own units through the cell.
pub(super) const SOURCE_UNIT: usize = 0;
pub(super) const PHASE_UNIT: usize = SOURCE_UNIT + 1;
pub(super) const CELL_UNIT: usize = PHASE_UNIT + 1;
pub(super) const PREPARATION_UNITS: usize = CELL_UNIT + 1;

// SAFETY: the record holds the source handle and the preparation over it.
// The source handle is `Send` by the bound below. The preparation's retained
// references are into the source value, whose every reachable reference and
// cursor `T: TransferableSchema` makes transferable, and its arenas hold
// permits, `Send` by the bound, and origins, `Send + Sync` by `Origin`.
unsafe impl<'s, I, T, A> Send for Planned<'s, I, T, A>
where
    I: DecodeInput<A>,
    T: Transferable<A> + TransferableSchema,
    A: Allocator,
    A::Permit: Send,
    TypedValue<'s, I, T, A>: Send,
{
}

impl<'s, I: DecodeInput<A>, T: InPlace<A>, A: Allocator> Planned<'s, I, T, A> {
    /// Every unit of the record's prefix: its own fields, then the
    /// preparation's.
    pub(super) const INIT_STEPS: usize =
        PREPARATION_UNITS + Preparation::<'s, A::Permit, A::Origin>::INIT_STEPS;

    /// The record's whole custody, for as long as the slot is borrowed.
    /// Refused unless the slot's progress records every field initialized.
    pub(super) fn custody<'p, M: reclamation::Mode, R>(
        slot: &'p mut reclamation::Slot<'_, Self, Prefix, M>,
    ) -> Result<&'p mut Self, BoundedError<R>> {
        let (place, prefix) = slot.parts();
        if prefix.initialized() < Self::INIT_STEPS {
            return Err(BoundedError::PlanMismatch);
        }
        // SAFETY: the slot pairs the record's place with its progress, which
        // records every field initialized; the whole record is custody, no
        // place lies within it, and the source value it holds lies in its
        // own record.
        Ok(unsafe { place.custody(prefix, |record| record) })
    }

    /// The source slot alone, for as long as the slot is borrowed; `None`
    /// before the source field is initialized.
    pub(super) fn source<'p, M: reclamation::Mode>(
        slot: &'p mut reclamation::Slot<'_, Self, Prefix, M>,
    ) -> Option<&'p mut Option<TypedValue<'s, I, T, A>>> {
        let (place, prefix) = slot.parts();
        if prefix.initialized() == SOURCE_UNIT {
            return None;
        }
        // SAFETY: the slot pairs the record's place with its progress, which
        // records the source field initialized; the projection reaches that
        // field alone.
        Some(unsafe { place.custody(prefix, |record| addr_of_mut!((*record).source)) })
    }

    /// The preparation's cell alone, exclusively, for as long as the slot is
    /// borrowed; `None` before the cell's own unit is written. What the
    /// prefix builds the preparation through.
    pub(super) fn preparation_cell<'p>(
        slot: &'p mut reclamation::Slot<'_, Self, Prefix>,
    ) -> Option<&'p mut PreparationCell<'s, A>> {
        let (place, prefix) = slot.parts();
        if prefix.initialized() <= CELL_UNIT {
            return None;
        }
        // SAFETY: the slot pairs the record's place with its progress, which
        // records the cell's unit written; the projection reaches that field
        // alone, no place lies within it, and no reader borrows the record
        // before its prefix completes and it is published.
        Some(unsafe { place.custody(prefix, |record| addr_of_mut!((*record).preparation)) })
    }

    /// The record's observation ([`PlanDetail`]): its preparation's
    /// position, and its source's observation, `unwritten` while the
    /// record's source field is not written. Only the recorded prefix is
    /// read; nothing is changed, admitted or allocated.
    pub(super) fn detail<M: reclamation::Mode>(
        slot: &mut reclamation::Slot<'_, Self, Prefix, M>,
        unwritten: Option<SourceObservation<I, T, A>>,
    ) -> PlanDetail<InputObservation<I, A>, ValueObservation<T, A>> {
        let incomplete = |source| PlanDetail {
            phase: None,
            preparation: None,
            source,
        };
        if slot.parts().1.initialized() < Self::INIT_STEPS {
            return incomplete(match Self::source(slot) {
                Some(source) => source.as_mut().map(TypedValue::detail),
                None => unwritten,
            });
        }
        let Ok(planned) = Self::custody::<_, ()>(slot) else {
            return incomplete(unwritten);
        };
        PlanDetail {
            phase: Some(planned.phase),
            preparation: planned.preparation.get().map(Preparation::position),
            source: planned.source.as_mut().map(TypedValue::detail),
        }
    }

    /// The plan of a published record, `None` before it completes.
    pub(super) fn plan(&self) -> Option<PlanView<'_>> {
        self.preparation.get().and_then(Preparation::view)
    }
}

// SAFETY: initial: `Prefix::EMPTY`, no prefix unit initialized. state: the
// prefix is the source handle, the phase and the preparation's cell, then
// the preparation's resource-free prefix in the cell, which needs no
// cleanup; the preparation's own arenas
// record what it acquired. admission: each cleanup unit, the record's and the
// preparation's (`Preparation::reclaim_under`), is admitted before it runs, a
// refusal changing nothing; the preparation's cleanup entry, which admits
// nothing (`Preparation::enter_cleanup`), runs inside the record's admitted
// transition unit, never ahead of a refusable unit of the preparation's own.
// cleanup: it releases the preparation's arenas, retires the drained
// preparation in its cell, which releases its arenas' and its own owner
// capabilities, then releases the source value, in place; no arbitrary
// destructor runs, nothing is allocated and nothing unwinds. done: `Done`
// once the arenas, the preparation's capabilities and the source are
// released, an incomplete prefix's release leaving it released
// (`Prefix::release`); the preparation's `Done` drops every borrow of the
// source it still holds. order: a step after `Done` reports `Done`,
// admitting nothing; from `ReclaimSource` on the cell holds no preparation,
// which every read consults (`InPlaceCell::get`), and the count reads only the recorded
// prefix. depth: the source handle's plus one. count: the preparation's
// remaining and the source's, composed checked.
unsafe impl<'s, I: DecodeInput<A>, T: InPlace<A>, A: Allocator> Reclaim<A>
    for Planned<'s, I, T, A>
{
    const DISPATCH_DEPTH: usize = TypedValue::<'s, I, T, A>::DISPATCH_DEPTH.saturating_add(1);
    type State = Prefix;
    const INITIAL: Prefix = Prefix::EMPTY;

    fn reclaim_step(
        mut slot: reclamation::Slot<'_, Self, Prefix>,
        cleanup: &mut Cleanup<'_, A>,
    ) -> BoundedResult<Reclaimed, A> {
        if slot.custody().released() {
            return Ok(Reclaimed::Done);
        }
        let initialized = slot.custody().initialized();
        if Bound::new(Predicate::Prefix, Self::INIT_STEPS).below(cleanup, initialized) {
            if let Some(source) = Self::source(&mut slot)
                && source.is_some()
            {
                TypedValue::reclaim_under(source, cleanup)?;
                return Ok(Reclaimed::Progress);
            }
            PLAN_TRANSITION.admit(cleanup)?;
            slot.custody().release();
            return Ok(Reclaimed::Done);
        }
        let Planned {
            source,
            phase,
            preparation,
        } = Self::custody(&mut slot)?;
        match *phase {
            PlanPhase::ReclaimPreparation => {
                let held = preparation.get_mut().ok_or(BoundedError::PlanMismatch)?;
                if held.reclaim_under(cleanup)? == Reclaimed::Done {
                    // Drained, the preparation's arenas hold no allocation and
                    // their pendings no credit, its windows are closed, its
                    // copied encoding is released and its text continuation
                    // is finished, so its destruction frees nothing, records
                    // nothing, allocates nothing and does not unwind.
                    preparation.retire();
                    *phase = PlanPhase::ReclaimSource;
                }
            }
            PlanPhase::ReclaimSource => {
                if TypedValue::reclaim_under(source, cleanup)? == Reclaimed::Done {
                    *phase = PlanPhase::Done;
                    return Ok(Reclaimed::Done);
                }
            }
            PlanPhase::Done => return Ok(Reclaimed::Done),
            PlanPhase::Prepare | PlanPhase::Published => {
                // A complete prefix holds its preparation: checked before the
                // transition is admitted, so a refusal changes nothing.
                let held = preparation.get_mut().ok_or(BoundedError::PlanMismatch)?;
                PLAN_TRANSITION.admit(cleanup)?;
                // The preparation's cleanup entry is this admitted unit's, not
                // its first cleanup unit's: that unit may be refused, and a
                // refused step changes nothing.
                held.enter_cleanup(cleanup.performer());
                *phase = PlanPhase::ReclaimPreparation;
            }
        }
        Ok(Reclaimed::Progress)
    }

    /// Before initialization completes, the held source's own calls, then the
    /// one releasing the record. After it: the transition into cleanup unless
    /// it has begun, the preparation's own count and the source slot's.
    fn remaining(mut slot: PeekSlot<'_, Self, Prefix>) -> Option<u64> {
        if slot.custody().released() {
            return Some(1);
        }
        if slot.custody().initialized() < Self::INIT_STEPS {
            return match Self::source(&mut slot) {
                Some(source) if source.is_some() => TypedValue::remaining(source)?.checked_add(1),
                _ => Some(1),
            };
        }
        let Ok(planned) = Self::custody::<_, ()>(&mut slot) else {
            return Some(1);
        };
        let phase = planned.phase;
        let source = TypedValue::remaining(&mut planned.source)?;
        match phase {
            PlanPhase::Done => Some(1),
            PlanPhase::ReclaimSource => Some(source),
            PlanPhase::ReclaimPreparation => planned
                .preparation
                .get()?
                .reclaim_remaining()?
                .checked_add(source),
            PlanPhase::Prepare | PlanPhase::Published => planned
                .preparation
                .get()?
                .reclaim_remaining()?
                .checked_add(source)?
                .checked_add(1),
        }
    }

    /// The record's value's custody, as child groups of the group its holder
    /// has open: the source value's, behind its handle once the record holds
    /// it, and, once initialization completes and while the record holds it,
    /// the preparation's. Read-only; whole exactly when every part's is.
    fn observe_permits(
        mut slot: PeekSlot<'_, Self, Prefix>,
        sink: &mut dyn CustodySink<A::Permit>,
    ) -> PermitsObserved {
        if slot.custody().released() {
            return PermitsObserved::Complete;
        }
        if slot.custody().initialized() < Self::INIT_STEPS {
            return match Self::source(&mut slot) {
                Some(Some(source)) => source.observe_custody(sink),
                _ => PermitsObserved::Complete,
            };
        }
        let Ok(planned) = Self::custody::<_, ()>(&mut slot) else {
            return PermitsObserved::Complete;
        };
        let source = match &mut planned.source {
            Some(source) => source.observe_custody(sink),
            None => PermitsObserved::Complete,
        };
        match planned.preparation.get_mut() {
            Some(preparation) => observed_all([source, preparation.observe_custody(sink)]),
            None => source,
        }
    }
}

#[cfg(all(test, feature = "std"))]
mod tests;
