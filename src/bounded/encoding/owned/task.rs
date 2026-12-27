//! The owned preparation's task, its observation and class, and the
//! published plan's handle.
use super::{
    CELL_UNIT, PHASE_UNIT, PREPARATION_UNITS, PlanPhase, Planned, PreparationCell, SOURCE_UNIT,
};
use crate::bounded::boundary::{Bound, Predicate};
use crate::bounded::decode::construction::in_place::{InPlace, Session, Transferable};
use crate::bounded::decode::construction::reclamation::{
    self, Cleanup, Prefix, Reclaim, Reclaimed, ScopeRef,
};
use crate::bounded::decode::construction::stable::Pending;
use crate::bounded::decode::construction::{
    ConstructClass, ConstructDetail, Custody, DecodeInput, InputClassOf, InputObservation,
    Observed, Operation, OperationClass, OwnedInitialized, Reduction, Task, TypedValue,
};
use crate::bounded::decode::initialization::{Initialize, field};
use crate::bounded::encoding::position::{Position, PreparationClass};
use crate::bounded::encoding::schema::{Schema, TransferableSchema};
use crate::bounded::encoding::writer::OwnedWriter;
use crate::bounded::{
    Allocator, BoundedError, BoundedResult, Custodial, CustodySink, Performer, PermitsObserved,
    TerminalAllocator,
};
use core::ptr::{addr_of, addr_of_mut};

/// The observation of a value `T`'s construction state: its root session's.
pub type ValueObservation<T, A> = <Session<<T as Reclaim<A>>::State> as Custody>::Observation;

/// The observation of a published value's record, decoded as `T` from an
/// input `I` ([`TypedValue::detail`]).
pub type SourceObservation<I, T, A> =
    ConstructDetail<InputObservation<I, A>, ValueObservation<T, A>>;

/// Observation of an owned preparation, `N` its source's input observation
/// and `O` its source value's session observation: the record's phase, its
/// preparation's position, and the source value's record observed while the
/// record, or before the record holds it the task, holds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[non_exhaustive]
pub struct PlanDetail<N, O> {
    pub phase: Option<PlanPhase>,
    pub preparation: Option<Position>,
    pub source: Option<ConstructDetail<N, O>>,
}

/// Where an owned preparation record's cleanup stands: the class projection
/// of [`PlanPhase`], preparing and published alike entering reclamation by
/// the same admitted unit, so one class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PlanStage {
    Active,
    ReclaimPreparation,
    ReclaimSource,
    Done,
}

impl From<PlanPhase> for PlanStage {
    fn from(phase: PlanPhase) -> Self {
        match phase {
            PlanPhase::Prepare | PlanPhase::Published => Self::Active,
            PlanPhase::ReclaimPreparation => Self::ReclaimPreparation,
            PlanPhase::ReclaimSource => Self::ReclaimSource,
            PlanPhase::Done => Self::Done,
        }
    }
}

/// What a plan record's cleanup admits from its detail, `D` its source's
/// input class and `C` its source value's: its stage, its preparation's own
/// cleanup while held, and its held source by the source record's class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[non_exhaustive]
pub struct PlanClass<D, C> {
    pub record: Option<PlanStage>,
    pub preparation: Option<PreparationClass>,
    pub source: Option<ConstructClass<D, C>>,
}

impl<N, O> PlanDetail<N, O> {
    /// This detail's class ([`PlanClass`]), its source's input by `D`, the
    /// input state's reduction, and its source value by `S`, the value's
    /// session's.
    pub fn class<D, S>(&self) -> PlanClass<D::Class, S::Class>
    where
        D: Reduction<Observation = N>,
        S: Reduction<Observation = O>,
    {
        PlanClass {
            record: self.phase.map(PlanStage::from),
            preparation: self.preparation.as_ref().map(Position::class),
            source: self.source.as_ref().map(ConstructDetail::class::<D, S>),
        }
    }
}

impl<N, O> crate::bounded::decode::construction::Position<PlanDetail<N, O>> {
    /// An owned preparation's class. Before the record's prefix is complete
    /// its cleanup reads only the source slot, so the operation's part reads
    /// its prefix as partial; the record's follows ([`PlanClass`]).
    pub fn class<D, S>(&self) -> OperationClass<PlanClass<D::Class, S::Class>>
    where
        D: Reduction<Observation = N>,
        S: Reduction<Observation = O>,
    {
        self.operation_class(self.partial(), self.detail.class::<D, S>())
    }
}

/// The plan record's class is its position's.
impl<'s, I, T, A> Reduction for OwnedPreparation<'s, I, T, A>
where
    I: DecodeInput<A> + 's,
    T: Transferable<A> + TransferableSchema + 's,
    A: TerminalAllocator + 's,
    A::Permit: Send,
    TypedValue<'s, I, T, A>: Send,
    Session<T::State>: Reduction,
{
    type Class =
        OperationClass<PlanClass<InputClassOf<I, A>, <Session<T::State> as Reduction>::Class>>;

    fn class(
        position: &crate::bounded::decode::construction::Position<
            PlanDetail<InputObservation<I, A>, ValueObservation<T, A>>,
        >,
    ) -> Self::Class {
        position.class::<I::State, Session<T::State>>()
    }
}

/// The owned preparation task. Public only as the unnameable task of
/// [`OwnedPreparation`].
pub struct Prepare<'s, I: DecodeInput<A>, T: InPlace<A>, A: Allocator> {
    source: Option<TypedValue<'s, I, T, A>>,
}

impl<'s, I: DecodeInput<A>, T: InPlace<A>, A: Allocator> Prepare<'s, I, T, A> {
    /// The task preparing `value`'s encoding: the one way it is made, so
    /// only this module's steps move the source handle.
    pub(super) fn new(value: TypedValue<'s, I, T, A>) -> Self {
        Self {
            source: Some(value),
        }
    }
}

// SAFETY: prefix: initialization moves the source handle in, writes the
// phase and the preparation's cell, then the preparation's resource-free
// prefix in the cell over a borrow of the source value, whose record this
// one holds until the preparation is retired, one unit each, recorded as
// it is written; every prefix is
// reclaimable by `Planned`'s cleanup, and past `INIT_STEPS`, or once
// released, it refuses, changing nothing. advance: refused until the prefix
// is whole and outside `Prepare`; every later unit keeps the record
// reclaimable, and completion is reported only once the plan is complete.
// detail: `detail` and `observe_custody` read only the recorded prefix and
// the preparation's position. provenance: every field is reached through
// the record's slot place, by raw projection.
unsafe impl<'s, I, T, A> Task<'s, A> for Prepare<'s, I, T, A>
where
    I: DecodeInput<A> + 's,
    T: Transferable<A> + TransferableSchema + 's,
    A: TerminalAllocator + 's,
    A::Permit: Send,
    TypedValue<'s, I, T, A>: Send,
{
    type State = Planned<'s, I, T, A>;
    type Output = OwnedPrepared<'s, I, T, A>;
    type Error = BoundedError<A::Refusal>;
    type Detail = PlanDetail<InputObservation<I, A>, ValueObservation<T, A>>;
    const INIT_STEPS: usize = Planned::<'s, I, T, A>::INIT_STEPS;

    fn scope(&self) -> Option<&ScopeRef<'s, A>> {
        self.source.as_ref().map(TypedValue::scope)
    }

    fn initialized(prefix: &Prefix) -> usize {
        prefix.initialized()
    }

    fn initialize(
        &mut self,
        mut slot: reclamation::Slot<'_, Self::State, Prefix>,
        a: &mut A,
    ) -> Result<(), Self::Error> {
        let (place, prefix) = slot.parts();
        // A released record is terminal: nothing is written again.
        if prefix.released()
            || Bound::new(Predicate::Prefix, Self::INIT_STEPS).reached(a, prefix.initialized())
        {
            return Err(BoundedError::PlanMismatch);
        }
        let raw = place.as_ptr(prefix);
        match prefix.initialized() {
            // SAFETY: the slot pairs the record's place with its progress,
            // so the field the progress names next is a field of the
            // record's valid destination, reached by field syntax.
            SOURCE_UNIT => unsafe { field(addr_of_mut!((*raw).source), || self.source.take(), a)? },
            // SAFETY: as above.
            PHASE_UNIT => unsafe { field(addr_of_mut!((*raw).phase), || PlanPhase::Prepare, a)? },
            CELL_UNIT => {
                // The cell's own construction: its count alone, its storage
                // left for the preparation.
                let mut units = 0;
                // SAFETY: the cell's place is a field of the record's
                // destination, by field syntax; its construction's units are
                // its own, none yet written.
                let cell = unsafe {
                    reclamation::Slot::new(
                        place.project(|record| addr_of_mut!((*record).preparation)),
                        &mut units,
                    )
                };
                <PreparationCell<'s, A> as Initialize<A>>::initialize_step(cell, (), a)?;
            }
            _ => {
                // SAFETY: a progress past its first unit records the source
                // field initialized, read through a shared view of it alone.
                // The value lives at a stable address in its own record,
                // which this record holds until the preparation is
                // retired: the record is the value's custody for exactly
                // the preparation's life, which `'s` names.
                let source: &'s dyn Schema = unsafe {
                    let value: *const T = (*addr_of!((*raw).source))
                        .as_ref()
                        .ok_or(BoundedError::PlanMismatch)?
                        .value();
                    &*value
                };
                let cell =
                    Planned::preparation_cell(&mut slot).ok_or(BoundedError::PlanMismatch)?;
                cell.build_step(source, a)?;
                // The record's prefix records its own units and the
                // preparation's, which the cell counts.
                let recorded = PREPARATION_UNITS
                    .checked_add(cell.initialized())
                    .ok_or(BoundedError::Overflow)?;
                slot.custody().set(recorded);
                return Ok(());
            }
        }
        prefix.advance();
        Ok(())
    }

    /// The record keeps its own pending custodies, one per arena of its
    /// preparation, each under its own stored owner: the operation's
    /// acquisition custody is left idle.
    fn advance(
        &mut self,
        mut slot: reclamation::Slot<'_, Self::State, Prefix>,
        _: &mut Pending<A::Origin>,
        a: &mut A,
    ) -> Result<bool, Self::Error> {
        let planned = Planned::custody(&mut slot)?;
        if planned.phase != PlanPhase::Prepare {
            return Err(BoundedError::PlanMismatch);
        }
        let preparation = planned
            .preparation
            .get_mut()
            .ok_or(BoundedError::PlanMismatch)?;
        // The plan is kept in place: its completion moves nothing out.
        if preparation.prepare_step(|_| (), a)?.is_some() {
            planned.phase = PlanPhase::Published;
            return Ok(true);
        }
        Ok(false)
    }

    fn publish(&mut self, record: OwnedInitialized<'s, Self::State, A>) -> Self::Output {
        OwnedPrepared { record }
    }

    fn reclaim_step(&mut self, cleanup: &mut Cleanup<'_, A>) -> BoundedResult<Reclaimed, A> {
        TypedValue::reclaim_under(&mut self.source, cleanup)
    }

    /// The task holds no pending credit of its own: every acquisition the
    /// preparation makes is held in its own custody inside the record.
    fn settle(&mut self, _: Performer) {}

    fn detail(&mut self, record: Observed<'_, 's, Self, A>) -> Self::Detail {
        let held = self.source.as_mut().map(TypedValue::detail);
        match record {
            Some(mut slot) => Planned::detail(&mut slot, held),
            None => PlanDetail {
                phase: None,
                preparation: None,
                source: held,
            },
        }
    }

    /// The task's custody outside its record: the source value while the
    /// task, not yet its record, holds it. Everything inside the record is
    /// the record's to report, once ([`Reclaim::observe_permits`]).
    fn observe_custody(
        &mut self,
        _: Observed<'_, 's, Self, A>,
        sink: &mut dyn CustodySink<A::Permit>,
    ) -> PermitsObserved {
        match &mut self.source {
            Some(source) => source.observe_custody(sink),
            None => PermitsObserved::Complete,
        }
    }
}

/// Owned preparation of a published value's canonical encoding. The value is
/// moved into the plan's record and held until the plan is retired, so a
/// retained operation and its plan borrow nothing from the caller.
pub type OwnedPreparation<'s, I, T, A> = Operation<'s, Prepare<'s, I, T, A>, A>;

impl<'s, I, T, A> OwnedPreparation<'s, I, T, A>
where
    I: DecodeInput<A> + 's,
    T: Transferable<A> + TransferableSchema + 's,
    A: TerminalAllocator + 's,
    A::Permit: Send,
    TypedValue<'s, I, T, A>: Send,
{
    /// Prepare `value`'s encoding. Construction allocates nothing.
    pub fn prepare(value: TypedValue<'s, I, T, A>) -> Self {
        Operation::new(Prepare::new(value))
    }
}

/// A published owned plan. Moving the handle never moves the plan; dropping
/// it, on any thread, retires the record, source value included, to the scope
/// queue.
pub struct OwnedPrepared<'s, I: DecodeInput<A>, T: InPlace<A>, A: Allocator> {
    record: OwnedInitialized<'s, Planned<'s, I, T, A>, A>,
}

impl<'s, I: DecodeInput<A>, T: InPlace<A>, A: Allocator> OwnedPrepared<'s, I, T, A> {
    /// The exact encoded length.
    ///
    /// # Panics
    /// Never: a published record holds its completed plan in place until it
    /// is reclaimed, which consumes the handle.
    pub fn len(&self) -> usize {
        self.record
            .value()
            .plan()
            .expect("a published plan is complete in place")
            .len
    }

    /// Whether the encoding has no bytes; every valid CBOR item has a head.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The value the plan encodes.
    ///
    /// # Panics
    /// Never: a published record retains its source until it is reclaimed,
    /// which consumes the handle.
    pub fn value(&self) -> &T {
        self.record
            .value()
            .source
            .as_ref()
            .expect("a published plan retains its source")
            .value()
    }

    /// Emit the plan in chunks borrowed from it, consuming the handle.
    pub fn into_writer(self) -> OwnedWriter<'s, I, T, A> {
        OwnedWriter::new(self.record)
    }

    /// Operation-local cleanup of this plan and its source value, the
    /// cleanup capability minted here over `a`.
    ///
    /// # Errors
    /// The policy's refusal of a cleanup unit, which changes nothing.
    pub fn reclaim_step(slot: &mut Option<Self>, a: &mut A) -> BoundedResult<Reclaimed, A> {
        reclamation::with_cleanup(a, |cleanup| {
            reclamation::reclaim_within(
                slot,
                cleanup,
                |plan| plan.record,
                |record| Self { record },
                OwnedInitialized::reclaim_under,
            )
        })
    }
}

/// The plan's custody: its record's group, with the source value and, while
/// the record holds it, the preparation inside. Read-only.
impl<I: DecodeInput<A>, T: InPlace<A>, A: Allocator> Custodial<A::Permit>
    for OwnedPrepared<'_, I, T, A>
{
    fn observe_custody(&mut self, sink: &mut dyn CustodySink<A::Permit>) -> PermitsObserved {
        self.record.observe_custody(sink)
    }
}
