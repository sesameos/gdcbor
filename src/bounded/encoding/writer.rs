//! Emission of a completed plan. One segment routine walks the plan; the
//! borrowed writer copies each segment into its destination, publication in
//! place moves each segment over the gaps before it, and the owned writer
//! hands each segment out, borrowed from the plan itself.
import_stdlib!();

use super::owned::{PlanClass, PlanDetail, Planned, ValueObservation};
use super::plan::{PlanView, Prepared};
use crate::bounded::boundary::{Bound, Predicate};
use crate::bounded::decode::construction::in_place::{InPlace, Session};
use crate::bounded::decode::construction::reclamation::{self, Reclaimed};
use crate::bounded::decode::construction::stable::QUANTUM;
use crate::bounded::decode::construction::{
    Custody, DecodeInput, InputClassOf, InputObservation, OwnedInitialized, Reduction,
};
use crate::bounded::decode::storage::{erase_newest, erase_work};
use crate::bounded::{
    Allocator, BoundedError, BoundedResult, Budget, Capped, Custodial, CustodySink, Encoded,
    Failure, Forfeit, Obligation, PermitsObserved, Places, ResourceBound, Resumable, Scan, Step,
    Unit, WriteWork, at, permit_bytes, reserved, widen,
};

/// Retained emission progress: the plan offset, header gaps passed, and
/// bytes emitted.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct EmitPosition {
    pub source: usize,
    pub gap: usize,
    pub written: usize,
    pub finished: bool,
}

places! {
    /// The places emission ([`Writer`], [`OwnedWriter`], and publication
    /// in place, [`Prepared::publish`]) charges, one term of [`emit_bound`]
    /// each.
    pub(crate) enum EmitPlace {
        /// Segments of the plan's bytes.
        Bytes,
        /// Header gaps passed.
        Boundaries,
        /// The plan's tail erased once publication in place has moved the
        /// encoding over its gaps ([`Prepared::publish`]).
        Erasure,
        Completion,
        /// A caller-owned output's initialization before it is written
        /// ([`Prepared::encode_owned`]).
        Initialization,
        /// A caller-owned output's storage, requested in its whole length
        /// and held by the encoding it publishes ([`Prepared::encode_owned`]).
        Output,
    }
}

/// An output's bytes initialized before it is written.
const INITIALIZED: Scan<EmitPlace> = Scan::new(EmitPlace::Initialization, 0);

/// Releasing an owned output ([`Prepared::encode_owned`]): one value and
/// the bytes dropping its published record ([`Encoded`]) rewrites, of a
/// permit within [`crate::bounded::PERMIT_BYTES`]. Admitted by the
/// acquisition before the storage is requested, and forfeited, never
/// refunded, when the request is refused or the allocation fails.
const fn encoded_released<P>() -> Unit<EmitPlace> {
    permit_bytes::<P>();
    Unit::written::<Encoded<P>>(EmitPlace::Output)
}

/// Emitting one segment: one value and at most a quantum of the plan's
/// bytes.
const SEGMENT: Capped<EmitPlace> = Capped::new(EmitPlace::Bytes, 1, QUANTUM as u64);

/// Passing one header gap.
const BOUNDARY: Unit<EmitPlace> = Unit::new(EmitPlace::Boundaries, 1, 0);

/// Completing the emission.
const COMPLETE: Unit<EmitPlace> = Unit::new(EmitPlace::Completion, 1, 0);

/// One admitted unit of emission.
enum Segment<'p> {
    /// A header gap passed; no bytes.
    Skip,
    /// At most a quantum of plan bytes, the next of the encoding.
    Bytes(&'p [u8]),
    /// Every byte was emitted; the emission is finished.
    Complete,
}

impl<'p> PlanView<'p> {
    /// The next unit of emission after `at`, its work admitted before `at`
    /// changes. A plan whose bytes do not account for its length is a
    /// terminal error.
    fn segment<B: Budget>(
        &self,
        at: &mut EmitPosition,
        b: &mut B,
    ) -> BoundedResult<Segment<'p>, B> {
        if let Some(&(start, skip)) = self.gaps.get(at.gap)
            && at.source == start
        {
            BOUNDARY.admit(b)?;
            at.source += skip;
            at.gap += 1;
            return Ok(Segment::Skip);
        }
        if at.source == self.bytes.len() {
            COMPLETE.admit(b)?;
            if at.written != self.len {
                return Err(BoundedError::PlanMismatch);
            }
            at.finished = true;
            return Ok(Segment::Complete);
        }
        let boundary = self.gaps.get(at.gap).map_or(self.bytes.len(), |gap| gap.0);
        // The segment ends at the next gap or the plan's end, never before
        // where emission stands, and spans at most a quantum.
        if Bound::new(Predicate::Payload, boundary).exceeded(b, at.source) {
            return Err(BoundedError::PlanMismatch);
        }
        let count = Bound::new(Predicate::Quantum, QUANTUM).clamp(b, boundary - at.source);
        let bytes = self
            .bytes
            .get(at.source..at.source + count)
            .ok_or(BoundedError::PlanMismatch)?;
        SEGMENT.admit(b, widen(count)?)?;
        at.source += count;
        at.written += count;
        Ok(Segment::Bytes(bytes))
    }
}

/// A step bound's driver: `step` run at most the steps `bound`, its
/// emission's, allows ([`ResourceBound::steps`]); an emission that does not
/// complete within them has diverged from its plan.
fn emit_within<T, B: Budget>(
    bound: ResourceBound,
    mut step: impl FnMut(&mut B) -> BoundedResult<Step<T>, B>,
    b: &mut B,
) -> BoundedResult<T, B> {
    let steps = bound.steps()?;
    for _ in 0..steps {
        match step(b)? {
            Step::Progress => {}
            Step::Complete(done) => return Ok(done),
            Step::Finished => return Err(BoundedError::PlanMismatch),
        }
    }
    Err(BoundedError::PlanMismatch)
}

impl<P> Prepared<P> {
    /// Publish the plan as its encoding in place: every segment of its
    /// bytes moved forward over the gaps before it, by the same segment
    /// routine and units as a [`Writer`], then the tail the encoding no
    /// longer reaches erased and dropped in admitted windows, then the gap
    /// records released, a release their arena's growth paid for. The
    /// encoding keeps the arena's allocation and permit. Nothing is
    /// allocated or copied out. Its bound is [`publish_bound`].
    ///
    /// # Errors
    /// The policy's refusal, which discards the plan and its storage with
    /// it; or [`BoundedError::PlanMismatch`] for a plan that does not
    /// complete within its steps.
    pub fn publish<B: Budget>(mut self, b: &mut B) -> BoundedResult<Encoded<P>, B> {
        let mut position = EmitPosition::default();
        let bound = publish_bound::<B::Refusal>(widen(self.len)?, widen(self.omitted())?)?;
        emit_within(bound, |b| self.publish_step(&mut position, b), b)
    }

    /// Advance in-place publication without discarding the plan on refusal.
    /// The caller retains both the plan and its emission position.
    pub(crate) fn publish_step<B: Budget>(
        &mut self,
        position: &mut EmitPosition,
        b: &mut B,
    ) -> BoundedResult<Step<Encoded<P>>, B> {
        if position.finished {
            return Ok(Step::Finished);
        }
        let (source, destination) = (position.source, position.written);
        // Every segment moved and every gap passed: what lies past the
        // encoding is bytes it was moved from. The source follows the end of
        // the plan down, so the emission still stands at it when it
        // completes.
        if source == self.bytes.len()
            && position.gap == self.gaps.len()
            && destination == self.len
            && self.omitted() != 0
        {
            let len = self.len;
            let items = &mut self.bytes.storage_mut().items;
            at(EmitPlace::Erasure, || erase_newest(items, len, b))?;
            position.source = items.len();
            return Ok(Step::Progress);
        }
        match self.view().segment(position, b)? {
            Segment::Skip => return Ok(Step::Progress),
            Segment::Bytes(bytes) => {
                let moved = bytes.len();
                self.bytes
                    .storage_mut()
                    .items
                    .copy_within(source..source + moved, destination);
                return Ok(Step::Progress);
            }
            Segment::Complete => {}
        }
        // The encoding carries the owner its bytes arena's acquisitions were
        // bound under: a plan holding a permit always names one.
        let owner = self.owner().ok_or(BoundedError::PlanMismatch)?;
        self.gaps.release();
        let storage = self.bytes.storage_mut();
        let permit = storage.permit.take().ok_or(BoundedError::PlanMismatch)?;
        Ok(Step::Complete(Encoded {
            bytes: core::mem::take(&mut storage.items),
            _permit: permit,
            owner,
        }))
    }

    /// One unit of writing the encoding into `output`, which must be exactly
    /// [`Self::len`] bytes, from `position`: a [`Writer`]'s step, for a
    /// holder that keeps the plan and the position itself.
    pub(crate) fn write_step<B: Budget>(
        &self,
        position: &mut EmitPosition,
        output: &mut [u8],
        b: &mut B,
    ) -> BoundedResult<Step<()>, B> {
        let plan = self.view();
        if output.len() != plan.len {
            return Err(BoundedError::OutputSize {
                measured: widen(plan.len)?,
                provided: widen(output.len())?,
            });
        }
        let start = position.written;
        Ok(match plan.segment(position, b)? {
            Segment::Skip => Step::Progress,
            Segment::Bytes(bytes) => {
                output
                    .get_mut(start..start + bytes.len())
                    .ok_or(BoundedError::PlanMismatch)?
                    .copy_from_slice(bytes);
                Step::Progress
            }
            Segment::Complete => Step::Complete(()),
        })
    }

    /// The work writing the encoding reports at most ([`emit_bound`]): what
    /// a caller admits for [`Self::encode_into`].
    ///
    /// # Errors
    /// [`BoundedError::Overflow`] when the bound does not fit in `u64`.
    pub fn write_work<R>(&self) -> Result<WriteWork, BoundedError<R>> {
        Ok(emit_bound::<R>(widen(self.len)?)?.work())
    }

    /// A writer of the encoding into `output`, which must be exactly
    /// [`Self::len`] bytes.
    pub fn writer<'p, 'o>(&'p self, output: &'o mut [u8]) -> Writer<'p, 'o, P> {
        Writer {
            plan: self,
            output,
            at: EmitPosition::default(),
        }
    }

    /// Write the encoding into `output`, which must be exactly
    /// [`Self::len`] bytes, by a [`Writer`] to its completion.
    ///
    /// # Errors
    /// [`BoundedError::OutputSize`] for a wrong-sized output, refused before
    /// anything is written; the policy's refusal; or
    /// [`BoundedError::PlanMismatch`] for a write that does not complete
    /// within its steps.
    pub fn encode_into<B: Budget>(&self, output: &mut [u8], b: &mut B) -> BoundedResult<(), B> {
        let mut writer = self.writer(output);
        let bound = emit_bound::<B::Refusal>(widen(self.len)?)?;
        emit_within(bound, |b| writer.step(b), b)
    }

    /// Write the encoding into storage of exactly [`Self::len`] bytes that
    /// this call requests from `a` and then allocates fallibly: the permit
    /// `a` grants is minted here for exactly that length and published with
    /// the bytes ([`Encoded`]). The storage's release is admitted before it
    /// is requested, held for the grant, forfeited if the request is
    /// refused, and spent at the grant, bound to the permit. The bytes are
    /// published only once complete; on every error the storage is freed
    /// and its permit released after it. Its bound is [`owned_emit_bound`].
    /// The call is the custody of its one acquisition, made and ended within
    /// it: a retry is a new acquisition.
    ///
    /// ```compile_fail,E0061
    /// use dcbor::bounded::{Allocator, Limits, prepare};
    /// let mut limits = Limits::unlimited();
    /// let prepared = prepare(&24u64, &mut limits).unwrap();
    /// let undersized = limits.allocate(1).unwrap();
    /// let _ = prepared.encode_owned(undersized, &mut limits);
    /// ```
    ///
    /// # Errors
    /// The policy's refusal ([`BoundedError::Refused`]), a physical
    /// allocation failure ([`BoundedError::Allocation`]), or the write's own
    /// errors ([`Self::encode_into`]).
    pub fn encode_owned<A: Allocator>(&self, a: &mut A) -> BoundedResult<Encoded<A::Permit>, A> {
        let len = widen(self.len)?;
        let owner = a.owner().map_err(BoundedError::Refused)?;
        let acquisition = a.acquisition(&owner).map_err(BoundedError::Refused)?;
        // Every exit settles the release, then ends the acquisition, once:
        // it ends with its physical outcome, before the write that follows.
        let release = match const { encoded_released::<A::Permit>() }.admit_held(
            a,
            Obligation::Release,
            &owner,
            acquisition.id(),
        ) {
            Ok(release) => release,
            Err(error) => {
                acquisition.end(a.performer());
                return Err(error);
            }
        };
        let permit = match at(EmitPlace::Output, || a.allocate(len)) {
            Ok(permit) => permit,
            Err(refusal) => {
                release.forfeit(Forfeit::AcquisitionRefused, None, a.performer());
                acquisition.end(a.performer());
                return Err(BoundedError::Refused(refusal));
            }
        };
        let id = A::permit_identity(&permit);
        release.spend(Some(id), a.performer());
        let mut bytes = Vec::new();
        let reservation = reserved(a, permit, acquisition.id(), || {
            bytes
                .try_reserve_exact(self.len)
                .map_err(|_| Forfeit::AcquisitionFailed)
        });
        acquisition.end(a.performer());
        let Ok((permit, ())) = reservation else {
            return Err(BoundedError::Allocation { bytes: len });
        };
        // The storage and its permit held together from the reservation on,
        // in the encoding that publishes them, whose fields drop the bytes
        // before the permit.
        let mut encoded = Encoded {
            bytes,
            _permit: permit,
            owner: owner.id(),
        };
        INITIALIZED.admit(a, len)?;
        encoded.bytes.resize(self.len, 0);
        self.encode_into(&mut encoded.bytes, a)?;
        Ok(encoded)
    }
}

/// A write of a plan into a caller's destination, retaining the plan borrow
/// and the exclusive destination borrow across suspension.
///
/// ```compile_fail,E0515
/// use dcbor::bounded::encoding::{Prepared, Writer};
/// fn escape<'a>(plan: Prepared<()>, output: &'a mut [u8]) -> Writer<'a, 'a, ()> {
///     plan.writer(output)
/// }
/// ```
///
/// ```compile_fail,E0506
/// use dcbor::bounded::encoding::Prepared;
/// fn overwrite(plan: &Prepared<()>, output: &mut [u8]) {
///     let writer = plan.writer(output);
///     output[0] = 0;
///     drop(writer);
/// }
/// ```
pub struct Writer<'p, 'o, P> {
    plan: &'p Prepared<P>,
    output: &'o mut [u8],
    at: EmitPosition,
}

impl<P> core::fmt::Debug for Writer<'_, '_, P> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Writer")
            .field("output", &self.output.len())
            .field("at", &self.at)
            .finish_non_exhaustive()
    }
}

impl<P> Writer<'_, '_, P> {
    /// The bytes written so far.
    pub fn emitted_prefix(&self) -> &[u8] {
        &self.output[..self.at.written]
    }

    pub fn position(&self) -> EmitPosition {
        self.at
    }

    /// One step. A wrong-sized destination or a plan the bytes do not match
    /// is a terminal error; the writer is finished after it.
    ///
    /// # Errors
    /// The policy's refusal, which retains all progress;
    /// [`BoundedError::OutputSize`]; or [`BoundedError::PlanMismatch`].
    pub fn step<B: Budget>(&mut self, b: &mut B) -> BoundedResult<Step<()>, B> {
        if self.at.finished {
            return Ok(Step::Finished);
        }
        let result = self.advance(b);
        if matches!(&result, Err(error) if !error.refused()) {
            self.at.finished = true;
        }
        result
    }

    fn advance<B: Budget>(&mut self, b: &mut B) -> BoundedResult<Step<()>, B> {
        self.plan.write_step(&mut self.at, self.output, b)
    }
}

/// A write's custody: none. It admits each unit as it writes it; the plan it
/// borrows is its owner's to report (`&Prepared`'s traversal), and the
/// destination is the caller's memory.
impl<P> Custodial<P> for Writer<'_, '_, P> {
    fn observe_custody(&mut self, _: &mut dyn CustodySink<P>) -> PermitsObserved {
        PermitsObserved::Complete
    }
}

impl<P, B: Budget> Resumable<B> for Writer<'_, '_, P> {
    type Output = ();
    type Error = BoundedError<B::Refusal>;
    type Position = EmitPosition;

    fn step(&mut self, b: &mut B) -> BoundedResult<Step<()>, B> {
        Writer::step(self, b)
    }

    fn position(&mut self) -> EmitPosition {
        Writer::position(self)
    }
}

/// The [`ResourceBound`] of publishing in place ([`Prepared::publish`]) a
/// completed plan of `len` encoded bytes whose gaps omit `omitted` more:
/// [`emit_bound`]'s terms, and the omitted bytes' tail erased in windows of
/// at most a quantum.
///
/// # Errors
/// [`BoundedError::Overflow`] when a quantity does not fit in `u64`.
pub fn publish_bound<R>(len: u64, omitted: u64) -> Result<ResourceBound, BoundedError<R>> {
    EmitTerms::published::<R>(len, omitted)?.bound()
}

/// The [`ResourceBound`] of emitting a completed plan of `len` bytes, by a
/// [`Writer`] or an [`OwnedWriter`], which share one segment routine with
/// publication in place ([`publish_bound`]): each byte reported once, in segments of at most a
/// quantum; a segment never crosses a header gap, so each gap ends at most
/// one segment early and is passed in its own unit; completion one value.
/// Every map whose head waits for its count has a head of at least one byte
/// and one gap, so a plan of `len` bytes has at most `len` gaps. Emission
/// allocates nothing and retains nothing.
///
/// # Errors
/// [`BoundedError::Overflow`] when a quantity does not fit in `u64`.
pub fn emit_bound<R>(len: u64) -> Result<ResourceBound, BoundedError<R>> {
    EmitTerms::of::<R>(len)?.bound()
}

/// The [`ResourceBound`] of [`Prepared::encode_owned`] of a completed plan
/// of `len` bytes under a policy granting permits of `P`: [`emit_bound`]'s
/// terms, and the output's: its release admitted, then its storage of `len`
/// bytes requested once, held while it is written, and retained by the
/// encoding it publishes.
///
/// # Errors
/// [`BoundedError::Overflow`] when a quantity does not fit in `u64`.
pub fn owned_emit_bound<P, R>(len: u64) -> Result<ResourceBound, BoundedError<R>> {
    EmitTerms::owned::<P, R>(len)?.bound()
}

/// The terms [`emit_bound`] sums, one per [`EmitPlace`].
struct EmitTerms {
    bytes: WriteWork,
    boundaries: WriteWork,
    /// The plan's tail: none but for a publication in place.
    erasure: WriteWork,
    completion: WriteWork,
    initialization: WriteWork,
    /// The owned output's storage: none for a borrowed write or a
    /// publication in place.
    output: ResourceBound,
}

impl EmitTerms {
    /// The terms of emitting a plan of `len` bytes.
    fn of<R>(len: u64) -> Result<Self, BoundedError<R>> {
        Ok(Self {
            bytes: SEGMENT.covering(len, len)?,
            boundaries: BOUNDARY.times(len)?,
            erasure: WriteWork::default(),
            completion: COMPLETE.times(1)?,
            initialization: INITIALIZED.units(1, len)?,
            output: ResourceBound::default(),
        })
    }

    /// The terms of [`Prepared::publish`] of a plan of `len` encoded bytes
    /// whose gaps omit `omitted` more.
    fn published<R>(len: u64, omitted: u64) -> Result<Self, BoundedError<R>> {
        Ok(Self {
            erasure: erase_work(omitted, 0)?,
            ..Self::of(len)?
        })
    }

    /// The terms of [`Prepared::encode_owned`] of a plan of `len` bytes
    /// under a policy granting permits of `P`.
    fn owned<P, R>(len: u64) -> Result<Self, BoundedError<R>> {
        let output = encoded_released::<P>()
            .bound()
            .checked_then(ResourceBound {
                allocated: len,
                peak: len,
                retained: len,
                ..ResourceBound::default()
            })
            .ok_or(BoundedError::Overflow)?;
        Ok(Self {
            output,
            ..Self::of(len)?
        })
    }
}

impl Places for EmitTerms {
    type Place = EmitPlace;

    fn term(&self, place: EmitPlace) -> ResourceBound {
        match place {
            EmitPlace::Bytes => ResourceBound::of_work(self.bytes),
            EmitPlace::Boundaries => ResourceBound::of_work(self.boundaries),
            EmitPlace::Erasure => ResourceBound::of_work(self.erasure),
            EmitPlace::Completion => ResourceBound::of_work(self.completion),
            EmitPlace::Initialization => ResourceBound::of_work(self.initialization),
            EmitPlace::Output => self.output,
        }
    }
}

/// What one step of an [`OwnedWriter`] reached.
#[derive(Debug, PartialEq, Eq)]
pub enum OwnedEmitStep<'w> {
    /// A header gap was passed; no bytes.
    Progress,
    /// The next at most a quantum of the encoding, borrowed from the plan.
    Chunk(&'w [u8]),
    /// Every byte was emitted; later steps return `Finished`.
    Complete,
    /// The emission completed, or failed terminally, earlier.
    Finished,
}

/// Emission of an owned plan in chunks borrowed from the plan itself: nothing
/// is copied or allocated, and the caller's sink consumes each chunk before
/// the next step. Dropping the writer, on any thread, retires the plan record
/// to the scope queue.
pub struct OwnedWriter<'s, I: DecodeInput<A>, T: InPlace<A>, A: Allocator> {
    record: OwnedInitialized<'s, Planned<'s, I, T, A>, A>,
    at: EmitPosition,
}

/// Emission progress together with the plan record's retained custody.
/// Completing emission does not release the plan or its source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct OwnedEmitPosition<N, O> {
    pub emission: EmitPosition,
    pub plan: PlanDetail<N, O>,
}

/// What an emission's cleanup admits: its plan record's class, marked as an
/// emission's, so a plan record at an emission boundary is never one class
/// with one at a preparation boundary, whose operation's cleanup differs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[non_exhaustive]
pub struct EmitClass<D, C>(pub PlanClass<D, C>);

/// What a writer holds: its position ([`OwnedWriter::position`]).
impl<I: DecodeInput<A>, T: InPlace<A>, A: Allocator> Custody for OwnedWriter<'_, I, T, A> {
    type Observation = OwnedEmitPosition<InputObservation<I, A>, ValueObservation<T, A>>;

    fn observe(&mut self) -> Self::Observation {
        self.position()
    }
}

impl<N, O> OwnedEmitPosition<N, O> {
    /// An emission's class ([`EmitClass`]).
    pub fn class<D, S>(&self) -> EmitClass<D::Class, S::Class>
    where
        D: Reduction<Observation = N>,
        S: Reduction<Observation = O>,
    {
        EmitClass(self.plan.class::<D, S>())
    }
}

/// An emission's class is its position's ([`OwnedEmitPosition::class`]).
impl<I: DecodeInput<A>, T: InPlace<A>, A: Allocator> Reduction for OwnedWriter<'_, I, T, A>
where
    Session<T::State>: Reduction,
{
    type Class = EmitClass<InputClassOf<I, A>, <Session<T::State> as Reduction>::Class>;

    fn class(position: &Self::Observation) -> Self::Class {
        position.class::<I::State, Session<T::State>>()
    }
}

impl<'s, I: DecodeInput<A>, T: InPlace<A>, A: Allocator> OwnedWriter<'s, I, T, A> {
    pub(super) fn new(record: OwnedInitialized<'s, Planned<'s, I, T, A>, A>) -> Self {
        Self {
            record,
            at: EmitPosition::default(),
        }
    }

    /// The emission's progress and its plan record observed. `&mut self`
    /// excludes every borrowed chunk meanwhile; nothing is changed, admitted
    /// or allocated.
    pub fn position(
        &mut self,
    ) -> OwnedEmitPosition<InputObservation<I, A>, ValueObservation<T, A>> {
        OwnedEmitPosition {
            emission: self.at,
            plan: Planned::detail(&mut self.record.destination(), None),
        }
    }

    /// One step. A plan whose bytes do not account for its length is a
    /// terminal error; the writer is finished after it.
    ///
    /// # Errors
    /// The policy's refusal, which retains all progress, or
    /// [`BoundedError::PlanMismatch`].
    pub fn step<B: Budget>(&mut self, b: &mut B) -> BoundedResult<OwnedEmitStep<'_>, B> {
        if self.at.finished {
            return Ok(OwnedEmitStep::Finished);
        }
        let result = match self.record.value().plan() {
            Some(plan) => plan.segment(&mut self.at, b),
            None => Err(BoundedError::PlanMismatch),
        };
        if matches!(&result, Err(error) if !error.refused()) {
            self.at.finished = true;
        }
        Ok(match result? {
            Segment::Skip => OwnedEmitStep::Progress,
            Segment::Bytes(bytes) => OwnedEmitStep::Chunk(bytes),
            Segment::Complete => OwnedEmitStep::Complete,
        })
    }

    /// Operation-local cleanup of the plan and its source value, the cleanup
    /// capability minted here over `a`.
    ///
    /// # Errors
    /// The policy's refusal of a cleanup unit, which changes nothing.
    pub fn reclaim_step(slot: &mut Option<Self>, a: &mut A) -> BoundedResult<Reclaimed, A> {
        let at = slot
            .as_ref()
            .map_or(EmitPosition::default(), |writer| writer.at);
        reclamation::with_cleanup(a, |cleanup| {
            reclamation::reclaim_within(
                slot,
                cleanup,
                |writer| writer.record,
                |record| Self { record, at },
                OwnedInitialized::reclaim_under,
            )
        })
    }
}

/// The writer's custody: the plan record it emits from. Emission position is
/// no custody: completing the emission releases nothing. Read-only.
impl<I: DecodeInput<A>, T: InPlace<A>, A: Allocator> Custodial<A::Permit>
    for OwnedWriter<'_, I, T, A>
{
    fn observe_custody(&mut self, sink: &mut dyn CustodySink<A::Permit>) -> PermitsObserved {
        self.record.observe_custody(sink)
    }
}

/// Kani harnesses of the emission's whole-operation bound (register item 4):
/// compiled only by `cargo kani`.
#[cfg(kani)]
mod proofs;

#[cfg(test)]
mod tests;
