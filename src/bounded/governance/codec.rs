//! Consumer serialization ownership over the existing codec and accounting core.

use core::ptr::NonNull;

use super::{Cancellation, Ceilings, GovernedPermit, LimitRefusal, OperationBudget};
use crate::ByteString;
use crate::bounded::decode::construction::in_place::{InPlace, Transferable};
use crate::bounded::decode::construction::reclamation::with_cleanup;
use crate::bounded::decode::construction::{
    Borrowed, DecodeInput, DecodeOwner, InputAcquisition, InputBorrow, OwnedInitialized, Reclaimed,
    TypedDecoder, TypedValue,
};
use crate::bounded::decode::project::{Check, Checked, Project, check_bound};
use crate::bounded::decode::{self, DecodeError};
use crate::bounded::encoding::{
    EmitPosition, Instruction, Preparation, Prepared, TransferableSchema,
};
use crate::bounded::{self, BoundedError, ResourceBound, Resumable, Schema, Step, WriteWork};

/// A type constructible and reclaimable by governed decoding.
///
/// Implementations follow automatically from the codec's construction traits,
/// including derived bindings. This trait adds no second decoding contract.
pub trait Decodable: Transferable<OperationBudget> + 'static {}

impl<T: Transferable<OperationBudget> + 'static> Decodable for T {}

/// Canonical bytes owning their governed allocation until destruction.
///
/// Borrow bytes for hashing, transmission or persistence. Ownership cannot be
/// separated from the reservation, and destruction releases both together.
pub struct Encoded {
    inner: bounded::Encoded<GovernedPermit>,
}

impl AsRef<[u8]> for Encoded {
    fn as_ref(&self) -> &[u8] {
        self.inner.as_ref()
    }
}

impl core::fmt::Debug for Encoded {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Encoded")
            .field("len", &self.as_ref().len())
            .finish_non_exhaustive()
    }
}

/// A typed value owning its input, construction and reclamation scope.
///
/// The value may outlive the serialization scope that constructed it. Its
/// destructor uses the codec's terminal cleanup, including after cancellation.
/// Domain validation borrows [`Self::value`]; a validated application wrapper
/// retains this owner. Validation itself is application work, outside codec
/// accounting. An application may share the complete owner with `Arc`; that
/// control block is application storage.
///
/// Mutation cannot replace storage behind the retained custody:
///
/// ```compile_fail,E0599
/// use dcbor::bounded::governance::Decoded;
/// fn replace(decoded: &mut Decoded<String>) {
///     decoded.value_mut().clear();
/// }
/// ```
///
/// Nor can the value be extracted from its cleanup owner:
///
/// ```compile_fail,E0599
/// use dcbor::bounded::governance::Decoded;
/// fn extract(decoded: Decoded<String>) -> String {
///     decoded.into_inner()
/// }
/// ```
///
/// It may lend a part `P` of the value alone, and own the whole
/// ([`Retained::try_map`]).
pub type Decoded<T, P = T> = Retained<'static, ByteString, T, P>;

/// A governed result retaining the caller's immutable frame without copying it.
///
/// ```compile_fail,E0502
/// use dcbor::bounded::{Ceilings, governance::Governor};
/// let mut scope = Governor::new(Ceilings::UNLIMITED).serialization(Ceilings::UNLIMITED);
/// let mut frame = vec![0];
/// let value = scope.decode_borrowed::<u64>(&frame).unwrap();
/// frame.clear();
/// assert_eq!(*value.value(), 0);
/// ```
pub type BorrowedDecoded<'input, T, P = T> = Retained<'input, Borrowed<'input>, T, P>;

/// The input record and its constructed value share one cleanup owner, which
/// lends `P`: the value, or the part of it chosen by [`Self::try_map`].
pub struct Retained<'s, I: DecodeInput<OperationBudget>, T: Decodable, P: ?Sized = T> {
    /// Into the value `inner` owns, or into static data.
    part: NonNull<P>,
    inner: TypedValue<'s, I, T, OperationBudget>,
}

// SAFETY: `part` is only ever read, as the `&P` that `value` lends, so moving
// the owner to another thread moves its record, which `TypedValue: Send`
// allows, and a `&P`, which `P: Sync` allows.
unsafe impl<'s, I: DecodeInput<OperationBudget>, T: Decodable, P: ?Sized + Sync> Send
    for Retained<'s, I, T, P>
where
    TypedValue<'s, I, T, OperationBudget>: Send,
{
}

// SAFETY: as for `Send`: sharing the owner shares its record and a `&P`.
unsafe impl<'s, I: DecodeInput<OperationBudget>, T: Decodable, P: ?Sized + Sync> Sync
    for Retained<'s, I, T, P>
where
    TypedValue<'s, I, T, OperationBudget>: Sync,
{
}

impl<'s, I: DecodeInput<OperationBudget>, T: Decodable> Retained<'s, I, T> {
    fn new(inner: TypedValue<'s, I, T, OperationBudget>) -> Self {
        Self {
            part: NonNull::from(inner.value()),
            inner,
        }
    }
}

impl<'s, I: DecodeInput<OperationBudget>, T: Decodable, P: ?Sized> Retained<'s, I, T, P> {
    /// Borrow the value, or its chosen part, while its storage ownership
    /// remains attached.
    pub fn value(&self) -> &P {
        // SAFETY: `part` was made from a reference into the value or to static
        // data (`new`, `try_map`). The value lies in the record `inner` owns,
        // which moving `inner` never moves, and is neither written nor
        // released until `inner` is dropped, which this borrow of the owner
        // excludes. Nothing else lends the value, so no interior mutation can
        // retire what `part` names.
        unsafe { self.part.as_ref() }
    }

    /// Lend only the part of the value that `choose` returns. The owner and
    /// everything it holds stay whole, so a part can be queued, moved to
    /// another task and released exactly as the value it belongs to.
    ///
    /// # Errors
    /// The owner unchanged, when `choose` returns `None`.
    ///
    /// ```
    /// use dcbor::bounded::{Ceilings, governance::Governor};
    /// let governor = Governor::new(Ceilings::UNLIMITED);
    /// let mut scope = governor.serialization(Ceilings::UNLIMITED);
    /// let list = scope.decode::<Vec<u64>>(&[0x82, 1, 2]).unwrap();
    /// let list = list.try_map(|list| list.get(2)).unwrap_err();
    /// let last = list.try_map(|list| list.last()).unwrap();
    /// assert_eq!(*last.value(), 2);
    /// ```
    ///
    /// A part cannot be one the value does not own:
    ///
    /// ```compile_fail
    /// use dcbor::bounded::governance::Decoded;
    /// fn swap<'a>(decoded: Decoded<u64>, other: &'a u64) -> Decoded<u64> {
    ///     decoded.try_map(|_| Some(other)).unwrap()
    /// }
    /// ```
    ///
    /// nor outlive its owner's borrow:
    ///
    /// ```compile_fail,E0505
    /// use dcbor::bounded::governance::Decoded;
    /// fn dangle(decoded: Decoded<Vec<u64>, u64>) {
    ///     let part = decoded.value();
    ///     drop(decoded);
    ///     assert_eq!(*part, 0);
    /// }
    /// ```
    pub fn try_map<Q: ?Sized>(
        self,
        choose: impl FnOnce(&P) -> Option<&Q>,
    ) -> Result<Retained<'s, I, T, Q>, Self> {
        match choose(self.value()).map(NonNull::from) {
            Some(part) => Ok(Retained {
                part,
                inner: self.inner,
            }),
            None => Err(self),
        }
    }

    /// The exact validated input of the whole value, for forwarding or
    /// commitment verification.
    pub fn encoded(&self) -> &[u8] {
        self.inner.bytes()
    }
}

impl<I: DecodeInput<OperationBudget>, T: Decodable, P: ?Sized> core::fmt::Debug
    for Retained<'_, I, T, P>
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Decoded")
            .field("len", &self.encoded().len())
            .finish_non_exhaustive()
    }
}

/// A document checked as a `T` ([`Serialization::inspect`],
/// [`Serialization::start_inspect`]): its arena,
/// owning its governed permit until destruction, over the caller's
/// immutable input.
///
/// The input stays borrowed while the inspection lives:
///
/// ```compile_fail,E0502
/// use dcbor::bounded::{Ceilings, governance::Governor};
/// let mut scope = Governor::new(Ceilings::UNLIMITED).serialization(Ceilings::UNLIMITED);
/// let mut frame = vec![0];
/// let inspected = scope.inspect::<u64>(&frame).unwrap();
/// frame.clear();
/// assert_eq!(inspected.view(), 0);
/// ```
pub struct Inspected<'input, T> {
    document: decode::Document<'input, GovernedPermit>,
    checked: core::marker::PhantomData<fn() -> T>,
}

impl<'input, T: Project> Inspected<'input, T> {
    /// The checked value's view, borrowing the input.
    pub fn view(&self) -> T::View<'_, 'input> {
        T::view(Checked::__part(self.document.root()))
    }

    /// The exact validated input, for forwarding or commitment verification.
    pub fn encoded(&self) -> &'input [u8] {
        self.document.root().encoded()
    }
}

/// An inspected item is encoded as the bytes it was read from, neither
/// constructed nor encoded again: a router places what it checked in an
/// envelope, or forwards it alone, byte for byte. `T` stays in the envelope's
/// type, so an item checked as another type does not take its place, and
/// nothing but the check makes one ([`Serialization::inspect`]).
///
/// ```
/// use dcbor::bounded::{Ceilings, governance::Governor};
/// let governor = Governor::new(Ceilings::UNLIMITED);
/// let mut scope = governor.serialization(Ceilings::UNLIMITED);
/// let inspected = scope.inspect::<Vec<u64>>(&[0x82, 1, 2]).unwrap();
/// let envelope = [inspected];
/// assert_eq!(scope.encode(&envelope).unwrap().as_ref(), [0x81, 0x82, 1, 2]);
/// ```
impl<T> Schema for Inspected<'_, T> {
    fn instruction(&self, index: usize) -> Instruction<'_> {
        match index {
            0 => Instruction::Bytes(self.document.root().encoded()),
            _ => Instruction::End,
        }
    }
}

// SAFETY: references: one, into the immutable input the inspection borrows
// for its whole life, read through its arena, plain data it owns. cursors:
// none, no instruction is `Entries`. recursion: none, no instruction is a
// child.
unsafe impl<T> TransferableSchema for Inspected<'_, T> {}

impl<T> core::fmt::Debug for Inspected<'_, T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Inspected")
            .field("len", &self.document.root().encoded().len())
            .finish_non_exhaustive()
    }
}

/// Observed codec usage, without exposing accounting or permit machinery.
///
/// Cleanup is included in `work` but does not consume foreground authority.
/// Released storage does not refund `requested`. Components are sampled
/// independently; cross-thread destruction may advance cleanup and release
/// storage during observation. Read after joining workers for settled totals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Usage {
    pub work: WriteWork,
    pub cleanup: WriteWork,
    pub requested: u64,
    pub live: u64,
    pub peak: u64,
}

/// A serialization scope with one immutable lifetime authorization.
///
/// Every call uses the same accounting authority. Encoding, decoding and their
/// cleanup are library operations; callers neither implement budget traits nor
/// calculate admission costs. Results retain their allocation ownership when
/// this scope ends. The scope is driven by one worker at a time, while other
/// scopes of its governor may run concurrently.
pub struct Serialization {
    budget: OperationBudget,
}

impl Serialization {
    pub(super) fn new(mut budget: OperationBudget) -> Self {
        budget.unscheduled();
        budget.contention = super::Contention::Wait;
        Self { budget }
    }

    /// Begin one resumed step: a fresh scheduler quantum, contention
    /// returned to the caller rather than waited on.
    fn scheduled(&mut self) {
        self.budget.contention = super::Contention::Suspend;
        self.budget.turn();
    }

    /// End a resumed operation: later calls wait on contention, unscheduled.
    fn unscheduled(&mut self) {
        self.budget.unscheduled();
        self.budget.contention = super::Contention::Wait;
    }

    /// Encode using this scope's remaining authority and its group's policy.
    ///
    /// # Errors
    ///
    /// Returns codec or policy failure. Partial output is released; work already
    /// consumed remains charged. Contention waits at the uncommitted admission,
    /// preserving the codec's state; no codec call is restarted.
    pub fn encode<T: Schema + ?Sized>(
        &mut self,
        value: &T,
    ) -> Result<Encoded, BoundedError<LimitRefusal>> {
        bounded::encode(value, &mut self.budget).map(|inner| Encoded { inner })
    }

    /// Prepare `value`'s encoding for a destination the caller owns: its exact
    /// length and its one write ([`Plan`]), both charged to this scope.
    ///
    /// # Errors
    /// Preparation can fail on schema, allocation or policy refusal.
    pub fn prepare<T: Schema + ?Sized>(
        &mut self,
        value: &T,
    ) -> Result<Plan<'_>, BoundedError<LimitRefusal>> {
        let plan = bounded::prepare(value, &mut self.budget)?;
        Ok(Plan {
            plan,
            serialization: self,
        })
    }

    /// Begin a transferable preparation without inspecting the source.
    ///
    /// The source and this authority remain borrowed until the handle is
    /// dropped or its plan is taken.
    pub fn start_prepare<'scope, 'value>(
        &'scope mut self,
        value: &'value dyn TransferableSchema,
    ) -> Preparing<'scope, 'value> {
        Preparing {
            planning: Planning::new(value),
            stage: PrepareStage::Plan,
            serialization: Some(self),
        }
    }

    /// Begin a transferable encoding without inspecting or copying the source.
    ///
    /// The source and this authority remain borrowed until the handle is dropped.
    pub fn start_encode<'scope, 'value>(
        &'scope mut self,
        value: &'value dyn TransferableSchema,
    ) -> Encoding<'scope, 'value> {
        Encoding {
            planning: Planning::new(value),
            position: EmitPosition::default(),
            stage: EncodeStage::Plan,
            serialization: self,
        }
    }

    /// Decode under the type's wire profile using this scope's remaining authority.
    ///
    /// # Errors
    ///
    /// Returns invalid-input, construction or policy failure. The engine
    /// releases partial construction before returning; successful output owns
    /// its input independently of the borrowed `input`.
    pub fn decode<T: Decodable>(
        &mut self,
        input: &[u8],
    ) -> Result<Decoded<T>, DecodeError<LimitRefusal>> {
        self.start_decode(input).finish()
    }

    /// Decode directly from a caller-held frame. The borrow lasts through
    /// result release. Field storage is determined by each field's binding.
    ///
    /// # Errors
    /// Same refusal and cleanup contract as [`Self::decode`].
    pub fn decode_borrowed<'input, T: Decodable>(
        &mut self,
        input: &'input [u8],
    ) -> Result<BorrowedDecoded<'input, T>, DecodeError<LimitRefusal>> {
        self.start_decode_borrowed(input).finish()
    }

    /// Begin a resumable decode that never allocates an input copy.
    pub fn start_decode_borrowed<'scope, 'input, T: Decodable>(
        &'scope mut self,
        input: &'input [u8],
    ) -> BorrowedDecoding<'scope, 'input, T> {
        Decoder::new(self, input)
    }

    /// Begin decoding without acquiring storage or inspecting the input.
    ///
    /// The continuation exclusively borrows this authority until it is dropped.
    /// Every resume retains prior admissions and uses the same lifetime ceilings.
    pub fn start_decode<'scope, 'input, T: Decodable>(
        &'scope mut self,
        input: &'input [u8],
    ) -> Decoding<'scope, 'input, T> {
        Decoder::new(self, input)
    }

    /// Inspect `input` as a `T` without constructing it: parse under `T`'s
    /// wire profile (`InPlace::WIRE`, as [`Self::decode`] does), then check
    /// the document against `T`'s rule
    /// ([`Project::rule`](decode::project::Project::rule)), both under this
    /// scope's remaining authority. The result owns the parsed document's
    /// arena and lends `T`'s view, its text and byte fields borrowing `input`,
    /// with no copy and no construction; what a router reads before it
    /// constructs or forwards.
    ///
    /// # Errors
    ///
    /// Returns invalid-input or policy failure, as [`Self::decode`] does. A
    /// refused check releases the document before returning.
    pub fn inspect<'input, T>(
        &mut self,
        input: &'input [u8],
    ) -> Result<Inspected<'input, T>, DecodeError<LimitRefusal>>
    where
        T: Project + InPlace<OperationBudget>,
    {
        self.start_inspect(input).finish()
    }

    /// Begin an inspection ([`Self::inspect`]) without reading the input.
    pub fn start_inspect<'scope, 'input, T>(
        &'scope mut self,
        input: &'input [u8],
    ) -> Inspecting<'scope, 'input, T>
    where
        T: Project + InPlace<OperationBudget>,
    {
        Inspecting {
            input,
            parser: decode::cursor::Decoder::new(input, T::WIRE),
            document: None,
            check: Check::root(T::rule()),
            stage: InspectStage::Parse,
            remaining: None,
            serialization: self,
            checked: core::marker::PhantomData,
        }
    }

    /// The lifetime ceilings selected when this scope was created.
    pub fn ceilings(&self) -> Ceilings {
        self.budget.ceilings()
    }

    /// Observe this scope's work and storage, including its results' cleanup.
    pub fn usage(&self) -> Usage {
        Usage {
            work: self.budget.used(),
            cleanup: self.budget.cleanup_used(),
            requested: self.budget.requested_bytes(),
            live: self.budget.live_bytes(),
            peak: self.budget.peak_bytes(),
        }
    }

    /// Cancel this scope's foreground operations from any thread.
    pub fn cancellation(&self) -> Cancellation {
        self.budget.cancellation()
    }

    /// Tighten this scope's foreground deadline; cleanup remains authorized.
    ///
    /// A later instant cannot extend an existing deadline.
    #[cfg(feature = "std")]
    pub fn deadline(&mut self, at: std::time::Instant) {
        self.budget.tighten_deadline(at);
    }
}

/// The outcome of one bounded continuation step.
#[derive(Debug)]
#[must_use]
pub enum Progress<T> {
    /// A unit completed; call `resume` to advance the retained operation.
    Advanced,
    /// Admission refused; the operation and its pending admission are retained.
    Suspended(LimitRefusal),
    /// The complete result, published exactly once.
    Complete(T),
    /// Cancellation cleanup completed.
    Cancelled,
    /// Cleanup after a previously returned terminal error completed.
    Failed,
    /// The operation already published or finished cleanup.
    Finished,
}

// Only the acquisition and its bound differ. Copied inputs have a static
// record lifetime; borrowed records cannot outlive the source slice.
pub trait Source<'input, 's>: DecodeInput<OperationBudget> + Sized + 's {
    type Acquisition: Resumable<
            OperationBudget,
            Output = OwnedInitialized<'s, Self, OperationBudget>,
            Error = BoundedError<LimitRefusal>,
        >;
    fn acquire(owner: &DecodeOwner<'s, OperationBudget>, input: &'input [u8]) -> Self::Acquisition;
    fn bound<T: Decodable>(len: u64) -> Result<ResourceBound, BoundedError<LimitRefusal>>;
}

impl<'input> Source<'input, 'static> for ByteString {
    type Acquisition = InputAcquisition<'input, 'static, OperationBudget>;

    fn acquire(
        owner: &DecodeOwner<'static, OperationBudget>,
        input: &'input [u8],
    ) -> Self::Acquisition {
        owner.copy_input(input)
    }

    fn bound<T: Decodable>(len: u64) -> Result<ResourceBound, BoundedError<LimitRefusal>> {
        decode::decode_typed_bound::<T, OperationBudget, _>(len)
    }
}

impl<'input> Source<'input, 'input> for Borrowed<'input> {
    type Acquisition = InputBorrow<'input, OperationBudget>;

    fn acquire(
        owner: &DecodeOwner<'input, OperationBudget>,
        input: &'input [u8],
    ) -> Self::Acquisition {
        owner.borrow_input(input)
    }

    fn bound<T: Decodable>(len: u64) -> Result<ResourceBound, BoundedError<LimitRefusal>> {
        decode::decode_borrowed_bound::<T, OperationBudget, _>(len)
    }
}

#[expect(
    clippy::large_enum_variant,
    reason = "one stage is held at a time, in the caller's handle; boxing the decoder would \
              allocate storage no policy admits"
)]
enum DecodeStage<'input, 's, I: Source<'input, 's>, T: Decodable> {
    Initialize(&'input [u8]),
    Acquire(I::Acquisition),
    Construct(TypedDecoder<'s, I, T, OperationBudget>),
    Publish(Option<Retained<'s, I, T>>),
    Cleanup(Stop),
    Finished,
}

#[derive(Clone, Copy)]
enum Stop {
    Cancelled,
    Failed,
}

impl Stop {
    fn progress<T>(self) -> Progress<T> {
        match self {
            Self::Cancelled => Progress::Cancelled,
            Self::Failed => Progress::Failed,
        }
    }
}

/// Retained typed decoding bound to one serialization authority.
///
/// The input stays immutably borrowed while acquisition can read it. Successful
/// output owns its copied input. Dropping this handle retires partial records
/// before releasing the scope owner, whose terminal drain guarantees cleanup.
///
/// The authority cannot be replaced while an operation is retained:
///
/// ```compile_fail,E0506
/// use dcbor::bounded::{Ceilings, governance::Governor};
/// let governor = Governor::new(Ceilings::UNLIMITED);
/// let mut scope = governor.serialization(Ceilings::UNLIMITED);
/// let mut decoding = scope.start_decode::<u64>(&[0]);
/// scope = governor.serialization(Ceilings::UNLIMITED);
/// let _ = decoding.resume();
/// ```
///
/// Acquisition keeps its input immutable:
///
/// ```compile_fail,E0502
/// use dcbor::bounded::{Ceilings, governance::Governor};
/// let governor = Governor::new(Ceilings::UNLIMITED);
/// let mut scope = governor.serialization(Ceilings::UNLIMITED);
/// let mut input = vec![0];
/// let mut decoding = scope.start_decode::<u64>(&input);
/// input[0] = 1;
/// let _ = decoding.resume();
/// ```
pub type Decoding<'scope, 'input, T> = Decoder<'scope, 'input, 'static, ByteString, T>;

/// A continuation that retains a borrow through construction and publication.
pub type BorrowedDecoding<'scope, 'input, T> = Decoder<'scope, 'input, 'input, Borrowed<'input>, T>;

/// The shared continuation for owned and borrowed acquisition.
#[must_use]
pub struct Decoder<'scope, 'input, 's, I: Source<'input, 's>, T: Decodable> {
    // Records retire before the owner is released, including on unwinding.
    stage: DecodeStage<'input, 's, I, T>,
    remaining: Option<u64>,
    owner: DecodeOwner<'s, OperationBudget>,
    serialization: &'scope mut Serialization,
}

impl<'scope, 'input, 's, I: Source<'input, 's>, T: Decodable> Decoder<'scope, 'input, 's, I, T> {
    fn new(serialization: &'scope mut Serialization, input: &'input [u8]) -> Self {
        Self {
            stage: DecodeStage::Initialize(input),
            remaining: None,
            owner: DecodeOwner::new(),
            serialization,
        }
    }

    fn finish(mut self) -> Result<Retained<'s, I, T>, DecodeError<LimitRefusal>> {
        loop {
            match self.advance() {
                Ok(Progress::Advanced) => {}
                Ok(Progress::Complete(value)) => return Ok(value),
                Err(error) => {
                    self.stage = DecodeStage::Cleanup(Stop::Failed);
                    while matches!(self.advance(), Ok(Progress::Advanced)) {}
                    return Err(error);
                }
                Ok(_) => return Err(BoundedError::PlanMismatch.into()),
            }
        }
    }

    /// Observe the original authority, including retained storage.
    pub fn usage(&self) -> Usage {
        self.serialization.usage()
    }

    /// Irreversibly retire partial construction and begin cleanup.
    ///
    /// Call `resume` to drain in steps, or drop the handle for terminal cleanup.
    pub fn cancel(&mut self) {
        if !matches!(self.stage, DecodeStage::Cleanup(_) | DecodeStage::Finished) {
            self.stage = DecodeStage::Cleanup(Stop::Cancelled);
        }
    }

    /// Advance one engine step under a fresh, fixed scheduler quantum.
    ///
    /// A new quantum never changes lifetime authority. Admission contention
    /// returns immediately with the same continuation retained.
    ///
    /// # Errors
    ///
    /// Invalid input or an engine failure irreversibly enters cleanup. Subsequent
    /// calls drain cleanup and cannot restart construction or publish a value.
    pub fn resume(&mut self) -> Result<Progress<Retained<'s, I, T>>, DecodeError<LimitRefusal>> {
        if matches!(self.stage, DecodeStage::Finished) {
            return Ok(Progress::Finished);
        }
        self.serialization.scheduled();
        match self.advance() {
            Err(DecodeError::Resource(BoundedError::Refused(reason)))
                if reason.recovery() != bounded::Recovery::Stop =>
            {
                Ok(Progress::Suspended(reason))
            }
            Err(error) => {
                self.stage = DecodeStage::Cleanup(Stop::Failed);
                Err(error)
            }
            result => result,
        }
    }

    fn advance(&mut self) -> Result<Progress<Retained<'s, I, T>>, DecodeError<LimitRefusal>> {
        if !matches!(self.stage, DecodeStage::Cleanup(_) | DecodeStage::Finished) {
            if let DecodeStage::Initialize(input) = &self.stage
                && self.remaining.is_none()
            {
                let len = u64::try_from(input.len()).map_err(|_| BoundedError::Overflow)?;
                self.remaining = Some(I::bound::<T>(len)?.steps()?);
            }
            if self.remaining == Some(0) {
                return Err(BoundedError::PlanMismatch.into());
            }
        }
        let progress = self.advance_stage()?;
        if let Some(remaining) = &mut self.remaining
            && !matches!(self.stage, DecodeStage::Cleanup(_) | DecodeStage::Finished)
        {
            *remaining = remaining.checked_sub(1).ok_or(BoundedError::PlanMismatch)?;
        }
        Ok(progress)
    }

    fn advance_stage(&mut self) -> Result<Progress<Retained<'s, I, T>>, DecodeError<LimitRefusal>> {
        let budget = &mut self.serialization.budget;
        match &mut self.stage {
            DecodeStage::Initialize(input) => {
                self.owner.initialize_step(budget)?;
                self.stage = DecodeStage::Acquire(I::acquire(&self.owner, input));
            }
            DecodeStage::Acquire(acquisition) => match acquisition.step(budget)? {
                Step::Progress => {}
                Step::Complete(input) => {
                    self.stage = DecodeStage::Construct(TypedDecoder::new(input));
                }
                Step::Finished => return Err(BoundedError::PlanMismatch.into()),
            },
            DecodeStage::Construct(decoder) => match decoder.step(budget)? {
                Step::Progress => {}
                Step::Complete(inner) => {
                    self.stage = DecodeStage::Publish(Some(Retained::new(inner)));
                }
                Step::Finished => return Err(BoundedError::PlanMismatch.into()),
            },
            DecodeStage::Publish(value) => match self.owner.step(budget)? {
                Reclaimed::Progress => {}
                Reclaimed::Done | Reclaimed::Waiting => {
                    // Reclamation remains authorized past cancellation and the
                    // deadline. Publishing its retained result is foreground.
                    budget.standing().map_err(BoundedError::Refused)?;
                    let value = value.take().ok_or(BoundedError::PlanMismatch)?;
                    self.stage = DecodeStage::Finished;
                    return Ok(Progress::Complete(value));
                }
            },
            DecodeStage::Cleanup(stop) => {
                if self.owner.shutdown_step(budget)? == Reclaimed::Done {
                    let outcome = stop.progress();
                    self.stage = DecodeStage::Finished;
                    return Ok(outcome);
                }
            }
            DecodeStage::Finished => return Ok(Progress::Finished),
        }
        Ok(Progress::Advanced)
    }
}

impl<'input, 's, I: Source<'input, 's>, T: Decodable> Drop for Decoder<'_, 'input, 's, I, T> {
    fn drop(&mut self) {
        self.serialization.unscheduled();
    }
}

enum InspectStage {
    Parse,
    Check,
    /// The parser's cleanup, then the check's stack and the document.
    Cleanup(Stop),
    Release(Stop),
    Finished,
}

/// Retained inspection bound to one serialization authority: the parse, then
/// the check, each resumed where it was refused.
///
/// The input stays borrowed by the handle and by its result. Dropping the
/// handle releases whatever it holds.
#[must_use]
pub struct Inspecting<'scope, 'input, T> {
    input: &'input [u8],
    parser: decode::cursor::Decoder<'input, GovernedPermit, ()>,
    document: Option<decode::Document<'input, GovernedPermit>>,
    check: Check<GovernedPermit, ()>,
    stage: InspectStage,
    remaining: Option<u64>,
    serialization: &'scope mut Serialization,
    checked: core::marker::PhantomData<fn() -> T>,
}

impl<'input, T: Project + InPlace<OperationBudget>> Inspecting<'_, 'input, T> {
    fn finish(mut self) -> Result<Inspected<'input, T>, DecodeError<LimitRefusal>> {
        loop {
            match self.advance() {
                Ok(Progress::Advanced) => {}
                Ok(Progress::Complete(inspected)) => return Ok(inspected),
                Err(error) => {
                    self.stage = InspectStage::Cleanup(Stop::Failed);
                    while matches!(self.advance(), Ok(Progress::Advanced)) {}
                    return Err(error);
                }
                Ok(_) => return Err(BoundedError::PlanMismatch.into()),
            }
        }
    }

    /// Observe the original authority, including retained storage.
    pub fn usage(&self) -> Usage {
        self.serialization.usage()
    }

    /// Irreversibly end the inspection and begin cleanup.
    pub fn cancel(&mut self) {
        if matches!(self.stage, InspectStage::Parse | InspectStage::Check) {
            self.stage = InspectStage::Cleanup(Stop::Cancelled);
        }
    }

    /// Advance one engine step under a fresh, fixed scheduler quantum.
    ///
    /// # Errors
    ///
    /// Invalid input or a terminal refusal irreversibly enters cleanup, which
    /// later calls drain. A retryable refusal suspends with everything
    /// admitted kept.
    pub fn resume(&mut self) -> Result<Progress<Inspected<'input, T>>, DecodeError<LimitRefusal>> {
        if matches!(self.stage, InspectStage::Finished) {
            return Ok(Progress::Finished);
        }
        self.serialization.scheduled();
        match self.advance() {
            Err(DecodeError::Resource(BoundedError::Refused(reason)))
                if reason.recovery() != bounded::Recovery::Stop =>
            {
                Ok(Progress::Suspended(reason))
            }
            Err(error) => {
                self.stage = InspectStage::Cleanup(Stop::Failed);
                Err(error)
            }
            result => result,
        }
    }

    /// The steps left to the inspection by its bound: the parse's and the
    /// check's under the type's wire profile. A run past them has diverged.
    fn left(&self) -> Result<u64, DecodeError<LimitRefusal>> {
        let left = match self.remaining {
            Some(left) => left,
            None => {
                let len = u64::try_from(self.input.len()).map_err(|_| BoundedError::Overflow)?;
                decode::decode_bound_with::<OperationBudget, _>(len, T::WIRE)?
                    .checked_then(check_bound::<GovernedPermit, (), _>(
                        len,
                        T::WIRE.max_depth,
                    )?)
                    .ok_or(BoundedError::Overflow)?
                    .steps()?
            }
        };
        Ok(left.checked_sub(1).ok_or(BoundedError::PlanMismatch)?)
    }

    fn advance(&mut self) -> Result<Progress<Inspected<'input, T>>, DecodeError<LimitRefusal>> {
        match self.stage {
            InspectStage::Parse => {
                let left = self.left()?;
                match self.parser.step(&mut self.serialization.budget)? {
                    Step::Progress => {}
                    Step::Complete(document) => {
                        self.document = Some(document);
                        self.stage = InspectStage::Check;
                    }
                    Step::Finished => return Err(BoundedError::PlanMismatch.into()),
                }
                self.remaining = Some(left);
            }
            InspectStage::Check => {
                let left = self.left()?;
                let budget = &mut self.serialization.budget;
                let document = self.document.as_ref().ok_or(BoundedError::PlanMismatch)?;
                let accepted = self.check.step(document.root(), budget)?;
                self.remaining = Some(left);
                if accepted {
                    // The stack's release stays authorized past cancellation
                    // and the deadline; publishing its result does not.
                    budget.standing().map_err(BoundedError::Refused)?;
                    let document = self.document.take().ok_or(BoundedError::PlanMismatch)?;
                    self.stage = InspectStage::Finished;
                    return Ok(Progress::Complete(Inspected {
                        document,
                        checked: core::marker::PhantomData,
                    }));
                }
            }
            InspectStage::Cleanup(stop) => {
                if self.parser.reclaim_step(&mut self.serialization.budget)? {
                    self.stage = InspectStage::Release(stop);
                }
            }
            InspectStage::Release(stop) => {
                if self.check.reclaim_step(&mut self.serialization.budget)? {
                    self.document = None;
                    self.stage = InspectStage::Finished;
                    return Ok(stop.progress());
                }
            }
            InspectStage::Finished => return Ok(Progress::Finished),
        }
        Ok(Progress::Advanced)
    }
}

impl<T> Drop for Inspecting<'_, '_, T> {
    fn drop(&mut self) {
        self.serialization.unscheduled();
    }
}

/// A value's preparation to its completed plan and the release of what the
/// traversal held, the part encoding ([`Encoding`]) and preparing
/// ([`Preparing`]) share.
struct Planning<'value> {
    preparation: Preparation<'value, GovernedPermit, ()>,
    plan: Option<Prepared<GovernedPermit>>,
}

// SAFETY: the only constructor roots the preparation at a
// `TransferableSchema`, whose recursive contract covers every descendant
// reference and cursor the preparation retains at every suspension point, and
// which is `Sync`, so the borrow it holds for `'value` may move. The plan and
// its permits are `Send`. This is the same transfer contract
// `encoding::Planned` relies on.
unsafe impl Send for Planning<'_> {}

impl<'value> Planning<'value> {
    fn new(value: &'value dyn TransferableSchema) -> Self {
        Self {
            preparation: Preparation::new(value),
            plan: None,
        }
    }

    /// One unit; true once the plan is complete and nothing else is held.
    fn step(&mut self, budget: &mut OperationBudget) -> Result<bool, BoundedError<LimitRefusal>> {
        if self.plan.is_some() {
            return Ok(self.preparation.reclaim_step(budget)? == Reclaimed::Done);
        }
        match self.preparation.step(budget)? {
            Step::Progress => {}
            Step::Complete(plan) => self.plan = Some(plan),
            Step::Finished => return Err(BoundedError::PlanMismatch),
        }
        Ok(false)
    }

    /// One unit of cleanup: a held plan's bytes erased and its arenas
    /// released, each release paid for by its growth, then the preparation's
    /// own; true once nothing is held.
    fn reclaim(
        &mut self,
        budget: &mut OperationBudget,
    ) -> Result<bool, BoundedError<LimitRefusal>> {
        if let Some(plan) = &mut self.plan {
            if with_cleanup(budget, |cleanup| plan.erase_step(cleanup))? {
                self.plan = None;
            }
            return Ok(false);
        }
        Ok(self.preparation.reclaim_step(budget)? == Reclaimed::Done)
    }
}

/// A prepared encoding and the scope that pays for writing it: its exact
/// length, then one write into a destination the caller owns.
///
/// The caller reserves and guards the destination between the two. The plan
/// holds the encoded bytes and erases them before its storage is freed; keep
/// a secret suffix out of the value when the contract forwards it separately.
#[must_use]
pub struct Plan<'scope> {
    plan: Prepared<GovernedPermit>,
    serialization: &'scope mut Serialization,
}

impl<'scope> Plan<'scope> {
    /// The exact encoded length.
    pub fn len(&self) -> usize {
        self.plan.len()
    }

    /// Whether the encoding has no bytes; every valid CBOR item has a head.
    pub fn is_empty(&self) -> bool {
        self.plan.is_empty()
    }

    /// Write the encoding into `output`, which must be exactly
    /// [`Self::len`] bytes.
    ///
    /// # Errors
    /// A length mismatch, refused before anything is written, or a policy
    /// refusal. The caller must discard a failed destination in full.
    pub fn write(self, output: &mut [u8]) -> Result<(), BoundedError<LimitRefusal>> {
        self.plan
            .encode_into(output, &mut self.serialization.budget)
    }

    /// Begin writing into `output` in resumed steps.
    pub fn start_write<'output>(self, output: &'output mut [u8]) -> Writing<'scope, 'output> {
        Writing {
            plan: self.plan,
            output,
            position: EmitPosition::default(),
            stage: WriteStage::Write,
            serialization: self.serialization,
        }
    }
}

impl core::fmt::Debug for Plan<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Plan")
            .field("len", &self.len())
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Copy)]
enum PrepareStage {
    Plan,
    Cleanup(Stop),
    Finished,
}

/// Retained preparation under its original lifetime authority, which its
/// completed [`Plan`] takes over.
#[must_use]
pub struct Preparing<'scope, 'value> {
    planning: Planning<'value>,
    stage: PrepareStage,
    /// Held until the plan takes it.
    serialization: Option<&'scope mut Serialization>,
}

impl<'scope> Preparing<'scope, '_> {
    /// Irreversibly end the preparation and begin cleanup.
    pub fn cancel(&mut self) {
        if matches!(self.stage, PrepareStage::Plan) {
            self.stage = PrepareStage::Cleanup(Stop::Cancelled);
        }
    }

    /// Advance one engine step under a fresh, fixed scheduler quantum.
    ///
    /// # Errors
    ///
    /// An engine error or terminal policy refusal permanently enters cleanup.
    /// Retryable refusals suspend with everything admitted kept.
    pub fn resume(&mut self) -> Result<Progress<Plan<'scope>>, BoundedError<LimitRefusal>> {
        let Some(serialization) = &mut self.serialization else {
            return Ok(Progress::Finished);
        };
        if matches!(self.stage, PrepareStage::Finished) {
            return Ok(Progress::Finished);
        }
        serialization.scheduled();
        match self.advance() {
            Err(BoundedError::Refused(reason)) if reason.recovery() != bounded::Recovery::Stop => {
                Ok(Progress::Suspended(reason))
            }
            Err(error) => {
                self.stage = PrepareStage::Cleanup(Stop::Failed);
                Err(error)
            }
            result => result,
        }
    }

    fn advance(&mut self) -> Result<Progress<Plan<'scope>>, BoundedError<LimitRefusal>> {
        let serialization = self
            .serialization
            .as_mut()
            .ok_or(BoundedError::PlanMismatch)?;
        match self.stage {
            PrepareStage::Plan => {
                if self.planning.step(&mut serialization.budget)? {
                    let plan = self
                        .planning
                        .plan
                        .take()
                        .ok_or(BoundedError::PlanMismatch)?;
                    let serialization = self
                        .serialization
                        .take()
                        .ok_or(BoundedError::PlanMismatch)?;
                    serialization.unscheduled();
                    self.stage = PrepareStage::Finished;
                    return Ok(Progress::Complete(Plan {
                        plan,
                        serialization,
                    }));
                }
            }
            PrepareStage::Cleanup(stop) => {
                if self.planning.reclaim(&mut serialization.budget)? {
                    self.stage = PrepareStage::Finished;
                    return Ok(stop.progress());
                }
            }
            PrepareStage::Finished => return Ok(Progress::Finished),
        }
        Ok(Progress::Advanced)
    }
}

impl Drop for Preparing<'_, '_> {
    fn drop(&mut self) {
        if let Some(serialization) = &mut self.serialization {
            serialization.unscheduled();
        }
    }
}

#[derive(Clone, Copy)]
enum WriteStage {
    Write,
    /// Every byte written: the plan's own copy erased before completion.
    Erase,
    Cleanup(Stop),
    Finished,
}

/// Retained writing of a [`Plan`] into its caller's destination, which stays
/// exclusively borrowed until the handle is dropped. A destination whose
/// writing did not complete must be discarded in full.
#[must_use]
pub struct Writing<'scope, 'output> {
    plan: Prepared<GovernedPermit>,
    output: &'output mut [u8],
    position: EmitPosition,
    stage: WriteStage,
    serialization: &'scope mut Serialization,
}

impl Writing<'_, '_> {
    /// Observe the original authority, including retained storage.
    pub fn usage(&self) -> Usage {
        self.serialization.usage()
    }

    /// Irreversibly end the write and begin erasing the plan.
    pub fn cancel(&mut self) {
        if matches!(self.stage, WriteStage::Write | WriteStage::Erase) {
            self.stage = WriteStage::Cleanup(Stop::Cancelled);
        }
    }

    /// Advance one engine step under a fresh, fixed scheduler quantum.
    ///
    /// # Errors
    ///
    /// A length mismatch, before anything is written, or a terminal policy
    /// refusal permanently enters cleanup. Retryable refusals suspend with
    /// the bytes written kept.
    pub fn resume(&mut self) -> Result<Progress<()>, BoundedError<LimitRefusal>> {
        if matches!(self.stage, WriteStage::Finished) {
            return Ok(Progress::Finished);
        }
        self.serialization.scheduled();
        match self.advance() {
            Err(BoundedError::Refused(reason)) if reason.recovery() != bounded::Recovery::Stop => {
                Ok(Progress::Suspended(reason))
            }
            Err(error) => {
                self.stage = WriteStage::Cleanup(Stop::Failed);
                Err(error)
            }
            result => result,
        }
    }

    fn advance(&mut self) -> Result<Progress<()>, BoundedError<LimitRefusal>> {
        let budget = &mut self.serialization.budget;
        let outcome = match self.stage {
            WriteStage::Write => {
                match self
                    .plan
                    .write_step(&mut self.position, self.output, budget)?
                {
                    Step::Progress => {}
                    Step::Complete(()) => self.stage = WriteStage::Erase,
                    Step::Finished => return Err(BoundedError::PlanMismatch),
                }
                return Ok(Progress::Advanced);
            }
            WriteStage::Erase => Progress::Complete(()),
            WriteStage::Cleanup(stop) => stop.progress(),
            WriteStage::Finished => return Ok(Progress::Finished),
        };
        let plan = &mut self.plan;
        if !with_cleanup(budget, |cleanup| plan.erase_step(cleanup))? {
            return Ok(Progress::Advanced);
        }
        self.plan.release();
        self.stage = WriteStage::Finished;
        Ok(outcome)
    }
}

impl Drop for Writing<'_, '_> {
    fn drop(&mut self) {
        self.serialization.unscheduled();
    }
}

#[derive(Clone, Copy)]
enum EncodeStage {
    Plan,
    Publish,
    Cleanup(Stop),
    Finished,
}

/// Retained deterministic encoding under its original lifetime authority.
///
/// The immutable source borrow covers every descendant and retained cursor.
/// Refusals never restart traversal, normalization, ordering, or publication.
///
/// Retention prevents source mutation:
///
/// ```compile_fail,E0502
/// use dcbor::bounded::{Ceilings, governance::Governor};
/// let governor = Governor::new(Ceilings::UNLIMITED);
/// let mut scope = governor.serialization(Ceilings::UNLIMITED);
/// let mut source = vec![1u64];
/// let mut encoding = scope.start_encode(&source);
/// source.push(2);
/// let _ = encoding.resume();
/// ```
///
/// Resume accepts no replacement authority:
///
/// ```compile_fail,E0061
/// use dcbor::bounded::{Ceilings, governance::Governor};
/// let governor = Governor::new(Ceilings::UNLIMITED);
/// let mut scope = governor.serialization(Ceilings::UNLIMITED);
/// let mut replacement = governor.serialization(Ceilings::UNLIMITED);
/// let mut encoding = scope.start_encode(&7u64);
/// let _ = encoding.resume(&mut replacement);
/// ```
#[must_use]
pub struct Encoding<'scope, 'value> {
    planning: Planning<'value>,
    position: EmitPosition,
    stage: EncodeStage,
    serialization: &'scope mut Serialization,
}

impl Encoding<'_, '_> {
    /// Observe usage of the original authority.
    pub fn usage(&self) -> Usage {
        self.serialization.usage()
    }

    /// Irreversibly enter cleanup without publishing partial bytes.
    pub fn cancel(&mut self) {
        if !matches!(self.stage, EncodeStage::Cleanup(_) | EncodeStage::Finished) {
            self.stage = EncodeStage::Cleanup(Stop::Cancelled);
        }
    }

    /// Advance one engine step under the fixed scheduler quantum.
    ///
    /// # Errors
    ///
    /// An engine error or terminal policy refusal permanently enters cleanup.
    /// Retryable refusals retain the exact pending operation and its authority.
    pub fn resume(&mut self) -> Result<Progress<Encoded>, BoundedError<LimitRefusal>> {
        if matches!(self.stage, EncodeStage::Finished) {
            return Ok(Progress::Finished);
        }
        self.serialization.scheduled();
        match self.advance() {
            Err(BoundedError::Refused(reason)) if reason.recovery() != bounded::Recovery::Stop => {
                Ok(Progress::Suspended(reason))
            }
            Err(error) => {
                self.stage = EncodeStage::Cleanup(Stop::Failed);
                Err(error)
            }
            result => result,
        }
    }

    fn advance(&mut self) -> Result<Progress<Encoded>, BoundedError<LimitRefusal>> {
        let budget = &mut self.serialization.budget;
        match self.stage {
            EncodeStage::Plan => {
                if self.planning.step(budget)? {
                    self.stage = EncodeStage::Publish;
                }
            }
            EncodeStage::Publish => {
                let plan = self
                    .planning
                    .plan
                    .as_mut()
                    .ok_or(BoundedError::PlanMismatch)?;
                match plan.publish_step(&mut self.position, budget)? {
                    Step::Progress => {}
                    Step::Complete(inner) => {
                        self.planning.plan = None;
                        self.stage = EncodeStage::Finished;
                        return Ok(Progress::Complete(Encoded { inner }));
                    }
                    Step::Finished => return Err(BoundedError::PlanMismatch),
                }
            }
            EncodeStage::Cleanup(stop) => {
                if self.planning.reclaim(budget)? {
                    self.stage = EncodeStage::Finished;
                    return Ok(stop.progress());
                }
            }
            EncodeStage::Finished => return Ok(Progress::Finished),
        }
        Ok(Progress::Advanced)
    }
}

impl Drop for Encoding<'_, '_> {
    fn drop(&mut self) {
        self.serialization.unscheduled();
    }
}
