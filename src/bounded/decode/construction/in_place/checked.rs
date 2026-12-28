//! A checked text's construction ([`CheckedText`]: [`StabilizedText`],
//! [`AsciiText`], [`RuledText`], [`VerbatimText`]): the decoded text's length
//! checked against the type's rule, then the text checked in windows of at
//! most a quantum, each admitted before it is inspected; then the text built
//! and reclaimed exactly as its buffer is, at the value's own place. One
//! engine: each type states its source, its rule, its buffer and its wire
//! profile, and its `Reclaim` and `InPlace` delegate here. A ruled text's
//! rule is data its author declares ([`crate::TextRule`]), read by this
//! engine alone, so no code of the author's runs inside a step.
//!
//! What the check adds depends on the source ([`Source`]). dCBOR's decoder
//! has already refused a CBOR text that is not UTF-8 in NFC before any
//! binding sees it, so only the type's rule is left. A byte string's content
//! is no concern of the decoder, so a verbatim text's check validates it as
//! UTF-8, by the parser's own validator (`decode/utf8.rs`), and says nothing
//! of its normalization. Either way a refused text is invalid input, found
//! before the binding allocates anything of its own (the document it reads
//! is already parsed and held by its caller).
//!
//! Every step reads its source again: the node and its kind, a constant
//! lookup, before the step's own admission, including a step whose
//! admission is refused and repeated; a window's scan of its bytes comes only
//! after the window is admitted. The same dispatch every byte buffer step
//! makes (`text.rs`, `copy_buffer`), within the engine's per-step bound of
//! one quantum.

extern crate alloc;
use super::text::{
    self, Buffer, BufferClass, BufferObservation, BufferState, buffer_cost, buffer_remaining,
    copy_buffer, reclaim_buffer,
};
use super::*;
use crate::bounded::WriteWork;
use crate::bounded::boundary::{Bound, Predicate};
use crate::bounded::decode::DecodeError;
use crate::bounded::decode::construction::reclamation::{Custody, Mode, Reduction};
use crate::bounded::decode::utf8::{WINDOW, validate, window_end};
use crate::{AsciiText, RuledText, StabilizedText, TextRule, VerbatimText};
use alloc::string::String;

/// Where a checked text's bytes lie in the document. What it carries is this
/// module's alone to make and to read: the unchecked conversion of
/// [`build_checked`] rests on it.
#[derive(Clone, Copy)]
pub(crate) struct Source<'a>(Carried<'a>);

/// What a [`Source`] carries.
#[derive(Clone, Copy)]
enum Carried<'a> {
    /// A CBOR text: UTF-8 in NFC, which the parse proved.
    Text(&'a str),
    /// A CBOR byte string: any bytes, which the check proves UTF-8.
    Bytes(&'a [u8]),
}

impl<'a> Source<'a> {
    /// Its bytes.
    pub(crate) fn bytes(self) -> &'a [u8] {
        match self.0 {
            Carried::Text(text) => text.as_bytes(),
            Carried::Bytes(bytes) => bytes,
        }
    }

    /// A CBOR text's, none for a node of another kind.
    fn text(kind: Kind<'a>) -> Option<Self> {
        match kind {
            Kind::Text(text) => Some(Self(Carried::Text(text))),
            _ => None,
        }
    }

    /// A CBOR byte string's, none for a node of another kind.
    fn byte_string(kind: Kind<'a>) -> Option<Self> {
        match kind {
            Kind::Bytes(bytes) => Some(Self(Carried::Bytes(bytes))),
            _ => None,
        }
    }
}

/// A text decoded by this engine: a type whose values are the texts its
/// source ([`Self::source`]) carries and its rule does not refuse.
///
/// # Safety
///
/// An implementation keeps two obligations, and the `// SAFETY:` comment on
/// it names each as `label:` (`tests/unsafe_census.rs`, `UNSAFE_TRAITS`):
///
/// - *layout*: the type is `#[repr(transparent)]` over its
///   [`Self::Buffer`]: its text lies at the value's own place (`text_slot`),
///   and a value whose text the engine built is a valid value of the type
///   once its length passed [`Self::length_refused`] and every byte of it
///   passed [`Self::refused`].
/// - *checks*: `refused` inspects each byte of its window a constant number
///   of times, `source` and `length_refused` do constant work, and none
///   allocates or unwinds: the check's cost ([`checked_cost`]) is one
///   inspection per byte and one value for the last window.
pub(crate) unsafe trait CheckedText: Sized {
    /// The text buffer it is transparent over and built as.
    type Buffer: Buffer<Source = str>;

    /// The text a node of `kind` carries for this type, none when the node
    /// is of another kind: a CBOR text's, by default.
    fn source(kind: Kind<'_>) -> Option<Source<'_>> {
        Source::text(kind)
    }

    /// The rule's refusal of `window`, if any: of its first code point the
    /// rule refuses, or of the whole text when `window` is all of it.
    /// `window` is a whole number of scalars from byte `start` of a text of
    /// `length` bytes.
    fn refused(window: &str, start: usize, length: usize) -> Option<crate::Error>;

    /// The rule's refusal of a text of `length` bytes, if any: decided at
    /// the first window, before any byte is inspected. Every length, by
    /// default.
    fn length_refused(_length: usize) -> Option<crate::Error> {
        None
    }
}

// SAFETY: layout: `StabilizedText` is `#[repr(transparent)]` over its
// `String`. checks: `first_unassigned` is one binary search of a constant
// table per scalar, allocation-free and non-unwinding.
unsafe impl CheckedText for StabilizedText {
    type Buffer = String;

    fn refused(window: &str, _: usize, _: usize) -> Option<crate::Error> {
        crate::stabilized_text::first_unassigned(window)
            .map(|c| crate::Error::UnassignedCodePoint(u32::from(c)))
    }
}

// SAFETY: layout: `AsciiText` is `#[repr(transparent)]` over its `String`.
// checks: `first_non_ascii` compares each scalar once, allocation-free and
// non-unwinding.
unsafe impl CheckedText for AsciiText {
    type Buffer = String;

    fn refused(window: &str, _: usize, _: usize) -> Option<crate::Error> {
        crate::ascii_text::first_non_ascii(window).map(|c| crate::Error::NonAsciiText(u32::from(c)))
    }
}

// SAFETY: layout: `RuledText<R>` is `#[repr(transparent)]` over its `String`
// (its other field a zero-sized marker). checks: both are this crate's code,
// over the rule's constants alone: `refused` is one binary search of the
// rule's constant table per scalar, then, in a window that is the whole
// text, one of its excluded texts, whose number is the rule's constant and
// each comparison at most the window; `length_refused` is two comparisons;
// each allocation-free and non-unwinding, the error they build holding no
// allocation.
unsafe impl<R: TextRule> CheckedText for RuledText<R> {
    type Buffer = String;

    fn refused(window: &str, start: usize, length: usize) -> Option<crate::Error> {
        crate::ruled_text::refused::<R>(window, start, length)
    }

    fn length_refused(length: usize) -> Option<crate::Error> {
        crate::ruled_text::length_refused::<R>(length)
    }
}

// SAFETY: layout: `VerbatimText<B, R>` is `#[repr(transparent)]` over its
// buffer (its other field a zero-sized marker). checks: `refused` and
// `length_refused` are `RuledText<R>`'s; the engine validates each window of
// a byte string as UTF-8 as it admits it (`utf8::validate`); `source` reads
// the node's kind alone.
unsafe impl<B: Buffer<Source = str>, R: TextRule> CheckedText for VerbatimText<B, R> {
    type Buffer = B;

    fn source(kind: Kind<'_>) -> Option<Source<'_>> {
        Source::byte_string(kind)
    }

    fn refused(window: &str, start: usize, length: usize) -> Option<crate::Error> {
        crate::ruled_text::refused::<R>(window, start, length)
    }

    fn length_refused(length: usize) -> Option<crate::Error> {
        crate::ruled_text::length_refused::<R>(length)
    }
}

/// The bytes every window but the last covers at least
/// ([`text::scalar_window`]): a text of no more is one window.
pub(crate) const CHECKED: u64 = text::scalar_window(WINDOW.cap());

/// A checked text's construction state: the bytes of the decoded text
/// checked so far, then the `String` it is built as. Checking completes
/// before the text's construction begins, and its count never changes once
/// it covers the text.
pub struct CheckedState<P> {
    checked: usize,
    text: BufferState<P>,
}

impl<P> CheckedState<P> {
    /// Nothing checked and the text's initial buffer state.
    const INITIAL: Self = Self {
        checked: 0,
        text: BufferState::INITIAL,
    };
}

/// What a checked text's construction holds: the bytes checked, and the
/// text's own custody.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct CheckedObservation {
    pub checked: usize,
    pub text: BufferObservation,
}

impl<P> Custody for CheckedState<P> {
    type Observation = CheckedObservation;

    fn observe(&mut self) -> CheckedObservation {
        CheckedObservation {
            checked: self.checked,
            text: self.text.observe(),
        }
    }
}

// Cleanup is the text's alone (`reclaim_buffer` over `text`): the bytes
// checked are read by no cleanup unit, acquire nothing and release nothing.
// So the text's own reduction, applied to its observation, is a simulation
// of this state's cleanup.
impl<P> Reduction for CheckedState<P> {
    type Class = BufferClass;

    fn class(observation: &CheckedObservation) -> BufferClass {
        <BufferState<P> as Reduction>::class(&observation.text)
    }
}

// No single complete class (`Uniform`): a complete checked text's cleanup
// erases its text's bytes, so complete states differ by the text's length,
// as a `String`'s do (`BufferObservation::class`).

/// The text inside a checked text's slot, with its own state.
fn text_slot<'c, T: CheckedText, M: Mode, P>(
    slot: Slot<'c, T, CheckedState<P>, M>,
) -> Slot<'c, T::Buffer, BufferState<P>, M> {
    // SAFETY: `T` is transparent over its buffer (`CheckedText`), so the
    // text lies at the value's own place, reached by a cast alone; the
    // text's state is its own custody, the state's `text` field.
    unsafe { slot.child(|value| value.cast::<T::Buffer>(), |state| &mut state.text) }
}

/// A checked text's cleanup step: the text's ([`reclaim_buffer`]).
fn reclaim_checked<T: CheckedText, A: Allocator>(
    slot: Slot<'_, T, CheckedState<A::Permit>>,
    cleanup: &mut Cleanup<'_, A>,
) -> BoundedResult<Reclaimed, A> {
    reclaim_buffer::<T::Buffer, A>(text_slot(slot), cleanup)
}

/// The cost of a checked text of buffer `H`: the text's ([`buffer_cost`]),
/// and the check before it. Fixed: the last window's value. Per byte: every
/// byte inspected once, and every window but the last covering at least
/// [`CHECKED`] bytes, so its values are at most `PER_BYTE_SCALE / CHECKED`
/// sixty-fourths per byte, rounded up. The check holds nothing.
pub(crate) const fn checked_cost<H, P>() -> Option<ConstructionCost> {
    let check = ConstructionCost {
        fixed: Unit::new(Caller, WINDOW.values(), 0).bound(),
        per_byte: ResourceBound {
            values: cost!(
                WINDOW
                    .values()
                    .checked_mul(PER_BYTE_SCALE.div_ceil(CHECKED))
            ),
            bytes: PER_BYTE_SCALE,
            allocated: 0,
            peak: 0,
            retained: 0,
        },
    };
    cost!(buffer_cost::<H, P>()).checked_add(check)
}

/// A checked text's rule as data: the one windowed rule check, which typed
/// construction (`build_checked`) and the borrowed projection's check
/// (`decode::project`) both run.
#[derive(Clone, Copy)]
pub struct Windows {
    source: fn(Kind<'_>) -> Option<Source<'_>>,
    refused: fn(&str, usize, usize) -> Option<crate::Error>,
    length_refused: fn(usize) -> Option<crate::Error>,
}

impl Windows {
    /// `T`'s rule.
    pub(crate) const fn of<T: CheckedText>() -> Self {
        Self {
            source: T::source,
            refused: T::refused,
            length_refused: T::length_refused,
        }
    }

    /// The text a node of `kind` carries under this rule, none when the node
    /// is of another kind.
    pub(crate) fn source(self, kind: Kind<'_>) -> Option<Source<'_>> {
        (self.source)(kind)
    }

    /// Check the next window of `source`, from byte `start`, every byte
    /// before it checked: at most a quantum, ending on a scalar
    /// ([`window_end`]), admitted before any byte of it is inspected. Its
    /// end; or the refusal of the first byte that is not UTF-8
    /// ([`validate`]), of a byte string's window; or the rule's refusal of
    /// the first code point it refuses within it, or of the whole text when
    /// the window is all of it. The first window (`start`
    /// 0) decides the text's length first: a length the rule refuses is
    /// refused by one admitted unit of one value, no byte inspected.
    pub(crate) fn check<A: Allocator>(
        self,
        source: Source<'_>,
        start: usize,
        a: &mut A,
    ) -> ConstructResult<usize, A> {
        let length = source.bytes().len();
        if Bound::new(Predicate::Payload, length).exceeded(a, start) {
            return Err(BoundedError::PlanMismatch.into());
        }
        if let Some(refusal) = (start == 0)
            .then(|| (self.length_refused)(length))
            .flatten()
        {
            WINDOW.admit(a, 0)?;
            return Err(DecodeError::Invalid(refusal));
        }
        let (window, end) = match source.0 {
            Carried::Text(text) => {
                let end = window_end(text.as_bytes(), start, a)?;
                // None only for a start inside a scalar, which no window
                // ends on.
                let window = text.get(start..end).ok_or(BoundedError::PlanMismatch)?;
                WINDOW.admit(a, window.len() as u64)?;
                (window, end)
            }
            Carried::Bytes(bytes) => validate(bytes, start, a)?,
        };
        match (self.refused)(window, start, length) {
            Some(refusal) => Err(DecodeError::Invalid(refusal)),
            None => Ok(end),
        }
    }
}

/// The work of every window over `bytes` bytes of texts but each text's
/// last, whose value its caller counts, and of every byte inspected once.
pub(crate) fn windows_work<R>(bytes: u64) -> Result<WriteWork, BoundedError<R>> {
    Ok(WriteWork::new(bytes / CHECKED, bytes))
}

/// A checked text's construction step: the next window checked, or, once
/// every byte is, the text copied ([`copy_buffer`]). A text whose length the
/// rule refuses never advances its count, so its first window, the one that
/// refuses it, is checked even when the text is empty.
///
/// Every window checked and every byte copied come from the context's one
/// node: the engine hands the binding only its own context, and the session
/// refuses another node, so the text checked is the text copied.
fn build_checked<'b, T, A>(
    ctx: BindingContext<'b, '_, '_, '_, T, A>,
    a: &mut A,
) -> ConstructResult<Building<'b, T>, A>
where
    T: CheckedText + Reclaim<A, State = CheckedState<A::Permit>>,
    A: Allocator,
{
    let Some(source) = ctx.node().and_then(|node| T::source(node.kind())) else {
        return rejected(a);
    };
    let assembly = ctx.assembly();
    let (mut slot, pending) = ctx.into_acquiring();
    let checked = slot.custody().checked;
    let length = source.bytes().len();
    if checked != length || T::length_refused(length).is_some() {
        let end = Windows::of::<T>().check(source, checked, a)?;
        slot.custody().checked = end;
        return Ok(Building::Progress);
    }
    let text = match source.0 {
        Carried::Text(text) => text,
        // SAFETY: `checked` began at zero and advanced only over windows
        // `Windows::check` accepted, each validated as whole UTF-8
        // (`utf8::validate`) and beginning where the one before it ended; it
        // equals the length, so every byte is validated, and valid strings
        // concatenate to a valid string. The context's one node is the same
        // immutable input at every step.
        Carried::Bytes(bytes) => unsafe { core::str::from_utf8_unchecked(bytes) },
    };
    let built = copy_buffer::<T::Buffer, A>(text, text_slot(slot), pending, a)?;
    // SAFETY: every byte was checked by `T`'s rule before the copy began,
    // and the buffer engine reports `Done` only once every byte is copied
    // into the text at the value's place (`T` is transparent over it), its
    // phase `Complete`.
    Ok(unsafe { reported(built, assembly) })
}

// SAFETY: initial: nothing checked and the text's initial buffer state.
// state: `checked` and the text's buffer state record everything; the bytes
// checked hold nothing. admission, cleanup, done and order: every unit is the
// text's (`reclaim_buffer`, `in_place/text.rs`), at the text's own slot
// (`text_slot`): admission: each admitted before it runs, a refusal changing
// nothing. cleanup: a byte buffer's, erasing its bytes in admitted windows,
// then freeing them with no element destructor, allocating nothing, never
// unwinding. done: `Done` once its bytes are erased and its buffer and
// permits released. order: a step after `Done` reports
// `Done`; the count and observation read the state alone. depth: a leaf.
// count: `buffer_remaining` of the text.
unsafe impl<A: Allocator> Reclaim<A> for StabilizedText {
    const DISPATCH_DEPTH: usize = 1;
    type State = CheckedState<A::Permit>;
    const INITIAL: Self::State = CheckedState::INITIAL;

    fn reclaim_step(
        slot: Slot<'_, Self, Self::State>,
        cleanup: &mut Cleanup<'_, A>,
    ) -> BoundedResult<Reclaimed, A> {
        reclaim_checked(slot, cleanup)
    }

    fn remaining(mut slot: PeekSlot<'_, Self, Self::State>) -> Option<u64> {
        buffer_remaining(&mut slot.custody().text)
    }

    /// The text's: the check holds none.
    fn observe_permits(
        mut slot: PeekSlot<'_, Self, Self::State>,
        sink: &mut dyn CustodySink<A::Permit>,
    ) -> PermitsObserved {
        text::buffer_permits(&mut slot.custody().text, sink)
    }
}

// SAFETY: the engine's, as `StabilizedText`'s above. initial: nothing
// checked and the text's initial buffer state. state: `checked` and the
// text's buffer state record everything; the bytes checked hold nothing.
// admission, cleanup, done and order: every unit is the text's
// (`reclaim_buffer`) at the text's own slot (`text_slot`): admission: each
// admitted before it runs, a refusal changing nothing. cleanup: a byte
// buffer's, erasing its bytes in admitted windows, then freeing them with
// no element destructor, allocating nothing, never unwinding. done: `Done`
// once its bytes are erased and its buffer and permits released.
// order: a step after `Done` reports `Done`; the count and observation read
// the state alone. depth: a leaf. count: `buffer_remaining` of the text.
unsafe impl<A: Allocator> Reclaim<A> for AsciiText {
    const DISPATCH_DEPTH: usize = 1;
    type State = CheckedState<A::Permit>;
    const INITIAL: Self::State = CheckedState::INITIAL;

    fn reclaim_step(
        slot: Slot<'_, Self, Self::State>,
        cleanup: &mut Cleanup<'_, A>,
    ) -> BoundedResult<Reclaimed, A> {
        reclaim_checked(slot, cleanup)
    }

    fn remaining(mut slot: PeekSlot<'_, Self, Self::State>) -> Option<u64> {
        buffer_remaining(&mut slot.custody().text)
    }

    /// The text's: the check holds none.
    fn observe_permits(
        mut slot: PeekSlot<'_, Self, Self::State>,
        sink: &mut dyn CustodySink<A::Permit>,
    ) -> PermitsObserved {
        text::buffer_permits(&mut slot.custody().text, sink)
    }
}

// SAFETY: the engine's, as `StabilizedText`'s above. initial: nothing
// checked and the text's initial buffer state. state: `checked` and the
// text's buffer state record everything; the bytes checked and the length
// decided hold nothing. admission, cleanup, done and order: every unit is
// the text's (`reclaim_buffer`) at the text's own slot (`text_slot`):
// admission: each admitted before it runs, a refusal changing nothing.
// cleanup: a byte buffer's, erasing its bytes in admitted windows, then
// freeing them with no element destructor, allocating nothing, never
// unwinding. done: `Done` once its bytes are erased and its buffer and
// permits released. order: a step after `Done` reports `Done`; the count
// and observation read the state alone. depth: a leaf. count:
// `buffer_remaining` of the text.
unsafe impl<R: TextRule, A: Allocator> Reclaim<A> for RuledText<R> {
    const DISPATCH_DEPTH: usize = 1;
    type State = CheckedState<A::Permit>;
    const INITIAL: Self::State = CheckedState::INITIAL;

    fn reclaim_step(
        slot: Slot<'_, Self, Self::State>,
        cleanup: &mut Cleanup<'_, A>,
    ) -> BoundedResult<Reclaimed, A> {
        reclaim_checked(slot, cleanup)
    }

    fn remaining(mut slot: PeekSlot<'_, Self, Self::State>) -> Option<u64> {
        buffer_remaining(&mut slot.custody().text)
    }

    /// The text's: the check holds none.
    fn observe_permits(
        mut slot: PeekSlot<'_, Self, Self::State>,
        sink: &mut dyn CustodySink<A::Permit>,
    ) -> PermitsObserved {
        text::buffer_permits(&mut slot.custody().text, sink)
    }
}

// SAFETY: admission: each window is admitted (`WINDOW`) before any byte of it
// is inspected, and the text is then built by `copy_buffer`, which admits
// each phase first. state: checking writes nothing and acquires nothing; a
// refused or rejected window leaves the state as it was, and `checked` is
// recorded before the step returns; every phase of the text, failures
// included, is the text's state, which cleanup above reclaims. done: `Done`
// only once every byte is checked and copied, the phase `Complete`. escape:
// the text's byte vector stays in its header. provenance: the text is built
// at the value's place, which the transparent representation makes the
// text's own (`text_slot`). order: a window off a boundary or past the text
// is refused `PlanMismatch`, and the copy refuses a phase it does not
// continue, nothing changed; a node not a text is refused by one admitted
// unit. cost: `checked_cost`, the text's and the check's.
unsafe impl<A: Allocator> InPlace<A> for StabilizedText {
    const COST: ConstructionCost = crate::const_cost!(checked_cost::<String, A::Permit>());
    /// Any NFC text may be stabilized: strict validation.
    const WIRE: crate::bounded::decode::Options = crate::bounded::decode::Options::TEXT;

    fn build_step<'b>(
        ctx: BindingContext<'b, '_, '_, '_, Self, A>,
        a: &mut A,
    ) -> ConstructResult<Building<'b, Self>, A> {
        build_checked(ctx, a)
    }
}

// SAFETY: the engine's (`build_checked`), as `StabilizedText`'s above; only
// the rule (`CheckedText::refused`) and the wire profile differ. admission:
// each window is admitted (`WINDOW`) before any byte of it is inspected, then
// `copy_buffer` admits each phase first. state: checking writes nothing and
// acquires nothing; a refused or rejected window leaves the state as it
// was, and `checked` is recorded before the step returns; every phase of the
// text is the text's state, which cleanup reclaims. done: `Done` only once
// every byte is checked and copied. escape: the text's byte vector stays in
// its header. provenance: the text is built at the value's place, its own by
// the transparent representation (`text_slot`). order: a window off a
// boundary or past the text is refused `PlanMismatch`, and the copy refuses
// a phase it does not continue; a node not a text is refused by one admitted
// unit. cost: `checked_cost`, the text's and the check's.
unsafe impl<A: Allocator> InPlace<A> for AsciiText {
    const COST: ConstructionCost = crate::const_cost!(checked_cost::<String, A::Permit>());
    /// Every ASCII text is proven NFC by the quick check, so a text the
    /// quick check does not prove is no ASCII text: refused before any
    /// normalization runs ([`crate::bounded::decode::TextPolicy::QuickOnly`]).
    const WIRE: crate::bounded::decode::Options = crate::bounded::decode::Options::quick_only(0);

    fn build_step<'b>(
        ctx: BindingContext<'b, '_, '_, '_, Self, A>,
        a: &mut A,
    ) -> ConstructResult<Building<'b, Self>, A> {
        build_checked(ctx, a)
    }
}

// SAFETY: the engine's (`build_checked`), as `StabilizedText`'s above; only
// the rule, `R`'s constants read by `CheckedText`'s impl, and the wire
// profile differ. admission: the length is decided, and each window
// admitted (`WINDOW`), before any byte of it is inspected, then `copy_buffer`
// admits each phase first. state: checking writes nothing and acquires
// nothing; a refused or rejected window leaves the state as it was, and
// `checked` is recorded before the step returns; every phase of the text is
// the text's state, which cleanup reclaims. done: `Done` only once the
// length is admitted and every byte checked and copied. escape: the text's
// byte vector stays in its header. provenance: the text is built at the
// value's place, its own by the transparent representation (`text_slot`).
// order: a window off a boundary or past the text is refused `PlanMismatch`,
// and the copy refuses a phase it does not continue; a node not a text is
// refused by one admitted unit. cost: `checked_cost`, the text's and the
// check's, the length's refusal one value within its fixed part.
unsafe impl<R: TextRule, A: Allocator> InPlace<A> for RuledText<R> {
    const COST: ConstructionCost = {
        let () = RuledText::<R>::WELL_FORMED;
        crate::const_cost!(checked_cost::<String, A::Permit>())
    };
    /// An ASCII rule's texts are all proven NFC by the quick check, so a
    /// text it does not prove is refused before normalization runs; any
    /// other rule's are validated strictly.
    const WIRE: crate::bounded::decode::Options = if RuledText::<R>::ASCII {
        crate::bounded::decode::Options::quick_only(0)
    } else {
        crate::bounded::decode::Options::TEXT
    };

    fn build_step<'b>(
        ctx: BindingContext<'b, '_, '_, '_, Self, A>,
        a: &mut A,
    ) -> ConstructResult<Building<'b, Self>, A> {
        build_checked(ctx, a)
    }
}

// SAFETY: references: a checked text's encoding is its text's
// (`Schema::instruction` delegates to the `str`), immutable storage held by
// its root, as a `String`'s is. cursors: none, no instruction is `Entries`.
// recursion: none, no instruction is a child.
unsafe impl crate::bounded::encoding::TransferableSchema for StabilizedText {}

// SAFETY: references: an ASCII text's encoding is its text's
// (`Schema::instruction` delegates to the `str`), immutable storage held by
// its root, as a `String`'s is. cursors: none, no instruction is `Entries`.
// recursion: none, no instruction is a child.
unsafe impl crate::bounded::encoding::TransferableSchema for AsciiText {}

// SAFETY: references: a ruled text's encoding is its text's
// (`Schema::instruction` delegates to the `str`), immutable storage held by
// its root, as a `String`'s is; its marker field holds nothing. cursors:
// none, no instruction is `Entries`. recursion: none, no instruction is a
// child.
unsafe impl<R: TextRule> crate::bounded::encoding::TransferableSchema for RuledText<R> {}

// SAFETY: the engine's, as `StabilizedText`'s above, over the buffer `B`.
// initial: nothing checked and the text's initial buffer state. state:
// `checked` and the text's buffer state record everything; the bytes checked
// hold nothing. admission, cleanup, done and order: every unit is the text's
// (`reclaim_buffer`) at the text's own slot (`text_slot`): admission: each
// admitted before it runs, a refusal changing nothing. cleanup: a byte
// buffer's, erasing its bytes in admitted windows, then dropping the buffer,
// recorded freed first; nothing is allocated and the engine never unwinds.
// done: `Done` once its bytes are erased and its buffer and permits
// released. order: a step after `Done` reports `Done`; the count and
// observation read the state alone. depth: a leaf. count:
// `buffer_remaining` of the text.
unsafe impl<B: Buffer<Source = str>, R: TextRule, A: Allocator> Reclaim<A> for VerbatimText<B, R> {
    const DISPATCH_DEPTH: usize = 1;
    type State = CheckedState<A::Permit>;
    const INITIAL: Self::State = CheckedState::INITIAL;

    fn reclaim_step(
        slot: Slot<'_, Self, Self::State>,
        cleanup: &mut Cleanup<'_, A>,
    ) -> BoundedResult<Reclaimed, A> {
        reclaim_checked(slot, cleanup)
    }

    fn remaining(mut slot: PeekSlot<'_, Self, Self::State>) -> Option<u64> {
        buffer_remaining(&mut slot.custody().text)
    }

    /// The text's: the check holds none.
    fn observe_permits(
        mut slot: PeekSlot<'_, Self, Self::State>,
        sink: &mut dyn CustodySink<A::Permit>,
    ) -> PermitsObserved {
        text::buffer_permits(&mut slot.custody().text, sink)
    }
}

// SAFETY: the engine's (`build_checked`), as `RuledText`'s above; the source
// is a byte string, validated as UTF-8 as it is checked against `R`, and the
// buffer is `B`. admission: the length is decided, and each window admitted
// (`WINDOW`), before any byte of it is inspected, then `copy_buffer` admits
// each phase first.
// state: checking writes nothing and acquires nothing; a refused or rejected
// window leaves the state as it was, and `checked` is recorded before the
// step returns; every phase of the text is the text's state, which cleanup
// reclaims. done: `Done` only once every byte is validated and copied.
// escape: the buffer's pointer is used within the step that reads it.
// provenance: the text is built at the value's place, its own by the
// transparent representation (`text_slot`). order: a window past the bytes
// is refused `PlanMismatch`, and the copy refuses a phase it does not
// continue; a node not a byte string is refused by one admitted unit. cost:
// `checked_cost`, the text's and the check's.
unsafe impl<B: Buffer<Source = str>, R: TextRule, A: Allocator> InPlace<A> for VerbatimText<B, R> {
    const COST: ConstructionCost = {
        let () = RuledText::<R>::WELL_FORMED;
        crate::const_cost!(checked_cost::<B, A::Permit>())
    };
    /// A byte string: no nesting, and no CBOR text.
    const WIRE: crate::bounded::decode::Options = crate::bounded::decode::Options::SCALAR;

    fn build_step<'b>(
        ctx: BindingContext<'b, '_, '_, '_, Self, A>,
        a: &mut A,
    ) -> ConstructResult<Building<'b, Self>, A> {
        build_checked(ctx, a)
    }
}

// SAFETY: references: a head, then the text's bytes, borrowed from the
// value, which `B: Sync` lets any thread read while the value is retained;
// its marker field holds nothing. cursors: none, no instruction is
// `Entries`. recursion: none, no instruction is a child.
unsafe impl<B: Buffer<Source = str> + AsRef<str> + Sync, R: TextRule>
    crate::bounded::encoding::TransferableSchema for VerbatimText<B, R>
{
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bounded::{Limits, Reservation};

    /// A checked text costs its `String` and its check: per byte, every
    /// byte inspected once more and a window's value per 61 bytes, at
    /// `ceil(64 / 61) = 2` sixty-fourths, holding nothing more; fixed, the
    /// last window's value. Both rules declare the engine's one cost.
    #[test]
    fn a_checked_texts_cost_is_its_texts_and_one_inspection_per_byte() {
        assert_eq!(CHECKED, 61);
        let text = <String as InPlace<Limits>>::COST;
        let cost = checked_cost::<String, Reservation>().expect("the cost fits in u64");
        assert_eq!(cost, <StabilizedText as InPlace<Limits>>::COST);
        assert_eq!(cost, <AsciiText as InPlace<Limits>>::COST);
        assert_eq!(
            cost.per_byte,
            ResourceBound {
                values: text.per_byte.values + 2,
                bytes: text.per_byte.bytes + 64,
                ..text.per_byte
            }
        );
        assert_eq!(
            cost.fixed,
            ResourceBound {
                values: text.fixed.values + 1,
                ..text.fixed
            }
        );
    }

    /// Each rule refuses what its type excludes and names it, and accepts
    /// what its type holds.
    #[test]
    fn each_rule_refuses_what_its_type_excludes() {
        fn refused<T: CheckedText>(text: &str) -> Option<crate::Error> {
            T::refused(text, 0, text.len())
        }
        assert!(refused::<AsciiText>("id-7\u{7F}").is_none());
        assert!(matches!(
            refused::<AsciiText>("a\u{80}"),
            Some(crate::Error::NonAsciiText(0x80))
        ));
        assert!(refused::<StabilizedText>("\u{E9}").is_none());
        assert!(matches!(
            refused::<StabilizedText>("a\u{378}"),
            Some(crate::Error::UnassignedCodePoint(0x378))
        ));
    }

    /// An excluded text of the greatest length one has, 61 bytes, is refused
    /// by its one window, in a ruled and in a verbatim text, with nothing
    /// built; the text one byte longer that begins with it, and one of two
    /// windows whose last is an excluded text, are built.
    #[test]
    fn an_excluded_text_is_refused_by_its_one_window() {
        use crate::bounded::decode::{DecodeError, decode_typed};
        struct Reserved;
        impl TextRule for Reserved {
            const PERMITTED: &'static [(char, char)] = &[('a', 'z')];
            const EXCLUDED: &'static [&'static str] = &[
                "aux",
                "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
            ];
        }
        fn built<T: Transferable<Limits> + 'static>(wire: crate::CBOR) -> bool {
            let mut a = Limits::unlimited();
            let built = match decode_typed::<T, _>(&wire.to_cbor_data(), &mut a).map(|_| ()) {
                Ok(()) => true,
                Err(DecodeError::Invalid(crate::Error::TextExcluded)) => false,
                Err(error) => panic!("{error:?}"),
            };
            assert_eq!(a.live_bytes(), 0);
            built
        }
        assert_eq!(Reserved::EXCLUDED[1].len() as u64, CHECKED);
        let longer = "x".repeat(62);
        let last_window = alloc::format!("{}aux", "y".repeat(64));
        for (text, admitted) in [
            (Reserved::EXCLUDED[0], false),
            (Reserved::EXCLUDED[1], false),
            (longer.as_str(), true),
            (last_window.as_str(), true),
        ] {
            assert_eq!(
                built::<RuledText<Reserved>>(crate::CBOR::from(text)),
                admitted,
                "{text}"
            );
            assert_eq!(
                built::<VerbatimText<String, Reserved>>(crate::CBOR::to_byte_string(text)),
                admitted,
                "{text}"
            );
        }
    }

    /// The wire profiles differ as the rules do: U+0301 alone is NFC text
    /// the quick check cannot prove (`NFC_Quick_Check=Maybe`), so a
    /// `String` and a stabilized text normalize to prove it and accept it,
    /// while an ASCII text's quick-only profile refuses it before any
    /// normalization or binding runs; a quick-proven non-ASCII text reaches
    /// the ASCII rule, which refuses it.
    #[test]
    fn an_ascii_text_decodes_quick_only() {
        use crate::bounded::decode::{DecodeError, decode_typed};
        let unproven = crate::CBOR::from("\u{301}").to_cbor_data();
        assert!(decode_typed::<String, _>(&unproven, &mut Limits::unlimited()).is_ok());
        assert!(decode_typed::<StabilizedText, _>(&unproven, &mut Limits::unlimited()).is_ok());
        assert!(
            matches!(
                decode_typed::<AsciiText, _>(&unproven, &mut Limits::unlimited()).map(|_| ()),
                Err(DecodeError::UnprovenText)
            ),
            "an unproven text reached an ASCII text's binding"
        );
        let proven = crate::CBOR::from("\u{e9}").to_cbor_data();
        assert!(matches!(
            decode_typed::<AsciiText, _>(&proven, &mut Limits::unlimited()).map(|_| ()),
            Err(DecodeError::Invalid(crate::Error::NonAsciiText(0xE9)))
        ));
        let ascii = crate::CBOR::from("kappa").to_cbor_data();
        let decoded = decode_typed::<AsciiText, _>(&ascii, &mut Limits::unlimited())
            .expect("an ASCII text decodes");
        assert_eq!(decoded.value().as_str(), "kappa");
    }

    /// Lowercase letters, digits and hyphens, one to four bytes: an ASCII
    /// rule.
    struct Identifier;
    impl TextRule for Identifier {
        const PERMITTED: &'static [(char, char)] = &[('-', '-'), ('0', '9'), ('a', 'z')];
        const MIN_BYTES: usize = 1;
        const MAX_BYTES: usize = 4;
    }

    /// U+0300 to U+036F, the combining diacritics, any length: a rule that is
    /// not ASCII, whose every text the quick check cannot prove NFC.
    struct Combining;
    impl TextRule for Combining {
        const PERMITTED: &'static [(char, char)] = &[('\u{300}', '\u{36F}')];
    }

    /// Every rule declares the engine's one cost; the wire profile follows the
    /// rule: quick-only for an ASCII rule, strict normalization otherwise.
    #[test]
    fn a_ruled_texts_cost_is_the_engines_and_its_profile_its_rules() {
        let cost = checked_cost::<String, Reservation>().expect("the cost fits in u64");
        assert_eq!(cost, <RuledText<Identifier> as InPlace<Limits>>::COST);
        assert_eq!(cost, <RuledText<Combining> as InPlace<Limits>>::COST);
        assert_eq!(
            <RuledText<Identifier> as InPlace<Limits>>::WIRE,
            crate::bounded::decode::Options::quick_only(0)
        );
        assert_eq!(
            <RuledText<Combining> as InPlace<Limits>>::WIRE,
            crate::bounded::decode::Options::TEXT
        );
    }

    /// The rule's two refusals, each naming what it refuses: a length outside
    /// the bounds, the empty text included, and a code point outside the
    /// ranges; within them, the text decodes. A non-ASCII rule's text the
    /// quick check cannot prove is normalized and reaches the rule; under an
    /// ASCII rule it is refused before the binding.
    #[test]
    fn a_ruled_text_refuses_its_rules_lengths_and_code_points() {
        use crate::bounded::decode::{DecodeError, decode_typed};
        let wire = |text: &str| crate::CBOR::from(text).to_cbor_data();
        let decode = |text: &str| {
            decode_typed::<RuledText<Identifier>, _>(&wire(text), &mut Limits::unlimited())
                .map(|decoded| String::from(decoded.value().as_str()))
        };
        assert_eq!(decode("a-09").ok().as_deref(), Some("a-09"));
        assert_eq!(decode("z").ok().as_deref(), Some("z"));
        for (text, length) in [("", 0), ("abcde", 5)] {
            assert!(
                matches!(
                    decode(text),
                    Err(DecodeError::Invalid(crate::Error::TextLength { length: l, min: 1, max: 4 }))
                        if l == length
                ),
                "{text:?} was not refused by its length"
            );
        }
        assert!(
            matches!(
                decode("aBc"),
                Err(DecodeError::Invalid(crate::Error::TextOutsideRule(0x42)))
            ),
            "a code point outside the rule was not refused by it"
        );
        assert!(
            matches!(decode("\u{301}"), Err(DecodeError::UnprovenText)),
            "an unproven text reached an ASCII rule's binding"
        );
        let combining = wire("\u{301}\u{302}");
        let decoded = decode_typed::<RuledText<Combining>, _>(&combining, &mut Limits::unlimited())
            .expect("a combining text decodes under its rule");
        assert_eq!(decoded.value().as_str(), "\u{301}\u{302}");
        assert!(
            matches!(
                decode_typed::<RuledText<Combining>, _>(
                    &wire("\u{301}a"),
                    &mut Limits::unlimited()
                )
                .map(|_| ()),
                Err(DecodeError::Invalid(crate::Error::TextOutsideRule(0x61)))
            ),
            "a code point outside a non-ASCII rule was not refused by it"
        );
    }
}
