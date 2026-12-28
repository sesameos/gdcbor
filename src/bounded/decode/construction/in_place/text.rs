//! String construction and reclamation with per-allocation custody.
extern crate alloc;

use alloc::string::String;

use super::fixed_bytes::inline_passes;
use super::*;
use crate::bounded::Capped;
use crate::bounded::boundary::{Bound, Predicate, boundary};
use crate::bounded::decode::DecodeError;
use crate::bounded::decode::construction::reclamation::{Custody, Reduction};
use crate::bounded::decode::construction::stable::{self, Installed, Pending, Ticket};
use crate::sync::{Atomics, Representation};

/// Where a byte buffer's construction or cleanup is: its empty header
/// written, its payload's reservation, release and allocation, the copy,
/// completion; then, in cleanup, the bytes copied erased, the buffer freed,
/// its payload permit and metadata released next.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Phase {
    Empty,
    /// The empty header written; the payload's reservation unit is next.
    Initialized,
    /// The reservation unit admitted; the payload's release is next.
    ReleasePayload,
    /// Both admitted; the payload's allocation is next.
    AllocatePayload,
    Copy,
    Complete,
    /// Cleanup erased a window of the bytes copied, newest first, and
    /// emptied the header; the metadata's `copied` counts the bytes still to
    /// erase. Construction never continues from here.
    Wiping,
    BufferFreed,
}

/// Custody of one byte buffer: its phase, its payload permit, and the source
/// bytes copied so far, which cleanup counts down as it erases them. Shared
/// by every in-place byte buffer binding ([`Buffer`]). The copy's progress
/// lives here, in the block, rather than in the state: a byte buffer is a
/// scope record's whole payload when an input is copied, and a record's
/// metadata, its state included, is written in one unit of at most a quantum.
///
/// Its phase is what this module's unsafe code relies on to drop or borrow
/// the header (a written phase proves it initialized), and its payload is
/// the permit cleanup releases once; private to the engine, as every
/// binding's metadata is, so only the engine's own steps change them.
struct Meta<P> {
    phase: Phase,
    payload: Option<P>,
    copied: usize,
}

impl<P> Representation for Meta<P> {
    type In<S: Atomics> = Self;
}

/// What the metadata block's acquisition admits and holds, its whole value
/// written with the permit ([`stable::Contract`]): the one definition its
/// installation and every buffer binding's cost read.
const fn contract<P>() -> stable::Contract<Meta<P>, Meta<P>, P> {
    stable::Contract::of()
}

/// The construction state of a byte buffer with permits of `P`: its
/// metadata, once installed, and the ticket of its acquisition pending, the
/// metadata block's or the payload's ([`Ticket`]); the acquisition's credit
/// is the operation's ([`Pending`]). Only the shared buffer engine reads or
/// changes it. Two words: a record's payload state, its write within the
/// record's one-quantum unit.
pub struct BufferState<P> {
    meta: Option<Installed<Meta<P>, P>>,
    ticket: Option<Ticket>,
}

impl<P> BufferState<P> {
    /// Nothing installed, nothing copied.
    pub const INITIAL: Self = Self {
        meta: None,
        ticket: None,
    };

    /// The installed metadata, borrowed from the state: released before the
    /// header's place is accessed under the state, the place's custody.
    fn installed<R>(&mut self) -> Result<&mut Meta<P>, BoundedError<R>> {
        self.meta
            .as_mut()
            .map(Installed::get)
            .ok_or(BoundedError::PlanMismatch)
    }
}

/// What a byte buffer's construction holds: no metadata block, or the
/// block. Progress alone: an acquisition bound for either block is the root
/// pending's custody, reported by its observation (`CustodySink::bound`),
/// never by this one, so a bind that admits nothing changes no progress.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum BufferObservation {
    Unallocated,
    Held(BufferCustody),
}

/// A byte buffer's custody once its metadata is held: the phase, whether
/// its payload permit is held, and the source bytes copied into the
/// payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct BufferCustody {
    pub phase: Phase,
    pub payload: bool,
    pub copied: usize,
}

/// The cleanup classes of a byte buffer ([`Reduction`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[non_exhaustive]
pub enum BufferClass {
    /// No metadata: one unit completes cleanup.
    Unallocated,
    /// Nothing written: one unit frees nothing and reaches `Freed` without
    /// a payload.
    Empty,
    /// The header written, in any phase from `Initialized` to `Wiping`, with
    /// `wipe` bytes copied and not yet erased: while any remain, one unit
    /// erases the newest window of at most a quantum of them; with none, one
    /// unit drops the header, freeing the payload's allocation if one was
    /// made, and reaches `Freed`, the payload permit kept.
    Written { payload: bool, wipe: usize },
    /// The buffer freed: the permit, if held, and the metadata are released
    /// without admission, completing cleanup.
    Freed { payload: bool },
}

/// A buffer's class is its observation's ([`BufferObservation::class`]),
/// whatever its permit.
impl<P> Reduction for BufferState<P> {
    type Class = BufferClass;

    fn class(observation: &BufferObservation) -> BufferClass {
        observation.class()
    }
}

impl BufferObservation {
    /// This observation's cleanup class ([`BufferClass`]). Cleanup
    /// (`reclaim_buffer`) reads the metadata's presence, the phase only to
    /// separate `Empty`, the written phases and `BufferFreed`, the payload
    /// permit's presence, and in a written phase the bytes copied and not
    /// yet erased: each erasure window is the newest quantum of them, so
    /// their count alone fixes the window and the count after it. A pending
    /// acquisition, whose credit the operation settles at its cleanup entry,
    /// never changes a cleanup unit. Each class maps to one cleanup unit and
    /// one successor class, so the relation is a simulation of cleanup.
    ///
    /// Complete buffers differ in what their cleanup reads (the bytes to
    /// erase are the buffer's length), so a buffer declares no single
    /// complete class (`Uniform`): a container over one is certified by
    /// observation.
    pub fn class(&self) -> BufferClass {
        match *self {
            BufferObservation::Unallocated => BufferClass::Unallocated,
            BufferObservation::Held(BufferCustody {
                phase,
                payload,
                copied,
            }) => match phase {
                Phase::Empty => BufferClass::Empty,
                Phase::BufferFreed => BufferClass::Freed { payload },
                Phase::Initialized
                | Phase::ReleasePayload
                | Phase::AllocatePayload
                | Phase::Copy
                | Phase::Complete
                | Phase::Wiping => BufferClass::Written {
                    payload,
                    wipe: copied,
                },
            },
        }
    }
}

impl<P> Custody for BufferState<P> {
    type Observation = BufferObservation;

    fn observe(&mut self) -> BufferObservation {
        let Some(installed) = self.meta.as_mut() else {
            return BufferObservation::Unallocated;
        };
        let meta = installed.get();
        BufferObservation::Held(BufferCustody {
            phase: meta.phase,
            payload: meta.payload.is_some(),
            copied: meta.copied,
        })
    }
}

/// Report the permits a byte buffer's state owns
/// ([`Reclaim::observe_permits`]), inside the caller's open group: its
/// metadata block's, once installed, and its payload's, once granted. A
/// buffer holds no obligation: its acquisitions' credit is the root
/// pending's ([`Pending::observe_custody`]). Read under the state's
/// custody, admitting and releasing nothing. A buffer holds no nested
/// custody, so its report is always complete.
pub(crate) fn buffer_permits<P>(
    state: &mut BufferState<P>,
    sink: &mut dyn CustodySink<P>,
) -> PermitsObserved {
    if let Some(installed) = state.meta.as_mut() {
        sink.permit(installed.permit(), None);
        if let Some(payload) = installed.get().payload.as_ref() {
            sink.permit(payload, None);
        }
    }
    PermitsObserved::Complete
}

/// What a byte buffer holds, the one definition of it for every buffer:
/// `[u8]`, a CBOR byte string, or `str`, a CBOR text. Its module is private
/// to the crate, so no other type implements it.
pub trait Content: 'static {
    /// The parse profile of a document that is this content alone.
    const WIRE: crate::bounded::decode::Options;

    /// The CDDL expression of any such content.
    const CDDL: &'static str;

    /// The content a node of `kind` holds, borrowed from the input; none
    /// when the node is of another kind.
    fn read(kind: Kind<'_>) -> Option<&Self>;

    /// Its bytes.
    fn payload(&self) -> &[u8];

    /// Whether a copy of it may start or end at byte `at`.
    fn boundary(&self, at: usize) -> bool;

    /// `bytes` as content, none when they are not valid content.
    fn held(bytes: &[u8]) -> Option<&Self>;

    /// The greatest symbol content can hold.
    const GREATEST: u32;

    /// The CDDL control that reads content held in a byte string as its
    /// symbols (RFC 9165, section 3).
    const GRAMMAR: &'static str;

    /// Its symbols, those a rule is over ([`crate::Rule`]): a text's code
    /// points, a byte string's bytes.
    fn symbols(&self) -> impl Iterator<Item = u32>;

    /// Its encoding ([`crate::bounded::encoding::Schema::instruction`]).
    fn emit(&self, index: usize) -> crate::bounded::encoding::Instruction<'_>;
}

impl Content for [u8] {
    const WIRE: crate::bounded::decode::Options = crate::bounded::decode::Options::SCALAR;
    const CDDL: &'static str = "bstr";

    fn read(kind: Kind<'_>) -> Option<&Self> {
        match kind {
            Kind::Bytes(bytes) => Some(bytes),
            _ => None,
        }
    }

    fn payload(&self) -> &[u8] {
        self
    }

    fn boundary(&self, _: usize) -> bool {
        true
    }

    fn held(bytes: &[u8]) -> Option<&Self> {
        Some(bytes)
    }

    const GREATEST: u32 = u8::MAX as u32;
    const GRAMMAR: &'static str = ".abnfb";

    fn symbols(&self) -> impl Iterator<Item = u32> {
        self.iter().map(|byte| u32::from(*byte))
    }

    fn emit(&self, index: usize) -> crate::bounded::encoding::Instruction<'_> {
        crate::bounded::encoding::byte_string(self, index)
    }
}

impl Content for str {
    const WIRE: crate::bounded::decode::Options = crate::bounded::decode::Options::TEXT;
    const CDDL: &'static str = "tstr";

    fn read(kind: Kind<'_>) -> Option<&Self> {
        match kind {
            Kind::Text(text) => Some(text),
            _ => None,
        }
    }

    fn payload(&self) -> &[u8] {
        self.as_bytes()
    }

    fn boundary(&self, at: usize) -> bool {
        self.is_char_boundary(at)
    }

    fn held(bytes: &[u8]) -> Option<&Self> {
        core::str::from_utf8(bytes).ok()
    }

    const GREATEST: u32 = char::MAX as u32;
    const GRAMMAR: &'static str = ".abnf";

    fn symbols(&self) -> impl Iterator<Item = u32> {
        self.chars().map(u32::from)
    }

    fn emit(&self, index: usize) -> crate::bounded::encoding::Instruction<'_> {
        crate::bounded::encoding::Schema::instruction(self, index)
    }
}

/// A byte buffer header the shared engine builds and reclaims in place
/// ([`copy_buffer`], [`reclaim_buffer`]): `String`, `ByteString`, and
/// [`Protected`](super::Protected) over storage its owner supplies. The
/// engine reaches the bytes only through [`Self::storage`], so what holds
/// them is the header's own matter. Its module is private to the crate, so no
/// other type implements it.
///
/// # Safety
/// An implementation keeps four obligations, and the `// SAFETY:` comment on
/// it names each as `label:` (`tests/unsafe_census.rs`, `UNSAFE_TRAITS`):
///
/// - *empty*: [`Self::empty`] owns no storage.
/// - *storage*: [`Self::storage`] answers its pointer and its capacity
///   together: that many bytes are writable, the header's alone, and stay
///   so, at that address, until the header is next borrowed exclusively or
///   dropped.
/// - *drop*: dropping the header frees only its storage.
/// - *length*: a header whose length is set over the concatenation of
///   pieces of [`Self::Source`] values, each piece starting and ending where
///   [`Content::boundary`] allows, is a valid header.
pub unsafe trait Buffer: Sized {
    /// What the header is copied from and holds.
    type Source: Content + ?Sized;
    /// The empty header, written before its bytes are reserved.
    fn empty() -> Self;
    /// Give this empty header storage for `bytes` bytes, none when `bytes`
    /// is zero; false when it is refused, the header still empty.
    fn acquire(&mut self, bytes: usize) -> bool;
    /// The header's storage: its first byte and its capacity.
    fn storage(&mut self) -> (*mut u8, usize);
    /// Record that the header holds `len` bytes.
    ///
    /// # Safety
    /// The first `len` bytes of the storage are initialized and a valid
    /// header's ([`Buffer`]).
    unsafe fn set_len(&mut self, len: usize);
}

// SAFETY: empty: an empty String owns no allocation. storage: its vector's
// pointer and capacity are read together. drop: dropping it frees only that
// vector. length: whole scalars of validated texts concatenate to valid
// UTF-8, and a copy starts and ends only on a scalar boundary.
unsafe impl Buffer for String {
    type Source = str;

    fn empty() -> Self {
        String::new()
    }

    fn acquire(&mut self, bytes: usize) -> bool {
        self.try_reserve_exact(bytes).is_ok()
    }

    fn storage(&mut self) -> (*mut u8, usize) {
        // SAFETY: only the vector's pointer and capacity are read.
        let vector = unsafe { self.as_mut_vec() };
        (vector.as_mut_ptr(), vector.capacity())
    }

    unsafe fn set_len(&mut self, len: usize) {
        // SAFETY: forwarded from the caller: the bytes are initialized and
        // valid UTF-8.
        unsafe { self.as_mut_vec().set_len(len) }
    }
}

/// Copying source bytes into the buffer: one value and at most a quantum.
pub(super) const COPY: Capped<Caller> = Capped::new(Caller, 1, stable::QUANTUM as u64);

/// Initialize one window of inline byte storage, padding unused capacity with
/// zeroes. Partial text is never exposed, so windows may split UTF-8 scalars.
/// `check` is given the window's source bytes, and whether they are the last,
/// once the window is admitted and before any of it is written: a window it
/// refuses writes nothing.
///
/// # Safety
/// `destination` denotes `capacity` exclusive writable bytes disjoint from
/// `source`. The owner retains partial-initialization custody until all windows
/// finish. This function never constructs a reference to partially written data.
pub(super) unsafe fn copy_inline<A: Allocator>(
    source: &[u8],
    destination: *mut u8,
    capacity: usize,
    start: usize,
    check: impl FnOnce(&[u8], bool) -> Result<(), crate::Error>,
    a: &mut A,
) -> ConstructResult<usize, A> {
    let capacity_bound = Bound::new(Predicate::Payload, capacity);
    if capacity_bound.exceeded(a, source.len()) || capacity_bound.exceeded(a, start) {
        return Err(BoundedError::PlanMismatch.into());
    }
    let end = start + Bound::new(Predicate::Quantum, stable::QUANTUM).clamp(a, capacity - start);
    let copied_end = Bound::new(Predicate::Payload, end).clamp(a, source.len());
    let copying = boundary!(a, Predicate::Payload, copied_end, start).is_gt();
    let (window, padding) = if copying {
        (&source[start..copied_end], copied_end)
    } else {
        (&source[..0], start)
    };
    COPY.admit(a, (end - start) as u64)?;
    check(window, copied_end == source.len()).map_err(DecodeError::Invalid)?;
    // SAFETY: the checked window lies within the destination. The source copy
    // ends at its length, and padding covers the rest of this window only.
    unsafe {
        if copying {
            core::ptr::copy_nonoverlapping(
                source.as_ptr().add(start),
                destination.add(start),
                copied_end - start,
            );
        }
        core::ptr::write_bytes(destination.add(padding), 0, end - padding);
    }
    Ok(end)
}

/// One admitted erasure window of the `end` bytes at the start of a
/// destination, newest first: at most a quantum, admitted ([`COPY`]) before
/// anything is touched, then `destination` is obtained and the window's
/// bytes are overwritten with zeroes by volatile writes that read nothing.
/// Returns the bytes still to erase, the window's start. A refused window
/// changes nothing: `destination` is not called. The erasure of every engine
/// that holds a run of bytes (inline bytes, [`FixedState`]; byte buffers,
/// [`reclaim_buffer`]); a native option's vacated scratch is erased by the
/// same windows ([`admit_window`]) under its own count. It runs under
/// whichever budget performs it: cleanup's capability, or the foreground
/// policy where construction itself vacates storage.
///
/// # Safety
/// The pointer `destination` returns denotes at least `end` writable bytes
/// held exclusively by the caller.
pub(super) unsafe fn wipe_window<B: crate::bounded::Budget>(
    end: usize,
    destination: impl FnOnce() -> *mut u8,
    budget: &mut B,
) -> BoundedResult<usize, B> {
    let (start, width) = admit_window(end, budget)?;
    let destination = destination();
    // SAFETY: forwarded from the caller; the window ends at `end`.
    unsafe { crate::bounded::decode::storage::overwrite(destination.add(start), width) };
    Ok(start)
}

/// Admit the newest window of the `end` bytes still owed: at most a quantum
/// ([`COPY`]), its start and its width. The one window arithmetic of every
/// act paid for in windows: an erasure ([`wipe_window`]) and a whole value's
/// write wider than a quantum ([`super::Owed::pay`]). Touches nothing: a
/// refusal admits nothing and changes nothing.
pub(super) fn admit_window<B: crate::bounded::Budget>(
    end: usize,
    budget: &mut B,
) -> BoundedResult<(usize, usize), B> {
    let width = Bound::new(Predicate::Quantum, stable::QUANTUM).clamp(budget, end);
    let start = end - width;
    COPY.admit(budget, width as u64)?;
    Ok((start, width))
}

/// The text of at most `N` bytes a node holds, or how an
/// [`InlineText`](crate::InlineText) refuses it: what its construction and
/// its projection (`decode::project`) both read. The copy compares the
/// length with its destination's capacity again ([`copy_inline`]).
pub(crate) fn inline<const N: usize>(kind: Kind<'_>) -> Result<&str, crate::Error> {
    match kind {
        Kind::Text(text) if text.len() <= N => Ok(text),
        Kind::Text(text) => Err(crate::TextCapacityError {
            capacity: N,
            actual: text.len(),
        }
        .into()),
        _ => Err(crate::Error::WrongType),
    }
}

/// Inline capacity is written once and erased once (the inline engine's
/// passes, [`inline_passes`]), with the length's publication between. All
/// work is fixed by the carrier's capacity.
const fn inline_cost<const N: usize>() -> Option<ConstructionCost> {
    let passes = cost!(inline_passes::<N>());
    let published = cost!(passes.checked_add(sized::<usize>().bound()));
    Some(ConstructionCost::fixed(cost!(
        published.checked_add(STEP_COST)
    )))
}

// SAFETY: initial: `FixedState::INITIAL`, nothing written, nothing
// acquired. state: the inline engine's state records the bytes written,
// publication and release; the length is plain data. admission: each wipe
// window is admitted before any byte or state changes. cleanup: volatile
// writes erase the written prefix of the inline bytes through the slot's
// place, newest first; no allocation, destructor or unwinding. done: every
// written byte erased. order: a released state reports `Done`, admitting
// nothing, and refuses construction. depth: a leaf. count: one call per wipe
// window, at least one.
unsafe impl<A: Allocator, const N: usize> Reclaim<A> for crate::InlineText<N> {
    const DISPATCH_DEPTH: usize = 1;
    type State = FixedState<N>;
    const INITIAL: Self::State = FixedState::INITIAL;

    fn reclaim_step(
        slot: Slot<'_, Self, Self::State>,
        cleanup: &mut Cleanup<'_, A>,
    ) -> BoundedResult<Reclaimed, A> {
        let (place, state) = slot.into_parts();
        // SAFETY: the slot exclusively owns the carrier's storage; the
        // projection forms no reference to it.
        let (bytes, _) = unsafe { Self::storage(place.as_ptr(state)) };
        // SAFETY: `bytes` is the carrier's own N inline bytes, the place the
        // state describes.
        unsafe { state.wipe_step(bytes, cleanup) }
    }

    fn remaining(mut slot: PeekSlot<'_, Self, Self::State>) -> Option<u64> {
        Some(slot.custody().windows())
    }

    fn observe_permits(
        _: PeekSlot<'_, Self, Self::State>,
        _: &mut dyn CustodySink<A::Permit>,
    ) -> PermitsObserved {
        PermitsObserved::Complete
    }
}

// SAFETY: admission: capacity rejection, each inline window, and the length
// write are admitted first, the inline engine's copy windows and its
// publication with the length as its tail. state: the engine's state
// records every written window;
// completion follows the length write. done: all N bytes are initialized,
// the prefix is validated source text, and the length is at most N. escape:
// no projection is retained. provenance: raw field projections come from the
// current slot. order: complete and out-of-range progress are refused without
// writes. cost: inline_cost covers every initialized byte and publication.
unsafe impl<A: Allocator, const N: usize> InPlace<A> for crate::InlineText<N> {
    const COST: ConstructionCost = crate::const_cost!(inline_cost::<N>());
    const WIRE: crate::bounded::decode::Options = crate::bounded::decode::Options::TEXT;

    fn build_step<'b>(
        ctx: BindingContext<'b, '_, '_, '_, Self, A>,
        a: &mut A,
    ) -> ConstructResult<Building<'b, Self>, A> {
        let text = match ctx
            .node()
            .ok_or(crate::Error::WrongType)
            .and_then(|node| inline::<N>(node.kind()))
        {
            Ok(text) => text,
            Err(refusal) => return refused(refusal, a),
        };
        let assembly = ctx.assembly();
        let mut slot = ctx.into_slot();
        let (place, state) = slot.parts();
        // SAFETY: this slot exclusively owns aligned, possibly uninitialized
        // InlineText storage; the projections do not borrow the value.
        let (bytes, len) = unsafe { Self::storage(place.as_ptr(state)) };
        if state.copied() != N {
            // SAFETY: the carrier owns N inline bytes disjoint from the parsed
            // source; only publication exposes them as a value. The engine
            // refuses a published or released state. A node's text is NFC
            // text, which is all this carrier's rule but its capacity.
            unsafe { state.copy_step(text.as_bytes(), bytes, |walk, _, _| Ok(walk), a)? };
            return Ok(Building::Progress);
        }
        let length = text.len();
        // The length is the carrier's tail, its one unit admitted by the
        // engine's publication.
        state.publish(a, Some(sized::<usize>()), || {
            // SAFETY: every array byte is initialized and the validated
            // UTF-8 prefix fits; this final field write completes the value.
            unsafe { len.write(length) };
        })?;
        // SAFETY: both fields are initialized and no construction projection
        // survives this call.
        Ok(Building::Done(unsafe { assembly.assemble() }))
    }
}

/// The bytes a window of at most `cap` bytes over a text covers at least
/// whenever it is not the text's last: `cap` less the continuation bytes it
/// backs off to end on a scalar. The one definition every windowed pass over
/// a text's bytes ([`COPY`], the stabilized-text check) costs its windows by.
pub(crate) const fn scalar_window(cap: u64) -> u64 {
    cap - (char::MAX.len_utf8() as u64 - 1)
}

/// The bytes every copy but the last covers at least ([`scalar_window`]).
const COPIED: u64 = scalar_window(COPY.cap());

fn allocate_meta<A: Allocator>(
    state: &mut BufferState<A::Permit>,
    pending: &mut Pending<A::Origin>,
    a: &mut A,
) -> BoundedResult<(), A> {
    // SAFETY: the header is the whole metadata, every field written.
    unsafe {
        stable::install::<Meta<A::Permit>, Meta<A::Permit>, A>(
            const { contract::<A::Permit>() },
            &mut state.meta,
            pending,
            &mut state.ticket,
            || Meta {
                phase: Phase::Empty,
                payload: None,
                copied: 0,
            },
            |meta| meta,
            a,
        )
    }
}

/// The cost of a byte buffer of header `H`, built by [`copy_buffer`] and
/// reclaimed by [`reclaim_buffer`], shared by every binding. Fixed: the
/// metadata block, held for the value's life; the empty header's write; the
/// payload reservation step and the payload's release, admitted before it
/// is allocated; the last copy's value; then cleanup's last erasure window's
/// value, its header drop and the metadata's release. A node of the wrong
/// kind is refused by one step before any of them. Per byte: every copy but
/// the last covers at least [`COPIED`] bytes, so its values are at most
/// `PER_BYTE_SCALE / COPIED` sixty-fourths per byte, rounded up; every
/// erasure window but the last covers a whole quantum, at `PER_BYTE_SCALE /
/// QUANTUM`; every byte copied once and erased once; the payload, of at
/// most every byte of the subtree, held. None when a quantity does not fit
/// in `u64`.
pub(crate) const fn buffer_cost<H, P>() -> Option<ConstructionCost> {
    let meta = contract::<P>();
    let last = Unit::new(Caller, COPY.values(), 0).bound();
    let written = cost!(
        cost!(meta.write().checked_add(stable::release_cost::<P>()))
            .checked_add(sized::<H>().bound())
    );
    let payload =
        cost!(cost!(STEP_COST.checked_add(stable::release_cost::<P>())).checked_add(last));
    let build = cost!(written.checked_add(payload));
    let cleanup = cost!(cost!(buffer_cleanup::<H>(0)).checked_add(last));
    let copies = cost!(COPY.values().checked_mul(PER_BYTE_SCALE.div_ceil(COPIED)));
    let wipes = cost!(
        COPY.values()
            .checked_mul(PER_BYTE_SCALE.div_ceil(COPY.cap()))
    );
    Some(ConstructionCost {
        fixed: cost!(cost!(build.checked_add(cleanup)).checked_add(held(meta.block()))),
        per_byte: ResourceBound {
            values: cost!(copies.checked_add(wipes)),
            bytes: cost!(PER_BYTE_SCALE.checked_mul(2)),
            allocated: PER_BYTE_SCALE,
            peak: PER_BYTE_SCALE,
            retained: PER_BYTE_SCALE,
        },
    })
}

/// The cleanup of a complete byte buffer of header `H` holding `bytes` bytes
/// ([`reclaim_buffer`]): one erasure window ([`wipe_window`]) of at most a
/// quantum per `COPY.cap()` bytes, every byte erased once, then the header
/// dropped; its payload permit's release and its metadata's were paid for
/// when each was acquired. The one definition of a buffer's cleanup at a
/// known length; [`buffer_cost`] takes its empty case and charges the
/// windows per byte. None when a quantity does not fit in `u64`.
pub(crate) const fn buffer_cleanup<H>(bytes: u64) -> Option<ResourceBound> {
    let windows = cost!(bytes.div_ceil(COPY.cap()).checked_mul(COPY.values()));
    Unit::new(Caller, windows, bytes)
        .bound()
        .checked_add(sized::<H>().bound())
}

/// One admitted unit of byte-buffer cleanup, shared by every binding: while
/// the header `H` in `slot` holds bytes copied and not yet erased, the
/// newest window of them erased ([`wipe_window`]); then the header dropped
/// in place, its allocation freed. Releasing the metadata leaves the state
/// `INITIAL`. A pending acquisition's credit was settled into its origins
/// at the operation's cleanup entry ([`Pending::settle_all`]); cleanup only
/// forgets the ticket.
///
/// An erasure window also empties the header before its step returns: the
/// bytes erased then lie in the storage past its length, so no partly erased
/// text is ever a value's bytes (a `String`'s stay valid UTF-8), and the
/// windows are whole quanta from the end whatever the bytes are, their count
/// fixed by the length alone.
///
/// The drop is recorded before it runs: a caller's storage has a destructor
/// of its own, and one that unwinds leaves a buffer recorded freed, which no
/// later step drops again.
pub(crate) fn reclaim_buffer<H: Buffer, A: Allocator>(
    mut slot: Slot<'_, H, BufferState<A::Permit>>,
    a: &mut Cleanup<'_, A>,
) -> BoundedResult<Reclaimed, A> {
    let (place, state) = slot.parts();
    if state.meta.is_none() {
        STEP.admit(a)?;
        state.ticket = None;
        return Ok(Reclaimed::Done);
    }
    let meta = state.installed()?;
    let (phase, end) = (meta.phase, meta.copied);
    match phase {
        Phase::Empty => {
            STEP.admit(a)?;
            state.installed()?.phase = Phase::BufferFreed;
        }
        Phase::Initialized
        | Phase::ReleasePayload
        | Phase::AllocatePayload
        | Phase::Copy
        | Phase::Complete
        | Phase::Wiping
            if core::num::NonZeroUsize::new(end).is_some() =>
        {
            // SAFETY: a written phase proves the header initialized; no place
            // lies within it, and reading its storage changes nothing.
            let (storage, capacity) = unsafe { place.with_mut(state, H::storage) };
            if Bound::new(Predicate::ArenaLength, capacity).exceeded(a, end) {
                return Err(BoundedError::PlanMismatch);
            }
            // SAFETY: the `end` bytes copied lie within the capacity answered
            // with this pointer, the header's own, reached exclusively
            // through the slot; the header is not borrowed again until the
            // window is written.
            let start = unsafe { wipe_window(end, || storage, a)? };
            // SAFETY: the header is initialized as above, and no bytes are a
            // valid empty header's.
            unsafe { place.with_mut(state, |header| header.set_len(0)) };
            let meta = state.installed()?;
            meta.copied = start;
            meta.phase = Phase::Wiping;
        }
        Phase::Initialized
        | Phase::ReleasePayload
        | Phase::AllocatePayload
        | Phase::Copy
        | Phase::Complete
        | Phase::Wiping => {
            sized::<H>().admit(a)?;
            // A payload's acquisition pending (`ReleasePayload` admitted,
            // `AllocatePayload` not granted) had its release settled at the
            // operation's cleanup entry: the ticket is forgotten.
            state.ticket = None;
            state.installed()?.phase = Phase::BufferFreed;
            // SAFETY: the slot pairs the place with this state, whose written
            // phase, matched above, proves the header initialized; it is
            // recorded freed, so nothing uses it again whether or not the
            // drop returns; a `Buffer`'s drop frees only its storage.
            unsafe { place.drop_in_place(state) };
        }
        Phase::BufferFreed => {
            // The payload's permit, if one was granted, and the metadata are
            // released: both releases were paid for by their acquisitions.
            drop(state.installed()?.payload.take());
            // SAFETY: the buffer is dropped and owns nothing.
            unsafe { stable::uninstall(&mut state.meta) };
            return Ok(Reclaimed::Done);
        }
    }
    Ok(Reclaimed::Progress)
}

/// The calls byte-buffer cleanup ([`reclaim_buffer`]) still takes from
/// `state`: none installed, one; nothing written, two (the empty buffer
/// marked freed, then the releases); the header written in any phase, one
/// per erasure window of the bytes not yet erased, then two (the header
/// dropped, then the releases); freed, one.
pub(crate) fn buffer_remaining<P>(state: &mut BufferState<P>) -> Option<u64> {
    match state
        .meta
        .as_mut()
        .map(|installed| (installed.get().phase, installed.get().copied))
    {
        None | Some((Phase::BufferFreed, _)) => Some(1),
        Some((Phase::Empty, _)) => Some(2),
        Some((_, copied)) => u64::try_from(copied)
            .ok()?
            .div_ceil(COPY.cap())
            .checked_add(2),
    }
}

// SAFETY: initial: `BufferState::INITIAL`, nothing installed or allocated.
// state: every initialized String is recorded before returning: the
// installed metadata, its phase, the bytes copied and the payload's permit.
// admission: each cleanup unit (`reclaim_buffer`) is admitted before it runs,
// a refusal changing nothing. cleanup: the bytes copied are erased by
// volatile writes in admitted windows of at most a quantum, newest first,
// the header emptied in the same step; String's byte buffer has no element
// destructors; its storage is freed in one admitted step, then its payload
// permit and the metadata storage and its permit, releases their
// acquisitions paid for; nothing is allocated and nothing unwinds. done:
// `Done` once every byte copied is erased and the buffer, the metadata and
// both permits are released. order: a step after `Done` reports `Done`; the
// count and the observation read the state alone. depth: a leaf. count:
// `buffer_remaining` counts the units left.
unsafe impl<A: Allocator> Reclaim<A> for String {
    const DISPATCH_DEPTH: usize = 1;
    type State = BufferState<A::Permit>;
    const INITIAL: Self::State = BufferState::INITIAL;

    fn reclaim_step(
        slot: Slot<'_, Self, Self::State>,
        cleanup: &mut Cleanup<'_, A>,
    ) -> BoundedResult<Reclaimed, A> {
        reclaim_buffer::<String, A>(slot, cleanup)
    }

    fn remaining(mut slot: PeekSlot<'_, Self, Self::State>) -> Option<u64> {
        buffer_remaining(slot.custody())
    }

    fn observe_permits(
        mut slot: PeekSlot<'_, Self, Self::State>,
        sink: &mut dyn CustodySink<A::Permit>,
    ) -> PermitsObserved {
        buffer_permits(slot.custody(), sink)
    }
}

/// One admitted unit of byte-buffer construction, shared by every binding:
/// metadata, then the empty header `H` written in `slot`, then one payload
/// reservation, then copies of at most one quantum ([`COPY`]) into the
/// header's storage. Each copy starts and ends where the source's
/// [`Content::boundary`] allows, so the header stays valid, and never
/// exceeds the capacity its storage answers: a source that does not continue
/// the copy so far (one copy starting off a boundary, or more bytes than
/// were reserved) is refused before anything is admitted. No place lies
/// within a header, so borrowing it for one call invalidates nothing.
pub(crate) fn copy_buffer<H: Buffer, A: Allocator>(
    source: &H::Source,
    mut slot: Slot<'_, H, BufferState<A::Permit>>,
    pending: &mut Pending<A::Origin>,
    a: &mut A,
) -> BoundedResult<Built, A> {
    let (place, state) = slot.parts();
    let bytes = source.payload();
    if state.meta.is_none() {
        allocate_meta(state, pending, a)?;
        return Ok(Built::Progress);
    }
    match state.installed()?.phase {
        Phase::Empty => {
            sized::<H>().admit(a)?;
            // SAFETY: the slot pairs the place with this state, whose phase
            // says nothing is written yet; the write is admitted above.
            unsafe { place.write(state, H::empty()) };
            state.installed()?.phase = Phase::Initialized;
        }
        Phase::Initialized => {
            STEP.admit(a)?;
            state.installed()?.phase = Phase::ReleasePayload;
        }
        Phase::ReleasePayload => {
            stable::admit_release(pending, &mut state.ticket, a)?;
            state.installed()?.phase = Phase::AllocatePayload;
        }
        Phase::AllocatePayload => {
            let requested = u64::try_from(bytes.len()).map_err(|_| BoundedError::Overflow)?;
            // The ticket moves out of the state for the call, which borrows
            // the state as the payload's custody, and back whatever the call
            // returns.
            let mut ticket = state.ticket.take();
            let allocated = stable::allocate_payload(
                state,
                |state| Ok(&mut state.installed()?.payload),
                requested,
                // SAFETY: Initialized proves a valid empty header, within
                // which no place lies.
                |state| unsafe { place.with_mut(state, |header| header.acquire(bytes.len())) },
                pending,
                &mut ticket,
                a,
            );
            state.ticket = ticket;
            allocated?;
            state.installed()?.phase = Phase::Copy;
        }
        Phase::Copy => {
            let start = state.installed()?.copied;
            if Bound::new(Predicate::Payload, bytes.len()).exceeded(a, start) {
                return Err(BoundedError::PlanMismatch);
            }
            let remaining = bytes.len() - start;
            if !source.boundary(start) {
                return Err(BoundedError::PlanMismatch);
            }
            let mut end =
                start + Bound::new(Predicate::Quantum, stable::QUANTUM).clamp(a, remaining);
            // A boundary is at most three bytes before the end: a scalar is
            // at most four bytes.
            while boundary!(a, Predicate::Payload, end, start).is_gt() && !source.boundary(end) {
                end -= 1;
            }
            if end == start && remaining != 0 {
                return Err(BoundedError::PlanMismatch);
            }
            // SAFETY: Copy proves the header initialized; no place lies
            // within it, and reading its storage changes nothing.
            let (storage, capacity) = unsafe { place.with_mut(state, H::storage) };
            if Bound::new(Predicate::ArenaLength, capacity).exceeded(a, end) {
                return Err(BoundedError::PlanMismatch);
            }
            COPY.admit(a, (end - start) as u64)?;
            // SAFETY: the chunk lies within the source, and within the
            // capacity answered with this pointer; the storage is the
            // header's alone, so disjoint from the borrowed source, and the
            // header is not borrowed again until the chunk is written. The
            // chunk starts and ends on the source's boundaries and continues
            // the `start` bytes copied, so the first `end` bytes are a valid
            // header's.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    bytes.as_ptr().add(start),
                    storage.add(start),
                    end - start,
                );
                place.with_mut(state, |header| header.set_len(end));
            }
            let meta = state.installed()?;
            meta.copied = end;
            if end == bytes.len() {
                meta.phase = Phase::Complete;
                return Ok(Built::Done);
            }
        }
        _ => return Err(BoundedError::PlanMismatch),
    }
    Ok(Built::Progress)
}

/// One step of the binding of a value that is its header: the node read as
/// the header's content ([`Content::read`]), a node of another kind refused
/// by one admitted unit, then one unit of its copy ([`copy_buffer`]).
pub(crate) fn build_buffer<'b, H: Buffer, A: Allocator>(
    ctx: Context<'b, '_, '_, '_, H, BufferState<A::Permit>, A>,
    a: &mut A,
) -> ConstructResult<Building<'b, H>, A> {
    let Some(source) = ctx
        .node()
        .and_then(|node| <H::Source as Content>::read(node.kind()))
    else {
        return rejected(a);
    };
    let assembly = ctx.assembly();
    let (slot, pending) = ctx.into_acquiring();
    let built = copy_buffer::<H, A>(source, slot, pending, a)?;
    // SAFETY: the buffer engine reports `Done` only once every byte is
    // copied into the header it wrote, its phase `Complete`.
    Ok(unsafe { reported(built, assembly) })
}

// SAFETY: admission: every phase of `copy_buffer` (metadata, header, release,
// payload allocation, each chunk) is admitted before it runs, the boundary
// and capacity checks made before the chunk's admission. state: each phase
// is recorded before the step returns; every phase, allocation failures
// included, is one the Reclaim above cleans up. done: `Done` only once every
// byte is copied, the phase `Complete`. escape: the storage's pointer is
// used within the step that reads it and otherwise stays in the header the
// value owns. provenance: construction writes the String header directly
// into its final place, through the slot's, and reaches it only through that
// place. order: a phase it does not continue,
// a chunk off a boundary or beyond the reserved capacity, or a step past
// completion or in cleanup is refused `PlanMismatch` and changes nothing; a
// node not a text is refused by one admitted unit (`rejected`). cost:
// `buffer_cost::<String, A::Permit>()`, the engine's own.
unsafe impl<A: Allocator> InPlace<A> for String {
    const COST: ConstructionCost = crate::const_cost!(buffer_cost::<String, A::Permit>());
    const WIRE: crate::bounded::decode::Options = <str as Content>::WIRE;

    fn build_step<'b>(
        ctx: BindingContext<'b, '_, '_, '_, Self, A>,
        a: &mut A,
    ) -> ConstructResult<Building<'b, Self>, A> {
        build_buffer::<Self, A>(ctx, a)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bounded::{Limits, Reservation};

    /// A byte buffer's cost, evaluated at run time as every buffer binding
    /// evaluates it in constants: per byte, every byte copied and erased
    /// once, allocated, held and retained once; the copies' values, each
    /// copy but the last covering at least a quantum less the three
    /// continuation bytes a text copy backs off (61 of 64), at
    /// `ceil(64 / 61) = 2` sixty-fourths; the erasures', each but the last a
    /// whole quantum, at one; fixed, cleanup's header drop among its parts.
    #[test]
    fn a_buffers_cost_charges_each_byte_copied_and_erased_once() {
        assert_eq!(COPIED, 61);
        let cost = buffer_cost::<String, Reservation>().expect("a buffer's cost fits in u64");
        assert_eq!(cost, <String as InPlace<Limits>>::COST);
        assert_eq!(
            cost.per_byte,
            ResourceBound {
                values: 3,
                bytes: 128,
                allocated: 64,
                peak: 64,
                retained: 64,
            }
        );
        assert_eq!(buffer_cleanup::<String>(0), Some(sized::<String>().bound()));
        assert_eq!(
            buffer_cleanup::<String>(130),
            Unit::new(Caller, 3, 130)
                .bound()
                .checked_add(sized::<String>().bound()),
            "three erasure windows, every byte once, then the drop"
        );
    }

    /// Cleanup erases every byte copied before it frees the buffer: one
    /// admitted window of at most a quantum per unit, newest first, the
    /// count of units left one per window plus the drop and the releases,
    /// each refused unit changing neither the count nor the bytes. Observed
    /// at the buffer's own allocation, read before the drop frees it.
    #[test]
    fn cleanup_erases_every_byte_copied_before_freeing_the_buffer() {
        use crate::bounded::decode::construction::reclamation::{Build, Place, with_cleanup};
        use core::{mem::MaybeUninit, ops::ControlFlow, ptr::NonNull};

        for length in [0usize, 1, 63, 64, 65, 130] {
            let text: String = "x".repeat(length);
            let mut policy = Limits::unlimited();
            let mut value = MaybeUninit::<String>::uninit();
            let mut state = BufferState::<Reservation>::INITIAL;
            let mut pending =
                Pending::new(policy.owner().expect("an ordinary family mints an owner"));
            // SAFETY: the destination is uninitialized and owned by this
            // fixture; construction and cleanup reach it only through the
            // slot paired with its state.
            let mut slot = unsafe {
                Slot::new(
                    Place::<String, Build>::root(NonNull::from(&mut value)),
                    &mut state,
                )
            };
            crate::bounded::within_steps(
                "a byte buffer's construction",
                16,
                || match copy_buffer::<String, Limits>(
                    &text,
                    slot.reborrow(),
                    &mut pending,
                    &mut policy,
                )
                .expect("an unlimited policy builds the buffer")
                {
                    Built::Done => ControlFlow::Break(()),
                    Built::Progress => ControlFlow::Continue(()),
                },
            );
            assert!(pending.is_idle(), "a built buffer left credit pending");
            let mut left = length;
            loop {
                let remaining = buffer_remaining(slot.custody());
                assert_eq!(
                    remaining,
                    Some(if left == 0 {
                        2
                    } else {
                        (left as u64).div_ceil(64) + 2
                    })
                );
                policy.refuse_next();
                assert!(matches!(
                    with_cleanup(&mut policy, |cleanup| reclaim_buffer::<String, Limits>(
                        slot.reborrow(),
                        cleanup
                    )),
                    Err(BoundedError::Refused(_))
                ));
                assert_eq!(buffer_remaining(slot.custody()), remaining);
                policy.clear_refusal();
                if left == 0 {
                    break;
                }
                with_cleanup(&mut policy, |cleanup| {
                    reclaim_buffer::<String, Limits>(slot.reborrow(), cleanup)
                })
                .expect("an admitted window erases");
                let erased = left.saturating_sub(64);
                let (place, custody) = slot.observe().into_parts();
                // SAFETY: the header is initialized until the drop unit,
                // after the last window; its buffer pointer, taken from this
                // observation, reaches the whole capacity, every byte of
                // which below `length` is initialized (copied, then erased
                // or not yet), and is only read.
                let bytes = unsafe { place.get(custody) }.as_ptr();
                for offset in 0..length {
                    // SAFETY: as above; `offset < length <= capacity`.
                    let byte = unsafe { bytes.add(offset).read_volatile() };
                    assert_eq!(byte, if offset >= erased { 0 } else { b'x' });
                }
                left = erased;
            }
            for result in [Reclaimed::Progress, Reclaimed::Done] {
                assert_eq!(
                    with_cleanup(&mut policy, |cleanup| {
                        reclaim_buffer::<String, Limits>(slot.reborrow(), cleanup)
                    })
                    .expect("the drop and the releases complete cleanup"),
                    result
                );
            }
        }
    }
}
