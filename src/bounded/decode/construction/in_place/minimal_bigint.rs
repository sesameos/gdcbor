//! A minimal big integer's construction ([`MinimalBigInt`]): its sign
//! written once its node is read and its encoding checked minimal, then its
//! argument's bytes built and reclaimed exactly as a byte string's are, at
//! the magnitude's own place, from the document's byte string for a bignum
//! or from the plain integer's argument, recomputed alike at every step.
//!
//! The checks of a bignum ([`crate::minimal_bigint::bignum`]) read its byte
//! string's length and first byte alone, so they are part of the one unit
//! that writes the sign, as a scalar's range check is part of its write
//! (`scalars.rs`, `integers!`).
//!
//! Every step reads its source again (`read`): the node, a tag's child, the
//! bignum's two checks, or a plain integer's argument bytes, recomputed from
//! its node. That read is constant work, at most two node lookups and a
//! length and a byte compared, independent of the magnitude's length, and it
//! precedes the step's own admission, including a step whose admission is
//! refused and repeated. It is the same dispatch every byte buffer step
//! makes before its unit (`text.rs`, `copy_buffer`'s source and boundary
//! reads), which the engine's per-step bound of one quantum covers: no unit
//! of it scales with the input.

use core::ptr::addr_of_mut;

use super::text::{
    BufferClass, BufferObservation, BufferState, buffer_cost, buffer_permits, buffer_remaining,
    copy_buffer, reclaim_buffer, wipe_window,
};
use super::*;
use crate::bounded::decode::DecodeError;
use crate::bounded::decode::construction::reclamation::{Custody, Mode, Reduction};
use crate::bounded::decode::project::{BigIntView, big_integer};
use crate::{ByteString, MinimalBigInt};

/// A minimal big integer's construction state: whether its sign is written,
/// then its magnitude, a byte buffer. The sign acquires nothing; cleanup
/// erases it after the magnitude.
pub struct MinimalState<P> {
    sign: Written,
    magnitude: BufferState<P>,
}

/// What a minimal big integer's construction holds: whether its sign is
/// written, and its magnitude's own custody.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct MinimalObservation {
    pub sign: Written,
    pub magnitude: BufferObservation,
}

impl<P> Custody for MinimalState<P> {
    type Observation = MinimalObservation;

    fn observe(&mut self) -> MinimalObservation {
        MinimalObservation {
            sign: self.sign,
            magnitude: self.magnitude.observe(),
        }
    }
}

/// The cleanup class of a minimal big integer: whether its sign is still to
/// erase, and its magnitude's own class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[non_exhaustive]
pub struct MinimalClass {
    pub sign: Written,
    pub magnitude: BufferClass,
}

// Cleanup is the magnitude's (`reclaim_buffer` over `magnitude`), then, once
// that holds nothing, one unit erasing a written sign. Each unit reads the
// magnitude's class and the sign alone, so the pair is a simulation of this
// state's cleanup.
impl<P> Reduction for MinimalState<P> {
    type Class = MinimalClass;

    fn class(observation: &MinimalObservation) -> MinimalClass {
        MinimalClass {
            sign: observation.sign,
            magnitude: <BufferState<P> as Reduction>::class(&observation.magnitude),
        }
    }
}

// No single complete class (`Uniform`): a complete magnitude's cleanup
// erases its bytes, so complete states differ by the magnitude's length, as
// a byte buffer's do (`BufferObservation::class`).

/// The magnitude inside a minimal big integer's slot, with its own state.
fn magnitude_slot<'c, M: Mode, P>(
    slot: Slot<'c, MinimalBigInt, MinimalState<P>, M>,
) -> Slot<'c, ByteString, BufferState<P>, M> {
    // SAFETY: the magnitude is a field of the value, reached by raw
    // projection alone; its state is its own custody, the state's
    // `magnitude` field.
    unsafe {
        slot.child(
            |value| addr_of_mut!((*value).magnitude),
            |state| &mut state.magnitude,
        )
    }
}

/// The context's node read as a minimal big integer, by the one reader
/// projection shares ([`big_integer`]). Reads only the node, and for a tag
/// its content (`ctx.node_at`, the same document's next node).
fn read<'c, T, S, A: Allocator, R>(
    ctx: &Context<'_, 'c, '_, '_, T, S, A>,
) -> Result<BigIntView<'c>, DecodeError<R>> {
    let kind = ctx.node().map(|node| node.kind()).ok_or_else(wrong_type)?;
    let content = if let Kind::Tagged(_) = kind {
        let child = ctx.index().checked_add(1).ok_or(BoundedError::Overflow)?;
        ctx.node_at(child).map(|node| node.kind())
    } else {
        None
    };
    big_integer(kind, content)
}

// SAFETY: initial: the sign unwritten and the magnitude's initial buffer
// state. state: `sign` and the magnitude's buffer state record everything;
// the sign acquires nothing. admission: the magnitude's units are a byte
// string's (`reclaim_buffer`), at the magnitude's own slot
// (`magnitude_slot`), and the sign's erasure is one window (`wipe_window`),
// each admitted before it runs, a refusal changing nothing. cleanup: a byte
// buffer's, erasing its bytes in admitted windows, then freeing them with no
// element destructor; then a written sign overwritten by a volatile write;
// nothing is allocated and nothing unwinds. done: `Done` once the
// magnitude's bytes are erased, its buffer and permits released and the sign
// erased. order: a step after `Done` finds both initial and reports `Done`;
// the count and observation read the state alone. depth: a leaf. count:
// `buffer_remaining` of the magnitude, and one for a sign still to erase
// after it.
unsafe impl<A: Allocator> Reclaim<A> for MinimalBigInt {
    const DISPATCH_DEPTH: usize = 1;
    type State = MinimalState<A::Permit>;
    const INITIAL: Self::State = MinimalState {
        sign: Written::Empty,
        magnitude: BufferState::INITIAL,
    };

    fn reclaim_step(
        mut slot: Slot<'_, Self, Self::State>,
        cleanup: &mut Cleanup<'_, A>,
    ) -> BoundedResult<Reclaimed, A> {
        let MinimalObservation { sign, magnitude } = slot.custody().observe();
        if sign == Written::Initialized && magnitude == BufferObservation::Unallocated {
            let (place, state) = slot.parts();
            // SAFETY: the sign is a field of the value, projected raw.
            let negative = unsafe { place.project(|value| addr_of_mut!((*value).negative)) }
                .as_ptr(state)
                .cast::<u8>();
            // SAFETY: the sign's own byte, held exclusively through the slot
            // and writable whatever its value; it owns nothing.
            unsafe { wipe_window(core::mem::size_of::<bool>(), || negative, cleanup)? };
            // A pending acquisition's ticket, its credit settled at the
            // operation's cleanup entry, is forgotten with the sign.
            *state = <Self as Reclaim<A>>::INITIAL;
            return Ok(Reclaimed::Done);
        }
        let reclaimed = reclaim_buffer::<ByteString, A>(magnitude_slot(slot), cleanup)?;
        // A written sign is erased by the next unit.
        Ok(if sign == Written::Initialized {
            Reclaimed::Progress
        } else {
            reclaimed
        })
    }

    fn remaining(mut slot: PeekSlot<'_, Self, Self::State>) -> Option<u64> {
        let state = slot.custody();
        let MinimalObservation { sign, magnitude } = state.observe();
        let erased_after =
            sign == Written::Initialized && magnitude != BufferObservation::Unallocated;
        buffer_remaining(&mut state.magnitude)?.checked_add(u64::from(erased_after))
    }

    /// The magnitude's: the sign holds none.
    fn observe_permits(
        mut slot: PeekSlot<'_, Self, Self::State>,
        sink: &mut dyn CustodySink<A::Permit>,
    ) -> PermitsObserved {
        buffer_permits(&mut slot.custody().magnitude, sink)
    }
}

/// The cost of a minimal big integer: the sign's one write unit, which also
/// reads the node and checks a bignum's length and first byte, and its one
/// erasure, of as many bytes; then a byte string's ([`buffer_cost`]) over its magnitude. The magnitude never exceeds
/// the bytes of the subtree it is read from: a bignum's is its byte string's
/// content; a plain integer's argument has at most as many bytes as its head
/// (`n < 24` one byte in a head of one, and every longer argument in a head
/// one byte longer than its minimal bytes).
pub(crate) const fn minimal_cost<P>() -> Option<ConstructionCost> {
    cost!(buffer_cost::<ByteString, P>()).checked_add(cost!(scalar_cost::<bool>()))
}

// SAFETY: admission: the sign is written after its one unit is admitted, and
// the magnitude is built by `copy_buffer`, which admits each phase first.
// state: the sign is recorded with its write, only from the state recording
// it unwritten; a node refused leaves the state as it was; every phase of the
// magnitude, failures included, is its own state, which cleanup above
// reclaims. done: `Done` only once the sign is written and every magnitude
// byte copied, both fields initialized. escape: the magnitude's byte vector
// stays in its header. provenance: the sign is a raw projection of the
// slot's place and the magnitude its field's slot (`magnitude_slot`). order:
// the source is equal at every step, since the session binds one node and
// the sign and the magnitude are read from it alike (the document's byte
// string, or the same argument's bytes), and the copy refuses a phase it
// does not continue, nothing changed. cost: `minimal_cost`, the sign's unit
// and a byte string's.
unsafe impl<A: Allocator> InPlace<A> for MinimalBigInt {
    const COST: ConstructionCost = crate::const_cost!(minimal_cost::<A::Permit>());
    /// A plain integer, or a bignum's tag around its byte string: one tag
    /// level, no text.
    const WIRE: crate::bounded::decode::Options = crate::bounded::decode::Options::SCALAR.nested();

    fn build_step<'b>(
        ctx: BindingContext<'b, '_, '_, '_, Self, A>,
        a: &mut A,
    ) -> ConstructResult<Building<'b, Self>, A> {
        let mut ctx = ctx;
        let assembly = ctx.assembly();
        if ctx.slot().custody().sign == Written::Empty {
            sized::<bool>().admit(a)?;
            let negative = read(&ctx)?.negative;
            let mut slot = ctx.slot();
            let (place, state) = slot.parts();
            // SAFETY: the slot pairs the place with this state, whose sign is
            // unwritten: nothing to drop; the sign is a field of the value,
            // projected raw; the write is admitted above.
            unsafe {
                place
                    .project(|value| addr_of_mut!((*value).negative))
                    .write(state, negative)
            };
            state.sign = Written::Initialized;
            return Ok(Building::Progress);
        }
        let magnitude = read(&ctx)?.magnitude;
        let (slot, pending) = ctx.into_acquiring();
        let built =
            copy_buffer::<ByteString, A>(magnitude.bytes(), magnitude_slot(slot), pending, a)?;
        // SAFETY: the sign was written before the magnitude began, and the
        // buffer engine reports `Done` only once every byte of the magnitude
        // is copied into the byte string at its field, its phase `Complete`:
        // the value's two fields are both initialized.
        Ok(unsafe { reported(built, assembly) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bounded::{Limits, Reservation};

    /// Cleanup erases the sign after the magnitude: `-1`'s, written `true`,
    /// reads zero once `Done`, its last unit admitted and refusable without
    /// change, within the count declared.
    #[test]
    fn cleanup_erases_the_sign_after_the_magnitude() {
        use crate::bounded::decode::construction::reclamation::{Build, Place, with_cleanup};
        use crate::bounded::decode::construction::stable::Pending;
        use crate::bounded::decode::decode;
        use core::{mem::MaybeUninit, ops::ControlFlow, ptr::NonNull};

        let mut policy = Limits::unlimited();
        let document = decode(&[0x20], 1, &mut policy).expect("-1 parses");
        let held = policy.live_bytes();
        let mut value = MaybeUninit::<MinimalBigInt>::uninit();
        let mut session = Session::new(<MinimalBigInt as Reclaim<Limits>>::INITIAL);
        let mut pending = Pending::deferred();
        // SAFETY: the destination is uninitialized and owned by this test;
        // construction and cleanup reach it only through this place, paired
        // with its session.
        let place = unsafe { Place::<MinimalBigInt, Build>::root(NonNull::from(&mut value)) };
        crate::bounded::within_steps("a minimal big integer's construction", 16, || {
            // SAFETY: as above.
            let slot = unsafe { Slot::new(place, &mut session) };
            match build::<MinimalBigInt, Limits>(
                Context::root(&document, slot, &mut pending),
                &mut policy,
            )
            .expect("an unlimited policy builds -1")
            {
                Built::Done => ControlFlow::Break(()),
                Built::Progress => ControlFlow::Continue(()),
            }
        });
        // SAFETY: a field projection within the live destination.
        let sign = unsafe { addr_of_mut!((*value.as_mut_ptr()).negative) }.cast::<u8>();
        // SAFETY: construction wrote the sign.
        assert_eq!(unsafe { sign.read_volatile() }, 1);
        // SAFETY: as above.
        let declared =
            remaining::<MinimalBigInt, Limits>(unsafe { Slot::new(place.observe(), &mut session) })
                .expect("the count fits in u64");
        for left in (1..=declared).rev() {
            if left == 1 {
                policy.refuse_next();
                // SAFETY: as above.
                let slot = unsafe { Slot::new(place, &mut session) };
                assert!(matches!(
                    with_cleanup(&mut policy, |cleanup| {
                        reclaim::<MinimalBigInt, Limits>(slot, cleanup)
                    }),
                    Err(BoundedError::Refused(_))
                ));
                policy.clear_refusal();
                // SAFETY: a refused erasure leaves the sign as written.
                assert_eq!(unsafe { sign.read_volatile() }, 1);
            }
            // SAFETY: as above.
            let slot = unsafe { Slot::new(place, &mut session) };
            let reclaimed = with_cleanup(&mut policy, |cleanup| {
                reclaim::<MinimalBigInt, Limits>(slot, cleanup)
            })
            .expect("an admitted unit cleans up");
            assert_eq!(reclaimed == Reclaimed::Done, left == 1);
        }
        // SAFETY: the destination's storage outlives its value; the byte was
        // overwritten by cleanup's last unit.
        assert_eq!(unsafe { sign.read_volatile() }, 0);
        assert_eq!(policy.live_bytes(), held, "cleanup left storage held");
    }

    /// A minimal big integer costs a byte string's, and one write and one
    /// erasure of a `bool`.
    #[test]
    fn a_minimal_big_integers_cost_is_a_byte_strings_and_its_sign() {
        let bytes = <ByteString as InPlace<Limits>>::COST;
        let cost = minimal_cost::<Reservation>().expect("the cost fits in u64");
        assert_eq!(cost, <MinimalBigInt as InPlace<Limits>>::COST);
        assert_eq!(cost.per_byte, bytes.per_byte);
        assert_eq!(
            cost.fixed,
            bytes
                .fixed
                .checked_add(sized::<bool>().bound())
                .and_then(|cost| cost.checked_add(sized::<bool>().bound()))
                .expect("the cost fits in u64")
        );
    }
}
