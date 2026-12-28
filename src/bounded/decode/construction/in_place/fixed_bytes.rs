//! A fixed-length byte string's construction ([`FixedBytes`]): the node's
//! length checked against `N` in every step, before anything is admitted
//! beyond that step's one unit, then the document's bytes copied into the
//! value's own place, inline, in units of at most a quantum, each admitted,
//! then checked against the type's rule, before it is copied. Cleanup wipes
//! only the initialized prefix, working backwards in independently admitted
//! windows without reading the bytes.

use super::text::{COPY, copy_inline, wipe_window};
use super::*;
use crate::bounded::boundary::{Bound, Predicate};
use crate::rule::Walk;
use crate::{Error, FixedBytes, ValueRule};

/// The construction state of `WIPE` inline bytes held in a value's own place
/// ([`FixedBytes`], [`crate::InlineText`]): the bytes written so far and where
/// they left the value's rule, whether the value is published, and whether
/// its cleanup has erased them all. The one engine of inline bytes: every
/// write of them is an admitted copy window ([`Self::copy_step`]) and every
/// erasure an admitted wipe window ([`Self::wipe_step`]), so the fields
/// change only here. Plain data, acquiring nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct FixedState<const WIPE: usize> {
    copied: usize,
    walk: Walk,
    complete: bool,
    released: bool,
}

impl<const WIPE: usize> FixedState<WIPE> {
    /// Nothing copied.
    pub const INITIAL: Self = Self {
        copied: 0,
        walk: Walk::START,
        complete: false,
        released: false,
    };

    /// The bytes written so far, a prefix of the `WIPE` bytes.
    pub(super) const fn copied(&self) -> usize {
        self.copied
    }

    /// The cleanup calls still to come: one per wipe window of the written
    /// prefix, at least one, which an empty prefix's release takes.
    pub(super) fn windows(&self) -> u64 {
        match self.copied {
            0 => 1,
            bytes => (bytes as u64).div_ceil(COPY.cap()),
        }
    }

    /// One admitted copy window of `source` into the `WIPE` bytes at
    /// `destination`, the rest of the window zeroed ([`copy_inline`]); true
    /// once all `WIPE` bytes are written. `check` takes the value's rule over
    /// the window, from where the windows before it left it, the last of the
    /// source when `true`: a window it refuses is not written, nothing
    /// changed. Refused once published or released, nothing changed.
    ///
    /// # Safety
    /// `destination` is the value's own `WIPE` writable bytes, held
    /// exclusively and disjoint from `source`, the place this state
    /// describes.
    pub(super) unsafe fn copy_step<A: Allocator>(
        &mut self,
        source: &[u8],
        destination: *mut u8,
        check: impl FnOnce(Walk, &[u8], bool) -> Result<Walk, Error>,
        a: &mut A,
    ) -> ConstructResult<bool, A> {
        if self.complete || self.released {
            return Err(BoundedError::PlanMismatch.into());
        }
        let mut walk = self.walk;
        let checked = |window: &[u8], last: bool| -> Result<(), Error> {
            walk = check(walk, window, last)?;
            Ok(())
        };
        // SAFETY: forwarded from the caller; `copied` is the prefix written.
        let copied = unsafe { copy_inline(source, destination, WIPE, self.copied, checked, a)? };
        self.walk = walk;
        self.copied = copied;
        Ok(self.copied == WIPE)
    }

    /// Publish the value: the one publication of inline bytes, checked,
    /// admitted and recorded here. Refused unless every byte is written and
    /// the value is neither published nor released, changing nothing; then
    /// the binding's own publication unit `tail`, if it has one, is admitted,
    /// a refusal changing nothing; then `write` stores the binding's tail
    /// field, and the value is recorded published. A binding supplies only
    /// its tail; no binding orders the state's transitions.
    pub(super) fn publish<A: Allocator>(
        &mut self,
        a: &mut A,
        tail: Option<Unit<Caller>>,
        write: impl FnOnce(),
    ) -> BoundedResult<(), A> {
        if self.copied != WIPE || self.complete || self.released {
            return Err(BoundedError::PlanMismatch);
        }
        if let Some(unit) = tail {
            unit.admit(a)?;
        }
        write();
        self.complete = true;
        Ok(())
    }

    /// One admitted wipe window of the written prefix at `destination`,
    /// newest bytes first, by volatile writes that read nothing; `Done` once
    /// the prefix is empty, the empty prefix's release admitted as one
    /// window of no bytes. A step once released reports `Done`, admitting
    /// nothing. A refused window changes nothing.
    ///
    /// # Safety
    /// As [`Self::copy_step`]'s `destination`.
    pub(super) unsafe fn wipe_step<A: Allocator>(
        &mut self,
        destination: *mut u8,
        cleanup: &mut Cleanup<'_, A>,
    ) -> BoundedResult<Reclaimed, A> {
        if self.released {
            return Ok(Reclaimed::Done);
        }
        let end = self.copied;
        if Bound::new(Predicate::Prefix, WIPE).exceeded(cleanup, end) {
            return Err(BoundedError::PlanMismatch);
        }
        // SAFETY: forwarded from the caller: `destination` is the value's
        // own `WIPE` writable bytes, and `end <= WIPE`.
        let start = unsafe { wipe_window(end, || destination, cleanup)? };
        self.complete = false;
        self.copied = start;
        self.released = start == 0;
        Ok(if self.released {
            Reclaimed::Done
        } else {
            Reclaimed::Progress
        })
    }
}

/// The work of inline bytes of `WIPE` bytes, both passes: each byte written
/// once and erased once, in windows of at most a quantum, and the empty
/// prefix's one release window. What the bindings over this engine add to
/// their own units.
pub(super) const fn inline_passes<const WIPE: usize>() -> Option<ResourceBound> {
    let windows = (WIPE as u64).div_ceil(COPY.cap());
    let copies = Unit::new(
        Caller,
        cost!(windows.checked_mul(COPY.values())),
        WIPE as u64,
    )
    .bound();
    // An empty prefix still takes its one release window.
    let wipe_windows = if windows == 0 { 1 } else { windows };
    let wipes = Unit::new(
        Caller,
        cost!(wipe_windows.checked_mul(COPY.values())),
        WIPE as u64,
    )
    .bound();
    copies.checked_add(wipes)
}

/// What a fixed-length byte string's construction holds: the bytes copied
/// and whether the value is complete.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct FixedObservation {
    pub copied: usize,
    pub complete: bool,
    /// Distinguishes an admitted empty wipe from an untouched destination.
    pub released: bool,
}

impl<const WIPE: usize> Custody for FixedState<WIPE> {
    type Observation = FixedObservation;

    fn observe(&mut self) -> FixedObservation {
        FixedObservation {
            copied: self.copied,
            complete: self.complete,
            released: self.released,
        }
    }
}

/// Prefix length fixes both the next wipe charge and its successor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[non_exhaustive]
pub enum FixedClass {
    /// No byte needs wiping.
    Inline,
    Wipe(usize),
    /// Cleanup is terminal and makes no admission.
    Released,
}

impl<const WIPE: usize> Reduction for FixedState<WIPE> {
    type Class = FixedClass;

    fn class(observation: &FixedObservation) -> FixedClass {
        if observation.released {
            FixedClass::Released
        } else if WIPE == 0 || observation.copied == 0 {
            FixedClass::Inline
        } else {
            FixedClass::Wipe(observation.copied)
        }
    }
}

impl<const WIPE: usize> Uniform for FixedState<WIPE> {
    const COMPLETE: FixedClass = if WIPE == 0 {
        FixedClass::Inline
    } else {
        FixedClass::Wipe(WIPE)
    };
}

/// The cost of a fixed-length byte string. Fixed: the last copy's value,
/// or the one unit that refuses a node of the wrong kind or length, the
/// larger of the two; and the final cleanup unit. Per byte: one copy and
/// one wipe. All but one window per pass cover a whole quantum, so their values
/// are at most `PER_BYTE_SCALE / QUANTUM` sixty-fourths per byte, rounded
/// up. Nothing is allocated or held: the bytes are the value's own. None
/// when a quantity does not fit in `u64`.
pub(crate) const fn fixed_cost() -> Option<ConstructionCost> {
    let last = Unit::new(Caller, COPY.values(), 0).bound();
    let build = last.larger(STEP_COST);
    Some(ConstructionCost {
        fixed: cost!(build.checked_add(STEP_COST)),
        per_byte: ResourceBound {
            values: cost!(
                cost!(COPY.values().checked_mul(2))
                    .checked_mul(PER_BYTE_SCALE.div_ceil(COPY.cap()))
            ),
            bytes: cost!(PER_BYTE_SCALE.checked_mul(2)),
            allocated: 0,
            peak: 0,
            retained: 0,
        },
    })
}

/// The `N` bytes a node holds, or how a [`FixedBytes`] refuses it: what its
/// construction and its projection (`decode::project`) both read.
pub(crate) fn exact<const N: usize>(kind: Kind<'_>) -> Result<&[u8; N], Error> {
    let Kind::Bytes(bytes) = kind else {
        return Err(Error::WrongType);
    };
    bytes.try_into().map_err(|_| Error::WrongLength {
        expected: N,
        actual: bytes.len(),
    })
}

// SAFETY: initial: `FixedState::INITIAL`, nothing copied, nothing acquired.
// state: the bytes copied and completion record everything; the value owns
// no allocation. admission: each wipe is admitted before any state or byte
// changes. cleanup: only volatile writes to the initialized suffix of the
// prefix; no destructor, allocation or unwinding. done: all copied bytes
// have been erased. order: released custody prevents further admissions,
// stores and construction. depth: a leaf. count: each successful step erases a
// full quantum or finishes, including the empty prefix.
unsafe impl<A: Allocator, const N: usize, R: ValueRule> Reclaim<A> for FixedBytes<N, R> {
    const DISPATCH_DEPTH: usize = 1;
    type State = FixedState<N>;
    const INITIAL: Self::State = FixedState::INITIAL;

    fn reclaim_step(
        slot: Slot<'_, Self, Self::State>,
        cleanup: &mut Cleanup<'_, A>,
    ) -> BoundedResult<Reclaimed, A> {
        let (place, state) = slot.into_parts();
        let bytes = place.as_ptr(state).cast::<u8>();
        // SAFETY: the transparent array is exactly the N writable bytes the
        // slot owns exclusively, the place the state describes.
        unsafe { state.wipe_step(bytes, cleanup) }
    }

    fn remaining(mut slot: PeekSlot<'_, Self, Self::State>) -> Option<u64> {
        Some(slot.custody().windows())
    }

    /// Inline bytes own no permit.
    fn observe_permits(
        _: PeekSlot<'_, Self, Self::State>,
        _: &mut dyn CustodySink<A::Permit>,
    ) -> PermitsObserved {
        PermitsObserved::Complete
    }
}

// SAFETY: admission: a node of the wrong kind or length is refused by one
// admitted unit (`refused`, `STEP`), and each copy is admitted (`COPY`)
// before any byte of it is read or written, then checked against the rule
// (`FixedBytes::window`: this crate's code over the rule's constants, one or
// two constant searches per byte, neither allocating nor unwinding) before
// it is written. state: `copied` and the rule's walk are recorded with each
// copy before the step returns; a refused or rejected step writes nothing
// and leaves the state as it was. done: `Done` only once all `N` bytes are
// checked and copied, `complete` recording it. escape: the place's pointer
// is used for the copy alone and never kept or returned. provenance: the
// bytes are written through the slot's place (`Place::as_ptr`), at offsets
// within the value, which the transparent representation makes its array's.
// order: a step once complete, or one whose copied count lies past the
// value, is refused `PlanMismatch`, nothing changed; every step re-reads the
// node, so the length and bytes checked are the bytes copied's. cost:
// `fixed_cost`, the check within each copy's unit.
unsafe impl<A: Allocator, const N: usize, R: ValueRule> InPlace<A> for FixedBytes<N, R> {
    const COST: ConstructionCost = {
        // Evaluated, so that a malformed rule, or one admitting no value of
        // `N` bytes, does not compile here.
        let _: crate::Rule = Self::RULE;
        crate::const_cost!(fixed_cost())
    };
    const WIRE: crate::bounded::decode::Options = crate::bounded::decode::Options::SCALAR;

    fn build_step<'b>(
        ctx: BindingContext<'b, '_, '_, '_, Self, A>,
        a: &mut A,
    ) -> ConstructResult<Building<'b, Self>, A> {
        let bytes: &[u8; N] = match ctx
            .node()
            .ok_or(Error::WrongType)
            .and_then(|node| exact(node.kind()))
        {
            Ok(bytes) => bytes,
            Err(refusal) => return refused(refusal, a),
        };
        let assembly = ctx.assembly();
        let mut slot = ctx.into_slot();
        let (place, state) = slot.parts();
        let destination = place.as_ptr(state).cast::<u8>();
        // SAFETY: the transparent representation is exactly N writable bytes;
        // the document is disjoint and the engine admits each window.
        if !unsafe { state.copy_step(bytes, destination, Self::window, a)? } {
            return Ok(Building::Progress);
        }
        // No tail: the bytes are the whole value.
        state.publish(a, None, || {})?;
        // SAFETY: every one of the value's `N` bytes was written by an
        // admitted copy, and `complete` records it.
        Ok(Building::Done(unsafe { assembly.assemble() }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bounded::{Limits, WriteWork};

    /// The copy and wipe passes have independent admission.
    #[test]
    fn a_fixed_byte_strings_cost_charges_both_passes_and_holds_nothing() {
        assert_eq!(COPY.cap(), 64);
        let cost = fixed_cost().expect("the cost fits in u64");
        assert_eq!(cost, <FixedBytes<32> as InPlace<Limits>>::COST);
        assert_eq!(cost, <FixedBytes<4096> as InPlace<Limits>>::COST);
        assert_eq!(
            cost.per_byte,
            ResourceBound {
                values: 2,
                bytes: 128,
                allocated: 0,
                peak: 0,
                retained: 0,
            }
        );
        assert_eq!(
            cost.fixed,
            ResourceBound {
                values: 2,
                bytes: 0,
                allocated: 0,
                peak: 0,
                retained: 0,
            }
        );
    }

    #[test]
    fn cleanup_erases_exactly_the_owned_prefix_one_window_at_a_time() {
        use crate::bounded::decode::construction::reclamation::{Build, Place, with_cleanup};
        use core::{mem::MaybeUninit, ptr::NonNull};

        fn check<const N: usize>(initialized: usize) {
            let mut value = MaybeUninit::new(FixedBytes::new([0x5a; N]));
            let mut state = FixedState::<N> {
                copied: initialized,
                walk: Walk::START,
                complete: initialized == N,
                released: false,
            };
            let mut policy = Limits::unlimited();
            let mut left = initialized;
            // SAFETY: the fixture pre-fills the backing array with sentinels.
            // Only the prefix is construction's; all access, including the
            // sentinel checks, uses this slot and its original custody.
            let mut slot = unsafe {
                Slot::new(
                    Place::<FixedBytes<N>, Build>::root(NonNull::from(&mut value)),
                    &mut state,
                )
            };
            // Take one extra step after Done, even for a zero-sized value.
            let windows = initialized.div_ceil(64).max(1);
            for step in 0..=windows {
                assert_eq!(
                    <FixedBytes<N> as Reclaim<Limits>>::remaining(slot.observe()),
                    Some((left as u64).div_ceil(64).max(1))
                );
                let attempts = policy.attempts();
                policy.refuse_next();
                let refused = with_cleanup(&mut policy, |cleanup| {
                    FixedBytes::reclaim_step(slot.reborrow(), cleanup)
                });
                if step == windows {
                    assert_eq!(refused.unwrap(), Reclaimed::Done);
                    assert_eq!(policy.attempts(), attempts);
                    assert_eq!(
                        policy.cleanup_used(),
                        WriteWork::new(windows as u64, initialized as u64)
                    );
                    break;
                }
                assert!(matches!(refused, Err(BoundedError::Refused(_))));
                assert_eq!(slot.observe().custody().copied, left);
                assert_eq!(
                    policy.cleanup_used(),
                    WriteWork::new(step as u64, (initialized - left) as u64)
                );
                policy.clear_refusal();
                let result = with_cleanup(&mut policy, |cleanup| {
                    FixedBytes::reclaim_step(slot.reborrow(), cleanup)
                })
                .unwrap();
                left = left.saturating_sub(64);
                let (place, state) = slot.observe().into_parts();
                assert_eq!(state.copied, left);
                assert_eq!(state.released, left == 0);
                assert!(!state.complete);
                // SAFETY: all bytes remain initialized, either sentinels or
                // zeroes. The observation ends before the next mutable step.
                let bytes = unsafe { place.get(state) }.as_array();
                for (index, byte) in bytes.iter().enumerate() {
                    assert_eq!(
                        *byte,
                        if (left..initialized).contains(&index) {
                            0
                        } else {
                            0x5a
                        }
                    );
                }
                if left == 0 {
                    assert_eq!(result, Reclaimed::Done);
                } else {
                    assert_eq!(result, Reclaimed::Progress);
                }
            }
        }

        check::<0>(0);
        for initialized in 0..=130 {
            check::<130>(initialized);
        }
    }
}
