//! Every scalar's binding, by one definition: a value written whole in one
//! admitted unit and erased in one.
use super::text::wipe_window;
use super::*;
use crate::ExactFrom;
use half::f16;

/// A scalar read from a node's kind: the one statement of what each accepts
/// and how it refuses the rest, which its construction here and its
/// projection (`decode::project`) both read.
pub(crate) trait Scalar: Sized {
    fn read(kind: Kind<'_>) -> Result<Self, crate::Error>;
}

/// The binding of the type whose [`Scalar`] implementation it is given, under
/// that implementation's own constant parameters.
macro_rules! scalar {
    (
        impl $(<$(const $name:ident: $bound:ty),*>)? Scalar for $ty:ty { $read:item }
    ) => {
        impl $(<$(const $name: $bound),*>)? Scalar for $ty { $read }

        // SAFETY: initial: `Written::Empty`, nothing written. state: `Written`
        // records whether the scalar is written; it acquires nothing.
        // admission: the one cleanup unit is admitted before it marks the
        // state, a refusal changing nothing. cleanup: the scalar owns no child
        // resources and needs no destructor; cleanup erases a written one's
        // bytes by volatile writes and marks it empty, allocating nothing and
        // never unwinding. done: nothing initialized owns anything, so
        // releasing the record without `Drop` is sound. order: one unit from
        // either state, `Done` each time; an empty one's writes nothing.
        // depth: a leaf. count: one call.
        unsafe impl<A: Allocator, $($(const $name: $bound,)*)?> Reclaim<A> for $ty {
            const DISPATCH_DEPTH: usize = 1;
            type State = Written;
            const INITIAL: Written = Written::Empty;

            fn reclaim_step(
                mut slot: Slot<'_, Self, Written>,
                cleanup: &mut Cleanup<'_, A>,
            ) -> BoundedResult<Reclaimed, A> {
                let (place, state) = slot.parts();
                match *state {
                    Written::Empty => STEP.admit(cleanup)?,
                    Written::Initialized => {
                        let bytes = place.as_ptr(state).cast::<u8>();
                        // SAFETY: the scalar's own bytes, held exclusively
                        // through its slot and writable whatever their
                        // value; it owns nothing the writes would lose.
                        unsafe { wipe_window(core::mem::size_of::<Self>(), || bytes, cleanup)? };
                        *state = Written::Empty;
                    }
                }
                Ok(Reclaimed::Done)
            }

            /// One call, which is `Done`.
            fn remaining(_: PeekSlot<'_, Self, Written>) -> Option<u64> {
                Some(1)
            }

            /// A scalar owns no permit.
            fn observe_permits(
                _: PeekSlot<'_, Self, Written>,
                _: &mut dyn CustodySink<A::Permit>,
            ) -> PermitsObserved {
                PermitsObserved::Complete
            }
        }
        // SAFETY: admission: `sized::<Self>()` is admitted before the only
        // write. state: the state becomes `Initialized` with the write;
        // errors leave the destination uninitialized and the empty state
        // safe to reclaim. done: `Done` follows the whole value's write.
        // escape: nothing derived from the place is returned or kept.
        // provenance: the write goes through the slot's place. order: a build
        // from any state but `Empty` is refused `PlanMismatch`, nothing
        // changed. cost: `scalar_cost::<$ty>()` is the one admitted write and
        // the one erasure.
        unsafe impl<A: Allocator, $($(const $name: $bound,)*)?> InPlace<A> for $ty {
            const COST: ConstructionCost = crate::const_cost!(scalar_cost::<$ty>());
            const WIRE: crate::bounded::decode::Options = crate::bounded::decode::Options::SCALAR;

            fn build_step<'b>(
                ctx: BindingContext<'b, '_, '_, '_, Self, A>,
                a: &mut A,
            ) -> ConstructResult<Building<'b, Self>, A> {
                let node = ctx.node();
                let assembly = ctx.assembly();
                let mut slot = ctx.into_slot();
                let (place, state) = slot.parts();
                if *state != Written::Empty {
                    return Err(BoundedError::PlanMismatch.into());
                }
                sized::<Self>().admit(a)?;
                let value = <Self as Scalar>::read(node.ok_or_else(wrong_type)?.kind())
                    .map_err(crate::bounded::decode::DecodeError::Invalid)?;
                // SAFETY: the slot pairs the place with this state, which is
                // empty: nothing to drop, the write admitted above.
                unsafe { place.write(state, value) };
                *state = Written::Initialized;
                // SAFETY: the whole value was written above, by an admitted
                // unit, and the state records it.
                Ok(Building::Done(unsafe { assembly.assemble() }))
            }
        }
    };
}

scalar! {
    impl Scalar for () {
        fn read(kind: Kind<'_>) -> Result<Self, crate::Error> {
            match kind {
                Kind::Null => Ok(()),
                _ => Err(crate::Error::WrongType),
            }
        }
    }
}

scalar! {
    impl Scalar for bool {
        fn read(kind: Kind<'_>) -> Result<Self, crate::Error> {
            match kind {
                Kind::Bool(value) => Ok(value),
                _ => Err(crate::Error::WrongType),
            }
        }
    }
}

macro_rules! integers {
    ($($ty:ty),* $(,)?) => {$(
        scalar! {
            impl Scalar for $ty {
                fn read(kind: Kind<'_>) -> Result<Self, crate::Error> {
                    let value = match kind {
                        Kind::Unsigned(n) => i128::from(n),
                        Kind::Negative(n) => i128::from(n),
                        _ => return Err(crate::Error::WrongType),
                    };
                    Self::try_from(value).map_err(|_| crate::Error::OutOfRange)
                }
            }
        }
    )*};
}
integers!(u8, u16, u32, u64, usize, i8, i16, i32, i64);

/// An integer of a declared range (`ranged.rs`): its primitive's reading, then
/// its one checked constructor.
macro_rules! ranged {
    ($($ranged:ident => $integer:ty),* $(,)?) => {$(
        scalar! {
            impl<const MIN: $integer, const MAX: $integer> Scalar
                for deranged::$ranged<MIN, MAX>
            {
                fn read(kind: Kind<'_>) -> Result<Self, crate::Error> {
                    Self::new(<$integer as Scalar>::read(kind)?).ok_or(crate::Error::OutOfRange)
                }
            }
        }
    )*};
}
crate::ranged::ranged_integers!(ranged);

macro_rules! floats {
    ($($ty:ty),*) => {$(
        scalar! {
            impl Scalar for $ty {
                fn read(kind: Kind<'_>) -> Result<Self, crate::Error> {
                    match kind {
                        Kind::Float(n) => Self::exact_from_f64(n),
                        Kind::Unsigned(n) => Self::exact_from_u64(n),
                        Kind::Negative(n) => Self::exact_from_i128(i128::from(n)),
                        _ => return Err(crate::Error::WrongType),
                    }
                    .ok_or(crate::Error::OutOfRange)
                }
            }
        }
    )*};
}
floats!(f16, f32, f64);

#[cfg(test)]
mod tests {
    use super::super::super::reclamation::{Build, Place, with_cleanup};
    use super::super::super::stable::Pending;
    use super::*;
    use crate::bounded::Limits;
    use core::{mem::MaybeUninit, ptr::NonNull};

    /// `T` built from `wire`, no byte of it zero, then cleaned up: a refused
    /// unit leaves every byte as written, the admitted one zeroes them all.
    fn erased<T: InPlace<Limits, State = Written>>(wire: &[u8]) {
        let what = core::any::type_name::<T>();
        let mut policy = Limits::unlimited();
        let document = crate::bounded::decode::decode(wire, 1, &mut policy).unwrap();
        let mut value = MaybeUninit::<T>::uninit();
        let mut session = Session::new(T::INITIAL);
        let mut pending = Pending::deferred();
        // SAFETY: the test owns the destination, reached through this place
        // alone and always paired with its session.
        let place = unsafe { Place::<T, Build>::root(NonNull::from(&mut value)) };
        for expected in [Built::Progress, Built::Done] {
            // SAFETY: as above.
            let slot = unsafe { Slot::new(place, &mut session) };
            let context = Context::root(&document, slot, &mut pending);
            assert_eq!(
                build::<T, Limits>(context, &mut policy).unwrap(),
                expected,
                "{what}"
            );
        }
        let bytes = place.as_ptr(&mut session).cast::<u8>();
        let all = |holds: fn(u8) -> bool| {
            // SAFETY: a scalar has no padding, and construction wrote every
            // byte of it, which cleanup overwrites and never leaves
            // uninitialized.
            (0..core::mem::size_of::<T>()).all(|at| holds(unsafe { bytes.add(at).read_volatile() }))
        };
        assert!(all(|byte| byte != 0), "{what}: the fixture has a zero byte");
        // The session's begin unit, then the scalar's one.
        for expected in [Reclaimed::Progress, Reclaimed::Done] {
            policy.refuse_next();
            // SAFETY: as above.
            let slot = unsafe { Slot::new(place, &mut session) };
            assert!(
                with_cleanup(&mut policy, |cleanup| reclaim::<T, Limits>(slot, cleanup)).is_err()
            );
            policy.clear_refusal();
            assert!(all(|byte| byte != 0), "{what}: a refused unit erased");
            // SAFETY: as above.
            let slot = unsafe { Slot::new(place, &mut session) };
            assert_eq!(
                with_cleanup(&mut policy, |cleanup| reclaim::<T, Limits>(slot, cleanup)).unwrap(),
                expected,
                "{what}"
            );
        }
        assert!(all(|byte| byte == 0), "{what}: a byte survived cleanup");
    }

    /// Cleanup zeroes every byte of a written scalar, of every width and
    /// kind.
    #[test]
    fn cleanup_erases_every_byte_of_a_written_scalar() {
        erased::<bool>(&[0xf5]);
        erased::<u8>(&[0x18, 0xff]);
        erased::<i8>(&[0x20]);
        erased::<u16>(&[0x19, 0xff, 0xff]);
        erased::<i16>(&[0x20]);
        erased::<u32>(&[0x1a, 0xff, 0xff, 0xff, 0xff]);
        erased::<i32>(&[0x20]);
        erased::<u64>(&[0x1b, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]);
        erased::<i64>(&[0x20]);
        // Zero lies outside this range: erasure writes bytes, not a value.
        erased::<deranged::RangedU16<256, { u16::MAX }>>(&[0x19, 0xff, 0xff]);
        // 1.1 in each width: no byte of any is zero.
        erased::<f16>(&[0xf9, 0x3c, 0x66]);
        erased::<f32>(&[0xfa, 0x3f, 0x8c, 0xcc, 0xcd]);
        erased::<f64>(&[0xfb, 0x3f, 0xf1, 0x99, 0x99, 0x99, 0x99, 0x99, 0x9a]);
    }
}
