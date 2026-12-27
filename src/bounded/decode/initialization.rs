//! Small, admitted writes into stable, uninitialized internal metadata, and
//! the one protocol of every value built in place from them: a value wider
//! than one admitted write is never assigned whole, but built unit by unit
//! into the storage that holds it ([`Initialize`]). Every such value is
//! declared once, as the ordered list of its nested parts and its scalar
//! fields ([`in_place!`]), from which both its unit count and its
//! construction are generated, so no count is kept by hand beside what it
//! counts. A value its holder builds and destroys again, each time in place,
//! is held in one cell ([`InPlaceCell`]).
use super::construction::reclamation::{Mode, Place, Slot};
use super::construction::stable::QUANTUM;
use crate::bounded::{Allocator, BoundedError, BoundedResult, Caller, Unit, WriteWork, mul, widen};
use core::mem::MaybeUninit;
use core::ptr::NonNull;

/// Any one field written: one value and at most a quantum of bytes. What a
/// bound counts per field of a type it does not name.
pub(crate) const FIELD: crate::bounded::Capped<Caller> =
    crate::bounded::Capped::new(Caller, 1, QUANTUM as u64);

/// Every field of a `T` written once, in `steps` units: one value each and
/// the fields' own bytes, disjoint parts of a `T`, at most its size
/// together. What a bound counts for the initialization of a type it names.
pub(crate) fn fields<T, R>(steps: usize) -> Result<WriteWork, BoundedError<R>> {
    Ok(WriteWork::new(
        mul(widen(steps)?, FIELD.values())?,
        widen(core::mem::size_of::<T>())?,
    ))
}

/// One field written, admitted first: one value and the field's bytes. The
/// factory constructs only resource-free metadata, with bounded execution
/// independent of input length, and the caller records the field's
/// initialization before returning. Writing never reads or drops what the
/// place held: a field written twice leaks its first value, never reads it.
///
/// Every write of a destination initialized field by field goes through a
/// [`Slot`] of it and its unit count, by [`init_field!`], which discharges
/// this obligation by field syntax over the slot's place.
///
/// # Safety
/// `place` is valid for a write of a `T` and aligned for it.
pub(crate) unsafe fn field<T, A: Allocator>(
    place: *mut T,
    make: impl FnOnce() -> T,
    a: &mut A,
) -> BoundedResult<(), A> {
    // One field written: one value and the field's bytes. The caller
    // supplies the place.
    const { Unit::<Caller>::written::<T>(Caller) }.admit(a)?;
    // SAFETY: forwarded from the caller.
    unsafe { place.write(make()) };
    Ok(())
}

/// The units in which a value is built in place ([`Initialize`]): a
/// constant of its type, the same whatever policy builds it, so a
/// composite's count is the sum of its parts'. Generated with the
/// construction it counts ([`in_place!`]).
pub(crate) trait InitSteps {
    const INIT_STEPS: usize;
}

/// A value built in place, unit by unit, into stable uninitialized storage
/// under a policy `A`: the one protocol of every such value, declared by
/// [`in_place!`].
///
/// # Safety
/// `initialize_step`, given a slot whose count is the units written into its
/// place since that storage was last empty, writes exactly the unit the count
/// selects, through the slot's place alone, each a field write admitted
/// before it is made, and advances the count by one; a refused unit writes
/// nothing and leaves the count. It is true exactly when the count reaches
/// [`InitSteps::INIT_STEPS`], the value then whole, and refused at or past
/// it, changing nothing. No unit acquires a resource, so a partial prefix
/// owns nothing and needs no destruction.
pub(crate) unsafe trait Initialize<A: Allocator>: InitSteps + Sized {
    /// What each unit is built from, given again to every unit.
    type Args;

    /// One admitted unit of the value's construction in `slot`.
    fn initialize_step(
        slot: Slot<'_, Self, usize>,
        args: Self::Args,
        a: &mut A,
    ) -> BoundedResult<bool, A>;
}

/// The units of the part a projection of `V` reaches ([`InitSteps`]): how
/// [`in_place!`] counts a part from its field alone, in a constant.
pub(crate) const fn steps_of<V, T: InitSteps>(_: fn(&V) -> &T) -> usize {
    T::INIT_STEPS
}

/// The units of the part a place projects to ([`InitSteps`]): how
/// [`init_parts!`] counts a part from its field alone.
pub(crate) const fn part_steps<T: InitSteps, M: Mode>(_: &Place<T, M>) -> usize {
    T::INIT_STEPS
}

/// Write field `$field` (a path of field names) of the destination `$slot`,
/// a `Slot<'_, T, usize>` pairing it with its units initialized, in one
/// admitted unit ([`field`]). The caller advances the units.
///
/// Sound for any slot: the slot's place is valid, aligned and writable for
/// its value for the slot's whole borrow ([`Place::root`]), and field syntax
/// on the value's raw pointer reaches a field within it without dereferencing
/// anything or forming a reference, so the write is in bounds and aligned.
macro_rules! init_field {
    ($slot:expr, $($field:ident).+, $make:expr, $a:expr) => {{
        let (place, units) = $slot.parts();
        let raw = place.as_ptr(units);
        // SAFETY: a field of the slot's own destination, reached by field
        // syntax on its raw pointer: valid and aligned for the write.
        unsafe {
            $crate::bounded::decode::initialization::field(
                ::core::ptr::addr_of_mut!((*raw).$($field).+),
                $make,
                $a,
            )
        }
    }};
}
pub(crate) use init_field;

/// The next unit of the nested parts of the destination `$slot`, a
/// `Slot<'_, T, usize>`, built in order from its unit `$base`: each part, a
/// field `$field` (a path of field names) built from `$args`
/// ([`Initialize`]), holds its own type's units ([`part_steps`]). The first
/// part the slot's units fall short of takes the unit, its own units the
/// parent's less the parts' before it, and the enclosing function returns
/// `Ok(false)`; once every part is whole, the macro evaluates to the units
/// they hold together with `$base`, where the parent's own fields follow.
/// Whether the parent's units reach each part's end, and its start, are
/// boundary predicates (`Predicate::Prefix`) recorded to the policy `$a`.
///
/// Sound for any slot: units are initialized in order, so the parent's
/// count less a part's start is exactly what that part holds, its own
/// custody, and its place is a field of the parent's, reached by field
/// syntax.
macro_rules! init_parts {
    ($slot:expr, $a:expr, $base:expr $(, $($field:ident).+ => $args:expr)* $(,)?) => {{
        let base: usize = $base;
        $(
            let base = {
                let (place, units) = $slot.parts();
                // SAFETY: a field of the slot's own destination, reached by
                // field syntax on its raw pointer, forming no reference.
                let part = unsafe {
                    place.project(|value| ::core::ptr::addr_of_mut!((*value).$($field).+))
                };
                let end = base
                    .checked_add($crate::bounded::decode::initialization::part_steps(&part))
                    .ok_or($crate::bounded::BoundedError::Overflow)?;
                if $crate::bounded::boundary::Bound::new(
                    $crate::bounded::boundary::Predicate::Prefix,
                    end,
                )
                .below(&mut *$a, *units)
                {
                    let short = $crate::bounded::boundary::Bound::new(
                        $crate::bounded::boundary::Predicate::Prefix,
                        *units,
                    )
                    .exceeded(&mut *$a, base);
                    let mut part_units = units
                        .checked_sub(base)
                        .filter(|_| !short)
                        .ok_or($crate::bounded::BoundedError::PlanMismatch)?;
                    // SAFETY: the part's place is a field of the slot's own
                    // destination; its units are its own (above).
                    let slot = unsafe {
                        $crate::bounded::decode::construction::reclamation::Slot::new(
                            part,
                            &mut part_units,
                        )
                    };
                    $crate::bounded::decode::initialization::Initialize::initialize_step(
                        slot,
                        $args,
                        &mut *$a,
                    )?;
                    *units = base + part_units;
                    return Ok(false);
                }
                end
            };
        )*
        base
    }};
}
pub(crate) use init_parts;

/// Declare a value built in place: its [`InitSteps`] and its [`Initialize`]
/// implementations, both generated from one ordered list of its nested parts
/// (each a field built from its own arguments, holding its own type's
/// units, [`init_parts!`]) and then its scalar fields (each one admitted
/// unit written by its factory, [`init_field!`], a field gated by `cfg`
/// counted and written only where it exists). The count is the parts'
/// units and the fields' number; the construction takes the unit the
/// count selects. Nothing is restated: adding, removing or reordering an
/// entry changes both together.
///
/// The declaration is two ordinary items, so every reader of the source,
/// the unsafe census among them, reads it as code: the `InitSteps` impl
/// with an empty body, and the `unsafe impl` of `Initialize` whose one
/// function's parameter is what each unit is built from (its pattern and
/// type, given to every unit; the fields' factories may read it) and whose
/// body is the list, `parts(field = args, ..);` then
/// `fields(field = factory, ..);`. The `unsafe impl` carries the type's own
/// `// SAFETY:` comment: that every factory builds only resource-free
/// metadata, and that the parts' and fields' places are disjoint fields of
/// the value, which field syntax guarantees.
macro_rules! in_place {
    (
        $(#[$steps_doc:meta])*
        impl $(<$($steps_param:tt $(: $steps_bound:path)?),* $(,)?>)?
            InitSteps for $steps_ty:ty {}
        $(#[$init_doc:meta])*
        unsafe impl $(<$($init_param:tt $(: $init_bound:path)?),* $(,)?>)?
            Initialize<$a:ident> for $init_ty:ty
        {
            $(#[$args_doc:meta])*
            fn initialize_step($args:tt: $args_ty:ty) {
                parts($($($part:ident).+ = $part_args:expr),* $(,)?);
                fields($($(#[$attr:meta])* $($field:ident).+ = $make:expr),* $(,)?);
            }
        }
    ) => {
        $(#[$steps_doc])*
        impl<$($($steps_param $(: $steps_bound)?),*)?>
            $crate::bounded::decode::initialization::InitSteps for $steps_ty
        {
            const INIT_STEPS: usize = 0
                $(+ $crate::bounded::decode::initialization::steps_of(
                    |value: &Self| &value.$($part).+,
                ))*
                + {
                    let fields: &[()] = &[$($(#[$attr])* ()),*];
                    fields.len()
                };
        }

        $(#[$init_doc])*
        unsafe impl<$($($init_param $(: $init_bound)?),*)?>
            $crate::bounded::decode::initialization::Initialize<$a> for $init_ty
        {
            $(#[$args_doc])*
            type Args = $args_ty;

            fn initialize_step(
                mut slot: $crate::bounded::decode::construction::reclamation::Slot<'_, Self, usize>,
                $args: $args_ty,
                a: &mut $a,
            ) -> $crate::bounded::BoundedResult<bool, $a> {
                let base = $crate::bounded::decode::initialization::init_parts!(
                    slot,
                    a,
                    0
                    $(, $($part).+ => $part_args)*
                );
                // The fields follow the parts, one unit each in their order:
                // the first whose remaining count reaches zero takes the unit.
                // A count short of the parts' end is refused, nothing written.
                let mut rest = slot
                    .custody()
                    .checked_sub(base)
                    .ok_or($crate::bounded::BoundedError::PlanMismatch)?;
                $(
                    $(#[$attr])*
                    {
                        match rest {
                            0 => {
                                $crate::bounded::decode::initialization::init_field!(
                                    slot,
                                    $($field).+,
                                    $make,
                                    a
                                )?;
                                let units = slot.custody();
                                *units += 1;
                                return Ok(
                                    *units
                                        == <Self as $crate::bounded::decode::initialization::InitSteps>::INIT_STEPS,
                                );
                            }
                            _ => rest -= 1,
                        }
                    }
                )*
                // At or past the last unit: refused, nothing written.
                let _ = rest;
                Err($crate::bounded::BoundedError::PlanMismatch)
            }
        }
    };
}
pub(crate) use in_place;

/// A value its holder builds in place, uses, and destroys again in place,
/// each time in the cell's own storage ([`Initialize`]): its storage, and
/// the units of its construction written since it was last destroyed.
/// Present exactly when that count is the value's [`InitSteps::INIT_STEPS`].
/// A partial prefix owns nothing, so it is never read and needs no
/// destruction. The one place a value so held is reached as a value or as
/// uninitialized bytes: the count changes only here, as each unit commits
/// and at the value's destruction, so every access's invariant is kept by
/// this type alone.
pub(crate) struct InPlaceCell<V: InitSteps> {
    value: MaybeUninit<V>,
    units: usize,
}

impl<V: InitSteps> InPlaceCell<V> {
    /// A cell holding nothing: its holder builds its value
    /// ([`Self::build_step`]).
    pub(crate) const fn new() -> Self {
        Self {
            value: MaybeUninit::uninit(),
            units: 0,
        }
    }

    /// The units of the value's construction written since it was last
    /// destroyed: its [`InitSteps::INIT_STEPS`] exactly when it is present.
    pub(crate) fn initialized(&self) -> usize {
        self.units
    }

    /// Whether the value is present.
    fn present(&self) -> bool {
        self.units == V::INIT_STEPS
    }

    /// The value, while it is present.
    pub(crate) fn get(&self) -> Option<&V> {
        // SAFETY: present, every unit of its construction written since its
        // last destruction (`present`); the count changes only in
        // `build_step`, as each unit commits, and in `retire`.
        self.present()
            .then(|| unsafe { self.value.assume_init_ref() })
    }

    /// The value, exclusively, while it is present.
    pub(crate) fn get_mut(&mut self) -> Option<&mut V> {
        // SAFETY: as `get`.
        self.present()
            .then(|| unsafe { self.value.assume_init_mut() })
    }

    /// One admitted unit of the value's construction from `args` into the
    /// cell's own storage; true once it is present. Refused once present
    /// ([`Initialize`]). Named apart from the cell's own construction in its
    /// parent's place, which is the trait's.
    pub(crate) fn build_step<A: Allocator>(
        &mut self,
        args: V::Args,
        a: &mut A,
    ) -> BoundedResult<bool, A>
    where
        V: Initialize<A>,
    {
        // SAFETY: the place is rooted at an exclusive borrow of the cell's
        // own storage, valid, aligned and writable for a value, and no place
        // derived from it outlives this call; its units are `units`, exactly
        // the units written since the last destruction (`retire`), so every
        // unit written lands in uninitialized storage and no live owner is
        // overwritten.
        let slot =
            unsafe { Slot::new(Place::root(NonNull::from(&mut self.value)), &mut self.units) };
        V::initialize_step(slot, args, a)
    }

    /// Destroy the present value in place, once it holds nothing more its
    /// holder's cleanup releases: what its drop still releases is its
    /// owners' session references. Its storage is then free for the next
    /// construction. A cell holding no value is unchanged but for its count,
    /// cleared: a partial prefix owns nothing.
    pub(crate) fn retire(&mut self) {
        if self.present() {
            // SAFETY: present (above); the count is cleared below, so no
            // read, step or later drop reaches the destroyed value.
            unsafe { self.value.assume_init_drop() };
        }
        self.units = 0;
    }
}

in_place! {
    /// A cell's construction in its parent's place: its count alone, its
    /// storage left uninitialized ([`InPlaceCell::new`]'s state).
    impl<V: InitSteps> InitSteps for InPlaceCell<V> {}
    // SAFETY: the one unit writes the cell's count, zero, by field syntax
    // through the slot's place, admitted first; its storage is left
    // uninitialized, which a count of zero records, and nothing is acquired.
    unsafe impl<V: InitSteps, A: Allocator> Initialize<A> for InPlaceCell<V> {
        fn initialize_step((): ()) {
            parts();
            fields(units = || 0);
        }
    }
}

/// A cell dropped destroys its present value ([`InPlaceCell::retire`]); its
/// `MaybeUninit` storage has no drop glue of its own.
impl<V: InitSteps> Drop for InPlaceCell<V> {
    fn drop(&mut self) {
        self.retire();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bounded::Limits;

    /// Two scalar fields and nothing nested.
    #[derive(Debug, PartialEq, Eq)]
    struct Leaf {
        a: u8,
        b: u16,
    }

    in_place! {
        impl InitSteps for Leaf {}
        // SAFETY: two scalar fields by field syntax, nothing acquired.
        unsafe impl<A: Allocator> Initialize<A> for Leaf {
            fn initialize_step((): ()) {
                parts();
                fields(a = || 1, b = || 2);
            }
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    struct Inner {
        x: u8,
    }

    /// Two nested parts, a field reached by a path, a field built from the
    /// arguments, and an entry `cfg` removes, which is neither counted nor
    /// written.
    #[derive(Debug, PartialEq, Eq)]
    struct Composite {
        first: Leaf,
        second: Leaf,
        nested: Inner,
        tag: u32,
    }

    in_place! {
        impl InitSteps for Composite {}
        // SAFETY: parts and scalar fields by field syntax, nothing acquired.
        unsafe impl<A: Allocator> Initialize<A> for Composite {
            fn initialize_step(tag: u32) {
                parts(first = (), second = ());
                fields(
                    nested.x = || 3,
                    tag = || tag,
                    #[cfg(any())]
                    absent = || 0,
                );
            }
        }
    }

    /// Step `V`'s construction from `args` under a policy refusing every
    /// admission once: each refused unit changes nothing, each admitted one
    /// advances the count by exactly one, completion is reported at the last
    /// unit alone, and a unit past it is refused.
    fn built<V: Initialize<Limits>>(args: V::Args) -> V
    where
        V::Args: Copy,
    {
        let mut limits = Limits::unlimited().refusing_each();
        let mut raw = MaybeUninit::<V>::uninit();
        let mut units = 0usize;
        let mut admitted = 0usize;
        // Twice the units: each is refused once, then admitted.
        for _ in 0..2 * V::INIT_STEPS {
            let before = units;
            // SAFETY: `raw` is a stable destination this test owns outright,
            // reached only through this place; `units` counts its units.
            let slot = unsafe { Slot::new(Place::root(NonNull::from(&mut raw)), &mut units) };
            match V::initialize_step(slot, args, &mut limits) {
                Ok(complete) => {
                    admitted += 1;
                    assert_eq!(
                        units,
                        before + 1,
                        "an admitted unit advanced the count by one"
                    );
                    assert_eq!(
                        complete,
                        units == V::INIT_STEPS,
                        "completion off the last unit"
                    );
                }
                Err(BoundedError::Refused(_)) => {
                    assert_eq!(units, before, "a refused unit advanced the count");
                }
                Err(error) => panic!("unit {before}: {error:?}"),
            }
        }
        assert_eq!(admitted, V::INIT_STEPS);
        // SAFETY: as above.
        let slot = unsafe { Slot::new(Place::root(NonNull::from(&mut raw)), &mut units) };
        assert_eq!(
            V::initialize_step(slot, args, &mut Limits::unlimited()),
            Err(BoundedError::PlanMismatch),
            "a unit past the last was not refused"
        );
        assert_eq!(units, V::INIT_STEPS);
        // SAFETY: every unit was written, each exactly once.
        unsafe { raw.assume_init() }
    }

    /// The count is the parts' units and the fields present, the entry
    /// `cfg` removes excluded; every field holds its factory's value.
    #[test]
    fn a_declared_value_is_counted_and_built_from_its_one_list() {
        assert_eq!(Leaf::INIT_STEPS, 2);
        assert_eq!(Composite::INIT_STEPS, 2 * Leaf::INIT_STEPS + 2);
        assert_eq!(
            built::<Composite>(0x5eed),
            Composite {
                first: Leaf { a: 1, b: 2 },
                second: Leaf { a: 1, b: 2 },
                nested: Inner { x: 3 },
                tag: 0x5eed,
            }
        );
    }

    /// A cell built in its parent's place holds nothing; built in its own
    /// storage it holds its value whole exactly at its last unit, and its
    /// retirement leaves it empty and buildable again.
    #[test]
    fn a_cell_holds_its_value_exactly_while_built_and_is_rebuilt_after_retirement() {
        let mut cell = built::<InPlaceCell<Composite>>(());
        assert_eq!(cell.initialized(), 0);
        assert!(cell.get().is_none());
        let mut limits = Limits::unlimited();
        for round in 0..2u32 {
            for unit in 0..Composite::INIT_STEPS {
                assert!(
                    cell.get().is_none(),
                    "round {round}: present at unit {unit}"
                );
                let complete = cell.build_step(round, &mut limits).expect("unlimited");
                assert_eq!(complete, unit + 1 == Composite::INIT_STEPS);
            }
            assert_eq!(cell.get().map(|value| value.tag), Some(round));
            assert_eq!(
                cell.build_step(round, &mut limits),
                Err(BoundedError::PlanMismatch),
                "a present value was built over"
            );
            cell.retire();
            assert!(cell.get().is_none());
            assert_eq!(cell.initialized(), 0);
        }
    }
}
