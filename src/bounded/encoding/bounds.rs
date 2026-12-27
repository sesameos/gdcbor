//! The resource bounds of a preparation, of its measurement alone, of an
//! encoding and of an owned preparation, each a pure function of the
//! source's [`Shape`] and the policy's types, composed from the per-place
//! terms the engine charges (`terms`).
mod terms;

pub(super) use terms::PreparationTerms;

use super::owned::Planned;
use super::shape::Shape;
use super::units::PreparationPlace;
use super::writer::publish_bound;
use crate::bounded::decode::construction::in_place::InPlace;
use crate::bounded::decode::construction::{DecodeInput, OperationTerms};
use crate::bounded::{
    Allocator, BoundedError, MAX_HEAD_LEN, Origin, Places, ResourceBound, WriteWork, mul, widen,
};

/// The passes of a [`super::Preparation`] a bound covers: its measurement
/// alone, what [`Shape::of`] runs ([`measure_bound`]), the measurement then
/// the plan pass over the same arenas, what every preparation runs
/// ([`prepare_bound`]), or the plan pass alone, what a measured preparation
/// still runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Phases {
    measure: bool,
    plan: bool,
}

impl Phases {
    /// The measurement pass alone.
    pub(crate) const MEASURE: Self = Self {
        measure: true,
        plan: false,
    };
    /// The measurement, then the plan pass.
    pub(crate) const BOTH: Self = Self {
        measure: true,
        plan: true,
    };
    /// The plan pass alone: the bound of a measured preparation's remaining
    /// steps.
    pub(crate) const PLAN: Self = Self {
        measure: false,
        plan: true,
    };

    /// How many passes traverse the source.
    const fn passes(self) -> u64 {
        self.measure as u64 + self.plan as u64
    }
}

/// The [`ResourceBound`] of measuring a source of `shape` ([`Shape::of`]):
/// the measurement pass alone ([`Phases::MEASURE`]), every arena it grows
/// released after it by its drop, which admits nothing.
///
/// # Errors
/// [`BoundedError::Overflow`] when a quantity does not fit in `u64`.
pub fn measure_bound<P, O: Origin, R>(shape: Shape) -> Result<ResourceBound, BoundedError<R>> {
    PreparationTerms::of::<P, O, R>(shape, Phases::MEASURE)?
        .bound()?
        .checked_followed_by(ResourceBound::default())
        .ok_or(BoundedError::Overflow)
}

/// The [`ResourceBound`] of a [`super::Preparation`] of a source of
/// `shape`, from its first step to publication or to any failure, and its
/// cleanup ([`super::Preparation::reclaim_step`]): every place the engine
/// charges, each a term of its own (`terms::PreparationTerms`), over both
/// passes. `P` is the policy's permit and `O` its origin: the custody a
/// text's continuation is rewritten with is of both.
///
/// # Errors
/// [`BoundedError::Overflow`] when a quantity does not fit in `u64`: refused,
/// never saturated.
pub fn prepare_bound<P, O: Origin, R>(shape: Shape) -> Result<ResourceBound, BoundedError<R>> {
    PreparationTerms::of::<P, O, R>(shape, Phases::BOTH)?.bound()
}

/// The [`ResourceBound`] of [`crate::bounded::encode`] of a value of
/// `shape`: its preparation ([`prepare_bound`]), then its publication in
/// place ([`publish_bound`] of the plan's bytes, at most, and of a widest
/// head's gap per map, the most its gaps omit), which releases the
/// gap records: what the encoding retains is the plan's byte arena alone.
///
/// # Errors
/// [`BoundedError::Overflow`] when a quantity does not fit in `u64`.
pub fn encode_bound<P, O: Origin, R>(shape: Shape) -> Result<ResourceBound, BoundedError<R>> {
    let terms = PreparationTerms::of::<P, O, R>(shape, Phases::BOTH)?;
    let plan = terms.term(PreparationPlace::PlanBytes).retained;
    let encoding = ResourceBound {
        peak: plan,
        retained: plan,
        ..ResourceBound::default()
    };
    let omitted = mul(shape.maps, widen(MAX_HEAD_LEN)?)?;
    let emitted = publish_bound::<R>(shape.appended()?, omitted)?;
    terms
        .bound()?
        .checked_then(emitted)
        .and_then(|published| published.checked_followed_by(encoding))
        .ok_or(BoundedError::Overflow)
}

/// The [`ResourceBound`] of an [`super::OwnedPreparation`] of a published
/// value of `shape`: the plan's record, initialized field by field, and the
/// preparation and its cleanup ([`prepare_bound`]). The source value is
/// accounted by its decode. The plan is kept in place, so retained storage
/// is conservatively the preparation's peak: transient overlap that need not
/// remain at publication is included.
///
/// # Errors
/// [`BoundedError::Overflow`] when a quantity does not fit in `u64`.
pub fn owned_prepare_bound<I, T, A, R>(shape: Shape) -> Result<ResourceBound, BoundedError<R>>
where
    I: DecodeInput<A>,
    T: InPlace<A>,
    A: Allocator,
{
    owned_prepare_terms::<I, T, A, R>(shape)?.bound()
}

/// The terms of an owned preparation ([`owned_prepare_bound`]): its
/// operation's, whose task is the preparation, everything it holds at its
/// peak kept in place as what publication retains.
pub(crate) fn owned_prepare_terms<I, T, A, R>(
    shape: Shape,
) -> Result<OperationTerms, BoundedError<R>>
where
    I: DecodeInput<A>,
    T: InPlace<A>,
    A: Allocator,
{
    let preparation = prepare_bound::<A::Permit, A::Origin, R>(shape)?;
    let task = preparation
        .checked_followed_by(ResourceBound {
            peak: preparation.peak,
            retained: preparation.peak,
            ..ResourceBound::default()
        })
        .ok_or(BoundedError::Overflow)?;
    OperationTerms::of::<Planned<'static, I, T, A>, A, R>(
        Planned::<'static, I, T, A>::INIT_STEPS,
        task,
    )
}

/// The work of enumerating `shape`'s hash tables, each by the one bucket
/// cursor: what each pass charges. None where no hash table is encoded.
fn bucket_work<R>(shape: Shape) -> Result<WriteWork, BoundedError<R>> {
    #[cfg(any(feature = "hashbrown", feature = "custom-std-collections"))]
    {
        super::buckets::bucket_work::<R>(shape.bucket_tables, shape.buckets, shape.bucket_entries)
    }
    #[cfg(not(any(feature = "hashbrown", feature = "custom-std-collections")))]
    {
        let _ = shape;
        Ok(WriteWork::default())
    }
}
