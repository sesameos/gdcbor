//! The preparation's tests, by concern: window custody and cleanup
//! (`custody`), the engine's paths and its construction (`engine`), the
//! shape walk and discovery (`shape`), and place attribution
//! (`attribution`). The helpers below are the drivers they share.
use super::{Preparation, Prepared};
use crate::bounded::encoding::prepare_bound;
use crate::bounded::encoding::schema::Schema;
use crate::bounded::encoding::shape::Shape;
use crate::bounded::{BTreeMap, Family, Limits, Reservation, Step, WriteWork, within};
use core::ops::ControlFlow;

#[cfg(feature = "std")]
mod attribution;
mod custody;
mod engine;
mod shape;

/// `source`'s preparation stepped through its measurement under `limits`,
/// the measured shape its own.
fn measured<'a>(
    source: &'a dyn Schema,
    limits: &mut Limits,
) -> (Preparation<'a, Reservation, Family>, Shape) {
    let mut preparation = Preparation::<Reservation, Family>::new(source);
    let shape = Shape::of(source, &mut Limits::unlimited()).expect("a fixture has a shape");
    let bound = prepare_bound::<Reservation, Family, ()>(shape).expect("the bound fits in u64");
    within("measurement", bound, || {
        match preparation.measure_step(limits).expect("measurement") {
            Some(shape) => {
                assert_eq!(preparation.shape(), Some(shape));
                ControlFlow::Break(())
            }
            None => {
                assert_eq!(preparation.shape(), None, "a shape before its measurement");
                ControlFlow::Continue(())
            }
        }
    });
    (preparation, shape)
}

/// `source`'s plan, prepared within the bound of its shape under `limits`.
fn planned(source: &dyn Schema, limits: &mut Limits) -> Prepared<Reservation> {
    let shape = Shape::of(source, &mut Limits::unlimited()).expect("a fixture has a shape");
    let bound = prepare_bound::<Reservation, Family, ()>(shape).expect("the bound fits in u64");
    let mut preparation = Preparation::<Reservation, Family>::new(source);
    within("preparation", bound, || {
        match preparation.step(limits).expect("an unlimited preparation") {
            Step::Progress => ControlFlow::Continue(()),
            Step::Complete(plan) => ControlFlow::Break(plan),
            Step::Finished => unreachable!("preparation finished without a plan"),
        }
    })
}

/// The shape of `source` and what preparing it reported, requested, held at
/// its peak, and what its published plan holds.
fn prepared(source: &dyn Schema) -> (Shape, WriteWork, u64, u64, u64) {
    let shape = Shape::of(source, &mut Limits::unlimited()).expect("a fixture has a shape");
    let mut limits = Limits::unlimited();
    let plan = planned(source, &mut limits);
    let retained = limits.live_bytes();
    assert!(shape.extent >= plan.len() as u64, "{shape:?}");
    drop(plan);
    assert_eq!(limits.live_bytes(), 0);
    (
        shape,
        limits.used(),
        limits.requested_bytes(),
        limits.peak_bytes(),
        retained,
    )
}

/// `source` prepared within every quantity of the bound of its shape.
fn covered(source: &dyn Schema) {
    let (shape, used, requested, peak, retained) = prepared(source);
    let bound = prepare_bound::<Reservation, Family, ()>(shape).expect("the bound fits in u64");
    assert!(
        bound.covers(used, requested, peak, retained),
        "{shape:?}: used {used:?}, requested {requested}, peak {peak}, retained {retained}; {bound:?}"
    );
}

/// A tree of eight nested maps keyed `0..8`, each holding one entry: while
/// an inner map's entry cursor is open its parent's is too.
fn nested_trees() -> BTreeMap<u64, BTreeMap<u64, u64>> {
    (0..8u64)
        .map(|key| (key, BTreeMap::from([(key, key)])))
        .collect()
}
