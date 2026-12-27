//! The plan record's cleanup ([`Planned`]), driven record by record under a
//! recorded session, whose finish refuses while any owner, family, permit or
//! held obligation of it lives: the drained preparation is dropped in place,
//! so its arenas' and its own owners release their session references
//! exactly once. Planted control
//! `tests/data/controls/plan-preparation-undropped.patch` (the drained
//! preparation left in the record) keeps the session live.
use super::{OwnedPreparation, PlanDetail, PlanPhase, Prepare};
use crate::ByteString;
use crate::bounded::decode::Options;
use crate::bounded::decode::construction::cuts::{completed, every_cut, scope};
use crate::bounded::decode::construction::{
    Construction, DecodeOwner, DocumentDecoder, TypedValue,
};
use crate::bounded::{Capacity, Limits, Session};

/// The text "first", canonical.
const TEXT: [u8; 6] = [0x65, b'f', b'i', b'r', b's', b't'];

/// An initialized scope of `a` and the text decoded into a value it holds.
fn decoded(
    a: &mut Limits,
) -> (
    DecodeOwner<'static, Limits>,
    TypedValue<'static, ByteString, String, Limits>,
) {
    let owner = scope(a);
    let input = completed(owner.copy_input(&TEXT), a);
    let document = completed(DocumentDecoder::parse(input, Options::normalizing(8)), a);
    let value = completed(
        Construction::<'static, ByteString, String, Limits>::construct(document),
        a,
    );
    assert_eq!(value.value(), "first");
    (owner, value)
}

/// The record published and cleaned up, then cancelled at every step of its
/// task, its initialization prefix in part and whole and its preparation
/// under way: every capability released exactly once, and after `Done`,
/// released prefix or `PlanPhase::Done`, nothing admitted, initialization
/// and advance refused, and no preparation observed.
#[test]
fn a_plan_records_cleanup_releases_every_capability_and_admits_nothing_after_done() {
    every_cut(
        "a plan record",
        |a| {
            let (owner, value) = decoded(a);
            (owner, Prepare::new(value))
        },
        |detail: &PlanDetail<_, _>, released, what| {
            assert_eq!(
                detail.preparation, None,
                "{what}: a preparation observed after Done"
            );
            if released {
                assert_eq!(detail.phase, None, "{what}: a released record's phase read");
            } else {
                assert_eq!(detail.phase, Some(PlanPhase::Done), "{what}");
                assert_eq!(detail.source, None, "{what}: the released source observed");
            }
        },
    );
}

/// A published plan dropped, its record queued in the scope, and the scope
/// abandoned: the authority's drop releases the last reference and the
/// terminal drain reclaims the record, every capability released exactly
/// once.
#[test]
fn a_dropped_plan_is_released_by_its_scopes_terminal_drain() {
    let session = Session::new(Capacity::DEFAULT);
    let mut a = Limits::recorded_unlimited(&session);
    let (owner, value) = decoded(&mut a);
    let plan = completed(OwnedPreparation::prepare(value), &mut a);
    assert_eq!(plan.len(), TEXT.len());
    drop(plan);
    drop(owner);
    assert_eq!(a.live_bytes(), 0, "storage kept");
    drop(a);
    session.finish().unwrap_or_else(|incomplete| {
        panic!("the terminal drain's recording is no evidence: {incomplete:?}")
    });
}
