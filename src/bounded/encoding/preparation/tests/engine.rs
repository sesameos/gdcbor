//! The engine's paths within their bound, its cap, its refusals of invalid
//! protocols, and its two constructions agreeing.
import_stdlib!();

use super::{covered, measured, planned};
use crate::bounded::decode::construction::reclamation::{Place, Slot};
use crate::bounded::decode::initialization::{InitSteps, Initialize};
use crate::bounded::encoding::bounds::{Phases, PreparationTerms};
use crate::bounded::encoding::fixtures::{Empty, Inspected, InvalidProtocol, Pairs};
use crate::bounded::encoding::schema::Schema;
use crate::bounded::encoding::shape::Shape;
use crate::bounded::encoding::units::PreparationPlace;
use crate::bounded::encoding::{Preparation, encode_bound, prepare_bound};
use crate::bounded::{
    BoundedError, Call, Capacity, Family, Limits, Place as _, Places, Reservation, Session, Step,
    TURN, add, prepare, within,
};
use core::mem::MaybeUninit;
use core::ops::ControlFlow;
use core::ptr::NonNull;

/// The measurement caps the plan's arena at exactly what its source
/// appends: the plan grows to the cap and no further. A plan pass whose
/// source appends more than its measurement found (the cap planted one
/// short of it) is refused at the growth that would pass the cap.
#[test]
fn the_measurement_caps_the_plan_at_its_extent_and_no_further() {
    let source = crate::ByteString::from(vec![0x5a; 200]);
    let mut limits = Limits::unlimited();
    let (mut short, shape) = measured(&source, &mut limits);
    let appended = usize::try_from(shape.appended::<()>().expect("the extent fits in u64"))
        .expect("the extent fits in usize");
    // A two-byte head and 200 bytes; no map, so no gap.
    assert_eq!(appended, 202);
    assert_eq!(short.position().plan_cap, appended);
    let bound = prepare_bound::<Reservation, Family, ()>(shape).expect("the bound fits in u64");
    short.plan_cap = appended - 1;
    let refused = within("preparation capped short", bound, || {
        match short.step(&mut limits) {
            Ok(Step::Progress) => ControlFlow::Continue(()),
            Ok(other) => panic!(
                "a plan grew past its cap: {}",
                matches!(other, Step::Complete(_))
            ),
            Err(error) => ControlFlow::Break(error),
        }
    });
    assert_eq!(refused, BoundedError::PlanMismatch);
    drop(short);
    assert_eq!(limits.live_bytes(), 0);
    assert_eq!(
        Preparation::<Reservation, Family>::new(&source)
            .position()
            .plan_cap,
        usize::MAX
    );
    let plan = planned(&source, &mut limits);
    assert_eq!(plan.len(), appended);
    let encoded = plan
        .publish(&mut limits)
        .expect("an unlimited policy admits publication");
    assert_eq!(encoded.as_ref().len(), appended);
    assert_eq!(
        limits.live_bytes(),
        appended as u64,
        "the published encoding holds more than its capped arena"
    );
    drop(encoded);
    assert_eq!(limits.live_bytes(), 0);
}

/// Publication releases the plan's gap records and keeps its bytes as the
/// encoding, so an encoding retains less than the plan it publishes,
/// measured and bounded alike.
#[test]
fn an_encoding_retains_less_than_the_plan_it_publishes() {
    let source = Pairs((0..32u64).rev().map(|n| (n, vec![n; 4])).collect());
    let shape = Shape::of(&source, &mut Limits::unlimited()).expect("a map has a shape");
    let planned_bound = prepare_bound::<Reservation, Family, ()>(shape).expect("fits in u64");
    let encoded_bound = encode_bound::<Reservation, Family, ()>(shape).expect("fits in u64");
    let mut limits = Limits::unlimited();
    let plan = prepare(&source, &mut limits).expect("an unlimited policy prepares");
    let planned = limits.live_bytes();
    let encoded = plan
        .publish(&mut limits)
        .expect("an unlimited policy admits publication");
    let kept = limits.live_bytes();
    assert!(
        kept < planned,
        "publication released nothing: plan {planned}, encoding {kept}"
    );
    assert!(
        planned <= planned_bound.retained,
        "plan {planned} beyond {planned_bound:?}"
    );
    assert!(
        kept <= encoded_bound.retained,
        "encoding {kept} beyond {encoded_bound:?}"
    );
    assert!(
        encoded_bound.retained < planned_bound.retained,
        "the gaps publication releases are still counted: {encoded_bound:?}, {planned_bound:?}"
    );
    drop(encoded);
    assert_eq!(limits.live_bytes(), 0);
}

#[test]
fn shape_and_preparation_reject_the_same_invalid_map_protocols() {
    for protocol in InvalidProtocol::ALL {
        // Finite budgets ensure a backward cursor is a test failure rather
        // than a hung test if the validation regresses: every step admits a
        // value or requests a byte, so a run that spins is refused within
        // the budget, and a refusal ends it unrejected.
        let budget = || Limits::new(10_000, 1_000_000, 1_000_000);
        assert!(
            matches!(
                Shape::of(&protocol, &mut budget()),
                Err(BoundedError::PlanMismatch)
            ),
            "walk {protocol:?}"
        );
        let mut limits = budget();
        let mut preparation = Preparation::<Reservation, Family>::new(&protocol);
        let rejected = loop {
            match preparation.step(&mut limits) {
                Ok(Step::Progress) => {}
                Err(BoundedError::PlanMismatch) => break true,
                _ => break false,
            }
        };
        drop(preparation);
        assert!(rejected, "preparation {protocol:?}");
        assert_eq!(limits.live_bytes(), 0);
    }
}

/// Every engine path is prepared within the bound of its shape: long and
/// disordered texts, many gaps, root and nested unordered maps, keys that
/// are themselves maps or share long prefixes, misordered nested maps that
/// are permuted in place, and deep nesting.
#[test]
fn the_preparation_bound_covers_every_engine_path() {
    covered(&"x".repeat(70_000));
    covered(&format!("q{}", "\u{301}\u{316}".repeat(1024)));
    covered(&vec!["e\u{301}".to_string(); 64]);
    covered(&(0..300).map(|_| Empty).collect::<Vec<_>>());
    covered(&Pairs((0..200u64).rev().map(|n| (n, n)).collect()));
    covered(&vec![Pairs(
        (0..64u64).rev().map(|n| (n, vec![n; 4])).collect(),
    )]);
    covered(&vec![Pairs(
        (0..32u64)
            .rev()
            .map(|n| (format!("{}{n:03}", "k".repeat(200)), n))
            .collect(),
    )]);
    covered(&Pairs(
        (0..16u64)
            .rev()
            .map(|n| (Pairs(vec![(n, n), (n + 100, 0)]), vec![Empty, Empty]))
            .collect(),
    ));
    // A hundred and one frames open at once.
    let mut nested: Box<dyn Schema> = Box::new(7u64);
    for _ in 0..100 {
        nested = Box::new(vec![nested]);
    }
    covered(&nested);
}

/// Keys holding gapped maps are compacted in place before they are
/// compared: only compacted keys order canonically, `[{}, 1]` (`82 a0 01`)
/// before `[{}, {}]` (`82 a0 a0`). The smallest source taking each step of
/// compaction, light enough to run under Miri (`tests/miri-suites.txt`).
#[test]
fn keys_holding_gapped_maps_are_compacted_before_they_are_ordered() {
    let one: Vec<Box<dyn Schema>> = vec![Box::new(Empty), Box::new(1u64)];
    let two: Vec<Box<dyn Schema>> = vec![Box::new(Empty), Box::new(Empty)];
    let source = Pairs(vec![(two, 0u64), (one, 1u64)]);
    covered(&source);
    let mut limits = Limits::unlimited();
    let plan = prepare(&source, &mut limits).expect("an unlimited policy prepares");
    let encoded = plan
        .publish(&mut limits)
        .expect("an unlimited policy admits publication");
    assert_eq!(
        encoded.as_ref(),
        [0xa2, 0x82, 0xa0, 0x01, 0x01, 0x82, 0xa0, 0xa0, 0x00]
    );
    drop(encoded);
    assert_eq!(limits.live_bytes(), 0);
}

/// The composed peak covers a text normalized and copied beside every arena
/// a permuted map grew, and is at most every place's peak summed.
#[test]
fn the_peak_covers_each_phase_beside_the_kept_arenas() {
    let source: Vec<Box<dyn Schema>> = vec![
        Box::new(Pairs((0..256u64).rev().map(|n| (n, vec![n; 4])).collect())),
        Box::new(format!("q{}", "\u{301}\u{316}".repeat(4096))),
    ];
    covered(&source);
    let shape = Shape::of(&source, &mut Limits::unlimited()).expect("a fixture has a shape");
    let terms = PreparationTerms::of::<Reservation, Family, ()>(shape, Phases::BOTH)
        .expect("the terms fit in u64");
    let mut summed = 0u64;
    for &place in PreparationPlace::ALL {
        summed = add::<()>(summed, terms.term(place).peak).expect("the peaks fit in u64");
    }
    let peak = terms.peak::<()>().expect("the peak fits in u64");
    assert!(
        peak <= summed,
        "peak {peak} beyond the places' sum {summed}"
    );
    assert!(
        peak >= terms.term(PreparationPlace::Texts).peak,
        "peak {peak} below a text's normalization"
    );
}

/// A preparation admits an announced inspection of more values than a turn
/// holds in units of at most a turn's values, the remainder kept between
/// them: seven values as three, three and one, consecutively; then the
/// integer encodes exactly.
#[test]
fn a_preparation_admits_a_wide_inspection_a_turn_at_a_time() {
    let source = Inspected(7);
    let session = Session::new(Capacity::DEFAULT);
    let mut limits = Limits::recorded_unlimited(&session);
    let plan = planned(&source, &mut limits);
    limits.assert_units(TURN);
    let unit = |values| Call::Work { values, bytes: 0 };
    assert!(
        limits
            .calls()
            .windows(3)
            .any(|calls| calls == [unit(3), unit(3), unit(1)]),
        "seven inspected values not admitted as 3, 3, 1: {:?}",
        limits.calls()
    );
    let mut bytes = vec![0; plan.len()];
    plan.encode_into(&mut bytes, &mut Limits::unlimited())
        .expect("an unlimited policy admits the write");
    assert_eq!(bytes, [0x07]);
    drop((plan, limits));
    session.finish().unwrap_or_else(|incomplete| {
        panic!("the preparation's recording is incomplete: {incomplete:?}")
    });
}

/// A bignum being prepared is observed through the preparation's position:
/// the digits its scan has read, a quantum's eight at a time, then, its
/// head staged, the digits its emission has read, from none again to all of
/// them; and nothing once its staged bytes are erased.
#[cfg(feature = "num-bigint")]
#[test]
fn a_bignums_passes_are_observed_digit_unit_by_digit_unit() {
    // 2^4095: 64 digits, eight units per pass.
    let source = num_bigint::BigUint::from(1u8) << 4095usize;
    let shape = Shape::of(&source, &mut Limits::unlimited()).expect("a bignum has a shape");
    let bound = prepare_bound::<Reservation, Family, ()>(shape).expect("the bound fits in u64");
    let mut limits = Limits::unlimited();
    let mut preparation = Preparation::<Reservation, Family>::new(&source);
    let mut observed: Vec<(usize, bool)> = Vec::new();
    let plan = within("a bignum's preparation", bound, || {
        if let Some(position) = preparation.position().bignum
            && observed.last() != Some(&position)
        {
            observed.push(position);
        }
        match preparation
            .step(&mut limits)
            .expect("an unlimited preparation")
        {
            Step::Progress => ControlFlow::Continue(()),
            Step::Complete(plan) => ControlFlow::Break(plan),
            Step::Finished => panic!("finished without a plan"),
        }
    });
    assert_eq!(preparation.position().bignum, None);
    let expected: Vec<(usize, bool)> = [false, true]
        .into_iter()
        .flat_map(|emitting| (0..64).step_by(8).map(move |read| (read, emitting)))
        // Every digit read, the last quantum appended, then erased.
        .chain([(64, true)])
        .collect();
    assert_eq!(observed, expected);
    // Tag 2, a byte string of 512 bytes: a one, then zeros.
    assert_eq!(plan.len(), 1 + 3 + 512);
}

#[test]
fn overflowing_preparation_bounds_are_typed_errors() {
    let shape = Shape {
        extent: u64::MAX,
        instructions: 1,
        depth: 1,
        ..Shape::default()
    };
    assert_eq!(
        prepare_bound::<Reservation, Family, ()>(shape),
        Err(BoundedError::Overflow)
    );
}

/// The two constructions agree: a preparation initialized in place, one
/// admitted unit per part unit and per field ([`Initialize`]), is the
/// preparation [`Preparation::new`] builds, position for position; its
/// unit count is the declared list's, every unit taken and reported
/// complete exactly at the last; and a unit past the last is refused,
/// admitting and writing nothing.
#[test]
fn the_in_place_construction_is_the_constructed_one() {
    let source = vec![1u64, 2, 3];
    let mut limits = Limits::unlimited();
    let mut raw = MaybeUninit::<Preparation<'_, Reservation, Family>>::uninit();
    let mut units = 0usize;
    let steps = <Preparation<'_, Reservation, Family> as InitSteps>::INIT_STEPS;
    for unit in 0..steps {
        // SAFETY: `raw` is a stable, aligned destination this test owns
        // outright, reached only through this place; `units` counts exactly
        // the units written.
        let slot = unsafe { Slot::new(Place::root(NonNull::from(&mut raw)), &mut units) };
        let complete = Initialize::initialize_step(slot, &source as &dyn Schema, &mut limits)
            .expect("an unlimited initialization");
        assert_eq!(
            complete,
            unit + 1 == steps,
            "unit {unit} of {steps}: completion reported off the last unit"
        );
    }
    assert_eq!(units, steps);
    let attempts = limits.attempts();
    // SAFETY: as above.
    let slot = unsafe { Slot::new(Place::root(NonNull::from(&mut raw)), &mut units) };
    assert_eq!(
        <Preparation<'_, Reservation, Family> as Initialize<Limits>>::initialize_step(
            slot,
            &source,
            &mut limits
        ),
        Err(BoundedError::PlanMismatch),
        "a unit past the last was not refused"
    );
    assert_eq!(units, steps, "a refused unit advanced the count");
    assert_eq!(limits.attempts(), attempts, "a refused unit admitted work");
    // SAFETY: every unit of the preparation was written.
    let mut initialized = unsafe { raw.assume_init() };
    let constructed = Preparation::<Reservation, Family>::new(&source);
    assert_eq!(initialized.position(), constructed.position());
    // Both prepare the same plan.
    let step = |preparation: &mut Preparation<'_, Reservation, Family>, limits: &mut Limits| {
        let shape = Shape::of(&source, &mut Limits::unlimited()).expect("an array has a shape");
        let bound = prepare_bound::<Reservation, Family, ()>(shape).expect("fits in u64");
        within("preparation", bound, || match preparation.step(limits) {
            Ok(Step::Progress) => ControlFlow::Continue(()),
            Ok(Step::Complete(plan)) => ControlFlow::Break(plan.len()),
            other => panic!("{:?}", other.map(|_| ())),
        })
    };
    let mut constructed = constructed;
    assert_eq!(
        step(&mut initialized, &mut limits),
        step(&mut constructed, &mut limits)
    );
}
