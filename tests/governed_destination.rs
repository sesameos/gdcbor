#![cfg(feature = "std")]

use dcbor::ByteString;
use dcbor::bounded::governance::{Governor, Progress};
use dcbor::bounded::{BoundedError, Ceilings};

#[test]
fn exact_destination_consumes_one_plan_under_the_original_scope() {
    let group = Governor::new(Ceilings::UNLIMITED);
    let mut scope = group.serialization(Ceilings::UNLIMITED);
    let input = ByteString::from(vec![7; 130]);
    let plan = scope.prepare(&input).unwrap();
    drop(input);
    assert_eq!(plan.len(), 132);
    assert!(group.live_bytes() >= 132);
    let requested = group.requested_bytes();
    let mut destination = vec![0; plan.len()];
    plan.write(&mut destination).unwrap();
    assert_eq!(&destination[..2], &[0x58, 130]);
    assert_eq!(&destination[2..], &[7; 130]);
    assert_eq!(scope.usage().requested, requested);
    assert_eq!(group.live_bytes(), 0);
}

#[test]
fn rejected_abandoned_and_cancelled_destinations_release_the_plan() {
    let group = Governor::new(Ceilings::UNLIMITED);
    let mut scope = group.serialization(Ceilings::UNLIMITED);
    for size in [1, 3] {
        let plan = scope.prepare(&24u64).unwrap();
        assert_eq!(plan.len(), 2);
        let mut destination = vec![0xaa; size];
        assert!(matches!(
            plan.write(&mut destination),
            Err(BoundedError::OutputSize { measured: 2, provided }) if provided == size as u64
        ));
        assert_eq!(destination, vec![0xaa; size]);
        assert_eq!(scope.usage().live, 0);
    }
    drop(scope.prepare(&24u64).unwrap());
    assert_eq!(scope.usage().live, 0);
    let cancellation = scope.cancellation();
    let plan = scope.prepare(&24u64).unwrap();
    cancellation.cancel();
    let mut destination = [0xaa; 2];
    assert!(matches!(
        plan.write(&mut destination),
        Err(BoundedError::Refused(_))
    ));
    assert_eq!(destination, [0xaa; 2]);
    assert_eq!(scope.usage().live, 0);
}

/// Preparing and writing in resumed steps on other workers write the bytes
/// the one-call form writes, and hold nothing once complete.
#[test]
fn a_resumed_preparation_and_write_match_the_one_call_form() {
    let group = Governor::new(Ceilings::UNLIMITED);
    let source = vec!["é".repeat(80), "abc".repeat(80)];
    let expected = group.encode(&source, Ceilings::UNLIMITED).unwrap();
    let mut scope = group.serialization(Ceilings::UNLIMITED);
    let mut destination = vec![0; expected.as_ref().len()];
    let mut preparing = scope.start_prepare(&source);
    std::thread::scope(|threads| {
        let output = &mut destination;
        threads.spawn(move || {
            let plan = loop {
                match preparing.resume().unwrap() {
                    Progress::Advanced => {}
                    Progress::Complete(plan) => break plan,
                    outcome => panic!("unexpected preparation outcome: {outcome:?}"),
                }
            };
            assert!(matches!(preparing.resume().unwrap(), Progress::Finished));
            assert_eq!(plan.len(), output.len());
            let mut writing = plan.start_write(output);
            loop {
                match writing.resume().unwrap() {
                    Progress::Advanced => {}
                    Progress::Complete(()) => break,
                    outcome => panic!("unexpected write outcome: {outcome:?}"),
                }
            }
            assert_eq!(writing.usage().live, 0);
            assert!(matches!(writing.resume().unwrap(), Progress::Finished));
        });
    });
    assert_eq!(destination, expected.as_ref());
    drop(expected);
    assert_eq!(group.live_bytes(), 0);
}

/// A preparation or a write cancelled, or dropped, at any step releases the
/// plan, and reports the cancellation once.
#[test]
fn a_preparation_or_write_stopped_at_any_step_releases_the_plan() {
    let group = Governor::new(Ceilings::UNLIMITED);
    let source = vec![7u64; 40];
    let drained = |resume: &mut dyn FnMut() -> bool| {
        for _ in 0..10_000 {
            if resume() {
                return;
            }
        }
        panic!("cleanup did not finish");
    };
    for cut in 0.. {
        let mut scope = group.serialization(Ceilings::UNLIMITED);
        let mut output = [0; 42];
        let mut preparing = scope.start_prepare(&source);
        let mut left = cut;
        let mut plan = None;
        while left > 0 && plan.is_none() {
            left -= 1;
            if let Progress::Complete(done) = preparing.resume().unwrap() {
                plan = Some(done);
            }
        }
        let Some(plan) = plan else {
            preparing.cancel();
            drained(&mut || matches!(preparing.resume().unwrap(), Progress::Cancelled));
            assert_eq!(group.live_bytes(), 0, "cut {cut}: preparing");
            continue;
        };
        drop(preparing);
        assert_eq!(plan.len(), output.len());
        let mut writing = plan.start_write(&mut output);
        for _ in 0..left {
            if matches!(writing.resume().unwrap(), Progress::Complete(())) {
                assert_eq!(writing.usage().live, 0);
                return;
            }
        }
        writing.cancel();
        drained(&mut || matches!(writing.resume().unwrap(), Progress::Cancelled));
        assert_eq!(group.live_bytes(), 0, "cut {cut}: writing");
    }
}

/// A consumer's scheduler holds an operation between turns, so every resumable
/// form has a public name.
#[test]
fn a_consumer_can_hold_every_resumable_operation() {
    use dcbor::bounded::governance::{
        BorrowedDecoding, Decoding, DetachedDecoding, Encoding, Inspecting, Plan, Preparing,
        Writing,
    };
    let group = Governor::new(Ceilings::UNLIMITED);
    let mut scope = group.serialization(Ceilings::UNLIMITED);
    let mut decoding: Decoding<'_, '_, u64> = scope.start_decode(&[7]);
    assert!(decoding.resume().is_ok());
    drop(decoding);
    let mut decoding: BorrowedDecoding<'_, '_, u64> = scope.start_decode_borrowed(&[7]);
    assert!(decoding.resume().is_ok());
    drop(decoding);
    let mut decoding: DetachedDecoding<'_, '_, u64> = scope.start_decode_detached(&[7]);
    assert!(decoding.resume().is_ok());
    drop(decoding);
    let mut inspecting: Inspecting<'_, '_, u64> = scope.start_inspect(&[7]);
    assert!(inspecting.resume().is_ok());
    drop(inspecting);
    let mut encoding: Encoding<'_, '_> = scope.start_encode(&7u64);
    assert!(encoding.resume().is_ok());
    drop(encoding);
    let mut preparing: Preparing<'_, '_> = scope.start_prepare(&7u64);
    assert!(preparing.resume().is_ok());
    drop(preparing);
    let plan: Plan<'_> = scope.prepare(&24u64).unwrap();
    let mut output = [0; 2];
    let mut writing: Writing<'_, '_> = plan.start_write(&mut output);
    assert!(writing.resume().is_ok());
    drop(writing);
    assert_eq!(group.live_bytes(), 0);
}

#[test]
fn debugging_a_retained_value_never_formats_the_payload() {
    let group = Governor::new(Ceilings::UNLIMITED);
    let mut scope = group.serialization(Ceilings::UNLIMITED);
    let frame = b"\x66secret";
    let owned = scope.decode::<String>(frame).unwrap();
    let borrowed = scope.decode_borrowed::<String>(frame).unwrap();
    assert_eq!(owned.value(), "secret");
    assert_eq!(borrowed.value(), owned.value());
    for debug in [format!("{owned:?}"), format!("{borrowed:#?}")] {
        assert!(!debug.contains("secret"));
    }
}
