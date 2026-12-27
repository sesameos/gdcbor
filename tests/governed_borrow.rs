#![cfg(feature = "std")]

use dcbor::FixedBytes;
use dcbor::bounded::decode::{DecodeError, decode_borrowed_bound};
use dcbor::bounded::governance::{Governor, OperationBudget, Progress};
use dcbor::bounded::{BoundedError, Ceilings, LimitRefusal, ResourceBound};
use std::task::{Context, Poll, Waker};

fn frame() -> Vec<u8> {
    let mut input = vec![0x58, 130];
    input.extend(0..130);
    input
}

fn bound(input: &[u8]) -> ResourceBound {
    decode_borrowed_bound::<FixedBytes<130>, OperationBudget, LimitRefusal>(
        u64::try_from(input.len()).unwrap(),
    )
    .unwrap()
}

fn steps(input: &[u8]) -> std::ops::Range<u64> {
    0..bound(input).steps::<LimitRefusal>().unwrap()
}

#[test]
fn borrowed_bound_covers_publication_and_terminal_release() {
    let input = frame();
    let limit = bound(&input);
    let governor = Governor::new(Ceilings {
        work: limit.work(),
        requested: limit.allocated,
        live: limit.peak,
    });
    let mut scope = governor.serialization(Ceilings::UNLIMITED);
    let value = scope.decode_borrowed::<FixedBytes<130>>(&input).unwrap();
    assert!(scope.usage().live <= limit.retained);
    drop(value);
    let usage = scope.usage();
    assert_eq!(usage.live, 0);
    assert!(usage.work.bytes <= limit.bytes);
    assert!(usage.work.values <= limit.values);
    assert!(usage.peak <= limit.peak);
    assert!(usage.requested <= limit.allocated);
    assert!(matches!(
        decode_borrowed_bound::<FixedBytes<130>, OperationBudget, LimitRefusal>(u64::MAX),
        Err(BoundedError::Overflow)
    ));
}

#[test]
fn the_input_record_borrows_the_original_frame_under_a_smaller_request_budget() {
    let input = frame();
    let governor = Governor::new(Ceilings::UNLIMITED);
    let mut scope = governor.serialization(Ceilings::UNLIMITED);
    let result = scope.decode_borrowed::<FixedBytes<130>>(&input).unwrap();
    assert!(std::ptr::eq(result.encoded(), input.as_slice()));
    assert_eq!(result.value().as_bytes(), &input[2..]);
    let requested = scope.usage().requested;
    drop(result);
    assert_eq!(scope.usage().live, 0);
    let limit = Ceilings {
        requested,
        ..Ceilings::UNLIMITED
    };
    let mut owned = governor.serialization(limit);
    assert!(matches!(
        owned.decode::<FixedBytes<130>>(&input),
        Err(DecodeError::Resource(BoundedError::Refused(
            LimitRefusal::Requested
        )))
    ));
    assert_eq!(owned.usage().live, 0);
    let mut borrowed = governor.serialization(limit);
    drop(borrowed.decode_borrowed::<FixedBytes<130>>(&input).unwrap());
    assert_eq!(borrowed.usage().requested, requested);
    assert_eq!(governor.live_bytes(), 0);
}

#[test]
fn malformed_and_truncated_loans_never_publish_or_leak_the_input_record() {
    let governor = Governor::new(Ceilings::UNLIMITED);
    let frame = [0x43, 0, 0x80, 0xff];
    for invalid in (0..frame.len()).map(|end| &frame[..end]).chain([
        &[0x42, 1, 2][..],
        &[0x44, 1, 2, 3, 4],
        &[0x58, 3, 0, 0x80, 0xff],
        &[0x43, 0, 0x80, 0xff, 0],
        &[0x63, b'a', b'b', b'c'],
    ]) {
        assert!(
            matches!(
                governor.decode_borrowed::<FixedBytes<3>>(invalid, Ceilings::UNLIMITED),
                Err(DecodeError::Invalid(_))
            ),
            "accepted or misclassified {invalid:?}"
        );
        assert_eq!(governor.live_bytes(), 0);
    }
    assert!(matches!(
        governor.decode_borrowed::<FixedBytes<3>>(&[0x83, 0, 1, 2], Ceilings::UNLIMITED),
        Err(DecodeError::DepthLimit { limit: 0 })
    ));
    assert_eq!(governor.live_bytes(), 0);
    let value = governor
        .decode_borrowed::<FixedBytes<3>>(&frame, Ceilings::UNLIMITED)
        .unwrap();
    assert_eq!(value.value().as_array(), &[0, 0x80, 0xff]);
    assert!(std::ptr::eq(value.encoded(), frame.as_slice()));
    drop(value);
    assert_eq!(governor.live_bytes(), 0);
}

#[test]
fn a_borrowed_operation_suspended_for_group_capacity_resumes_the_same_admission() {
    let input = frame();
    let baseline = Governor::new(Ceilings::UNLIMITED);
    let mut measure = baseline.serialization(Ceilings::UNLIMITED);
    let measured = measure.decode_borrowed::<FixedBytes<130>>(&input).unwrap();
    let single = measure.usage();
    assert!(single.live > 0);
    drop(measured);

    let governor = Governor::new(Ceilings {
        live: single.peak,
        ..Ceilings::UNLIMITED
    });
    let held = governor
        .decode_borrowed::<FixedBytes<130>>(&input, Ceilings::UNLIMITED)
        .unwrap();
    let mut scope = governor.serialization(Ceilings::UNLIMITED);
    let mut operation = scope.start_decode_borrowed::<FixedBytes<130>>(&input);
    for _ in steps(&input) {
        match operation.resume().unwrap() {
            Progress::Advanced | Progress::Suspended(LimitRefusal::Turn) => {}
            Progress::Suspended(LimitRefusal::Storage) => {
                let waiting = operation.usage();
                assert!(matches!(
                    operation.resume().unwrap(),
                    Progress::Suspended(LimitRefusal::Storage)
                ));
                assert_eq!(operation.usage(), waiting);
                drop(held);
                for _ in steps(&input) {
                    match operation.resume().unwrap() {
                        Progress::Advanced | Progress::Suspended(LimitRefusal::Turn) => {}
                        Progress::Complete(value) => {
                            assert!(std::ptr::eq(value.encoded(), input.as_slice()));
                            assert_eq!(operation.usage(), single);
                            drop((operation, value));
                            assert_eq!(governor.live_bytes(), 0);
                            return;
                        }
                        other => panic!("unexpected resumed result: {other:?}"),
                    }
                }
                panic!("capacity was released but the decoder did not finish");
            }
            other => panic!("expected group capacity refusal: {other:?}"),
        }
    }
    panic!("the second decoder never reached the capacity boundary");
}

#[test]
fn failed_borrowed_construction_can_only_reclaim_even_after_cancellation() {
    let governor = Governor::new(Ceilings::UNLIMITED);
    let mut input = frame();
    input.push(0);
    for drain in [false, true] {
        let mut scope = governor.serialization(Ceilings::UNLIMITED);
        let mut operation = scope.start_decode_borrowed::<FixedBytes<130>>(&input);
        assert!(steps(&input).any(|_| match operation.resume() {
            Ok(Progress::Advanced | Progress::Suspended(LimitRefusal::Turn)) => false,
            Err(DecodeError::Invalid(_)) => true,
            other => panic!("trailing data escaped exact admission: {other:?}"),
        }));
        let failed = operation.usage();
        assert!(failed.requested > 0);
        operation.cancel();
        if drain {
            for _ in steps(&input) {
                match operation.resume().unwrap() {
                    Progress::Advanced | Progress::Suspended(LimitRefusal::Turn) => {}
                    Progress::Failed => break,
                    other => panic!("terminal error changed during retirement: {other:?}"),
                }
            }
            assert!(matches!(operation.resume().unwrap(), Progress::Finished));
            assert_eq!(operation.usage().live, 0);
        }
        drop(operation);
        assert_eq!(scope.usage().requested, failed.requested);
        assert_eq!(scope.usage().live, 0);
        assert_eq!(governor.live_bytes(), 0);
    }
}

#[test]
fn cancellation_after_the_last_construction_step_prevents_publication() {
    let input = frame();
    let governor = Governor::new(Ceilings::UNLIMITED);
    let mut scope = governor.serialization(Ceilings::UNLIMITED);
    let mut baseline = scope.start_decode_borrowed::<FixedBytes<130>>(&input);
    let cut = steps(&input)
        .find(|_| match baseline.resume().unwrap() {
            Progress::Advanced | Progress::Suspended(LimitRefusal::Turn) => false,
            Progress::Complete(_) => true,
            other => panic!("unexpected baseline result: {other:?}"),
        })
        .expect("baseline must publish");
    drop(baseline);
    assert!(cut > 0);
    assert_eq!(governor.live_bytes(), 0);
    for group in [false, true] {
        let mut scope = governor.serialization(Ceilings::UNLIMITED);
        let cancellation = if group {
            governor.cancellation()
        } else {
            scope.cancellation()
        };
        let mut operation = scope.start_decode_borrowed::<FixedBytes<130>>(&input);
        for _ in 0..cut {
            assert!(matches!(
                operation.resume().unwrap(),
                Progress::Advanced | Progress::Suspended(LimitRefusal::Turn)
            ));
        }
        assert!(operation.usage().live > 0);
        cancellation.cancel();
        assert!(matches!(
            operation.resume(),
            Err(DecodeError::Resource(BoundedError::Refused(
                LimitRefusal::Cancelled
            )))
        ));
        drop(operation);
        assert_eq!(governor.live_bytes(), 0);
    }
}

#[test]
fn every_borrowed_suspension_retires_without_publication_on_cancel_or_drop() {
    let input = frame();
    let governor = Governor::new(Ceilings::UNLIMITED);
    for cut in steps(&input) {
        for explicit in [false, true] {
            let mut scope = governor.serialization(Ceilings::UNLIMITED);
            let mut operation = scope.start_decode_borrowed::<FixedBytes<130>>(&input);
            for _ in 0..cut {
                match operation.resume().unwrap() {
                    Progress::Advanced | Progress::Suspended(LimitRefusal::Turn) => {}
                    Progress::Complete(result) => {
                        assert!(std::ptr::eq(result.encoded(), input.as_slice()));
                        assert!(matches!(operation.resume().unwrap(), Progress::Finished));
                        drop((result, operation));
                        assert_eq!(governor.live_bytes(), 0);
                        return;
                    }
                    outcome => panic!("unexpected construction outcome: {outcome:?}"),
                }
            }
            if explicit {
                operation.cancel();
                for _ in steps(&input) {
                    match operation.resume().unwrap() {
                        Progress::Advanced | Progress::Suspended(LimitRefusal::Turn) => {}
                        Progress::Cancelled => break,
                        outcome => panic!("unexpected retirement outcome: {outcome:?}"),
                    }
                }
                assert!(matches!(operation.resume().unwrap(), Progress::Finished));
                assert_eq!(operation.usage().live, 0);
            }
            drop(operation);
            assert_eq!(governor.live_bytes(), 0);
        }
    }
    panic!("borrowed construction never published");
}

#[test]
fn queued_results_keep_their_permits_until_receiver_loss_or_async_completion() {
    let governor = Governor::new(Ceilings::UNLIMITED);
    let input = frame();
    for (abandon, cancel) in [(true, false), (false, true), (false, false)] {
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        let mut scope = governor.serialization(Ceilings::UNLIMITED);
        let result = scope.decode_borrowed::<FixedBytes<130>>(&input).unwrap();
        let held = scope.usage();
        assert!(held.live > 0);
        sender.try_send(result).unwrap();
        drop(sender);
        assert_eq!(scope.usage(), held);
        if abandon {
            drop(receiver);
        } else {
            let original = input.as_slice();
            let mut task = Box::pin(async move {
                let retained = receiver.try_recv().unwrap();
                let mut ready = false;
                std::future::poll_fn(|cx| {
                    if ready {
                        Poll::Ready(())
                    } else {
                        ready = true;
                        cx.waker().wake_by_ref();
                        Poll::Pending
                    }
                })
                .await;
                assert!(std::ptr::eq(retained.encoded(), original));
                assert_eq!(retained.value().as_bytes(), &original[2..]);
            });
            assert!(
                task.as_mut()
                    .poll(&mut Context::from_waker(Waker::noop()))
                    .is_pending()
            );
            assert_eq!(scope.usage(), held);
            std::thread::scope(|threads| {
                threads
                    .spawn(move || {
                        if cancel {
                            drop(task);
                            return;
                        }
                        assert!(
                            task.as_mut()
                                .poll(&mut Context::from_waker(Waker::noop()))
                                .is_ready()
                        );
                    })
                    .join()
                    .unwrap();
            });
        }
        assert_eq!(scope.usage().live, 0);
        assert_eq!(scope.usage().requested, held.requested);
        assert!(scope.usage().cleanup.values > held.cleanup.values);
        assert_eq!(governor.live_bytes(), 0);
    }
}
