//! Ordinary serialization selects policy and retains owned results.
#![cfg(feature = "std")]

use dcbor::bounded::governance::{Governor, Progress};
use dcbor::bounded::{BoundedError, Ceilings, LimitRefusal};

#[test]
fn retained_codec_transfers_between_workers_and_publishes_once() {
    let governor = Governor::new(Ceilings::UNLIMITED);
    let source = vec!["é".repeat(80), "abc".repeat(80)];
    let expected = governor.encode(&source, Ceilings::UNLIMITED).unwrap();
    let mut serialization = governor.serialization(Ceilings::UNLIMITED);
    let mut encoding = serialization.start_encode(&source);
    assert!(matches!(encoding.resume().unwrap(), Progress::Advanced));
    let encoded = std::thread::scope(|threads| {
        threads
            .spawn(move || {
                for _ in 0..100_000 {
                    match encoding.resume().unwrap() {
                        Progress::Advanced => {}
                        Progress::Complete(value) => {
                            assert!(matches!(encoding.resume().unwrap(), Progress::Finished));
                            return value;
                        }
                        outcome => panic!("unexpected encoding outcome: {outcome:?}"),
                    }
                }
                panic!("encoding did not finish");
            })
            .join()
            .unwrap()
    });
    assert_eq!(encoded.as_ref(), expected.as_ref());
    // The one-shot decoding's work, unscheduled: what the scheduled
    // decoding below must admit exactly, however its turns cut it.
    let mut one_shot = governor.serialization(Ceilings::UNLIMITED);
    let reference = one_shot.decode::<Vec<String>>(encoded.as_ref()).unwrap();
    let one_shot_work = one_shot.usage().work;
    let before = serialization.usage().work;
    let mut decoding = serialization.start_decode::<Vec<String>>(encoded.as_ref());
    // A scope's initialization admits several units, more than one turn's
    // quantum: the first call may spend its turn within a step, its
    // admissions retained.
    let first = decoding.resume();
    assert!(
        matches!(first, Ok(Progress::Advanced)),
        "the first decoding step: {first:?}"
    );
    let decoded = std::thread::scope(|threads| {
        threads
            .spawn(move || {
                for _ in 0..100_000 {
                    match decoding.resume().unwrap() {
                        Progress::Advanced => {}
                        Progress::Complete(value) => {
                            assert!(matches!(decoding.resume().unwrap(), Progress::Finished));
                            return value;
                        }
                        outcome => panic!("unexpected decoding outcome: {outcome:?}"),
                    }
                }
                panic!("decoding did not finish");
            })
            .join()
            .unwrap()
    });
    assert_eq!(decoded.value(), &source);
    let after = serialization.usage().work;
    assert_eq!(
        (after.values - before.values, after.bytes - before.bytes),
        (one_shot_work.values, one_shot_work.bytes),
        "the scheduled decoding admitted other work than the one-shot decoding: a \
         suspension re-admitted or lost a unit"
    );
    drop((decoded, reference, encoded, expected));
    assert_eq!(governor.live_bytes(), 0);
}

#[test]
fn retained_decode_drop_at_every_cut_releases_on_another_worker() {
    let governor = Governor::new(Ceilings::UNLIMITED);
    for cut in 0..10_000 {
        let mut serialization = governor.serialization(Ceilings::UNLIMITED);
        let mut decoding = serialization.start_decode::<Vec<String>>(b"\x82\x65hello\x65world");
        let mut complete = false;
        for _ in 0..cut {
            match decoding.resume().unwrap() {
                Progress::Advanced => {}
                Progress::Complete(value) => {
                    assert_eq!(value.value(), &["hello", "world"]);
                    drop(value);
                    complete = true;
                    break;
                }
                outcome => panic!("unexpected decoding outcome: {outcome:?}"),
            }
        }
        std::thread::scope(|threads| threads.spawn(move || drop(decoding)).join().unwrap());
        assert_eq!(governor.live_bytes(), 0, "cut {cut}");
        if complete {
            return;
        }
    }
    panic!("no completion cut reached");
}

#[test]
fn retained_decode_terminal_refusal_never_remints_authority() {
    let governor = Governor::new(Ceilings::UNLIMITED);
    let mut serialization = governor.serialization(Ceilings {
        work: dcbor::bounded::WriteWork::new(0, 0),
        ..Ceilings::UNLIMITED
    });
    let mut decoding = serialization.start_decode::<String>(b"\x65hello");
    assert!(matches!(
        decoding.resume(),
        Err(dcbor::bounded::decode::DecodeError::Resource(
            BoundedError::Refused(LimitRefusal::Work)
        ))
    ));
    for _ in 0..1000 {
        match decoding.resume().unwrap() {
            Progress::Advanced => {}
            Progress::Failed => {
                assert!(matches!(decoding.resume().unwrap(), Progress::Finished));
                assert_eq!(decoding.usage().live, 0);
                return;
            }
            outcome => panic!("terminal refusal restarted decoding: {outcome:?}"),
        }
    }
    panic!("cleanup did not finish");
}

#[test]
fn cancelling_after_terminal_failure_cannot_reclassify_it() {
    let governor = Governor::new(Ceilings::UNLIMITED);
    let mut serialization = governor.serialization(Ceilings {
        work: dcbor::bounded::WriteWork::new(0, 0),
        ..Ceilings::UNLIMITED
    });
    let source = 7u64;
    let mut encoding = serialization.start_encode(&source);
    assert!(matches!(
        encoding.resume(),
        Err(BoundedError::Refused(LimitRefusal::Work))
    ));
    encoding.cancel();
    for _ in 0..1000 {
        match encoding.resume().unwrap() {
            Progress::Advanced => {}
            Progress::Failed => {
                assert_eq!(encoding.usage().live, 0);
                assert!(matches!(encoding.resume().unwrap(), Progress::Finished));
                return;
            }
            outcome => panic!("failure reclassified: {outcome:?}"),
        }
    }
    panic!("failed encoding cleanup did not finish");
}

#[test]
fn explicit_cancellation_completes_without_becoming_failure() {
    let governor = Governor::new(Ceilings::UNLIMITED);
    let mut serialization = governor.serialization(Ceilings::UNLIMITED);
    let mut decoding = serialization.start_decode::<String>(b"\x65hello");
    decoding.cancel();
    for _ in 0..1000 {
        match decoding.resume().unwrap() {
            Progress::Advanced => {}
            Progress::Cancelled => {
                assert_eq!(decoding.usage().live, 0);
                assert!(matches!(decoding.resume().unwrap(), Progress::Finished));
                return;
            }
            outcome => panic!("cancellation reclassified: {outcome:?}"),
        }
    }
    panic!("cancelled decoding cleanup did not finish");
}

/// A task that moves between workers holds every resumable handle, and its
/// result, across its own yields. The compiler proves such a future `Send`
/// with every lifetime forgotten, so a handle whose `Send` rests on one
/// lifetime, or on two that are equal, is refused here, where moving the
/// handle itself to a scoped thread is not.
#[test]
fn every_handle_and_result_is_held_across_a_yield_in_a_spawned_task() {
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    async fn yielded() {
        let mut ready = false;
        std::future::poll_fn(|_| {
            if std::mem::replace(&mut ready, true) {
                Poll::Ready(())
            } else {
                Poll::Pending
            }
        })
        .await;
    }
    /// Resume `$handle` to its result, yielding between slices and once more
    /// while the result is held.
    macro_rules! completed {
        ($handle:expr, |$result:ident| $read:expr) => {{
            let mut handle = $handle;
            loop {
                if let Progress::Complete($result) = handle.resume().unwrap() {
                    yielded().await;
                    break $read;
                }
                yielded().await;
            }
        }};
    }
    async fn copied(governor: &Governor, frame: &[u8]) -> Vec<u64> {
        let mut scope = governor.serialization(Ceilings::UNLIMITED);
        completed!(scope.start_decode::<Vec<u64>>(frame), |kept| kept
            .value()
            .clone())
    }
    async fn borrowed(governor: &Governor, frame: &[u8]) -> Vec<u64> {
        let mut scope = governor.serialization(Ceilings::UNLIMITED);
        completed!(scope.start_decode_borrowed::<Vec<u64>>(frame), |kept| {
            assert_eq!(kept.encoded().as_ptr(), frame.as_ptr());
            kept.value().clone()
        })
    }
    async fn detached(governor: &Governor, frame: &[u8]) -> Vec<u64> {
        let mut scope = governor.serialization(Ceilings::UNLIMITED);
        completed!(scope.start_decode_detached::<Vec<u64>>(frame), |kept| kept
            .value()
            .clone())
    }
    async fn forwarded(governor: &Governor, frame: &[u8]) -> Vec<u64> {
        let mut scope = governor.serialization(Ceilings::UNLIMITED);
        let inspected = completed!(scope.start_inspect::<Vec<u64>>(frame), |inspected| {
            inspected
        });
        let encoded = completed!(scope.start_encode(&inspected), |encoded| encoded);
        assert_eq!(encoded.as_ref(), frame);
        let plan = completed!(scope.start_prepare(&inspected), |plan| plan);
        let mut written = vec![0; plan.len()];
        completed!(plan.start_write(&mut written), |done| done);
        assert_eq!(written, frame);
        copied(governor, &written).await
    }
    fn spawned<F: Future<Output = Vec<u64>> + Send + 'static>(task: F) -> Vec<u64> {
        std::thread::spawn(move || {
            let mut task = pin!(task);
            let mut context = Context::from_waker(Waker::noop());
            loop {
                if let Poll::Ready(values) = task.as_mut().poll(&mut context) {
                    return values;
                }
            }
        })
        .join()
        .unwrap()
    }

    let governor = Governor::new(Ceilings::UNLIMITED);
    macro_rules! held {
        ($($handles:ident),+) => {$({
            let owner = governor.clone();
            let frame = vec![0x82, 1, 2];
            let task = async move { $handles(&owner, &frame).await };
            assert_eq!(spawned(task), [1, 2], stringify!($handles));
            assert_eq!(governor.live_bytes(), 0, stringify!($handles));
        })+};
    }
    held!(copied, borrowed, detached, forwarded);
}

#[cfg(feature = "derive")]
#[test]
fn unit_schemas_delegate_null_validation_and_cleanup() {
    #[derive(Debug, PartialEq, dcbor::CBORBoundedDecodable)]
    #[repr(align(64))]
    struct Aligned;

    #[derive(Debug, PartialEq, dcbor::CBORBoundedDecodable)]
    #[cbor(tag = 42)]
    struct TaggedUnit;

    let governor = Governor::new(Ceilings::UNLIMITED);
    let mut serialization = governor.serialization(Ceilings::UNLIMITED);
    let native = serialization.decode::<()>(b"\xf6").unwrap();
    let aligned = serialization.decode::<Aligned>(b"\xf6").unwrap();
    let tagged = serialization.decode::<TaggedUnit>(b"\xd8\x2a\xf6").unwrap();
    assert_eq!(native.value(), &());
    assert_eq!(aligned.value(), &Aligned);
    assert_eq!(tagged.value(), &TaggedUnit);
    drop((native, aligned, tagged));
    assert_eq!(serialization.usage().live, 0);

    for wire in [&b"\x00"[..], &b"\x80"[..], &b"\xf5"[..]] {
        assert!(serialization.decode::<()>(wire).is_err());
        assert!(serialization.decode::<Aligned>(wire).is_err());
        assert_eq!(serialization.usage().live, 0);
    }
    assert!(serialization.decode::<TaggedUnit>(b"\xd8\x2a\x00").is_err());
    assert!(serialization.decode::<TaggedUnit>(b"\xd8\x2b\xf6").is_err());
    assert_eq!(governor.live_bytes(), 0);
}

#[test]
fn results_outlive_the_call_and_release_on_another_thread() {
    let governor = Governor::new(Ceilings::UNLIMITED);
    let encoded = governor.encode("hello", Ceilings::UNLIMITED).unwrap();
    assert_eq!(encoded.as_ref(), b"\x65hello");
    let decoded = governor
        .decode::<String>(encoded.as_ref(), Ceilings::UNLIMITED)
        .unwrap();
    assert_eq!(decoded.value(), "hello");
    assert!(governor.live_bytes() > 0);
    std::thread::spawn(move || drop((encoded, decoded)))
        .join()
        .unwrap();
    assert_eq!(governor.live_bytes(), 0);
    assert!(governor.cleanup_used().values > 0);
}

#[test]
fn refusal_and_cancellation_leave_no_storage() {
    let governor = Governor::new(Ceilings::UNLIMITED);
    let tiny = Ceilings {
        live: 0,
        ..Ceilings::UNLIMITED
    };
    assert!(governor.encode("hello", tiny).is_err());
    assert_eq!(governor.live_bytes(), 0);
    governor.cancellation().cancel();
    assert!(matches!(
        governor.encode("hello", Ceilings::UNLIMITED),
        Err(BoundedError::Refused(LimitRefusal::Cancelled))
    ));
    assert!(
        governor
            .decode::<String>(b"\x65hello", Ceilings::UNLIMITED)
            .is_err()
    );
    assert_eq!(governor.live_bytes(), 0);
}

#[test]
fn concurrent_calls_share_one_storage_ceiling() {
    use std::sync::{Arc, Barrier};

    let governor = Governor::new(Ceilings {
        live: 4096,
        ..Ceilings::UNLIMITED
    });
    let start = Arc::new(Barrier::new(4));
    std::thread::scope(|threads| {
        let mut workers = Vec::new();
        for _ in 0..4 {
            let governor = governor.clone();
            let start = start.clone();
            workers.push(threads.spawn(move || {
                start.wait();
                for _ in 0..32 {
                    match governor.encode("hello", Ceilings::UNLIMITED) {
                        Ok(encoded) => assert_eq!(encoded.as_ref(), b"\x65hello"),
                        Err(BoundedError::Refused(LimitRefusal::Storage)) => {}
                        Err(error) => panic!("unexpected concurrent encoding failure: {error}"),
                    }
                    assert!(governor.live_bytes() <= 4096);
                }
            }));
        }
        for worker in workers {
            worker.join().unwrap();
        }
    });
    assert_eq!(governor.live_bytes(), 0);
    assert!(governor.peak_bytes() <= 4096);
    // Once contention ends, the same group remains usable.
    let encoded = governor.encode("hello", Ceilings::UNLIMITED).unwrap();
    assert_eq!(encoded.as_ref(), b"\x65hello");
    drop(encoded);
    assert_eq!(governor.live_bytes(), 0);
}

/// A scheduler waits for live storage asleep. An encoding the group has no
/// room for beside a held result is refused for storage and sleeps; another
/// thread drops the result, whose release wakes it, and it completes with
/// everything it had admitted, the work of an unobstructed one. Registering
/// before each resume is what makes the wake impossible to miss, whichever
/// side of the refusal the release falls on.
#[test]
fn a_release_wakes_an_encoding_asleep_for_storage() {
    use std::sync::{Arc, Condvar, Mutex, mpsc};
    use std::time::Duration;

    // What one resumed encoding needs at once, and what a result holds: the
    // ceiling below is one byte short of both together.
    let source = "hello".to_string();
    let measuring = Governor::new(Ceilings::UNLIMITED);
    let result = measuring.encode(&source, Ceilings::UNLIMITED).unwrap();
    let kept = measuring.live_bytes();
    drop(result);
    let mut unobstructed = measuring.serialization(Ceilings::UNLIMITED);
    let mut encoding = unobstructed.start_encode(&source);
    while !matches!(encoding.resume().unwrap(), Progress::Complete(_)) {}
    drop(encoding);
    let (alone, peak) = (unobstructed.usage().work, unobstructed.usage().peak);

    let signal = Arc::new((Mutex::new(0u64), Condvar::new()));
    let governor = Governor::notifying(
        Ceilings {
            live: peak + kept - 1,
            ..Ceilings::UNLIMITED
        },
        {
            let signal = signal.clone();
            move || {
                *signal.0.lock().unwrap() += 1;
                signal.1.notify_all();
            }
        },
    );
    let held = governor.encode(&source, Ceilings::UNLIMITED).unwrap();
    let (refused, refusals) = mpsc::channel();
    std::thread::scope(|threads| {
        let waiter = threads.spawn(|| {
            let refused = refused;
            let mut scope = governor.serialization(Ceilings::UNLIMITED);
            let mut encoding = scope.start_encode(&source);
            let encoded = loop {
                let registered = *signal.0.lock().unwrap();
                match encoding.resume().unwrap() {
                    Progress::Advanced => {}
                    Progress::Suspended(LimitRefusal::Storage) => {
                        refused.send(()).unwrap();
                        let (changes, wait) = signal
                            .1
                            .wait_timeout_while(
                                signal.0.lock().unwrap(),
                                Duration::from_secs(60),
                                |changes| *changes == registered,
                            )
                            .unwrap();
                        // Released before the assertion: a failure must not
                        // poison the lock the notification takes.
                        drop(changes);
                        assert!(!wait.timed_out(), "no release woke the encoding");
                    }
                    Progress::Complete(encoded) => break encoded,
                    outcome => panic!("unexpected encoding outcome: {outcome:?}"),
                }
            };
            assert_eq!(encoded.as_ref(), b"\x65hello");
            drop((encoded, encoding));
            assert_eq!(scope.usage().work, alone, "the wait repeated or lost work");
        });
        refusals.recv().expect("the encoding was never refused");
        drop(held);
        waiter.join().unwrap();
    });
    assert_eq!(governor.live_bytes(), 0);
}

/// A notification is a caller's code, and nothing unsafe trusts it. One that
/// releases a second result from inside the first one's terminal drain starts
/// a drain of its own; both complete, and everything is returned.
#[test]
fn a_notification_that_releases_a_result_inside_a_drain_is_sound() {
    use dcbor::bounded::governance::Decoded;
    use std::sync::{Arc, Mutex};

    let kept: Arc<Mutex<Option<Decoded<Vec<String>>>>> = Arc::default();
    let governor = {
        let kept = kept.clone();
        Governor::notifying(Ceilings::UNLIMITED, move || {
            // Taken first, the lock released: its drop notifies again.
            let second = kept.lock().unwrap().take();
            drop(second);
        })
    };
    let wire = b"\x82\x65hello\x65world";
    let decode = || {
        governor
            .decode::<Vec<String>>(wire, Ceilings::UNLIMITED)
            .unwrap()
    };
    let (first, second) = (decode(), decode());
    let alone = governor.live_bytes();
    *kept.lock().unwrap() = Some(second);
    assert_eq!(governor.live_bytes(), alone, "nothing was released yet");
    drop(first);
    assert!(
        kept.lock().unwrap().is_none(),
        "the drain notified no one of its releases"
    );
    assert_eq!(governor.live_bytes(), 0);
}

/// A part of a value is lent with the whole value's owner: where it lies does
/// not change, the storage stays charged through a queue and another thread,
/// and releasing the part releases everything. A part that is not there gives
/// the owner back.
#[test]
fn a_chosen_part_carries_the_whole_owner_until_it_is_released() {
    use std::sync::mpsc;

    let governor = Governor::new(Ceilings::UNLIMITED);
    let wire = b"\x82\x65hello\x65world";
    let whole = governor
        .decode::<Vec<String>>(wire, Ceilings::UNLIMITED)
        .unwrap();
    let held = governor.live_bytes();
    let place = whole.value()[1].as_ptr();

    let whole = whole.try_map(|words| words.get(2)).unwrap_err();
    assert_eq!(whole.value(), &["hello", "world"]);
    // Chosen twice: an element, then the text it holds, which has no size of
    // its own.
    let word = whole.try_map(|words| words.get(1)).unwrap();
    let text = word.try_map(|word| word.strip_prefix("wor")).unwrap();
    assert_eq!(text.value(), "ld");
    assert_eq!(text.value().as_ptr(), place.wrapping_add(3));
    assert_eq!(text.encoded(), wire);
    assert!(!format!("{text:?}").contains("ld"));
    assert_eq!(governor.live_bytes(), held);

    let (sender, receiver) = mpsc::sync_channel(1);
    sender.send(text).unwrap();
    std::thread::spawn(move || {
        let text = receiver.recv().unwrap();
        std::thread::scope(|threads| {
            threads.spawn(|| assert_eq!(text.value(), "ld"));
        });
    })
    .join()
    .unwrap();
    assert_eq!(governor.live_bytes(), 0);
}

#[test]
fn concurrent_encoding_and_decoding_complete_without_consumer_retries() {
    use std::sync::{Arc, Barrier};

    let governor = Governor::new(Ceilings::UNLIMITED);
    let start = Arc::new(Barrier::new(4));
    std::thread::scope(|threads| {
        let mut workers = Vec::new();
        for _ in 0..4 {
            let governor = governor.clone();
            let start = start.clone();
            workers.push(threads.spawn(move || {
                let mut serialization = governor.serialization(Ceilings::UNLIMITED);
                start.wait();
                for _ in 0..32 {
                    let encoded = serialization.encode("hello").unwrap();
                    let decoded = serialization.decode::<String>(encoded.as_ref()).unwrap();
                    assert_eq!(encoded.as_ref(), b"\x65hello");
                    assert_eq!(decoded.value(), "hello");
                    drop((encoded, decoded));
                    assert_eq!(serialization.usage().live, 0);
                }
            }));
        }
        for worker in workers {
            worker.join().unwrap();
        }
    });
    assert_eq!(governor.live_bytes(), 0);

    let sequential = Governor::new(Ceilings::UNLIMITED);
    let mut serialization = sequential.serialization(Ceilings::UNLIMITED);
    for _ in 0..128 {
        let encoded = serialization.encode("hello").unwrap();
        let decoded = serialization.decode::<String>(encoded.as_ref()).unwrap();
        drop((encoded, decoded));
    }
    assert_eq!(
        governor.used(),
        sequential.used(),
        "contention replayed work"
    );
    assert_eq!(governor.cleanup_used(), sequential.cleanup_used());
    assert_eq!(
        governor.requested_bytes(),
        sequential.requested_bytes(),
        "contention repeated an allocation request"
    );
}

#[test]
fn malformed_input_releases_partial_construction() {
    let governor = Governor::new(Ceilings::UNLIMITED);
    for input in [&b"\x65hell"[..], &b"\x82\x65hello\x65hell"[..]] {
        assert!(
            governor
                .decode::<Vec<String>>(input, Ceilings::UNLIMITED)
                .is_err()
        );
        assert_eq!(governor.live_bytes(), 0);
    }
}

#[test]
fn releasing_results_does_not_replenish_scope_authorization() {
    let measuring = Governor::new(Ceilings::UNLIMITED);
    drop(measuring.encode("hello", Ceilings::UNLIMITED).unwrap());
    let requested = measuring.requested_bytes();
    assert!(requested > 0);

    let governor = Governor::new(Ceilings::UNLIMITED);
    let mut serialization = governor.serialization(Ceilings {
        requested,
        ..Ceilings::UNLIMITED
    });
    let output = serialization.encode("hello").unwrap();
    assert!(serialization.usage().live > 0);
    drop(output);
    assert_eq!(serialization.usage().live, 0);
    assert_eq!(serialization.usage().requested, requested);
    assert!(matches!(
        serialization.encode("hello"),
        Err(BoundedError::Refused(LimitRefusal::Requested))
    ));
    assert_eq!(serialization.usage().live, 0);
    assert_eq!(serialization.usage().requested, requested);
    drop(governor.encode("hello", Ceilings::UNLIMITED).unwrap());
    assert_eq!(governor.live_bytes(), 0);
}

#[test]
fn retained_values_survive_scope_cancellation_and_destruction() {
    let governor = Governor::new(Ceilings::UNLIMITED);
    let mut serialization = governor.serialization(Ceilings::UNLIMITED);
    let encoded = serialization.encode("hello").unwrap();
    let decoded = serialization.decode::<String>(encoded.as_ref()).unwrap();
    serialization.cancellation().cancel();
    assert!(serialization.encode("later").is_err());
    drop(serialization);
    assert_eq!(decoded.value(), "hello");
    assert_eq!(encoded.as_ref(), b"\x65hello");
    assert!(governor.live_bytes() > 0);
    std::thread::spawn(move || drop((encoded, decoded)))
        .join()
        .unwrap();
    assert_eq!(governor.live_bytes(), 0);
}

#[test]
fn scope_deadline_cannot_be_extended_and_does_not_gate_release() {
    use std::time::{Duration, Instant};

    let governor = Governor::new(Ceilings::UNLIMITED);
    let mut serialization = governor.serialization(Ceilings::UNLIMITED);
    let retained = serialization.decode::<String>(b"\x65hello").unwrap();
    serialization.deadline(Instant::now());
    serialization.deadline(Instant::now() + Duration::from_secs(3600));
    assert!(matches!(
        serialization.encode("hello"),
        Err(BoundedError::Refused(LimitRefusal::Deadline))
    ));
    drop(retained);
    assert_eq!(serialization.usage().live, 0);
    assert_eq!(governor.live_bytes(), 0);
}

#[cfg(feature = "derive")]
#[test]
fn derived_records_need_only_schema_and_policy() {
    use dcbor::{CBORBoundedDecodable, CBORBoundedEncodable};

    #[derive(Debug, PartialEq, CBORBoundedEncodable, CBORBoundedDecodable)]
    #[cbor(closed)]
    struct Record {
        #[cbor(n = 0)]
        sequence: u64,
        #[cbor(n = 1)]
        label: String,
    }

    let policy = Ceilings {
        work: dcbor::bounded::WriteWork::new(1_000_000, 1_000_000),
        requested: 1_000_000,
        live: 1_000_000,
    };
    let governor = Governor::new(policy);
    let mut serialization = governor.serialization(policy);
    let record = Record {
        sequence: 24,
        label: "hello".into(),
    };
    let encoded = serialization.encode(&record).unwrap();
    let wire = b"\xa2\x00\x18\x18\x01\x65hello";
    assert_eq!(encoded.as_ref(), wire);
    let decoded = serialization.decode::<Record>(wire).unwrap();
    assert_eq!(decoded.value(), &record);
    let reencoded = serialization.encode(decoded.value()).unwrap();
    assert_eq!(reencoded.as_ref(), wire);
    // Key 2 is not in the closed schema.
    let unknown = b"\xa3\x00\x18\x18\x01\x65hello\x02\x00";
    assert!(serialization.decode::<Record>(unknown).is_err());
    drop((encoded, decoded, reencoded));
    assert_eq!(serialization.usage().live, 0);
    assert_eq!(governor.live_bytes(), 0);
}

#[cfg(feature = "derive")]
#[test]
fn inline_optional_records_retain_custody_through_validation_and_sharing() {
    use dcbor::{CBORBoundedDecodable, CBORBoundedEncodable, InlineText};
    use std::sync::Arc;

    #[derive(Debug, PartialEq, CBORBoundedEncodable, CBORBoundedDecodable)]
    #[cbor(closed)]
    struct Record {
        #[cbor(n = 0)]
        label: InlineText<16>,
        #[cbor(n = 1)]
        values: Option<Vec<u64>>,
    }

    let governor = Governor::new(Ceilings::UNLIMITED);
    let mut serialization = governor.serialization(Ceilings::UNLIMITED);
    let expected = Record {
        label: InlineText::try_from_str("é").unwrap(),
        values: Some(vec![7, 8]),
    };
    let encoded = serialization.encode(&expected).unwrap();
    assert_eq!(encoded.as_ref(), b"\xa2\x00\x62\xc3\xa9\x01\x82\x07\x08");
    let decoded = serialization.decode::<Record>(encoded.as_ref()).unwrap();
    assert_eq!(decoded.value(), &expected);
    // Domain validation borrows the value; the complete governed owner is
    // shared. Arc's control block is ordinary application storage.
    assert!(!decoded.value().label.is_empty());
    let shared = Arc::new(decoded);
    let worker = Arc::clone(&shared);
    serialization.cancellation().cancel();
    drop((serialization, encoded));
    std::thread::spawn(move || {
        assert_eq!(worker.value().values.as_deref(), Some(&[7, 8][..]));
    })
    .join()
    .unwrap();
    assert!(governor.live_bytes() > 0);
    assert_eq!(shared.value(), &expected);
    drop(shared);
    assert_eq!(governor.live_bytes(), 0);
}

#[test]
fn inline_optional_rejection_and_release_preserve_lifetime_authorization() {
    use dcbor::InlineText;

    let measuring = Governor::new(Ceilings::UNLIMITED);
    drop(
        measuring
            .decode::<Option<InlineText<16>>>(b"\x62\xc3\xa9", Ceilings::UNLIMITED)
            .unwrap(),
    );
    let requested = measuring.requested_bytes();
    let governor = Governor::new(Ceilings::UNLIMITED);
    let mut serialization = governor.serialization(Ceilings {
        requested,
        ..Ceilings::UNLIMITED
    });
    let decoded = serialization
        .decode::<Option<InlineText<16>>>(b"\x62\xc3\xa9")
        .unwrap();
    assert_eq!(decoded.value().as_ref().unwrap().as_str(), "é");
    drop(decoded);
    assert_eq!(serialization.usage().live, 0);
    assert_eq!(serialization.usage().requested, requested);
    assert!(
        serialization
            .decode::<Option<InlineText<16>>>(b"\x62\xc3\xa9")
            .is_err()
    );
    assert_eq!(serialization.usage().requested, requested);
    assert_eq!(governor.live_bytes(), 0);

    for wire in [&b"\x64abcd"[..], &b"\x01"[..]] {
        assert!(
            governor
                .decode::<Option<InlineText<3>>>(wire, Ceilings::UNLIMITED)
                .is_err()
        );
        assert_eq!(governor.live_bytes(), 0);
    }
    let absent = governor
        .decode::<Option<InlineText<0>>>(b"\xf6", Ceilings::UNLIMITED)
        .unwrap();
    assert!(absent.value().is_none());
    drop(absent);
    assert_eq!(governor.live_bytes(), 0);
}
