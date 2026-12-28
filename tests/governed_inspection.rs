//! Governed inspection: resumed, cancelled and refused as construction is.
#![cfg(all(feature = "std", feature = "derive"))]
#![allow(dead_code, reason = "the schemas are read through their derived views")]

use dcbor::bounded::decode::construction::in_place::StableBox;
use dcbor::bounded::encoding::{ByteSlice, Instruction, Schema};
use dcbor::bounded::governance::{Governor, Inspected, Progress};
use dcbor::bounded::{Ceilings, LimitRefusal};
use dcbor::{AsciiText, CBORBoundedDecodable, CBORBoundedEncodable, FixedBytes};

#[derive(CBORBoundedDecodable)]
struct Record {
    // Declared out of key order: the rule sorts its fields.
    #[cbor(n = 4)]
    label: AsciiText,
    #[cbor(n = 1)]
    id: FixedBytes<2>,
    #[cbor(n = 2)]
    note: Option<u64>,
    #[cbor(n = 3)]
    counts: Vec<u8>,
}

#[derive(CBORBoundedDecodable)]
#[cbor(tag = 99)]
#[repr(u8)]
enum Message {
    #[cbor(n = 0)]
    Ping,
    #[cbor(n = 1)]
    Pair(u64, AsciiText),
    #[cbor(n = 2)]
    Named {
        #[cbor(n = 0)]
        record: Record,
    },
}

#[derive(CBORBoundedDecodable)]
#[repr(u8)]
enum Chain {
    #[cbor(n = 0)]
    End,
    #[cbor(n = 1)]
    Link(#[cbor(omit_bounds)] StableBox<Chain, 3>),
}

/// {1: h'0102', 2: 7, 3: [1, 2], 4: "ab"}
const RECORD: &[u8] = b"\xa4\x01\x42\x01\x02\x02\x07\x03\x82\x01\x02\x04\x62ab";

/// What decoding and inspecting `wire` as a `T` refuse, rendered.
macro_rules! refusals {
    ($scope:expr, $ty:ty, $wire:expr) => {{
        let decoded = $scope
            .decode::<$ty>($wire)
            .map(|_| ())
            .map_err(|error| format!("{error:?}"));
        let inspected = $scope
            .inspect::<$ty>($wire)
            .map(|_| ())
            .map_err(|error| format!("{error:?}"));
        assert_eq!($scope.usage().live, 0, "{:02x?}", $wire);
        (decoded, inspected)
    }};
}

/// Inspection accepts what construction accepts and refuses what it refuses,
/// with the same error, including which of two faults is named.
#[test]
fn inspection_refuses_exactly_what_construction_refuses() {
    let governor = Governor::new(Ceilings::UNLIMITED);
    let mut scope = governor.serialization(Ceilings::UNLIMITED);
    let records: &[(&[u8], bool)] = &[
        (RECORD, true),
        // Without the optional field.
        (b"\xa3\x01\x42\x01\x02\x03\x80\x04\x60", true),
        // A required field absent at the start, in the middle, at the end.
        (b"\xa2\x03\x80\x04\x60", false),
        (b"\xa2\x01\x42\x01\x02\x04\x60", false),
        (b"\xa2\x01\x42\x01\x02\x03\x80", false),
        // Absent, before a field whose own value is wrong.
        (b"\xa2\x03\x80\x04\x01", false),
        (b"\xa2\x01\x42\x01\x02\x04\x01", false),
        // Unknown keys: below, between, above, and of another kind.
        (b"\xa1\x00\x00", false),
        (b"\xa2\x01\x42\x01\x02\x18\x20\x00", false),
        (b"\xa1\x20\x00", false),
        (b"\xa1\x61a\x00", false),
        // Wrong values: a length, a range, a character, a kind.
        (b"\xa1\x01\x41\x01", false),
        (b"\xa3\x01\x42\x01\x02\x03\x81\x19\x01\x00\x04\x60", false),
        (b"\xa3\x01\x42\x01\x02\x03\x80\x04\x62\xc3\xa9", false),
        (b"\xa3\x01\x42\x01\x02\x02\xf6\x03\x80", false),
        (b"\xa0", false),
        (b"\x80", false),
    ];
    for &(wire, accepted) in records {
        let (decoded, inspected) = refusals!(scope, Record, wire);
        assert_eq!(decoded.is_ok(), accepted, "{wire:02x?}: {decoded:?}");
        assert_eq!(inspected, decoded, "{wire:02x?}");
    }
    let messages: &[(&[u8], bool)] = &[
        (b"\xd8\x63\x00", true),
        (b"\xd8\x63\x83\x01\x07\x61x", true),
        (b"\xd8\x62\x00", false),
        (b"\x00", false),
        // A payload variant bare, a unit variant in an array.
        (b"\xd8\x63\x01", false),
        (b"\xd8\x63\x81\x00", false),
        // A payload short, long, and wrong.
        (b"\xd8\x63\x82\x01\x07", false),
        (b"\xd8\x63\x84\x01\x07\x61x\x00", false),
        (b"\xd8\x63\x83\x01\x61x\x07", false),
        // An unknown, a negative and a text discriminant, and none.
        (b"\xd8\x63\x09", false),
        (b"\xd8\x63\x81\x20", false),
        (b"\xd8\x63\x81\x61a", false),
        (b"\xd8\x63\x80", false),
        // A named payload that is no map, and one missing its field.
        (b"\xd8\x63\x82\x02\x07", false),
        (b"\xd8\x63\x82\x02\xa0", false),
    ];
    for &(wire, accepted) in messages {
        let (decoded, inspected) = refusals!(scope, Message, wire);
        assert_eq!(decoded.is_ok(), accepted, "{wire:02x?}: {decoded:?}");
        assert_eq!(inspected, decoded, "{wire:02x?}");
    }
    for links in 0..6 {
        let mut wire = b"\x82\x01".repeat(links);
        wire.push(0);
        let (decoded, inspected) = refusals!(scope, Chain, wire.as_slice());
        assert_eq!(decoded.is_ok(), links <= 3, "{links} links: {decoded:?}");
        assert_eq!(inspected, decoded, "{links} links");
    }
}

/// An inspection resumed a step at a time on another worker comes to the
/// one-call form's view and admits exactly its work.
#[test]
fn a_resumed_inspection_admits_the_one_call_forms_work() {
    let governor = Governor::new(Ceilings::UNLIMITED);
    let mut wire = b"\xd8\x63\x82\x02\xa1\x00".to_vec();
    wire.extend_from_slice(RECORD);
    let mut whole = governor.serialization(Ceilings::UNLIMITED);
    drop(whole.inspect::<Message>(&wire).unwrap());
    let mut scope = governor.serialization(Ceilings::UNLIMITED);
    let mut inspecting = scope.start_inspect::<Message>(&wire);
    let inspected = std::thread::scope(|threads| {
        threads
            .spawn(move || {
                for _ in 0..100_000 {
                    match inspecting.resume().unwrap() {
                        Progress::Advanced | Progress::Suspended(LimitRefusal::Turn) => {}
                        Progress::Complete(inspected) => {
                            assert!(matches!(inspecting.resume().unwrap(), Progress::Finished));
                            return inspected;
                        }
                        outcome => panic!("unexpected inspection outcome: {outcome:?}"),
                    }
                }
                panic!("inspection did not finish");
            })
            .join()
            .unwrap()
    });
    let MessageView::Named { record } = inspected.view() else {
        panic!("expected the named variant");
    };
    assert_eq!(record.label, "ab");
    assert_eq!(record.label.as_ptr(), wire[wire.len() - 2..].as_ptr());
    assert_eq!(record.id, &[1, 2]);
    assert_eq!(record.note, Some(7));
    assert_eq!(record.counts.iter().collect::<Vec<_>>(), [1, 2]);
    drop(inspected);
    assert_eq!(scope.usage().work, whole.usage().work);
    assert_eq!(scope.usage().requested, whole.usage().requested);
    assert_eq!(governor.live_bytes(), 0);
}

/// What a router adds around a message it forwards.
#[derive(CBORBoundedEncodable)]
struct Envelope<'a, M> {
    #[cbor(n = 0)]
    sender: ByteSlice<'a>,
    #[cbor(n = 1)]
    message: M,
}

/// An inspected message enters another encoding as the bytes it was read
/// from: alone, as a record's field, and as the key of an unordered map,
/// ordered by those bytes. One call encodes it, or another worker prepares it
/// and writes it into storage its caller owns.
#[test]
fn an_inspected_message_is_forwarded_as_its_own_bytes() {
    let governor = Governor::new(Ceilings::UNLIMITED);
    let mut scope = governor.serialization(Ceilings::UNLIMITED);
    let mut message = b"\xd8\x63\x82\x02\xa1\x00".to_vec();
    message.extend_from_slice(RECORD);
    let inspected = scope.inspect::<Message>(&message).unwrap();
    let envelope = Envelope {
        sender: ByteSlice(&[7, 8]),
        message: &inspected,
    };
    let expected = [&b"\xa2\x00\x42\x07\x08\x01"[..], &message].concat();
    assert_eq!(
        scope.encode(&envelope).unwrap().as_ref(),
        expected,
        "the envelope does not hold the message's own bytes"
    );
    assert_eq!(scope.encode(&inspected).unwrap().as_ref(), message);

    let mut destination = vec![0; expected.len()];
    let output = &mut destination;
    let mut preparing = scope.start_prepare(&envelope);
    std::thread::scope(|threads| {
        threads.spawn(move || {
            let plan = loop {
                match preparing.resume().unwrap() {
                    Progress::Advanced | Progress::Suspended(LimitRefusal::Turn) => {}
                    Progress::Complete(plan) => break plan,
                    outcome => panic!("unexpected preparation outcome: {outcome:?}"),
                }
            };
            assert_eq!(plan.len(), output.len());
            plan.write(output).unwrap();
        });
    });
    assert_eq!(destination, expected);

    let first = scope.inspect::<u64>(&[0x18, 0x18]).unwrap();
    let second = scope.inspect::<u64>(&[0x05]).unwrap();
    let pairs = Pairs(vec![(first, 1), (second, 2)]);
    assert_eq!(
        scope.encode(&pairs).unwrap().as_ref(),
        b"\xa2\x05\x02\x18\x18\x01"
    );
    drop((pairs, inspected));
    assert_eq!(governor.live_bytes(), 0);
}

/// An unordered map of inspected keys.
struct Pairs<'a>(Vec<(Inspected<'a, u64>, u64)>);

impl Schema for Pairs<'_> {
    fn instruction(&self, index: usize) -> Instruction<'_> {
        match index.checked_sub(1) {
            None => Instruction::CountedUnorderedMap(self.0.len() as u64),
            Some(entry) => match self.0.get(entry) {
                Some((key, value)) => Instruction::Entry(key, value),
                None => Instruction::End,
            },
        }
    }
}

/// Cancelled, or dropped, at every step, an inspection releases everything.
#[test]
fn an_inspection_stopped_at_any_step_releases_everything() {
    let governor = Governor::new(Ceilings::UNLIMITED);
    for cancelled in [true, false] {
        for cut in 0.. {
            let mut scope = governor.serialization(Ceilings::UNLIMITED);
            let mut inspecting = scope.start_inspect::<Record>(RECORD);
            let mut complete = false;
            for _ in 0..cut {
                if matches!(inspecting.resume().unwrap(), Progress::Complete(_)) {
                    complete = true;
                    break;
                }
            }
            if cancelled && !complete {
                inspecting.cancel();
                let finished = (0..10_000)
                    .any(|_| matches!(inspecting.resume().unwrap(), Progress::Cancelled));
                assert!(finished, "cut {cut}: cleanup did not finish");
                assert_eq!(inspecting.usage().live, 0, "cut {cut}");
            }
            drop(inspecting);
            assert_eq!(governor.live_bytes(), 0, "cut {cut}");
            if complete {
                break;
            }
        }
    }
}
