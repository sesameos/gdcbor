//! Governed decoding into storage the caller owns and protects.
#![cfg(all(feature = "std", feature = "derive"))]

use dcbor::bounded::decode::DecodeError;
use dcbor::bounded::decode::construction::in_place::{Protected, ProtectedStorage};
use dcbor::bounded::governance::{Governor, Progress};
use dcbor::bounded::{BoundedError, Ceilings, Limits, encode};
use dcbor::{CBORBoundedDecodable, Verbatim};
use std::cell::{Cell, RefCell};

/// What `Pages::reserve` answers.
#[derive(Clone, Copy)]
enum Room {
    Enough,
    /// None from this reservation on, counted down.
    After(usize),
    /// One byte fewer than asked.
    Short,
}

thread_local! {
    static ROOM: Cell<Room> = const { Cell::new(Room::Enough) };
    static LIVE: Cell<usize> = const { Cell::new(0) };
    /// Every release: the length, and whether every byte was erased before
    /// the storage's own destructor ran.
    static RELEASED: RefCell<Vec<(usize, bool)>> = const { RefCell::new(Vec::new()) };
}

/// Protected storage as an owner supplies it, reporting what it is asked for
/// and what it holds when it is released.
struct Pages(Box<[u8]>);

impl ProtectedStorage for Pages {
    fn reserve(bytes: usize) -> Option<Self> {
        assert!(bytes > 0, "storage was reserved for no bytes");
        let bytes = match ROOM.get() {
            Room::Enough => bytes,
            Room::After(0) => return None,
            Room::After(left) => {
                ROOM.set(Room::After(left - 1));
                bytes
            }
            Room::Short => bytes - 1,
        };
        LIVE.set(LIVE.get() + 1);
        Some(Self(vec![0; bytes].into_boxed_slice()))
    }
}

impl AsRef<[u8]> for Pages {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl AsMut<[u8]> for Pages {
    fn as_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        LIVE.set(LIVE.get() - 1);
        let erased = self.0.iter().all(|byte| *byte == 0);
        RELEASED.with_borrow_mut(|released| released.push((self.0.len(), erased)));
    }
}

fn released() -> Vec<(usize, bool)> {
    RELEASED.take()
}

#[derive(CBORBoundedDecodable)]
struct Login {
    #[cbor(n = 1)]
    key: Protected<Pages>,
    #[cbor(n = 2)]
    phrase: Protected<Pages, str>,
    #[cbor(n = 3)]
    attempts: u8,
}

const KEY: [u8; 130] = [0x5a; 130];

/// 66 bytes: a scalar straddles the end of the first copy window.
fn phrase() -> String {
    format!("{}\u{e9}x", "p".repeat(63))
}

fn login() -> Vec<u8> {
    let mut wire = vec![0xa3, 0x01, 0x58, 130];
    wire.extend_from_slice(&KEY);
    wire.extend_from_slice(&[0x02, 0x78, 66]);
    wire.extend_from_slice(phrase().as_bytes());
    wire.extend_from_slice(&[0x03, 0x07]);
    wire
}

/// Each secret is copied from the caller's frame into its own storage, and
/// release erases it before the storage is dropped.
#[test]
fn a_secret_is_decoded_into_its_owners_storage_and_erased_on_release() {
    let governor = Governor::new(Ceilings::UNLIMITED);
    let mut scope = governor.serialization(Ceilings::UNLIMITED);
    let wire = login();
    let decoded = scope.decode_borrowed::<Login>(&wire).unwrap();
    assert!(std::ptr::eq(decoded.encoded(), wire.as_slice()));
    assert_eq!(LIVE.get(), 2);
    assert_eq!(decoded.value().key.content(), &KEY);
    assert_eq!(decoded.value().phrase.content(), phrase());
    assert_eq!(decoded.value().attempts, 7);
    let shown = format!("{:?} {:?}", decoded.value().key, decoded.value().phrase);
    assert_eq!(
        shown,
        "Protected([REDACTED; 130 bytes]) Protected([REDACTED; 66 bytes])"
    );
    assert!(released().is_empty());
    drop(decoded);
    let mut ends = released();
    ends.sort_unstable();
    assert_eq!(ends, [(66, true), (130, true)]);
    assert_eq!(governor.live_bytes(), 0);
}

/// Detached, the secrets outlive the frame they were read from, each in its
/// owner's storage. What the value holds is less than what a value keeping a
/// copy of the frame holds, by that copy at least: no second copy exists.
#[test]
fn a_detached_secret_is_held_in_its_owners_storage_alone() {
    let governor = Governor::new(Ceilings::UNLIMITED);
    let mut scope = governor.serialization(Ceilings::UNLIMITED);
    let mut wire = login();
    let length = u64::try_from(wire.len()).unwrap();
    let copying = scope.decode::<Login>(&wire).unwrap();
    let keeping = governor.live_bytes();
    drop(copying);
    released();

    let detached = scope.decode_detached::<Login>(&wire).unwrap();
    wire.fill(0);
    drop(wire);
    assert!(governor.live_bytes() + length <= keeping);
    assert_eq!(LIVE.get(), 2);
    let key = detached.try_map(|login| Some(&login.key)).unwrap();
    assert_eq!(key.value().content(), &KEY);
    // The part keeps the whole: neither secret is released before it.
    assert!(released().is_empty());
    drop(key);
    let mut ends = released();
    ends.sort_unstable();
    assert_eq!(ends, [(66, true), (130, true)]);
    assert_eq!(governor.live_bytes(), 0);
}

/// Cancelled, or dropped, at every step, construction from a lent frame
/// erases every byte it copied before the storage holding it is released.
#[test]
fn a_construction_stopped_at_any_step_erases_what_it_copied() {
    let governor = Governor::new(Ceilings::UNLIMITED);
    let wire = login();
    for cancelled in [true, false] {
        let mut partial = 0;
        for cut in 0.. {
            let mut scope = governor.serialization(Ceilings::UNLIMITED);
            let mut decoding = scope.start_decode_detached::<Login>(&wire);
            let mut complete = false;
            for _ in 0..cut {
                if matches!(decoding.resume().unwrap(), Progress::Complete(_)) {
                    complete = true;
                    break;
                }
            }
            let held = LIVE.get();
            if cancelled && !complete {
                decoding.cancel();
                let finished =
                    (0..10_000).any(|_| matches!(decoding.resume().unwrap(), Progress::Cancelled));
                assert!(finished, "cut {cut}: cleanup did not finish");
            }
            drop(decoding);
            assert_eq!(LIVE.get(), 0, "cut {cut}");
            assert_eq!(governor.live_bytes(), 0, "cut {cut}");
            let ends = released();
            assert!(
                ends.iter().all(|(_, erased)| *erased),
                "cut {cut}: {ends:?}"
            );
            if complete {
                assert_eq!(ends.len(), 2);
                break;
            }
            assert_eq!(ends.len(), held, "cut {cut}");
            partial += held;
        }
        assert!(partial > 2, "no cut stopped a construction holding storage");
    }
}

/// Storage refused, for the first secret or the second, or of another length
/// than asked, is a local refusal naming the bytes; nothing stays held.
#[test]
fn refused_storage_is_a_local_refusal_that_leaves_nothing_held() {
    let governor = Governor::new(Ceilings::UNLIMITED);
    let wire = login();
    for (room, asked, ends) in [
        (Room::After(0), 130, vec![]),
        (Room::After(1), 66, vec![(130, true)]),
        (Room::Short, 130, vec![(129, true)]),
    ] {
        ROOM.set(room);
        let mut scope = governor.serialization(Ceilings::UNLIMITED);
        let refused = scope.decode::<Login>(&wire).map(|_| ());
        ROOM.set(Room::Enough);
        assert!(
            matches!(
                refused,
                Err(DecodeError::Resource(BoundedError::Allocation { bytes })) if bytes == asked
            ),
            "{refused:?}"
        );
        assert_eq!(LIVE.get(), 0);
        assert_eq!(released(), ends);
        assert_eq!(governor.live_bytes(), 0);
    }
}

/// A field that fails after both secrets are complete erases both.
#[test]
fn a_later_fields_failure_erases_the_completed_secrets() {
    let governor = Governor::new(Ceilings::UNLIMITED);
    let mut wire = login();
    wire.pop();
    wire.extend_from_slice(&[0x19, 0x01, 0x00]);
    let refused = governor
        .serialization(Ceilings::UNLIMITED)
        .decode::<Login>(&wire)
        .map(|_| ());
    assert!(
        matches!(refused, Err(DecodeError::Invalid(dcbor::Error::OutOfRange))),
        "{refused:?}"
    );
    let mut ends = released();
    ends.sort_unstable();
    assert_eq!(ends, [(66, true), (130, true)]);
    assert_eq!(governor.live_bytes(), 0);
}

/// Content of the other kind is refused before any storage is reserved, and
/// empty content reserves none.
#[test]
fn storage_is_reserved_only_for_content_of_the_right_kind() {
    let governor = Governor::new(Ceilings::UNLIMITED);
    let mut scope = governor.serialization(Ceilings::UNLIMITED);
    ROOM.set(Room::After(0));
    assert!(matches!(
        scope.decode::<Protected<Pages>>(b"\x61a"),
        Err(DecodeError::Invalid(dcbor::Error::WrongType))
    ));
    assert!(matches!(
        scope.decode::<Protected<Pages, str>>(b"\x41a"),
        Err(DecodeError::Invalid(dcbor::Error::WrongType))
    ));
    let empty = scope.decode::<Protected<Pages>>(b"\x40").unwrap();
    assert_eq!(empty.value().content(), b"");
    drop(empty);
    let empty = scope.decode::<Protected<Pages, str>>(b"\x60").unwrap();
    assert_eq!(empty.value().content(), "");
    drop(empty);
    ROOM.set(Room::Enough);
    assert!(released().is_empty());
}

/// A secret text in any normalization keeps its exact characters in its
/// owner's storage, and yields that storage, not a copy. Bytes that are not
/// UTF-8 are refused, past the first window too, before any storage is
/// reserved, so they are never copied; inspection refuses the same bytes at
/// the same place.
#[test]
fn a_verbatim_secret_is_validated_before_its_storage_is_reserved() {
    type Secret = Verbatim<Protected<Pages, str>>;
    let governor = Governor::new(Ceilings::UNLIMITED);
    let mut scope = governor.serialization(Ceilings::UNLIMITED);
    // 66 bytes: the combining mark straddles the end of the first window.
    let text = format!("{}e\u{301}x", "p".repeat(62));
    let mut wire = vec![0x58, 66];
    wire.extend_from_slice(text.as_bytes());
    assert_eq!(wire.len(), 68);
    let decoded = scope.decode_borrowed::<Secret>(&wire).unwrap();
    assert_eq!(decoded.value().as_str(), text);
    assert!(!format!("{:?}", decoded.value()).contains("ppp"));
    assert_eq!(LIVE.get(), 1);
    drop(decoded);
    assert_eq!(released(), [(66, true)]);
    assert_eq!(scope.inspect::<Secret>(&wire).unwrap().view(), text);

    let secret = Secret::from_inner(Protected::new(text.as_str()).unwrap());
    let address = secret.as_str().as_ptr();
    let encoded = encode(&secret, &mut Limits::unlimited()).unwrap();
    assert_eq!(encoded.as_ref(), wire);
    let pages = secret.into_inner().into_storage().unwrap();
    assert_eq!(pages.as_ref().as_ptr(), address);
    drop(pages);
    released();

    *wire.last_mut().unwrap() = 0xff;
    ROOM.set(Room::After(0));
    let decoded = scope.decode::<Secret>(&wire).map(|_| ());
    let inspected = scope.inspect::<Secret>(&wire).map(|_| ());
    ROOM.set(Room::Enough);
    for refused in [decoded, inspected] {
        assert!(
            matches!(
                refused,
                Err(DecodeError::Invalid(dcbor::Error::InvalidUtf8 {
                    valid_up_to: 65,
                    error_len: Some(1)
                }))
            ),
            "{refused:?}"
        );
    }
    assert!(released().is_empty());
    assert_eq!(governor.live_bytes(), 0);
}

/// Cancelled at every step, a verbatim secret's construction erases every
/// byte it copied before its storage is released.
#[test]
fn a_verbatim_secret_stopped_at_any_step_erases_what_it_copied() {
    type Secret = Verbatim<Protected<Pages, str>>;
    let governor = Governor::new(Ceilings::UNLIMITED);
    let mut wire = vec![0x58, 130];
    wire.extend_from_slice(&[b's'; 130]);
    let mut partial = 0;
    for cut in 0.. {
        let mut scope = governor.serialization(Ceilings::UNLIMITED);
        let mut decoding = scope.start_decode::<Secret>(&wire);
        let complete =
            (0..cut).any(|_| matches!(decoding.resume().unwrap(), Progress::Complete(_)));
        let held = LIVE.get();
        if !complete {
            decoding.cancel();
            assert!(
                (0..10_000).any(|_| matches!(decoding.resume().unwrap(), Progress::Cancelled)),
                "cut {cut}: cleanup did not finish"
            );
        }
        drop(decoding);
        assert_eq!(LIVE.get(), 0, "cut {cut}");
        assert_eq!(governor.live_bytes(), 0, "cut {cut}");
        let ends = released();
        assert!(ends.iter().all(|(_, erased)| *erased), "cut {cut}");
        if complete {
            assert_eq!(ends.len(), 1);
            break;
        }
        assert_eq!(ends.len(), held, "cut {cut}");
        partial += held;
    }
    assert!(partial > 2, "no cut stopped a construction holding storage");
}

/// Inspection reads the secret where the caller's frame holds it: no storage
/// is reserved and nothing is copied.
#[test]
fn inspection_copies_no_secret() {
    let governor = Governor::new(Ceilings::UNLIMITED);
    let mut scope = governor.serialization(Ceilings::UNLIMITED);
    let wire = login();
    ROOM.set(Room::After(0));
    let inspected = scope.inspect::<Login>(&wire).unwrap();
    let view = inspected.view();
    assert_eq!(view.key.as_ptr(), wire[4..].as_ptr());
    assert_eq!(view.key, &KEY);
    assert_eq!(view.phrase, phrase());
    assert_eq!(view.attempts, 7);
    ROOM.set(Room::Enough);
    assert!(released().is_empty());
}

/// A secret encodes from its storage as its content does, and its storage
/// can be taken whole: the same allocation, not a copy.
#[test]
fn a_secret_encodes_as_its_content_and_yields_its_storage() {
    let key = Protected::<Pages>::new(&KEY).unwrap();
    let encoded = encode(&key, &mut Limits::unlimited()).unwrap();
    assert_eq!(encoded.as_ref()[..2], [0x58, 130]);
    assert_eq!(encoded.as_ref()[2..], KEY);
    let text = Protected::<Pages, str>::new(&phrase()).unwrap();
    let encoded = encode(&text, &mut Limits::unlimited()).unwrap();
    assert_eq!(encoded.as_ref()[..2], [0x78, 66]);
    assert_eq!(&encoded.as_ref()[2..], phrase().as_bytes());
    let address = key.content().as_ptr();
    let pages = key.into_storage().unwrap();
    assert_eq!(pages.as_ref().as_ptr(), address);
    let key = Protected::<Pages>::from_storage(pages).unwrap();
    assert_eq!(key.content().as_ptr(), address, "the storage was copied");
    let mut invalid = Pages::reserve(1).unwrap();
    invalid.as_mut()[0] = 0xff;
    assert!(released().is_empty());
    assert!(Protected::<Pages, str>::from_storage(invalid).is_none());
    assert_eq!(released().len(), 1, "refused storage stayed held");
    ROOM.set(Room::After(0));
    assert!(Protected::<Pages>::new(&KEY).is_none());
    assert!(
        Protected::<Pages>::new(&[])
            .unwrap()
            .into_storage()
            .is_none()
    );
    ROOM.set(Room::Enough);
}

/// A secret is encoded into storage its owner reserves at the exact length:
/// from protected storage to protected storage, the plan's copy between them
/// released with the write.
#[test]
fn a_secret_is_encoded_into_its_owners_storage() {
    let governor = Governor::new(Ceilings::UNLIMITED);
    let mut scope = governor.serialization(Ceilings::UNLIMITED);
    let key = Protected::<Pages>::new(&KEY).unwrap();
    let plan = scope.prepare(&key).unwrap();
    let mut frame = Pages::reserve(plan.len()).unwrap();
    plan.write(frame.as_mut()).unwrap();
    assert_eq!(governor.live_bytes(), 0);
    let decoded = scope
        .decode_borrowed::<Protected<Pages>>(frame.as_ref())
        .unwrap();
    assert_eq!(decoded.value().content(), &KEY);
    drop(decoded);
    assert_eq!(released(), [(130, true)]);
}

/// A decode resumed a turn at a time reserves each storage once, wherever
/// its turns are spent.
#[test]
fn a_resumed_decode_reserves_each_storage_once() {
    let governor = Governor::new(Ceilings::UNLIMITED);
    let mut scope = governor.serialization(Ceilings::UNLIMITED);
    let wire = login();
    ROOM.set(Room::After(2));
    let mut decoding = scope.start_decode::<Login>(&wire);
    let decoded = (0..100_000)
        .find_map(|_| match decoding.resume().unwrap() {
            Progress::Advanced => None,
            Progress::Complete(decoded) => Some(decoded),
            outcome => panic!("unexpected outcome: {outcome:?}"),
        })
        .expect("the decode did not finish");
    ROOM.set(Room::Enough);
    assert_eq!(decoded.value().phrase.content(), phrase());
    drop((decoding, decoded));
    assert_eq!(released().len(), 2);
    assert_eq!(governor.live_bytes(), 0);
}
