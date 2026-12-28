//! A canonical set on stock std ([`CanonicalSet`]): a canonical map of its
//! members to nothing, as the standard library's `BTreeSet` is its `BTreeMap`
//! over a value that holds nothing.
//!
//! On the wire a set is the map of each member to `null`. dCBOR parsing
//! proves a map's keys distinct and in the bytewise order of their
//! encodings, and proves nothing of an array's elements, so the set's
//! invariant is the format's own: every conforming decoder refuses a
//! repeated or misordered member, before construction. Construction,
//! cleanup, inspection, emission and their costs are the map's
//! (`entries.rs`), with no code of the set's own: emission orders the
//! members by their encodings and refuses two of one encoding, whatever
//! order the carrier holds.
//!
//! What is the set's own is here: membership, addition and inclusion, over
//! the map's editing.
extern crate alloc;
use super::entries::{CanonicalKey, CanonicalMap};
use alloc::collections::TryReserveError;
use core::borrow::Borrow;
use core::cmp::Ordering;

/// A set of distinct members in canonical order, bytewise over their
/// encodings: the canonical map of each member to nothing. It is built empty
/// ([`Default`]) and added to ([`CanonicalMap::add`]), or from entries as any
/// map is ([`CanonicalMap::from_entries`], [`CanonicalMap::from_unordered`]),
/// and it is searched, removed from, retained and reserved as the map is.
pub type CanonicalSet<T> = CanonicalMap<T, ()>;

impl<T: CanonicalKey> CanonicalMap<T, ()> {
    /// Whether the set holds `member`, by binary search. A member is sought
    /// by any borrowed form whose canonical order is its own.
    pub fn contains<Q>(&self, member: &Q) -> bool
    where
        T: Borrow<Q>,
        Q: CanonicalKey + ?Sized,
    {
        self.get(member).is_some()
    }

    /// Add `member`: true when it was not held. A member already held is
    /// kept and the one offered dropped. A new member takes one member's
    /// storage, which [`Self::try_reserve`] can acquire beforehand.
    ///
    /// # Errors
    /// The storage could not be reserved; the set is unchanged.
    pub fn add(&mut self, member: T) -> Result<bool, TryReserveError> {
        self.insert(member, ()).map(|held| held.is_none())
    }

    /// Every member of either set once, in canonical order, each with which
    /// of the two holds it: one pass over both, borrowing both and copying
    /// nothing. The union is every item, the intersection those of
    /// [`MemberOf::Both`], a difference those of one side; a caller counts
    /// its selection (the iterator is `Clone`) to reserve a result exactly.
    pub fn merged<'a>(
        &'a self,
        other: &'a Self,
    ) -> impl Iterator<Item = (&'a T, MemberOf)> + Clone + 'a {
        let mut left = self.entries();
        let mut right = other.entries();
        core::iter::from_fn(move || {
            let order = match (left.first(), right.first()) {
                (Some(ours), Some(theirs)) => ours.key.canonical_cmp(&theirs.key),
                (Some(_), None) => Ordering::Less,
                (None, Some(_)) => Ordering::Greater,
                (None, None) => return None,
            };
            let (from, holder) = match order {
                Ordering::Less => (&mut left, MemberOf::Left),
                Ordering::Greater => (&mut right, MemberOf::Right),
                Ordering::Equal => {
                    right = right.get(1..)?;
                    (&mut left, MemberOf::Both)
                }
            };
            let (member, rest) = from.split_first()?;
            *from = rest;
            Some((&member.key, holder))
        })
    }

    /// Whether `other` holds every member of this set: the merge of the two
    /// finds none that this set alone holds.
    pub fn is_subset(&self, other: &Self) -> bool {
        self.merged(other)
            .all(|(_, holder)| holder != MemberOf::Left)
    }
}

/// Which of two merged sets holds a member ([`CanonicalMap::merged`]): the
/// set the merge was called on is the left one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemberOf {
    /// The left set alone.
    Left,
    /// The right set alone.
    Right,
    /// Both sets.
    Both,
}

impl<T> CanonicalMap<T, ()> {
    /// Each member, in the set's order. A held member cannot be changed, so
    /// the order holds.
    pub fn members(&self) -> impl ExactSizeIterator<Item = &T> + Clone {
        self.entries().iter().map(|entry| &entry.key)
    }
}

#[cfg(test)]
#[cfg(feature = "std")]
mod tests {
    use super::super::entries::MapEntry;
    use super::super::fixtures::Profile;
    use super::*;
    use crate::bounded::Limits;
    use crate::bounded::decode::{DecodeError, decode_typed};
    use crate::{Error, RuledText};
    use alloc::string::String;
    use alloc::vec::Vec;

    type Names = CanonicalSet<RuledText<Profile>>;

    fn name(text: &str) -> RuledText<Profile> {
        RuledText::new(text).expect("a profile name")
    }

    /// `{"b": null, "aa": null, "abc": null}`: shorter encodings first.
    const VALID: [u8; 13] = [
        0xa3, 0x61, b'b', 0xf6, 0x62, b'a', b'a', 0xf6, 0x63, b'a', b'b', b'c', 0xf6,
    ];

    /// The members `wire` decodes to, or its invalid-input refusal; `None`
    /// for any other error. Every run ends with no live bytes.
    fn decode(wire: &[u8]) -> Result<Vec<String>, Option<Error>> {
        let mut limits = Limits::unlimited();
        let result = match decode_typed::<Names, _>(wire, &mut limits) {
            Ok(decoded) => Ok(decoded
                .value()
                .members()
                .map(|member| String::from(member.as_str()))
                .collect()),
            Err(DecodeError::Invalid(error)) => Err(Some(error)),
            Err(_) => Err(None),
        };
        assert_eq!(limits.live_bytes(), 0, "{wire:02x?} left live bytes");
        result
    }

    /// A set decodes in encoded order and re-encodes byte-identical; the
    /// empty set is the empty map.
    #[test]
    fn a_set_is_the_map_of_its_members_to_nothing() {
        assert_eq!(
            decode(&VALID).ok(),
            Some(["b", "aa", "abc"].map(String::from).to_vec())
        );
        assert_eq!(decode(&[0xa0]).ok(), Some(Vec::new()));
        let mut limits = Limits::unlimited();
        let decoded = decode_typed::<Names, _>(&VALID, &mut limits).expect("the set decodes");
        let encoded =
            crate::bounded::encode(decoded.value(), &mut Limits::unlimited()).expect("encodes");
        assert_eq!(encoded.as_ref(), &VALID[..]);
        assert!(decoded.value().contains("aa"));
        assert!(!decoded.value().contains("a"));
    }

    /// A repeated or misordered member never reaches construction: the
    /// parse refuses it, as it refuses any map's keys. A member mapped to
    /// anything but nothing, an array, and a member outside its own rule are
    /// refused by construction.
    #[test]
    fn a_repeated_misordered_or_valued_member_is_refused() {
        // {"aa": null, "b": null} and {"b": null, "b": null}.
        for wire in [
            &[0xa2, 0x62, b'a', b'a', 0xf6, 0x61, b'b', 0xf6][..],
            &[0xa2, 0x61, b'b', 0xf6, 0x61, b'b', 0xf6][..],
        ] {
            assert!(decode(wire).is_err(), "{wire:02x?}");
        }
        // {"b": 1}
        assert!(matches!(
            decode(&[0xa1, 0x61, b'b', 0x01]),
            Err(Some(Error::WrongType))
        ));
        // ["b"]
        assert!(matches!(
            decode(&[0x81, 0x61, b'b']),
            Err(Some(Error::WrongType))
        ));
        // {"-a": null}
        assert!(matches!(
            decode(&[0xa1, 0x62, b'-', b'a', 0xf6]),
            Err(Some(Error::OutsideRule(0x2d)))
        ));
    }

    /// A set added to in any order encodes canonically, and is the set
    /// built of the members it ends with.
    #[test]
    fn additions_keep_the_canonical_order() {
        let mut set = Names::default();
        set.try_reserve(4).expect("four members");
        for member in ["abc", "aa", "c", "b"] {
            assert_eq!(set.add(name(member)), Ok(true));
        }
        assert_eq!(set.add(name("c")), Ok(false));
        let held: Vec<&str> = set.members().map(RuledText::as_str).collect();
        assert_eq!(held, ["b", "c", "aa", "abc"]);
        assert_eq!(set.remove("c"), Some(()));
        assert_eq!(set.remove("c"), None);
        let encoded = crate::bounded::encode(&set, &mut Limits::unlimited()).expect("encodes");
        assert_eq!(encoded.as_ref(), &VALID[..]);
        let built = Names::from_unordered(
            ["abc", "b", "aa"]
                .map(|member| MapEntry {
                    key: name(member),
                    value: (),
                })
                .into(),
        )
        .expect("distinct members");
        assert_eq!(set, built);
    }

    /// Inclusion reads each set once, in canonical order.
    #[test]
    fn a_subset_holds_no_member_its_superset_lacks() {
        let of = |members: &[&str]| {
            let mut set = Names::default();
            for member in members {
                set.add(name(member)).expect("storage");
            }
            set
        };
        let narrow = of(&["aa", "b"]);
        let wide = of(&["zz", "b", "aa"]);
        assert!(narrow.is_subset(&wide));
        assert!(!wide.is_subset(&narrow));
        assert!(narrow.is_subset(&narrow));
        assert!(Names::default().is_subset(&narrow));
        assert!(!of(&["a"]).is_subset(&narrow));
        assert_eq!(narrow.canonical_cmp(&wide), Ordering::Less);
    }

    /// A merge yields each member of either set once, in canonical order,
    /// with the side that holds it; it is the same from either side but for
    /// the sides' names, and an empty set contributes nothing.
    #[test]
    fn a_merge_yields_each_member_once_with_its_holder() {
        use MemberOf::{Both, Left, Right};
        let of = |members: &[&str]| {
            let mut set = Names::default();
            for member in members {
                set.add(name(member)).expect("storage");
            }
            set
        };
        let merged = |left: &Names, right: &Names| -> Vec<(String, MemberOf)> {
            left.merged(right)
                .map(|(member, holder)| (String::from(member.as_str()), holder))
                .collect()
        };
        let left = of(&["b", "aa", "abc"]);
        let right = of(&["c", "aa", "zzzz"]);
        let expected = [
            ("b", Left),
            ("c", Right),
            ("aa", Both),
            ("abc", Left),
            ("zzzz", Right),
        ]
        .map(|(member, holder)| (String::from(member), holder));
        assert_eq!(merged(&left, &right), expected);
        let mirrored = expected.clone().map(|(member, holder)| {
            let holder = match holder {
                Left => Right,
                Right => Left,
                Both => Both,
            };
            (member, holder)
        });
        assert_eq!(merged(&right, &left), mirrored);
        // The union's count and the intersection's, from clones of one pass.
        let pass = left.merged(&right);
        assert_eq!(pass.clone().count(), 5);
        assert_eq!(pass.filter(|(_, holder)| *holder == Both).count(), 1);
        let empty = Names::default();
        assert!(merged(&empty, &empty).is_empty());
        assert_eq!(
            merged(&left, &empty),
            [("b", Left), ("aa", Left), ("abc", Left)].map(|(m, h)| (String::from(m), h))
        );
        assert!(left.merged(&left).all(|(_, holder)| holder == Both));
    }

    /// Each key's canonical comparison is the bytewise comparison of the
    /// encodings the bounded encoder writes, over every pair of `keys`.
    fn check<K>(keys: &[K])
    where
        K: CanonicalKey + crate::bounded::encoding::Schema + core::fmt::Debug,
    {
        let encoded = |key: &K| {
            Vec::from(
                crate::bounded::encode(key, &mut Limits::unlimited())
                    .expect("encodes")
                    .as_ref(),
            )
        };
        for left in keys {
            for right in keys {
                assert_eq!(
                    left.canonical_cmp(right),
                    encoded(left).cmp(&encoded(right)),
                    "{left:?} and {right:?}"
                );
            }
        }
    }

    /// A derived type's canonical order is its encoding's, for every shape
    /// the derive writes: a record with optional fields, a newtype, a unit
    /// struct, and an enum of unit, tuple and named variants, whose members
    /// then form a set that encodes in that order.
    #[cfg(feature = "derive")]
    #[test]
    fn a_derived_order_is_the_encodings_own() {
        use crate::{CBORBoundedEncodable, CBORCanonicalKey};

        #[derive(Debug, CBORBoundedEncodable, CBORCanonicalKey)]
        struct Record {
            #[cbor(n = 1)]
            count: u64,
            #[cbor(n = 0)]
            flag: Option<bool>,
            #[cbor(n = 24)]
            note: Option<String>,
        }

        #[derive(Debug, CBORBoundedEncodable, CBORCanonicalKey)]
        struct Wrapped(Vec<u64>);

        #[derive(Debug, CBORBoundedEncodable, CBORCanonicalKey)]
        struct Nothing;

        #[derive(Debug, CBORBoundedEncodable, CBORCanonicalKey)]
        enum Grant {
            #[cbor(n = 300)]
            All,
            #[cbor(n = 2)]
            None,
            #[cbor(n = 1)]
            Count(u64),
            #[cbor(n = 0)]
            Pair(u64, Wrapped),
            #[cbor(n = 5)]
            Read {
                #[cbor(n = 0)]
                pattern: Option<String>,
            },
            #[cbor(n = 4)]
            Record(Record),
        }

        let record = |count, flag, note: Option<&str>| Record {
            count,
            flag,
            note: note.map(String::from),
        };
        check(&[
            record(1, None, None),
            record(24, None, None),
            record(1, Some(true), None),
            record(1, Some(false), None),
            record(1, None, Some("a")),
            record(0, None, Some("")),
            record(1, Some(true), Some("a")),
            record(1, Some(true), Some("b")),
        ]);
        check(&[
            Wrapped(Vec::new()),
            Wrapped(Vec::from([1])),
            Wrapped(Vec::from([0, 0])),
        ]);
        check(&[Nothing, Nothing]);
        let grants = || {
            Vec::from([
                Grant::All,
                Grant::None,
                Grant::Count(0),
                Grant::Count(1000),
                Grant::Pair(7, Wrapped(Vec::new())),
                Grant::Pair(7, Wrapped(Vec::from([1]))),
                Grant::Pair(8, Wrapped(Vec::new())),
                Grant::Read { pattern: None },
                Grant::Read {
                    pattern: Some(String::from("a")),
                },
                Grant::Read {
                    pattern: Some(String::from("b")),
                },
                Grant::Record(record(1, None, None)),
                Grant::Record(record(1, Some(true), None)),
            ])
        };
        check(&grants());
        let mut set = CanonicalSet::<Grant>::default();
        for grant in grants().into_iter().rev() {
            assert_eq!(set.add(grant), Ok(true));
        }
        assert_eq!(set.add(Grant::Count(1000)), Ok(false));
        assert!(set.contains(&Grant::None));
        assert!(
            set.members()
                .zip(set.members().skip(1))
                .all(|(earlier, later)| earlier.canonical_cmp(later).is_lt())
        );
    }

    /// Each structured key's canonical comparison is the bytewise comparison
    /// of the encodings, over every pair of its samples.
    #[test]
    fn structured_order_is_the_encodings_own() {
        check(&[(), ()]);
        check(&[false, true]);
        check(&[
            Vec::new(),
            Vec::from([0u64]),
            Vec::from([24]),
            Vec::from([0, 0]),
            Vec::from([23, 24]),
            Vec::from([1000]),
        ]);
        check(&[[0u8, 255], [24, 0], [1, 1]]);
        let set = |members: &[u64]| {
            let mut set = CanonicalSet::<u64>::default();
            for member in members {
                set.add(*member).expect("storage");
            }
            set
        };
        check(&[
            set(&[]),
            set(&[1]),
            set(&[1, 2]),
            set(&[24]),
            set(&[0, 300]),
        ]);
    }
}
