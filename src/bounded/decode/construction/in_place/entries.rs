//! A canonical map on stock std ([`CanonicalMap`]): its entries paired in
//! one buffer, decoded and encoded by the governed codec.
//!
//! Decoding is the sequence engine's (`vector.rs`): an entry is one element
//! of two parts, its key then its value, read from a map node, each part
//! built through its own binding with a sequence record of its own
//! ([`Pair`]). dCBOR parsing refuses unsorted, duplicate and colliding keys
//! before construction, so the entries arrive in canonical order, bytewise
//! over the encoded keys, which for text puts a shorter key first: not
//! `K`'s `Ord`. Encoding answers a counted unordered map and one entry per
//! element, which preparation orders by encoded key and checks for
//! duplicates (`encoding/maps/order.rs`).
//!
//! The carrier is its own type, not `Vec<MapEntry<K, V>>`: a vector's
//! binding is every `Vec<T: InPlace<A>>`'s, and a downstream crate may make
//! `MapEntry` an `InPlace` of its own allocator, so a second binding of the
//! vector would overlap it (E0119).
extern crate alloc;
use super::text::Buffer;
use super::vector::{
    Complete, Element, Parts, Sequence, SequenceState, build_sequence, element_sequence_cost,
    permits_sequence, reclaim_sequence, remaining_sequence,
};
use super::*;
use crate::bounded::decode::construction::reclamation::{Custody, Mode, Peek, Place};
use crate::bounded::encoding::{Instruction, Schema, TransferableSchema};
use alloc::collections::TryReserveError;
use alloc::vec::Vec;
use core::borrow::Borrow;
use core::cmp::Ordering;
use core::ptr::addr_of_mut;

/// One entry of a canonical map: its key and its value, stored together.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MapEntry<K, V> {
    pub key: K,
    pub value: V,
}

/// A key whose place in a canonical map is known without encoding it.
pub trait CanonicalKey {
    /// How this key's canonical encoding stands to `other`'s, bytewise: the
    /// order of a dCBOR map's keys, which is not `Ord`'s. Equal exactly when
    /// the encodings are.
    fn canonical_cmp(&self, other: &Self) -> Ordering;
}

/// A string's encoding is its length's head, shortest first, then its bytes.
impl CanonicalKey for [u8] {
    fn canonical_cmp(&self, other: &Self) -> Ordering {
        (self.len(), self).cmp(&(other.len(), other))
    }
}

impl CanonicalKey for str {
    fn canonical_cmp(&self, other: &Self) -> Ordering {
        self.as_bytes().canonical_cmp(other.as_bytes())
    }
}

impl CanonicalKey for alloc::string::String {
    fn canonical_cmp(&self, other: &Self) -> Ordering {
        self.as_str().canonical_cmp(other.as_str())
    }
}

impl<R: crate::ValueRule> CanonicalKey for crate::RuledText<R> {
    fn canonical_cmp(&self, other: &Self) -> Ordering {
        self.as_str().canonical_cmp(other.as_str())
    }
}

/// The byte string of its bytes, so two spellings of one text are two keys.
impl<B: Buffer + AsRef<B::Source>, R: crate::ValueRule> CanonicalKey for crate::Verbatim<B, R> {
    fn canonical_cmp(&self, other: &Self) -> Ordering {
        self.as_bytes().canonical_cmp(other.as_bytes())
    }
}

impl CanonicalKey for crate::ByteString {
    fn canonical_cmp(&self, other: &Self) -> Ordering {
        self.data().canonical_cmp(other.data())
    }
}

/// Borrowed bytes, so a map is built and encoded over what its caller holds.
impl CanonicalKey for crate::bounded::encoding::ByteSlice<'_> {
    fn canonical_cmp(&self, other: &Self) -> Ordering {
        self.0.canonical_cmp(other.0)
    }
}

impl<const N: usize, R: crate::ValueRule> CanonicalKey for crate::FixedBytes<N, R> {
    fn canonical_cmp(&self, other: &Self) -> Ordering {
        self.as_bytes().canonical_cmp(other.as_bytes())
    }
}

/// A reference is encoded as what it refers to.
impl<T: CanonicalKey + ?Sized> CanonicalKey for &T {
    fn canonical_cmp(&self, other: &Self) -> Ordering {
        T::canonical_cmp(self, other)
    }
}

macro_rules! integer_keys {
    ($($ty:ty),* $(,)?) => {$(
        /// The unsigned integers ascending, then the negative ones by the
        /// argument `-1 - n` ascending, so from -1 down.
        impl CanonicalKey for $ty {
            fn canonical_cmp(&self, other: &Self) -> Ordering {
                let place = |n: $ty| {
                    let n = i128::try_from(n).unwrap_or(i128::MAX);
                    let negative = n.is_negative();
                    (negative, if negative { !n } else { n })
                };
                place(*self).cmp(&place(*other))
            }
        }
    )*};
}
integer_keys!(u8, u16, u32, u64, usize, i8, i16, i32, i64);

/// An integer of a declared range (`ranged.rs`), ordered as its primitive.
macro_rules! ranged {
    ($($ranged:ident => $integer:ty),* $(,)?) => {$(
        impl<const MIN: $integer, const MAX: $integer> CanonicalKey
            for deranged::$ranged<MIN, MAX>
        {
            fn canonical_cmp(&self, other: &Self) -> Ordering {
                self.get().canonical_cmp(&other.get())
            }
        }
    )*};
}
crate::ranged::ranged_integers!(ranged);

/// `false` is `0xf4`, `true` `0xf5`.
impl CanonicalKey for bool {
    fn canonical_cmp(&self, other: &Self) -> Ordering {
        u8::from(*self).canonical_cmp(&u8::from(*other))
    }
}

/// Nothing has one encoding, `null`.
impl CanonicalKey for () {
    fn canonical_cmp(&self, _: &Self) -> Ordering {
        Ordering::Equal
    }
}

/// How two arrays' encodings stand: the counts' heads, then the first
/// elements that differ. The one order of every array-encoded carrier.
fn sequence_cmp<T: CanonicalKey>(left: &[T], right: &[T]) -> Ordering {
    left.len().canonical_cmp(&right.len()).then_with(|| {
        left.iter()
            .zip(right)
            .map(|(left, right)| left.canonical_cmp(right))
            .find(|order| order.is_ne())
            .unwrap_or(Ordering::Equal)
    })
}

/// An array of its elements, bytes included: a `Vec<u8>` encodes integers.
impl<T: CanonicalKey> CanonicalKey for Vec<T> {
    fn canonical_cmp(&self, other: &Self) -> Ordering {
        sequence_cmp(self, other)
    }
}

impl<T: CanonicalKey, const N: usize> CanonicalKey for [T; N] {
    fn canonical_cmp(&self, other: &Self) -> Ordering {
        sequence_cmp(self, other)
    }
}

/// A box is encoded as its payload.
impl<T: CanonicalKey, const LEVELS: usize> CanonicalKey for super::StableBox<T, LEVELS> {
    fn canonical_cmp(&self, other: &Self) -> Ordering {
        self.get().canonical_cmp(other.get())
    }
}

/// A map's encoding is its count's head, then each key and its value in the
/// map's order.
impl<K: CanonicalKey, V: CanonicalKey> CanonicalKey for CanonicalMap<K, V> {
    fn canonical_cmp(&self, other: &Self) -> Ordering {
        self.0.len().canonical_cmp(&other.0.len()).then_with(|| {
            self.0
                .iter()
                .zip(&other.0)
                .map(|(left, right)| {
                    left.key
                        .canonical_cmp(&right.key)
                        .then_with(|| left.value.canonical_cmp(&right.value))
                })
                .find(|order| order.is_ne())
                .unwrap_or(Ordering::Equal)
        })
    }
}

/// A map of distinct keys, its entries in one buffer in canonical order,
/// bytewise over their encoded keys: the order a decoded map has and its
/// builder checks ([`Self::from_entries`]). So two maps of the same entries
/// are equal, and lookup is binary search in that order ([`Self::get`]).
#[repr(transparent)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CanonicalMap<K, V>(Vec<MapEntry<K, V>>);

impl<K: CanonicalKey, V> CanonicalMap<K, V> {
    /// `entries` as a map, each key strictly before the next in canonical
    /// order, checked in one pass over adjacent pairs; refused, `entries`
    /// returned whole, at the first pair out of order or equal.
    pub fn from_entries(entries: Vec<MapEntry<K, V>>) -> Result<Self, Vec<MapEntry<K, V>>> {
        if entries
            .windows(2)
            .all(|pair| pair[0].key.canonical_cmp(&pair[1].key).is_lt())
        {
            Ok(Self(entries))
        } else {
            Err(entries)
        }
    }

    /// `entries` in any order as a map, sorted where they lie; refused, they
    /// are returned whole, sorted, when two keys are equal.
    pub fn from_unordered(mut entries: Vec<MapEntry<K, V>>) -> Result<Self, Vec<MapEntry<K, V>>> {
        entries.sort_unstable_by(|left, right| left.key.canonical_cmp(&right.key));
        Self::from_entries(entries)
    }

    /// Where `key` is, or where it would be inserted.
    fn index<Q>(&self, key: &Q) -> Result<usize, usize>
    where
        K: Borrow<Q>,
        Q: CanonicalKey + ?Sized,
    {
        self.0
            .binary_search_by(|entry| Borrow::<Q>::borrow(&entry.key).canonical_cmp(key))
    }

    /// The value of `key`, by binary search. A key is sought by any borrowed
    /// form whose canonical order is its own, a text's by its `str`.
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: CanonicalKey + ?Sized,
    {
        let index = self.index(key).ok()?;
        self.0.get(index).map(|entry| &entry.value)
    }

    /// The value of `key`, to change in place.
    pub fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: CanonicalKey + ?Sized,
    {
        let index = self.index(key).ok()?;
        self.0.get_mut(index).map(|entry| &mut entry.value)
    }

    /// Set `key`'s value, returning the one it replaces, whose key is kept.
    /// A key not yet held takes one entry's storage, which
    /// [`Self::try_reserve`] can acquire beforehand.
    ///
    /// # Errors
    /// The storage could not be reserved; the map is unchanged.
    pub fn insert(&mut self, key: K, value: V) -> Result<Option<V>, TryReserveError> {
        match self.index(&key) {
            Ok(index) => Ok(self
                .0
                .get_mut(index)
                .map(|entry| core::mem::replace(&mut entry.value, value))),
            Err(index) => {
                self.0.try_reserve(1)?;
                self.0.insert(index, MapEntry { key, value });
                Ok(None)
            }
        }
    }

    /// Remove `key`'s entry, returning its value.
    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: CanonicalKey + ?Sized,
    {
        let index = self.index(key).ok()?;
        Some(self.0.remove(index).value)
    }
}

impl<K: crate::TryClone, V: crate::TryClone> crate::TryClone for MapEntry<K, V> {
    fn try_clone(&self) -> Result<Self, TryReserveError> {
        Ok(Self {
            key: self.key.try_clone()?,
            value: self.value.try_clone()?,
        })
    }
}

/// The entries' copy, whose keys keep their order. A set's is its members'.
impl<K: crate::TryClone, V: crate::TryClone> crate::TryClone for CanonicalMap<K, V> {
    fn try_clone(&self) -> Result<Self, TryReserveError> {
        Ok(Self(self.0.try_clone()?))
    }
}

/// The empty map.
impl<K, V> Default for CanonicalMap<K, V> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<K, V> CanonicalMap<K, V> {
    /// The entries, in the map's order.
    pub fn entries(&self) -> &[MapEntry<K, V>] {
        &self.0
    }

    /// Each key and its value, in the map's order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&K, &V)> {
        self.0.iter().map(|entry| (&entry.key, &entry.value))
    }

    /// Each key and its value, to change in place. A key cannot be changed,
    /// so the order holds.
    pub fn iter_mut(&mut self) -> impl ExactSizeIterator<Item = (&K, &mut V)> {
        self.0
            .iter_mut()
            .map(|entry| (&entry.key, &mut entry.value))
    }

    /// Keep the entries `keep` returns true for, in order.
    pub fn retain(&mut self, mut keep: impl FnMut(&K, &mut V) -> bool) {
        self.0
            .retain_mut(|entry| keep(&entry.key, &mut entry.value));
    }

    /// Reserve storage for `additional` more entries, so that inserting them
    /// cannot fail.
    ///
    /// # Errors
    /// The storage could not be reserved; the map is unchanged.
    pub fn try_reserve(&mut self, additional: usize) -> Result<(), TryReserveError> {
        self.0.try_reserve(additional)
    }

    /// The entries the map holds without reserving more storage.
    pub fn capacity(&self) -> usize {
        self.0.capacity()
    }

    /// The number of entries.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether the map holds no entry.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The entries, consumed.
    pub fn into_entries(self) -> Vec<MapEntry<K, V>> {
        self.0
    }
}

/// One part's construction state within a map: the key's or the value's,
/// naming which.
pub enum EntryRecord<KS, VS> {
    Key(KS),
    Value(VS),
}

// An entry is its key, then its value.
impl<KS, VS> Parts for EntryRecord<KS, VS> {
    const PARTS: usize = 2;
}

/// A part's observation, naming the part.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum EntryObservation<K, V> {
    Key(K),
    Value(V),
}

impl<KS: Custody, VS: Custody> Custody for EntryRecord<KS, VS> {
    type Observation = EntryObservation<KS::Observation, VS::Observation>;

    fn observe(&mut self) -> Self::Observation {
        match self {
            Self::Key(key) => EntryObservation::Key(key.observe()),
            Self::Value(value) => EntryObservation::Value(value.observe()),
        }
    }
}

/// A part's cleanup class, naming the part.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[non_exhaustive]
pub enum EntryClass<K, V> {
    Key(K),
    Value(V),
}

// A record's cleanup is its part's own binding's, whose class is a
// simulation of it; the part is named by the record's variant.
impl<KS: Reduction, VS: Reduction> Reduction for EntryRecord<KS, VS> {
    type Class = EntryClass<KS::Class, VS::Class>;

    fn class(observation: &Self::Observation) -> Self::Class {
        match observation {
            EntryObservation::Key(key) => EntryClass::Key(KS::class(key)),
            EntryObservation::Value(value) => EntryClass::Value(VS::class(value)),
        }
    }
}

// A complete key record is of the key's one complete class, a complete value
// record of the value's.
impl<KS: Uniform, VS: Uniform> Complete for EntryRecord<KS, VS> {
    fn complete(part: usize) -> Self::Class {
        match part {
            0 => EntryClass::Key(KS::COMPLETE),
            _ => EntryClass::Value(VS::COMPLETE),
        }
    }
}

/// The key's slot within an entry's, when the record is the key's.
///
/// # Safety
/// The slot's record is the one paired with this entry's place.
unsafe fn key_slot<'c, K, V, KS, VS, M: Mode>(
    slot: Slot<'c, MapEntry<K, V>, EntryRecord<KS, VS>, M>,
) -> Option<Slot<'c, K, KS, M>> {
    let (place, record) = slot.into_parts();
    let EntryRecord::Key(state) = record else {
        return None;
    };
    // SAFETY: the key field's place by raw projection, paired with the key's
    // own state, which the record holds.
    Some(unsafe { Slot::new(place.project(|entry| addr_of_mut!((*entry).key)), state) })
}

/// The value's slot within an entry's, when the record is the value's.
///
/// # Safety
/// As [`key_slot`].
unsafe fn value_slot<'c, K, V, KS, VS, M: Mode>(
    slot: Slot<'c, MapEntry<K, V>, EntryRecord<KS, VS>, M>,
) -> Option<Slot<'c, V, VS, M>> {
    let (place, record) = slot.into_parts();
    let EntryRecord::Value(state) = record else {
        return None;
    };
    // SAFETY: the value field's place by raw projection, paired with the
    // value's own state, which the record holds.
    Some(unsafe { Slot::new(place.project(|entry| addr_of_mut!((*entry).value)), state) })
}

/// The strategy of a map's entries: each a [`MapEntry`] of two parts.
pub struct Pair<K, V>(core::marker::PhantomData<fn() -> (K, V)>);

type Record<K, V, A> = EntryRecord<<K as Reclaim<A>>::State, <V as Reclaim<A>>::State>;

// SAFETY: parts: two, the key's record pushed first, then the value's, each
// started as its part's binding's `INITIAL` and naming its part; a record
// of one part never projects the other's place (`key_slot`, `value_slot`
// refuse it). count: a map node's entries. delegation: each part is built,
// reclaimed, counted and observed through its own binding's part entries,
// at its field's place projected from the entry's by one expression, with
// the state its record holds. cost: both parts as children, each encoding
// at least one byte.
unsafe impl<K: InPlace<A>, V: InPlace<A>, A: Allocator> Element<A> for Pair<K, V> {
    type Item = MapEntry<K, V>;
    const DISPATCH_DEPTH: usize = deeper(K::DISPATCH_DEPTH, V::DISPATCH_DEPTH);
    const WIRE: crate::bounded::decode::Options = K::WIRE.either(V::WIRE);
    const CHILDREN: Option<ConstructionCost> = both_children(K::COST, V::COST);
    const LEVEL_DEPTH: usize = deeper(K::LEVEL_DEPTH, V::LEVEL_DEPTH);
    const LEVEL_WIRE: crate::bounded::decode::Options = K::LEVEL_WIRE.either(V::LEVEL_WIRE);
    const LEVEL_CHILDREN: Option<ConstructionCost> = both_children(K::LEVEL_COST, V::LEVEL_COST);
    type Record = Record<K, V, A>;

    fn count(kind: Kind<'_>) -> Option<u64> {
        match kind {
            Kind::Map(count) => Some(count),
            _ => None,
        }
    }

    fn start(part: usize) -> Option<Self::Record> {
        match part {
            0 => Some(EntryRecord::Key(K::INITIAL)),
            1 => Some(EntryRecord::Value(V::INITIAL)),
            _ => None,
        }
    }

    fn build(
        ctx: Context<'_, '_, '_, '_, MapEntry<K, V>, Self::Record, A>,
        a: &mut A,
    ) -> ConstructResult<Built, A> {
        let mut ctx = ctx;
        let index = ctx.index();
        if matches!(ctx.slot().custody(), EntryRecord::Key(_)) {
            // SAFETY: the key's place and state, projected from this entry's.
            let key = unsafe {
                ctx.part(index, |slot| {
                    key_slot(slot).ok_or(BoundedError::<A::Refusal>::PlanMismatch)
                })
            }?;
            build_part::<K, A>(key, a)
        } else {
            // SAFETY: the value's place and state, projected from this entry's.
            let value = unsafe {
                ctx.part(index, |slot| {
                    value_slot(slot).ok_or(BoundedError::<A::Refusal>::PlanMismatch)
                })
            }?;
            build_part::<V, A>(value, a)
        }
    }

    fn reclaim(
        mut slot: Slot<'_, MapEntry<K, V>, Self::Record>,
        cleanup: &mut Cleanup<'_, A>,
    ) -> BoundedResult<Reclaimed, A> {
        if matches!(slot.custody(), EntryRecord::Key(_)) {
            // SAFETY: the key's place and state, projected from this entry's.
            let key = unsafe { key_slot(slot) }.ok_or(BoundedError::PlanMismatch)?;
            reclaim_part::<K, A>(key, cleanup)
        } else {
            // SAFETY: the value's place and state, projected from this entry's.
            let value = unsafe { value_slot(slot) }.ok_or(BoundedError::PlanMismatch)?;
            reclaim_part::<V, A>(value, cleanup)
        }
    }

    fn outstanding(mut slot: PeekSlot<'_, MapEntry<K, V>, Self::Record>) -> Option<u64> {
        if matches!(slot.custody(), EntryRecord::Key(_)) {
            // SAFETY: the key's place and state, observed.
            remaining_part::<K, A>(unsafe { key_slot(slot) }?)
        } else {
            // SAFETY: the value's place and state, observed.
            remaining_part::<V, A>(unsafe { value_slot(slot) }?)
        }
    }

    fn permits(
        mut slot: PeekSlot<'_, MapEntry<K, V>, Self::Record>,
        sink: &mut dyn CustodySink<A::Permit>,
    ) -> PermitsObserved {
        if matches!(slot.custody(), EntryRecord::Key(_)) {
            // SAFETY: the key's place and state, observed.
            match unsafe { key_slot(slot) } {
                Some(key) => observe_part::<K, A>(key, sink),
                None => PermitsObserved::Complete,
            }
        } else {
            // SAFETY: the value's place and state, observed.
            match unsafe { value_slot(slot) } {
                Some(value) => observe_part::<V, A>(value, sink),
                None => PermitsObserved::Complete,
            }
        }
    }
}

/// The map's vector, at the map's place: the map is transparent over it.
///
/// # Safety
/// `place` is a map's.
const unsafe fn vector<K, V, M: Mode>(
    place: Place<CanonicalMap<K, V>, M>,
) -> Place<Vec<MapEntry<K, V>>, M> {
    // SAFETY: `CanonicalMap` is `repr(transparent)` over its vector.
    unsafe { place.cast() }
}

// SAFETY: the map is its vector, transparently, each method delegating to
// `Vec<T>`'s impl at the vector's place, cast from the map's. elements: the
// vector's, in its buffer. length: the vector's, running no destructor.
// release: the vector's, freeing only its buffer.
unsafe impl<K, V> Sequence<MapEntry<K, V>> for CanonicalMap<K, V> {
    const INLINE: bool = <Vec<MapEntry<K, V>> as Sequence<MapEntry<K, V>>>::INLINE;
    const HEADER: Unit<Caller> = <Vec<MapEntry<K, V>> as Sequence<MapEntry<K, V>>>::HEADER;
    const RELEASE: Unit<Caller> = <Vec<MapEntry<K, V>> as Sequence<MapEntry<K, V>>>::RELEASE;

    fn accepts(count: usize) -> bool {
        <Vec<MapEntry<K, V>> as Sequence<MapEntry<K, V>>>::accepts(count)
    }

    unsafe fn initialize<C: ?Sized>(place: Place<Self>, custody: &mut C) {
        // SAFETY: forwarded from the caller, at the vector's place.
        unsafe { Sequence::initialize(vector(place), custody) }
    }

    unsafe fn reserve<C: ?Sized>(place: Place<Self>, custody: &mut C, count: usize) -> bool {
        // SAFETY: as `initialize`.
        unsafe { Sequence::reserve(vector(place), custody, count) }
    }

    unsafe fn elements<C: ?Sized>(place: Place<Self>, custody: &mut C) -> Place<MapEntry<K, V>> {
        // SAFETY: as `initialize`.
        unsafe { Sequence::elements(vector(place), custody) }
    }

    unsafe fn peek_elements<C: ?Sized>(place: Peek<Self>, custody: &C) -> Peek<MapEntry<K, V>> {
        // SAFETY: as `initialize`.
        unsafe { Sequence::peek_elements(vector(place), custody) }
    }

    unsafe fn capacity<C: ?Sized>(place: Peek<Self>, custody: &C) -> usize {
        // SAFETY: as `initialize`.
        unsafe { Sequence::capacity(vector(place), custody) }
    }

    unsafe fn set_len<C: ?Sized>(place: Place<Self>, custody: &mut C, len: usize) {
        // SAFETY: as `initialize`.
        unsafe { Sequence::set_len(vector(place), custody, len) }
    }

    unsafe fn release<C: ?Sized>(place: Place<Self>, custody: &mut C) {
        // SAFETY: as `initialize`.
        unsafe { Sequence::release(vector(place), custody) }
    }
}

// SAFETY: admission, state, done, escape, provenance and order: the shared
// sequence engine's (`build_sequence`) over two-part entries (`Pair`):
// admission: the metadata, the header, the payload reservation, each part
// record and every part step are admitted before they run. state: a part
// record is pushed before its part acquires anything and describes it until
// reclamation, partials included. done: `Done` once the declared count of
// entries is built, key and value each, and the length committed; more or
// fewer children than declared are refused. escape: entry places lie in the
// reserved buffer the vector owns and are never returned. provenance: the
// engine initializes the vector and each spare-capacity entry in final
// storage, through places derived from the slot's. order: a build past
// completion or once cleanup began is refused `PlanMismatch`, nothing
// changed. cost: `sequence_cost` of the sequence's parts over the key's and
// value's costs as children (`Pair::CHILDREN`).
unsafe impl<K: InPlace<A>, V: InPlace<A>, A: Allocator> InPlace<A> for CanonicalMap<K, V> {
    /// The sequence's own parts over its entries' two parts.
    const COST: ConstructionCost = crate::const_cost!(
        element_sequence_cost::<Pair<K, V>, Self, A>(<Pair<K, V> as Element<A>>::CHILDREN)
    );
    /// A map of keys and values: one level over the deeper of the two.
    const WIRE: crate::bounded::decode::Options = <Pair<K, V> as Element<A>>::WIRE.nested();
    /// As `COST`, over its entries' level costs.
    const LEVEL_COST: ConstructionCost =
        crate::const_cost!(element_sequence_cost::<Pair<K, V>, Self, A>(
            <Pair<K, V> as Element<A>>::LEVEL_CHILDREN
        ));
    /// As `WIRE`, over its entries' level profiles.
    const LEVEL_WIRE: crate::bounded::decode::Options =
        <Pair<K, V> as Element<A>>::LEVEL_WIRE.nested();

    fn build_step<'b>(
        ctx: BindingContext<'b, '_, '_, '_, Self, A>,
        a: &mut A,
    ) -> ConstructResult<Building<'b, Self>, A> {
        build_sequence::<Pair<K, V>, Self, A>(ctx, a)
    }
}

// SAFETY: initial: `State::INITIAL`, nothing installed, no part recorded.
// state: the metadata, the vector's phase, the payload's permit and each
// part's record describe everything acquired. admission: each cleanup unit
// of the shared engine (`reclaim_sequence`), and each part's own, is
// admitted before it runs, a refusal changing nothing. cleanup: the engine
// reclaims every recorded part through its own binding, newest first, then
// frees the buffer without dropping entries, allocating nothing and never
// unwinding. done: `Done` once every part is reclaimed and the buffer and
// metadata released. order: a step after `Done` reports `Done`; the count
// and observation read only recorded parts. depth: one level above the
// deeper part's, exact. count: `remaining_sequence` counts every part's
// remaining and the engine's own units.
unsafe impl<K: InPlace<A>, V: InPlace<A>, A: Allocator> Reclaim<A> for CanonicalMap<K, V> {
    const DISPATCH_DEPTH: usize = <Pair<K, V> as Element<A>>::DISPATCH_DEPTH.saturating_add(1);
    const LEVEL_DEPTH: usize = <Pair<K, V> as Element<A>>::LEVEL_DEPTH.saturating_add(1);
    type State = SequenceState<Pair<K, V>, A>;
    const INITIAL: Self::State = super::vector::State::INITIAL;

    fn reclaim_step(
        slot: Slot<'_, Self, Self::State>,
        cleanup: &mut Cleanup<'_, A>,
    ) -> BoundedResult<Reclaimed, A> {
        reclaim_sequence::<Pair<K, V>, Self, A>(slot, cleanup)
    }

    fn remaining(slot: PeekSlot<'_, Self, Self::State>) -> Option<u64> {
        remaining_sequence::<Pair<K, V>, Self, A>(slot)
    }

    fn observe_permits(
        slot: PeekSlot<'_, Self, Self::State>,
        sink: &mut dyn CustodySink<A::Permit>,
    ) -> PermitsObserved {
        permits_sequence::<Pair<K, V>, Self, A>(slot, sink)
    }
}

/// Its counted head, then one entry per element in stored order;
/// preparation orders them by encoded key and refuses a duplicate.
impl<K: Schema, V: Schema> Schema for CanonicalMap<K, V> {
    fn instruction(&self, index: usize) -> Instruction<'_> {
        if index == 0 {
            return Instruction::CountedUnorderedMap(self.0.len() as u64);
        }
        self.0.get(index - 1).map_or(Instruction::End, |entry| {
            Instruction::Entry(&entry.key, &entry.value)
        })
    }
}

// SAFETY: references: a counted head, then each entry's key and value, which
// the map holds immutably while retained. cursors: none, no instruction is
// `Entries`. recursion: keys and values are `TransferableSchema`.
unsafe impl<K: TransferableSchema, V: TransferableSchema> TransferableSchema
    for CanonicalMap<K, V>
{
}

#[cfg(test)]
#[cfg(feature = "std")]
mod tests {
    use super::*;
    use crate::bounded::Limits;
    use crate::{Rule, RuledText, State, Step, ValueRule};

    /// One to eight lowercase letters.
    struct Word;
    impl ValueRule for Word {
        const RULE: Rule = Rule::new(&[State::ending(&[Step::chars('a', 'z', 0)])]).length(1, 8);
    }

    fn entry(key: &str, value: u64) -> MapEntry<RuledText<Word>, u64> {
        MapEntry {
            key: RuledText::new(key).expect("a word"),
            value,
        }
    }

    /// `{"b": 1, "aa": 2}`.
    const CANONICAL: [u8; 8] = [0xa2, 0x61, b'b', 0x01, 0x62, b'a', b'a', 0x02];

    /// A built map encodes to its canonical bytes and equals the map those
    /// bytes decode to.
    #[test]
    fn a_built_map_is_the_map_its_encoding_decodes_to() {
        let built = CanonicalMap::from_entries(Vec::from([entry("b", 1), entry("aa", 2)]))
            .expect("ordered by encoding");
        let mut limits = Limits::unlimited();
        let encoded = crate::bounded::encode(&built, &mut limits).expect("encodes");
        assert_eq!(encoded.as_ref(), &CANONICAL[..]);
        let decoded =
            crate::bounded::decode::decode_typed::<CanonicalMap<RuledText<Word>, u64>, _>(
                &CANONICAL,
                &mut limits,
            )
            .expect("decodes");
        assert_eq!(decoded.value(), &built);
    }

    /// Each key's canonical comparison is the bytewise comparison of the
    /// encodings, over every pair of each kind's samples.
    #[test]
    fn canonical_order_is_the_encodings_own() {
        fn check<K: CanonicalKey + Clone + core::fmt::Debug>(keys: &[K])
        where
            crate::CBOR: From<K>,
        {
            for left in keys {
                for right in keys {
                    let encoded = |key: &K| crate::CBOR::from(key.clone()).to_cbor_data();
                    assert_eq!(
                        left.canonical_cmp(right),
                        encoded(left).cmp(&encoded(right)),
                        "{left:?} and {right:?}"
                    );
                }
            }
        }
        check(&[0u64, 1, 23, 24, 255, 256, 65_536, u64::MAX]);
        check(&[
            i64::MIN,
            -65_537,
            -257,
            -25,
            -24,
            -2,
            -1,
            0,
            1,
            24,
            i64::MAX,
        ]);
        check(&["", "a", "b", "aa", "ab", "zz", "aaa"].map(alloc::string::String::from));
        check(&["z".repeat(23), "a".repeat(24), "a".repeat(256)]);
        check(&["", "b", "\u{e9}", "e\u{301}", "aaa", "\u{10ffff}"].map(<crate::Verbatim>::from));
        let bytes = [&[][..], &[0], &[255], &[0, 0], &[0, 255]];
        check(&bytes.map(crate::ByteString::from));
        check(&[[0u8, 1], [0, 0], [255, 0], [1, 255]].map(crate::FixedBytes::<2>::new));
        /// Any bytes.
        struct Octets;
        impl ValueRule for Octets {
            const RULE: Rule = Rule::new(&[State::ending(&[Step::bytes(0, 0xFF, 0)])]);
        }
        check(&bytes.map(|bytes| {
            crate::Verbatim::<crate::ByteString, Octets>::try_from(bytes).expect("any bytes")
        }));
        check(
            &[-300i16, -24, -1, 0, 1, 23, 24, 300]
                .map(|n| deranged::RangedI16::<-300, 300>::new(n).expect("within the range")),
        );
    }

    /// A duplicate key reaching the encoder is refused there: its builder
    /// refuses one, so the vector is set directly.
    #[test]
    fn a_duplicate_key_is_refused_by_the_encoder() {
        let duplicate = CanonicalMap(Vec::from([entry("b", 1), entry("b", 2)]));
        assert!(matches!(
            crate::bounded::encode(&duplicate, &mut Limits::unlimited()),
            Err(BoundedError::DuplicateKey)
        ));
    }

    /// The builder refuses an unordered or repeated key, returning the
    /// entries whole.
    #[test]
    fn the_builder_refuses_unordered_and_repeated_keys() {
        let unordered = Vec::from([entry("aa", 2), entry("b", 1)]);
        let returned =
            CanonicalMap::from_entries(unordered.clone()).expect_err("\"aa\" encodes after \"b\"");
        assert_eq!(returned, unordered);
        assert!(CanonicalMap::from_entries(Vec::from([entry("b", 1), entry("b", 2)])).is_err());
        assert!(CanonicalMap::<RuledText<Word>, u64>::from_entries(Vec::new()).is_ok());
    }

    /// Lookup by binary search in canonical order.
    #[test]
    fn entries_are_found_by_key() {
        let map =
            CanonicalMap::from_entries(Vec::from([entry("b", 1), entry("aa", 2), entry("abc", 3)]))
                .expect("ordered by encoding");
        let sought = |word: &str| map.get(&RuledText::new(word).expect("a word")).copied();
        assert_eq!(sought("b"), Some(1));
        assert_eq!(sought("aa"), Some(2));
        assert_eq!(sought("abc"), Some(3));
        assert_eq!(sought("c"), None);
        // By the text itself, which need not keep the rule.
        assert_eq!(map.get("aa"), Some(&2));
        assert_eq!(map.get("A"), None);
        assert_eq!(map.len(), 3);
        assert!(!map.is_empty());
    }

    /// A map changed entry by entry is the map built of the entries it ends
    /// with: always in canonical order, a key held once.
    #[test]
    fn edits_keep_the_canonical_order() {
        let word = |text: &str| RuledText::<Word>::new(text).expect("a word");
        let mut map = CanonicalMap::default();
        for (key, value) in [("abc", 3u64), ("aa", 2), ("c", 9), ("b", 1)] {
            assert_eq!(map.insert(word(key), value), Ok(None));
        }
        assert_eq!(map.insert(word("c"), 4), Ok(Some(9)));
        *map.get_mut("b").expect("held") += 10;
        assert_eq!(map.get_mut("zz"), None);
        for (key, value) in map.iter_mut() {
            if key.as_str() == "aa" {
                *value += 20;
            }
        }
        let held = |map: &CanonicalMap<RuledText<Word>, u64>| -> Vec<(alloc::string::String, u64)> {
            map.iter()
                .map(|(key, value)| (key.to_string(), *value))
                .collect()
        };
        assert_eq!(
            held(&map),
            [("b", 11), ("c", 4), ("aa", 22), ("abc", 3)]
                .map(|(key, value)| (key.to_string(), value))
        );
        assert_eq!(map.remove("c"), Some(4));
        assert_eq!(map.remove("c"), None);
        map.retain(|key, value| {
            *value += 1;
            key.as_str() != "abc"
        });
        let built = CanonicalMap::from_unordered(Vec::from([entry("aa", 23), entry("b", 12)]))
            .expect("distinct keys");
        assert_eq!(map, built);
        assert!(CanonicalMap::from_entries(map.into_entries()).is_ok());

        let repeated = Vec::from([entry("b", 1), entry("aa", 2), entry("b", 3)]);
        assert!(CanonicalMap::from_unordered(repeated).is_err());
    }

    /// A map's copy is the same map in storage of its own: changing one
    /// leaves the other.
    #[test]
    fn a_copy_is_the_same_map_in_its_own_storage() {
        use crate::TryClone;
        let map = CanonicalMap::from_entries(Vec::from([entry("b", 1), entry("aa", 2)]))
            .expect("ordered by encoding");
        let mut copy = map.try_clone().expect("storage");
        assert_eq!(copy, map);
        assert_ne!(
            copy.entries()[0].key.as_str().as_ptr(),
            map.entries()[0].key.as_str().as_ptr()
        );
        *copy.get_mut("aa").expect("held") = 9;
        assert_eq!((map.get("aa"), copy.get("aa")), (Some(&2), Some(&9)));
    }

    /// A map over borrowed bytes is encoded as the map of its owned form is,
    /// whatever order its entries came in.
    #[test]
    fn a_map_of_borrowed_bytes_encodes_as_its_owned_form() {
        use crate::ByteString;
        use crate::bounded::encoding::ByteSlice;
        let mut borrowed = CanonicalMap::default();
        let mut owned = CanonicalMap::default();
        for (key, value) in [(&b"aa"[..], &b"1"[..]), (b"b", b"")] {
            assert!(matches!(
                borrowed.insert(ByteSlice(key), ByteSlice(value)),
                Ok(None)
            ));
            assert_eq!(
                owned.insert(ByteString::from(key), ByteString::from(value)),
                Ok(None)
            );
        }
        // {h'62': h'', h'6161': h'31'}
        let wire = [0xa2, 0x41, b'b', 0x40, 0x42, b'a', b'a', 0x41, b'1'];
        let mut limits = Limits::unlimited();
        let encoded = crate::bounded::encode(&borrowed, &mut limits).expect("encodes");
        assert_eq!(encoded.as_ref(), wire);
        let encoded = crate::bounded::encode(&owned, &mut limits).expect("encodes");
        assert_eq!(encoded.as_ref(), wire);
        // A key given again replaces its value; it is not held twice.
        assert!(matches!(
            borrowed.insert(ByteSlice(b"aa"), ByteSlice(b"2")),
            Ok(Some(ByteSlice(b"1")))
        ));
        assert_eq!(borrowed.len(), 2);
    }

    /// Reserved room is used by the entries inserted into it, and a refused
    /// reservation changes nothing.
    #[test]
    fn a_reserved_entry_needs_no_further_storage() {
        let mut map = CanonicalMap::from_entries(Vec::from([entry("b", 1)])).expect("ordered");
        map.try_reserve(2).expect("two entries");
        let room = map.capacity();
        for key in ["aa", "a"] {
            let key = RuledText::new(key).expect("a word");
            assert_eq!(map.insert(key, 0), Ok(None));
        }
        assert_eq!(map.capacity(), room);
        assert!(map.try_reserve(usize::MAX).is_err());
        assert_eq!(map.len(), 3);
    }
}
