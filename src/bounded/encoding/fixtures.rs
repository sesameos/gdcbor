//! The schema fixtures every encoding test shares, each defined once.
import_stdlib!();

use super::schema::{CursorSlot, Entries, EntryStep, Instruction, Schema};
use crate::bounded::{Argument, MajorType};

/// A field map with no present field: one header gap, one head byte.
pub(super) struct Empty;

impl Schema for Empty {
    fn instruction(&self, index: usize) -> Instruction<'_> {
        match index {
            0 => Instruction::Map,
            _ => Instruction::End,
        }
    }
}

/// An unordered map of its pairs, in the order given, one entry per
/// instruction.
pub(super) struct Pairs<K, V>(pub(super) Vec<(K, V)>);

impl<K: Schema, V: Schema> Schema for Pairs<K, V> {
    fn instruction(&self, index: usize) -> Instruction<'_> {
        match index {
            0 => Instruction::UnorderedMap,
            index => match self.0.get(index - 1) {
                Some((key, value)) => Instruction::Entry(key, value),
                None => Instruction::End,
            },
        }
    }
}

/// A field map whose field `i` holds its `i`th value: the encoding of an
/// unordered map of the same integer keys, its keys already in order.
pub(super) struct Fields(pub(super) Vec<u64>);

impl Schema for Fields {
    fn instruction(&self, index: usize) -> Instruction<'_> {
        match index {
            0 => Instruction::Map,
            index => match self.0.get(index - 1) {
                Some(value) => Instruction::Field((index - 1) as u64, Some(value)),
                None => Instruction::End,
            },
        }
    }
}

/// A field map with one field, `0`, holding its value.
pub(super) struct Wrap(pub(super) Box<dyn Schema>);

impl Schema for Wrap {
    fn instruction(&self, index: usize) -> Instruction<'_> {
        match index {
            0 => Instruction::Map,
            1 => Instruction::Field(0, Some(self.0.as_ref())),
            _ => Instruction::End,
        }
    }
}

/// An array of two values.
pub(super) struct Pair<A, B>(pub(super) A, pub(super) B);

impl<A: Schema, B: Schema> Schema for Pair<A, B> {
    fn instruction(&self, index: usize) -> Instruction<'_> {
        match index {
            0 => Instruction::Head(MajorType::Array, Argument::Shortest(2)),
            1 => Instruction::Child(&self.0),
            2 => Instruction::Child(&self.1),
            _ => Instruction::End,
        }
    }
}

/// A byte string of its bytes.
pub(super) struct Raw(pub(super) Vec<u8>);

impl Schema for Raw {
    fn instruction(&self, index: usize) -> Instruction<'_> {
        match index {
            0 => Instruction::Head(
                MajorType::ByteString,
                Argument::Shortest(self.0.len() as u64),
            ),
            1 => Instruction::Bytes(&self.0),
            _ => Instruction::End,
        }
    }
}

/// An integer whose source inspects as many values before its head.
pub(super) struct Inspected(pub(super) u64);

impl Schema for Inspected {
    fn instruction(&self, index: usize) -> Instruction<'_> {
        match index {
            0 => Instruction::Inspect(self.0),
            1 => Instruction::Head(MajorType::Unsigned, Argument::Shortest(self.0)),
            _ => Instruction::End,
        }
    }
}

/// An unordered map of its pairs drawn by an entry cursor, one entry per
/// transition, as an ordered tree's stepped cursor yields them.
pub(super) struct Stepped<V>(pub(super) Vec<(u64, V)>);

impl<V: Schema> Schema for Stepped<V> {
    fn instruction(&self, index: usize) -> Instruction<'_> {
        match index {
            0 => Instruction::UnorderedMap,
            1 => Instruction::Entries(self),
            _ => Instruction::End,
        }
    }
}

// SAFETY: cursor type: `start` stores a `usize` index that `next` reads
// back. self-reference: the cursor refers to nothing. transfer: never
// reachable from a `TransferableSchema`. moves: an index advanced by one,
// no node moves.
unsafe impl<V: Schema> Entries for Stepped<V> {
    fn start(&self, slot: &mut CursorSlot) {
        slot.put(0usize);
    }

    fn moves(&self) -> u64 {
        0
    }

    /// Keys in the order given, sorted by the engine.
    fn ordered(&self) -> bool {
        false
    }

    unsafe fn next<'a>(&'a self, slot: &mut CursorSlot) -> EntryStep<'a> {
        // SAFETY: `start` stored this cursor's index.
        let at = unsafe { slot.get::<usize>() };
        match self.0.get(*at) {
            Some((key, value)) => {
                *at += 1;
                EntryStep::Entry(key, value)
            }
            None => EntryStep::End,
        }
    }
}

/// The keys and values a [`Moving`] cursor yields.
static MOVING: [u64; 2] = [1, 2];

/// An unordered map of two entries drawn by a cursor that states its count
/// of node moves per transition, after an inspection of as many values.
pub(super) struct Moving(pub(super) u64);

impl Schema for Moving {
    fn instruction(&self, index: usize) -> Instruction<'_> {
        match index {
            0 => Instruction::Inspect(self.0),
            1 => Instruction::UnorderedMap,
            2 => Instruction::Entries(self),
            _ => Instruction::End,
        }
    }
}

// SAFETY: cursor type: `start` stores a `usize` index that `next` reads
// back. self-reference: the cursor refers to nothing. transfer: never
// reachable from a `TransferableSchema`. moves: stated, and checked by the
// walk's admission tests.
unsafe impl Entries for Moving {
    fn start(&self, slot: &mut CursorSlot) {
        slot.put(0usize);
    }

    fn moves(&self) -> u64 {
        self.0
    }

    fn ordered(&self) -> bool {
        false
    }

    unsafe fn next<'a>(&'a self, slot: &mut CursorSlot) -> EntryStep<'a> {
        // SAFETY: `start` stored this cursor's index.
        let at = unsafe { slot.get::<usize>() };
        match MOVING.get(*at) {
            Some(key) => {
                *at += 1;
                EntryStep::Entry(key, key)
            }
            None => EntryStep::End,
        }
    }
}

/// The map protocols no source may answer, one per variant: each the walk
/// and the preparation refuse alike ([`BoundedError::PlanMismatch`]).
///
/// [`BoundedError::PlanMismatch`]: crate::bounded::BoundedError::PlanMismatch
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum InvalidProtocol {
    /// A counted field map that ends before its count.
    CountedMapShort,
    /// A counted unordered map that ends before its count.
    CountedUnorderedShort,
    /// An entry offered to a counted field map.
    EntryInCountedMap,
    /// An entry offered to a field map.
    EntryInMap,
    /// A field outside any map.
    FieldWithoutMap,
    /// An entry outside any map.
    EntryWithoutMap,
    /// A map begun inside a map's own frame.
    MapInMap,
    /// A field offered to an unordered map.
    FieldInUnorderedMap,
    /// A cursor that ends before its counted map's count.
    CursorShort,
    /// A cursor offered to a field map.
    CursorInMap,
    /// A cursor offered outside any map.
    CursorWithoutMap,
    /// A cursor offered after an entry was drawn.
    CursorAfterEntry,
    /// A counted field map of none given a present field.
    FieldBeyondCount,
}

impl InvalidProtocol {
    /// Every invalid protocol.
    pub(super) const ALL: [Self; 13] = [
        Self::CountedMapShort,
        Self::CountedUnorderedShort,
        Self::EntryInCountedMap,
        Self::EntryInMap,
        Self::FieldWithoutMap,
        Self::EntryWithoutMap,
        Self::MapInMap,
        Self::FieldInUnorderedMap,
        Self::CursorShort,
        Self::CursorInMap,
        Self::CursorWithoutMap,
        Self::CursorAfterEntry,
        Self::FieldBeyondCount,
    ];
}

impl Schema for InvalidProtocol {
    fn instruction(&self, index: usize) -> Instruction<'_> {
        match (self, index) {
            (Self::CountedMapShort | Self::EntryInCountedMap, 0) => Instruction::CountedMap(1),
            (Self::CountedUnorderedShort | Self::CursorShort, 0) => {
                Instruction::CountedUnorderedMap(1)
            }
            (Self::EntryInMap | Self::MapInMap | Self::CursorInMap, 0) | (Self::MapInMap, 1) => {
                Instruction::Map
            }
            (Self::FieldInUnorderedMap | Self::CursorAfterEntry, 0) => Instruction::UnorderedMap,
            (Self::FieldWithoutMap, 0) | (Self::FieldInUnorderedMap, 1) => {
                Instruction::Field(0, None)
            }
            (Self::EntryWithoutMap, 0)
            | (Self::EntryInCountedMap | Self::EntryInMap | Self::CursorAfterEntry, 1) => {
                Instruction::Entry(&0u64, &0u64)
            }
            (Self::CursorShort | Self::CursorInMap | Self::CursorWithoutMap, 1)
            | (Self::CursorAfterEntry, 2) => Instruction::Entries(self),
            (Self::CursorWithoutMap, 0) => {
                Instruction::Head(MajorType::Array, Argument::Shortest(0))
            }
            (Self::FieldBeyondCount, 0) => Instruction::CountedMap(0),
            (Self::FieldBeyondCount, 1) => Instruction::Field(0, Some(&0u64)),
            _ => Instruction::End,
        }
    }
}

// SAFETY: cursor type: the cursor stores a `usize` and `next` reads nothing.
// self-reference: it owns nothing and refers to nothing. transfer: never
// reachable from a `TransferableSchema`. moves: none. Its early end is a
// protocol error, not memory misuse.
unsafe impl Entries for InvalidProtocol {
    fn start(&self, slot: &mut CursorSlot) {
        slot.put(0usize);
    }

    fn moves(&self) -> u64 {
        0
    }

    fn ordered(&self) -> bool {
        false
    }

    unsafe fn next<'a>(&'a self, _: &mut CursorSlot) -> EntryStep<'a> {
        EntryStep::End
    }
}

/// A root schema counting the instructions fetched from it.
pub(super) struct Fetches<'s> {
    pub(super) inner: &'s dyn Schema,
    pub(super) fetched: core::cell::Cell<usize>,
}

impl Schema for Fetches<'_> {
    fn instruction(&self, index: usize) -> Instruction<'_> {
        self.fetched.set(self.fetched.get() + 1);
        self.inner.instruction(index)
    }
}
