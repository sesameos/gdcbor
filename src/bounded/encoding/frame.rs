//! The traversal's open sources and open maps: plain data, so each arena of
//! them is discarded in one admitted unit (`Storage::reclaim_copy_step`).
use super::Schema;
use crate::bounded::BoundedError;
use crate::bounded::decode::storage::Element;

/// One open source of a preparation.
#[derive(Clone, Copy)]
pub(super) struct Frame<'a> {
    pub(super) source: &'a dyn Schema,
    /// The source's next instruction index: advanced by every fetch, an
    /// instruction answered or a cursor transition made, so a frame's
    /// progress is one count whichever the map draws its entries from.
    pub(super) next: usize,
    /// The open map this frame began, by index in the open-map arena.
    pub(super) map: Option<usize>,
    /// Entries come from the top of the cursor arena, not from `source`.
    pub(super) cursor: bool,
    /// The top cursor is not yet started: its first transition starts it.
    pub(super) fresh: bool,
    /// The node moves of the top cursor's next transition admitted so far,
    /// in units of at most `units::UNIT_VALUES`: the transition is made once
    /// all are admitted, and the count is kept across refusals.
    pub(super) moved: u64,
}

impl Element for Frame<'_> {}

impl<'a> Frame<'a> {
    /// A frame of `source`, at its first instruction, drawing from nothing.
    pub(super) const fn new(source: &'a dyn Schema) -> Self {
        Self {
            source,
            next: 0,
            map: None,
            cursor: false,
            fresh: false,
            moved: 0,
        }
    }
}

/// Where an unordered map's current entry is.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum EntryPhase {
    /// Drawing the next entry.
    Scan,
    /// Its key is prepared; its value, held beside the phase, is next.
    Key,
    /// Its value is prepared.
    Value,
    /// Every entry drawn: the map is ordered and completed.
    Order,
}

/// What an open map counts.
#[derive(Clone, Copy)]
pub(super) enum MapState<'a> {
    /// A field map: its present fields.
    Schema { fields: u64 },
    /// An unordered map: its entries, from `start` in the entry arena.
    Dynamic {
        start: usize,
        phase: EntryPhase,
        /// The value of the entry whose key is prepared, while `phase` is
        /// `Key`.
        value: Option<&'a dyn Schema>,
        /// Entries drawn from a cursor that yields them in canonical order
        /// ([`super::Entries::ordered`]): checked, never sorted.
        canonical: bool,
    },
}

/// How a map's head is written: at once, carrying the count its source
/// stated, or into a gap once `End` knows the count.
#[derive(Clone, Copy)]
pub(super) enum MapHead {
    Counted(u64),
    /// The gap, by index.
    Gap(usize),
}

/// An open map: one element of the open-map arena, which relocates an
/// element in one admitted unit, so it fits a quantum (`Storage`).
#[derive(Clone, Copy)]
pub(super) struct MapFrame<'a> {
    pub(super) head: MapHead,
    /// The first gap of the map's own payload, by index. While the source
    /// is measured, no gap is held: an unordered map's key bytes so far,
    /// each key's extent added as its end is marked (`dynamic_step`).
    pub(super) gaps_start: usize,
    /// The first byte of the map's payload, after its head or its gap; while
    /// measured, the measured extent where its payload begins, its head
    /// counted at its end.
    pub(super) data_start: usize,
    pub(super) state: MapState<'a>,
}

impl Element for MapFrame<'_> {}

impl<'a> MapFrame<'a> {
    /// The one construction of an open map: `unordered` or a field map,
    /// its unordered entries from `entries` in the entry arena.
    pub(super) const fn open(
        head: MapHead,
        gaps_start: usize,
        data_start: usize,
        unordered: bool,
        entries: usize,
    ) -> Self {
        Self {
            head,
            gaps_start,
            data_start,
            state: if unordered {
                MapState::Dynamic {
                    start: entries,
                    phase: EntryPhase::Scan,
                    value: None,
                    canonical: false,
                }
            } else {
                MapState::Schema { fields: 0 }
            },
        }
    }

    /// Whether this map, open with `entries` entries in the entry arena, is
    /// an unordered map whose head declared its count and whose source has
    /// yielded that many, the last compacted: no further entry can be in a
    /// collection of that count, so the map ends without its source
    /// scanning past its last entry, as an iterator over a table stops at
    /// its item count. A source yielding fewer before its end is refused at
    /// the end ([`check_count`]); a counted source states its count
    /// truthfully (its `Schema` contract), so none yields more. The
    /// measurement and the plan pass share this one rule, as they share the
    /// traversal.
    pub(super) fn counted_complete(&self, entries: usize) -> bool {
        match (self.head, &self.state) {
            (
                MapHead::Counted(declared),
                MapState::Dynamic {
                    start,
                    phase: EntryPhase::Scan,
                    ..
                },
            ) => {
                entries
                    .checked_sub(*start)
                    .and_then(|yielded| u64::try_from(yielded).ok())
                    == Some(declared)
            }
            _ => false,
        }
    }

    /// Whether entries are drawn into this map: an unordered map scanning.
    pub(super) fn scanning(&self) -> bool {
        matches!(
            self.state,
            MapState::Dynamic {
                phase: EntryPhase::Scan,
                ..
            }
        )
    }
}

/// A counted head's `declared` count against the `actual` count visited:
/// any other number is a source answering outside its contract.
pub(super) fn check_count<R>(declared: u64, actual: u64) -> Result<(), BoundedError<R>> {
    if declared != actual {
        return Err(BoundedError::PlanMismatch);
    }
    Ok(())
}
