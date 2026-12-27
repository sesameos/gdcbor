//! A preparation's observation and its cleanup class: plain data, read
//! without allocating or advancing the preparation.
//!
//! Both derive a total order: positions and classes are the keys the
//! lifecycle harness deduplicates states by, and the order is that key's,
//! field by field, with no other meaning.
use super::DynamicPosition;
use crate::bounded::decode::storage::ElementCleanup::{Discarded, Dropped, Erased};
use crate::bounded::decode::storage::{HeldClass, HeldPosition};
use crate::bounded::text_cursor;

/// How far a preparation has ended: what its next step does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum End {
    /// Preparing.
    Running,
    /// Its plan completed, moved out or kept in place: later steps report
    /// `Finished`.
    Published,
    /// A terminal error or a cancellation: its cleanup is owed, a step a
    /// unit of it ([`super::Preparation::reclaim_step`]).
    Failed,
    /// Its cleanup reported `Done`: it holds nothing, and later steps report
    /// `Finished`.
    Reclaimed,
}

/// What a preparation holds ([`super::Preparation::position`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[non_exhaustive]
pub struct Position {
    /// The traversal and output arenas in their authoritative growth states,
    /// each as the preparation's cleanup, which steps an arena only while it
    /// is unreleased, reads it ([`HeldPosition`]). Counts alone do not
    /// distinguish a retained growth admission from an allocated staging
    /// block or a relocated arena.
    pub frames: HeldPosition,
    pub bytes: HeldPosition,
    pub gaps: HeldPosition,
    pub maps: HeldPosition,
    pub cursor_storage: HeldPosition,
    /// Two custody parts per open cursor: acquisition, then credit.
    pub window_storage: HeldPosition,
    pub end: End,
    pub child: bool,
    pub inspect: Option<u64>,
    pub omitted: usize,
    /// The most bytes the plan's arena grows to; `usize::MAX` while the
    /// source is measured.
    pub plan_cap: usize,
    /// Presence distinguishes a held empty output from no output.
    pub normalized_output: Option<usize>,
    pub text_initialized: usize,
    pub text_initialization_steps: usize,
    /// Traversal selected normalization rather than the quick-check path.
    pub normalizing: bool,
    pub depth: usize,
    pub instruction: usize,
    pub prepared_bytes: usize,
    pub pending_bytes: usize,
    pub relocated_frames: usize,
    pub relocated_bytes: usize,
    pub relocated_gaps: usize,
    pub normalized_bytes_copied: usize,
    /// The bytes of the current text its quick check has read, while it
    /// reads.
    pub quick_checked: Option<usize>,
    pub normalization: Option<text_cursor::Position>,
    /// The node moves admitted toward the top entry cursor's next
    /// transition, kept across refusals.
    pub cursor_moves: u64,
    /// Retained entry cursors, including a cursor waiting for its first step.
    pub cursors: usize,
    pub dynamic: DynamicPosition,
    /// The bytes of the current text the measurement has scanned, while it
    /// scans.
    pub measured_text: Option<usize>,
    /// The plan pass's steps still allowed by the measured shape's bound;
    /// `None` while the source is measured.
    pub remaining_steps: Option<u64>,
    /// The current bignum's digits read in its pass, and whether its bytes
    /// are being emitted.
    pub bignum: Option<(usize, bool)>,
}

/// What a preparation's cleanup admits from a position.
///
/// Part by part in the order it releases them
/// ([`super::Preparation::reclaim_step`]): its text continuation's while
/// one is present and unfinished ([`text_cursor::TextClass`]); a copied
/// normalized text's bytes still to erase, its release admitting nothing
/// more, its request having paid for it; then each
/// arena as a holder that steps it only while it is unreleased
/// ([`HeldClass`]): frames, open maps, gaps and entry cursors,
/// of plain data, the plan bytes, payload, the cursors' bucket windows,
/// whose obligations drop, and
/// the dynamic map engine's descriptors, merge scratch and permutation
/// bitmap, of plain data; then its completion, admitted alike from every
/// position. The windows' obligations
/// are settled at cleanup's entry, admitting nothing, and change no
/// admission. No other counter is read by cleanup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[non_exhaustive]
pub struct PreparationClass {
    pub text: Option<text_cursor::TextClass>,
    pub normalized: Option<usize>,
    pub frames: Option<HeldClass>,
    pub maps: Option<HeldClass>,
    pub bytes: Option<HeldClass>,
    pub gaps: Option<HeldClass>,
    pub cursors: Option<HeldClass>,
    pub windows: Option<HeldClass>,
    pub entries: Option<HeldClass>,
    pub merge: Option<HeldClass>,
    pub bitmap: Option<HeldClass>,
}

impl Position {
    /// This position's cleanup class ([`PreparationClass`]). Two positions
    /// of one class take each cleanup unit alike and land again in one
    /// class.
    pub fn class(&self) -> PreparationClass {
        PreparationClass {
            text: self
                .normalization
                .filter(|text| text.phase != text_cursor::Phase::Finished)
                .map(|text| text.class()),
            normalized: self.normalized_output,
            frames: self.frames.class(Discarded),
            maps: self.maps.class(Discarded),
            bytes: self.bytes.class(Erased),
            gaps: self.gaps.class(Discarded),
            cursors: self.cursor_storage.class(Discarded),
            windows: self.window_storage.class(Dropped),
            entries: self.dynamic.entry_storage.class(Discarded),
            merge: self.dynamic.merge_storage.class(Discarded),
            bitmap: self.dynamic.bitmap_storage.class(Discarded),
        }
    }

    /// Whether the preparation's work has ended: published, failed or
    /// reclaimed.
    pub fn finished(&self) -> bool {
        self.end != End::Running
    }
}
