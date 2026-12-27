//! The admission units a preparation charges and its bounds count: the one
//! contract between the engine (`preparation`) and its bound
//! (`bounds::terms`), each unit defined once, at the place it charges.
use crate::bounded::decode::construction::stable::QUANTUM;
use crate::bounded::{Capped, MAX_HEAD_LEN, Rate, TURN, Unit};

places! {
    /// The places a [`super::Preparation`] charges, one term of
    /// [`super::prepare_bound`] each, and its cleanup
    /// ([`super::Preparation::reclaim_step`]), which the owned preparation's
    /// bound counts ([`super::owned_prepare_bound`]).
    pub(crate) enum PreparationPlace {
        Instructions,
        Pushes,
        Frames,
        Gaps,
        OpenMaps,
        Cursors,
        EntryArena,
        PlanBytes,
        Appends,
        Texts,
        Compaction,
        Merging,
        Comparisons,
        Scratch,
        Check,
        Permutation,
        Visited,
        /// Hash tables' buckets, enumerated by the bucket cursor.
        Buckets,
        /// Bignum magnitudes' digits, scanned and emitted.
        Digits,
        Completion,
        Cleanup,
    }
}

places! {
    /// The places a shape's walk ([`super::Shape::of`]) charges.
    pub(crate) enum ShapePlace {
        /// The planning bound priced from declared families
        /// ([`super::discovery_bound`]).
        Planning,
    }
}

/// Inspecting one instruction of a source that began no unordered map: one
/// value and at most a head's bytes.
pub(super) const INDEXED: Unit<PreparationPlace> =
    Unit::new(PreparationPlace::Instructions, 1, MAX_HEAD_LEN as u64);

/// One entry cursor transition, or the end of a counted map reached without
/// one: one value. A transition inspects no bucket control; a hash table's
/// controls are admitted by its bucket cursor (`buckets::BucketCursor`).
pub(super) const CURSOR: Unit<PreparationPlace> = Unit::new(PreparationPlace::Instructions, 1, 0);

/// The node moves an entry cursor states for its transition, one value
/// each, admitted before it in units of at most [`UNIT_VALUES`].
pub(super) const MOVED: Rate<PreparationPlace> = Rate::new(PreparationPlace::Instructions, 1, 0);

/// The values a source examines for its next instruction
/// ([`super::Instruction::Inspect`]), admitted in units of at most
/// [`UNIT_VALUES`].
pub(super) const INSPECTED: Rate<PreparationPlace> =
    Rate::new(PreparationPlace::Instructions, 1, 0);

/// The most values one unit of node moves or of inspections admits: a
/// turn's quantum ([`TURN`]), so a count of any size is admitted in units a
/// turn can hold, never in one it cannot.
pub(super) const UNIT_VALUES: u64 = TURN.values;

/// The bucket controls one window of a hash table's enumeration admits
/// (`buckets::BucketEnumeration`): a quantum, the last window of a table
/// shorter. Windows are index-aligned.
pub const BUCKET_WINDOW: usize = QUANTUM;

/// Pushing one frame.
pub(super) const PUSH: Unit<PreparationPlace> = Unit::new(PreparationPlace::Pushes, 1, 0);

/// Appending one part of an item to the plan's bytes: one value and at most
/// a quantum of bytes.
pub(super) const APPEND: Capped<PreparationPlace> =
    Capped::new(PreparationPlace::Appends, 1, QUANTUM as u64);

/// One window of a text's scan, its quick check's or its measurement's: one
/// value and at most a quantum of its bytes (`text_scan::ScalarWindow`).
pub(super) const TEXT_WINDOW: Capped<PreparationPlace> =
    Capped::new(PreparationPlace::Texts, 1, QUANTUM as u64);

/// The fewest bytes a text window other than a text's last reads: a quantum
/// less all but one byte of the widest scalar, which the window ends before
/// rather than splitting.
pub(super) const WINDOW_LEAST: u64 = (QUANTUM - (char::MAX.len_utf8() - 1)) as u64;

/// Completing the preparation.
pub(super) const DONE: Unit<PreparationPlace> = Unit::new(PreparationPlace::Completion, 1, 0);

/// Completing the preparation's cleanup: its staged quantum, which a
/// cancelled bignum leaves payload in, erased.
pub(super) const CLEANUP_ERASED: Unit<PreparationPlace> =
    Unit::new(PreparationPlace::Cleanup, 1, QUANTUM as u64);

/// Completing a retired plan's cleanup
/// ([`super::RetiringPrepared::reclaim_step`]).
pub(super) const CLEANUP_DONE: Unit<PreparationPlace> = Unit::new(PreparationPlace::Cleanup, 1, 0);

/// An owned preparation's record entering its cleanup, or released before
/// its initialization completed: the record's own unit, charged at the
/// preparation's cleanup place, whose term counts it
/// (`bounds::terms`, `PLAN_TRANSITION`).
pub(super) const PLAN_TRANSITION: Unit<PreparationPlace> =
    Unit::new(PreparationPlace::Cleanup, 1, 0);

/// Pricing a discovery from its declared families
/// ([`super::discovery_bound`]): one value per family.
pub(super) const PLANNED: Rate<ShapePlace> = Rate::new(ShapePlace::Planning, 1, 0);
