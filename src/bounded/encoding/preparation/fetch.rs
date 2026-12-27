//! The cursor arena: a cursor's publication and closing, and the next
//! instruction of the top frame, answered by its source at its index or
//! made by a transition of the cursor its map draws from, an entry cursor's
//! or a hash table's bucket cursor's. The one module that pushes the cursor
//! arena's entries and the one that steps them: an entry cursor's slot is
//! read only through the source it shares a variant with ([`CursorEntry`]).
use super::CursorEntry;
#[cfg(any(feature = "hashbrown", feature = "custom-std-collections"))]
use crate::bounded::at;
use crate::bounded::boundary::{Bound, Predicate};
use crate::bounded::decode::construction::stable::OwnerState;
use crate::bounded::decode::storage::Spare;
#[cfg(any(feature = "hashbrown", feature = "custom-std-collections"))]
use crate::bounded::encoding::buckets::{BucketCursor, BucketStep, Buckets};
use crate::bounded::encoding::frame::Frame;
use crate::bounded::encoding::schema::{Entries, EntryStep, Instruction};
use crate::bounded::encoding::shape::Measurement;
#[cfg(any(feature = "hashbrown", feature = "custom-std-collections"))]
use crate::bounded::encoding::units::PreparationPlace;
use crate::bounded::encoding::units::{CURSOR, INDEXED, MOVED, UNIT_VALUES};
use crate::bounded::encoding::window::{WindowPart, close_window, invalidate_windows, window_pair};
use crate::bounded::{Allocator, BoundedError, BoundedResult, Forfeit, Origin, Performer, mul};

/// Publish a cursor whole: its empty window pair, then the cursor itself,
/// `windows` holding two parts per cursor already and room for two more.
/// The pair is appended whole or not at all, then the cursor by an
/// infallible push: no fallible step between the structural writes. A pair
/// that does not fit is malformed custody, refused with `owner`'s session
/// invalidated and nothing written.
pub(super) fn open_cursor<'a, P, O: Origin, R>(
    windows: Spare<'_, WindowPart<O>, P>,
    cursors: Spare<'_, CursorEntry<'a>, P>,
    cursor: CursorEntry<'a>,
    owner: &OwnerState,
) -> Result<(), BoundedError<R>> {
    let () = WindowPart::<O>::FITS;
    if windows.push_pair(WindowPart::EMPTY).is_err() {
        invalidate_windows(owner);
        return Err(BoundedError::PlanMismatch);
    }
    cursors.push(cursor);
    Ok(())
}

/// Close the top cursor's window under `rule`, then pop its pair and the
/// cursor, and stop `frame` drawing from it: the one closing of a cursor,
/// whether its entries ended, its table completed or its map's count was
/// reached. A window already closed, or an entry cursor's empty one,
/// settles nothing. A malformed pair is refused with `owner`'s session
/// invalidated.
fn close_cursor<P, O: Origin, R>(
    windows: &mut Spare<'_, WindowPart<O>, P>,
    cursors: &mut Spare<'_, CursorEntry<'_>, P>,
    frame: &mut Frame<'_>,
    owner: &OwnerState,
    rule: Forfeit,
    by: Performer,
) -> Result<(), BoundedError<R>> {
    let top = cursors
        .len()
        .checked_sub(1)
        .ok_or(BoundedError::PlanMismatch)?;
    let (acquisition, credit) =
        window_pair(windows.as_mut_slice(), top).inspect_err(|_| invalidate_windows(owner))?;
    close_window(acquisition, credit, Some(rule), by);
    windows.pop();
    windows.pop();
    cursors.pop();
    frame.cursor = false;
    Ok(())
}

/// What fetching reached.
pub(super) enum Fetched<'a> {
    /// A unit of node moves admitted toward the top cursor's transition: no
    /// transition yet, the frame unadvanced.
    Moved,
    /// A cursor transition that yielded no entry: the frame advanced.
    Transition,
    /// The next instruction: the frame advanced.
    Instruction(Instruction<'a>),
}

/// Fetch the top frame's next instruction, `complete` when its counted map
/// has yielded every entry it declared (`MapFrame::counted_complete`):
/// then the map ends with no transition made. `windows` and `cursors` are
/// the reserved window and cursor arenas, `owner` the preparation's window
/// owner, made at its first window's admission.
pub(super) fn fetch<'a, P, O, A>(
    frame: &mut Frame<'a>,
    complete: bool,
    windows: &mut Spare<'_, WindowPart<O>, P>,
    cursors: &mut Spare<'_, CursorEntry<'a>, P>,
    owner: &mut OwnerState,
    measurement: Option<&mut Measurement>,
    a: &mut A,
) -> BoundedResult<Fetched<'a>, A>
where
    O: Origin,
    A: Allocator<Permit = P, Origin = O>,
{
    if complete {
        // The end, admitted as a transition of the map: no cursor
        // transition is made, so no node move and no bucket inspected. A
        // cursor ends with its map's count reached: its window's unspent
        // credit is forfeited, then its acquisition ended, before it goes.
        CURSOR.admit(a)?;
        if frame.cursor {
            close_cursor(
                windows,
                cursors,
                frame,
                owner,
                Forfeit::EnumerationComplete,
                a.performer(),
            )?;
        }
        return Ok(Fetched::Instruction(Instruction::End));
    }
    if !frame.cursor {
        INDEXED.admit(a)?;
        return Ok(Fetched::Instruction(frame.source.instruction(frame.next)));
    }
    let top = cursors
        .len()
        .checked_sub(1)
        .ok_or(BoundedError::PlanMismatch)?;
    let (acquisition, credit) =
        window_pair(windows.as_mut_slice(), top).inspect_err(|_| invalidate_windows(owner))?;
    let cursor = cursors
        .as_mut_slice()
        .last_mut()
        .ok_or(BoundedError::PlanMismatch)?;
    let step = match cursor {
        CursorEntry::Entries { source, slot } => {
            let entries: &'a dyn Entries = *source;
            // An entry cursor holds no window.
            if acquisition.is_some() || credit.is_some() {
                invalidate_windows(owner);
                return Err(BoundedError::PlanMismatch);
            }
            // One admitted cursor transition per instruction. The node moves
            // the cursor states for the transition, twice over for the one
            // that starts it, are admitted before it in units of at most
            // `UNIT_VALUES`, so no unit is wider than a turn whatever the
            // tree's height.
            let moves = if frame.fresh {
                mul(entries.moves(), 2)?
            } else {
                entries.moves()
            };
            if frame.moved < moves {
                let count =
                    Bound::new(Predicate::Quantum, UNIT_VALUES).clamp(a, moves - frame.moved);
                MOVED.admit(a, count)?;
                if let Some(measurement) = measurement {
                    measurement.moved(count)?;
                }
                frame.moved += count;
                return Ok(Fetched::Moved);
            }
            CURSOR.admit(a)?;
            frame.moved = 0;
            if frame.fresh {
                entries.start(slot);
                frame.fresh = false;
            }
            // SAFETY: the slot was started by this source: the two are one
            // variant, written together once when the cursor was published
            // (`open_cursor`, `fresh` set), and the cursor's first transition
            // starts the slot above before any `next`.
            match unsafe { entries.next(slot) } {
                EntryStep::Progress => None,
                EntryStep::Entry(key, value) => Some(Instruction::Entry(key, value)),
                EntryStep::End => Some(Instruction::End),
            }
        }
        // A hash table's bucket cursor: the engine's one bucket traversal,
        // which admits its own call and window.
        #[cfg(any(feature = "hashbrown", feature = "custom-std-collections"))]
        CursorEntry::Buckets { table, position } => {
            let table: &'a dyn Buckets = *table;
            // The preparation's owner, made once by its first window's
            // admission and never replaced.
            let made = owner.get_or_make(a)?;
            let mut traversal = BucketCursor::new(position, acquisition, credit);
            match at(PreparationPlace::Buckets, || traversal.step(table, made, a))? {
                BucketStep::Vacant { .. } => None,
                BucketStep::Entry { key, value, .. } => {
                    if let Some(measurement) = measurement {
                        measurement.bucket_entry()?;
                    }
                    Some(Instruction::Entry(key, value))
                }
                // Completion closed the window: its pair is empty.
                BucketStep::Complete => Some(Instruction::End),
                BucketStep::Finished => return Err(BoundedError::PlanMismatch),
            }
        }
    };
    Ok(match step {
        None => Fetched::Transition,
        Some(Instruction::End) => {
            // The cursor's entries ended: its empty or closed window and the
            // cursor go together.
            close_cursor(
                windows,
                cursors,
                frame,
                owner,
                Forfeit::EnumerationComplete,
                a.performer(),
            )?;
            Fetched::Instruction(Instruction::End)
        }
        Some(instruction) => Fetched::Instruction(instruction),
    })
}
