//! Window custody: each open cursor's bucket window, its acquisition and
//! its credit, stored as two adjacent parts of the window arena beside the
//! cursor arena, and every reading, closing and validation of them.
//!
//! The two parts are separate elements, not one, because each must fit one
//! relocation unit of its arena and the capabilities together need not; so
//! adjacency is the window arena's invariant, which [`windows_valid`]
//! checks whole and [`window_pair`] checks for the one pair it borrows.
use crate::bounded::decode::construction::stable::OwnerState;
use crate::bounded::decode::storage::{Element, Storage};
use crate::bounded::{
    Acquisition, BoundedError, CustodySink, Forfeit, Hold, Invalidation, Origin, Performer,
    Retained, TURN, WriteWork,
};
use core::mem::size_of;

/// Distinct authorities of one window, stored as adjacent arena elements:
/// cursor `i` owns parts `2 * i` (acquisition) and `2 * i + 1` (credit).
pub(super) enum WindowPart<O: Origin> {
    Acquisition(Option<Acquisition<O>>),
    Credit(Option<Retained<O>>),
}

impl<O: Origin> Element for WindowPart<O> {}

impl<O: Origin> WindowPart<O> {
    /// The one check that a part of this origin fits one storage relocation
    /// unit, evaluated for every origin a window pair is published under
    /// (the preparation's cursor publication).
    pub(super) const FITS: () = assert!(
        size_of::<Self>() <= TURN.bytes as usize,
        "a window part must fit one storage relocation unit"
    );

    /// An empty window: the pair a cursor is published with.
    pub(super) const EMPTY: [Self; 2] = [Self::Acquisition(None), Self::Credit(None)];
}

/// The window arena's cap: the largest even count, so pairwise insertion
/// always leaves two free parts whenever it leaves any (growth starts at
/// four and doubles, clamped to this cap).
pub(super) const WINDOW_PARTS_CAP: usize = usize::MAX & !1;

/// Whether the window arena holds exactly two parts per cursor, and, while
/// settled, each acquisition directly before its credit, the credit held
/// for that acquisition. Relocation's unordered traversal validates counts,
/// not adjacency.
pub(super) fn windows_valid<P, O: Origin>(
    windows: &Storage<WindowPart<O>, P, O>,
    cursors: usize,
) -> bool {
    let settled = windows.settled().is_some();
    let (mut acquisitions, mut credits) = (0usize, 0usize);
    let mut expected_acquisition = true;
    let mut identity = None;
    let mut valid = true;
    windows.for_each(|part| match part {
        WindowPart::Acquisition(acquisition) => {
            acquisitions += 1;
            if settled {
                valid &= expected_acquisition;
                expected_acquisition = false;
                identity = acquisition.as_ref().map(Acquisition::id);
            }
        }
        WindowPart::Credit(credit) => {
            credits += 1;
            if settled {
                valid &= !expected_acquisition;
                expected_acquisition = true;
                if let Some(credit) = credit {
                    valid &= identity == Some(credit.acquisition());
                }
            }
        }
    });
    valid && acquisitions == cursors && credits == cursors
}

/// Whether the window arena still holds any capability. Exactly the states
/// in which terminal closure has custody to protect; once closed, every
/// part is empty, and cleanup's later units change the counts that
/// [`windows_valid`] relates, legitimately: those states hold nothing.
pub(super) fn windows_hold_capability<P, O: Origin>(
    windows: &Storage<WindowPart<O>, P, O>,
) -> bool {
    let mut held = false;
    windows.for_each(|part| {
        held |= match part {
            WindowPart::Acquisition(acquisition) => acquisition.is_some(),
            WindowPart::Credit(credit) => credit.is_some(),
        };
    });
    held
}

/// Invalidate the session of `owner`, if made, for malformed window custody.
pub(super) fn invalidate_windows(owner: &OwnerState) {
    if let Some(owner) = owner.get() {
        owner.invalidate_with(Invalidation::MalformedWindow);
    }
}

/// Close every window, malformed custody first invalidating `owner`'s
/// session: the one terminal closure, cleanup entry's and destruction's.
/// Malformation is judged only while a capability is held
/// ([`windows_hold_capability`]). Every credit is forfeited under `rule`
/// before any acquisition ends, so each window's settlement precedes its
/// end whatever order the arena visits its parts in. Admits nothing; a
/// window already closed is none in both parts, so nothing settles twice.
pub(super) fn close_windows<P, O: Origin>(
    windows: &mut Storage<WindowPart<O>, P, O>,
    cursors: usize,
    owner: &OwnerState,
    by: Performer,
    rule: Forfeit,
) {
    if windows_hold_capability(windows) && !windows_valid(windows, cursors) {
        invalidate_windows(owner);
    }
    windows.for_each_mut(|part| {
        if let WindowPart::Credit(credit) = part {
            settle_credit(credit, Some(rule), by);
        }
    });
    windows.for_each_mut(|part| {
        if let WindowPart::Acquisition(acquisition) = part {
            end_acquisition(acquisition, by);
        }
    });
}

/// One cursor's window, borrowed apart from its arena, in storage order:
/// the acquisition part, then the credit part.
pub(crate) type WindowParts<'p, O> = (&'p mut Option<Acquisition<O>>, &'p mut Option<Retained<O>>);

/// The window of cursor `cursor` in `parts`, the arena's settled elements,
/// split into disjoint borrows. Overflow of the index is refused
/// `Overflow`; a missing part, a part of the wrong kind, or credit held for
/// another acquisition than the pair's is refused `PlanMismatch`.
pub(super) fn window_pair<'p, O: Origin, R>(
    parts: &'p mut [WindowPart<O>],
    cursor: usize,
) -> Result<WindowParts<'p, O>, BoundedError<R>> {
    let start = cursor.checked_mul(2).ok_or(BoundedError::Overflow)?;
    let end = start.checked_add(2).ok_or(BoundedError::Overflow)?;
    let pair = parts
        .get_mut(start..end)
        .ok_or(BoundedError::PlanMismatch)?;
    let (first, second) = pair.split_at_mut(1);
    let (WindowPart::Acquisition(acquisition), WindowPart::Credit(credit)) =
        (&mut first[0], &mut second[0])
    else {
        return Err(BoundedError::PlanMismatch);
    };
    if let Some(credit) = credit.as_ref()
        && acquisition.as_ref().map(Acquisition::id) != Some(credit.acquisition())
    {
        return Err(BoundedError::PlanMismatch);
    }
    Ok((acquisition, credit))
}

/// Close a window: its credit, if any, settled whole (spent for `rule`
/// none, or forfeited under `rule`) into the family that admitted it, then
/// its acquisition, if any, ended, once, `by` the performer; both slots
/// left empty. The one closing of a window, a bucket cursor's
/// (`buckets::BucketCursor`) and a preparation's (its cursor's closing,
/// `preparation::fetch`): settlement always before the end.
pub(crate) fn close_window<O: Origin>(
    acquisition: &mut Option<Acquisition<O>>,
    credit: &mut Option<Retained<O>>,
    rule: Option<Forfeit>,
    by: Performer,
) {
    settle_credit(credit, rule, by);
    end_acquisition(acquisition, by);
}

fn settle_credit<O: Origin>(
    credit: &mut Option<Retained<O>>,
    rule: Option<Forfeit>,
    by: Performer,
) {
    if let Some(credit) = credit.take() {
        match rule {
            None => credit.spend(None, by),
            Some(rule) => credit.forfeit(rule, None, by),
        }
    }
}

fn end_acquisition<O: Origin>(acquisition: &mut Option<Acquisition<O>>, by: Performer) {
    if let Some(acquisition) = acquisition.take() {
        acquisition.end(by);
    }
}

/// A window's credit as a custody observation, visited once when it holds
/// anything: the one reading of a window's custody, a bucket cursor's and a
/// preparation's window arena's alike. A window spent to nothing is taken
/// at once, so a held one is nonzero. Allocation-free.
pub(crate) fn window_obligation<O: Origin>(
    credit: &Option<Retained<O>>,
    visit: &mut dyn FnMut(Hold),
) {
    if let Some(credit) = credit
        && credit.remaining() != WriteWork::default()
    {
        visit(credit.observation());
    }
}

/// Every open window's custody, reported into the group open in `sink`,
/// the preparation's own: each bound acquisition, then each obligation
/// ([`window_obligation`]).
pub(super) fn observe_windows<P, O: Origin>(
    windows: &Storage<WindowPart<O>, P, O>,
    sink: &mut dyn CustodySink<P>,
) {
    windows.for_each(|part| {
        if let WindowPart::Acquisition(Some(acquisition)) = part {
            sink.bound(acquisition.id());
        }
    });
    windows.for_each(|part| {
        if let WindowPart::Credit(credit) = part {
            window_obligation(credit, &mut |hold| sink.held(hold));
        }
    });
}
