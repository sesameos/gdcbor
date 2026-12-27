//! Window custody and cleanup: malformation, terminal closure, the cleanup
//! count at every cut, cursor publication, text continuations and the
//! source borrows a reclaimed preparation drops.
import_stdlib!();

use super::{nested_trees, planned};
use crate::bounded::decode::construction::reclamation::Reclaimed;
use crate::bounded::decode::construction::stable::OwnerState;
#[cfg(feature = "hashbrown")]
use crate::bounded::decode::storage::Storage;
use crate::bounded::decode::storage::StoragePosition;
#[cfg(feature = "hashbrown")]
use crate::bounded::encoding::buckets::{BucketCursor, BucketPosition, BucketStep};
use crate::bounded::encoding::fixtures::Fetches;
use crate::bounded::encoding::schema::Schema;
use crate::bounded::encoding::shape::Shape;
use crate::bounded::encoding::window::{
    WINDOW_PARTS_CAP, WindowPart, window_pair, windows_hold_capability,
};
#[cfg(feature = "hashbrown")]
use crate::bounded::encoding::window::{close_windows, windows_valid};
use crate::bounded::encoding::{End, Position, Preparation, prepare_bound};
#[cfg(feature = "hashbrown")]
use crate::bounded::{Acquisition, Credit, Event, Forfeit, Identity, Performer};
use crate::bounded::{
    BoundedError, Budget, Capacity, Failure, Family, Incomplete, Invalidation, Limits,
    MAX_HEAD_LEN, Reservation, Session, Step, WriteWork, within, within_steps,
};
use core::ops::ControlFlow;

#[test]
fn window_pair_rejects_missing_reversed_and_overflowing_parts() {
    let mut pair: [WindowPart<()>; 2] = [WindowPart::Acquisition(None), WindowPart::Credit(None)];
    let (acquisition, credit) = window_pair::<_, ()>(&mut pair, 0).expect("a whole pair");
    assert!(acquisition.is_none() && credit.is_none());
    assert!(matches!(
        window_pair::<_, ()>(&mut pair[..1], 0),
        Err(BoundedError::PlanMismatch)
    ));
    assert!(matches!(
        window_pair::<_, ()>(&mut pair, 1),
        Err(BoundedError::PlanMismatch)
    ));
    assert!(matches!(
        window_pair::<_, ()>(&mut pair, usize::MAX),
        Err(BoundedError::Overflow)
    ));
    pair.swap(0, 1);
    assert!(matches!(
        window_pair::<_, ()>(&mut pair, 0),
        Err(BoundedError::PlanMismatch)
    ));
}

/// A preparation of an integer whose window arena holds a live acquisition
/// with its credit part missing, under a recorded `session`.
fn malformed<'s>(source: &'s u64, policy: &mut Limits) -> Preparation<'s, Reservation, Family> {
    let mut preparation = Preparation::<Reservation, Family>::new(source);
    let owner = policy.owner().expect("a recorded owner");
    let acquisition = policy.acquisition(&owner).expect("a recorded acquisition");
    preparation.owner = OwnerState::made(owner);
    let bound = prepare_bound::<Reservation, Family, ()>(
        Shape::of(source, &mut Limits::unlimited()).expect("an integer has a shape"),
    )
    .expect("the bound fits in u64");
    let mut acquisition = Some(acquisition);
    within("malformed window allocation", bound, || {
        match preparation
            .windows
            .reserve_step(WINDOW_PARTS_CAP, policy)
            .expect("an unlimited reservation")
        {
            Some(spare) => {
                spare.push(WindowPart::Acquisition(acquisition.take()));
                ControlFlow::Break(())
            }
            None => ControlFlow::Continue(()),
        }
    });
    preparation
}

#[test]
fn malformed_window_destruction_invalidates_its_owners_session() {
    let session = Session::new(Capacity::DEFAULT);
    let mut policy = Limits::recorded_unlimited(&session);
    let source = 0u64;
    drop(malformed(&source, &mut policy));
    assert_eq!(policy.live_bytes(), 0, "malformed custody leaked its arena");
    assert_eq!(session.invalidation(), Some(Invalidation::MalformedWindow));
    drop(policy);
    assert_eq!(session.finish(), Err(Incomplete::Exhausted));
}

/// Malformed window custody found after a terminal error is still closed
/// and still invalidates the session: the terminal check follows the live
/// capabilities, not whether the preparation ended. Planted control: gate
/// the check on the preparation still running and this witness reports no
/// invalidation.
#[test]
fn malformed_custody_after_a_terminal_error_still_invalidates() {
    let session = Session::new(Capacity::DEFAULT);
    let mut policy = Limits::recorded_unlimited(&session);
    let source = 0u64;
    let mut preparation = malformed(&source, &mut policy);
    // As a terminal error leaves it: failed, cleanup not begun.
    preparation.end = End::Failed;
    let cleanup = preparation.reclaim_step(&mut Limits::unlimited());
    assert!(cleanup.is_ok(), "an unlimited cleanup unit: {cleanup:?}");
    assert_eq!(
        session.invalidation(),
        Some(Invalidation::MalformedWindow),
        "malformed custody after a terminal error was not invalidated"
    );
    assert!(
        !windows_hold_capability(&preparation.windows),
        "closed at cleanup entry: no capability left for destruction"
    );
    drop(preparation);
    drop(policy);
    assert_eq!(session.finish(), Err(Incomplete::Exhausted));
}

/// A well-formed preparation holding open entry cursors, cancelled and
/// cleaned up to completion: no unit of its cleanup is taken for malformed
/// custody, and the session stays evidence.
#[test]
fn partial_cleanup_raises_no_false_malformation() {
    let session = Session::new(Capacity::DEFAULT);
    let mut policy = Limits::recorded_unlimited(&session);
    let source = nested_trees();
    let shape = Shape::of(&source, &mut Limits::unlimited()).expect("a tree has a shape");
    let bound = prepare_bound::<Reservation, Family, ()>(shape).expect("the bound fits in u64");
    let mut preparation = Preparation::<Reservation, Family>::new(&source);
    within("preparation to a nested cursor", bound, || {
        if preparation.cursors.len() > 1 {
            return ControlFlow::Break(());
        }
        match preparation.step(&mut policy) {
            Ok(Step::Progress) => ControlFlow::Continue(()),
            other => panic!("no nested entry cursor was ever open: {other:?}"),
        }
    });
    assert_eq!(
        preparation.windows.len(),
        preparation.cursors.len() * 2,
        "two parts per open cursor"
    );
    within("cleanup", bound, || {
        let unit = preparation.reclaim_step(&mut policy);
        assert_eq!(
            session.invalidation(),
            None,
            "a cleanup unit was taken for malformation"
        );
        match unit {
            Ok(Reclaimed::Done) => ControlFlow::Break(()),
            Ok(_) => ControlFlow::Continue(()),
            Err(error) => panic!("an unlimited cleanup failed: {error:?}"),
        }
    });
    drop(preparation);
    drop(policy);
    assert!(session.finish().is_ok(), "the session is no evidence");
}

/// Cancel `source`'s preparation after `cut` steps and clean it up, each
/// call first refused at its first admission, then retried admitted. At
/// every cleanup state the declared remaining count bounds the calls that
/// actually remain, and a refused call moves nothing. The steps taken
/// before the preparation completed, `None` when it completed before the
/// cut.
fn cleanup_bounded_after(source: &dyn Schema, cut: usize) -> Option<usize> {
    let shape = Shape::of(source, &mut Limits::unlimited()).expect("a fixture has a shape");
    let bound = prepare_bound::<Reservation, Family, ()>(shape).expect("the bound fits in u64");
    let mut a = Limits::unlimited();
    let mut preparation = Preparation::<Reservation, Family>::new(source);
    for step in 0..cut {
        match preparation.step(&mut a) {
            Ok(Step::Progress) => {}
            Ok(Step::Complete(_)) => return None,
            other => panic!("cut {cut}, step {step}: {other:?}"),
        }
    }
    let mut declared = Vec::new();
    let mut calls = 0u64;
    within("cleanup under refusals", bound, || {
        declared.push((
            calls,
            preparation
                .reclaim_remaining()
                .expect("the remaining count fits"),
        ));
        let before = preparation.position();
        let mut refused = Limits::unlimited().refusing(Some(0));
        match preparation.reclaim_step(&mut refused) {
            Ok(Reclaimed::Done) => {
                calls += 1;
                return ControlFlow::Break(());
            }
            Ok(_) => {
                calls += 1;
                return ControlFlow::Continue(());
            }
            Err(error) if error.refused() => {
                // The first call also enters cleanup, ending the work.
                if before.finished() {
                    assert_eq!(
                        preparation.position(),
                        before,
                        "cut {cut}, cleanup call {calls}: a refused call moved"
                    );
                }
            }
            Err(error) => panic!("cut {cut}, cleanup call {calls}: {error:?}"),
        }
        calls += 1;
        match preparation.reclaim_step(&mut a) {
            Ok(Reclaimed::Done) => ControlFlow::Break(()),
            Ok(_) => ControlFlow::Continue(()),
            Err(error) => panic!("cut {cut}, cleanup call {calls}: {error:?}"),
        }
    });
    for (at, bound) in declared {
        assert!(
            calls - at <= bound,
            "cut {cut}: {} calls remained after call {at}, {bound} declared",
            calls - at
        );
    }
    drop(preparation);
    assert_eq!(a.live_bytes(), 0, "cut {cut}: cleanup leaked");
    Some(cut)
}

/// The preparation's cleanup count bounds its actual schedule at every
/// reachable cleanup state: cancelled after every step of a preparation
/// holding nested entry cursors and, where hash tables encode, bucket
/// windows open across their acquisitions. Planted control
/// (`tests/data/controls/window-cleanup-understated.patch`): count the
/// window arena as one unit while unreleased.
#[test]
fn preparation_cleanup_is_bounded_at_every_cut() {
    let nested = nested_trees();
    let cuts = (0..)
        .map_while(|cut| cleanup_bounded_after(&nested, cut))
        .count();
    assert!(cuts > 0, "the nested source completed in no step");
    #[cfg(feature = "hashbrown")]
    {
        let table: hashbrown::HashMap<u64, u64> = (0..64u64).map(|key| (key, key)).collect();
        let cuts = (0..)
            .map_while(|cut| cleanup_bounded_after(&table, cut))
            .count();
        assert!(cuts > 0, "the table completed in no step");
    }
}

/// Window custody across every relocation boundary of its arena: two open
/// bucket windows fill a window arena of four parts; its growth is stopped
/// after `cut` reserve units, so a pair straddles the two allocations at
/// some cuts. At each cut every capability is held exactly once, each
/// credit beside its own acquisition; the terminal close then forfeits
/// every credit, Cancelled, before it ends any acquisition, each once, with
/// no policy performing it.
#[cfg(feature = "hashbrown")]
#[test]
fn window_custody_is_whole_and_closed_in_order_at_every_relocation_boundary() {
    const CURSORS: usize = 2;
    // Stage, allocate, publish, four part moves, settle, retire.
    const GROWTH_UNITS: usize = 9;
    let hash = |pair: &(u64, u64)| pair.0;
    let mut table = hashbrown::HashTable::new();
    for key in 0..64u64 {
        table.insert_unique(key, (key, key), hash);
    }
    for cut in 0..=GROWTH_UNITS {
        let session = Session::new(Capacity::DEFAULT);
        let mut a = Limits::recorded_unlimited(&session);
        let owner = a.owner().expect("a recorded owner");
        let mut windows = Storage::<WindowPart<Family>, Reservation, Family>::new();
        let mut minted = Vec::new();
        for cursor in 0..CURSORS {
            let (mut position, mut acquisition, mut credit) = (BucketPosition::new(), None, None);
            match BucketCursor::new(&mut position, &mut acquisition, &mut credit)
                .step(&table, &owner, &mut a)
            {
                Ok(BucketStep::Entry { .. }) => {}
                _ => panic!("cut {cut}, cursor {cursor}: the first bucket holds an entry"),
            }
            let id = acquisition.as_ref().map(Acquisition::id);
            let held = credit
                .as_ref()
                .map(|credit| (credit.id(), credit.acquisition()));
            let (Some(id), Some((credit_id, bound))) = (id, held) else {
                panic!("cut {cut}, cursor {cursor}: the window holds no capability");
            };
            assert_eq!(
                bound, id,
                "cut {cut}, cursor {cursor}: credit beside another acquisition"
            );
            minted.push((id, credit_id));
            let mut pair = Some([
                WindowPart::Acquisition(acquisition),
                WindowPart::Credit(credit),
            ]);
            for _ in 0..16 {
                if let Some(spare) = windows
                    .reserve_step(WINDOW_PARTS_CAP, &mut a)
                    .expect("an unlimited reservation")
                {
                    let parts = pair.take().expect("the pair is pushed once");
                    assert!(
                        spare.push_pair(parts).is_ok(),
                        "cut {cut}: an even arena granted one free part"
                    );
                    break;
                }
            }
            assert!(
                pair.is_none(),
                "cut {cut}, cursor {cursor}: the pair was never pushed"
            );
        }
        assert_eq!(windows.len(), 2 * CURSORS);
        for unit in 0..cut {
            assert!(
                windows
                    .reserve_step(WINDOW_PARTS_CAP, &mut a)
                    .expect("an unlimited reservation")
                    .is_none(),
                "cut {cut}: growth unit {unit} granted room early"
            );
        }
        let (mut acquisitions, mut credits) = (Vec::new(), Vec::new());
        windows.for_each(|part| match part {
            WindowPart::Acquisition(Some(acquisition)) => acquisitions.push(acquisition.id()),
            WindowPart::Credit(Some(credit)) => credits.push((credit.acquisition(), credit.id())),
            WindowPart::Acquisition(None) | WindowPart::Credit(None) => {
                panic!("cut {cut}: an empty part in a fully open arena")
            }
        });
        acquisitions.sort();
        credits.sort();
        let mut expected_acquisitions: Vec<_> = minted.iter().map(|(id, _)| *id).collect();
        expected_acquisitions.sort();
        let mut expected_credits = minted.clone();
        expected_credits.sort();
        assert_eq!(
            acquisitions, expected_acquisitions,
            "cut {cut}: acquisitions"
        );
        assert_eq!(credits, expected_credits, "cut {cut}: credits");
        assert!(
            windows_valid(&windows, CURSORS),
            "cut {cut}: the arena is malformed"
        );
        close_windows(
            &mut windows,
            CURSORS,
            &OwnerState::UNMADE,
            Performer::None,
            Forfeit::Cancelled,
        );
        assert!(
            !windows_hold_capability(&windows),
            "cut {cut}: a capability survived the terminal close"
        );
        drop(windows);
        drop((a, owner));
        let observed = session
            .finish()
            .unwrap_or_else(|incomplete| panic!("cut {cut}: {incomplete:?}"));
        let ids: Vec<_> = minted.iter().map(|(id, _)| *id).collect();
        let forfeits: Vec<(usize, Identity)> = observed
            .iter()
            .enumerate()
            .filter_map(|(at, observed)| match &observed.event {
                Event::Credit(Credit::Forfeit(settled, Forfeit::Cancelled))
                    if ids.contains(&settled.acquisition) =>
                {
                    assert_eq!(
                        observed.by,
                        Performer::None,
                        "cut {cut}: a forfeit's performer"
                    );
                    Some((at, settled.id))
                }
                _ => None,
            })
            .collect();
        let ends: Vec<(usize, Identity)> = observed
            .iter()
            .enumerate()
            .filter_map(|(at, observed)| match &observed.event {
                Event::End { acquisition, .. } if ids.contains(acquisition) => {
                    assert_eq!(
                        observed.by,
                        Performer::None,
                        "cut {cut}: an end's performer"
                    );
                    assert_eq!(
                        observed.family,
                        acquisition.family(),
                        "cut {cut}: an end published outside its minting family"
                    );
                    Some((at, *acquisition))
                }
                _ => None,
            })
            .collect();
        let mut forfeited: Vec<_> = forfeits.iter().map(|(_, id)| *id).collect();
        forfeited.sort();
        let mut expected_forfeits: Vec<_> = minted.iter().map(|(_, credit)| *credit).collect();
        expected_forfeits.sort();
        assert_eq!(
            forfeited, expected_forfeits,
            "cut {cut}: each credit forfeited once"
        );
        let mut ended: Vec<_> = ends.iter().map(|(_, id)| *id).collect();
        ended.sort();
        assert_eq!(
            ended, expected_acquisitions,
            "cut {cut}: each acquisition ended once"
        );
        let last_forfeit = forfeits.iter().map(|(at, _)| *at).max();
        let first_end = ends.iter().map(|(at, _)| *at).min();
        assert!(
            last_forfeit < first_end,
            "cut {cut}: an acquisition ended before every credit was settled"
        );
    }
}

/// The parts a storage position holds, relocated or not.
fn held_elements(position: StoragePosition) -> usize {
    position.initialized + position.relocating_remaining
}

/// Cursor publication and its reservation refusal, after every step of a
/// preparation whose root map opens an entry cursor over nested maps: at
/// every step boundary the window arena holds exactly two parts per cursor;
/// a step refused at its first admission fetches no instruction from the
/// root and moves nothing; and a step fetches at most one root instruction.
#[test]
fn cursor_publication_is_whole_and_a_refused_reservation_fetches_nothing() {
    let nested = nested_trees();
    let shape = Shape::of(&nested, &mut Limits::unlimited()).expect("a tree has a shape");
    let bound = prepare_bound::<Reservation, Family, ()>(shape).expect("the bound fits in u64");
    let pairs = |position: Position| {
        assert_eq!(
            held_elements(position.window_storage.arena),
            2 * held_elements(position.cursor_storage.arena),
            "a cursor without its whole window pair: {position:?}"
        );
    };
    let mut cut = 0usize;
    within("every cut", bound, || {
        let root = Fetches {
            inner: &nested,
            fetched: core::cell::Cell::new(0),
        };
        let mut a = Limits::unlimited();
        let mut preparation = Preparation::<Reservation, Family>::new(&root);
        for step in 0..cut {
            let before = root.fetched.get();
            match preparation.step(&mut a) {
                Ok(Step::Progress) => {}
                Ok(Step::Complete(_)) => return ControlFlow::Break(()),
                other => panic!("cut {cut}, step {step}: {other:?}"),
            }
            assert!(
                root.fetched.get() - before <= 1,
                "cut {cut}, step {step}: a step fetched more than one root instruction"
            );
            pairs(preparation.position());
        }
        let (fetched, position) = (root.fetched.get(), preparation.position());
        let mut refused = Limits::unlimited().refusing(Some(0));
        match preparation.step(&mut refused) {
            Err(error) if error.refused() => {
                assert_eq!(
                    root.fetched.get(),
                    fetched,
                    "cut {cut}: a refused step fetched an instruction"
                );
                assert_eq!(
                    preparation.position(),
                    position,
                    "cut {cut}: a refused step moved"
                );
            }
            Ok(Step::Complete(_)) => {}
            Ok(_) => pairs(preparation.position()),
            Err(error) => panic!("cut {cut}: {error:?}"),
        }
        drop(preparation);
        assert_eq!(a.live_bytes(), 0, "cut {cut}: storage leaked");
        cut += 1;
        ControlFlow::Continue(())
    });
    assert!(cut > 0, "the nested source completed in no step");
}

/// A retired plan's bytes are erased a window per admitted unit before
/// either arena is released; the releases, prepaid, then admit nothing; the
/// completion admits its own unit. A refused window erases nothing.
#[test]
fn retired_plan_erases_then_consumes_prepaid_releases_before_admitted_completion() {
    let source = "payload".repeat(128);
    let mut acquisition = Limits::unlimited();
    let plan = planned(&source, &mut acquisition);
    let held = acquisition.live_bytes();
    let planned_bytes = plan.view().bytes.len();
    let mut retired = plan.retire();
    let mut refusing = Limits::turns();
    refusing.exhaust();
    assert!(
        matches!(retired.reclaim_step(&mut refusing), Err(error) if error.refused()),
        "an unadmitted window was erased"
    );
    let mut erasing = Limits::unlimited();
    for window in 0..planned_bytes.div_ceil(64) {
        assert!(
            matches!(retired.reclaim_step(&mut erasing), Ok(Reclaimed::Progress)),
            "window {window}"
        );
        assert_eq!(
            acquisition.live_bytes(),
            held,
            "window {window}: storage released before it was erased"
        );
    }
    assert_eq!(
        erasing.used(),
        WriteWork::new(planned_bytes.div_ceil(64) as u64, planned_bytes as u64),
        "every planned byte erased once"
    );
    assert_eq!(
        acquisition.live_bytes(),
        held,
        "retirement released storage"
    );
    // A turn granting nothing: every unit spends the turn, so this policy
    // admits no cleanup unit at all.
    let mut no_work = Limits::turns();
    no_work.exhaust();
    let mut releases = 0;
    loop {
        let before = acquisition.live_bytes();
        match retired.reclaim_step(&mut no_work) {
            Ok(Reclaimed::Progress) => {
                assert!(
                    acquisition.live_bytes() < before,
                    "prepaid progress must release custody"
                );
                releases += 1;
            }
            Err(error) if error.refused() => break,
            other => panic!("completion needs its own admission: {other:?}"),
        }
        assert!(releases <= 2, "a plan holds two arenas");
    }
    assert!(releases > 0);
    assert_eq!(acquisition.live_bytes(), 0);
    assert_eq!(no_work.used(), WriteWork::default());
    assert_eq!(
        retired
            .reclaim_step(&mut acquisition)
            .expect("an unlimited completion"),
        Reclaimed::Done
    );
}

/// A preparation of three texts, each needing normalization, under a
/// recorded session whose finish refuses while any owner of it lives: each
/// published text continuation is destroyed before the next text
/// initializes it again, so no initialization writes over a live owner.
/// Run unrefused, under a refusal of every admission once, and cancelled at
/// every step into its cleanup. Planted control
/// `tests/data/controls/text-continuation-reused-live.patch` leaves its
/// owners holding the session.
#[test]
fn every_text_continuation_is_destroyed_before_its_next_text() {
    let source = vec!["e\u{301}".to_string(); 3];
    let shape = Shape::of(&source, &mut Limits::unlimited()).expect("texts have a shape");
    let bound = prepare_bound::<Reservation, Family, ()>(shape).expect("the bound fits in u64");
    let run = |refusing: bool, cut: Option<usize>| -> usize {
        let what = format!("refusing {refusing}, cut {cut:?}");
        let session = Session::new(Capacity::DEFAULT);
        let mut limits = Limits::recorded_unlimited(&session);
        if refusing {
            limits = limits.refusing_each();
        }
        let allowed = limits
            .allowed::<()>(bound.steps::<()>().expect("the steps fit"))
            .expect("the allowance fits");
        let mut preparation = Preparation::<Reservation, Family>::new(&source);
        let mut steps = 0usize;
        let mut plan = None;
        within_steps(&what, allowed, || {
            if plan.is_some() || cut == Some(steps) {
                return ControlFlow::Break(());
            }
            match preparation.step(&mut limits) {
                Ok(Step::Complete(published)) => plan = Some(published),
                Ok(Step::Progress) => {}
                Err(error) if error.refused() => {}
                other => panic!("{what}: preparation: {other:?}"),
            }
            steps += 1;
            ControlFlow::Continue(())
        });
        if plan.is_none() {
            within_steps(&what, allowed, || {
                match preparation.reclaim_step(&mut limits) {
                    Ok(Reclaimed::Done) => ControlFlow::Break(()),
                    Ok(_) => ControlFlow::Continue(()),
                    Err(error) if error.refused() => ControlFlow::Continue(()),
                    Err(error) => panic!("{what}: cleanup: {error:?}"),
                }
            });
            let position = preparation.position();
            assert_eq!(
                preparation.held_credit(),
                Some(WriteWork::default()),
                "{what}"
            );
            assert_eq!(
                (position.normalization, position.text_initialized),
                (None, 0),
                "{what}: a reclaimed preparation still holds a continuation, whole or partial"
            );
        }
        drop((plan, preparation));
        assert_eq!(limits.live_bytes(), 0, "{what}: storage kept");
        drop(limits);
        session.finish().unwrap_or_else(|incomplete| {
            panic!("{what}: the preparation's recording is no evidence: {incomplete:?}")
        });
        steps
    };
    let steps = run(false, None);
    run(true, None);
    for cut in 0..steps {
        run(false, Some(cut));
    }
}

/// A preparation whose cleanup reports `Done` holds no borrow of its
/// source: a payload pending when cleanup began is neither reported nor
/// read once the preparation is reclaimed.
#[test]
fn a_reclaimed_preparation_holds_no_borrow_of_its_source() {
    let source = crate::ByteString::from(vec![0x5a; 200]);
    let shape = Shape::of(&source, &mut Limits::unlimited()).expect("a byte string has a shape");
    let bound = prepare_bound::<Reservation, Family, ()>(shape).expect("the bound fits in u64");
    let mut limits = Limits::unlimited();
    let mut preparation = Preparation::<Reservation, Family>::new(&source);
    within("preparation to its pending payload", bound, || {
        if preparation.position().pending_bytes > MAX_HEAD_LEN {
            return ControlFlow::Break(());
        }
        match preparation.step(&mut limits) {
            Ok(Step::Progress) => ControlFlow::Continue(()),
            other => panic!("published before its payload was pending: {other:?}"),
        }
    });
    within("cleanup of a pending payload", bound, || match preparation
        .reclaim_step(&mut limits)
        .expect("an unlimited cleanup")
    {
        Reclaimed::Done => ControlFlow::Break(()),
        Reclaimed::Progress | Reclaimed::Waiting => ControlFlow::Continue(()),
    });
    let position = preparation.position();
    assert_eq!(
        position.pending_bytes, 0,
        "a reclaimed preparation still holds its payload"
    );
    assert!(
        !position.child,
        "a reclaimed preparation still holds a child"
    );
    assert!(
        !position.normalizing,
        "a reclaimed preparation still holds a text"
    );
    assert_eq!(limits.live_bytes(), 0);
}
