//! The bucket traversal's attribution, refusal, settlement and boundary
//! tests, over hashbrown tables whose layout their keys fix, each driven
//! through the one custody a caller holds ([`BucketEnumeration`]).
use super::{
    BUCKET_WINDOW, BucketEnumeration, BucketPlace, BucketState, BucketStep, BucketTerms, Buckets,
    bucket_bound,
};
use crate::bounded::boundary::{Boundary, Predicate, Reached, Valuation};
use crate::bounded::places::{self, Factor, Ledgered, Run, WORK};
use crate::bounded::{
    BoundedError, Budget, Capacity, Credit, Credits, Event, Forfeit, Limits, Obligation, Origin,
    Session, WriteWork, within,
};
use core::ops::ControlFlow;
use hashbrown::HashTable;

/// A table of `entries` pairs with room for at least `capacity`, its hashes
/// spread by a fixed multiplier so its layout is reproducible.
fn table(entries: u64, capacity: usize) -> HashTable<(u64, u64)> {
    let hash = |pair: &(u64, u64)| pair.0.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut table = HashTable::with_capacity(capacity);
    for key in 0..entries {
        table.insert_unique(hash(&(key, 0)), (key, key), hash);
    }
    table
}

/// A table of pairs whose keys hash to themselves, so each lies in its own
/// home bucket when free as it is inserted: keys `0` through `199` fill the
/// buckets of the same indices, `255` the last of the 256.
fn dense() -> HashTable<(u64, u64)> {
    let hash = |pair: &(u64, u64)| pair.0;
    let mut table = HashTable::new();
    for key in (0..200).chain([255]) {
        table.insert_unique(key, (key, key), hash);
    }
    assert_eq!(table.num_buckets(), 256);
    assert_eq!(table.get_bucket(255), Some(&(255, 255)));
    table
}

/// A collision cluster of 100 pairs, all but the last removed: its removals
/// leave deleted controls.
fn tombstoned() -> HashTable<(u64, u64)> {
    let collide = |_: &(u64, u64)| 0;
    let mut table = HashTable::new();
    for key in 0..100u64 {
        table.insert_unique(0, (key, key), collide);
    }
    for key in 0..99u64 {
        let (removed, _) = table
            .find_entry(0, |pair| pair.0 == key)
            .expect("each key is present once")
            .remove();
        assert_eq!(removed, (key, key));
    }
    table
}

/// `table` enumerated to completion under `policy`, within its bound's
/// steps: the entries yielded.
fn enumerate<B: Budget>(table: &HashTable<(u64, u64)>, policy: &mut B) -> u64
where
    B::Refusal: core::fmt::Debug,
{
    let bound = bucket_bound::<()>(table.num_buckets() as u64, table.len() as u64)
        .expect("the bound fits in u64");
    let mut enumeration =
        BucketEnumeration::new(policy.owner().expect("an unlimited policy makes an owner"));
    let mut entries = 0u64;
    within("bucket enumeration", bound, || {
        match enumeration
            .step(table, policy)
            .expect("an unlimited policy never refuses")
        {
            BucketStep::Entry { .. } => {
                entries += 1;
                ControlFlow::Continue(())
            }
            BucketStep::Vacant { .. } => ControlFlow::Continue(()),
            BucketStep::Complete => ControlFlow::Break(()),
            BucketStep::Finished => unreachable!("completion ends the loop"),
        }
    });
    entries
}

/// Every place of an enumeration is within its term on an empty table, a
/// sparse one, a dense one whose last entry is in its last bucket, and a
/// tombstoned one; every admission is made at some place; each place's
/// witness charges it; each control is admitted at most once.
#[test]
fn every_place_of_a_bucket_enumeration_is_within_its_term() {
    let tables = [
        ("empty", table(0, 0)),
        ("sparse", table(3, 1000)),
        ("dense", dense()),
        ("tombstoned", tombstoned()),
    ];
    let mut runs = Vec::new();
    let mut witnesses = Vec::new();
    for (name, table) in &tables {
        let mut policy = Ledgered::new();
        let entries = enumerate(table, &mut policy);
        assert_eq!(
            entries,
            table.len() as u64,
            "{name}: every entry is visited"
        );
        let admitted = policy.ledger().total().bytes;
        assert!(
            admitted <= table.num_buckets() as u64,
            "{name}: a control admitted twice: {admitted} bytes over {} buckets",
            table.num_buckets()
        );
        match *name {
            "empty" => witnesses.push((runs.len(), BucketPlace::Completion)),
            "dense" => witnesses.push((runs.len(), BucketPlace::Inspection)),
            _ => {}
        }
        runs.push(Run {
            outcome: places::Outcome::Published,
            name: (*name).to_string(),
            policy,
            terms: BucketTerms::of::<()>(1, table.num_buckets() as u64, table.len() as u64)
                .expect("the terms fit in u64"),
        });
    }
    places::check(&runs);
    places::witnessed(&runs, &witnesses);
    // Completion is one unit, exact. Inspection, on the dense table, admits
    // every control of its 256 once and one value per window and per entry:
    // within twice its term's values.
    places::Tightness::new("buckets")
        .places(&runs, &witnesses, |place| match place {
            BucketPlace::Inspection => Factor::Within(2),
            BucketPlace::Completion => Factor::Within(1),
        })
        .joint(
            &runs,
            "dense",
            WORK,
            "a dense table: an entry ends nearly every call, every control admitted once \
             with its window, its last entry in its last bucket",
        )
        .finish();
}

/// A refused call leaves the enumeration where it was, its credit included,
/// and the retried call inspects what the refused one would have: a
/// window's controls are admitted once.
#[test]
fn a_window_is_admitted_once_and_its_credit_survives_refusal() {
    let table = dense();
    // An ordinary owner, made apart from the refusing policy.
    let mut enumeration =
        BucketEnumeration::new(Limits::unlimited().owner().expect("an ordinary owner"));
    let mut policy = Limits::unlimited().refusing_each();
    let before = enumeration.position();
    assert!(
        enumeration.step(&table, &mut policy).is_err(),
        "the first admission is refused"
    );
    assert_eq!(
        enumeration.position(),
        before,
        "a refused call moved the cursor"
    );
    assert_eq!(enumeration.window(), None, "a refused call kept a window");
    match enumeration.step(&table, &mut policy) {
        Ok(BucketStep::Entry { index: 0, .. }) => {}
        other => panic!("the first bucket holds an entry: {other:?}"),
    }
    assert_eq!(
        enumeration.held(),
        BUCKET_WINDOW - 1,
        "the window's credit less the one control inspected"
    );
    assert_eq!(policy.used(), WriteWork::new(1, BUCKET_WINDOW as u64));
    assert!(enumeration.step(&table, &mut policy).is_err());
    match enumeration.step(&table, &mut policy) {
        Ok(BucketStep::Entry { index: 1, .. }) => {}
        other => panic!("the second bucket holds an entry: {other:?}"),
    }
    assert_eq!(
        policy.used(),
        WriteWork::new(2, BUCKET_WINDOW as u64),
        "a call within the window admitted its controls again"
    );
}

/// A call within a running window admits its base value alone, never a new
/// window: refused under B, nothing changes; resumed under B, B admits and
/// consumes the base value alone, while the control it inspects is consumed
/// from the window's own family, A. Planted control
/// `tests/data/controls/bucket-window-readmitted.patch` admits a fresh window
/// at every call and must fail it.
#[test]
fn a_call_within_a_window_admits_its_base_alone_across_refusal_and_policies() {
    let session = Session::new(Capacity::DEFAULT);
    let table = dense();
    let mut a = Limits::recorded_unlimited(&session);
    let mut enumeration = BucketEnumeration::new(a.owner().expect("a recorded owner"));
    match enumeration.step(&table, &mut a) {
        Ok(BucketStep::Entry { index: 0, .. }) => {}
        other => panic!("the first bucket holds an entry: {other:?}"),
    }
    let opened = enumeration
        .window()
        .expect("the window is held after its first call");
    assert_eq!(opened.2, WriteWork::new(0, BUCKET_WINDOW as u64 - 1));
    let after_first = a.credits();

    let mut b = Limits::recorded_unlimited(&session).refusing(Some(0));
    let before = enumeration.position();
    assert!(matches!(
        enumeration.step(&table, &mut b),
        Err(BoundedError::Refused(_))
    ));
    assert_eq!(
        enumeration.position(),
        before,
        "a refused call within the window moved"
    );
    assert_eq!(
        enumeration.window(),
        Some(opened),
        "a refused call changed its obligation"
    );
    assert_eq!(a.credits(), after_first, "a refusal under B changed A");
    assert_eq!(
        b.credits(),
        Credits::default(),
        "a refused call recorded credit"
    );

    match enumeration.step(&table, &mut b) {
        Ok(BucketStep::Entry { index: 1, .. }) => {}
        other => panic!("the second bucket holds an entry: {other:?}"),
    }
    let resumed = b.credits();
    assert_eq!(
        (resumed.admitted, resumed.consumed, resumed.forfeited),
        (
            WriteWork::new(1, 0),
            WriteWork::new(1, 0),
            WriteWork::new(0, 0)
        ),
        "a call within the window under B admitted other than its base value"
    );
    let spent = a.credits();
    assert_eq!(spent.admitted, after_first.admitted, "A admitted again");
    assert_eq!(
        Some(spent.consumed),
        after_first.consumed.checked_then(WriteWork::new(0, 1)),
        "the inspected control was not consumed from the window's family"
    );
    let (id, acquisition_id, _) = opened;
    assert_eq!(
        enumeration.window(),
        Some((
            id,
            acquisition_id,
            WriteWork::new(0, BUCKET_WINDOW as u64 - 2)
        )),
        "the window's obligation was replaced"
    );
    let (family_a, family_b) = (a.origin().family(), b.origin().family());
    let (by_a, by_b) = (a.performer(), b.performer());
    assert_eq!(id.family(), family_a, "the window's origin is not A's");
    // The cancellation, performed by B: the window's remainder forfeited into
    // A's family, nothing admitted in its place.
    enumeration.end(by_b, Forfeit::Cancelled);
    assert_eq!(
        enumeration.window(),
        None,
        "the cancelled window is still held"
    );
    let remainder = WriteWork::new(0, BUCKET_WINDOW as u64 - 2);
    // The ended enumeration's drop settles nothing more.
    drop((enumeration, a, b));
    let observed = session.finish().unwrap_or_else(|incomplete| {
        panic!("the window's recording is incomplete: {incomplete:?}")
    });
    let credits: Vec<_> = observed
        .iter()
        .filter_map(|observed| match &observed.event {
            Event::Credit(credit) => Some((observed.family, observed.by, credit)),
            _ => None,
        })
        .collect();
    // One held admission, the window's: A's, by A.
    let holds: Vec<_> = credits
        .iter()
        .filter_map(|(family, by, credit)| match credit {
            Credit::Admit {
                work,
                held: Some(hold),
            } => Some((*family, *by, *work, *hold)),
            _ => None,
        })
        .collect();
    assert_eq!(
        holds.len(),
        1,
        "a window admitted more than once: {credits:?}"
    );
    let (family, by, work, hold) = holds[0];
    assert_eq!((family, by), (family_a, by_a), "the window's admission");
    assert_eq!(work, WriteWork::new(1, BUCKET_WINDOW as u64));
    assert_eq!(
        (hold.obligation, hold.id, hold.acquisition, hold.work),
        (
            Obligation::BucketWindow,
            id,
            acquisition_id,
            WriteWork::new(0, BUCKET_WINDOW as u64)
        ),
        "the window's hold"
    );
    // B's base value: an unheld admission into B's family, by B.
    assert!(
        credits.iter().any(|(family, by, credit)| {
            *family == family_b
                && *by == by_b
                && matches!(credit, Credit::Admit { work, held: None }
                    if *work == WriteWork::new(1, 0))
        }),
        "B's base value was not admitted to B: {credits:?}"
    );
    // Each inspected control spent from the window's obligation into A's
    // family: the first by A, the second by B.
    let spends: Vec<_> = credits
        .iter()
        .filter_map(|(family, by, credit)| match credit {
            Credit::Spend(settled) if settled.id == id => {
                Some((*family, *by, settled.acquisition, settled.work))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        spends,
        [
            (family_a, by_a, acquisition_id, WriteWork::new(0, 1)),
            (family_a, by_b, acquisition_id, WriteWork::new(0, 1)),
        ],
        "the inspected controls' spends"
    );
    // The cancellation: the remainder forfeited Cancelled into A's family, by
    // B, once.
    let forfeits: Vec<_> = credits
        .iter()
        .filter_map(|(family, by, credit)| match credit {
            Credit::Forfeit(settled, rule) => Some((
                *family,
                *by,
                settled.id,
                settled.acquisition,
                settled.work,
                *rule,
            )),
            _ => None,
        })
        .collect();
    assert_eq!(
        forfeits,
        [(
            family_a,
            by_b,
            id,
            acquisition_id,
            remainder,
            Forfeit::Cancelled
        )],
        "the cancellation's forfeit"
    );
}

/// Enumeration completes once the table's entries are yielded, before the
/// buckets after the last; an empty table completes at once; an enumeration
/// that reaches the last bucket short of the table's count is refused, and
/// ends.
#[test]
fn enumeration_completes_at_the_last_entry() {
    let mut policy = Limits::unlimited();
    let owner = || Limits::unlimited().owner().expect("an ordinary owner");
    let hash = |pair: &(u64, u64)| pair.0;
    let mut first = HashTable::with_capacity(10_000);
    first.insert_unique(0, (0u64, 0u64), hash);
    assert_eq!(first.get_bucket(0), Some(&(0, 0)));
    let mut enumeration = BucketEnumeration::new(owner());
    match enumeration.step(&first, &mut policy) {
        Ok(BucketStep::Entry { index: 0, .. }) => {}
        other => panic!("the first bucket holds the entry: {other:?}"),
    }
    match enumeration.step(&first, &mut policy) {
        Ok(BucketStep::Complete) => {}
        other => panic!("one entry yielded completes: {other:?}"),
    }
    let position = enumeration.position();
    assert_eq!(position.index(), 1, "no bucket after the entry was scanned");
    assert_eq!(position.yielded(), 1);
    assert!(
        position.finished(),
        "a completed enumeration is not finished"
    );
    assert_eq!(
        enumeration.held(),
        0,
        "the credit is forfeited at completion"
    );
    assert_eq!(policy.used(), WriteWork::new(2, BUCKET_WINDOW as u64));

    let empty = HashTable::<(u64, u64)>::with_capacity(10_000);
    let mut enumeration = BucketEnumeration::new(owner());
    match enumeration.step(&empty, &mut policy) {
        Ok(BucketStep::Complete) => {}
        other => panic!("an empty table completes at once: {other:?}"),
    }
    assert_eq!(enumeration.position().index(), 0);

    // An enumeration at the table's end with its one entry unyielded.
    let mut short = BucketEnumeration::new(owner());
    short.position.next = first.num_buckets();
    assert!(matches!(
        short.step(&first, &mut policy),
        Err(BoundedError::PlanMismatch)
    ));
    assert!(short.position().finished(), "a refused plan did not end");
    assert!(matches!(
        short.step(&first, &mut policy),
        Ok(BucketStep::Finished)
    ));
}

/// The `Buckets` valuations a whole enumeration of `table` reached.
fn reached(table: &HashTable<(u64, u64)>) -> Reached {
    let mut policy = Limits::unlimited();
    enumerate(table, &mut policy);
    policy.reached()
}

fn reaches(reached: &Reached, valuation: Valuation) -> bool {
    reached.contains(Boundary {
        predicate: Predicate::Buckets,
        valuation,
    })
}

/// Each `Buckets` valuation is reached exactly where its table holds it: a
/// dense table's windows cross occupied and never-occupied buckets, run
/// inside the table (`Past`) and to its end (`At`), and cross no deleted
/// bucket; a table whose last window is short reaches `Below`; a tombstoned
/// cluster reaches `Tombstone`; an empty table reaches none.
#[test]
fn bucket_predicates_name_what_each_window_crossed() {
    let dense = reached(&dense());
    for valuation in [
        Valuation::Occupied,
        Valuation::Vacant,
        Valuation::Past,
        Valuation::At,
    ] {
        assert!(reaches(&dense, valuation), "dense: {valuation}");
    }
    assert!(
        !reaches(&dense, Valuation::Tombstone),
        "a table with nothing removed crosses no deleted bucket"
    );

    let mut small = HashTable::new();
    let hash = |pair: &(u64, u64)| pair.0;
    small.insert_unique(0, (0u64, 0u64), hash);
    assert!(
        small.num_buckets() < BUCKET_WINDOW,
        "a table of {} buckets is shorter than a window",
        small.num_buckets()
    );
    assert!(reaches(&reached(&small), Valuation::Below), "small: below");

    let cluster = tombstoned();
    assert!(
        (0..cluster.num_buckets())
            .any(|index| Buckets::bucket_state(&cluster, index) == Some(BucketState::Deleted)),
        "the emptied cluster holds deleted buckets"
    );
    let cluster = reached(&cluster);
    assert!(
        reaches(&cluster, Valuation::Tombstone),
        "cluster: tombstone"
    );
    assert!(
        reaches(&cluster, Valuation::Occupied),
        "cluster: its last key"
    );

    let empty = reached(&table(0, 0));
    assert!(
        Valuation::ALL
            .iter()
            .all(|&valuation| !reaches(&empty, valuation)),
        "an empty table completes without scanning a bucket"
    );
}
