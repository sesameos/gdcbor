//! Place attribution, which this crate's tests record under `std`: the
//! ledgered driver, the one-arena-relocating check at every boundary, and
//! the witness of every place.
use crate::bounded::decode::construction::reclamation::Reclaimed;
use crate::bounded::decode::storage::{StoragePosition, StorageStage};
use crate::bounded::encoding::bounds::{Phases, PreparationTerms};
use crate::bounded::encoding::fixtures::{Empty, InvalidProtocol, Pairs, Stepped};
use crate::bounded::encoding::schema::Schema;
use crate::bounded::encoding::shape::Shape;
use crate::bounded::encoding::units::PreparationPlace;
use crate::bounded::encoding::{Position, Preparation, Prepared, prepare_bound};
use crate::bounded::places::{self, Ledgered};
use crate::bounded::{
    Custodial, Failure, Family, Limits, Obligation, PermitsObserved, Reservation, Step, held_of,
    within, within_steps,
};
use core::ops::ControlFlow;
#[cfg(feature = "hashbrown")]
use dcbor_record::capabilities::Capability;
use dcbor_record::capabilities::Requirement;

mod suites;

type LedgeredPlan = (Ledgered, Shape, Option<Prepared<places::Permit>>);
type LedgeredError = (String, Box<Position>);

/// Where a preparation is cancelled into its cleanup.
#[derive(Clone, Copy, Debug)]
enum Cancel {
    /// After this many steps.
    After(usize),
    /// At the first boundary the condition holds of: an arena relocating,
    /// which cleanup then drains one element per unit, as its term charges;
    /// settled, it is discarded in one.
    Draining(fn(&Position) -> bool),
}

/// Whether `arena` is relocating at least `least` elements.
fn relocates(arena: StoragePosition, least: usize) -> bool {
    arena.stage == StorageStage::Relocating && arena.relocating_remaining >= least
}

/// Every arena a preparation holds at `position`: its nine, and its text
/// continuation's two once initialized.
fn arenas(position: &Position) -> impl Iterator<Item = StoragePosition> {
    let text = position
        .normalization
        .map(|text| [text.characters, text.ordering_state.scratch]);
    [
        position.frames,
        position.bytes,
        position.gaps,
        position.maps,
        position.cursor_storage,
        position.window_storage,
        position.dynamic.entry_storage,
        position.dynamic.merge_storage,
        position.dynamic.bitmap_storage,
    ]
    .into_iter()
    .map(|held| held.arena)
    .chain(text.into_iter().flatten())
}

/// How many of the preparation's arenas, and its text continuation's, a
/// cancellation would drain one element per unit: relocating, or relocated
/// and not yet settled. `PreparationTerms` charges its peak, and its
/// cleanup's drain, for at most one; every attribution run checks it at
/// every boundary ([`ledgered`]).
fn draining(position: &Position) -> usize {
    arenas(position)
        .filter(|arena| {
            matches!(
                arena.stage,
                StorageStage::Relocating | StorageStage::Relocated
            )
        })
        .count()
}

/// `source` prepared under a ledgered policy, then, when `cleanup`,
/// cancelled where it says and its cleanup stepped to `Done`: the policy,
/// the source's shape and the published plan, held for the check. The
/// preparation and its cleanup each run within the bound of the source's
/// shape. A source the walk rejects has no shape, so it never becomes an
/// attribution run.
fn ledgered(source: &dyn Schema, cleanup: Option<Cancel>) -> Result<LedgeredPlan, LedgeredError> {
    let mut policy = Ledgered::new();
    let mut preparation = Preparation::<places::Permit, ()>::new(source);
    let failed = |what: &str, preparation: &Preparation<'_, places::Permit, ()>| {
        (what.to_string(), Box::new(preparation.position()))
    };
    let shape = Shape::of(source, &mut Limits::unlimited())
        .map_err(|error| failed(&format!("shape: {error:?}"), &preparation))?;
    let bound = prepare_bound::<places::Permit, (), ()>(shape)
        .map_err(|error| failed(&format!("bound: {error:?}"), &preparation))?;
    let mut steps = 0usize;
    let plan = within("ledgered preparation", bound, || {
        let position = preparation.position();
        let relocating = draining(&position);
        if relocating > 1 {
            return ControlFlow::Break(Err((
                format!("{relocating} arenas staging or relocating at once"),
                Box::new(position),
            )));
        }
        let cancelled = match cleanup {
            Some(Cancel::After(after)) => after == steps,
            Some(Cancel::Draining(condition)) => condition(&position),
            None => false,
        };
        if cancelled {
            return ControlFlow::Break(within("ledgered cleanup", bound, || {
                match preparation.reclaim_step(&mut policy) {
                    Ok(Reclaimed::Done) => ControlFlow::Break(Ok(None)),
                    Ok(_) => ControlFlow::Continue(()),
                    Err(error) => ControlFlow::Break(Err(failed(
                        &format!("cleanup: {error:?}"),
                        &preparation,
                    ))),
                }
            }));
        }
        steps += 1;
        match preparation.step(&mut policy) {
            Ok(Step::Progress) => ControlFlow::Continue(()),
            Ok(Step::Complete(published)) => ControlFlow::Break(Ok(Some(published))),
            Ok(Step::Finished) => {
                ControlFlow::Break(Err(failed("finished without publication", &preparation)))
            }
            Err(error) => ControlFlow::Break(Err(failed(
                &format!("preparation: {error:?}"),
                &preparation,
            ))),
        }
    })?;
    Ok((policy, shape, plan))
}

/// One run of [`ledgered`] as a checked run of `name`.
fn run(
    name: String,
    policy: Ledgered,
    shape: Shape,
    published: bool,
) -> places::Run<PreparationTerms> {
    places::Run {
        name,
        outcome: if published {
            places::Outcome::Published
        } else {
            places::Outcome::Cancelled
        },
        policy,
        terms: PreparationTerms::of::<places::Permit, (), ()>(shape, Phases::BOTH)
            .expect("the terms fit in u64"),
    }
}

#[test]
fn planted_protocol_defect_cannot_become_an_attribution_run() {
    for protocol in InvalidProtocol::ALL {
        let Err((error, position)) = ledgered(&protocol, None) else {
            panic!("planted protocol {protocol:?} accepted as evidence");
        };
        assert!(
            error.contains("PlanMismatch"),
            "{protocol:?}: {error}, {position:?}"
        );
    }
}

/// Under a policy refusing every admission once, a growth's acquisition
/// retains admissions with no block yet: the arena's execution stage stays
/// `Settled`; the retained admissions are the preparation's acquisition
/// custody, read through its one traversal. A map's and a text's
/// preparation each retain a growth's admissions at some boundary, and at
/// most one arena relocates at any boundary ([`draining`]).
#[test]
fn a_refused_growth_retains_its_admissions_as_custody_not_stage() {
    let sources: [(&str, Box<dyn Schema>); 2] = [
        (
            "permuted map",
            Box::new(vec![Pairs(
                (0..64u64).rev().map(|n| (n, vec![n; 4])).collect(),
            )]),
        ),
        (
            "disordered text",
            Box::new(format!("q{}", "\u{301}\u{316}".repeat(64))),
        ),
    ];
    for (name, source) in sources {
        let shape = Shape::of(source.as_ref(), &mut Limits::unlimited()).expect("a shape");
        let bound = prepare_bound::<Reservation, Family, ()>(shape).expect("fits in u64");
        let mut limits = Limits::unlimited().refusing_each();
        let mut preparation = Preparation::<Reservation, Family>::new(source.as_ref());
        let mut staged = 0usize;
        let steps = limits
            .allowed::<()>(bound.steps::<()>().expect("the steps fit"))
            .expect("the allowance fits");
        within_steps(name, steps, || {
            let position = preparation.position();
            let relocating = draining(&position);
            assert!(
                relocating <= 1,
                "{name}: {relocating} arenas relocating at once: {position:?}"
            );
            let mut retained = 0usize;
            let observed = held_of(|sink| preparation.observe_custody(sink), &mut |hold| {
                if matches!(hold.obligation, Obligation::Grant | Obligation::Release) {
                    retained += 1;
                }
            });
            assert_eq!(observed, PermitsObserved::Complete, "{name}");
            if retained > 0 {
                staged += 1;
            }
            match preparation.step(&mut limits) {
                Ok(Step::Complete(_)) => ControlFlow::Break(()),
                Ok(Step::Progress) => ControlFlow::Continue(()),
                Err(error) if error.refused() => ControlFlow::Continue(()),
                other => panic!("{name}: {:?}", other.map(|_| ())),
            }
        });
        assert!(
            staged > 0,
            "{name}: no growth's admissions retained under refusals"
        );
        drop(preparation);
        assert_eq!(limits.live_bytes(), 0, "{name}");
    }
}

/// A hasher whose hash of a `u64` key is the key: each key below the bucket
/// count has its own index as its home bucket, so the layout of a table
/// filled in key order follows from its keys alone.
#[cfg(feature = "custom-std-collections")]
#[derive(Default)]
struct Home(u64);

#[cfg(feature = "custom-std-collections")]
impl core::hash::Hasher for Home {
    fn finish(&self) -> u64 {
        self.0
    }

    /// Bytes other than a `u64`'s, folded in order.
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 << 8) | u64::from(byte);
        }
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = value;
    }
}

/// A witness: its name, its source, and where it is cancelled into its
/// cleanup, if it is.
type WitnessInput = (&'static str, Box<dyn Schema>, Option<Cancel>);
type Witness = (Requirement, WitnessInput);

/// The keys of the bucket witnesses: 200 pairs and the key 255 in 256
/// buckets, each key in its own home bucket (asserted where built).
#[cfg(any(feature = "hashbrown", feature = "custom-std-collections"))]
fn bucket_keys() -> impl Iterator<Item = u64> {
    (0..200u64).chain([255])
}

/// The hashbrown table of the bucket witnesses.
#[cfg(feature = "hashbrown")]
fn hashbrown_buckets() -> Option<Witness> {
    let hash = |pair: &(u64, u64)| pair.0;
    let mut table = hashbrown::HashTable::new();
    for key in bucket_keys() {
        table.insert_unique(key, (key, key), hash);
    }
    assert_eq!(table.num_buckets(), 256);
    for key in bucket_keys() {
        assert_eq!(
            table.get_bucket(key as usize),
            Some(&(key, key)),
            "key {key} is not in its home bucket"
        );
    }
    Some((
        Requirement::Capability(Capability::Hashbrown),
        ("hash table", Box::new(table), None),
    ))
}

#[cfg(not(feature = "hashbrown"))]
fn hashbrown_buckets() -> Option<Witness> {
    None
}

/// The forked standard library's map of the bucket witnesses.
#[cfg(feature = "custom-std-collections")]
fn std_buckets() -> Option<Witness> {
    let map: std::collections::HashMap<u64, u64, std::hash::BuildHasherDefault<Home>> =
        bucket_keys().map(|key| (key, key)).collect();
    assert_eq!(map.num_buckets(), 256);
    for key in bucket_keys() {
        assert_eq!(
            map.get_bucket(key as usize),
            Some((&key, &key)),
            "key {key} is not in its home bucket"
        );
    }
    Some((Requirement::Always, ("std hash map", Box::new(map), None)))
}

#[cfg(not(feature = "custom-std-collections"))]
fn std_buckets() -> Option<Witness> {
    None
}

/// A nested map's 64 reversed entries, each value four of its key: every
/// entry compacted, merged, compared, checked and permuted in place.
fn permuted_map(entries: u64) -> Vec<Pairs<u64, Vec<u64>>> {
    vec![Pairs((0..entries).rev().map(|n| (n, vec![n; 4])).collect())]
}

/// The sources whose preparation charges `place`, each where it is
/// cancelled into its cleanup, if it is: a place without a witness does not
/// compile. One source a place, but for `Buckets`, one per sealed table the
/// build compiles; none only for a place this build never charges.
fn witness(place: PreparationPlace) -> Vec<Witness> {
    let single: WitnessInput = match place {
        PreparationPlace::Instructions
        | PreparationPlace::Pushes
        | PreparationPlace::Frames
        | PreparationPlace::PlanBytes
        | PreparationPlace::Completion => {
            ("integers", Box::new((0..1000u64).collect::<Vec<_>>()), None)
        }
        // An item of one byte per instruction pair: a head per value.
        PreparationPlace::Appends => ("zeros", Box::new(vec![0u64; 1000]), None),
        // Ordered entries: the check passes over every one.
        PreparationPlace::Check => (
            "ordered map",
            Box::new(vec![Pairs((0..64u64).map(|n| (n, vec![n; 4])).collect())]),
            None,
        ),
        PreparationPlace::Gaps | PreparationPlace::OpenMaps => (
            "gaps",
            Box::new((0..300).map(|_| Empty).collect::<Vec<_>>()),
            None,
        ),
        PreparationPlace::Cursors => {
            let mut cursors: Box<dyn Schema> = Box::new(7u64);
            for n in 0..8 {
                cursors = Box::new(Stepped(vec![(n, cursors)]));
            }
            ("deep cursors", cursors, None)
        }
        PreparationPlace::Texts => ("texts", Box::new(vec!["e\u{301}".to_string(); 64]), None),
        PreparationPlace::EntryArena
        | PreparationPlace::Compaction
        | PreparationPlace::Merging
        | PreparationPlace::Comparisons
        | PreparationPlace::Scratch
        | PreparationPlace::Permutation
        | PreparationPlace::Visited => ("permuted map", Box::new(permuted_map(64)), None),
        // Cancelled while its plan's bytes relocate their last growth, so
        // cleanup drains them one per unit, as its term charges: the plan's
        // 594 bytes fill a capacity of 512 and relocate all 512.
        PreparationPlace::Cleanup => (
            "cancelled map",
            Box::new(permuted_map(64)),
            Some(Cancel::Draining(|position| {
                relocates(position.bytes.arena, 512)
            })),
        ),
        PreparationPlace::Buckets => {
            return [hashbrown_buckets(), std_buckets()]
                .into_iter()
                .flatten()
                .collect();
        }
        // Bignums of many digits each: both passes over every digit.
        #[cfg(feature = "num-bigint")]
        PreparationPlace::Digits => (
            "bignums",
            Box::new(vec![num_bigint::BigUint::from(1u8) << 4095usize; 4]),
            None,
        ),
        // No bignum is encoded where bignums are not: nothing charges it.
        #[cfg(not(feature = "num-bigint"))]
        PreparationPlace::Digits => return Vec::new(),
    };
    vec![(Requirement::Always, single)]
}
