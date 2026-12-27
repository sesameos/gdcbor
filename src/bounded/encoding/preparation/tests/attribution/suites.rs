//! The attribution suites: every place within its term on generated
//! sources, on every engine path with each place's witness, and the merge
//! scratch's retained growth.
use super::{Cancel, ledgered, permuted_map, relocates, run, witness};
use crate::bounded::decode::construction::stable::Held;
use crate::bounded::encoding::fixtures::{Empty, Fields, Pairs, Stepped};
use crate::bounded::encoding::maps::order;
use crate::bounded::encoding::preparation::tests::shape::discovery_cases;
use crate::bounded::encoding::schema::{Instruction, Schema};
use crate::bounded::encoding::shape::{Shape, discovery_bound};
use crate::bounded::encoding::units::PreparationPlace;
use crate::bounded::places::{self, Ledgered};
use crate::bounded::tests::Generator;
use crate::bounded::{Argument, Limits, MajorType, Owned, Place};
use dcbor_record::capabilities::Requirement;

/// A field map with one field, `0`, holding its value.
struct Wrap(Box<dyn Schema>);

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
struct Pair<A, B>(A, B);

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
struct Raw(Vec<u8>);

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

/// A generated source nested at most `depth` deep: integers, texts, bytes,
/// field maps with no field, arrays, unordered maps with their entries in
/// generated order (some keys maps themselves), field maps of one value or
/// of integers, and entry cursors. The keys within one map are distinct, so
/// no canonical collision ends a preparation.
fn generated(generator: &mut Generator, depth: usize) -> Box<dyn Schema> {
    let kinds = if depth == 0 { 4 } else { 9 };
    match generator.below(kinds) {
        0 => Box::new(generator.below(1 << 40)),
        1 => Box::new(generator.text(24)),
        2 => {
            let len = generator.below(100) as usize;
            Box::new(Raw(vec![0x5a; len]))
        }
        3 => Box::new(Empty),
        4 => {
            let len = generator.below(6);
            Box::new(
                (0..len)
                    .map(|_| generated(generator, depth - 1))
                    .collect::<Vec<_>>(),
            )
        }
        5 => {
            let len = generator.below(12);
            let base = generator.below(1000);
            let entries = (0..len)
                .map(|n| {
                    let key: Box<dyn Schema> = if generator.below(4) == 0 {
                        Box::new(Pairs(vec![(base + n, 0u64)]))
                    } else {
                        Box::new(base + (n * 37) % 64 + 64 * n)
                    };
                    (key, generated(generator, depth - 1))
                })
                .collect();
            Box::new(Pairs(entries))
        }
        6 => Box::new(Wrap(generated(generator, depth - 1))),
        7 => {
            let len = generator.below(20);
            Box::new(Fields((0..len).map(|_| generator.below(1 << 20)).collect()))
        }
        _ => {
            let len = generator.below(8);
            let entries = (0..len)
                .rev()
                .map(|n| (n, generated(generator, depth - 1)))
                .collect();
            Box::new(Stepped(entries))
        }
    }
}

/// Every place of a preparation is within its term on generated sources,
/// every fourth cancelled partway into its cleanup; every admission and
/// request is made at some place.
#[test]
fn every_place_of_a_preparation_is_within_its_term_on_generated_sources() {
    let mut generator = Generator::new(0x5eed_0003);
    let mut runs = Vec::new();
    let mut plans = Vec::new();
    for index in 0..300usize {
        let source = generated(&mut generator, 4);
        let cancel = (index % 4 == 0).then_some(Cancel::After(index % 40 + 1));
        let (policy, shape, plan) = ledgered(source.as_ref(), cancel).unwrap_or_else(|failure| {
            panic!("generated {index}, cancelled after {cancel:?}: {failure:?}")
        });
        let name = format!("generated {index}, cancelled after {cancel:?}");
        runs.push(run(name, policy, shape, plan.is_some()));
        plans.push(plan);
    }
    places::check(&runs);
    drop(plans);
}

#[test]
fn retained_merge_scratch_growth_is_bounded_across_short_runs() {
    // Successive maps require scratch runs of 1, 2, 3, then larger sizes:
    // the retained scratch grows geometrically, never capped at a run.
    let source: Vec<_> = [2u64, 4, 6, 10, 18, 34]
        .into_iter()
        .map(|count| Pairs((0..count).rev().map(|key| (key, key)).collect()))
        .collect();
    let (policy, shape, plan) = ledgered(&source, None).expect("an attribution run");
    assert!(plan.is_some());
    let measured = policy.ledger().measured(PreparationPlace::Scratch);
    // The largest merge copies sixteen entries. Its arena grows through
    // capacities 4, 8 and 16, retaining sixteen entries.
    let element = core::mem::size_of::<order::Entry>() as u64;
    let block =
        core::mem::size_of::<Held<Owned<order::Entry, places::Permit>, places::Permit>>() as u64;
    assert_eq!(measured.allocated, (4 + 8 + 16) * element + 3 * block);
    let (cancelled, cancelled_shape, cancelled_plan) =
        ledgered(&source, Some(Cancel::After(1))).expect("an attribution run");
    assert!(
        cancelled_plan.is_none(),
        "cancelled scratch fixture published"
    );
    assert_eq!(cancelled.ledger().total().retained, 0);
    places::check(&[
        run(
            "retained scratch across short runs".into(),
            policy,
            shape,
            true,
        ),
        run(
            "cancelled retained scratch source".into(),
            cancelled,
            cancelled_shape,
            false,
        ),
    ]);
    drop(plan);
}

/// A prepared source: its name, the place it witnesses if any, and where it
/// is cancelled into its cleanup if it is.
struct Source {
    name: String,
    requirement: Requirement,
    witnesses: Option<PreparationPlace>,
    schema: Box<dyn Schema>,
    cancel: Option<Cancel>,
}

/// The engine paths beside the witnesses: long and disordered texts, root
/// and ordered nested maps, keys that are maps or share long prefixes,
/// values holding gaps before long payloads, a field map, deep frames, deep
/// open maps, a wide entry cursor.
fn engine_paths() -> Vec<(&'static str, Box<dyn Schema>)> {
    let mut frames: Box<dyn Schema> = Box::new(7u64);
    for _ in 0..100 {
        frames = Box::new(vec![frames]);
    }
    let mut maps: Box<dyn Schema> = Box::new(7u64);
    for _ in 0..8 {
        maps = Box::new(Wrap(maps));
    }
    vec![
        ("text", Box::new("x".repeat(70_000))),
        (
            "disordered text",
            Box::new(format!("q{}", "\u{301}\u{316}".repeat(1024))),
        ),
        ("texts", Box::new(vec!["e\u{301}".to_string(); 64])),
        (
            "gaps",
            Box::new((0..300).map(|_| Empty).collect::<Vec<_>>()),
        ),
        ("integers", Box::new((0..1000u64).collect::<Vec<_>>())),
        (
            "root map",
            Box::new(Pairs((0..200u64).rev().map(|n| (n, n)).collect())),
        ),
        (
            "ordered map",
            Box::new(vec![Pairs((0..64u64).map(|n| (n, vec![n; 4])).collect())]),
        ),
        ("permuted map", Box::new(permuted_map(64))),
        (
            "long keys",
            Box::new(vec![Pairs(
                (0..32u64)
                    .rev()
                    .map(|n| (format!("{}{n:03}", "k".repeat(200)), n))
                    .collect(),
            )]),
        ),
        (
            "map keys",
            Box::new(Pairs(
                (0..16u64)
                    .rev()
                    .map(|n| (Pairs(vec![(n, n), (n + 100, 0)]), vec![Empty, Empty]))
                    .collect(),
            )),
        ),
        (
            "gapped values",
            Box::new(Pairs(
                (0..32u64)
                    .rev()
                    .map(|n| (n, Pair(Empty, Raw(vec![n as u8; 4096]))))
                    .collect(),
            )),
        ),
        ("field map", Box::new(Fields((0..256).collect()))),
        ("deep frames", frames),
        ("deep maps", maps),
        (
            "wide cursor",
            Box::new(Stepped((0..40u64).rev().map(|n| (n, n)).collect())),
        ),
        ("large permuted map", Box::new(permuted_map(512))),
    ]
}

/// Every place a preparation charges is within its term on every engine
/// path, in work, requests, peak and what its plan retains; every admission
/// and request is made at some place; each place's witness charges it; and
/// the shape walk is within each family's planning bound.
#[test]
fn every_place_of_a_preparation_is_within_its_term() {
    let mut sources: Vec<Source> = PreparationPlace::ALL
        .iter()
        .flat_map(|&place| {
            witness(place)
                .into_iter()
                .map(move |(requirement, (name, schema, cancel))| Source {
                    name: format!("{name} ({place:?})"),
                    requirement,
                    witnesses: Some(place),
                    schema,
                    cancel,
                })
        })
        .collect();
    for (name, schema) in engine_paths() {
        sources.push(Source {
            name: name.into(),
            requirement: Requirement::Always,
            witnesses: None,
            schema,
            cancel: None,
        });
    }
    // Cleanup's term charges the most any one arena drains, in values and
    // in bytes apart: the descriptors, 32 bytes each, are the most bytes,
    // cancelled while the reservation before the map's `End` relocates the
    // full arena of 64.
    sources.push(Source {
        name: "cancelled descriptors".into(),
        requirement: Requirement::Always,
        witnesses: None,
        schema: Box::new(permuted_map(64)),
        cancel: Some(Cancel::Draining(|position| {
            relocates(position.dynamic.entry_storage.arena, 64)
        })),
    });
    let mut runs = Vec::new();
    let mut witnesses = Vec::new();
    let mut plans = Vec::new();
    let mut tightness = places::Tightness::new("preparation");
    for source in &sources {
        tightness.requires(&source.name, source.requirement);
        let (policy, shape, plan) = ledgered(source.schema.as_ref(), source.cancel)
            .unwrap_or_else(|failure| panic!("{}: {failure:?}", source.name));
        assert_eq!(
            plan.is_some(),
            source.cancel.is_none(),
            "{}: declared outcome not reached",
            source.name
        );
        if let Some(place) = source.witnesses {
            witnesses.push((runs.len(), place));
        }
        runs.push(run(source.name.clone(), policy, shape, plan.is_some()));
        plans.push(plan);
    }
    places::check(&runs);
    places::witnessed(&runs, &witnesses);
    let derivation = "a reversed unordered map nested in an array: every entry compacted, \
                      merged at every level of its map, compared, checked and permuted in \
                      place, the plan's bytes appended once and held";
    // The preparation's first phase, its shape's walk, against each
    // family's planning bound: one run per discovery witness.
    let mut walks = Vec::new();
    let mut bounds = Vec::new();
    for (requirement, (name, source, families)) in discovery_cases() {
        let mut policy = Ledgered::new();
        Shape::of(source.as_ref(), &mut policy).expect("a witness has a shape");
        let name = format!("discovery {name}");
        tightness.requires(&name, requirement);
        bounds.push((
            name.clone(),
            discovery_bound(&families, &mut Limits::unlimited()).expect("a witness's bound fits"),
        ));
        walks.push(places::Run {
            name,
            outcome: places::Outcome::Published,
            policy,
            terms: (),
        });
    }
    for (name, bound) in &bounds {
        tightness.joint_bound(
            &walks,
            name,
            "discovery",
            *bound,
            places::WORK,
            "one value of one family at a size, its children scalars: every instruction its \
             source answers walked, its texts' bytes scanned and its cursor's moves and \
             inspections stepped, priced from its declared sizes",
        );
    }
    tightness
        // Every place's factor decided by name: a new place must be.
        .places(&runs, &witnesses, |place| match place {
            PreparationPlace::Instructions
            | PreparationPlace::Pushes
            | PreparationPlace::Frames
            | PreparationPlace::Gaps
            | PreparationPlace::OpenMaps
            | PreparationPlace::Cursors
            | PreparationPlace::EntryArena
            | PreparationPlace::PlanBytes
            | PreparationPlace::Appends
            | PreparationPlace::Texts
            | PreparationPlace::Compaction
            | PreparationPlace::Merging
            | PreparationPlace::Comparisons
            | PreparationPlace::Scratch
            | PreparationPlace::Check
            | PreparationPlace::Permutation
            | PreparationPlace::Visited
            | PreparationPlace::Buckets
            | PreparationPlace::Digits
            | PreparationPlace::Completion
            | PreparationPlace::Cleanup => places::Factor::Measured,
        })
        .joint(
            &runs,
            "permuted map (Permutation)",
            places::EVERY,
            derivation,
        )
        .joint(&runs, "large permuted map", places::EVERY, derivation)
        // Every engine path's bound at its own shape, recorded: a term
        // charged for what a source does not have moves a record, as an
        // understated one fails the check above.
        .totals(&runs, places::WORK)
        .finish();
    drop(plans);
}
