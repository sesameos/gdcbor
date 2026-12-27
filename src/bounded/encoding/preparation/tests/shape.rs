//! The shape walk ([`Shape::of`]) and the discovery bound priced from
//! declared families ([`discovery_bound`]).
import_stdlib!();

#[cfg(feature = "std")]
use crate::bounded::Places;
use crate::bounded::encoding::Tagged;
use crate::bounded::encoding::bounds::measure_bound;
#[cfg(feature = "std")]
use crate::bounded::encoding::bounds::{Phases, PreparationTerms};
use crate::bounded::encoding::fixtures::{Empty, Fields, Moving, Pairs};
use crate::bounded::encoding::schema::Schema;
#[cfg(feature = "std")]
use crate::bounded::encoding::shape::walked_counts;
use crate::bounded::encoding::shape::{Shape, ShapeFamily, discovery_bound};
#[cfg(feature = "std")]
use crate::bounded::encoding::units::PreparationPlace;
#[cfg(feature = "std")]
use crate::bounded::places;
use crate::bounded::text_cursor::{self, TextShape};
use crate::bounded::{
    BoundedError, Capacity, Family, Limits, Reservation, SYMBOLIC_DEPTH, Session, TURN, WriteWork,
};
#[cfg(feature = "hashbrown")]
use dcbor_record::capabilities::Capability;
use dcbor_record::capabilities::Requirement;

/// A walk admits one value per instruction and each text's bytes, counts the
/// source's maps, entries and texts, and refuses what preparation refuses:
/// more than 128 frames.
#[test]
fn a_shape_walk_admits_each_instruction_and_refuses_excess_depth() {
    let source = vec![vec![1u64, 2], vec![]];
    let mut limits = Limits::unlimited();
    let shape = Shape::of(&source, &mut limits).expect("an array has a shape");
    // The outer array: head, two children, end; the first inner array:
    // head, two children, end; each integer: head, end; the empty inner
    // array: head, end.
    assert_eq!(shape.instructions, 4 + 4 + 2 + 2 + 2);
    assert_eq!(shape.depth, 3);
    // 0x82 0x82 0x01 0x02 0x80.
    assert_eq!(shape.extent, 5);
    let measured = measure_bound::<Reservation, Family, ()>(shape).expect("fits in u64");
    assert!(measured.work().covers(&limits.used()));
    assert_eq!(limits.live_bytes(), 0);
    assert!(limits.requested_bytes() > 0);
    assert_eq!(
        (
            shape.bucket_tables,
            shape.maps,
            shape.unordered,
            shape.entries,
            shape.merges,
            shape.unordered_depth,
            shape.texts
        ),
        (0, 0, 0, 0, 0, 0, 0)
    );
    // An unordered map of two entries whose first key is itself an unordered
    // map of one entry, beside a field map holding a text.
    let keys = Pairs(vec![
        (Pairs(vec![(1u64, 2u64)]), "e\u{301}".to_string()),
        (Pairs(Vec::new()), "x".to_string()),
    ]);
    let source: Vec<Box<dyn Schema>> = vec![Box::new(keys), Box::new(Empty)];
    let mut limits = Limits::unlimited();
    let shape = Shape::of(&source, &mut limits).expect("maps have a shape");
    assert_eq!(
        (shape.bucket_tables, shape.buckets, shape.bucket_entries),
        (0, 0, 0)
    );
    assert_eq!(shape.maps, 4);
    assert_eq!(shape.unordered, 3);
    assert_eq!(shape.entries, 3);
    // Two entries merge over two levels, one over one, none over one.
    assert_eq!(shape.widest, 2);
    assert_eq!(shape.merge_levels, 2 + 1 + 1);
    assert_eq!(shape.merges, 2 * 2 + 1);
    // The outer map: its head, the key {1: 2} of three bytes, the text of at
    // most its parts' three bytes and head, the key {} and the text "x". The
    // field map and the array each a head.
    assert_eq!(shape.extent, 1 + (1 + 3 + 4 + 1 + 2) + 1);
    assert_eq!(shape.payloads, (3 + 4 + 1 + 2) + 2);
    assert_eq!(shape.largest_payload, 3 + 4 + 1 + 2);
    assert_eq!(shape.key_merges, (3 + 1) * 2 + 1);
    assert_eq!(shape.payload_probes, (3 + 4 + 1 + 2) * 2 + 2);
    assert_eq!(shape.unordered_depth, 2);
    assert_eq!(shape.texts, 2);
    assert_eq!(shape.longest_text, TextShape::of("e\u{301}"));
    assert_eq!(
        shape.normalization,
        text_cursor::normalization_bound::<()>(TextShape::of("e\u{301}"))
            .expect("fits in u64")
            .checked_followed_by(
                text_cursor::normalization_bound::<()>(TextShape::of("x")).expect("fits in u64")
            )
            .expect("two small texts' normalization bounds fit in u64")
    );
    let measured = measure_bound::<Reservation, Family, ()>(shape).expect("fits in u64");
    assert!(measured.work().covers(&limits.used()));
    assert_eq!(limits.live_bytes(), 0);
    let mut nested: Box<dyn Schema> = Box::new(7u64);
    for _ in 0..SYMBOLIC_DEPTH {
        nested = Box::new(vec![nested]);
    }
    assert_eq!(
        Shape::of(&nested, &mut Limits::unlimited()),
        Err(BoundedError::DepthLimit)
    );
}

/// A walk admits a cursor's stated node moves and a source's inspections in
/// units of at most a turn's values, as the preparation does, and a count of
/// none in no unit.
#[test]
fn a_shape_walk_admits_moves_and_inspections_within_a_turn() {
    for moves in [0u64, 1, 3, 7] {
        let session = Session::new(Capacity::DEFAULT);
        let mut limits = Limits::recorded_unlimited(&session);
        let shape = Shape::of(&Moving(moves), &mut limits).expect("a cursor map has a shape");
        // Twice for the start and the first transition, once for each
        // transition after it: the second entry and the end.
        assert_eq!(shape.moves, 4 * moves, "{moves} moves");
        assert_eq!(shape.inspected, moves, "{moves} moves");
        assert_eq!(shape.entries, 2, "{moves} moves");
        limits.assert_units(TURN);
        assert!(
            !limits
                .calls()
                .iter()
                .any(|call| call.work() == Some(WriteWork::default())),
            "{moves} moves: an empty unit admitted: {:?}",
            limits.calls()
        );
        let measured = measure_bound::<Reservation, Family, ()>(shape).expect("fits in u64");
        assert!(measured.work().covers(&limits.used()), "{moves} moves");
        drop(limits);
        session.finish().unwrap_or_else(|incomplete| {
            panic!("{moves} moves: the walk's recording is incomplete: {incomplete:?}")
        });
    }
}

/// One discovery witness: its name, a source of one family at a size, its
/// children scalars, and the families of its nodes, children included.
pub(super) type DiscoveryInput = (String, Box<dyn Schema>, Vec<ShapeFamily>);
pub(super) type Discovery = (Requirement, DiscoveryInput);

/// A source of every family at its size edges and one interior size, each
/// child a scalar: the family, then a scalar per child.
pub(super) fn discovery_cases() -> Vec<Discovery> {
    let scalars = |count: u64| vec![ShapeFamily::Scalar; count as usize];
    let with = |head: ShapeFamily, children: u64| {
        let mut families = vec![head];
        families.extend(scalars(children));
        families
    };
    let mut cases: Vec<DiscoveryInput> = vec![(
        "scalar".into(),
        Box::new(7u64),
        with(ShapeFamily::Scalar, 0),
    )];
    for len in [0usize, 1, 4096] {
        cases.push((
            format!("bytes of {len}"),
            Box::new(crate::ByteString::from(vec![0x5a; len])),
            with(ShapeFamily::Bytes, 0),
        ));
    }
    for len in [0u64, 1, 64, 65, 1000] {
        cases.push((
            format!("text of {len}"),
            Box::new("x".repeat(len as usize)),
            with(ShapeFamily::Text { bytes: len }, 0),
        ));
    }
    for elements in [0u64, 1, 23, 24, 100] {
        cases.push((
            format!("array of {elements}"),
            Box::new(vec![0u64; elements as usize]),
            with(ShapeFamily::Array { elements }, elements),
        ));
    }
    cases.push((
        "tagged".into(),
        Box::new(Tagged {
            tag: 42,
            value: 7u64,
        }),
        with(ShapeFamily::Tagged, 1),
    ));
    cases.push((
        "wrapped".into(),
        Box::new(Some(7u64)),
        with(ShapeFamily::Wrapped, 1),
    ));
    for fields in [0u64, 1, 5] {
        cases.push((
            format!("field map of {fields}"),
            Box::new(Fields((0..fields).collect())),
            with(ShapeFamily::FieldMap { fields }, fields),
        ));
    }
    for entries in [0u64, 1, 5] {
        cases.push((
            format!("entry map of {entries}"),
            Box::new(Pairs((0..entries).map(|n| (n, n)).collect())),
            with(ShapeFamily::EntryMap { entries }, 2 * entries),
        ));
    }
    // An inspection, then a cursor of two entries stating its moves.
    for moves in [0u64, 1, 3, 7] {
        let mut families = vec![
            ShapeFamily::Inspect { values: moves },
            ShapeFamily::CursorMap { entries: 2, moves },
        ];
        families.extend(scalars(4));
        cases.push((
            format!("cursor of {moves} moves"),
            Box::new(Moving(moves)),
            families,
        ));
    }
    #[cfg(feature = "num-bigint")]
    cases.push((
        "bignum".into(),
        Box::new(num_bigint::BigUint::from(1u8) << 4095usize),
        with(ShapeFamily::Bignum, 0),
    ));
    let cases = cases.into_iter().map(|case| (Requirement::Always, case));
    // A hash table is a case only a build with hashbrown executes.
    #[cfg(feature = "hashbrown")]
    let cases = cases.chain([0u64, 1, 5].map(|entries| {
        let mut table = hashbrown::HashTable::new();
        for key in 0..entries {
            table.insert_unique(key, (key, key), |pair: &(u64, u64)| pair.0);
        }
        let buckets = table.num_buckets() as u64;
        (
            Requirement::Capability(Capability::Hashbrown),
            (
                format!("hash table of {entries}"),
                Box::new(table) as Box<dyn Schema>,
                with(ShapeFamily::BucketMap { buckets, entries }, 2 * entries),
            ),
        )
    }));
    cases.collect()
}

/// Every family's planning bound covers what [`Shape::of`] admits at its
/// size edges and an interior size, its children's families summed beside
/// it, the planning admitting a value per family itself; each family's own
/// bound is the work of [`measure_bound`] of its counts.
#[test]
fn every_familys_discovery_bound_covers_its_walk() {
    for (_, (name, source, families)) in discovery_cases() {
        let mut planning = Limits::unlimited();
        let bound = discovery_bound(&families, &mut planning).expect("a witness's bound fits");
        assert_eq!(
            planning.used(),
            WriteWork::new(families.len() as u64, 0),
            "{name}: planning admitted other than a value per family"
        );
        let mut walking = Limits::unlimited();
        Shape::of(source.as_ref(), &mut walking).expect("a witness has a shape");
        let walk = walking.used();
        assert!(
            bound.work().covers(&walk),
            "{name}: walked {walk:?} beyond its bound {bound:?}"
        );
        assert_eq!(
            families[0].discovery::<()>().expect("fits in u64"),
            measure_bound::<(), Family, ()>(families[0].shape::<()>().expect("fits in u64"))
                .expect("fits in u64")
                .work(),
            "{name}: a family's bound is not measure_bound of its counts"
        );
    }
}

/// Planted control: a measurement bound undercounting a text by one byte is
/// refused at its `Texts` place by the witness of every text of at least one
/// byte: the place the measurement's text scan charges, checked apart from
/// the traversal arenas' terms beside it, whose slack would otherwise hide
/// the undercount.
#[cfg(feature = "std")]
#[test]
fn an_undercounted_text_family_fails_its_witness() {
    let undercounted = |families: &[ShapeFamily]| -> WriteWork {
        let mut declared = Shape::default();
        for family in families {
            let family = match *family {
                ShapeFamily::Text { bytes } if bytes > 0 => ShapeFamily::Text { bytes: bytes - 1 },
                other => other,
            };
            declared = walked_counts::<()>(declared, family.shape::<()>().expect("fits"))
                .expect("fits in u64");
        }
        PreparationTerms::of::<places::Permit, (), ()>(declared, Phases::MEASURE)
            .expect("a witness's terms fit")
            .term(PreparationPlace::Texts)
            .work()
    };
    let mut refused = 0;
    for (_, (name, source, families)) in discovery_cases() {
        let Some(ShapeFamily::Text { bytes }) = families.first().copied() else {
            continue;
        };
        if bytes == 0 {
            continue;
        }
        let mut policy = places::Ledgered::new();
        Shape::of(source.as_ref(), &mut policy).expect("a witness has a shape");
        let scanned = policy.ledger().measured(PreparationPlace::Texts).work();
        assert!(
            !undercounted(&families).covers(&scanned),
            "{name}: an undercounted Texts term covered its scan"
        );
        refused += 1;
    }
    assert!(refused > 0, "no text witness of a byte or more");
}
