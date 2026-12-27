//! The emissions' bound and attribution tests: the borrowed writer, the
//! owned write and publication in place, over one segment routine.
import_stdlib!();

#[cfg(feature = "std")]
use super::EmitPlace;
use super::{EmitTerms, emit_bound, encoded_released, owned_emit_bound, publish_bound};
#[cfg(feature = "std")]
use crate::bounded::Place;
use crate::bounded::encoding::fixtures::{Empty, Pairs};
use crate::bounded::encoding::schema::{Instruction, Schema};
use crate::bounded::encoding::shape::Shape;
use crate::bounded::encoding::{Preparation, Prepared, prepare_bound};
#[cfg(feature = "std")]
use crate::bounded::places::{self, Factor, Ledgered, Run, STORAGE, WORK};
use crate::bounded::{
    Allocator, Argument, BoundedError, Encoded, Family, Limits, MajorType, Places, Reservation,
    Step, within,
};
use core::ops::ControlFlow;

/// One of the three emissions sharing the segment routine.
#[derive(Clone, Copy, Debug)]
enum Emission {
    /// A [`Writer`] into a borrowed destination.
    Written,
    /// [`Prepared::encode_owned`]: the destination's initialization, then
    /// the write.
    Owned,
    /// [`Prepared::publish`]: the plan's bytes moved over its gaps in place,
    /// the tail they leave erased, then the gap records released.
    Published,
}

const EMISSIONS: [Emission; 3] = [Emission::Written, Emission::Owned, Emission::Published];

/// `source`'s plan, prepared under an unlimited policy.
fn planned(source: &dyn Schema) -> Prepared<Reservation> {
    let shape = Shape::of(source, &mut Limits::unlimited()).expect("a fixture has a shape");
    // The preparation runs under `Limits`, whose held credit settles into
    // its `Family`: the bound is of that origin's custody.
    let bound = prepare_bound::<Reservation, Family, ()>(shape)
        .expect("the bound of a fixture fits in u64");
    let mut limits = Limits::unlimited();
    let mut preparation = Preparation::new(source);
    within("preparation", bound, || {
        match preparation
            .step(&mut limits)
            .expect("an unlimited preparation")
        {
            Step::Progress => ControlFlow::Continue(()),
            Step::Complete(plan) => ControlFlow::Break(plan),
            Step::Finished => unreachable!("preparation finished without a plan"),
        }
    })
}

/// What an emission of a plan depends on: its encoded length, and the bytes
/// its gaps omit.
#[derive(Clone, Copy)]
struct Extent {
    len: u64,
    omitted: u64,
}

/// `plan` emitted by `emission` under `budget`: its extent, the bytes
/// emitted, and the encoding an owned emission publishes, its storage and
/// permit still held, which only that emission allocates.
fn emit<A: Allocator>(
    plan: Prepared<Reservation>,
    emission: Emission,
    budget: &mut A,
) -> (Extent, Vec<u8>, Option<Encoded<A::Permit>>)
where
    A::Refusal: core::fmt::Debug,
{
    let len = plan.len() as u64;
    let extent = Extent {
        len,
        omitted: plan.omitted() as u64,
    };
    let (bytes, held) = match emission {
        Emission::Written => {
            let bound = emit_bound::<()>(len).expect("the bound of a plan fits in u64");
            let mut bytes = vec![0; plan.len()];
            let mut writer = plan.writer(&mut bytes);
            within("emission", bound, || match writer.step(budget) {
                Ok(Step::Progress) => ControlFlow::Continue(()),
                Ok(Step::Complete(())) => ControlFlow::Break(()),
                other => panic!("emission failed: {other:?}"),
            });
            (bytes, None)
        }
        Emission::Owned => match plan.encode_owned(budget) {
            Ok(encoded) => (encoded.as_ref().to_vec(), Some(encoded)),
            Err(error) => panic!("emission failed: {error:?}"),
        },
        Emission::Published => match plan.publish(budget) {
            Ok(encoded) => (encoded.as_ref().to_vec(), None),
            Err(error) => panic!("emission failed: {error:?}"),
        },
    };
    (extent, bytes, held)
}

/// The terms `emission` of a plan of `extent` under a policy granting
/// permits of `P` is checked against: only an owned emission's include its
/// output, and only a publication's its tail's erasure.
fn terms<P>(extent: Extent, emission: Emission) -> EmitTerms {
    match emission {
        Emission::Owned => EmitTerms::owned::<P, ()>(extent.len),
        Emission::Written => EmitTerms::of::<()>(extent.len),
        Emission::Published => EmitTerms::published::<()>(extent.len, extent.omitted),
    }
    .expect("the terms of a plan fit in u64")
}

/// The integer pairs of a root map, `0..count`, each its own value.
fn root_map(count: u64) -> Pairs<u64, u64> {
    Pairs((0..count).map(|n| (n, n)).collect())
}

/// Long payloads, many gaps, unordered maps at the root and nested are each
/// emitted by every emission within its terms, the same bytes by each, every
/// byte reported exactly once by the segments, every byte a publication's
/// gaps omitted erased exactly once, and nothing requested but an
/// owned emission's output, requested once at exactly the encoding's length,
/// held with the encoding and released with it.
#[test]
fn the_emission_bound_covers_every_plan_shape() {
    let text = "x".repeat(70_000);
    let maps: Vec<Empty> = (0..300).map(|_| Empty).collect();
    let pairs = root_map(200);
    let nested = vec![Pairs(vec![(1u64, 2u64), (0, 3)]), Pairs(Vec::new())];
    for source in [&text as &dyn Schema, &maps, &pairs, &nested] {
        let mut emitted = Vec::new();
        for emission in EMISSIONS {
            let mut budget = Limits::unlimited();
            let (extent, bytes, held) = emit(planned(source), emission, &mut budget);
            let len = extent.len;
            let used = budget.used();
            let bound = terms::<Reservation>(extent, emission)
                .bound::<()>()
                .unwrap();
            let public = match emission {
                Emission::Owned => owned_emit_bound::<Reservation, ()>(len),
                Emission::Written => emit_bound::<()>(len),
                Emission::Published => publish_bound::<()>(len, extent.omitted),
            };
            assert_eq!(public, Ok(bound), "{emission:?}: its public bound");
            assert!(
                bound.work().covers(&used),
                "{emission:?}: {used:?} exceeds {bound:?}"
            );
            let released = encoded_released::<Reservation>().bytes();
            let (beside, output, requests) = match emission {
                Emission::Owned => (len + released, len, 1),
                Emission::Published => (extent.omitted, 0, 0),
                Emission::Written => (0, 0, 0),
            };
            assert_eq!(
                used.bytes,
                len + beside,
                "{emission:?}: every byte is reported once"
            );
            assert_eq!(
                (
                    budget.requests(),
                    budget.requested_bytes(),
                    budget.live_bytes()
                ),
                (requests, output, output),
                "{emission:?}: only an owned output is requested, and held"
            );
            assert_eq!(held.is_some(), requests == 1);
            drop(held);
            assert_eq!(budget.live_bytes(), 0, "{emission:?}: released with it");
            assert_eq!(bytes.len() as u64, len);
            emitted.push(bytes);
        }
        assert!(
            emitted.windows(2).all(|pair| pair[0] == pair[1]),
            "the emissions disagree"
        );
    }
    assert_eq!(emit_bound::<()>(u64::MAX), Err(BoundedError::Overflow));
}

/// Publication in place leaves nothing past the encoding in the allocation
/// it keeps: the tail its bytes moved from is erased, each window refused
/// once with nothing moved.
#[test]
fn publication_erases_the_tail_its_bytes_moved_from() {
    // Each map's gap omits eight bytes; the byte string after them all is
    // payload moved over every gap, so the tail it leaves is payload.
    struct Source(Vec<Empty>, crate::ByteString);
    impl Schema for Source {
        fn instruction(&self, index: usize) -> Instruction<'_> {
            let count = self.0.len();
            match index {
                0 => Instruction::Head(MajorType::Array, Argument::Shortest(count as u64 + 1)),
                at if at <= count => Instruction::Child(&self.0[at - 1]),
                at if at == count + 1 => Instruction::Child(&self.1),
                _ => Instruction::End,
            }
        }
    }
    let source = Source(
        (0..40).map(|_| Empty).collect(),
        crate::ByteString::from(vec![0x5a; 400]),
    );
    let mut plan = planned(&source);
    let (len, held) = (plan.len(), plan.len() + plan.omitted());
    assert!(plan.omitted() > 2 * 64, "the tail spans several windows");
    let mut budget = Limits::unlimited();
    let mut position = super::EmitPosition::default();
    let bound = publish_bound::<()>(len as u64, plan.omitted() as u64).unwrap();
    let encoded = within("publication", bound, || {
        let before = position;
        budget.refuse_next();
        assert!(matches!(
            plan.publish_step(&mut position, &mut budget),
            Err(BoundedError::Refused(_))
        ));
        budget.clear_refusal();
        assert_eq!(position, before, "a refused unit moved the publication");
        match plan
            .publish_step(&mut position, &mut budget)
            .expect("an unlimited publication")
        {
            Step::Complete(encoded) => ControlFlow::Break(encoded),
            Step::Progress => ControlFlow::Continue(()),
            Step::Finished => unreachable!("a publication completes before it finishes"),
        }
    });
    let bytes = encoded.as_ref();
    assert_eq!(bytes.len(), len);
    assert!(bytes.ends_with(&[0x5a; 400]));
    let start = bytes.as_ptr();
    for at in len..held {
        // SAFETY: the encoding keeps the plan's allocation, whose first
        // `held` bytes the plan initialized; they are only read, while the
        // encoding that owns them is held.
        assert_eq!(unsafe { start.add(at).read_volatile() }, 0, "byte {at}");
    }
}

/// A source whose plan's emission charges `place`, maximizing it, and the
/// emission that charges it: a place without a witness does not compile. A
/// plan of empty maps passes a gap before every head byte, the most
/// boundaries per byte a plan can have; written to a caller's own storage,
/// every byte is also initialized and its whole length requested.
#[cfg(feature = "std")]
fn witness(place: EmitPlace) -> (Box<dyn Schema>, Emission) {
    match place {
        EmitPlace::Bytes
        | EmitPlace::Boundaries
        | EmitPlace::Initialization
        | EmitPlace::Output => (
            Box::new((0..4096).map(|_| Empty).collect::<Vec<_>>()),
            Emission::Owned,
        ),
        // A gap of eight bytes before every one-byte head: the most a
        // plan's bytes omit.
        EmitPlace::Erasure => (
            Box::new((0..4096).map(|_| Empty).collect::<Vec<_>>()),
            Emission::Published,
        ),
        EmitPlace::Completion => (Box::new("x".repeat(70_000)), Emission::Published),
    }
}

/// Every place emission charges is within its term on every plan shape and
/// every emission, every admission is made at some place, and each place's
/// witness charges it within its stated factor of its term.
#[cfg(feature = "std")]
#[test]
fn every_place_of_an_emission_is_within_its_term() {
    /// A source's name, the place it witnesses if any, the source and its
    /// emission.
    type Source = (String, Option<EmitPlace>, Box<dyn Schema>, Emission);
    let mut sources: Vec<Source> = EmitPlace::ALL
        .iter()
        .map(|&place| {
            let (source, emission) = witness(place);
            (
                format!("witness of {place:?}"),
                Some(place),
                source,
                emission,
            )
        })
        .collect();
    for emission in EMISSIONS {
        sources.push((
            format!("text, {emission:?}"),
            None,
            Box::new("x".repeat(70_000)),
            emission,
        ));
        sources.push((
            format!("root map, {emission:?}"),
            None,
            Box::new(root_map(200)),
            emission,
        ));
        sources.push((
            format!("nested maps, {emission:?}"),
            None,
            Box::new(vec![Pairs(vec![(1u64, 2u64), (0, 3)]), Pairs(Vec::new())]),
            emission,
        ));
    }
    let mut runs = Vec::new();
    let mut witnesses = Vec::new();
    // Each owned encoding is held until the check: what it retains is
    // checked against its output's retained term.
    let mut held = Vec::new();
    for (name, place, source, emission) in &sources {
        let mut policy = Ledgered::new();
        let (extent, _, encoded) = emit(planned(source.as_ref()), *emission, &mut policy);
        if let Some(place) = place {
            witnesses.push((runs.len(), *place));
        }
        runs.push(Run {
            outcome: places::Outcome::Published,
            name: name.clone(),
            policy,
            terms: terms::<places::Permit>(extent, *emission),
        });
        held.push(encoded);
    }
    places::check(&runs);
    places::witnessed(&runs, &witnesses);
    places::Tightness::new("emission")
        .places(&runs, &witnesses, |place| match place {
            EmitPlace::Bytes | EmitPlace::Boundaries => Factor::Within(2),
            EmitPlace::Erasure
            | EmitPlace::Completion
            | EmitPlace::Initialization
            | EmitPlace::Output => Factor::Within(1),
        })
        .joint(
            &runs,
            "witness of Boundaries",
            WORK,
            "empty maps written to a caller's own storage: every byte initialized, a gap \
             before every head byte, each passed in its own unit and cutting a segment \
             short, the most boundaries a plan's bytes allow",
        )
        .joint(
            &runs,
            "witness of Output",
            STORAGE,
            "a caller-owned output: its whole length requested once, held while it is \
             written and retained by the encoding it publishes, the only storage an \
             emission requests",
        )
        .finish();
    drop(held);
}
