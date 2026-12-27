//! The terms [`super::prepare_bound`] sums, each the bound of one place the
//! engine charges, kept apart so each can be checked against that place
//! alone.
//!
//! Each term is charged where the engine charges it:
//!
//! - each instruction: one unit of one value and `MAX_HEAD_LEN` bytes; one
//!   value per node move an entry cursor states for its transition, twice
//!   for the transition that starts it, and one value per presence a source
//!   inspects, each admitted in units of at most a turn's values;
//! - each text's scan, over its bytes, in windows of whole scalars of at
//!   most a quantum, each but the last at least `WINDOW_LEAST` bytes; a text
//!   the quick check proves normal copied as it is, any other initialized,
//!   normalized, encoded, copied in, erased and released;
//! - each bignum's digits read twice, scanned for its length and emitted, and
//!   the quantum they were staged in erased;
//! - each frame pushed, and the frame, gap, open-map, cursor and window
//!   arenas, each holding one more than it uses;
//! - the byte arena of at most the extent and a widest head's gap per map,
//!   every byte appended once, an item cut short at most once per growth;
//! - each unordered-map key and value compacted, each map merged per level
//!   of its own, its keys compared, checked, and when misordered permuted
//!   in place over a bitmap grown from empty and released after it;
//! - cleanup: an interrupted text's continuation's own cleanup; the plan's
//!   bytes and a copied normalized encoding erased; each of the
//!   nine arenas truncated in one unit and released, or the one arena
//!   cancelled while it relocates drained one element per unit, charged at
//!   the most of any arena's elements; the record's transition and the
//!   completion.
use super::{Phases, bucket_work};
use crate::bounded::decode::comparison::COMPARE;
use crate::bounded::decode::initialization::{InitSteps, fields};
use crate::bounded::decode::storage::{Storage, erase_work};
use crate::bounded::encoding::frame::{Frame, MapFrame};
use crate::bounded::encoding::maps::order;
use crate::bounded::encoding::permutation;
use crate::bounded::encoding::preparation::{
    CHECK, COMPACT, COMPLETE, CURSOR_BYTES, GAP, MOVE, cursor_drain,
};
use crate::bounded::encoding::shape::{Shape, levels};
use crate::bounded::encoding::units::{
    APPEND, CLEANUP_ERASED, DONE, INDEXED, INSPECTED, MOVED, PLAN_TRANSITION, PUSH,
    PreparationPlace, TEXT_WINDOW, WINDOW_LEAST,
};
use crate::bounded::encoding::window::WindowPart;
use crate::bounded::text_cursor::{self, TextContinuation};
use crate::bounded::{
    BoundedError, Growth, MAX_HEAD_LEN, Origin, Place, Places, RELEASED, ResourceBound, TURN,
    WriteWork, add, mul, storage_growth, widen,
};
use core::mem::size_of;

/// The arenas a preparation's cleanup releases: frames, open maps, bytes,
/// gaps, cursors, window parts, entries, the ordering scratch and the
/// bitmap.
const ARENAS: u64 = 9;

/// The per-place terms of a preparation, and its composed peak.
pub(in crate::bounded::encoding) struct PreparationTerms {
    terms: [ResourceBound; PreparationPlace::ALL.len()],
    /// The most the preparation holds at once. The engine's phases exclude
    /// one another: an arena that grows relocates in turns of its own; a
    /// text is normalized only when nothing is staged, pending or copied;
    /// its encoding is held only while it is copied into the plan; a map's
    /// visited bitmap exists only within its permutation; and every arena
    /// but the bitmap keeps its capacity until cleanup, which allocates
    /// nothing. So the peak is every kept arena's held capacity, and the
    /// largest of: one arena's old allocation beside its new one, a text's
    /// normalization peak, a normalized encoding beside the plan's
    /// relocation, and the bitmap at its own peak. That at most one arena is
    /// ever relocating is checked at every boundary of every attribution run
    /// (`preparation::tests`, `draining`).
    peak: u64,
}

impl PreparationTerms {
    /// The terms of the `phases` of a preparation with permits of `P` whose
    /// retained credit settles into origins of `O`. Both passes traverse the
    /// source by the same units, so every traversal place is charged once
    /// per pass; the passes share every traversal arena; what only the plan
    /// pass does is charged only with it.
    #[expect(
        clippy::too_many_lines,
        reason = "one term per place, each next to the derivation of what it charges"
    )]
    pub(in crate::bounded::encoding) fn of<P, O: Origin, R>(
        shape: Shape,
        phases: Phases,
    ) -> Result<Self, BoundedError<R>> {
        let Shape {
            instructions,
            // Counted into the bucket cursor's term (`bucket_work`).
            bucket_tables: _,
            buckets: _,
            bucket_entries: _,
            depth,
            maps,
            unordered,
            entries,
            widest,
            merge_levels,
            merges,
            extent,
            key_merges,
            payloads,
            payload_probes,
            largest_payload,
            unordered_depth,
            texts,
            text_bytes,
            longest_text,
            normalization,
            inspected,
            moves,
            bignums,
            digits,
        } = shape;
        // The source's own key and payload bytes, each capped by what any
        // source of its extent and unordered nesting has.
        let probes = levels(widest)?;
        let cap = mul(unordered_depth, extent)?;
        let probed = mul(probes, cap)?;
        let key_merges = key_merges.min(probed);
        let payloads = payloads.min(cap);
        let payload_probes = payload_probes.min(probed);
        let largest_payload = largest_payload.min(extent);
        // Frames, open maps and open entry cursors: at most one per frame,
        // and the arena holds one more than it uses.
        let held = add(depth, 1)?;
        let appended = shape.appended()?;
        // Each growth of the plan's arena cuts at most one item short.
        let growths = add(u64::from(appended.max(1).ilog2()), 2)?;
        // An instruction appends at most one item; a bignum its tag, its
        // byte string's head and a quantum of bytes per unit of digits.
        let items = add(instructions.min(appended), mul(bignums, 3)?)?;
        let children = mul(entries, 2)?;
        let entry = widen(size_of::<order::Entry>())?;
        let bitmap = add(payloads.div_ceil(8), unordered)?;
        let largest = largest_payload.div_ceil(8);
        let bitmap_growths = add(u64::from(largest.max(1).ilog2()), 2)?;
        let overflow = || BoundedError::Overflow;
        // An arena of at most `elements` of `size` bytes: each relocated
        // element one unit of its bytes, each growth's writes, and the
        // releases its growths admit; what it holds once published when
        // `published`; and its growth, which the joint peak composes.
        let arena = |elements: u64, size: u64, published: bool| {
            let (growth, growing) = storage_growth::<R>(elements, size)?;
            let work =
                WriteWork::checked_sequence(&[growing, growth.released()?]).ok_or_else(overflow)?;
            let term = ResourceBound::of_work(work).checked_add(ResourceBound {
                allocated: growth.allocated,
                peak: growth.peak,
                retained: growth.held,
                ..ResourceBound::default()
            });
            let term = if published {
                term
            } else {
                term.and_then(|term| term.checked_followed_by(ResourceBound::default()))
            };
            Ok::<_, BoundedError<R>>((term.ok_or_else(overflow)?, growth))
        };
        let work = ResourceBound::of_work;
        let step = |count: u64| Storage::<u8, (), ()>::step_work::<R>(count);
        let passes = phases.passes();
        let planned = |term: ResourceBound| {
            if phases.plan {
                term
            } else {
                ResourceBound::default()
            }
        };
        let mut terms = [ResourceBound::default(); PreparationPlace::ALL.len()];
        let mut set = |place: PreparationPlace, term: ResourceBound| {
            terms[place as usize] = term;
        };
        set(
            PreparationPlace::Instructions,
            work(
                WriteWork::checked_sequence(&[
                    INDEXED.times(mul(instructions, passes)?)?,
                    MOVED.over(0, mul(moves, passes)?)?,
                    INSPECTED.over(0, mul(inspected, passes)?)?,
                ])
                .ok_or_else(overflow)?,
            ),
        );
        set(
            PreparationPlace::Buckets,
            work(
                bucket_work::<R>(shape)?
                    .checked_times(passes)
                    .ok_or_else(overflow)?,
            ),
        );
        #[cfg(feature = "num-bigint")]
        let digits_work = {
            let pass = crate::bounded::bigint::digits_work::<R>(digits, bignums)?;
            let erased = crate::bounded::bigint::erasures_work::<R>(bignums)?;
            WriteWork::checked_sequence(&[pass, pass, erased]).ok_or_else(overflow)?
        };
        #[cfg(not(feature = "num-bigint"))]
        let digits_work = {
            let _ = (digits, bignums);
            WriteWork::default()
        };
        // The measurement counts a bignum's digits without reading them.
        set(PreparationPlace::Digits, planned(work(digits_work)));
        set(
            PreparationPlace::Pushes,
            work(PUSH.times(mul(add(add(instructions, entries)?, 1)?, passes)?)?),
        );
        let (frames, frames_growth) = arena(held, widen(size_of::<Frame<'static>>())?, false)?;
        set(PreparationPlace::Frames, frames);
        let (gaps, gaps_growth) = arena(add(maps, 1)?, widen(size_of::<(usize, usize)>())?, true)?;
        set(PreparationPlace::Gaps, gaps);
        let (open_maps, open_maps_growth) =
            arena(held, widen(size_of::<MapFrame<'static>>())?, false)?;
        set(PreparationPlace::OpenMaps, open_maps);
        let (cursors, cursors_growth) = arena(held, widen(CURSOR_BYTES)?, false)?;
        // Each cursor retains two whole-element window parts; growth
        // rounding applies to the part count, entry cursors' empty pairs
        // included.
        let window_parts = mul(held, 2)?;
        let (window_arena, windows_growth) =
            arena(window_parts, widen(size_of::<WindowPart<O>>())?, false)?;
        set(
            PreparationPlace::Cursors,
            cursors.checked_add(window_arena).ok_or_else(overflow)?,
        );
        let (descriptors, descriptors_growth) = arena(add(entries, 1)?, entry, false)?;
        set(PreparationPlace::EntryArena, descriptors);
        // The measurement settles the plan's arena and never grows it.
        // Its bytes are payload: each growth erases the ones it moves behind
        // it (`payload_growth`).
        let (plan, plan_growth) = if phases.plan {
            let (term, growth) = arena(add(appended, 1)?, 1, true)?;
            let erased = work(WriteWork::new(0, growth.copied));
            (erased.checked_then(term).ok_or_else(overflow)?, growth)
        } else {
            (ResourceBound::default(), Growth::default())
        };
        set(PreparationPlace::PlanBytes, plan);
        set(
            PreparationPlace::Appends,
            planned(work(APPEND.covering(appended, add(items, growths)?)?)),
        );
        // Each text's scan in windows of at least `WINDOW_LEAST` bytes but
        // its last: all of them in at most `floor(text_bytes / WINDOW_LEAST)
        // + texts`, once per pass. Then, for a text the quick check leaves
        // unproven, its continuation initialized again, field by field, its
        // normalization, its publication and its encoding's release.
        let text_windows = add(text_bytes / WINDOW_LEAST, texts)?;
        let scanned = WriteWork::new(mul(text_windows, TEXT_WINDOW.values())?, text_bytes);
        let measured_texts = if phases.measure {
            scanned
        } else {
            WriteWork::default()
        };
        let per_text = |work: WriteWork| work.checked_times(texts).ok_or_else(overflow);
        // Each text's encoding erased once copied: together at most the
        // parts' bytes any text of all their bytes has, and a head each.
        let encodings = add(
            text_cursor::TextShape::worst(text_bytes)?.part_bytes,
            mul(texts, widen(MAX_HEAD_LEN)?)?,
        )?;
        let texts_work = WriteWork::checked_sequence(&[
            erase_work(encodings, texts)?,
            scanned,
            per_text(fields::<TextContinuation<(), P, O>, R>(
                TextContinuation::<(), P, O>::INIT_STEPS,
            )?)?,
            normalization.work(),
            per_text(text_cursor::publication::<P, R>()?)?,
            per_text(text_cursor::output_release::<P, R>()?)?,
        ])
        .ok_or_else(overflow)?;
        // Each text's storage released before the next and the last before
        // the preparation completes.
        let normalized = planned(
            ResourceBound::of_work(texts_work)
                .checked_add(ResourceBound {
                    allocated: normalization.allocated,
                    peak: normalization.peak,
                    retained: normalization.retained,
                    ..ResourceBound::default()
                })
                .and_then(|texts| texts.checked_followed_by(ResourceBound::default()))
                .ok_or_else(overflow)?,
        );
        set(
            PreparationPlace::Texts,
            work(measured_texts)
                .checked_then(normalized)
                .ok_or_else(overflow)?,
        );
        // Each key and value compacted; the measurement marks each key's
        // and value's end in one unit each. The tail a compaction cuts is
        // the gaps it removed, each at most a widest head and removed once:
        // its erasure's last window is the truncation's own unit, so its
        // other windows are at most one per map.
        let compacted = planned(work(
            WriteWork::checked_sequence(&[
                WriteWork::new(maps, mul(maps, widen(MAX_HEAD_LEN)?)?),
                COMPACT.times(mul(children, 2)?)?,
                step(mul(children, 2)?)?,
                MOVE.covering(payloads, add(children, maps)?)?,
                GAP.times(maps)?,
            ])
            .ok_or_else(overflow)?,
        ));
        let marked = if phases.measure {
            COMPACT.times(children)?
        } else {
            WriteWork::default()
        };
        set(
            PreparationPlace::Compaction,
            work(marked).checked_then(compacted).ok_or_else(overflow)?,
        );
        // Each map's merge: per level of its own every entry copied into the
        // scratch and written back, up to two steps per entry, five per
        // level, two to finish.
        set(
            PreparationPlace::Merging,
            planned(work(
                WriteWork::checked_sequence(&[
                    order::MERGE_MOVE.times(mul(merges, 3)?)?,
                    order::MERGE_STEP.times(add(
                        add(mul(merges, 2)?, mul(merge_levels, 5)?)?,
                        mul(unordered, 2)?,
                    )?)?,
                ])
                .ok_or_else(overflow)?,
            )),
        );
        set(
            PreparationPlace::Comparisons,
            planned(work(
                COMPARE.covering(key_merges, add(merges, merge_levels)?)?,
            )),
        );
        let (scratch, scratch_growth) = if phases.plan {
            arena(add(entries, 1)?, entry, false)?
        } else {
            (ResourceBound::default(), Growth::default())
        };
        set(PreparationPlace::Scratch, scratch);
        set(
            PreparationPlace::Check,
            planned(work(CHECK.times(add(entries, unordered)?)?)),
        );
        set(
            PreparationPlace::Permutation,
            planned(work(
                WriteWork::checked_sequence(&[
                    permutation::OFFSET.times(add(entries, unordered)?)?,
                    permutation::FILL.covering(bitmap, add(mul(unordered, 2)?, bitmap_growths)?)?,
                    permutation::SCAN.times(add(
                        add(payloads.div_ceil(permutation::SCAN.cap()), payloads)?,
                        unordered,
                    )?)?,
                    permutation::LOOKUP.times(payload_probes)?,
                    permutation::MOVE.times(payloads)?,
                    step(unordered)?,
                    Storage::<u8, (), ()>::cleanup_work(true)?
                        .checked_times(unordered)
                        .ok_or_else(overflow)?,
                    permutation::PERMUTED.times(unordered)?,
                ])
                .ok_or_else(overflow)?,
            )),
        );
        // Each misordered map's bitmap of its own payload's `b` bytes grown
        // from empty and released before the next map's: under `2b` bytes
        // relocated and `3b` requested; one bitmap held at a time.
        let visited = if phases.plan {
            arena(add(largest, 1)?, 1, false)?.1.peak
        } else {
            0
        };
        let bitmap_grown = mul(unordered, bitmap_growths)?;
        let bitmap_work = WriteWork::checked_sequence(&[
            WriteWork::new(mul(bitmap, 2)?, mul(bitmap, 2)?),
            Storage::<u8, (), ()>::growth_work(bitmap_grown)?,
            RELEASED.times(mul(bitmap_grown, 2)?)?,
        ])
        .ok_or_else(overflow)?;
        set(
            PreparationPlace::Visited,
            planned(
                ResourceBound::of_work(bitmap_work)
                    .checked_add(ResourceBound {
                        allocated: add(mul(bitmap, 3)?, mul(bitmap_grown, TURN.bytes)?)?,
                        peak: visited,
                        ..ResourceBound::default()
                    })
                    .ok_or_else(overflow)?,
            ),
        );
        let completed = WriteWork::checked_sequence(&[
            step(unordered)?,
            COMPLETE.times(unordered)?,
            DONE.times(1)?,
        ])
        .ok_or_else(overflow)?;
        let measured_completion = if phases.measure {
            completed
        } else {
            WriteWork::default()
        };
        let planned_completion = if phases.plan {
            WriteWork::checked_sequence(&[completed, order::RESET.times(unordered)?])
                .ok_or_else(overflow)?
        } else {
            WriteWork::default()
        };
        set(
            PreparationPlace::Completion,
            work(
                WriteWork::checked_sequence(&[measured_completion, planned_completion])
                    .ok_or_else(overflow)?,
            ),
        );
        // A text's normalized encoding, copied into the plan while the plan
        // relocates: the two concurrent.
        let output = if texts == 0 {
            0
        } else {
            text_cursor::output_len(longest_text)?
        };
        // Cleanup: the window arena holds types that drop, so it drains one
        // part per unit whatever its stage; the plan's bytes and a copied
        // normalized encoding are payload, erased a quantum per unit; every
        // other arena is plain data,
        // discarded in one unit when settled, drained per element while it
        // relocates, which at most one does at a time: charged at the most
        // of any one arena's elements.
        let window_drains = Storage::<WindowPart<O>, (), O>::element_work(window_parts)?;
        let drained = [
            Storage::<Frame<'static>, (), ()>::element_work(held)?,
            Storage::<MapFrame<'static>, (), ()>::element_work(held)?,
            Storage::<u8, (), ()>::element_work(add(appended, 1)?)?,
            Storage::<(usize, usize), (), ()>::element_work(add(maps, 1)?)?,
            cursor_drain(held)?,
            Storage::<order::Entry, (), ()>::element_work(add(entries, 1)?)?,
            Storage::<permutation::Visited, (), ()>::element_work(add(largest, 1)?)?,
        ]
        .into_iter()
        .fold(ResourceBound::default(), |most, arena| {
            most.larger(ResourceBound::of_work(arena))
        })
        .work();
        // A measurement alone admits no cleanup: its drop releases its
        // traversal storage, releases its acquisitions paid for.
        set(
            PreparationPlace::Cleanup,
            planned(work(
                WriteWork::checked_sequence(&[
                    text_cursor::interrupted::<R>(longest_text)?,
                    window_drains,
                    drained,
                    erase_work(add(appended, 1)?, 0)?,
                    erase_work(output, 0)?,
                    step(ARENAS)?,
                    Storage::<u8, (), ()>::cleanup_work(true)?
                        .checked_times(ARENAS)
                        .ok_or_else(overflow)?,
                    PLAN_TRANSITION.times(1)?,
                    CLEANUP_ERASED.times(1)?,
                ])
                .ok_or_else(overflow)?,
            )),
        );
        let kept = [
            frames_growth,
            gaps_growth,
            open_maps_growth,
            cursors_growth,
            windows_growth,
            descriptors_growth,
            plan_growth,
            scratch_growth,
        ];
        let storage = |peak: u64| ResourceBound {
            peak,
            ..ResourceBound::default()
        };
        // Every kept arena held at once, one of them growing at a time.
        let growing = Growth::one_growing::<R>(&kept)?;
        let held_all = ResourceBound {
            peak: growing.retained,
            retained: growing.retained,
            ..ResourceBound::default()
        };
        let relocating = plan_growth
            .peak
            .checked_sub(plan_growth.held)
            .ok_or_else(overflow)?;
        let copying = storage(output)
            .checked_add(storage(relocating))
            .ok_or_else(overflow)?;
        // What one other phase adds beside the held arenas, whichever runs.
        let phase = planned(
            storage(normalization.peak)
                .larger(copying)
                .larger(storage(visited)),
        );
        let peak = held_all
            .checked_then(phase)
            .map(|beside| growing.larger(beside).peak)
            .ok_or_else(overflow)?;
        Ok(Self { terms, peak })
    }
}

impl Places for PreparationTerms {
    type Place = PreparationPlace;

    fn term(&self, place: PreparationPlace) -> ResourceBound {
        self.terms[place as usize]
    }

    /// Every kept arena at its held capacity, and the largest of what one
    /// phase adds beside them ([`PreparationTerms::peak`]).
    fn peak<R>(&self) -> Result<u64, BoundedError<R>> {
        Ok(self.peak)
    }
}
