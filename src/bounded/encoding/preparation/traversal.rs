//! One unit of the traversal: work already pending (staged bytes, a
//! payload, a normalized text, a bignum, an inspection, a text, a child),
//! then an unordered map's own work, then the next instruction
//! (`dispatch`). Pending work is taken before any arena is reserved, so a
//! unit never mixes the two.
use super::Preparation;
use crate::bounded::boundary::{Bound, Predicate};
use crate::bounded::decode::construction::stable::QUANTUM;
use crate::bounded::decode::initialization::InitSteps;
use crate::bounded::decode::storage::Storage;
use crate::bounded::encoding::frame::Frame;
use crate::bounded::encoding::plan::Completed;
use crate::bounded::encoding::shape::Measurement;
use crate::bounded::encoding::units::{APPEND, INSPECTED, PUSH, PreparationPlace, UNIT_VALUES};
use crate::bounded::text_cursor::{self, TextContinuation};
use crate::bounded::{
    Allocator, Argument, BoundedError, BoundedResult, MajorType, Origin, SYMBOLIC_DEPTH, Step, at,
    item_len, widen,
};

impl<'a, P, O: Origin> Preparation<'a, P, O> {
    /// One unit of preparation, measuring when `measurement` is given: the
    /// plan as `complete` completes it, once complete.
    pub(super) fn advance<T, A: Allocator<Permit = P, Origin = O>>(
        &mut self,
        mut measurement: Option<&mut Measurement>,
        complete: impl FnOnce(Completed<'_, P>) -> T,
        a: &mut A,
    ) -> BoundedResult<Option<T>, A> {
        if self.drain_step(measurement.as_deref_mut(), a)? {
            return Ok(None);
        }
        if self.dynamic_step(measurement.as_deref_mut(), a)? {
            return Ok(None);
        }
        self.dispatch(measurement, complete, a)
    }

    /// One unit appending at most a quantum of `source` to the plan's bytes,
    /// growing them to at most `cap`: the bytes appended, or none when the
    /// unit was the arena's growth or relocation.
    fn append<A: Allocator<Permit = P, Origin = O>>(
        storage: &mut Storage<u8, P, O>,
        cap: usize,
        source: &[u8],
        a: &mut A,
    ) -> BoundedResult<usize, A> {
        let Some(spare) = at(PreparationPlace::PlanBytes, || storage.reserve_step(cap, a))? else {
            return Ok(0);
        };
        let count = Bound::new(Predicate::Quantum, QUANTUM).clamp(a, source.len());
        let count = Bound::new(Predicate::ArenaLength, spare.room()).clamp(a, count);
        APPEND.admit(a, widen(count)?)?;
        Ok(spare.extend(&source[..count], a))
    }

    /// One unit of work already pending, true when one was taken. The
    /// measurement stages and holds nothing: it counts each head, byte
    /// string and field key at its instruction.
    fn drain_step<A: Allocator<Permit = P, Origin = O>>(
        &mut self,
        measurement: Option<&mut Measurement>,
        a: &mut A,
    ) -> BoundedResult<bool, A> {
        if !self.staged.is_empty() {
            let count = Self::append(&mut self.bytes, self.plan_cap, self.staged.pending(), a)?;
            self.staged.appended(count);
            return Ok(true);
        }
        if !self.payload.is_empty() {
            let count = Self::append(&mut self.bytes, self.plan_cap, self.payload, a)?;
            self.payload = &self.payload[count..];
            return Ok(true);
        }
        if let Some(encoded) = &mut self.normalized {
            if Bound::new(Predicate::Payload, encoded.as_ref().len()).below(a, self.normalized_at) {
                self.normalized_at += Self::append(
                    &mut self.bytes,
                    self.plan_cap,
                    &encoded.as_ref()[self.normalized_at..],
                    a,
                )?;
            } else {
                // Copied whole: erased a window per unit, its length falling
                // below what was copied, then released, a release its
                // request paid for.
                at(PreparationPlace::Texts, || encoded.erase_step(a))?;
                if encoded.as_ref().is_empty() {
                    self.normalized = None;
                    self.normalized_at = 0;
                }
            }
            return Ok(true);
        }
        #[cfg(feature = "num-bigint")]
        if let Some(bignum) = &mut self.bignum {
            // The staged bytes were all appended: stage the next.
            if bignum.step(&mut self.staged, a)? {
                self.bignum = None;
            }
            return Ok(true);
        }
        if let Some(values) = self.inspect {
            // The announced inspections, in units of at most `UNIT_VALUES`;
            // what remains is kept across refusals.
            let count = Bound::new(Predicate::Quantum, UNIT_VALUES).clamp(a, values);
            INSPECTED.admit(a, count)?;
            if let Some(measurement) = measurement {
                measurement.inspected(count)?;
            }
            // `count` is `values` or less: anything left is kept.
            self.inspect = (values != count).then(|| values - count);
            return Ok(true);
        }
        if let Some(text) = self.text_source {
            match measurement {
                Some(measurement) => self.measure_text(text, measurement, a)?,
                None => self.prepare_text(text, a)?,
            }
            return Ok(true);
        }
        if let Some(source) = self.child {
            if Bound::new(Predicate::DispatchDepth, SYMBOLIC_DEPTH).reached(a, self.frames.len()) {
                return Err(BoundedError::DepthLimit);
            }
            let frames = &mut self.frames;
            // A growth unit of the frame arena, or a free slot for the frame.
            let Some(spare) = at(PreparationPlace::Frames, || {
                frames.reserve_step(usize::MAX, a)
            })?
            else {
                return Ok(true);
            };
            PUSH.admit(a)?;
            spare.push(Frame::new(source));
            self.child = None;
            if let Some(measurement) = measurement {
                measurement.frames(widen(self.frames.len())?);
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// One window of the measurement's scan of `text`, which counts its
    /// shape alone; its last window adds the text to the shape.
    fn measure_text<A: Allocator<Permit = P, Origin = O>>(
        &mut self,
        text: &'a str,
        measurement: &mut Measurement,
        a: &mut A,
    ) -> BoundedResult<(), A> {
        let Some(text) = measurement.scan_text(text, a)? else {
            return Ok(());
        };
        measurement.text(
            text,
            text_cursor::normalization_bound(text)?,
            item_len(text.part_bytes, text.part_bytes)?,
        )?;
        self.text_source = None;
        self.text_check = None;
        Ok(())
    }

    /// One unit of the plan pass's preparation of `text`: a window of its
    /// quick check; then, for a text it leaves unproven, a unit of its
    /// continuation's initialization or normalization. A text the check
    /// proves normal is its own normal form, copied as it is.
    fn prepare_text<A: Allocator<Permit = P, Origin = O>>(
        &mut self,
        text: &'a str,
        a: &mut A,
    ) -> BoundedResult<(), A> {
        if let Some(check) = &mut self.text_check {
            if check.step(text, a)? {
                if check.proven() {
                    self.staged
                        .head(MajorType::Text, Argument::Shortest(widen(text.len())?));
                    self.payload = text.as_bytes();
                    self.text_source = None;
                }
                self.text_check = None;
            }
            return Ok(());
        }
        // The text's continuation is built for it in place first, a unit at
        // a time, its prefix counted through the seam.
        if Bound::new(Predicate::Prefix, TextContinuation::<(), P, O>::INIT_STEPS)
            .below(a, self.text.initialized())
        {
            let normalizer = &mut self.text;
            return at(PreparationPlace::Texts, || normalizer.build_step((), a)).map(|_| ());
        }
        let continuation = self.text.get_mut().ok_or(BoundedError::PlanMismatch)?;
        match at(PreparationPlace::Texts, || {
            continuation.step_source(text, a)
        })? {
            Step::Progress => {}
            Step::Complete(value) => {
                self.normalized = Some(value);
                self.text_source = None;
                // Published: its output moved out, its arenas drained; what
                // remains is its owners, destroyed with it.
                self.text.retire();
            }
            Step::Finished => return Err(BoundedError::PlanMismatch),
        }
        Ok(())
    }
}
