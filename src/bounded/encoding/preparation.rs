//! The retained preparation engine: one traversal of a source, measured
//! first and then planned over the same arenas, every unit admitted before
//! it is done, its cleanup its own.
//!
//! The engine's state is one record of independently owning parts; its
//! behavior is split by phase across the child modules: the traversal's
//! pending work and instruction dispatch (`traversal`, `dispatch`), cursor
//! transitions (`fetch`), unordered maps' compaction and ordering
//! (`dynamic`), and cleanup (`cleanup`). They are children so that the
//! record's fields stay private to the engine.
import_stdlib!();

mod cleanup;
mod dispatch;
mod dynamic;
mod fetch;
#[cfg(test)]
mod tests;
mod traversal;

pub(super) use dynamic::{CHECK, COMPACT, COMPLETE, GAP, MOVE};
pub use dynamic::{DynamicPhase, DynamicPosition};

use super::bounds::{Phases, PreparationTerms};
#[cfg(any(feature = "hashbrown", feature = "custom-std-collections"))]
use super::buckets::{BucketPosition, Buckets};
use super::frame::{Frame, MapFrame};
use super::plan::{Completed, PlanView, Prepared};
use super::position::{End, Position, PreparationClass};
use super::schema::Schema;
use super::schema::{CursorSlot, Entries};
use super::shape::{Measurement, Shape};
use super::staged::Staged;
use super::text_scan::TextCheck;
use super::window::{WindowPart, close_windows, observe_windows};
use crate::bounded::decode::construction::stable::{OwnerState, QUANTUM};
use crate::bounded::decode::construction::{Custody, Reduction};
use crate::bounded::decode::initialization::{InPlaceCell, InitSteps, in_place};
use crate::bounded::decode::storage::{Element, Storage};
use crate::bounded::text_cursor::TextContinuation;
use crate::bounded::{
    Allocator, BoundedError, BoundedResult, Custodial, CustodySink, Encoded, Failure, Forfeit,
    Identity, Origin, Performer, PermitsObserved, Places, Resumable, Step, WriteWork, observed_all,
    total_held,
};

/// An open cursor in the cursor arena: an entry source with the slot it
/// keeps its cursor in, or a hash table with the engine's bucket position
/// over it. A slot and the source that starts its cursor are one variant,
/// so the source a slot is read through is the one that wrote it (`fetch`);
/// the engine's own bucket position is typed, never stored as a slot's
/// bytes. Each element is one admitted write ([`Storage`]'s element unit,
/// at most a quantum). Plain data: the arena discards it whole.
///
/// Private to the preparation and its steps, which alone construct and read
/// it; the bound sizes its arena through [`CURSOR_BYTES`] and
/// [`cursor_drain`].
#[derive(Clone, Copy)]
enum CursorEntry<'a> {
    Entries {
        source: &'a dyn Entries,
        slot: CursorSlot,
    },
    #[cfg(any(feature = "hashbrown", feature = "custom-std-collections"))]
    Buckets {
        table: &'a dyn Buckets,
        position: BucketPosition,
    },
}

impl Element for CursorEntry<'_> {}

/// The bytes of one open cursor in the cursor arena, what the preparation's
/// bound charges per cursor held.
pub(in crate::bounded::encoding) const CURSOR_BYTES: usize =
    core::mem::size_of::<CursorEntry<'static>>();

/// The work of draining `count` cursors from the cursor arena one element
/// per unit ([`Storage`]'s element unit), as the bound charges a relocating
/// arena's cleanup.
pub(in crate::bounded::encoding) fn cursor_drain<R>(
    count: u64,
) -> Result<WriteWork, BoundedError<R>> {
    Storage::<CursorEntry<'static>, (), ()>::element_work(count)
}

impl CursorEntry<'_> {
    /// Whether the cursor is a hash table's bucket traversal, whose calls
    /// are its own term rather than instructions.
    pub(in crate::bounded::encoding) fn buckets(&self) -> bool {
        match self {
            Self::Entries { .. } => false,
            #[cfg(any(feature = "hashbrown", feature = "custom-std-collections"))]
            Self::Buckets { .. } => true,
        }
    }
}

/// A retained preparation of a source's canonical encoding.
///
/// Owns only flat arenas and borrowed source references. No source value is
/// cloned or destroyed by cancellation of encoding. A terminal error ends
/// the preparation's work: every later step performs its own cleanup, one
/// admitted unit of [`Self::reclaim_step`] each, until it reports
/// [`Step::Finished`], as every [`Resumable`] operation's does; a cancelled
/// preparation's cleanup is [`Self::reclaim_step`] itself. Publication moves
/// only the plan out: the arenas the preparation walked with stay until its
/// drop, which releases whatever remains.
///
/// ```compile_fail,E0502
/// use dcbor::bounded::encoding::Preparation;
/// let mut source = vec![1u64, 2];
/// let operation = Preparation::<(), ()>::new(&source);
/// source.push(3);
/// drop(operation);
/// ```
pub struct Preparation<'a, P, O: Origin> {
    frames: Storage<Frame<'a>, P, O>,
    bytes: Storage<u8, P, O>,
    gaps: Storage<(usize, usize), P, O>,
    child: Option<&'a dyn Schema>,
    staged: Staged,
    payload: &'a [u8],
    /// The normalization of the current unproven text, built for it in
    /// place and destroyed at its publication ([`InPlaceCell`]): a published
    /// continuation's arenas and its output acquisition keep their owners,
    /// each holding its session, until then.
    text: InPlaceCell<TextContinuation<(), P, O>>,
    /// The text being read.
    text_source: Option<&'a str>,
    /// The quick check of `text_source` while it reads: a text it proves
    /// normal is copied as it is; one it leaves unproven, with this `None`,
    /// is normalized.
    text_check: Option<TextCheck>,
    normalized: Option<Encoded<P>>,
    normalized_at: usize,
    omitted: usize,
    end: End,
    /// Whether cleanup was entered (`cleanup::enter_cleanup`): every window
    /// closed once, never traversed again by a later cleanup unit.
    cleanup_entered: bool,
    dynamic: dynamic::Dynamic<P, O>,
    maps: Storage<MapFrame<'a>, P, O>,
    /// The retained cursors of the open entry and bucket maps, innermost
    /// last ([`CursorEntry`]).
    cursors: Storage<CursorEntry<'a>, P, O>,
    /// Each open cursor's window, two parts per cursor (`window`).
    windows: Storage<WindowPart<O>, P, O>,
    /// The owner of the preparation's own acquisitions, its bucket windows:
    /// uninitialized until the first window's admission, which makes it
    /// under whatever budget performs it and keeps it for the preparation's
    /// life, never replaced.
    owner: OwnerState,
    /// The most bytes the plan's arena grows to: the measured extent and a
    /// widest head per map ([`Shape::appended`]), so the published arena
    /// holds no more; `usize::MAX` only while the source is measured.
    plan_cap: usize,
    /// The source the traversal is rooted at, kept across the measurement
    /// so the plan pass roots at it again; released with the other borrows
    /// of the source once cleanup is done.
    root: Option<&'a dyn Schema>,
    /// The measurement pass's counts ([`Shape`]), complete once `remaining`
    /// is known.
    measurement: Measurement,
    /// The plan pass's steps still allowed by the bound of the measured
    /// shape; `None` while the source is measured.
    remaining: Option<u64>,
    /// Values an [`super::Instruction::Inspect`] announced, admitted before
    /// the next instruction is requested.
    inspect: Option<u64>,
    /// The bignum being read and emitted (`bigint.rs`).
    #[cfg(feature = "num-bigint")]
    bignum: Option<crate::bounded::bigint::Bignum<'a>>,
}

in_place! {
    /// Six arenas, the text normalizer's cell, the dynamic map engine and
    /// the measurement, each its own steps, then the scalar fields one per
    /// unit, the bignum's only where bignums are encoded:
    /// `tests::engine::the_in_place_construction_is_the_constructed_one`
    /// pins the construction against [`Preparation::new`] unit for unit.
    impl<P, O: Origin> InitSteps for Preparation<'_, P, O> {}
    // SAFETY: each unit is one admitted write through the slot's place, a
    // unit of a part or one scalar field by field syntax, the count advanced
    // by one after it; every factory builds resource-free metadata, so an
    // incomplete prefix needs no cleanup. Refused once built.
    unsafe impl<'a, P, O: Origin, A: Allocator<Permit = P, Origin = O>> Initialize<A>
        for Preparation<'a, P, O>
    {
        /// The source the preparation is rooted at.
        fn initialize_step(source: &'a dyn Schema) {
            parts(
                frames = (),
                bytes = (),
                gaps = (),
                maps = (),
                cursors = (),
                windows = (),
                text = (),
                dynamic = (),
                measurement = (),
            );
            fields(
                child = || Some(source),
                // The staged bytes, a quantum, then their two offsets: the
                // state `Staged::new` builds.
                staged.bytes = || [0; QUANTUM],
                staged.at = || 0,
                staged.len = || 0,
                payload = || &[][..],
                text_source = || None,
                text_check = || None,
                normalized = || None,
                normalized_at = || 0,
                omitted = || 0,
                end = || End::Running,
                cleanup_entered = || false,
                // Uncapped while the source is measured; the measurement
                // caps it.
                plan_cap = || usize::MAX,
                inspect = || None,
                // The owner uninitialized: the first window's admission
                // makes it.
                owner = || OwnerState::UNMADE,
                root = || Some(source),
                remaining = || None,
                #[cfg(feature = "num-bigint")]
                bignum = || None,
            );
        }
    }
}

impl<'a, P, O: Origin> Preparation<'a, P, O> {
    /// A preparation of `source`. It measures the source first through the
    /// one traversal ([`Shape`]), then prepares its plan with the arena
    /// capped at the measured extent and a widest head per map and the
    /// steps bounded by the measured shape's bound. Nothing is inspected or
    /// acquired until the first step. The in-place construction
    /// (`decode::initialization::Initialize`) builds the same state, which the tests pin position
    /// for position.
    pub fn new(source: &'a dyn Schema) -> Self {
        Self {
            frames: Storage::new(),
            bytes: Storage::new(),
            gaps: Storage::new(),
            child: Some(source),
            staged: Staged::new(),
            payload: &[],
            text: InPlaceCell::new(),
            text_source: None,
            text_check: None,
            normalized: None,
            normalized_at: 0,
            omitted: 0,
            end: End::Running,
            cleanup_entered: false,
            dynamic: dynamic::Dynamic::new(),
            maps: Storage::new(),
            cursors: Storage::new(),
            windows: Storage::new(),
            owner: OwnerState::UNMADE,
            plan_cap: usize::MAX,
            root: Some(source),
            measurement: Measurement::default(),
            remaining: None,
            inspect: None,
            #[cfg(feature = "num-bigint")]
            bignum: None,
        }
    }

    /// What the preparation holds, read without allocating or advancing it.
    pub fn position(&self) -> Position {
        Position {
            frames: self.frames.held_position(),
            bytes: self.bytes.held_position(),
            gaps: self.gaps.held_position(),
            maps: self.maps.held_position(),
            cursor_storage: self.cursors.held_position(),
            window_storage: self.windows.held_position(),
            end: self.end,
            child: self.child.is_some(),
            inspect: self.inspect,
            omitted: self.omitted,
            plan_cap: self.plan_cap,
            normalized_output: self.normalized.as_ref().map(|output| output.as_ref().len()),
            text_initialized: self.text.initialized(),
            text_initialization_steps: TextContinuation::<(), P, O>::INIT_STEPS,
            normalizing: self.text_source.is_some() && self.text_check.is_none(),
            depth: self.frames.len(),
            instruction: self.frames.last().map_or(0, |f| f.next),
            prepared_bytes: self.bytes.len(),
            pending_bytes: self.staged.pending().len() + self.payload.len(),
            relocated_frames: self.frames.relocated(),
            relocated_bytes: self.bytes.relocated(),
            relocated_gaps: self.gaps.relocated(),
            normalized_bytes_copied: self.normalized_at,
            quick_checked: self.text_check.as_ref().map(|check| check.at),
            // Cleanup can still hold normalizer resources after text_source
            // was cleared: the initialized continuation is observed
            // whether or not a text is being normalized.
            normalization: self.text.get().map(TextContinuation::position),
            cursor_moves: self.frames.last().map_or(0, |f| f.moved),
            cursors: self.cursors.len(),
            dynamic: self.dynamic.position(),
            measured_text: (self.remaining.is_none() && self.text_source.is_some())
                .then_some(self.measurement.text_at()),
            remaining_steps: self.remaining,
            #[cfg(feature = "num-bigint")]
            bignum: self
                .bignum
                .as_ref()
                .map(crate::bounded::bigint::Bignum::position),
            #[cfg(not(feature = "num-bigint"))]
            bignum: None,
        }
    }

    /// The source's shape, once its measurement completed: what the plan
    /// pass that follows is capped and bounded by. `None` while measuring.
    pub fn shape(&self) -> Option<Shape> {
        self.remaining.map(|_| self.measurement.shape())
    }

    /// One step, publishing the plan by moving its arenas out; after a
    /// terminal error, one unit of the preparation's own cleanup, until it
    /// reports `Finished`.
    ///
    /// # Errors
    /// The policy's refusal ([`BoundedError::Refused`]), which retains all
    /// progress; or a terminal error of the source or the engine, after
    /// which every step is a unit of cleanup.
    pub fn step<A: Allocator<Permit = P, Origin = O>>(
        &mut self,
        a: &mut A,
    ) -> BoundedResult<Step<Prepared<P>>, A> {
        match self.end {
            End::Published | End::Reclaimed => return Ok(Step::Finished),
            // The cleanup unit that reports `Done` admits the completion,
            // so it is progress; the step after it reports `Finished`.
            End::Failed => return self.reclaim_step(a).map(|_| Step::Progress),
            End::Running => {}
        }
        Ok(match self.prepare_step(Prepared::from_completed, a)? {
            Some(prepared) => Step::Complete(prepared),
            None => Step::Progress,
        })
    }

    /// One step of the plan pass, completing the plan as `complete` does
    /// (moved out, or kept in place, readable through [`Self::view`]); while
    /// the source is measured, one unit of the measurement. Completion
    /// publishes the preparation; a terminal error fails it, its cleanup
    /// owed.
    pub(super) fn prepare_step<T, A: Allocator<Permit = P, Origin = O>>(
        &mut self,
        complete: impl FnOnce(Completed<'_, P>) -> T,
        a: &mut A,
    ) -> BoundedResult<Option<T>, A> {
        if self.end != End::Running {
            return Err(BoundedError::PlanMismatch);
        }
        let Some(remaining) = self.remaining else {
            return self.measure_step(a).map(|_| None);
        };
        // A plan pass that outruns the bound of its own measured shape has
        // diverged from the measurement.
        let result = match remaining.checked_sub(1) {
            None => Err(BoundedError::PlanMismatch),
            Some(left) => {
                let result = self.advance(None, complete, a);
                if result.is_ok() {
                    self.remaining = Some(left);
                }
                result
            }
        };
        match &result {
            Ok(Some(_)) => self.end = End::Published,
            Err(error) if !error.refused() => self.end = End::Failed,
            Ok(None) | Err(_) => {}
        }
        result
    }

    /// One unit of the measurement pass: `Some` with the shape at the unit
    /// that completes it. Refused once measured or ended. A terminal error
    /// fails the preparation, its cleanup owed.
    pub(crate) fn measure_step<A: Allocator<Permit = P, Origin = O>>(
        &mut self,
        a: &mut A,
    ) -> BoundedResult<Option<Shape>, A> {
        if self.end != End::Running || self.remaining.is_some() {
            return Err(BoundedError::PlanMismatch);
        }
        // The counts move out for the unit and back after it, so the one
        // traversal borrows them beside its arenas.
        let mut measurement = core::mem::take(&mut self.measurement);
        // The measurement keeps its arenas: its completion yields nothing.
        let advanced = self.advance(Some(&mut measurement), |_| (), a);
        self.measurement = measurement;
        let result = match advanced {
            Ok(Some(())) => {
                let shape = self.measurement.shape();
                self.measured(shape).map(|()| Some(shape))
            }
            Ok(None) => Ok(None),
            Err(error) => Err(error),
        };
        if let Err(error) = &result
            && !error.refused()
        {
            self.end = End::Failed;
        }
        result
    }

    /// The measurement complete: the plan's arena capped at what the shape
    /// appends, the plan pass's steps bounded by the shape's bound, and the
    /// traversal rooted at the source again.
    fn measured<R>(&mut self, shape: Shape) -> Result<(), BoundedError<R>> {
        let cap = usize::try_from(shape.appended()?).map_err(|_| BoundedError::Overflow)?;
        let steps = PreparationTerms::of::<P, O, R>(shape, Phases::PLAN)?
            .bound()?
            .steps()?;
        self.plan_cap = cap;
        self.remaining = Some(steps);
        self.child = self.root;
        Ok(())
    }

    /// The completed plan's length: its bytes less the header gaps omitted.
    fn plan_len(&self) -> Option<usize> {
        self.bytes.len().checked_sub(self.omitted)
    }

    /// The completed plan, in place; `None` while an arena's elements are in
    /// a grown allocation or before the plan completes.
    pub(super) fn view(&self) -> Option<PlanView<'_>> {
        Some(PlanView {
            bytes: self.bytes.settled()?.as_slice(),
            gaps: self.gaps.settled()?.as_slice(),
            len: self.plan_len()?,
        })
    }

    /// The credit this preparation's custody holds: the checked total of its
    /// [`Custodial`] traversal's obligations. `None` when the sum does not
    /// fit. Read beside its policies' [`crate::bounded::Limits::credits`],
    /// it is the `held` that [`crate::bounded::Credits::conserved_with`]
    /// checks.
    pub fn held_credit(&mut self) -> Option<WriteWork> {
        total_held(|sink| self.observe_custody(sink))
    }

    /// The identity of the owner of this preparation's own acquisitions, its
    /// bucket windows; `None` until its first window makes it.
    pub fn owner_id(&self) -> Option<Identity> {
        self.owner.id()
    }
}

/// What a preparation holds: its position ([`Preparation::position`]).
impl<P, O: Origin> Custody for Preparation<'_, P, O> {
    type Observation = Position;

    fn observe(&mut self) -> Position {
        Preparation::position(self)
    }
}

/// A preparation's class is its position's ([`Position::class`]).
impl<P, O: Origin> Reduction for Preparation<'_, P, O> {
    type Class = PreparationClass;

    fn class(position: &Position) -> PreparationClass {
        position.class()
    }
}

/// This preparation's custody: its own group, under the owner its bucket
/// windows are acquisitions of, holding each open window's acquisition
/// bound and its obligation; inside it, each independently owning
/// component's group, in field order: its six arenas, its dynamic engine's
/// three, its text continuation's, and, while held, the copied normalized
/// encoding's permit. Read-only and allocation-free.
impl<P, O: Origin> Custodial<P> for Preparation<'_, P, O> {
    fn observe_custody(&mut self, sink: &mut dyn CustodySink<P>) -> PermitsObserved {
        sink.begin(self.owner_id());
        observe_windows(&self.windows, sink);
        let mut parts = observed_all([
            self.frames.observe_custody(sink),
            self.bytes.observe_custody(sink),
            self.gaps.observe_custody(sink),
            self.maps.observe_custody(sink),
            self.cursors.observe_custody(sink),
            self.windows.observe_custody(sink),
            self.dynamic.observe_custody(sink),
            // A continuation not present holds nothing: destroyed once it
            // published, or a partial prefix of no owned field.
            self.text
                .get_mut()
                .map_or(PermitsObserved::Complete, |text| text.observe_custody(sink)),
        ]);
        if let Some(normalized) = &mut self.normalized {
            parts = observed_all([parts, normalized.observe_custody(sink)]);
        }
        sink.end();
        parts
    }
}

/// A preparation dropped is its windows' destruction, with no policy
/// performing it (`window::close_windows`), then its text normalizer's
/// ([`InPlaceCell::retire`]), then its staged quantum's erasure, before the
/// arenas drop.
impl<P, O: Origin> Drop for Preparation<'_, P, O> {
    fn drop(&mut self) {
        close_windows(
            &mut self.windows,
            self.cursors.len(),
            &self.owner,
            Performer::None,
            Forfeit::Cancelled,
        );
        self.text.retire();
        self.staged.erase();
    }
}

impl<'a, P, O: Origin, A: Allocator<Permit = P, Origin = O>> Resumable<A>
    for Preparation<'a, P, O>
{
    type Output = Prepared<P>;
    type Error = BoundedError<A::Refusal>;
    type Position = Position;

    fn step(&mut self, a: &mut A) -> BoundedResult<Step<Prepared<P>>, A> {
        Preparation::step(self, a)
    }

    fn position(&mut self) -> Position {
        Preparation::position(self)
    }
}
