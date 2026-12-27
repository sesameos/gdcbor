//! A preparation's cleanup: its entry, which closes every window and admits
//! nothing, then one admitted unit per part still holding anything, in the
//! order [`super::PreparationClass`] names them, then its completion.
use super::{End, Preparation};
use crate::bounded::decode::construction::reclamation::{self, Cleanup, Reclaimed};
use crate::bounded::decode::storage::erasures;
use crate::bounded::encoding::units::{CLEANUP_ERASED, PreparationPlace};
use crate::bounded::encoding::window::close_windows;
use crate::bounded::text_cursor::Phase;
use crate::bounded::{Allocator, BoundedResult, Budget, Forfeit, Origin, Performer, at};

impl<P, O: Origin> Preparation<'_, P, O> {
    /// One admitted unit of cleanup: the text normalization, the copied
    /// normalized text, then every arena, a plan kept in place included. The
    /// first part still holding anything spends the call; once none does,
    /// the call admits the completion it reports as `Done`, and drops every
    /// borrow of the source the traversal still holds, so the source may be
    /// released while the preparation is still observed. The cleanup
    /// capability is minted over `a` ([`reclamation::with_cleanup`]).
    ///
    /// # Errors
    /// The policy's refusal of the unit, which changes nothing but the
    /// cleanup's entry ([`Self::enter_cleanup`]), itself idempotent.
    pub fn reclaim_step<A: Allocator<Permit = P, Origin = O>>(
        &mut self,
        a: &mut A,
    ) -> BoundedResult<Reclaimed, A> {
        reclamation::with_cleanup(a, |cleanup| self.reclaim_under(cleanup))
    }

    /// [`Self::reclaim_step`] under the cleanup capability its caller's
    /// cleanup holds: the one implementation, every unit admitted as
    /// cleanup and no allocation requestable.
    pub(crate) fn reclaim_under<A: Allocator<Permit = P, Origin = O>>(
        &mut self,
        cleanup: &mut Cleanup<'_, A>,
    ) -> BoundedResult<Reclaimed, A> {
        self.enter_cleanup(cleanup.performer());
        let place = PreparationPlace::Cleanup;
        if let Some(text) = self
            .text
            .get_mut()
            .filter(|text| text.position().phase != Phase::Finished)
        {
            at(place, || text.reclaim_under(cleanup))?;
            return Ok(Reclaimed::Progress);
        }
        // A continuation whose cleanup finished, or a partial prefix of one,
        // holds nothing a unit releases: the call goes on to the next part,
        // and the continuation is retired, a finished one's owners' session
        // references with it, only once that part's unit is admitted, so a
        // refused unit leaves it in place.
        let reclaimed = self.reclaim_parts(cleanup)?;
        self.text.retire();
        Ok(reclaimed)
    }

    /// The unit of the first part after the text normalization still
    /// holding anything, or, once none does, the completion.
    fn reclaim_parts<A: Allocator<Permit = P, Origin = O>>(
        &mut self,
        cleanup: &mut Cleanup<'_, A>,
    ) -> BoundedResult<Reclaimed, A> {
        let place = PreparationPlace::Cleanup;
        if let Some(normalized) = &mut self.normalized {
            // Erased a window per unit; its last window's unit releases it,
            // a release its request paid for.
            at(place, || normalized.erase_step(cleanup))?;
            if normalized.as_ref().is_empty() {
                self.normalized = None;
            }
        } else if !self.frames.is_released() {
            // Frames and open maps are plain data: settled, each arena is
            // discarded in one unit, the plan's bytes, payload, erased a
            // window per unit; cancelled while relocating or staging,
            // drained per element, which the bound counts.
            at(place, || self.frames.reclaim_copy_step(cleanup))?;
        } else if !self.maps.is_released() {
            at(place, || self.maps.reclaim_copy_step(cleanup))?;
        } else if !self.bytes.is_released() {
            at(place, || self.bytes.reclaim_copy_step(cleanup))?;
        } else if !self.gaps.is_released() {
            at(place, || self.gaps.reclaim_copy_step(cleanup))?;
        } else if !self.cursors.is_released() {
            // The cursors' windows were closed at entry: their positions are
            // plain data.
            at(place, || self.cursors.reclaim_copy_step(cleanup))?;
        } else if !self.windows.is_released() {
            // Closed at entry, every part is none, but an obligation's type
            // drops, so the arena drains one part per unit.
            at(place, || self.windows.reclaim_under(cleanup))?;
        } else if !self.dynamic.is_released() {
            at(place, || self.dynamic.reclaim_step(cleanup))?;
        } else {
            CLEANUP_ERASED.admit(cleanup)?;
            self.staged.erase();
            self.release_source();
            if self.end == End::Failed {
                self.end = End::Reclaimed;
            }
            return Ok(Reclaimed::Done);
        }
        Ok(Reclaimed::Progress)
    }

    /// The preparation's cleanup entry, `by` its performer, admitting
    /// nothing: its work ended (a running one is failed, its cleanup owed; a
    /// published one stays published), every open window closed
    /// (`window::close_windows`), and malformed window custody invalidated.
    /// Made once: every later call is a flag read, so no cleanup unit pays
    /// an unadmitted traversal of the window arena. A holder that steps the
    /// preparation's cleanup under the refusal contract enters it inside an
    /// admitted unit of its own, before any refusable cleanup unit runs
    /// (the owned record's transition); [`Self::reclaim_step`] enters it for
    /// every other caller.
    pub(in crate::bounded::encoding) fn enter_cleanup(&mut self, by: Performer) {
        if self.end == End::Running {
            self.end = End::Failed;
        }
        if !self.cleanup_entered {
            close_windows(
                &mut self.windows,
                self.cursors.len(),
                &self.owner,
                by,
                Forfeit::Cancelled,
            );
            self.cleanup_entered = true;
        }
    }

    /// Drop every borrow of the source outside the arenas, which cleanup has
    /// released: the root, the pending child and payload, the text and its
    /// quick check, and the bignum being read.
    fn release_source(&mut self) {
        self.root = None;
        self.child = None;
        self.payload = &[];
        self.text_source = None;
        self.text_check = None;
        #[cfg(feature = "num-bigint")]
        {
            self.bignum = None;
        }
    }

    /// The most calls [`Self::reclaim_step`] still takes, the one returning
    /// `Done` included: the text normalization's own count unless finished
    /// (a finished one is retired in a call another part spends), one per
    /// window of a copied normalized text, each arena not yet released, the
    /// dynamic map
    /// engine's, then the completion. Admits nothing and changes nothing.
    /// `None` when the count does not fit in `u64`.
    pub(crate) fn reclaim_remaining(&self) -> Option<u64> {
        let text = match self.text.get() {
            Some(text) if text.position().phase != Phase::Finished => text.reclaim_remaining()?,
            _ => 0,
        };
        // An empty one still takes the call that releases it.
        let normalized = match &self.normalized {
            Some(normalized) if normalized.as_ref().is_empty() => 1,
            Some(normalized) => erasures::<u8>(normalized.as_ref().len())?,
            None => 0,
        };
        [
            text,
            normalized,
            self.frames.unreleased_copy_remaining()?,
            self.maps.unreleased_copy_remaining()?,
            self.bytes.unreleased_copy_remaining()?,
            self.gaps.unreleased_copy_remaining()?,
            self.cursors.unreleased_copy_remaining()?,
            self.windows.unreleased_remaining()?,
            self.dynamic.reclaim_remaining()?,
            1,
        ]
        .into_iter()
        .try_fold(0, u64::checked_add)
    }
}
