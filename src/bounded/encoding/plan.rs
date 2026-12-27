//! A completed plan: its bytes and header gaps, moved out of the
//! preparation ([`Prepared`]) or kept in place by an owned one, readable
//! through one view, and retired into cleanup-only custody.
use super::units::CLEANUP_DONE;
use crate::bounded::decode::construction::reclamation::{self, Reclaimed};
use crate::bounded::decode::storage::{Element, erase_newest};
use crate::bounded::{
    Allocator, BoundedResult, Budget, Custodial, CustodySink, Identity, Owned, PermitsObserved,
    PublishedArena, observed_all,
};

/// A completed plan's bytes and header gaps, wherever they are held. Every
/// map's entries are in canonical order in the bytes themselves; a gap is
/// `(start, skip)`, the bytes of a widest head its map's head omits.
/// Emission reads only this view.
#[derive(Clone, Copy)]
pub(super) struct PlanView<'p> {
    pub(super) bytes: &'p [u8],
    pub(super) gaps: &'p [(usize, usize)],
    pub(super) len: usize,
}

/// The owners of a completed plan's two arenas, each read from the owner
/// its own pending custody stores: the plan bytes and the header gaps are
/// separate arenas, each its own acquisitions' owner.
#[derive(Clone, Copy)]
pub(super) struct PlanOwners {
    pub(super) bytes: Option<Identity>,
    pub(super) gaps: Option<Identity>,
}

/// A completed plan's arenas, both settled by the unit that completes it,
/// handed to the preparation's completion: moved out
/// ([`Prepared::from_completed`]), or left in place.
pub(super) struct Completed<'p, P> {
    pub(super) bytes: &'p mut Owned<u8, P>,
    pub(super) gaps: &'p mut Owned<(usize, usize), P>,
    pub(super) len: usize,
    pub(super) owners: PlanOwners,
}

/// Flat prepared bytes and header-gap metadata, each a published arena
/// carrying the owner whose acquisitions granted its permit
/// ([`PublishedArena`]): the plan bytes and the header gaps were separate
/// arenas of the preparation, each with its own owner.
pub struct Prepared<P> {
    pub(super) bytes: PublishedArena<u8, P>,
    pub(super) gaps: PublishedArena<(usize, usize), P>,
    pub(super) len: usize,
}

impl<P> core::fmt::Debug for Prepared<P> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Prepared")
            .field("len", &self.len)
            .field("gaps", &self.gaps.len())
            .finish_non_exhaustive()
    }
}

impl<P> Prepared<P> {
    /// The plan of a completed preparation, its arenas moved out and the
    /// preparation's left empty.
    pub(super) fn from_completed(completed: Completed<'_, P>) -> Self {
        let Completed {
            bytes,
            gaps,
            len,
            owners,
        } = completed;
        Self {
            bytes: PublishedArena::new(core::mem::take(bytes), owners.bytes),
            gaps: PublishedArena::new(core::mem::take(gaps), owners.gaps),
            len,
        }
    }

    /// The owner whose acquisition granted the plan bytes' permit, `None`
    /// when the plan holds no bytes allocation: what the published encoding
    /// the bytes move into carries ([`crate::bounded::Encoded::owner`]).
    pub(crate) fn owner(&self) -> Option<Identity> {
        self.bytes.owner()
    }

    /// The exact encoded length.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the encoding has no bytes; every valid CBOR item has a head.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The gap bytes the plan holds that its encoding omits: what in-place
    /// publication erases once the encoding has moved over them.
    pub(crate) fn omitted(&self) -> usize {
        self.bytes.len().saturating_sub(self.len)
    }

    /// One admitted erasure window of the plan's newest bytes; true once
    /// none is left. The plan is no longer one after it: only its holder's
    /// cleanup calls it. A refusal changes nothing.
    pub(crate) fn erase_step<B: Budget>(&mut self, budget: &mut B) -> BoundedResult<bool, B> {
        if !self.bytes.is_empty() {
            erase_newest(&mut self.bytes.storage_mut().items, 0, budget)?;
        }
        Ok(self.bytes.is_empty())
    }

    /// Release both arenas of an erased plan, each release paid for by its
    /// growth: nothing is admitted.
    pub(crate) fn release(&mut self) {
        self.bytes.release();
        self.gaps.release();
    }

    pub(super) fn view(&self) -> PlanView<'_> {
        PlanView {
            bytes: self.bytes.as_slice(),
            gaps: self.gaps.as_slice(),
            len: self.len,
        }
    }

    /// Consume the completed plan into cleanup-only custody. Retirement itself
    /// neither allocates nor releases storage. Emission is no longer available.
    ///
    /// ```compile_fail,E0382
    /// use dcbor::bounded::encoding::Prepared;
    /// fn retired(plan: Prepared<()>, output: &mut [u8]) {
    ///     let cleanup = plan.retire();
    ///     let writer = plan.writer(output);
    /// }
    /// ```
    pub fn retire(self) -> RetiringPrepared<P> {
        RetiringPrepared { plan: self }
    }
}

/// A plan dropped with its bytes, unpublished or written elsewhere, erases
/// them first, with no policy to admit it ([`Encoded`]'s drop does the same
/// for a published one).
///
/// [`Encoded`]: crate::bounded::Encoded
impl<P> Drop for Prepared<P> {
    fn drop(&mut self) {
        <u8 as Element>::erase(self.bytes.storage_mut().as_mut_slice());
    }
}

/// The plan's custody, defined on a shared borrow, so a plan lent to its
/// [`super::Writer`] is observed by its owner meanwhile and an owned plan
/// through `&plan`: the plan bytes' arena, then the header gaps', each its
/// own group ([`PublishedArena`]'s traversal). The plan owns no shared
/// queue, so the observation is whole.
impl<P> Custodial<P> for &Prepared<P> {
    fn observe_custody(&mut self, sink: &mut dyn CustodySink<P>) -> PermitsObserved {
        observed_all([
            (&self.bytes).observe_custody(sink),
            (&self.gaps).observe_custody(sink),
        ])
    }
}

/// An owned plan held as a value: its shared borrow's traversal, the one
/// implementation.
impl<P> Custodial<P> for Prepared<P> {
    fn observe_custody(&mut self, sink: &mut dyn CustodySink<P>) -> PermitsObserved {
        <&Self as Custodial<P>>::observe_custody(&mut &*self, sink)
    }
}

/// Cleanup-only custody of a retired encoding. This type exposes no plan view,
/// writer, or conversion back to a completed plan.
///
/// ```compile_fail,E0599
/// use dcbor::bounded::encoding::Prepared;
/// fn emit_after_retirement(plan: Prepared<()>, bytes: &mut [u8]) {
///     let retired = plan.retire();
///     retired.writer(bytes);
/// }
/// ```
pub struct RetiringPrepared<P> {
    plan: Prepared<P>,
}

impl<P> core::fmt::Debug for RetiringPrepared<P> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RetiringPrepared")
            .field("plan", &self.plan)
            .finish()
    }
}

impl<P> RetiringPrepared<P> {
    /// Erase one window of the plan's bytes; once all are erased, release one
    /// of its allocations and its permit, a release its growth paid for; once
    /// none is held, the call admits the completion it reports as `Done`,
    /// under the cleanup capability minted over `a`: admitted as cleanup,
    /// never as foreground work.
    ///
    /// # Errors
    /// The policy's refusal of an erasure or of the completion unit, which
    /// changes nothing; a release admits nothing and is never refused.
    pub fn reclaim_step<A: Allocator<Permit = P>>(
        &mut self,
        a: &mut A,
    ) -> BoundedResult<Reclaimed, A> {
        reclamation::with_cleanup(a, |cleanup| {
            if !self.plan.bytes.is_empty() {
                self.plan.erase_step(cleanup)?;
                return Ok(Reclaimed::Progress);
            }
            if self.plan.bytes.release() || self.plan.gaps.release() {
                return Ok(Reclaimed::Progress);
            }
            CLEANUP_DONE.admit(cleanup)?;
            Ok(Reclaimed::Done)
        })
    }
}
