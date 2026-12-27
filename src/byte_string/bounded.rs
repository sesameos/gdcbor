//! In-place byte buffers beside their private native representation.
extern crate alloc;
use super::ByteString;
use crate::bounded::decode::ConstructResult;
use crate::bounded::decode::construction::{
    in_place::{
        BindingContext, Building, Built, ConstructionCost, InPlace,
        text::{
            Buffer, BufferState, Content, buffer_cost, buffer_permits, buffer_remaining,
            build_buffer, copy_buffer, reclaim_buffer,
        },
    },
    reclamation::{Cleanup, PeekSlot, Reclaim, Reclaimed, Slot},
    stable::Pending,
};
use crate::bounded::{Allocator, BoundedResult, CustodySink, PermitsObserved};
use alloc::vec::Vec;

// SAFETY: empty: an empty byte string owns no allocation. storage: its
// vector's pointer and capacity are read together. drop: dropping it frees
// only that vector. length: any bytes are a valid byte string.
unsafe impl Buffer for ByteString {
    type Source = [u8];

    fn empty() -> Self {
        Self(Vec::new())
    }

    fn acquire(&mut self, bytes: usize) -> bool {
        self.0.try_reserve_exact(bytes).is_ok()
    }

    fn storage(&mut self) -> (*mut u8, usize) {
        (self.0.as_mut_ptr(), self.0.capacity())
    }

    unsafe fn set_len(&mut self, len: usize) {
        // SAFETY: forwarded from the caller: the bytes are initialized.
        unsafe { self.0.set_len(len) }
    }
}

// SAFETY: admission, state, done, escape, provenance and order: the shared
// byte-buffer engine's (`copy_buffer`, `in_place/text.rs`, the one engine of
// String and ByteString): admission: each phase (release, allocation,
// header, each quantum of bytes) is admitted before it runs. state: its
// phases record the header, the payload's permit and the bytes copied,
// before each step returns, on error too. done: `Done` only once every byte
// is copied into the header it wrote, its phase `Complete`. escape: the
// buffer's pointer stays in the header the value owns. provenance: the
// header is written through the slot's place. order: a step whose source
// does not continue the copy, or one past completion or in cleanup, is
// refused and changes nothing. A node of the wrong kind is refused by one
// admitted unit (`rejected`). cost: `buffer_cost::<Self, A::Permit>()`, the
// engine's own.
unsafe impl<A: Allocator> InPlace<A> for ByteString {
    const COST: ConstructionCost = crate::const_cost!(buffer_cost::<Self, A::Permit>());
    const WIRE: crate::bounded::decode::Options = <[u8] as Content>::WIRE;

    fn build_step<'b>(
        ctx: BindingContext<'b, '_, '_, '_, Self, A>,
        a: &mut A,
    ) -> ConstructResult<Building<'b, Self>, A> {
        build_buffer::<Self, A>(ctx, a)
    }
}

impl ByteString {
    /// Initialize a byte buffer in stable storage using the same custody
    /// phases as typed construction, from `source`, which every step of one
    /// copy passes alike: a step whose source does not continue the copy is
    /// refused ([`copy_buffer`]). Its acquisitions' credit is held in
    /// `pending`, its holder's.
    pub(crate) fn copy_step<A: Allocator>(
        source: &[u8],
        slot: Slot<'_, Self, BufferState<A::Permit>>,
        pending: &mut Pending<A::Origin>,
        a: &mut A,
    ) -> BoundedResult<Built, A> {
        copy_buffer::<Self, A>(source, slot, pending, a)
    }
}

// SAFETY: initial: `BufferState::INITIAL`, nothing installed or allocated.
// state: the buffer state records the installed header, the payload's
// permit and its phase. admission: each cleanup unit of the shared engine
// (`reclaim_buffer`) is admitted before it runs, a refusal changing nothing.
// cleanup: the native buffer contains bytes only; they are erased by
// volatile writes in admitted windows of at most a quantum, newest first,
// the header emptied in the same step; then its allocation is released
// before either permit, no element destructor runs, nothing is allocated and
// nothing unwinds. done: `Done` once every byte copied is erased and the
// buffer and both permits are released. order: a step after `Done` reports
// `Done`; the count and the observation read the state alone. depth: a leaf.
// count: `buffer_remaining` counts the units left.
unsafe impl<A: Allocator> Reclaim<A> for ByteString {
    const DISPATCH_DEPTH: usize = 1;
    type State = BufferState<A::Permit>;
    const INITIAL: Self::State = BufferState::INITIAL;

    fn reclaim_step(
        slot: Slot<'_, Self, Self::State>,
        cleanup: &mut Cleanup<'_, A>,
    ) -> BoundedResult<Reclaimed, A> {
        reclaim_buffer::<Self, A>(slot, cleanup)
    }

    fn remaining(mut slot: PeekSlot<'_, Self, Self::State>) -> Option<u64> {
        buffer_remaining(slot.custody())
    }

    fn observe_permits(
        mut slot: PeekSlot<'_, Self, Self::State>,
        sink: &mut dyn CustodySink<A::Permit>,
    ) -> PermitsObserved {
        buffer_permits(slot.custody(), sink)
    }
}
