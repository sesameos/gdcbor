//! A byte string or a text decoded into storage its owner supplies
//! ([`Protected`]): locked or secret pages, a wipe-guarded allocation. The
//! document's bytes are copied once, from the borrowed input straight into
//! that storage, by the one byte-buffer engine (`text.rs`), so nothing else
//! ever holds them. Every way construction can end erases what was copied, in
//! admitted windows, before the storage is dropped.
use core::fmt;
use core::marker::PhantomData;

use super::text::{
    Buffer, BufferState, Content, buffer_cost, buffer_permits, buffer_remaining, build_buffer,
    reclaim_buffer,
};
use super::*;
use crate::bounded::encoding::{Instruction, Schema, TransferableSchema};

/// Storage a caller owns and protects: what it is made of, how it is locked,
/// guarded and freed are its own. Safe to implement: the engine reads the
/// storage's address and length together at every use and checks each write
/// against them, so storage that breaks this contract is refused, never
/// overrun.
///
/// The policy is charged the content's bytes. What the storage spends beyond
/// them (whole pages, guards, a lock limit) is its owner's to account, and it
/// answers `None` when it has no room.
///
/// The header that holds it is written in one admitted unit, so a storage
/// handle is at most a quantum, 64 bytes; a larger one fails to compile
/// where it is decoded (E0080).
pub trait ProtectedStorage: AsRef<[u8]> + AsMut<[u8]> + Sized {
    /// Initialized storage of exactly `bytes` bytes, never called for none;
    /// `None` when it cannot be had. The storage erases itself when dropped:
    /// a value moved out of its record is no longer this crate's to erase.
    fn reserve(bytes: usize) -> Option<Self>;
}

/// A byte string (`T` is `[u8]`) or a text (`T` is `str`) held in `S`. Empty
/// content holds no storage. Its `Debug` shows only the length.
///
/// ```compile_fail,E0277
/// use dcbor::bounded::decode::construction::in_place::{Protected, ProtectedStorage};
/// // A secret has one holder.
/// fn copy<S: ProtectedStorage>(secret: &Protected<S>) -> Protected<S> {
///     fn cloned<T: Clone>(value: &T) -> T { value.clone() }
///     cloned(secret)
/// }
/// ```
pub struct Protected<S, T: ?Sized = [u8]> {
    storage: Option<S>,
    content: PhantomData<fn() -> *const T>,
}

impl<S: ProtectedStorage, T: Content + ?Sized> Protected<S, T> {
    /// `content` copied into storage of its own; `None` when the storage is
    /// refused.
    pub fn new(content: &T) -> Option<Self> {
        let source = content.payload();
        let mut value = Self::empty();
        if !value.acquire(source.len()) {
            return None;
        }
        if let Some(storage) = &mut value.storage {
            let target = storage.as_mut();
            if target.len() != source.len() {
                return None;
            }
            target.copy_from_slice(source);
        }
        Some(value)
    }

    /// `storage` as the content it already holds, moved and never copied:
    /// the inverse of [`Self::into_storage`]. Storage of no bytes is released.
    /// `None`, `storage` dropped, when its bytes are not a `T`.
    pub fn from_storage(storage: S) -> Option<Self> {
        T::held(storage.as_ref())?;
        let held = !storage.as_ref().is_empty();
        Some(Self {
            storage: held.then_some(storage),
            content: PhantomData,
        })
    }

    /// The content.
    ///
    /// # Panics
    /// When `S` answers other bytes than were written to it and they are not
    /// a `T`.
    pub fn content(&self) -> &T {
        let bytes = self.storage.as_ref().map_or(&[][..], S::as_ref);
        T::held(bytes).expect("protected storage keeps the bytes written to it")
    }

    /// The storage, erased and freed by its own destructor from here on;
    /// `None` when the content is empty.
    pub fn into_storage(self) -> Option<S> {
        self.storage
    }
}

/// The content ([`Protected::content`]).
///
/// # Panics
/// As [`Protected::content`].
impl<S: ProtectedStorage, T: Content + ?Sized> AsRef<T> for Protected<S, T> {
    fn as_ref(&self) -> &T {
        self.content()
    }
}

impl<S: ProtectedStorage, T: Content + ?Sized> fmt::Debug for Protected<S, T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let length = self
            .storage
            .as_ref()
            .map_or(0, |storage| storage.as_ref().len());
        write!(formatter, "Protected([REDACTED; {length} bytes])")
    }
}

// SAFETY: empty: an empty header holds no storage. storage: the pointer and
// capacity are one exclusive slice's, `S`'s own, whatever `S` answers
// another time; no storage is an empty slice. drop: dropping the header
// drops only the storage. length: the content is checked when it is read
// (`content`), so any bytes are a valid header, and the length is the
// storage's own, so nothing records it.
unsafe impl<S: ProtectedStorage, T: Content + ?Sized> Buffer for Protected<S, T> {
    type Source = T;

    fn empty() -> Self {
        Self {
            storage: None,
            content: PhantomData,
        }
    }

    fn acquire(&mut self, bytes: usize) -> bool {
        if bytes == 0 {
            return true;
        }
        self.storage = S::reserve(bytes).filter(|storage| storage.as_ref().len() == bytes);
        self.storage.is_some()
    }

    fn storage(&mut self) -> (*mut u8, usize) {
        let bytes: &mut [u8] = match &mut self.storage {
            Some(storage) => storage.as_mut(),
            None => &mut [],
        };
        (bytes.as_mut_ptr(), bytes.len())
    }

    unsafe fn set_len(&mut self, _: usize) {}
}

// SAFETY: initial: `BufferState::INITIAL`, nothing installed or allocated.
// state: the buffer state records the installed header, the payload's permit
// and its phase, the header recorded freed before its drop runs. admission:
// each cleanup unit of the shared engine (`reclaim_buffer`) is admitted
// before it runs, a refusal changing nothing. cleanup: the bytes copied are
// erased by volatile writes in admitted windows of at most a quantum, newest
// first, before the storage is dropped once; the engine allocates nothing
// and never unwinds, and a destructor of `S` that does leaves nothing to
// drop again. done: `Done` once every byte copied is erased and the storage
// and both permits are released. order: a step after `Done` reports `Done`;
// the count and the observation read the state alone. depth: a leaf. count:
// `buffer_remaining` counts the units left.
unsafe impl<S: ProtectedStorage, T: Content + ?Sized, A: Allocator> Reclaim<A> for Protected<S, T> {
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

// SAFETY: admission, state, done, escape, provenance and order: the shared
// byte-buffer engine's (`build_buffer`, `copy_buffer`, `in_place/text.rs`):
// admission: each phase (header, release, reservation, each quantum of
// bytes) is admitted before it runs, `S` reserved under the payload's
// permit. state: its phases record the header, the payload's permit and the
// bytes copied, before each step returns, on error too. done: `Done` only
// once every byte is copied, its phase `Complete`. escape: the storage's
// pointer is used within the step that reads it. provenance: the header is
// written through the slot's place, and the bytes through the pointer `S`
// answers in the same step. order: a step whose source does not continue the
// copy, or one past completion or in cleanup, is refused and changes
// nothing; a node of the wrong kind is refused by one admitted unit. cost:
// `buffer_cost::<Self, A::Permit>()`, the engine's own.
unsafe impl<S: ProtectedStorage, T: Content + ?Sized, A: Allocator> InPlace<A> for Protected<S, T> {
    const COST: ConstructionCost = crate::const_cost!(buffer_cost::<Self, A::Permit>());
    const WIRE: crate::bounded::decode::Options = T::WIRE;

    fn build_step<'b>(
        ctx: BindingContext<'b, '_, '_, '_, Self, A>,
        a: &mut A,
    ) -> ConstructResult<Building<'b, Self>, A> {
        build_buffer::<Self, A>(ctx, a)
    }
}

/// As its content, read from the storage.
impl<S: ProtectedStorage, T: Content + ?Sized> Schema for Protected<S, T> {
    fn instruction(&self, index: usize) -> Instruction<'_> {
        self.content().emit(index)
    }
}

// SAFETY: references: a head, then the content's bytes, borrowed from the
// value, which `S: Sync` lets any thread read while the value is retained.
// cursors: none, no instruction is `Entries`. recursion: none, no
// instruction is a child.
unsafe impl<S: ProtectedStorage + Sync, T: Content + ?Sized> TransferableSchema
    for Protected<S, T>
{
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use crate::bounded::decode::construction::reclamation::{Build, Place, with_cleanup};
    use crate::bounded::decode::construction::stable::Pending;
    use crate::bounded::{Limits, Reservation};
    use core::{cell::Cell, mem::MaybeUninit, ops::ControlFlow, ptr::NonNull};
    use std::panic::{AssertUnwindSafe, catch_unwind};

    std::thread_local! {
        /// Drops of `Unwinding`, and whether each found its bytes erased.
        static DROPS: Cell<(usize, bool)> = const { Cell::new((0, true)) };
    }

    const HELD: usize = 48;

    /// Storage whose destructor unwinds, its bytes inline: the engine's
    /// pointer then lies within the header itself, and a second drop, which
    /// the `protected-drop-unrecorded` control plants, frees no memory
    /// twice.
    struct Unwinding([u8; HELD]);

    impl AsRef<[u8]> for Unwinding {
        fn as_ref(&self) -> &[u8] {
            &self.0
        }
    }

    impl AsMut<[u8]> for Unwinding {
        fn as_mut(&mut self) -> &mut [u8] {
            &mut self.0
        }
    }

    impl ProtectedStorage for Unwinding {
        fn reserve(bytes: usize) -> Option<Self> {
            (bytes == HELD).then_some(())?;
            Some(Self([0; HELD]))
        }
    }

    impl Drop for Unwinding {
        fn drop(&mut self) {
            let (drops, erased) = DROPS.get();
            DROPS.set((drops + 1, erased && self.0.iter().all(|byte| *byte == 0)));
            panic!("the storage's destructor unwinds");
        }
    }

    /// A destructor that unwinds inside cleanup ran once, over erased bytes:
    /// the buffer is recorded freed, and cleanup completes without it.
    #[test]
    fn a_storages_unwinding_destructor_runs_once() {
        type Value = Protected<Unwinding>;
        let source = [0x5a_u8; HELD];
        let mut policy = Limits::unlimited();
        let mut value = MaybeUninit::<Value>::uninit();
        let mut state = BufferState::<Reservation>::INITIAL;
        let mut pending = Pending::new(policy.owner().expect("an ordinary family mints an owner"));
        // SAFETY: the destination is uninitialized and owned by this
        // fixture; construction and cleanup reach it only through the slot
        // paired with its state.
        let mut slot = unsafe {
            Slot::new(
                Place::<Value, Build>::root(NonNull::from(&mut value)),
                &mut state,
            )
        };
        crate::bounded::within_steps("a protected value's construction", 16, || {
            match super::super::text::copy_buffer::<Value, Limits>(
                &source,
                slot.reborrow(),
                &mut pending,
                &mut policy,
            )
            .expect("an unlimited policy builds the value")
            {
                Built::Done => ControlFlow::Break(()),
                Built::Progress => ControlFlow::Continue(()),
            }
        });
        let mut unwound = 0;
        crate::bounded::within_steps("a protected value's cleanup", 16, || {
            match catch_unwind(AssertUnwindSafe(|| {
                with_cleanup(&mut policy, |cleanup| {
                    reclaim_buffer::<Value, Limits>(slot.reborrow(), cleanup)
                })
            })) {
                Ok(Ok(Reclaimed::Done)) => ControlFlow::Break(()),
                Ok(Ok(Reclaimed::Progress)) => ControlFlow::Continue(()),
                Ok(Ok(Reclaimed::Waiting)) => panic!("a buffer's cleanup waits on no queue"),
                Ok(Err(error)) => panic!("an unlimited policy refused cleanup: {error:?}"),
                Err(_) => {
                    unwound += 1;
                    ControlFlow::Continue(())
                }
            }
        });
        assert_eq!(unwound, 1);
        assert_eq!(DROPS.get(), (1, true));
        assert_eq!(policy.live_bytes(), 0);
    }
}
