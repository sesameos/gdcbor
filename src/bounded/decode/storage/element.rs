//! What an arena does with the slot an element leaves.
//!
//! Plan bytes and a text's characters are the caller's payload, which may be
//! secret; every other element is the engine's own bookkeeping. An arena of
//! payload erases each slot as its element leaves it, so its spare capacity
//! never holds payload and freeing it once empty frees none. The element type
//! states which it is: neither its size nor the arena's holder can.
extern crate alloc;

use alloc::vec::{IntoIter, Vec};

use crate::bounded::boundary::{Bound, Predicate};
use crate::bounded::decode::construction::stable::QUANTUM;
use crate::bounded::{BoundedError, BoundedResult, Budget, Caller, Capped, TURN, WriteWork, widen};

/// An arena's element ([`super::Storage`]).
///
/// The defaults are bookkeeping's: nothing is erased. Payload implements all
/// three together.
pub trait Element: Sized {
    /// Whether the element is payload, erased from every slot it leaves.
    const PAYLOAD: bool = false;

    /// Erase the elements in `slots`, leaving each a valid value that holds
    /// nothing of what it held. Nothing for bookkeeping.
    fn erase(slots: &mut [Self]) {
        let _ = slots;
    }

    /// The oldest element of `from`, its slot erased once it is read.
    fn take_oldest(from: &mut IntoIter<Self>) -> Option<Self> {
        from.next()
    }
}

/// Overwrite `bytes` bytes from `destination` with zeroes by volatile writes,
/// which the compiler never removes as dead stores before a deallocation. The
/// one such write of the bounded engine.
///
/// # Safety
/// `destination` denotes `bytes` writable bytes the caller holds exclusively,
/// initialized or not, whose value may be overwritten.
pub(crate) unsafe fn overwrite(destination: *mut u8, bytes: usize) {
    for offset in 0..bytes {
        // SAFETY: forwarded from the caller; `offset < bytes`.
        unsafe { destination.add(offset).write_volatile(0) };
    }
}

/// Payload elements: plain data of which all-zero bytes are a valid value.
macro_rules! payload {
    ($($ty:ty),* $(,)?) => {$(
        impl Element for $ty {
            const PAYLOAD: bool = true;

            fn erase(slots: &mut [Self]) {
                let bytes = core::mem::size_of_val(slots);
                // SAFETY: the slice is `bytes` writable bytes borrowed
                // exclusively, and zero is a valid value of the type.
                unsafe { overwrite(slots.as_mut_ptr().cast(), bytes) };
            }

            fn take_oldest(from: &mut IntoIter<Self>) -> Option<Self> {
                let slot = from.as_mut_slice().first_mut()?;
                let value = *slot;
                Self::erase(core::slice::from_mut(slot));
                // Past the slot, whose erased value is discarded.
                from.next();
                Some(value)
            }
        }
    )*};
}

payload!(u8, char);

/// Bookkeeping elements of the engine and of its tests.
macro_rules! bookkeeping {
    ($($ty:ty),* $(,)?) => {$( impl Element for $ty {} )*};
}

bookkeeping!(usize, u32, u64, (usize, usize));

/// Erasing payload: one value and at most a quantum of bytes.
const ERASE: Capped<Caller> = Capped::new(Caller, 1, TURN.bytes);

/// The elements one erasure window holds: a quantum of them.
pub(super) const fn window<T>() -> usize {
    match core::mem::size_of::<T>() {
        0 => QUANTUM,
        size => QUANTUM / size,
    }
}

/// One admitted erasure window of the newest of `items` past the first
/// `keep`: at most a quantum of them erased, then dropped from the vector,
/// which keeps its allocation. A refusal changes nothing.
///
/// # Errors
/// The policy's refusal, or [`BoundedError::PlanMismatch`] for a `keep` past
/// the elements held.
pub(crate) fn erase_newest<T: Element, B: Budget>(
    items: &mut Vec<T>,
    keep: usize,
    budget: &mut B,
) -> BoundedResult<(), B> {
    let held = items
        .len()
        .checked_sub(keep)
        .ok_or(BoundedError::PlanMismatch)?;
    let count = Bound::new(Predicate::Quantum, const { window::<T>() }).clamp(budget, held);
    ERASE.admit(budget, widen(count * core::mem::size_of::<T>())?)?;
    let start = items.len() - count;
    T::erase(&mut items[start..]);
    items.truncate(start);
    Ok(())
}

/// The work of erasing `bytes` payload bytes, newest window first
/// ([`erase_newest`]), in `runs` separate runs, each ending in a window that
/// may be short.
pub(crate) fn erase_work<R>(bytes: u64, runs: u64) -> Result<WriteWork, BoundedError<R>> {
    ERASE.covering(bytes, runs)
}

/// The calls erasing `elements` payload elements takes, one window each.
/// `None` when the count does not fit in `u64`.
pub(crate) fn erasures<T>(elements: usize) -> Option<u64> {
    u64::try_from(elements.div_ceil(const { window::<T>() })).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bounded::Limits;

    /// The bytes of `items`' whole allocation below `written`, read from
    /// the allocation itself, past the vector's length included.
    fn allocation<T>(items: &Vec<T>, written: usize) -> Vec<u8> {
        assert!(written <= items.capacity());
        let bytes = items.as_ptr().cast::<u8>();
        (0..written * core::mem::size_of::<T>())
            // SAFETY: every element below `written` was initialized by the
            // fixture and only overwritten since; the pointer reaches the
            // vector's whole allocation, which is only read.
            .map(|at| unsafe { bytes.add(at).read_volatile() })
            .collect()
    }

    /// Each window erases the newest quantum in the allocation and drops it,
    /// leaving the rest; a refused window changes neither; the work admitted
    /// is what the bound charges.
    #[test]
    fn each_window_erases_the_newest_quantum_and_a_refusal_changes_nothing() {
        for length in [1usize, 63, 64, 65, 130] {
            let mut items = Vec::from_iter(core::iter::repeat_n(0x5au8, length));
            let mut limits = Limits::unlimited();
            let mut left = length;
            while left != 0 {
                limits.refuse_next();
                assert!(matches!(
                    erase_newest(&mut items, 0, &mut limits),
                    Err(BoundedError::Refused(_))
                ));
                limits.clear_refusal();
                assert_eq!(items.len(), left, "a refused window dropped bytes");
                erase_newest(&mut items, 0, &mut limits).unwrap();
                left = left.saturating_sub(64);
                assert_eq!(items.len(), left);
                let bytes = allocation(&items, length);
                assert!(bytes[..left].iter().all(|&byte| byte == 0x5a));
                assert!(bytes[left..].iter().all(|&byte| byte == 0));
            }
            let bound = erase_work::<()>(length as u64, 0).unwrap();
            assert_eq!(limits.used(), bound);
            assert_eq!(erasures::<u8>(length), Some(bound.values));
        }
    }

    /// Characters erase in windows of whole characters, down to `keep` and
    /// no further.
    #[test]
    fn characters_erase_down_to_what_is_kept() {
        let mut items = Vec::from_iter(core::iter::repeat_n('\u{1f600}', 40));
        let mut limits = Limits::unlimited();
        while items.len() != 5 {
            erase_newest(&mut items, 5, &mut limits).unwrap();
        }
        assert_eq!(limits.used(), WriteWork::new(3, 35 * 4));
        assert!(items.iter().all(|&ch| ch == '\u{1f600}'));
        assert!(allocation(&items, 40)[20..].iter().all(|&byte| byte == 0));
        assert!(matches!(
            erase_newest(&mut items, 6, &mut limits),
            Err(BoundedError::PlanMismatch)
        ));
    }

    /// The oldest element is taken with its slot erased behind it.
    #[test]
    fn taking_the_oldest_erases_its_slot() {
        let items = Vec::from([1u8, 2, 3]);
        let start = items.as_ptr();
        let mut from = items.into_iter();
        for expected in 1u8..=3 {
            assert_eq!(u8::take_oldest(&mut from), Some(expected));
            // SAFETY: the iterator keeps its whole allocation until it
            // drops; its first bytes are initialized and only read.
            assert_eq!(
                unsafe { start.add(usize::from(expected) - 1).read_volatile() },
                0
            );
        }
        assert_eq!(u8::take_oldest(&mut from), None);
    }
}
