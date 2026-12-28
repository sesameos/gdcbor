//! The terminal policy capability: what a decode scope's last reference
//! mints to finish its records once its scheduler has gone away. Its own
//! module, so the `unsafe` contract its implementers keep is the only unsafe
//! this module's code holds, and the privacy scope that contract's trust
//! boundary covers is this module alone, never the bounded engine whose
//! traits it extends.
use super::Allocator;

/// A policy that can finish a decode scope after its scheduler has gone away.
/// Credit its holder can no longer reach a policy to settle is settled by
/// the holder's own [`super::Retained`] custody into its origin, not through
/// this trait.
///
/// # Safety
/// An implementation keeps four obligations, and the `// SAFETY:` comment on
/// it names each as `label:` (`tests/unsafe_census.rs`, `UNSAFE_TRAITS`,
/// which lists every implementation):
///
/// - *terminal*: `terminal` neither allocates nor unwinds, and neither does
///   dropping its result while `permit` lives. A drain borrows the permit for
///   its whole run, past the policy's drop, so whatever the permit owns, a
///   caller's code included, is never released by that drop. The argument
///   rests on this ownership, never on what a caller was asked not to do.
/// - *traverse*: the returned policy's `traverse` and `reclaim` always
///   succeed, do bounded allocation-free work, and never unwind.
/// - *allocate*: the returned policy's `allocate` allocates nothing:
///   reclamation is forbidden from requesting new storage.
/// - *borrow*: the returned policy does not borrow `permit`.
pub unsafe trait TerminalAllocator: Allocator + Sized {
    fn terminal(permit: &Self::Permit) -> Self;
}
