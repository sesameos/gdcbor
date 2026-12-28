//! The schema protocol: the constant-work instructions a source answers,
//! the entry cursors an unordered map may hand the engine, and their
//! thread-transfer and cursor-storage contracts.
import_stdlib!();

#[cfg(any(feature = "hashbrown", feature = "custom-std-collections"))]
use super::buckets::Buckets;
use crate::bounded::{Argument, MajorType};
use core::fmt;
use core::mem::{MaybeUninit, align_of, needs_drop, size_of};

/// A value described by bounded-work instructions.
///
/// Implementations must not scan fields, allocate, or recursively visit
/// children while producing an instruction. An unordered map yields its
/// entries one per instruction ([`Instruction::Entry`]), or hands the engine
/// a cursor ([`Instruction::Entries`]) or, for a hash table, the table
/// itself (`Instruction::Buckets`), whose buckets only the engine inspects,
/// each window of controls admitted first. References and representation
/// must remain stable for the preparation borrow. Implementing this safe
/// trait does not authorize transferring retained instructions or cursors
/// between threads; owned preparation additionally requires the recursive
/// safety contract of [`TransferableSchema`].
pub trait Schema {
    /// The instruction at `index`, answered in constant work.
    fn instruction(&self, index: usize) -> Instruction<'_>;
}

/// A schema whose complete retained traversal can move between threads.
///
/// Borrowed preparation needs only `Schema`; owning transferable preparation
/// requires this additional, explicit safety proof.
///
/// # Safety
/// An implementation keeps three obligations, and the `// SAFETY:` comment
/// on it names each as `label:` (`tests/unsafe_census.rs`, `UNSAFE_TRAITS`,
/// which lists every implementation):
///
/// - *references*: every reference returned by every reachable instruction
///   remains valid and safe to access on any thread while the root is
///   retained unchanged: descendants, pending entry values, entry sources,
///   text, bytes and bignum digits, even when the root does not own them
///   directly.
/// - *cursors*: every initialized `Entries` slot reachable from this schema
///   permits thread transfer at every suspension point, and no cursor relies
///   on thread-local state or thread-affine resources.
/// - *recursion*: both hold for every reachable descendant; `Self: Sync`
///   alone does not establish them.
///
/// ```compile_fail,E0277
/// use dcbor::bounded::encoding::{Schema, Instruction, TransferableSchema};
/// struct Root;
/// impl Schema for Root {
///     fn instruction(&self, _: usize) -> Instruction<'_> { Instruction::End }
/// }
/// fn transferable<T: TransferableSchema>() {}
/// // Sync and a safe Schema implementation do not grant transfer authority.
/// transferable::<Root>();
/// ```
///
/// A transferable container cannot promote a safe-only descendant:
/// ```compile_fail,E0277
/// use dcbor::bounded::encoding::{Schema, Instruction, TransferableSchema};
/// struct Child;
/// impl Schema for Child {
///     fn instruction(&self, _: usize) -> Instruction<'_> { Instruction::End }
/// }
/// fn transferable<T: TransferableSchema>() {}
/// transferable::<Vec<Child>>();
/// ```
pub unsafe trait TransferableSchema: Schema + Sync {}

macro_rules! transferable_scalars {
    ($($ty:ty),* $(,)?) => {$(
        // SAFETY: references: a scalar's instructions are heads, retaining
        // no external state; a string's and a byte string's expose only the
        // immutable storage their root holds. cursors: none, no instruction
        // is `Entries`. recursion: none, no instruction is a child.
        unsafe impl TransferableSchema for $ty {}
    )*};
}
transferable_scalars!(
    u8,
    u16,
    u32,
    u64,
    i8,
    i16,
    i32,
    i64,
    bool,
    String,
    str,
    crate::ByteString
);

// SAFETY: references: its instructions are its slice's, a head and a child
// reference to each element the vector holds immutably while retained.
// cursors: none of its own. recursion: every element is `T:
// TransferableSchema`.
unsafe impl<T: TransferableSchema> TransferableSchema for Vec<T> {}
// SAFETY: references: its instructions are its slice's, a head and a child
// reference to each element held inline. cursors: none of its own.
// recursion: every element is `T: TransferableSchema`.
unsafe impl<T: TransferableSchema, const N: usize> TransferableSchema for [T; N] {}
// SAFETY: references: its instructions are its content's, held immutably
// behind the box while retained. cursors: none of its own. recursion: the
// content is `T: TransferableSchema`.
unsafe impl<T: TransferableSchema + ?Sized> TransferableSchema for Box<T> {}

/// One bounded-work schema instruction.
///
/// Feature-gated variants (`Bignum`, `Buckets`) exist only in the builds
/// that encode them; the enum is non-exhaustive so enabling a feature never
/// breaks a downstream match.
#[non_exhaustive]
pub enum Instruction<'a> {
    /// A head: its major type and argument.
    Head(MajorType, Argument),
    /// A text string, normalized to NFC by the engine.
    Text(&'a str),
    /// Bytes written as they are: a byte string's payload, after its head, or
    /// one whole item already encoded.
    Bytes(&'a [u8]),
    /// A nested value.
    Child(&'a dyn Schema),
    /// Begin a map whose present fields are counted as they are visited,
    /// its head written into a gap once `End` knows the count.
    Map,
    /// Begin a map of exactly this many present fields, its head written
    /// at once; `End` refuses any other number of fields visited.
    CountedMap(u64),
    /// One field of the field map this source began: its integer key and
    /// its value, `None` when omitted.
    Field(u64, Option<&'a dyn Schema>),
    /// Begin a map whose entries are ordered by their prepared key bytes,
    /// its head written into a gap once `End` knows the count.
    UnorderedMap,
    /// Begin a map of exactly this many entries ordered by their prepared
    /// key bytes, its head written at once. The map ends once that many
    /// entries are yielded, its source asked for nothing further; an `End`
    /// before them is refused. A source states the count of the entries it
    /// holds.
    CountedUnorderedMap(u64),
    /// Values the source examines to produce its next instruction, such as
    /// the presence of each optional field a `CountedMap` counts: admitted
    /// before that instruction is requested.
    Inspect(u64),
    /// A bignum: its tag, then the byte string of its magnitude's
    /// big-endian bytes, less one when `negative`, read from its digits a
    /// quantum at a time (`bigint.rs`).
    #[cfg(feature = "num-bigint")]
    Bignum {
        magnitude: &'a num_bigint::BigUint,
        negative: bool,
    },
    /// One entry of the unordered map this source began, its key and its
    /// value: the next instruction is the next index. A source inspects
    /// nothing to produce it.
    Entry(&'a dyn Schema, &'a dyn Schema),
    /// The entries of the unordered map this source began, drawn from a
    /// cursor the engine retains, for collections without positional access.
    /// Valid once per map, before any entry; no further instruction of this
    /// source is requested.
    Entries(&'a dyn Entries),
    /// The hash table whose entries are the unordered map this source
    /// began, enumerated by the engine's one bucket traversal
    /// (`buckets::BucketEnumeration`), a window of controls admitted before it is
    /// inspected. Valid once per map, before any entry; no further
    /// instruction of this source is requested.
    #[cfg(any(feature = "hashbrown", feature = "custom-std-collections"))]
    Buckets(&'a dyn Buckets),
    /// The source value is outside the dCBOR profile; preparation fails with
    /// [`crate::bounded::BoundedError::OutOfRange`].
    OutOfRange,
    /// The source's last instruction.
    End,
}

/// The variant and its scalar operands; references are named, not followed.
impl fmt::Debug for Instruction<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Head(major, argument) => {
                f.debug_tuple("Head").field(major).field(argument).finish()
            }
            Self::Text(text) => f.debug_tuple("Text").field(&text.len()).finish(),
            Self::Bytes(bytes) => f.debug_tuple("Bytes").field(&bytes.len()).finish(),
            Self::Child(_) => f.write_str("Child"),
            Self::Map => f.write_str("Map"),
            Self::CountedMap(count) => f.debug_tuple("CountedMap").field(count).finish(),
            Self::Field(key, value) => f
                .debug_tuple("Field")
                .field(key)
                .field(&value.is_some())
                .finish(),
            Self::UnorderedMap => f.write_str("UnorderedMap"),
            Self::CountedUnorderedMap(count) => {
                f.debug_tuple("CountedUnorderedMap").field(count).finish()
            }
            Self::Inspect(values) => f.debug_tuple("Inspect").field(values).finish(),
            #[cfg(feature = "num-bigint")]
            Self::Bignum { negative, .. } => f
                .debug_struct("Bignum")
                .field("negative", negative)
                .finish_non_exhaustive(),
            Self::Entry(..) => f.write_str("Entry"),
            Self::Entries(_) => f.write_str("Entries"),
            #[cfg(any(feature = "hashbrown", feature = "custom-std-collections"))]
            Self::Buckets(_) => f.write_str("Buckets"),
            Self::OutOfRange => f.write_str("OutOfRange"),
            Self::End => f.write_str("End"),
        }
    }
}

/// Bytes of inline cursor storage an [`Entries`] source may use. The cursor
/// arena's element write-extent assertion checks the slot and source reference
/// together against the quantum on the target toolchain.
pub const SLOT_BYTES: usize = 48;

/// Inline storage for one [`Entries`] cursor, retained in the engine's cursor
/// arena and relocated with it by bitwise copy.
///
/// `Copy` is the arena's relocation, not a license to duplicate a live
/// cursor: [`Self::put`] admits only cursors that need no drop, so a copy is
/// exactly the move the arena performs, and the engine reads a slot only at
/// its one position in the arena.
#[derive(Clone, Copy)]
#[repr(C, align(8))]
pub struct CursorSlot {
    bytes: [MaybeUninit<u8>; SLOT_BYTES],
}

/// The slot's bytes are an opaque cursor: only its size is shown.
impl fmt::Debug for CursorSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CursorSlot")
            .field("bytes", &SLOT_BYTES)
            .finish()
    }
}

/// The one compile-time check of a cursor type `C`: it fits a slot, is no
/// more aligned than one, and owns nothing that needs dropping. Evaluated
/// where a slot is read or written as a `C`, so a violation fails to compile
/// there (E0080).
struct Fits<C>(core::marker::PhantomData<C>);

impl<C> Fits<C> {
    const CHECK: () = {
        assert!(size_of::<C>() <= SLOT_BYTES, "a cursor exceeds SLOT_BYTES");
        assert!(
            align_of::<C>() <= align_of::<CursorSlot>(),
            "a cursor is more aligned than its slot"
        );
        assert!(!needs_drop::<C>(), "a cursor needs dropping");
    };
}

impl CursorSlot {
    /// An empty slot, holding no cursor.
    pub(super) const fn new() -> Self {
        Self {
            bytes: [MaybeUninit::uninit(); SLOT_BYTES],
        }
    }

    /// Store `cursor`. A cursor that does not fit, is more aligned than the
    /// slot, or needs dropping fails to compile ([`Fits`]).
    pub fn put<C>(&mut self, cursor: C) {
        let () = Fits::<C>::CHECK;
        // SAFETY: the storage is large and aligned enough for `C` (`Fits`).
        unsafe { self.bytes.as_mut_ptr().cast::<C>().write(cursor) };
    }

    /// The stored cursor, exclusively.
    ///
    /// # Safety
    /// The slot holds a `C` stored by [`Self::put`].
    pub unsafe fn get<C>(&mut self) -> &mut C {
        let () = Fits::<C>::CHECK;
        // SAFETY: forwarded from the caller; `Fits` holds for every `C` a
        // `put` could have stored.
        unsafe { &mut *self.bytes.as_mut_ptr().cast::<C>() }
    }

    /// The stored cursor, shared: [`Self::get`] for an observation.
    ///
    /// # Safety
    /// The slot holds a `C` stored by [`Self::put`].
    pub unsafe fn peek<C>(&self) -> &C {
        let () = Fits::<C>::CHECK;
        // SAFETY: as `get`.
        unsafe { &*self.bytes.as_ptr().cast::<C>() }
    }
}

/// What one admitted step of an [`Entries`] cursor reached.
pub enum EntryStep<'a> {
    /// One structural transition, such as a descent or an ascent; no entry.
    Progress,
    /// The next entry.
    Entry(&'a dyn Schema, &'a dyn Schema),
    /// Every entry was yielded.
    End,
}

/// The variant; an entry's references are named, not followed.
impl fmt::Debug for EntryStep<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Progress => "Progress",
            Self::Entry(..) => "Entry",
            Self::End => "End",
        })
    }
}

/// A map source traversed by a cursor it keeps in a [`CursorSlot`].
///
/// `start` and each `next` perform at most [`Self::moves`] node moves beyond
/// the one transition the engine's instruction admits, and the engine admits
/// those moves first: an ordered tree's stepped cursor makes one transition
/// per call and states none; a tree's iterator states its height's ascent
/// and descent. No call compares keys or searches.
///
/// # Safety
/// An implementation keeps three obligations, and the `// SAFETY:` comment
/// on it names each as `label:`, with the resource obligation below as
/// `moves:` (`tests/unsafe_census.rs`, `UNSAFE_TRAITS`, which lists every
/// implementation):
///
/// - *cursor type*: `start` must [`CursorSlot::put`] a cursor that `next`
///   reads back as the same type.
/// - *self-reference*: the cursor may borrow `self`, which the preparation
///   borrow keeps unchanged; it must not refer to its own storage, because
///   the arena holding it moves.
/// - *transfer*: when reachable from a `TransferableSchema`, the initialized
///   cursor and every reference it yields satisfy that trait's recursive
///   thread-transfer contract at every suspension point. A slot's size and
///   lack of drop glue do not establish it.
///
/// [`Self::ordered`] is no obligation: a source claiming canonical order is
/// checked key by key against the key before it, and one yielding keys out
/// of order is refused [`crate::bounded::BoundedError::PlanMismatch`], so a
/// false claim refuses, never misencodes.
///
/// # Resource obligation
/// Not memory safety, and so not part of the `unsafe` contract above:
/// *moves*: `start` and each `next` make at most [`Self::moves`] node moves
/// beyond their one transition, and [`Self::moves`] is fixed for the borrow.
/// The engine admits that many before each call; the moves happen inside
/// the cursor's own code, so the resource bounds hold for a cursor only
/// under this obligation, which is part of their trusted domain
/// (`tests/resumable/CONTRACT.md`, "Admission route and trusted domain").
pub unsafe trait Entries {
    /// Store this source's cursor in `slot`, before its first transition.
    fn start(&self, slot: &mut CursorSlot);

    /// The most node moves `start` or one `next` makes beyond one
    /// transition, computed in constant time.
    fn moves(&self) -> u64;

    /// Whether the entries come in the canonical order of their encoded
    /// keys, as a tree keyed by those encodings yields them: the engine
    /// checks the order in one pass over adjacent keys instead of sorting.
    fn ordered(&self) -> bool;

    /// One transition of the cursor.
    ///
    /// # Safety
    /// `slot` was started by this source.
    unsafe fn next<'a>(&'a self, slot: &mut CursorSlot) -> EntryStep<'a>;
}
