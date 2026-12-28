//! A source's shape: the counts its preparation depends on, measured by the
//! preparation's own first pass ([`Shape::of`]) or declared per value family
//! before anything is inspected ([`ShapeFamily`], [`discovery_bound`]).
use super::bounds::measure_bound;
use super::preparation::Preparation;
use super::schema::Schema;
use super::text_scan::MeasuredText;
use super::units::PLANNED;
use crate::bounded::decode::initialization::in_place;
use crate::bounded::text_cursor::TextShape;
use crate::bounded::{
    Allocator, BoundedError, BoundedResult, Family, MAX_HEAD_LEN, ResourceBound, SYMBOLIC_DEPTH,
    WriteWork, add, mul, widen,
};

/// The measurement pass's state: the shape counted so far, the text being
/// scanned, and the unordered maps the current value lies within. Plain
/// data, held in the preparation itself. The one owner of shape counting:
/// its fields are private, and the pass reports each event it counts
/// through one method here, every count checked.
#[derive(Default)]
pub(super) struct Measurement {
    shape: Shape,
    text: MeasuredText,
    within: u64,
}

impl Measurement {
    /// The shape counted so far.
    pub(super) fn shape(&self) -> Shape {
        self.shape
    }

    /// The bytes of the text being scanned read so far.
    pub(super) fn text_at(&self) -> usize {
        self.text.at
    }

    /// The encoding's bytes counted so far, as an offset into it.
    pub(super) fn extent<R>(&self) -> Result<usize, BoundedError<R>> {
        usize::try_from(self.shape.extent).map_err(|_| BoundedError::Overflow)
    }

    /// `bytes` more of the encoding: a head, a payload, a key.
    pub(super) fn encoded<R>(&mut self, bytes: u64) -> Result<(), BoundedError<R>> {
        self.shape.extent = add(self.shape.extent, bytes)?;
        Ok(())
    }

    /// One instruction answered or cursor transition made.
    pub(super) fn instruction<R>(&mut self) -> Result<(), BoundedError<R>> {
        self.shape.instructions = add(self.shape.instructions, 1)?;
        Ok(())
    }

    /// `count` values a source examined for its next instruction.
    pub(super) fn inspected<R>(&mut self, count: u64) -> Result<(), BoundedError<R>> {
        self.shape.inspected = add(self.shape.inspected, count)?;
        Ok(())
    }

    /// `frames` open at once.
    pub(super) fn frames(&mut self, frames: u64) {
        self.shape.depth = self.shape.depth.max(frames);
    }

    /// `count` node moves an entry cursor stated.
    pub(super) fn moved<R>(&mut self, count: u64) -> Result<(), BoundedError<R>> {
        self.shape.moves = add(self.shape.moves, count)?;
        Ok(())
    }

    /// A hash table of `buckets` buckets begun.
    #[cfg(any(feature = "hashbrown", feature = "custom-std-collections"))]
    pub(super) fn bucket_table<R>(&mut self, buckets: u64) -> Result<(), BoundedError<R>> {
        self.shape.bucket_tables = add(self.shape.bucket_tables, 1)?;
        self.shape.buckets = add(self.shape.buckets, buckets)?;
        Ok(())
    }

    /// One entry a hash table yielded.
    #[cfg(any(feature = "hashbrown", feature = "custom-std-collections"))]
    pub(super) fn bucket_entry<R>(&mut self) -> Result<(), BoundedError<R>> {
        self.shape.bucket_entries = add(self.shape.bucket_entries, 1)?;
        Ok(())
    }

    /// One unordered map's entry begun: its start, the encoding's bytes so
    /// far.
    pub(super) fn entry<R>(&mut self) -> Result<usize, BoundedError<R>> {
        self.shape.entries = add(self.shape.entries, 1)?;
        self.extent()
    }

    /// One bignum of `digits` digits, encoded in `bytes`.
    #[cfg(feature = "num-bigint")]
    pub(super) fn bignum<R>(&mut self, digits: u64, bytes: u64) -> Result<(), BoundedError<R>> {
        self.shape.bignums = add(self.shape.bignums, 1)?;
        self.shape.digits = add(self.shape.digits, digits)?;
        self.encoded(bytes)
    }

    /// A map begun, unordered or not: its data's start, the encoding's bytes
    /// so far, its head counted when it closes ([`Self::close_map`]).
    pub(super) fn open_map<R>(&mut self, unordered: bool) -> Result<usize, BoundedError<R>> {
        self.shape.maps = add(self.shape.maps, 1)?;
        if unordered {
            self.shape.unordered = add(self.shape.unordered, 1)?;
            self.within = add(self.within, 1)?;
            self.shape.unordered_depth = self.shape.unordered_depth.max(self.within);
        }
        self.extent()
    }

    /// A map of `count` entries closed, its head of `head` bytes counted.
    /// An unordered one, its data from `data_start` and its keys' bytes
    /// `key_bytes`, merged in `levels`, also adds its ordering's counts and
    /// leaves its nesting.
    pub(super) fn close_map<R>(
        &mut self,
        unordered: Option<(usize, usize, u64)>,
        count: u64,
        head: u64,
    ) -> Result<(), BoundedError<R>> {
        if let Some((data_start, key_bytes, levels)) = unordered {
            let shape = &mut self.shape;
            let payload = shape
                .extent
                .checked_sub(widen(data_start)?)
                .ok_or(BoundedError::PlanMismatch)?;
            shape.widest = shape.widest.max(count);
            shape.merge_levels = add(shape.merge_levels, levels)?;
            shape.merges = add(shape.merges, mul(count, levels)?)?;
            shape.key_merges = add(shape.key_merges, mul(widen(key_bytes)?, levels)?)?;
            shape.payloads = add(shape.payloads, payload)?;
            shape.payload_probes = add(shape.payload_probes, mul(payload, levels)?)?;
            shape.largest_payload = shape.largest_payload.max(payload);
            self.within = self
                .within
                .checked_sub(1)
                .ok_or(BoundedError::PlanMismatch)?;
        }
        self.encoded(head)
    }

    /// A new text's scan begun.
    pub(super) fn begin_text(&mut self) {
        self.text = MeasuredText::default();
    }

    /// One admitted window of the text's scan: its shape once the whole text
    /// is counted, `None` before.
    pub(super) fn scan_text<B: crate::bounded::Budget>(
        &mut self,
        text: &str,
        b: &mut B,
    ) -> crate::bounded::BoundedResult<Option<TextShape>, B> {
        Ok(self.text.step(text, b)?.then(|| self.text.finish()))
    }

    /// A text of shape `text` counted: normalized within `normalization`,
    /// encoded in at most `bytes`.
    pub(super) fn text<R>(
        &mut self,
        text: TextShape,
        normalization: ResourceBound,
        bytes: u64,
    ) -> Result<(), BoundedError<R>> {
        let shape = &mut self.shape;
        shape.texts = add(shape.texts, 1)?;
        shape.text_bytes = add(shape.text_bytes, text.bytes)?;
        shape.longest_text = shape.longest_text.larger(text);
        shape.normalization = shape
            .normalization
            .checked_followed_by(normalization)
            .ok_or(BoundedError::Overflow)?;
        self.encoded(bytes)
    }
}

in_place! {
    /// One unit per field of the shape, of the text scan, and the nesting:
    /// the state `Default` builds, which the preparation's construction test
    /// pins (`preparation::tests::engine`).
    impl InitSteps for Measurement {}
    // SAFETY: each unit is one admitted scalar field write through the
    // slot's place by field syntax, the count advanced by one after it;
    // plain data, so nothing is acquired. Refused past its last unit.
    unsafe impl<A: Allocator> Initialize<A> for Measurement {
        fn initialize_step((): ()) {
            parts();
            fields(
                shape.instructions = || 0,
                shape.bucket_tables = || 0,
                shape.buckets = || 0,
                shape.bucket_entries = || 0,
                shape.depth = || 0,
                shape.maps = || 0,
                shape.unordered = || 0,
                shape.entries = || 0,
                shape.widest = || 0,
                shape.merge_levels = || 0,
                shape.merges = || 0,
                shape.extent = || 0,
                shape.key_merges = || 0,
                shape.payloads = || 0,
                shape.payload_probes = || 0,
                shape.largest_payload = || 0,
                shape.unordered_depth = || 0,
                shape.texts = || 0,
                shape.text_bytes = || 0,
                shape.longest_text = TextShape::default,
                shape.normalization = ResourceBound::default,
                shape.inspected = || 0,
                shape.moves = || 0,
                shape.bignums = || 0,
                shape.digits = || 0,
                text.shape = TextShape::default,
                text.run = || 0,
                text.at = || 0,
                within = || 0,
            );
        }
    }
}

/// What a source's retained preparation depends on, each at most.
///
/// A caller-constructible input of the bounds: a caller prices a declared
/// shape ([`super::prepare_bound`]) by building one, so every count is a
/// public field and the struct is exhaustive by contract.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Shape {
    /// The schema instructions it answers and the entry cursor transitions
    /// it makes: every `End` and omitted field included, each inspecting at
    /// most a head.
    pub instructions: u64,
    /// The hash tables it enumerates (`Instruction::Buckets`).
    pub bucket_tables: u64,
    /// Their buckets, all together: every control admitted once.
    pub buckets: u64,
    /// Their entries, all together.
    pub bucket_entries: u64,
    /// The most frames open at once: the root and each child within its
    /// parent. The engine refuses more than [`SYMBOLIC_DEPTH`].
    pub depth: u64,
    /// The maps it begins, of either kind: each holds a header gap.
    pub maps: u64,
    /// The unordered maps among them: each is compacted, ordered, checked
    /// and permuted.
    pub unordered: u64,
    /// The entries of all its unordered maps together.
    pub entries: u64,
    /// The most entries `w` of any one unordered map: no lookup probes more
    /// than `floor(log2 w) + 1` entries.
    pub widest: u64,
    /// Each unordered map's merge levels, at most `floor(log2 e) + 1` for its
    /// `e` entries, all together.
    pub merge_levels: u64,
    /// Each unordered map's entries times its merge levels, all together.
    pub merges: u64,
    /// The most bytes its encoding has: heads, byte strings and map heads
    /// exactly, each text at most its decomposed parts' bytes and head, each
    /// bignum at most its digits' bytes.
    pub extent: u64,
    /// Each unordered map's key bytes, at most, times its merge levels, all
    /// together.
    pub key_merges: u64,
    /// The payload bytes of each unordered map, at most, all together.
    pub payloads: u64,
    /// Each unordered map's payload bytes times its lookup probes, all
    /// together.
    pub payload_probes: u64,
    /// The most payload bytes of any one unordered map: its permutation's
    /// bitmap holds a bit for each.
    pub largest_payload: u64,
    /// The most unordered maps any one value lies within, itself included.
    pub unordered_depth: u64,
    /// Its source texts.
    pub texts: u64,
    /// The bytes of all its source texts together.
    pub text_bytes: u64,
    /// The larger of its source texts in every count.
    pub longest_text: TextShape,
    /// The sum of each source text's
    /// [`crate::bounded::text_cursor::normalization_bound`], one after
    /// another, each released before the next.
    pub normalization: ResourceBound,
    /// The values its sources examine for their next instructions, all
    /// together.
    pub inspected: u64,
    /// The node moves its entry cursors state, all together: each cursor's
    /// stated moves per transition, twice for the transition that starts it.
    pub moves: u64,
    /// Its bignums.
    pub bignums: u64,
    /// The 64-bit digits of all its bignums together.
    pub digits: u64,
}

impl Shape {
    /// The shape of `source`: a [`Preparation`]'s measurement pass driven to
    /// its completion under `budget`. On every path the preparation's drop
    /// releases its traversal storage, releases its acquisitions paid for,
    /// so a refusal ends the call with nothing admitted after it. Its bound
    /// is [`measure_bound`]; a retained [`Preparation`] suspends and
    /// resumes the same measurement ([`Preparation::shape`]).
    ///
    /// # Errors
    /// The budget's refusal, or the source's protocol violation, depth or
    /// range error, as the preparation reports it. The budget bounds the
    /// run: every unit admits a value or requests a byte.
    pub fn of<A: Allocator>(source: &dyn Schema, budget: &mut A) -> BoundedResult<Self, A> {
        let mut preparation = Preparation::<A::Permit, A::Origin>::new(source);
        loop {
            if let Some(shape) = preparation.measure_step(budget)? {
                return Ok(shape);
            }
        }
    }

    /// The most bytes its plan appends: its extent, and a widest head's gap
    /// per map. The cap of the plan's arena, which publication hands over as
    /// the encoding.
    ///
    /// # Errors
    /// [`BoundedError::Overflow`] when the count does not fit in `u64`.
    pub fn appended<R>(&self) -> Result<u64, BoundedError<R>> {
        add(self.extent, mul(self.maps, widen(MAX_HEAD_LEN)?)?)
    }
}

/// `floor(log2 n) + 1` for `n` at least one, and one for none: at least the
/// levels a merge of `n` entries passes (`ceil(log2 n)`), and the probes a
/// binary lookup among them makes.
pub(super) fn levels<R>(n: u64) -> Result<u64, BoundedError<R>> {
    add(u64::from(n.max(1).ilog2()), 1)
}

/// One family of the values a shape's walk admits, named by the instructions
/// its source answers, with the sizes it declares, its children excluded.
///
/// Each child is a family of its own, so a value's discovery is the sum over
/// its nodes' families. Each family's discovery bound, B_shape, is the work
/// of [`measure_bound`] of its declared counts ([`Self::shape`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ShapeFamily {
    /// A value of one head, or one item already encoded: `Head` or `Bytes`,
    /// `End`.
    Scalar,
    /// A byte string: `Head`, `Bytes`, `End`.
    Bytes,
    /// A text of `bytes` bytes: `Text`, `End`, its bytes scanned once.
    Text { bytes: u64 },
    /// An array of `elements` elements: `Head`, a `Child` each, `End`.
    Array { elements: u64 },
    /// A tagged value: `Head`, `Child`, `End`.
    Tagged,
    /// A value standing for one child, a present option: `Child`, `End`.
    Wrapped,
    /// A field map of `fields` fields: `Map` or `CountedMap`, a `Field`
    /// each, `End`.
    FieldMap { fields: u64 },
    /// An unordered map yielding its `entries` entries one per instruction.
    EntryMap { entries: u64 },
    /// An unordered map of `entries` entries drawn by an entry cursor that
    /// states `moves` node moves per transition: `UnorderedMap`, `Entries`,
    /// a transition per entry and one to end, the first transition's moves
    /// twice.
    CursorMap { entries: u64, moves: u64 },
    /// A hash table of `buckets` buckets and `entries` entries enumerated by
    /// the bucket cursor; of no entries, the map ends at its declared count
    /// before `Buckets` is requested.
    #[cfg(any(feature = "hashbrown", feature = "custom-std-collections"))]
    BucketMap { buckets: u64, entries: u64 },
    /// `values` values a source inspects before its next instruction.
    Inspect { values: u64 },
    /// A bignum: `Bignum`, `End`, its digits the preparation's to read.
    #[cfg(feature = "num-bigint")]
    Bignum,
}

impl ShapeFamily {
    /// The counts this family declares, those [`measure_bound`] reads: its
    /// instructions, frames, maps and entries, node moves, inspections,
    /// texts and their bytes, and hash tables.
    ///
    /// # Errors
    /// [`BoundedError::Overflow`] when a count does not fit in `u64`.
    pub fn shape<R>(self) -> Result<Shape, BoundedError<R>> {
        let walked = |instructions| Shape {
            instructions,
            depth: 1,
            ..Shape::default()
        };
        Ok(match self {
            Self::Scalar | Self::Wrapped => walked(2),
            Self::Bytes | Self::Tagged => walked(3),
            Self::Text { bytes } => Shape {
                texts: 1,
                text_bytes: bytes,
                ..walked(2)
            },
            Self::Array { elements } => walked(add(elements, 2)?),
            Self::FieldMap { fields } => Shape {
                maps: 1,
                ..walked(add(fields, 2)?)
            },
            Self::EntryMap { entries } => Shape {
                maps: 1,
                unordered: 1,
                entries,
                ..walked(add(entries, 2)?)
            },
            Self::CursorMap { entries, moves } => Shape {
                moves: mul(moves, add(entries, 2)?)?,
                maps: 1,
                unordered: 1,
                entries,
                ..walked(add(entries, 3)?)
            },
            // A counted map of none ends before its table is asked for
            // (`MapFrame::counted_complete`).
            #[cfg(any(feature = "hashbrown", feature = "custom-std-collections"))]
            Self::BucketMap { entries: 0, .. } => Shape {
                maps: 1,
                unordered: 1,
                ..walked(2)
            },
            #[cfg(any(feature = "hashbrown", feature = "custom-std-collections"))]
            Self::BucketMap { buckets, entries } => Shape {
                maps: 1,
                unordered: 1,
                entries,
                bucket_tables: 1,
                buckets,
                bucket_entries: entries,
                ..walked(3)
            },
            Self::Inspect { values } => Shape {
                instructions: 1,
                inspected: values,
                ..Shape::default()
            },
            #[cfg(feature = "num-bigint")]
            Self::Bignum => walked(2),
        })
    }

    /// This family's discovery bound, B_shape: the work of
    /// [`measure_bound`] of its declared counts ([`Self::shape`]).
    ///
    /// # Errors
    /// [`BoundedError::Overflow`] when the bound does not fit in `u64`.
    pub fn discovery<R>(self) -> Result<WriteWork, BoundedError<R>> {
        Ok(measure_bound::<(), Family, R>(self.shape()?)?.work())
    }
}

/// `total` with `part`'s declared counts added: the counts
/// [`measure_bound`] reads, summed over the families of one value, the
/// frames open at once at most their sum and the engine's depth limit.
pub(super) fn walked_counts<R>(total: Shape, part: Shape) -> Result<Shape, BoundedError<R>> {
    Ok(Shape {
        instructions: add(total.instructions, part.instructions)?,
        moves: add(total.moves, part.moves)?,
        inspected: add(total.inspected, part.inspected)?,
        texts: add(total.texts, part.texts)?,
        text_bytes: add(total.text_bytes, part.text_bytes)?,
        bucket_tables: add(total.bucket_tables, part.bucket_tables)?,
        buckets: add(total.buckets, part.buckets)?,
        bucket_entries: add(total.bucket_entries, part.bucket_entries)?,
        depth: add(total.depth, part.depth)?.min(SYMBOLIC_DEPTH as u64),
        maps: add(total.maps, part.maps)?,
        unordered: add(total.unordered, part.unordered)?,
        entries: add(total.entries, part.entries)?,
        ..total
    })
}

/// The planning bound of a value's discovery, priced before anything of it
/// is inspected: what [`Shape::of`] admits measuring a value whose nodes are
/// of `families`, from their declared sizes alone ([`measure_bound`] of
/// their summed counts). Its own work is admitted first, a value per family.
///
/// # Errors
/// The budget's refusal of the pricing, or [`BoundedError::Overflow`] when
/// a count does not fit in `u64`.
pub fn discovery_bound<A: Allocator>(
    families: &[ShapeFamily],
    budget: &mut A,
) -> BoundedResult<ResourceBound, A> {
    PLANNED.admit(budget, widen(families.len())?)?;
    let mut declared = Shape::default();
    for family in families {
        declared = walked_counts(declared, family.shape()?)?;
    }
    measure_bound::<A::Permit, A::Origin, A::Refusal>(declared)
}
