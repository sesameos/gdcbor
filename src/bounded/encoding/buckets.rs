//! The one traversal of a hash table's buckets: the engine's, admitted a
//! window of controls at a time, over the sealed set of tables whose bucket
//! accessors this crate's forks provide.
use super::schema::Schema;
use super::units::BUCKET_WINDOW;
use super::window::{close_window, window_obligation};
use crate::bounded::boundary::{Bound, Predicate, Valuation, boundary};
use crate::bounded::{
    Acquisition, BoundedError, BoundedResult, Budget, Custodial, CustodySink, Forfeit, Identity,
    Obligation, Origin, Owner, Performer, PermitsObserved, Places, Rate, ResourceBound, Retained,
    Unit, WriteWork, add,
};

places! {
    /// The places bucket enumeration ([`BucketCursor`]) charges, one term of
    /// [`bucket_bound`] each.
    pub(crate) enum BucketPlace {
        Inspection,
        Completion,
    }
}

/// One call of the cursor: one value, and, when the call admits a window,
/// one byte per control of it. A window's controls are admitted once and
/// spent index by index as they are inspected; what is unspent when the
/// enumeration completes is forfeited, never refunded.
const INSPECT: Rate<BucketPlace> = Rate::based(
    BucketPlace::Inspection,
    WriteWork::new(1, 0),
    WriteWork::new(0, 1),
);

/// Completing the enumeration.
const COMPLETE: Unit<BucketPlace> = Unit::new(BucketPlace::Completion, 1, 0);

/// The state of one bucket, read from its one control byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BucketState {
    /// Never occupied since the table was allocated or last cleared.
    Vacant,
    /// Its entry was removed while probe sequences still run past it.
    Deleted,
    /// Holding an entry.
    Full,
}

mod sealed {
    /// Implemented only in this module's parent, for the tables of
    /// [`super::Buckets`]: no other crate can name it.
    pub trait Sealed {}
}

/// The bucket accessors of a hash table the engine enumerates
/// ([`super::Instruction::Buckets`]).
///
/// Sealed: implemented only for std's `HashMap` on the bounded-collection
/// standard library, and hashbrown's `HashMap` and `HashTable` of pairs,
/// whose accessors are this crate's own forks' (one control byte or one
/// group of them per read, no hashing, no key comparison), so no
/// implementation scans more than the engine admits or reports a state the
/// table does not hold. A collection outside the set yields its entries
/// through [`super::Entries`].
///
/// ```compile_fail,E0277
/// use dcbor::bounded::encoding::buckets::Buckets;
/// struct Table;
/// impl Buckets for Table {
///     fn entry_count(&self) -> usize { 0 }
///     fn num_buckets(&self) -> usize { 0 }
///     fn next_full_bucket(&self, _: usize, _: usize) -> Option<usize> { None }
///     fn bucket_state(&self, _: usize) -> Option<dcbor::bounded::encoding::buckets::BucketState> { None }
///     fn entry(&self, _: usize) -> Option<(&dyn dcbor::bounded::encoding::Schema, &dyn dcbor::bounded::encoding::Schema)> { None }
/// }
/// ```
pub trait Buckets: sealed::Sealed {
    /// The entries the table holds.
    fn entry_count(&self) -> usize;

    /// The bucket indices, vacant and deleted ones included.
    fn num_buckets(&self) -> usize;

    /// The least occupied index in `start..end`, `end` at most
    /// [`Self::num_buckets`], found a group of controls at a time.
    fn next_full_bucket(&self, start: usize, end: usize) -> Option<usize>;

    /// The state of the bucket at `index`, or `None` past the last.
    fn bucket_state(&self, index: usize) -> Option<BucketState>;

    /// The entry of the occupied bucket at `index`, as schemas.
    fn entry(&self, index: usize) -> Option<(&dyn Schema, &dyn Schema)>;
}

#[cfg(feature = "hashbrown")]
fn hashbrown_state(state: hashbrown::BucketState) -> BucketState {
    match state {
        hashbrown::BucketState::Vacant => BucketState::Vacant,
        hashbrown::BucketState::Deleted => BucketState::Deleted,
        hashbrown::BucketState::Full => BucketState::Full,
    }
}

#[cfg(feature = "hashbrown")]
impl<K: Schema, V: Schema, S> sealed::Sealed for hashbrown::HashMap<K, V, S> {}

#[cfg(feature = "hashbrown")]
impl<K: Schema, V: Schema, S> Buckets for hashbrown::HashMap<K, V, S> {
    fn entry_count(&self) -> usize {
        hashbrown::HashMap::len(self)
    }

    fn num_buckets(&self) -> usize {
        hashbrown::HashMap::num_buckets(self)
    }

    fn next_full_bucket(&self, start: usize, end: usize) -> Option<usize> {
        hashbrown::HashMap::next_full_bucket(self, start, end)
    }

    fn bucket_state(&self, index: usize) -> Option<BucketState> {
        hashbrown::HashMap::bucket_state(self, index).map(hashbrown_state)
    }

    fn entry(&self, index: usize) -> Option<(&dyn Schema, &dyn Schema)> {
        self.get_bucket(index)
            .map(|(key, value)| (key as &dyn Schema, value as &dyn Schema))
    }
}

#[cfg(feature = "hashbrown")]
impl<K: Schema, V: Schema> sealed::Sealed for hashbrown::HashTable<(K, V)> {}

#[cfg(feature = "hashbrown")]
impl<K: Schema, V: Schema> Buckets for hashbrown::HashTable<(K, V)> {
    fn entry_count(&self) -> usize {
        hashbrown::HashTable::len(self)
    }

    fn num_buckets(&self) -> usize {
        hashbrown::HashTable::num_buckets(self)
    }

    fn next_full_bucket(&self, start: usize, end: usize) -> Option<usize> {
        hashbrown::HashTable::next_full_bucket(self, start, end)
    }

    fn bucket_state(&self, index: usize) -> Option<BucketState> {
        hashbrown::HashTable::bucket_state(self, index).map(hashbrown_state)
    }

    fn entry(&self, index: usize) -> Option<(&dyn Schema, &dyn Schema)> {
        self.get_bucket(index)
            .map(|pair| (&pair.0 as &dyn Schema, &pair.1 as &dyn Schema))
    }
}

#[cfg(feature = "custom-std-collections")]
fn std_state(state: std::collections::hash_map::BucketState) -> BucketState {
    match state {
        std::collections::hash_map::BucketState::Vacant => BucketState::Vacant,
        std::collections::hash_map::BucketState::Deleted => BucketState::Deleted,
        std::collections::hash_map::BucketState::Full => BucketState::Full,
    }
}

#[cfg(feature = "custom-std-collections")]
impl<K: Schema, V: Schema, S> sealed::Sealed for std::collections::HashMap<K, V, S> {}

#[cfg(feature = "custom-std-collections")]
impl<K: Schema, V: Schema, S> Buckets for std::collections::HashMap<K, V, S> {
    fn entry_count(&self) -> usize {
        std::collections::HashMap::len(self)
    }

    fn num_buckets(&self) -> usize {
        std::collections::HashMap::num_buckets(self)
    }

    fn next_full_bucket(&self, start: usize, end: usize) -> Option<usize> {
        std::collections::HashMap::next_full_bucket(self, start, end)
    }

    fn bucket_state(&self, index: usize) -> Option<BucketState> {
        std::collections::HashMap::bucket_state(self, index).map(std_state)
    }

    fn entry(&self, index: usize) -> Option<(&dyn Schema, &dyn Schema)> {
        self.get_bucket(index)
            .map(|(key, value)| (key as &dyn Schema, value as &dyn Schema))
    }
}

/// What one call of a bucket enumeration reached
/// ([`BucketEnumeration::step`]).
pub enum BucketStep<'a> {
    /// Every bucket of the window's credit was vacant or deleted; `index`
    /// is the first of them.
    Vacant { index: usize },
    /// The occupied bucket at `index` and its entry.
    Entry {
        index: usize,
        key: &'a dyn Schema,
        value: &'a dyn Schema,
    },
    /// Every entry was yielded.
    Complete,
    /// The enumeration completed, or failed, earlier.
    Finished,
}

/// The variant and its index; an entry's references are named, not
/// followed.
impl core::fmt::Debug for BucketStep<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Vacant { index } => f.debug_struct("Vacant").field("index", index).finish(),
            Self::Entry { index, .. } => f
                .debug_struct("Entry")
                .field("index", index)
                .finish_non_exhaustive(),
            Self::Complete => f.write_str("Complete"),
            Self::Finished => f.write_str("Finished"),
        }
    }
}

/// The position of the one enumeration of a table's buckets: the next index
/// to inspect, the entries yielded, and whether it has ended.
///
/// Plain data, borrowing nothing and owning no credit: the table is given to
/// each call, so a preparation retains the position beside its table's
/// reference, in its cursor arena's slot, across suspensions and
/// relocations. The window's credit is the obligation held beside it
/// ([`BucketEnumeration`]). Creation scans and admits nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BucketPosition {
    next: usize,
    yielded: usize,
    finished: bool,
}

impl BucketPosition {
    /// The first bucket, nothing yielded.
    pub(crate) const fn new() -> Self {
        Self {
            next: 0,
            yielded: 0,
            finished: false,
        }
    }

    /// The next index to inspect, unchanged by a refusal.
    pub const fn index(&self) -> usize {
        self.next
    }

    /// The entries yielded.
    pub const fn yielded(&self) -> usize {
        self.yielded
    }

    /// Whether the enumeration has ended: completed, failed or ended early.
    pub const fn finished(&self) -> bool {
        self.finished
    }
}

/// One enumeration of a table's buckets, held whole: the owner its windows'
/// acquisitions bind under, its position, and its current window's
/// acquisition and credit.
///
/// The one custody a caller holds for an enumeration: it reports itself as
/// one group under its owner ([`Custodial`]) and is closed on every exit,
/// its drop forfeiting an open window's unspent credit, `Cancelled`, then
/// ending its acquisition, with no policy performing it. Each call steps the
/// engine's one bucket traversal, which a preparation drives over the same
/// parts held apart in its arenas.
pub struct BucketEnumeration<O: Origin> {
    owner: Owner,
    position: BucketPosition,
    acquisition: Option<Acquisition<O>>,
    credit: Option<Retained<O>>,
}

impl<O: Origin> BucketEnumeration<O> {
    /// An enumeration whose windows are acquisitions of `owner`, at the first
    /// bucket, holding no window. Creation scans and admits nothing.
    pub fn new(owner: Owner) -> Self {
        Self {
            owner,
            position: BucketPosition::new(),
            acquisition: None,
            credit: None,
        }
    }

    /// One call over `table` under `budget`: once every entry is yielded,
    /// the completion; otherwise, a window's controls admitted when the last
    /// window's credit is spent, then the controls of the credit inspected
    /// up to and including the first occupied one. A window is
    /// index-aligned: windows start at zero and run [`BUCKET_WINDOW`]
    /// controls, the last to the table's end.
    ///
    /// A window's controls are one acquisition of the enumeration's owner:
    /// its identity minted, then the call's value and the controls admitted,
    /// the controls held; a refused admission keeps the acquisition for the
    /// retry without holding credit. A call within a window admits its value
    /// alone and mints nothing.
    ///
    /// # Errors
    /// The budget's refusal, which moves nothing; or
    /// [`BoundedError::PlanMismatch`] for a table whose buckets run out short
    /// of its count, or custody whose credit names another acquisition.
    pub fn step<'a, B: Budget<Origin = O>>(
        &mut self,
        table: &'a dyn Buckets,
        budget: &mut B,
    ) -> BoundedResult<BucketStep<'a>, B> {
        BucketCursor::new(&mut self.position, &mut self.acquisition, &mut self.credit).step(
            table,
            &self.owner,
            budget,
        )
    }

    /// End the enumeration before its completion, its window's unspent
    /// credit forfeited under `rule` into the family that admitted it, `by`
    /// the performing budget: [`Forfeit::EnumerationComplete`] when its
    /// map's declared count was reached, [`Forfeit::Cancelled`] when an
    /// error or cleanup ends it; the window's acquisition then ended. Admits
    /// nothing; later calls return [`BucketStep::Finished`].
    pub fn end(&mut self, by: Performer, rule: Forfeit) {
        BucketCursor::new(&mut self.position, &mut self.acquisition, &mut self.credit)
            .end(by, rule);
    }

    /// The owner its windows' acquisitions bind under.
    pub fn owner(&self) -> &Owner {
        &self.owner
    }

    /// Where the enumeration is, unchanged by a refusal.
    pub fn position(&self) -> BucketPosition {
        self.position
    }

    /// The controls admitted and not yet inspected.
    pub fn held(&self) -> usize {
        held(&self.credit)
    }

    /// The open window's acquisition, bound from the window's opening to its
    /// closing, as its custody reports it ([`CustodySink::bound`]).
    pub fn bound(&self) -> Option<Identity> {
        self.acquisition.as_ref().map(Acquisition::id)
    }

    /// The credit this enumeration's custody holds
    /// ([`Obligation::BucketWindow`]): its open window's remaining work,
    /// nothing when no window is open. Read beside its policies'
    /// [`crate::bounded::Limits::credits`], it is the `held` that
    /// [`crate::bounded::Credits::conserved_with`] checks. Always `Some`: the
    /// signature every custody's `held_credit` shares.
    pub fn held_credit(&self) -> Option<WriteWork> {
        Some(
            self.credit
                .as_ref()
                .map_or(WriteWork::default(), Retained::remaining),
        )
    }

    /// The open window's acquisition and credit: the obligation's identities
    /// and remaining work, read without changing them.
    pub fn window(&self) -> Option<(Identity, Identity, WriteWork)> {
        self.credit
            .as_ref()
            .map(|credit| (credit.id(), credit.acquisition(), credit.remaining()))
    }
}

/// The enumeration's custody: one group under its owner, holding its open
/// window's bound acquisition, then its obligation ([`window_obligation`]).
/// Read-only and allocation-free.
impl<P, O: Origin> Custodial<P> for BucketEnumeration<O> {
    fn observe_custody(&mut self, sink: &mut dyn CustodySink<P>) -> PermitsObserved {
        sink.begin(Some(self.owner.id()));
        if let Some(acquisition) = self.bound() {
            sink.bound(acquisition);
        }
        window_obligation(&self.credit, &mut |hold| sink.held(hold));
        sink.end();
        PermitsObserved::Complete
    }
}

/// An enumeration dropped is its window's terminal close: the credit
/// forfeited `Cancelled` into the family that admitted it, then the
/// acquisition ended, with no policy performing it. A closed window holds
/// nothing, so nothing settles twice.
impl<O: Origin> Drop for BucketEnumeration<O> {
    fn drop(&mut self) {
        self.end(Performer::None, Forfeit::Cancelled);
    }
}

/// The traversal of one enumeration of a table's buckets, over its parts
/// held apart.
///
/// Its position; the obligation of its current window's controls admitted
/// and not yet inspected ([`Obligation::BucketWindow`]), held with the
/// origin that admitted it; and that window's acquisition's capability
/// ([`Acquisition`]), the one authority that publishes its end. A view over
/// the three, which their holder keeps: a [`BucketEnumeration`] whole, or a
/// preparation apart (the position in its cursor arena's slot, the window's
/// acquisition and credit in two parts of its window arena). The one
/// implementation of the traversal, its settlement and its acquisitions'
/// ends. Not `Copy`: the window is custody.
pub(crate) struct BucketCursor<'c, O: Origin> {
    position: &'c mut BucketPosition,
    acquisition: &'c mut Option<Acquisition<O>>,
    credit: &'c mut Option<Retained<O>>,
}

impl<'c, O: Origin> BucketCursor<'c, O> {
    /// The enumeration at `position`, its window's acquisition in
    /// `acquisition` and its window's credit in `credit`: the order the
    /// window's two parts are stored in.
    pub(crate) fn new(
        position: &'c mut BucketPosition,
        acquisition: &'c mut Option<Acquisition<O>>,
        credit: &'c mut Option<Retained<O>>,
    ) -> Self {
        Self {
            position,
            acquisition,
            credit,
        }
    }

    /// [`BucketEnumeration::end`] over the parts this cursor views.
    pub(crate) fn end(&mut self, by: Performer, rule: Forfeit) {
        close_window(self.acquisition, self.credit, Some(rule), by);
        self.position.finished = true;
    }

    /// [`BucketEnumeration::step`] over the parts this cursor views, its
    /// windows acquisitions of `owner`, the custody that holds the parts.
    ///
    /// # Errors
    /// As [`BucketEnumeration::step`].
    pub(crate) fn step<'a, B: Budget<Origin = O>>(
        &mut self,
        table: &'a dyn Buckets,
        owner: &Owner,
        budget: &mut B,
    ) -> BoundedResult<BucketStep<'a>, B> {
        let p = &mut *self.position;
        if p.finished {
            return Ok(BucketStep::Finished);
        }
        budget
            .validate_owner(owner)
            .map_err(BoundedError::Refused)?;
        if let Some(credit) = self.credit.as_ref()
            && self.acquisition.as_ref().map(Acquisition::id) != Some(credit.acquisition())
        {
            return Err(BoundedError::PlanMismatch);
        }
        if p.yielded == table.entry_count() {
            COMPLETE.admit(budget)?;
            // The rest of the window's credit is forfeited: the enumeration
            // is complete.
            self.end(budget.performer(), Forfeit::EnumerationComplete);
            return Ok(BucketStep::Complete);
        }
        let buckets = table.num_buckets();
        if p.next == buckets {
            self.end(budget.performer(), Forfeit::Cancelled);
            return Err(BoundedError::PlanMismatch);
        }
        // The credit is spent only at a window's end, so `next` is then the
        // start of the next window. A window opens in two stages: its
        // acquisition minted and kept in its slot, then its controls
        // admitted held; a window holding credit with no acquisition is a
        // defect.
        if self.credit.is_none() {
            if self.acquisition.is_none() {
                *self.acquisition = Some(budget.acquisition(owner).map_err(BoundedError::Refused)?);
            }
            let acquisition = self
                .acquisition
                .as_ref()
                .ok_or(BoundedError::PlanMismatch)?
                .id();
            let window =
                Bound::new(Predicate::Buckets, BUCKET_WINDOW).clamp(budget, buckets - p.next);
            *self.credit = Some(INSPECT.admit_held(
                budget,
                window as u64,
                Obligation::BucketWindow,
                owner,
                acquisition,
            )?);
        } else if self.acquisition.is_none() {
            return Err(BoundedError::PlanMismatch);
        } else {
            INSPECT.admit(budget, 0)?;
        }
        let index = self.position.next;
        let end = index + held(self.credit);
        let found = table.next_full_bucket(index, end);
        let stop = found.map_or(end, |bucket| bucket + 1);
        // The controls inspected now spend their credit; a window whose every
        // control is inspected holds nothing, closes, and its acquisition
        // ends.
        let inspected = INSPECT.held((stop - index) as u64)?;
        let by = budget.performer();
        if let Some(credit) = self.credit.as_mut() {
            credit.consume(inspected, None, by)?;
            if credit.remaining() == WriteWork::default() {
                close_window(self.acquisition, self.credit, None, by);
            }
        }
        let (mut vacant, mut deleted) = (false, false);
        for at in index..stop {
            match table.bucket_state(at) {
                Some(BucketState::Vacant) => vacant = true,
                Some(BucketState::Deleted) => deleted = true,
                Some(BucketState::Full) | None => {}
            }
        }
        if vacant {
            boundary!(budget, Predicate::Buckets => Valuation::Vacant);
        }
        if deleted {
            boundary!(budget, Predicate::Buckets => Valuation::Tombstone);
        }
        self.position.next = stop;
        match found {
            Some(bucket) => {
                let Some((key, value)) = table.entry(bucket) else {
                    self.end(budget.performer(), Forfeit::Cancelled);
                    return Err(BoundedError::PlanMismatch);
                };
                boundary!(budget, Predicate::Buckets => Valuation::Occupied);
                self.position.yielded += 1;
                Ok(BucketStep::Entry {
                    index: bucket,
                    key,
                    value,
                })
            }
            None => Ok(BucketStep::Vacant { index }),
        }
    }
}

/// The controls a window's credit still holds: its remaining bytes, one per
/// control ([`INSPECT`]'s per-element part); none without a window.
fn held<O: Origin>(credit: &Option<Retained<O>>) -> usize {
    credit
        .as_ref()
        .map_or(0, |credit| credit.remaining().bytes as usize)
}

/// The [`ResourceBound`] of enumerating a table of `buckets` buckets,
/// `entries` of them occupied ([`BucketEnumeration::step`]): every call admits
/// one value, every control is admitted once with its window, and the calls
/// are at most one per window and one per entry; then one unit to complete.
/// Nothing is allocated or retained.
///
/// # Errors
/// [`BoundedError::Overflow`] when a quantity does not fit in `u64`.
pub fn bucket_bound<R>(buckets: u64, entries: u64) -> Result<ResourceBound, BoundedError<R>> {
    BucketTerms::of::<R>(1, buckets, entries)?.bound()
}

/// The work of enumerating `tables` tables of `buckets` buckets and
/// `entries` entries in all ([`bucket_bound`] summed): what each pass of a
/// preparation charges for the tables it enumerates.
pub(crate) fn bucket_work<R>(
    tables: u64,
    buckets: u64,
    entries: u64,
) -> Result<WriteWork, BoundedError<R>> {
    let terms = BucketTerms::of::<R>(tables, buckets, entries)?;
    WriteWork::checked_sequence(&[terms.inspection, terms.completion]).ok_or(BoundedError::Overflow)
}

/// The windows of a table of `buckets` buckets: [`BUCKET_WINDOW`] controls
/// each, the last short.
pub(crate) fn windows(buckets: u64) -> u64 {
    buckets.div_ceil(BUCKET_WINDOW as u64)
}

/// The terms [`bucket_bound`] sums, one per [`BucketPlace`].
struct BucketTerms {
    inspection: WriteWork,
    completion: WriteWork,
}

impl BucketTerms {
    /// `tables` tables of `buckets` buckets and `entries` entries in all: a
    /// table's windows are summed over its own buckets, so the windows of
    /// many tables are at most the windows of their buckets together and one
    /// more per table.
    fn of<R>(tables: u64, buckets: u64, entries: u64) -> Result<Self, BoundedError<R>> {
        let calls = add(add(windows(buckets), tables)?, entries)?;
        Ok(Self {
            inspection: INSPECT.over(calls, buckets)?,
            completion: COMPLETE.times(tables)?,
        })
    }
}

impl Places for BucketTerms {
    type Place = BucketPlace;

    fn term(&self, place: BucketPlace) -> ResourceBound {
        match place {
            BucketPlace::Inspection => ResourceBound::of_work(self.inspection),
            BucketPlace::Completion => ResourceBound::of_work(self.completion),
        }
    }
}

#[cfg(all(test, feature = "std", feature = "hashbrown"))]
mod tests;
