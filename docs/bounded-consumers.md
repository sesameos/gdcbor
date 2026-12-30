# Consumer integration

## Governed serialization

Use `Governor` for ordinary synchronous serialization. Select aggregate and per-call ceilings; the
library owns codec accounting, allocation permits and cleanup. Returned encodings and decoded values
retain their storage, including when moved to another thread. Dropping them releases that storage.

```rust
use dcbor::bounded::{Ceilings, WriteWork};
use dcbor::bounded::governance::Governor;

# fn main() -> Result<(), Box<dyn std::error::Error>> {
let policy = Ceilings {
    work: WriteWork::new(1_000_000, 1_000_000),
    requested: 1_000_000,
    live: 1_000_000,
};
let governor = Governor::new(policy);
let mut serialization = governor.serialization(policy);
let encoded = serialization.encode("hello")?;
let decoded = serialization.decode::<String>(encoded.as_ref())?;
assert_eq!(decoded.value(), "hello");
drop((decoded, encoded));
assert_eq!(governor.live_bytes(), 0);
# Ok(())
# }
```

The scope shares one lifetime authorization across all its calls. Releasing a result returns live
capacity but never refunds foreground work or cumulative allocation requests. `Governor::encode` and
`Governor::decode` are single-call conveniences with a fresh per-call authorization under the same
aggregate group ceilings.

These calls use the existing bounded engines without scheduler turns. Concurrent calls wait at a
contended admission inside the library: the codec retains its progress, and no admitted work is
replayed. Waiting yields the thread under `std`, or spins under `no_std`, and checks cancellation
and deadline on every retry. There is no fairness or wall-clock completion guarantee. Resource
exhaustion and malformed input return typed errors and release partial state; storage exhaustion
does not wait for an application to drop retained results.

`Serialization::cancellation()` supplies a cross-thread cancellation handle.
`Serialization::deadline(instant)` tightens a scope's deadline without extending it. Cleanup remains
authorized after either stop. `Serialization::usage()` observes work, cleanup, cumulative requested
bytes, live storage and peak storage; its fields are independently sampled.

### Resuming in slices

`start_encode`, `start_prepare`, `start_decode`, `start_decode_borrowed`, `start_decode_detached`,
`start_inspect` and a plan's `start_write` return an operation a task drives with `resume`, yielding
between calls.
`Serialization::slice(turns)` sets how much each call does before it returns `Progress::Advanced`:
at most that many scheduler turns, each of one quantum (three values and 64 bytes). It is one turn
until set. A larger slice yields less often and changes nothing else: the same work is admitted and
the result is the same. A turn that runs out in the middle of a step is not reported: the next turn
goes on from there. `Progress::Suspended` therefore always names a reason outside the operation,
another operation admitting at that instant or storage held elsewhere, and is returned from the turn
it is met in.

### Waiting for storage

A resumed operation refused `LimitRefusal::Storage` keeps its progress and can continue once other
results release their storage. `Governor::notifying(ceilings, changed)` makes a group that calls
`changed` after each such release, and after a cancellation, so a scheduler sleeps instead of
polling. Register for the notification first, then resume the operation, and wait only if that
resume was refused for storage: a release in between is then never missed. The call runs inside
destructors, on whatever thread released, so it should only wake: blocking, allocating or releasing
other results there costs latency and stack depth, never soundness, and unwinding aborts the
process. It does not promise the storage to anyone, and it does not report a deadline, which the
waiting caller holds itself.

### Forwarding

`Serialization::inspect::<T>(input)` checks a message as a `T` without constructing it. The result,
`governance::Inspected<T>`, can be encoded like any value: it is written as the bytes it was read
from. A router puts it in the field of its own envelope type and neither constructs nor encodes the
message again.

`Inspected::view` lends the message's fields, texts and byte strings pointing into the input. For a
derived type `Name` it is the generated `NameView`; an enum whose variants all hold nothing is its
own view, lent by value, and has none generated.

`encoding::ByteSlice(&bytes)` encodes borrowed bytes as a CBOR byte string, for a transcript that is
hashed or signed over stored bytes. A plain `&[u8]` is a sequence and encodes as an array.

### Results

`governance::Encoded` and `governance::Decoded<T>` name the owned results without requiring
consumers to select permit or allocator types. Existing input allocations and application work
performed on returned values remain outside codec accounting.

Three calls decode the same messages and differ in what the result keeps of its input:

- `decode` copies the input first. The value outlives the caller's frame and lends that copy
  (`encoded()`), for a signature or a digest over the bytes that were read.
- `decode_borrowed` copies nothing. The value borrows the frame for as long as it lives, and lends
  it.
- `decode_detached` copies nothing and keeps nothing. The value outlives the frame, and a secret in
  it is in the storage its field declares and nowhere else the codec holds. It has no input to lend,
  so calling `encoded()` on it does not compile.

Each has a resumable form: `start_decode`, `start_decode_borrowed`, `start_decode_detached`.

A decoded value is lent, never extracted. `Decoded::try_map(choose)` lends one part of it instead,
such as the fields of the one variant a task handles, and the part carries the whole owner:
`Decoded<Message, Part>` can be queued or moved to another thread, and dropping it releases the
entire value. When `choose` returns `None`, the owner comes back unchanged.

A value that must outlive its owner, or be changed, is copied: `TryClone::try_clone` returns a copy in
storage of its own, or the refusal of that storage as `TryReserveError`, where `Clone` would abort the
process. Every carrier implements it but `Protected`, whose secret has one holder, and
`#[derive(CBORTryClone)]` generates a type's from its fields, so a type holding a secret cannot derive
it. The copy belongs to the application and is outside codec accounting.

## Advanced codec integration

`examples/bounded_record.rs` contains runnable before/after publication adapters.
`tests/bounded_examples.rs` executes their literal wire, resource-refusal, transport-failure and
reservation-cleanup assertions in the workspace suite. The module documentation also runs
before/after dynamic-map and borrowed-decoder examples as doctests.

```sh
cargo run --features derive --example bounded_record
```

## Ownership and errors

`bounded::encode(&value, &mut allocator)` returns `Encoded<A::Permit>`. Its bytes are borrowed with
`AsRef<[u8]>`; the output allocation is freed before its permit. The output is the preparation's own
plan arena, published in place: its permit holds at least the encoding's bytes and at most what
`bounded::encode_bound` retains for the value's shape (its extent and a widest head per map). A
caller needing storage of exactly the encoding's length prepares with `bounded::prepare` and writes
with `Prepared::encode_owned(&mut policy)`, under a policy that may differ from the preparation's:
the output's release is admitted first, its storage is then requested from that policy at exactly
the encoding's length, its permit minted by the call and published with the bytes, and then the
write is admitted. A caller cannot supply a permit of another size. `encoding::owned_emit_bound`
bounds it, the output's release, storage and retained bytes included. Retain the owner while
hashing, signing, transmitting or persisting its bytes. Encoding failure discards the partial
buffer. Transmission is a separate operation: a writer can fail after transmitting a prefix and may
need application framing or a storage transaction.

`BoundedError::Refused` preserves the allocator's refusal type; heap failure, arithmetic overflow,
duplicate canonical keys, profile errors and invariant failures are distinct. `decode::DecodeError`
separates resource failures from malformed bytes and nesting refusal. Both error families implement
`Display` and `Error` when the refusal implements `Debug + Display`.

Each `Limits` instance is driven by one worker at a time. `Limits::share()` creates an independent
policy over the same atomic live-storage pool, and reservations may be released on another thread.
Sharing preserves the storage ceiling, but creates unlimited work and requested-byte allowances and
does not inherit the original deadline. `Limits` is the measurement instrument; a service governs
with `governance`.

## Governing a group of operations

`governance::Governor::new(ceilings)` is a group under aggregate `Ceilings`: the lifetime work of
every operation together, their cumulative requested bytes, and their live storage.
`Governor::operation(ceilings)` makes one operation's `OperationBudget`, under ceilings of its own
(its live ceiling at most the group's), a quantum per unit (`TURN`) and turns its scheduler grants
(`turn`, `turn_with`, `exhaust`). An operation run in one call that no scheduler steps
(`decode::decode_typed`, `encode`) runs `unscheduled`, bounded by the ceilings alone.

Every admission is decided by one accounting core: the operation's ceilings, quantum and turn first,
then the group's ceilings, and only then is anything committed, so a refusal at either level commits
nothing at either. A refusal names what it exhausted, and `LimitRefusal::recovery` says what the
caller does next: `NextTurn` for a spent turn or a `Contended` group admission (another operation of
the group was admitting at that instant; nothing was admitted), `CapacityRelease` for live storage
held elsewhere, `Stop` for an exhausted lifetime allowance or an impossible unit or request. Group
admission through an explicitly stepped `OperationBudget` never blocks. The synchronous
`Serialization` driver handles contention internally at the same admission boundary.

Cleanup is never refused for either level's lifetime ceilings: it returns what an operation holds.
Each cleanup unit is still at most one quantum and spends the operation's turn. It is accounted
apart (`OperationBudget::cleanup_used`, `Governor::cleanup_used`); `used` at either level is both,
and `remaining` the foreground's allowance alone. A governed permit releases its bytes from both its
operation's and its group's live totals when it drops, on any thread. Existing input allocations and
a policy's own counters are outside an operation's storage accounting.

An operation's foreground admissions are held to its standing before anything else.
`OperationBudget::cancellation()` and `Governor::cancellation()` return a `Cancellation` that
cancels one operation or every operation of the group, from any thread; it is sticky, and every
later foreground admission is refused `LimitRefusal::Cancelled`. Under `std`,
`OperationBudget::deadline(Some(instant))` refuses every foreground admission
`LimitRefusal::Deadline` from that instant of the monotonic clock on. A cancellation is named before
the deadline; both stop the operation, and neither refuses its cleanup. `Limits::expire_at_call` is
the test instrument's simulated expiry at a call index, not a clock.

## Interpreting codec performance evidence

Admission bounds and the test suite's cost records count logical work and requested storage. They do
not establish a nanosecond cost, a throughput ceiling, or a foreground-latency bound. Passing the
concurrent lifecycle tests establishes the exercised ownership and accounting contracts, not
measured multicore scaling.

For codec measurements, record actual input/output bytes, values per operation, calls to the
continuation's `step`, admission attempts, successful admissions, refusals, and admission-free
release steps separately. `AdmissionTrace` records admission callbacks, not scheduler turns, and
retains only a recent window. Neither its retained entries nor its total callback count is a
complete count of continuation steps.

Elapsed operation time divided by step count is average elapsed cost per step, including useful
codec work and stalls. It is not dispatch overhead. Isolating dispatch requires paired kernels
performing equivalent useful work with different dispatch-boundary counts, while preserving
canonicality and refusal semantics. For UTF-8 comparisons, include a validation-only baseline and
report bytes actually validated, time and instructions per byte, and branch misses; do not infer an
algorithmic speedup from modeled dispatch costs.

Measure preparation, emission, parsing, construction and reclamation CPU service demand separately
from wall time. Measure independent-operation scaling at fixed payload distributions and stated
worker counts. Measure large-document parallelism separately at a fixed total CPU allocation. Under
retirement pressure, record pending bytes, oldest pending age, cleanup service rate, resource
refusals and active-operation tail latency.

Attach the dCBOR capability being qualified to each result, together with exact dCBOR,
compiler/standard-library fork, dependency and allocator identities, hardware and workload
configuration. Distinguish measurements, derivations and unmeasured hypotheses. Superseded results
must retain explicit links to their corrections. The fork's performance evidence must be
reproducible using its own public interfaces and standalone codec workloads.

## Schema composition and application validation

Application schemas compose library carriers and derive `CBORBoundedEncodable` and
`CBORBoundedDecodable`. The generated implementations delegate construction, admission and cleanup
to the library engines. Application code selects policy and retains the returned `Decoded<T>`;
domain validation borrows `Decoded::value()`. A validated wrapper keeps that complete owner,
including when shared through `Arc`. The application's validation and the `Arc` control block are
outside codec accounting.

```rust
use dcbor::{CBORBoundedDecodable, CBORBoundedEncodable, InlineText};
use dcbor::bounded::governance::Decoded;

#[derive(CBORBoundedDecodable, CBORBoundedEncodable)]
#[cbor(closed)]
pub struct Record {
    #[cbor(n = 0)]
    version: u64,
    #[cbor(n = 1)]
    name: InlineText<24>,
    #[cbor(n = 2)]
    note: Option<InlineText<24>>,
}

pub struct ValidatedRecord {
    decoded: Decoded<Record>,
}

impl ValidatedRecord {
    pub fn new(decoded: Decoded<Record>) -> Result<Self, &'static str> {
        let record = decoded.value();
        if record.version != 1 {
            return Err("unsupported version");
        }
        if record.name.is_empty() {
            return Err("empty name");
        }
        Ok(Self { decoded })
    }

    pub fn value(&self) -> &Record {
        self.decoded.value()
    }
}
```

Rejection drops the decoded owner and releases its governed storage. Successful validation retains
that owner; it neither extracts nor replaces its value. Share the wrapper with
`Arc<ValidatedRecord>` when needed. Validation runs after decoding, outside codec work accounting;
no application callback runs inside construction. Application schemas supply no codec cost
predictions, allocation permits or cleanup implementations.

The macro-support interface is public because derive expansions run in another crate. Its unsafe
operations retain their documented safety obligations; documentation hiding is not an access
restriction. Supported carrier composition and derives are the application interface.

## Wire semantics

- Standalone `Option<T>` is nullable: `None` is null, `Some(v)` is `v`. Consequently `None` and
  `Some(null)` have the same bytes. Derived optional map fields still omit `None`.
- Dynamic Rust maps sort canonical encoded keys and refuse collisions, including NFC-equivalent
  source keys. They retain a complete encoding in preparation.
- `Tagged { tag, value }` explicitly tags a bounded representation. There is no blanket conversion
  through the allocating `CBORTaggedEncodable` method.
- Dates and feature-gated bignums preserve this crate's symbolic wire semantics.
- Symbolic CBOR is accepted up to `bounded::SYMBOLIC_DEPTH` (128) frames per nesting path, the root
  and each element, key, value and tagged item one frame deeper; the symbolic decoder refuses deeper
  input (`Error::DepthLimit`). Out-of-profile negative arguments are refused. Construction and
  destruction of that existing symbolic input are caller operations.
- The bounded decoder produces a flat borrowed document and validates canonical dCBOR structure.
  Semantic interpretation of arbitrary tags is application work.
- `decode::decode_bound::<A, R>` and `decode_bound_with::<A, R>` expose the shared parser's work and
  storage bounds for advanced integration. `A` selects the actual permit and credit-origin layout;
  synchronous, stepped and owned parsing use the same parser and cost model. Ordinary governed
  serialization calculates and enforces these internally. A schema whose texts are always ASCII
  decodes under `Options::quick_only`, which refuses text the NFC quick check does not prove
  (`DecodeError::UnprovenText`) instead of normalizing it. The bound includes parser initialization,
  growth, publication and cleanup, including conservative spare capacity.

Numeric corrections can change historical hashes/signatures. Applications must test their actual
persisted fixtures; these examples do not establish compatibility with an external consumer's
existing records.

## Typed domains above dCBOR conformance

dCBOR itself requires only that text be in NFC (draft section 2.5); a decoder accepts every NFC
text, whatever version of Unicode assigned its code points. The types below layer stricter rules on
top. They never sit inside the decoder: a value the decoder accepts and a typed domain refuses is
still valid dCBOR.

### Stabilized text

`StabilizedText` is NFC text that holds only code points assigned in the Unicode version this crate
pins (`dcbor::UNICODE_VERSION`, the pinned `unicode-normalization`'s). A code point unassigned today
may be assigned by a later version with a decomposition or a combining class, and NFC text holding
it could then stop being normal; text holding none keeps the same normal form under every later
version (UAX #15, section 12, the normalization process for stabilized strings). `is_assigned`
answers for one code point.

- Construction (`StabilizedText::new`, `TryFrom<String>`, `TryFrom<CBOR>`) refuses text not in NFC
  (`Error::NonCanonicalString`), then its first unassigned code point
  (`Error::UnassignedCodePoint`).
- Bounded decoding (`InPlace`) checks the decoded text, which the decoder has already proved NFC, in
  windows of at most a quantum ending on a scalar, each admitted before it is inspected (one value
  and the window's bytes), before the binding allocates anything of its own (the document is already
  parsed and held by the caller). A refusal is `DecodeError::Invalid(Error::UnassignedCodePoint)`,
  of class `Invalid`. The text is then built and reclaimed exactly as a `String` is. Its `COST` is a
  `String`'s plus that check: one more value per window and every byte inspected once more.
- Bounded encoding writes its text, as a `String` does.
- `Option<StabilizedText>` decodes in bounded mode: the text is built in governed scratch and moved
  into `Some` once complete, as every native option's payload is.

The assigned set is generated at build time (`build.rs`) from the package's one copy of that
version's `DerivedAge.txt` (`data/unicode`), and the build fails unless its version equals the
pinned normalization's. The version is part of every evidence gate's identity. Moving the pin means
moving `data/unicode/<version>/DerivedAge.txt` and `tests/data/NormalizationTest.txt` with it;
anything else fails to build or fails the conformance suite.

### ASCII text

`AsciiText` is text holding only ASCII code points, U+0000 to U+007F: identifiers, names and tokens
read by machines. Every ASCII text is in NFC, and the NFC quick check proves it (every ASCII code
point is `NFC_Quick_Check=Yes` with combining class 0) under every Unicode version, so an ASCII
text's canonical form never depends on Unicode data.

- Construction (`AsciiText::new`, `TryFrom<String>`, `TryFrom<CBOR>`) refuses the first code point
  at or past U+0080 (`Error::OutsideRule`). It is `RuledText` under the rule `Ascii`, below.
- Bounded decoding declares the wire profile `Options::quick_only(0)` (`TextPolicy::QuickOnly`): a
  text the quick check cannot prove is refused as `DecodeError::UnprovenText` before any
  normalization runs, so decoding a type made of ASCII text never pays for normalization. A derived
  record or sequence of ASCII fields composes the profile (`Options::either`, `Options::nested`);
  one `String` field restores strict validation. A quick-proven text that is not ASCII reaches the
  binding, which refuses it as `DecodeError::Invalid(Error::OutsideRule)`. The check is
  `StabilizedText`'s engine (`in_place/checked.rs`) under the ASCII rule: the same windows,
  admissions and `COST`.
- `Option<AsciiText>` decodes in bounded mode, its text moved into `Some` once complete.
- Its CDDL is `tstr .abnf "*%x0-7F"`, checked against both decoders by the independent validator
  (`tests/cddl`).

### Rules

A type declares what its values may be with one trait, `ValueRule`, whose one constant is a `Rule`.
The same declaration serves a text (`RuledText`), a value kept exactly as given (`Verbatim`) and a
byte string of a fixed length (`FixedBytes`). A rule is over symbols: a text's code points
(`Step::chars`) or a byte string's bytes (`Step::bytes`).

- A `Rule` is a machine: `State`s, the first the one a value begins in. A state lists the symbols it
  takes, in ascending ranges, and the state each range leads to. A value may end only in a state made
  by `State::ending`. So what a value begins with, what it ends with, and whole values it may not be,
  such as `.` and `..` for a path segment, are all states.
- `Rule::length(min, max)` bounds a value's bytes. `Rule::run(separators, longest)` bounds the
  symbols between two separators, such as a domain name's 63 between dots.
- A rule is data, never code. This crate's engine reads the constants and does every check itself,
  keeping one state and one count between windows, so no code of the rule's author runs inside a
  decoding step, and implementing a rule is safe.
- A malformed rule does not compile where its type is first used (E0080): no state, ranges out of
  order, overlapping, or touching and leading to one state, a step to a state that does not exist, a
  state no value reaches or can end from, a least length above the greatest, or a symbol the value
  cannot hold, such as a code point past `0xFF` over bytes.
- A value is refused by the first of these that applies: its length (`Error::RuleLength`, naming the
  length and both bounds), the first symbol its state does not take (`Error::OutsideRule`) or that
  makes a run too long (`Error::RunTooLong`), then a state no value ends in (`Error::Unfinished`). No
  refusal repeats the value.
- Its CDDL is the states as a grammar, one ABNF rule per state (`.abnf` over code points, `.abnfb`
  over bytes, RFC 9165, section 3), intersected by `.and` with `.size` where the rule bounds the
  length and with a second grammar where it bounds a run. The independent validator checks every
  decoder against it (`tests/cddl`).

### Ruled text

`RuledText<R>` is dCBOR text, in NFC, under the rule `R`.

- Construction (`RuledText::new`, `TryFrom<String>`, `FromStr`, which checks a borrowed text before
  copying it, `TryFrom<CBOR>`; `RuledText::check` alone checks a borrowed text) refuses text not in
  NFC (`Error::NonCanonicalString`, checked only for a rule that is not ASCII, since every ASCII text
  is NFC), then what the rule refuses.
- Bounded decoding refuses in the same order. The length is decided at the first window: a length
  the rule refuses is refused by one admitted unit of one value, before any byte is inspected and
  before the binding allocates anything, whatever the text's length; the empty text included. Every
  other text is checked as `StabilizedText`'s is, in windows of at most a quantum, each admitted
  before it is inspected, by one binary search of a state's ranges per scalar, and one of the
  separators where runs are bounded; a refusal is `DecodeError::Invalid` of class `Invalid`. Its
  `COST` is the engine's, the same for every rule.
- A rule whose every range lies below U+0080 is an ASCII rule: its wire profile is
  `Options::quick_only(0)`, as `AsciiText`'s is, and a text the quick check cannot prove is refused
  as `DecodeError::UnprovenText` before normalization. Any other rule's profile is `Options::TEXT`.
- Bounded encoding writes its text, as a `String` does. `Option<RuledText<R>>` decodes in bounded
  mode, its text moved into `Some` once complete.
- Its CDDL is `tstr .abnf` with its rule's grammar.
- A type wanting its own name and inherent methods over a rule wraps it in a newtype, whose derived
  codecs delegate to the ruled text's.

### Verbatim values

`Verbatim` keeps a value exactly as given. Its commonest use is UTF-8 text in any normalization: a
file name, a search query, a clipboard, any text that another spelling of the same characters would
change. A dCBOR text string must be in NFC, so an encoder composes a text that is not; a byte
string's one rule is a definite length. A verbatim text is therefore a CBOR byte string (major type
2) of its UTF-8, and the type, not the wire, says that it is text. Two texts are equal when their
characters are: `é` as one code point and as two are different values with different encodings.

- `Verbatim<B, R>` holds its value in the buffer `B`: a text in a `String`, the default, and bytes
  that need not be text, such as a native path, in a `ByteString`. The rule `R` is over the text's
  code points as spelled, so `é` as two code points is two to it, or over the bytes. By default `R`
  is `AnyText`, which every text satisfies.
- Construction refuses nothing under `AnyText` (`From<String>`, `From<&str>`, `from_inner`). Under
  any other rule those conversions do not exist: `new`, `FromStr` for a text, `TryFrom<&[u8]>` for
  bytes, and `check` refuse what the rule refuses, normalization never a reason. `TryFrom<CBOR>`
  also refuses a text's bytes that are not UTF-8 as `Error::InvalidUtf8`, and any other value, a CBOR
  text included, as `Error::WrongType`, so a value has one encoding.
- Bounded decoding of bytes checks windows of whole quanta. Of a text, it
  validates the byte string in windows of at most a quantum, each ending before a
  byte that begins a scalar and admitted before it is inspected, by the checker that validates every
  CBOR text, before the binding allocates anything of its own. `Error::InvalidUtf8` reports what
  `core::str::from_utf8` reports of the whole string, the length of its valid prefix and of the
  invalid sequence, and never the bytes. The value is then built and reclaimed as its buffer is. Its
  `COST` is `StabilizedText`'s; its wire profile is a scalar's (no nesting, no text).
- `Verbatim<Protected<S, str>>` holds a secret text in storage its owner supplies
  (`ProtectedStorage`): bytes that are not text are refused before that storage is reserved, and
  every byte copied is erased before a construction that fails or is cancelled releases it.
  `from_inner` and `into_inner` move the storage in and out.
- A `Verbatim` text in a `String` is read as `&str` with no further check. Reading one from protected
  storage, and viewing one in an inspected message, scans it again: the first because the storage is
  the owner's code, the second because a view is built from the input alone.
- It is a canonical map's key (`CanonicalMap`), in the order of its bytes, two spellings of one text
  two keys.
- A text's CDDL is `bstr .abnf "*%x0-10FFFF"`: `.abnf` reads a byte string as the code points of its
  UTF-8, so bytes that are not UTF-8 match no grammar. Under a rule the grammar is the rule's, and
  over bytes the control is `.abnfb`.

### Inline text

`InlineText<N>` stores UTF-8 text inline with a capacity of `N` bytes, not characters.
`try_from_str` rejects excess capacity with `TextCapacityError`; it does not impose ASCII or
normalize application text. Encoding delegates to the existing text normalization engine. Governed
decoding validates canonical wire text, copies and pads storage in admitted windows, and publishes
its length only after initialization completes. No partial text is exposed.

Derived schemas can use it directly, including optional fields. Its CDDL is `tstr .size (0..N)`.

### Optional values

A native `Option<T>` holds a `T` of any size, with no allocation of its own in the value.

- Its payload is built in governed scratch storage and moved into `Some` once complete, since Rust
  fixes no place for the payload of an option that is not yet `Some`.
- That move, and the write of `None`, are paid for before they run: in units of at most a quantum
  (64 bytes) of the option's size, one per step. The move runs whole in the step that admits the
  last. A refused unit changes nothing and keeps the completed payload for a retry or for cleanup.
  Units admitted for a construction that is then cancelled are spent.
- The scratch is erased in as many units before it is freed.
- An option of at most 64 bytes costs one unit for its write and one for the erasure.

### Boxed values

`StableBox<T, LEVELS>` (`bounded::decode::construction::in_place`) holds a `T` behind a pointer. It
is encoded as the `T` alone.

- A type reaches itself through one, its field marked `#[cbor(omit_bounds)]`. `LEVELS` is the most
  boxes one inside another that a decoder accepts; a document nested deeper is refused
  `DecodeError::DepthLimit`.
- An optional record needs no box: `Option<T>` holds a `T` of any size (Optional values, above).
- `StableBox::try_new(value)` builds one to encode, and returns the value if the allocation is
  refused. That box owns its payload and drops it. A decoded box belongs to its decoded owner and is
  only lent.

### Canonical maps

`CanonicalMap<K, V>` (`bounded::decode::construction::in_place`) holds its entries in one buffer, in
the order dCBOR writes them: by encoded key, so a shorter text comes before a longer one. It is not
`K`'s `Ord`.

- It decodes and encodes under the standard library as released. Two equal keys are refused.
- `from_unordered` and `from_entries` build one, both returning the entries if two keys are equal.
- `insert`, `get_mut`, `iter_mut`, `remove` and `retain` change one and keep its order; a held key
  cannot be changed. `insert` returns an error if its storage is refused, leaving the map as it was,
  and cannot be refused for an entry `try_reserve` made room for.
- `get`, `get_mut` and `remove` take any borrowed form of the key: a map of `RuledText` keys is
  searched by a `str`.
- A key is any type that implements `CanonicalKey`: how its encoding stands to another's, bytewise.
  Texts, byte strings, integers, booleans, sequences, boxes and canonical maps implement it. A
  derived record, newtype or enum takes it from `#[derive(CBORCanonicalKey)]`, generated from the
  same `#[cbor(n = N)]` schema as its encoding. Floats and a standalone `Option` do not implement it.

### Canonical sets

`CanonicalSet<T>` is `CanonicalMap<T, ()>`: a set is the map of each member to nothing.

- It is encoded as a CBOR map of each member to `null`, one byte more per member than an array.
  dCBOR requires a map's keys distinct and in encoded order and requires nothing of an array's
  elements, so every dCBOR decoder refuses a repeated or misordered member, and none is needed in
  this crate beyond the map's.
- `add` puts a member in, reporting whether it was new; `contains` and `is_subset` ask; `members`
  reads them in order. Everything else is the map's: `remove`, `retain`, `try_reserve`, `len`.
- `merged` reads two sets in one pass: every member of either once, in order, with whether the left
  set, the right set or both hold it (`MemberOf`). It borrows both and copies nothing, so a union,
  an intersection or a difference is the caller's choice of items, counted first to reserve exactly.
- A member is any `CanonicalKey`, a derived type included, so a set of records or of enum values is
  searched and edited in memory in the order it is written.

### Fixed-length byte string

`FixedBytes<N>` is a byte string of exactly `N` bytes: a digest, a key, an identifier whose length
its type fixes. It is a CBOR byte string (major type 2), unlike `[u8; N]`, which is an array of `N`
integers. Its bytes are held inline, so it owns no allocation. `FixedBytes<N, R>` is one under a rule
`R` over its bytes, such as an identifier that is never all zeroes; by default `R` is `AnyBytes`,
which every byte string satisfies. A rule that admits no value of `N` bytes does not compile.

- Construction (`from_slice`, `TryFrom<&[u8]>`, `TryFrom<CBOR>`) refuses a byte string of another
  length as `Error::WrongLength { expected, actual }`, then what the rule refuses, and any other
  value as `Error::WrongType`. `try_new` takes an array and applies the rule; `new` and
  `From<[u8; N]>`, which cannot fail, exist only under `AnyBytes`.
- Bounded decoding (`InPlace`) refuses a node of another length or kind in one admitted unit, before
  anything is written, then copies the document's bytes into the value's own place in units of at
  most a quantum, each admitted, then checked against the rule, before it is copied: a rule costs no
  unit of its own, and a window it refuses is never written. Nothing is allocated. Cleanup erases
  the bytes copied, newest first, in admitted windows of at most a quantum. Its `COST` is every byte
  copied once and erased once, a value per window; its wire profile is a scalar's (no nesting, no
  text).
- Bounded encoding writes the byte string's head and its bytes.
- Its CDDL is `bstr .size N` (RFC 8610, section 3.8.1), intersected with its rule's `.abnfb` grammar.

### Integers of a declared range

`RangedU8<MIN, MAX>` to `RangedU64`, `RangedUsize`, and `RangedI8<MIN, MAX>` to `RangedI64`, from
`dcbor::deranged`, are integers their type bounds: a permission mode is `RangedU32<0, 0o7777>`. Each
is encoded as its plain integer. Every decoder refuses an integer outside the range as
`Error::OutOfRange` and any other value as `Error::WrongType`, at the plain integer's cost. They are
canonical map keys as plain integers are, and their CDDL is `MIN..MAX` (RFC 8610, section 2.2.2.1).

### Minimal big integer

`MinimalBigInt` is an integer of any size with exactly one encoding, in every build: a plain integer
(major type 0 or 1) inside dCBOR's integer range, `[-2^63, 2^64 - 1]`, and a bignum (tag 2 or 3)
outside it, whose byte string has no leading zero byte. Decoding then encoding is byte-identical, so
one value has one identity.

dCBOR places no rule on tags 2 and 3 beyond those on every byte string (draft 18, section 8.5,
"Limiting Principles"): the decoder keeps `c2 41 01` and `c2 42 00 01` as two distinct tagged byte
strings, and `BigInt`'s conversion keeps its own wire behaviour. `MinimalBigInt` refuses, as
`Error::NonCanonicalNumeric`, a bignum whose byte string is empty or has a leading zero byte, and
then one whose value a plain integer carries (`c2 40`, `c2 41 01`, `c3 41 00`); anything but an
integer or a bignum is `Error::WrongType`.

Its identity is its bytes, so it holds them: whether it is negative, and the argument `n` of its
encoding, big-endian, with no leading zero byte (the value is `n`, or `-1 - n` when negative, as
major type 1 and tag 3 both mean). `from_parts` builds one, `as_parts` reads one; `u64` and `i64`
convert in.

- Bounded encoding writes the plain integer's head inside the range, and outside it the tag's head
  and the magnitude as a byte string.
- Bounded decoding (`InPlace`) reads the node, and a tag's byte string, checking the length and
  first byte in the one unit that writes the sign; then builds the magnitude exactly as a byte
  string is built, from the document's bytes or the plain integer's argument. A refusal is
  `DecodeError::Invalid`, made before the binding allocates its own magnitude or metadata; the
  document it reads, already parsed and held by the caller, is accounted by the parse, not by this
  guarantee. Its `COST` is a byte string's and one write of a `bool`.
- Its CDDL is the plain integer range or a bignum whose bytes an ABNF element matches (`.abnfb`, RFC
  9165, section 3): under tag 2 a nonzero byte and at least eight more, under tag 3 that or a byte
  with its top bit set and seven more.
- With `num-bigint`, `BigInt` converts to and from it, and `BigUint` into it, at the symbolic edge,
  outside any policy: the magnitude's bytes are the vector num-bigint's `to_bytes_be` allocates,
  moved in without a second copy.

## Hidden callback work and process limits

An in-process Rust trait cannot intercept work that its implementation does not report or announce.
Neither the admitted work nor requested allocator capacity is a hard CPU-time/RSS guarantee.

For native callbacks that are outside the cooperative trust boundary, run the operation in a worker
process. `examples/run-bounded-worker.sh` supplies a Linux user-systemd launcher with a 96 MiB
cgroup memory limit, disabled swap, a two-second per-process CPU limit, and a five-second service
runtime limit. The controls continue to apply when code ignores its budget. Failure to start the
service is an error; the script does not retry without isolation.

```sh
cargo build --example bounded_worker
sh examples/run-bounded-worker.sh "$PWD/target/debug/examples/bounded_worker" < record.cbor > validated.cbor
```

The example worker accepts at most 1 MiB, validates under finite work/storage limits and a nesting
limit, then publishes the original canonical bytes. Its standard-I/O runtime is covered by the
process boundary, not by the library's allocation permits. Check the exit status before publishing
the output file.

This launcher requires working user-systemd and delegated cgroup-v2 memory controls. `MemoryMax` is
cgroup memory accounting, **not a precise process RSS ceiling**; CPU-limit granularity and service
termination scheduling also apply. It is resource containment, not a security sandbox. Enforcement
on a deployment requires actual runaway CPU/memory and timeout probes there. No such successful
deployment run is recorded by merely adding this launcher.
