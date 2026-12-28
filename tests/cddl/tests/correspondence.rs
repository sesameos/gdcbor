//! Every derived fixture's CDDL corresponds to its decoders: over each
//! fixture's generated domain (`dcbor_cddl_check::mutations`), the symbolic
//! decoder (`TryFrom<CBOR>`) and, where the type derives it, the bounded
//! decoder (`decode_typed`) accept exactly the items the independent CDDL
//! validator admits against the derived document. Evidence class: checked,
//! over the generated domain.
//!
//! The domain, exactly: for each fixture, its samples (below, in
//! `every_finding`), each sample's mutations one level down
//! (`dcbor_cddl_check::mutations`), every replacement drawn from the value
//! classes `dcbor_cddl_check` lists ("The value classes the domain
//! reaches": the simple values, every integer type's range edges and one
//! past them, a float, an infinity, NaN, a text, a byte string, arrays, a
//! map, and two tagged items), each distinct encoding once. What it
//! excludes, and why each exclusion is one CDDL cannot express or one no
//! dCBOR item is, is that crate's "The value classes it excludes".
//!
//! The fixtures cover each schema form the derive emits: required and
//! optional map fields, the keys no field names, ignored by an open map and
//! refused by a closed one (`#[cbor(closed)]`: a record, one nested in it, a
//! tagged one, an enum's named variant, and one of no fields), a nested
//! derived type, a tag, an enum's unit, tuple and named variants, a newtype,
//! a unit struct,
//! a generic type at two instantiations (alone and side by side in one
//! document), integer ranges at both ends of `i64` and of the unsigned
//! widths, text, ruled text (`tstr .abnf`, the grammar of the rule's states,
//! `.and` its length bounds' `.size` and its longest run: of one state, an
//! ASCII text's among them, and of several, one with a text it excludes and
//! one of bounded runs, required and optional), byte strings, verbatim text
//! (`bstr .abnf`, of any text and under two rules), minimal big integers (`.abnfb` under
//! each bignum tag), fixed-length byte strings (`bstr .size N`, required and
//! optional), booleans and a table.
//!
//! Planted controls (`tests/data/controls/cddl-*.patch`), each in the
//! generator or the CDDL forms: a field optional in the decoders rendered
//! required; a key off by one; a tag omitted; the keys no field names
//! forbidden in an open map, and admitted in a closed one. Each must fail
//! `every_fixtures_cddl_admits_exactly_what_its_decoders_accept` with its
//! named divergence.

use dcbor::bounded::Limits;
use dcbor::bounded::decode::construction::in_place::Transferable;
use dcbor::bounded::decode::decode_typed;
use dcbor::cddl::document;
use dcbor::deranged::{RangedI8, RangedU32};
use dcbor::prelude::*;
use dcbor::{
    AsciiText, CBORBoundedDecodable, CBORCddl, CBORCodable, FixedBytes, InlineText, MinimalBigInt,
    Rule, RuledText, State, Step, ValueRule, Verbatim,
};
use dcbor_cddl_check::{Decoder, findings, mutations};
use std::collections::BTreeMap;

#[derive(CBORCodable, CBORBoundedDecodable, CBORCddl)]
#[cbor(open)]
struct Inner {
    #[cbor(n = 0)]
    flag: bool,
    #[cbor(n = 1)]
    bytes: ByteString,
}

#[derive(CBORCodable, CBORBoundedDecodable, CBORCddl)]
#[cbor(open)]
struct Record {
    #[cbor(n = 0)]
    name: String,
    #[cbor(n = 1)]
    count: u8,
    #[cbor(n = 2)]
    note: Option<String>,
    #[cbor(n = 3)]
    inner: Inner,
    #[cbor(n = 5)]
    offset: i64,
}

#[derive(CBORCodable, CBORBoundedDecodable, CBORCddl)]
#[cbor(tag = 40000, open)]
struct Stamped {
    #[cbor(n = 0)]
    at: u64,
}

#[derive(CBORCodable, CBORBoundedDecodable, CBORCddl)]
#[repr(u8)]
#[cbor(open)]
enum Shape {
    #[cbor(n = 0)]
    Point,
    #[cbor(n = 1)]
    Circle(u32),
    #[cbor(n = 2)]
    Rect {
        #[cbor(n = 0)]
        w: u16,
        #[cbor(n = 1)]
        h: Option<u16>,
    },
}

#[derive(CBORCodable, CBORBoundedDecodable, CBORCddl)]
struct Wrapper(Vec<u8>);

#[derive(CBORCodable, CBORBoundedDecodable, CBORCddl)]
struct Unit;

#[derive(CBORCodable, CBORBoundedDecodable, CBORCddl)]
#[cbor(open)]
struct Pair<A, B> {
    #[cbor(n = 0)]
    first: A,
    #[cbor(n = 1)]
    second: B,
}

/// Both instantiations of one generic type in one document: one rule each.
#[derive(CBORCodable, CBORBoundedDecodable, CBORCddl)]
#[cbor(open)]
struct Pairs {
    #[cbor(n = 0)]
    small: Pair<u8, String>,
    #[cbor(n = 1)]
    listed: Pair<Vec<u8>, bool>,
}

/// A closed record (`#[cbor(closed)]`), holding a closed record: each map
/// refuses a key no field names, its CDDL without the open member.
#[derive(CBORCodable, CBORBoundedDecodable, CBORCddl)]
#[cbor(closed)]
struct Sealed {
    #[cbor(n = 0)]
    name: String,
    #[cbor(n = 2)]
    note: Option<String>,
    #[cbor(n = 3)]
    inner: SealedInner,
}

#[derive(CBORCodable, CBORBoundedDecodable, CBORCddl)]
struct SealedInner {
    #[cbor(n = 0)]
    flag: bool,
}

/// A closed record under a tag.
#[derive(CBORCodable, CBORBoundedDecodable, CBORCddl)]
#[cbor(tag = 40001, closed)]
struct SealedStamp {
    #[cbor(n = 0)]
    at: u64,
}

/// A closed enum: its named variant's map is closed.
#[derive(CBORCodable, CBORBoundedDecodable, CBORCddl)]
#[repr(u8)]
enum SealedShape {
    #[cbor(n = 0)]
    Point,
    #[cbor(n = 1)]
    Rect {
        #[cbor(n = 0)]
        w: u16,
        #[cbor(n = 1)]
        h: Option<u16>,
    },
}

/// A closed record of no fields: the empty map alone.
#[derive(CBORCodable, CBORBoundedDecodable, CBORCddl)]
struct SealedEmpty {}

/// Fixed-length byte strings (`FixedBytes`), required and optional: each
/// field's map value is `bstr .size N`, a byte string of another length
/// refused by both decoders.
#[derive(CBORCodable, CBORBoundedDecodable, CBORCddl)]
#[cbor(closed)]
struct Digest {
    #[cbor(n = 0)]
    id: FixedBytes<2>,
    #[cbor(n = 1)]
    key: Option<FixedBytes<4>>,
}

/// ASCII texts (`AsciiText`), required and optional: each field's map value
/// is `tstr .abnf "*%x0-7F"`, a text with a code point at or past U+0080
/// refused by both decoders.
#[derive(CBORCodable, CBORBoundedDecodable, CBORCddl)]
#[cbor(closed)]
struct Label {
    #[cbor(n = 0)]
    name: AsciiText,
    #[cbor(n = 1)]
    alias: Option<AsciiText>,
}

/// Lowercase letters, digits and hyphens, one to four bytes: a rule of one
/// state, of ranges and a single code point.
struct Identifier;
impl ValueRule for Identifier {
    const RULE: Rule = Rule::new(&[State::ending(&[
        Step::chars('-', '-', 0),
        Step::chars('0', '9', 0),
        Step::chars('a', 'z', 0),
    ])])
    .length(1, 4);
}

/// Ruled texts (`RuledText`), required and optional: each field's map value
/// is the rule's grammar intersected with its length bounds, a text outside
/// either refused by both decoders.
#[derive(CBORCodable, CBORBoundedDecodable, CBORCddl)]
#[cbor(closed)]
struct Handle {
    #[cbor(n = 0)]
    name: RuledText<Identifier>,
    #[cbor(n = 1)]
    alias: Option<RuledText<Identifier>>,
}

/// One lowercase letter or more, but not `t`, a state no text ends in.
struct Word;
impl ValueRule for Word {
    const RULE: Rule = Rule::new(&[
        State::open(&[
            Step::chars('a', 's', 2),
            Step::chars('t', 't', 1),
            Step::chars('u', 'z', 2),
        ]),
        State::open(&[Step::chars('a', 'z', 2)]),
        State::ending(&[Step::chars('a', 'z', 2)]),
    ]);
}

/// Labels of one to three lowercase letters, two or more joined by dots: a
/// rule with a separator, a longest run and an ending of its own.
struct Labels;
impl ValueRule for Labels {
    const RULE: Rule = Rule::new(&[
        State::open(&[Step::chars('a', 'z', 1)]),
        State::open(&[Step::chars('.', '.', 2), Step::chars('a', 'z', 1)]),
        State::open(&[Step::chars('a', 'z', 3)]),
        State::ending(&[Step::chars('.', '.', 2), Step::chars('a', 'z', 3)]),
    ])
    .run(&[Step::chars('.', '.', 0)], 3);
}

/// No control character and no separator, one to four bytes, not `.` or
/// `..`: a verbatim text's rule of several states and ranges, with bounds.
struct Segment;
impl ValueRule for Segment {
    const RULE: Rule = Rule::new(&[
        State::open(&[
            Step::chars(' ', '-', 3),
            Step::chars('.', '.', 1),
            Step::chars('0', '~', 3),
            Step::chars('\u{A0}', char::MAX, 3),
        ]),
        State::open(&[
            Step::chars(' ', '-', 3),
            Step::chars('.', '.', 2),
            Step::chars('0', '~', 3),
            Step::chars('\u{A0}', char::MAX, 3),
        ]),
        State::open(&[
            Step::chars(' ', '.', 3),
            Step::chars('0', '~', 3),
            Step::chars('\u{A0}', char::MAX, 3),
        ]),
        State::ending(&[
            Step::chars(' ', '.', 3),
            Step::chars('0', '~', 3),
            Step::chars('\u{A0}', char::MAX, 3),
        ]),
    ])
    .length(1, 4);
}

/// An initial code point of its own, the empty text permitted.
struct Drive;
impl ValueRule for Drive {
    const RULE: Rule = Rule::new(&[
        State::ending(&[Step::chars('a', 'a', 1)]),
        State::ending(&[
            Step::chars('b', 'e', 1),
            Step::chars('\u{301}', '\u{301}', 1),
        ]),
    ]);
}

/// Verbatim texts (`Verbatim`) of any text and under rules, required and
/// optional, and ruled texts of several states: each field's map value is a
/// string its rule's ABNF grammar matches whole.
#[derive(CBORCodable, CBORBoundedDecodable, CBORCddl)]
#[cbor(closed)]
struct Path {
    #[cbor(n = 0)]
    text: Verbatim,
    #[cbor(n = 1)]
    segment: Verbatim<String, Segment>,
    #[cbor(n = 2)]
    drive: Option<Verbatim<String, Drive>>,
    #[cbor(n = 3)]
    word: Option<RuledText<Word>>,
    #[cbor(n = 4)]
    labels: Option<RuledText<Labels>>,
}

/// A slash, then no zero byte, one to four bytes: a rule over bytes, which
/// need not be UTF-8.
struct Slashed;
impl ValueRule for Slashed {
    const RULE: Rule = Rule::new(&[
        State::open(&[Step::bytes(b'/', b'/', 1)]),
        State::ending(&[Step::bytes(1, 0xFF, 1)]),
    ])
    .length(1, 4);
}

/// A byte string under a rule over its bytes, matched whole by an `.abnfb`
/// grammar, and integers of a declared range, unsigned and signed, each its
/// range.
#[derive(CBORCodable, CBORBoundedDecodable, CBORCddl)]
#[cbor(closed)]
struct Mount {
    #[cbor(n = 0)]
    point: Verbatim<ByteString, Slashed>,
    #[cbor(n = 1)]
    mode: RangedU32<0, 0o7777>,
    #[cbor(n = 2)]
    nice: Option<RangedI8<-5, 7>>,
}

/// Minimal big integers (`MinimalBigInt`), required and optional: each
/// field's map value is a plain integer, or a bignum outside its range with
/// no leading zero byte.
#[derive(CBORCodable, CBORBoundedDecodable, CBORCddl)]
#[cbor(closed)]
struct Amount {
    #[cbor(n = 0)]
    whole: MinimalBigInt,
    #[cbor(n = 1)]
    fee: Option<MinimalBigInt>,
}

#[derive(CBORCodable, CBORBoundedDecodable, CBORCddl)]
#[cbor(closed)]
struct InlineLabel {
    #[cbor(n = 0)]
    name: InlineText<4>,
    #[cbor(n = 1)]
    alias: Option<InlineText<3>>,
}

/// A table field: decoded symbolically only (the bounded B-tree binding is
/// the forked collections' alone).
#[derive(CBORCodable, CBORCddl)]
#[cbor(open)]
struct Ledger {
    #[cbor(n = 0)]
    totals: BTreeMap<String, u64>,
    #[cbor(n = 1)]
    owner: Option<i8>,
}

/// The symbolic decoder of `T`.
fn symbolic<T>(bytes: &[u8]) -> bool
where
    T: TryFrom<CBOR, Error = dcbor::Error>,
{
    CBOR::try_from_data(bytes).and_then(T::try_from).is_ok()
}

/// The bounded decoder of `T`, unlimited: its acceptance alone is compared.
fn bounded<T: Transferable<Limits> + 'static>(bytes: &[u8]) -> bool {
    decode_typed::<T, _>(bytes, &mut Limits::unlimited()).is_ok()
}

/// The CBOR of a derived value, as its symbolic encoder writes it.
fn encoded(value: impl CBOREncodable) -> CBOR {
    value.encode_cbor().expect("a fixture encodes")
}

fn record(note: Option<&str>) -> Record {
    Record {
        name: "ada".into(),
        count: 255,
        note: note.map(str::to_string),
        inner: Inner {
            flag: true,
            bytes: ByteString::from(vec![0u8, 1]),
        },
        offset: i64::MIN,
    }
}

/// The findings of `fixture`, its `document` against its `decoders` over
/// the domain of its `samples`, added to `all`.
fn check(
    all: &mut Vec<String>,
    fixture: &str,
    document: String,
    samples: Vec<CBOR>,
    decoders: &[Decoder<'_>],
) {
    all.extend(findings(fixture, &document, &mutations(&samples), decoders));
}

/// Every fixture's findings: its document, its domain, its decoders.
fn every_finding() -> Vec<String> {
    let mut all = Vec::new();
    let all_ref = &mut all;
    check(
        all_ref,
        "Record",
        document::<Record>(),
        vec![encoded(record(Some("n"))), encoded(record(None))],
        &[
            ("symbolic", &symbolic::<Record>),
            ("bounded", &bounded::<Record>),
        ],
    );
    check(
        all_ref,
        "Stamped",
        document::<Stamped>(),
        vec![
            Stamped { at: u64::MAX }
                .tagged_cbor()
                .expect("a tagged fixture encodes"),
        ],
        &[
            ("symbolic", &symbolic::<Stamped>),
            ("bounded", &bounded::<Stamped>),
        ],
    );
    check(
        all_ref,
        "Shape",
        document::<Shape>(),
        vec![
            encoded(Shape::Point),
            encoded(Shape::Circle(u32::MAX)),
            encoded(Shape::Rect { w: 3, h: Some(4) }),
            encoded(Shape::Rect { w: 0, h: None }),
        ],
        &[
            ("symbolic", &symbolic::<Shape>),
            ("bounded", &bounded::<Shape>),
        ],
    );
    check(
        all_ref,
        "Wrapper",
        document::<Wrapper>(),
        vec![encoded(Wrapper(vec![0, 255])), encoded(Wrapper(Vec::new()))],
        &[
            ("symbolic", &symbolic::<Wrapper>),
            ("bounded", &bounded::<Wrapper>),
        ],
    );
    check(
        all_ref,
        "Unit",
        document::<Unit>(),
        vec![encoded(Unit)],
        &[
            ("symbolic", &symbolic::<Unit>),
            ("bounded", &bounded::<Unit>),
        ],
    );
    check(
        all_ref,
        "Pair<u8, String>",
        document::<Pair<u8, String>>(),
        vec![encoded(Pair {
            first: 7u8,
            second: "s".to_string(),
        })],
        &[
            ("symbolic", &symbolic::<Pair<u8, String>>),
            ("bounded", &bounded::<Pair<u8, String>>),
        ],
    );
    check(
        all_ref,
        "Pair<Vec<u8>, bool>",
        document::<Pair<Vec<u8>, bool>>(),
        vec![encoded(Pair {
            first: vec![1u8],
            second: false,
        })],
        &[
            ("symbolic", &symbolic::<Pair<Vec<u8>, bool>>),
            ("bounded", &bounded::<Pair<Vec<u8>, bool>>),
        ],
    );
    check(
        all_ref,
        "Pairs",
        document::<Pairs>(),
        vec![encoded(Pairs {
            small: Pair {
                first: 0,
                second: String::new(),
            },
            listed: Pair {
                first: Vec::new(),
                second: true,
            },
        })],
        &[
            ("symbolic", &symbolic::<Pairs>),
            ("bounded", &bounded::<Pairs>),
        ],
    );
    check(
        all_ref,
        "Sealed",
        document::<Sealed>(),
        vec![
            encoded(Sealed {
                name: "s".into(),
                note: Some("n".into()),
                inner: SealedInner { flag: true },
            }),
            encoded(Sealed {
                name: String::new(),
                note: None,
                inner: SealedInner { flag: false },
            }),
        ],
        &[
            ("symbolic", &symbolic::<Sealed>),
            ("bounded", &bounded::<Sealed>),
        ],
    );
    check(
        all_ref,
        "SealedStamp",
        document::<SealedStamp>(),
        vec![
            SealedStamp { at: 7 }
                .tagged_cbor()
                .expect("a tagged fixture encodes"),
        ],
        &[
            ("symbolic", &symbolic::<SealedStamp>),
            ("bounded", &bounded::<SealedStamp>),
        ],
    );
    check(
        all_ref,
        "SealedShape",
        document::<SealedShape>(),
        vec![
            encoded(SealedShape::Point),
            encoded(SealedShape::Rect { w: 3, h: Some(4) }),
            encoded(SealedShape::Rect { w: 0, h: None }),
        ],
        &[
            ("symbolic", &symbolic::<SealedShape>),
            ("bounded", &bounded::<SealedShape>),
        ],
    );
    check(
        all_ref,
        "SealedEmpty",
        document::<SealedEmpty>(),
        vec![encoded(SealedEmpty {})],
        &[
            ("symbolic", &symbolic::<SealedEmpty>),
            ("bounded", &bounded::<SealedEmpty>),
        ],
    );
    check(
        all_ref,
        "Digest",
        document::<Digest>(),
        vec![
            encoded(Digest {
                id: FixedBytes::new([0, 255]),
                key: Some(FixedBytes::new([1, 2, 3, 4])),
            }),
            encoded(Digest {
                id: FixedBytes::new([7, 7]),
                key: None,
            }),
        ],
        &[
            ("symbolic", &symbolic::<Digest>),
            ("bounded", &bounded::<Digest>),
        ],
    );
    check(
        all_ref,
        "Label",
        document::<Label>(),
        vec![
            encoded(Label {
                name: AsciiText::new("\u{0}id\u{7F}").expect("an ASCII fixture"),
                alias: Some(AsciiText::new("k").expect("an ASCII fixture")),
            }),
            encoded(Label {
                name: AsciiText::new("").expect("an ASCII fixture"),
                alias: None,
            }),
        ],
        &[
            ("symbolic", &symbolic::<Label>),
            ("bounded", &bounded::<Label>),
        ],
    );
    check(
        all_ref,
        "Handle",
        document::<Handle>(),
        vec![
            encoded(Handle {
                name: RuledText::new("a-9z").expect("a ruled fixture"),
                alias: Some(RuledText::new("0").expect("a ruled fixture")),
            }),
            encoded(Handle {
                name: RuledText::new("-").expect("a ruled fixture"),
                alias: None,
            }),
        ],
        &[
            ("symbolic", &symbolic::<Handle>),
            ("bounded", &bounded::<Handle>),
        ],
    );
    check(
        all_ref,
        "Path",
        document::<Path>(),
        vec![
            encoded(Path {
                text: Verbatim::from("e\u{301}\u{0}"),
                segment: Verbatim::new("...a").expect("a ruled fixture"),
                drive: Some(Verbatim::new("a\u{301}b").expect("a ruled fixture")),
                word: Some(RuledText::new("tt").expect("a ruled fixture")),
                labels: Some(RuledText::new("abc.d.ef").expect("a ruled fixture")),
            }),
            encoded(Path {
                text: Verbatim::from(""),
                segment: Verbatim::new("\u{A0}").expect("a ruled fixture"),
                drive: Some(Verbatim::new("").expect("a ruled fixture")),
                word: None,
                labels: None,
            }),
        ],
        &[
            ("symbolic", &symbolic::<Path>),
            ("bounded", &bounded::<Path>),
        ],
    );
    check(
        all_ref,
        "Mount",
        document::<Mount>(),
        vec![
            encoded(Mount {
                point: Verbatim::new(b"/\xe9\xff".to_vec()).expect("a ruled fixture"),
                mode: RangedU32::new(0o7777).expect("within the range"),
                nice: Some(RangedI8::new(-5).expect("within the range")),
            }),
            encoded(Mount {
                point: Verbatim::new(b"/".to_vec()).expect("a ruled fixture"),
                mode: RangedU32::new(0).expect("within the range"),
                nice: None,
            }),
        ],
        &[
            ("symbolic", &symbolic::<Mount>),
            ("bounded", &bounded::<Mount>),
        ],
    );
    check(
        all_ref,
        "Amount",
        document::<Amount>(),
        vec![
            encoded(Amount {
                whole: MinimalBigInt::from(u64::MAX),
                fee: Some(
                    MinimalBigInt::from_parts(true, [0x80, 0, 0, 0, 0, 0, 0, 0])
                        .expect("a minimal fixture"),
                ),
            }),
            encoded(Amount {
                whole: MinimalBigInt::from(i64::MIN),
                fee: None,
            }),
        ],
        &[
            ("symbolic", &symbolic::<Amount>),
            ("bounded", &bounded::<Amount>),
        ],
    );
    check(
        all_ref,
        "InlineLabel",
        document::<InlineLabel>(),
        vec![
            encoded(InlineLabel {
                name: InlineText::try_from_str("éé").unwrap(),
                alias: Some(InlineText::try_from_str("€").unwrap()),
            }),
            encoded(InlineLabel {
                name: InlineText::try_from_str("").unwrap(),
                alias: None,
            }),
        ],
        &[
            ("symbolic", &symbolic::<InlineLabel>),
            ("bounded", &bounded::<InlineLabel>),
        ],
    );
    check(
        all_ref,
        "Ledger",
        document::<Ledger>(),
        vec![
            encoded(Ledger {
                totals: BTreeMap::from([("a".to_string(), 1u64), ("b".to_string(), u64::MAX)]),
                owner: Some(i8::MIN),
            }),
            encoded(Ledger {
                totals: BTreeMap::new(),
                owner: None,
            }),
        ],
        &[("symbolic", &symbolic::<Ledger>)],
    );
    all
}

/// The correspondence over every fixture's domain, every finding listed.
#[test]
fn every_fixtures_cddl_admits_exactly_what_its_decoders_accept() {
    let found = every_finding();
    assert!(
        found.is_empty(),
        "{} findings:\n{}",
        found.len(),
        found.join("\n")
    );
}

/// Each form the derive emits, pinned: a change to the generated text is
/// seen here as text, beside its semantic consequence above.
#[test]
fn every_fixtures_document_is_its_schema_in_rfc_8610() {
    let i64_range = "-9223372036854775808..9223372036854775807";
    assert_eq!(
        document::<Record>(),
        format!(
            "dcbor-root = Record\n\
             Record = {{ 0: tstr, 1: 0..255, ? 2: tstr, 3: Inner, 5: {i64_range}, * any => any }}\n\
             Inner = {{ 0: bool, 1: bstr, * any => any }}\n"
        )
    );
    assert_eq!(
        document::<Stamped>(),
        "dcbor-root = Stamped\nStamped = #6.40000({ 0: uint, * any => any })\n"
    );
    assert_eq!(
        document::<Shape>(),
        "dcbor-root = Shape\n\
         Shape = 0 / [1, 0..4294967295] / [2, { 0: 0..65535, ? 1: 0..65535, * any => any }]\n"
    );
    assert_eq!(
        document::<Wrapper>(),
        "dcbor-root = Wrapper\nWrapper = [* 0..255]\n"
    );
    assert_eq!(document::<Unit>(), "dcbor-root = Unit\nUnit = null\n");
    assert_eq!(
        document::<Pairs>(),
        "dcbor-root = Pairs\n\
         Pairs = { 0: Pair, 1: Pair-2, * any => any }\n\
         Pair = { 0: 0..255, 1: tstr, * any => any }\n\
         Pair-2 = { 0: [* 0..255], 1: bool, * any => any }\n"
    );
    assert_eq!(
        document::<Sealed>(),
        "dcbor-root = Sealed\n\
         Sealed = { 0: tstr, ? 2: tstr, 3: SealedInner }\n\
         SealedInner = { 0: bool }\n"
    );
    assert_eq!(
        document::<SealedStamp>(),
        "dcbor-root = SealedStamp\nSealedStamp = #6.40001({ 0: uint })\n"
    );
    assert_eq!(
        document::<SealedShape>(),
        "dcbor-root = SealedShape\n\
         SealedShape = 0 / [1, { 0: 0..65535, ? 1: 0..65535 }]\n"
    );
    assert_eq!(
        document::<SealedEmpty>(),
        "dcbor-root = SealedEmpty\nSealedEmpty = { }\n"
    );
    assert_eq!(
        document::<Digest>(),
        "dcbor-root = Digest\nDigest = { 0: bstr .size 2, ? 1: bstr .size 4 }\n"
    );
    assert_eq!(
        document::<Label>(),
        "dcbor-root = Label\n\
         Label = { 0: tstr .abnf \"*%x0-7F\", ? 1: tstr .abnf \"*%x0-7F\" }\n"
    );
    let identifier = r#"(tstr .size (1..4)) .and (tstr .abnf "*(%x2D / %x30-39 / %x61-7A)")"#;
    assert_eq!(
        document::<Handle>(),
        format!(
            "dcbor-root = Handle\n\
             Handle = {{ 0: {identifier}, ? 1: {identifier} }}\n"
        )
    );
    // Each state a rule, its alternatives by the state they lead to, optional
    // where a text may end; the lines separated by CDDL's `\n` escape.
    let segment = concat!(
        r#"(bstr .size (1..4)) .and (bstr .abnf "s0"#,
        r"\ns0 = %x2E s1 / (%x20-2D / %x30-7E / %xA0-10FFFF) s3",
        r"\ns1 = %x2E s2 / (%x20-2D / %x30-7E / %xA0-10FFFF) s3",
        r"\ns2 = (%x20-2E / %x30-7E / %xA0-10FFFF) s3",
        r#"\ns3 = [(%x20-2E / %x30-7E / %xA0-10FFFF) s3]")"#,
    );
    let drive = r#"bstr .abnf "s0\ns0 = [%x61 s1]\ns1 = [(%x62-65 / %x301) s1]""#;
    let size = format!("tstr .size (1..{})", usize::MAX);
    let word = concat!(
        r#"tstr .abnf "s0\ns0 = %x74 s1 / (%x61-73 / %x75-7A) s2"#,
        r#"\ns1 = %x61-7A s2\ns2 = [%x61-7A s2]""#,
    );
    let labels = concat!(
        r#"tstr .abnf "s0\ns0 = %x61-7A s1\ns1 = %x61-7A s1 / %x2E s2"#,
        r#"\ns2 = %x61-7A s3\ns3 = [%x2E s2 / %x61-7A s3]""#,
    );
    let run = r#"tstr .abnf "*3(%x0-2D / %x2F-10FFFF) *(%x2E *3(%x0-2D / %x2F-10FFFF))""#;
    assert_eq!(
        document::<Path>(),
        format!(
            "dcbor-root = Path\n\
             Path = {{ 0: bstr .abnf \"*%x0-10FFFF\", 1: {segment}, ? 2: {drive}, \
             ? 3: ({size}) .and ({word}), ? 4: (({size}) .and ({labels})) .and ({run}) }}\n"
        )
    );
    let slashed = concat!(
        r#"(bstr .size (1..4)) .and (bstr .abnfb "s0"#,
        r"\ns0 = %x2F s1",
        r#"\ns1 = [%x1-FF s1]")"#,
    );
    assert_eq!(
        document::<Mount>(),
        format!(
            "dcbor-root = Mount\n\
             Mount = {{ 0: {slashed}, 1: 0..4095, ? 2: -5..7 }}\n"
        )
    );
    assert_eq!(
        document::<Amount>(),
        "dcbor-root = Amount\n\
         Amount = { 0: MinimalBigInt, ? 1: MinimalBigInt }\n\
         MinimalBigInt = -9223372036854775808..18446744073709551615 / \
         #6.2(bstr .abnfb \"%x1-FF 8*%x0-FF\") / \
         #6.3(bstr .abnfb \"%x1-FF 8*%x0-FF / %x80-FF 7%x0-FF\")\n"
    );
    assert_eq!(
        document::<InlineLabel>(),
        "dcbor-root = InlineLabel\n\
         InlineLabel = { 0: tstr .size (0..4), ? 1: tstr .size (0..3) }\n"
    );
    assert_eq!(
        document::<Ledger>(),
        "dcbor-root = Ledger\n\
         Ledger = { 0: { * tstr => uint }, ? 1: -128..127, * any => any }\n"
    );
}

/// The check is not vacuous: the domain of a fixture holds items its
/// decoders refuse and the validator refuses, of each kind a control
/// targets, so a planted divergence of any kind has an item to show on.
#[test]
fn the_domain_holds_every_kind_of_mutation_a_control_targets() {
    let domain = mutations(&[
        encoded(record(Some("n"))),
        Stamped { at: 1 }
            .tagged_cbor()
            .expect("a tagged fixture encodes"),
        encoded(Shape::Circle(1)),
        encoded(Digest {
            id: FixedBytes::new([0, 255]),
            key: None,
        }),
    ]);
    let labels: Vec<&str> = domain.iter().map(|item| item.label.as_str()).collect();
    for wanted in [
        "valid",
        "key 2 removed",
        "unknown key 99 added",
        "unknown key \"x\" added",
        "tag 40000 stripped",
        "tag 40000 changed to 40001",
        "discriminant 1 changed to 2",
        "key 3 > key 0 removed",
        "key 1 > replaced by u8::MAX + 1",
        "key 5 > replaced by i64::MAX + 1",
        "element 1 > replaced by u32::MAX + 1",
        "replaced by 1.5",
        "replaced by NaN",
        "replaced by tag 2 around a byte string",
        "key 0 > a byte shorter",
        "key 0 > a byte longer",
        "key 0 > replaced by the last ASCII text",
        "key 0 > replaced by the first non-ASCII text",
    ] {
        assert!(labels.contains(&wanted), "no `{wanted}` item: {labels:?}");
    }
}
