//! A value whose exact bytes are data, carried as a CBOR byte string and under
//! a rule: UTF-8 text in any normalization, or bytes that need not be text.
//!
//! A dCBOR text string is in NFC (draft-mcnally-deterministic-cbor,
//! "Strings"), so an encoder must change, or refuse, a text that is not: a
//! file name whose accent is a combining mark names another file once
//! composed, and a signed or searched text no longer matches its bytes. A byte
//! string's one rule is a definite length, so it carries the value unchanged,
//! and one value still has one encoding. What the byte string no longer says,
//! that it holds text, or a path, the type and its CDDL do (`bstr .abnf`,
//! `bstr .abnfb`, RFC 9165, section 3): its decoders refuse bytes that are not
//! UTF-8 where it holds text, and a value its rule does not admit.

import_stdlib!();

use core::marker::PhantomData;

use crate::bounded::decode::construction::in_place::text::{Buffer, Content};
use crate::rule::Declared;
use crate::{AnyText, ByteString, CBOR, CBORCase, Error, Result, ValueRule};

/// A value kept exactly as given, in the buffer `B`: a text in a `String`, or
/// in [`Protected<S, str>`](crate::bounded::decode::construction::in_place::Protected)
/// for a text its owner holds in storage of its own; bytes in a
/// [`ByteString`].
///
/// ```
/// use dcbor::prelude::*;
/// use dcbor::Verbatim;
///
/// # fn main() -> dcbor::Result<()> {
/// // "é" as "e" and a combining acute accent, which is not NFC.
/// let name = Verbatim::from("re\u{301}sume\u{301}");
/// let cbor = CBOR::from(name.clone());
/// assert_eq!(cbor.diagnostic(), "h'7265cc8173756d65cc81'");
/// assert_eq!(<Verbatim>::try_from(cbor)?, name);
/// // As a CBOR text it is composed when encoded: another text.
/// let encoded = CBOR::from(name.as_str()).to_cbor_data();
/// let composed = String::try_from(CBOR::try_from_data(encoded)?)?;
/// assert_eq!(composed, "r\u{e9}sum\u{e9}");
/// assert_ne!(composed, name.as_str());
/// # Ok(())
/// # }
/// ```
///
/// Two texts are equal when their characters are, not when they look alike:
/// `"\u{e9}"` and `"e\u{301}"` differ.
///
/// Its bounded decoding (`InPlace`) checks the byte string in windows of at
/// most a quantum, each admitted before it is inspected, a text's as UTF-8
/// first, before it reserves the buffer, so a refused value is never copied
/// into it; [`crate::Error::InvalidUtf8`] says where bytes stop being text,
/// and nothing of what they are.
///
/// The value may be under a rule `R` ([`ValueRule`]), the same declaration a
/// [`crate::RuledText`] takes. A name that must keep its spelling and still be
/// a name is one:
///
/// ```
/// use dcbor::{Error, Rule, State, Step, ValueRule, Verbatim};
///
/// /// One path segment: no control character and no separator, at most 255
/// /// bytes, and neither of the names a directory gives itself and its
/// /// parent.
/// struct Segment;
/// impl ValueRule for Segment {
///     const RULE: Rule = {
///         const ANY: &[Step] = &[
///             Step::chars(' ', '.', 3),
///             Step::chars('0', '~', 3),
///             Step::chars('\u{A0}', char::MAX, 3),
///         ];
///         Rule::new(&[
///             State::open(&[
///                 Step::chars(' ', '-', 3),
///                 Step::chars('.', '.', 1),
///                 Step::chars('0', '~', 3),
///                 Step::chars('\u{A0}', char::MAX, 3),
///             ]),
///             State::open(&[
///                 Step::chars(' ', '-', 3),
///                 Step::chars('.', '.', 2),
///                 Step::chars('0', '~', 3),
///                 Step::chars('\u{A0}', char::MAX, 3),
///             ]),
///             State::open(ANY),
///             State::ending(ANY),
///         ])
///         .length(1, 255)
///     };
/// }
/// type Name = Verbatim<String, Segment>;
///
/// assert_eq!(Name::new("re\u{301}sume\u{301}").unwrap().as_str().len(), 10);
/// assert!(matches!(Name::new("a/b"), Err(Error::OutsideRule(0x2F))));
/// assert!(matches!(Name::new(".."), Err(Error::Unfinished)));
/// ```
///
/// A native path need not be text. Its rule is over its bytes:
///
/// ```
/// use dcbor::prelude::*;
/// use dcbor::{Error, Rule, State, Step, ValueRule, Verbatim};
///
/// /// An absolute path of at most 4095 bytes, none of them zero.
/// struct Absolute;
/// impl ValueRule for Absolute {
///     const RULE: Rule = Rule::new(&[
///         State::open(&[Step::bytes(b'/', b'/', 1)]),
///         State::ending(&[Step::bytes(1, 0xFF, 1)]),
///     ])
///     .length(1, 4095);
/// }
/// type Path = Verbatim<ByteString, Absolute>;
///
/// # fn main() -> dcbor::Result<()> {
/// let path = Path::new(b"/srv/caf\xe9".to_vec())?;
/// let cbor = CBOR::from(path.clone());
/// assert_eq!(cbor.hex(), "492f7372762f636166e9");
/// assert_eq!(Path::try_from(cbor)?, path);
/// assert!(matches!(Path::new(b"srv".to_vec()), Err(Error::OutsideRule(0x73))));
/// assert!(matches!(Path::new(b"/srv\0".to_vec()), Err(Error::OutsideRule(0))));
/// # Ok(())
/// # }
/// ```
///
/// A rule over bytes that names a symbol no byte is does not compile:
///
/// ```compile_fail,E0080
/// use dcbor::{ByteString, Rule, State, Step, ValueRule, Verbatim};
/// struct Wide;
/// impl ValueRule for Wide {
///     const RULE: Rule =
///         Rule::new(&[State::ending(&[Step::chars('a', '\u{100}', 0)])]);
/// }
/// let _ = Verbatim::<ByteString, Wide>::new(b"a".to_vec());
/// ```
///
/// Every construction of a value under a rule checks it. Only the rule every
/// text satisfies, [`AnyText`], the default, has conversions that cannot
/// fail, so a rule is never passed by:
///
/// ```compile_fail,E0599
/// use dcbor::{Rule, State, Step, ValueRule, Verbatim};
/// struct Letters;
/// impl ValueRule for Letters {
///     const RULE: Rule = Rule::new(&[State::ending(&[Step::chars('a', 'z', 0)])]);
/// }
/// let _ = Verbatim::<String, Letters>::from_inner(String::from("1"));
/// ```
///
/// Transparent over its buffer: the bounded decoding builds the value at its
/// own place.
#[repr(transparent)]
pub struct Verbatim<B = String, R: ValueRule = AnyText>(B, PhantomData<fn() -> R>);

impl<B: Buffer + AsRef<B::Source>, R: ValueRule> Verbatim<B, R> {
    /// The value `buffer` holds, moved and never copied, refused as
    /// [`Self::check`] refuses it.
    pub fn new(buffer: impl Into<B>) -> Result<Self> {
        let buffer = buffer.into();
        Self::check(buffer.as_ref())?;
        Ok(Self(buffer, PhantomData))
    }

    /// Its bytes, a text's its UTF-8.
    pub fn as_bytes(&self) -> &[u8] {
        self.0.as_ref().payload()
    }
}

impl<B: AsRef<str>, R: ValueRule> Verbatim<B, R> {
    /// The text.
    pub fn as_str(&self) -> &str {
        self.0.as_ref()
    }
}

impl<B: Buffer, R: ValueRule> Verbatim<B, R> {
    /// Whether `value`, borrowed, is one of `R`: refused unless of a length
    /// `R` admits ([`Error::RuleLength`]), then at its first symbol `R` does
    /// not take ([`Error::OutsideRule`], [`Error::RunTooLong`]), then when
    /// `R` lets no value end there ([`Error::Unfinished`]). A text's
    /// normalization is never a reason.
    pub fn check(value: &B::Source) -> Result<()> {
        const { &Declared::<R, B::Source>::RULE }.admits(
            <B::Source as Content>::GREATEST,
            value.payload().len(),
            value.symbols(),
        )
    }
}

impl<B, R: ValueRule> Verbatim<B, R> {
    /// The buffer, taken: the value's own storage, not a copy.
    pub fn into_inner(self) -> B {
        self.0
    }
}

impl<B: Buffer<Source = str>> Verbatim<B> {
    /// The text `buffer` holds, moved and never copied. Every text is one.
    pub const fn from_inner(buffer: B) -> Self {
        Self(buffer, PhantomData)
    }
}

impl<B: Clone, R: ValueRule> Clone for Verbatim<B, R> {
    fn clone(&self) -> Self {
        Self(self.0.clone(), PhantomData)
    }
}

impl<B: Copy, R: ValueRule> Copy for Verbatim<B, R> {}

/// The buffer's copy, which holds the bytes the rule already admitted.
impl<B: crate::TryClone, R: ValueRule> crate::TryClone for Verbatim<B, R> {
    fn try_clone(&self) -> core::result::Result<Self, crate::TryReserveError> {
        Ok(Self(self.0.try_clone()?, PhantomData))
    }
}

impl<B: fmt::Debug, R: ValueRule> fmt::Debug for Verbatim<B, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Verbatim").field(&self.0).finish()
    }
}

/// The buffer's default. A rule may refuse it, so only [`AnyText`]'s has one.
impl<B: Buffer<Source = str> + Default> Default for Verbatim<B> {
    fn default() -> Self {
        Self::from_inner(B::default())
    }
}

impl<B: PartialEq, R: ValueRule> PartialEq for Verbatim<B, R> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<B: Eq, R: ValueRule> Eq for Verbatim<B, R> {}

impl<B: PartialOrd, R: ValueRule> PartialOrd for Verbatim<B, R> {
    fn partial_cmp(&self, other: &Self) -> Option<cmp::Ordering> {
        self.0.partial_cmp(&other.0)
    }
}

impl<B: Ord, R: ValueRule> Ord for Verbatim<B, R> {
    fn cmp(&self, other: &Self) -> cmp::Ordering {
        self.0.cmp(&other.0)
    }
}

impl<B: hash::Hash, R: ValueRule> hash::Hash for Verbatim<B, R> {
    fn hash<H: hash::Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

impl<B: AsRef<str>, R: ValueRule> AsRef<str> for Verbatim<B, R> {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

/// Its equality, order and hash are its text's, so a collection finds it by a
/// `str`.
impl<R: ValueRule> core::borrow::Borrow<str> for Verbatim<String, R> {
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

/// `text`, moved and never copied.
impl From<String> for Verbatim {
    fn from(text: String) -> Self {
        Self::from_inner(text)
    }
}

impl From<&str> for Verbatim {
    fn from(text: &str) -> Self {
        Self::from_inner(String::from(text))
    }
}

/// A borrowed text, checked ([`Verbatim::check`]) before it is copied.
impl<R: ValueRule> core::str::FromStr for Verbatim<String, R> {
    type Err = Error;

    fn from_str(text: &str) -> Result<Self> {
        Self::check(text)?;
        Ok(Self(String::from(text), PhantomData))
    }
}

/// Borrowed bytes, checked ([`Verbatim::check`]) before they are copied.
impl<R: ValueRule> TryFrom<&[u8]> for Verbatim<ByteString, R> {
    type Error = Error;

    fn try_from(bytes: &[u8]) -> Result<Self> {
        Self::check(bytes)?;
        Ok(Self(ByteString::from(bytes), PhantomData))
    }
}

impl<R: ValueRule> fmt::Display for Verbatim<String, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// The byte string of its UTF-8, its bytes never copied.
impl<R: ValueRule> From<Verbatim<String, R>> for CBOR {
    fn from(text: Verbatim<String, R>) -> Self {
        ByteString::from(text.0.into_bytes()).into()
    }
}

/// The byte string itself, never copied.
impl<R: ValueRule> From<Verbatim<ByteString, R>> for CBOR {
    fn from(bytes: Verbatim<ByteString, R>) -> Self {
        bytes.0.into()
    }
}

/// A CBOR byte string of UTF-8 its rule admits: refused by its length, then
/// as [`Error::InvalidUtf8`], then as [`Verbatim::check`] refuses it. Any
/// other value, a CBOR text included, is [`Error::WrongType`], so a text has
/// one encoding. Bounded decoding refuses exactly the same byte strings; of
/// one refused for several reasons it names the first in its first refused
/// window, where this names the first of the order above.
impl<R: ValueRule> TryFrom<CBOR> for Verbatim<String, R> {
    type Error = Error;

    fn try_from(cbor: CBOR) -> Result<Self> {
        let CBORCase::ByteString(bytes) = cbor.into_case() else {
            return Err(Error::WrongType);
        };
        if let Some(refusal) =
            const { &Declared::<R, str>::RULE }.length_refused(bytes.data().len())
        {
            return Err(refusal);
        }
        let text = String::from_utf8(bytes.into()).map_err(|error| error.utf8_error())?;
        Self::new(text)
    }
}

/// A CBOR byte string its rule admits, refused as [`Verbatim::check`] refuses
/// it; any other value is [`Error::WrongType`].
impl<R: ValueRule> TryFrom<CBOR> for Verbatim<ByteString, R> {
    type Error = Error;

    fn try_from(cbor: CBOR) -> Result<Self> {
        match cbor.into_case() {
            CBORCase::ByteString(bytes) => Self::new(bytes),
            _ => Err(Error::WrongType),
        }
    }
}

/// Bounded encoding: the byte string of its bytes, which the value's
/// construction already proved to keep its rule.
impl<B: Buffer + AsRef<B::Source>, R: ValueRule> crate::bounded::encoding::Schema
    for Verbatim<B, R>
{
    fn instruction(&self, index: usize) -> crate::bounded::encoding::Instruction<'_> {
        crate::bounded::encoding::byte_string(self.as_bytes(), index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bounded::decode::construction::in_place::Transferable;
    use crate::bounded::decode::project::{Project, project};
    use crate::bounded::decode::{DecodeError, decode, decode_typed};
    use crate::bounded::encoding::Schema;
    use crate::bounded::{Limits, WriteWork, encode};
    use crate::{Rule, State, Step};

    /// Texts no CBOR text string can carry unchanged, and the plain ones.
    const TEXTS: &[&str] = &[
        "",
        "plain",
        "\u{e9}",
        "e\u{301}",
        "\u{212b}",
        "\u{1100}\u{1161}",
        "q\u{301}\u{316}",
        "\u{0}\u{7f}\u{1f600}",
    ];

    /// The wire form of `text`, written by hand: a byte string's head, then
    /// its UTF-8.
    fn wire(text: &str) -> Vec<u8> {
        let length = u8::try_from(text.len()).unwrap();
        let mut wire = if length < 24 {
            vec![0x40 | length]
        } else {
            vec![0x58, length]
        };
        wire.extend_from_slice(text.as_bytes());
        wire
    }

    /// Every codec path writes and reads the same bytes and keeps every
    /// character, the texts that are not NFC among them.
    #[test]
    fn every_path_keeps_every_character() {
        let long = format!("{}e\u{301}", "x".repeat(63));
        for text in TEXTS.iter().copied().chain([long.as_str()]) {
            let value = Verbatim::from(text);
            let wire = wire(text);
            assert_eq!(CBOR::from(value.clone()).to_cbor_data(), wire);
            assert_eq!(
                encode(&value, &mut Limits::unlimited()).unwrap().as_ref(),
                wire
            );
            let symbolic = CBOR::try_from_data(&wire).unwrap();
            assert_eq!(<Verbatim>::try_from(symbolic).unwrap(), value);
            let mut a = Limits::unlimited();
            let decoded = decode_typed::<Verbatim, _>(&wire, &mut a).unwrap();
            assert_eq!(decoded.value().as_str(), text);
            drop(decoded);
            assert_eq!(a.live_bytes(), 0);
            let document = decode(&wire, 0, &mut Limits::unlimited()).unwrap();
            let viewed = project::<Verbatim, _>(document.root(), &mut Limits::unlimited()).unwrap();
            assert_eq!(viewed, text);
            assert_eq!(viewed.as_ptr(), wire[wire.len() - text.len()..].as_ptr());
        }
    }

    /// Bytes that are not UTF-8 are refused by every decoder at the byte the
    /// standard library's validation of the whole string names, in the first
    /// window and past it, and a value of another kind by its kind.
    #[test]
    fn every_decoder_refuses_the_same_bytes_at_the_same_place() {
        fn place(error: Error) -> (usize, Option<usize>) {
            match error {
                Error::InvalidUtf8 {
                    valid_up_to,
                    error_len,
                } => (valid_up_to, error_len),
                error => panic!("{error:?}"),
            }
        }
        for prefix in [0, 1, 61, 62, 63, 64, 65, 130] {
            for invalid in [&b"\xff"[..], b"\xc3", b"\xe2\x82a", b"\x80\x80\x80\x80"] {
                let mut bytes = vec![b'x'; prefix];
                bytes.extend_from_slice(invalid);
                let whole = core::str::from_utf8(&bytes).unwrap_err();
                let whole = (whole.valid_up_to(), whole.error_len());
                let wire = CBOR::to_byte_string(&bytes).to_cbor_data();
                let symbolic =
                    <Verbatim>::try_from(CBOR::try_from_data(&wire).unwrap()).unwrap_err();
                assert_eq!(place(symbolic), whole);
                let mut a = Limits::unlimited();
                match decode_typed::<Verbatim, _>(&wire, &mut a).map(|_| ()) {
                    Err(DecodeError::Invalid(error)) => assert_eq!(place(error), whole),
                    other => panic!("{other:?}"),
                }
                assert_eq!(a.live_bytes(), 0);
                let document = decode(&wire, 0, &mut Limits::unlimited()).unwrap();
                match project::<Verbatim, _>(document.root(), &mut Limits::unlimited()) {
                    Err(DecodeError::Invalid(error)) => assert_eq!(place(error), whole),
                    other => panic!("{other:?}"),
                }
            }
        }
    }

    /// No control character and no separator, one to 70 bytes, not `.` or
    /// `..`.
    struct Segment;
    impl ValueRule for Segment {
        const RULE: Rule = {
            const ANY: &[Step] = &[
                Step::chars(' ', '.', 3),
                Step::chars('0', '~', 3),
                Step::chars('\u{a0}', char::MAX, 3),
            ];
            Rule::new(&[
                State::open(&[
                    Step::chars(' ', '-', 3),
                    Step::chars('.', '.', 1),
                    Step::chars('0', '~', 3),
                    Step::chars('\u{a0}', char::MAX, 3),
                ]),
                State::open(&[
                    Step::chars(' ', '-', 3),
                    Step::chars('.', '.', 2),
                    Step::chars('0', '~', 3),
                    Step::chars('\u{a0}', char::MAX, 3),
                ]),
                State::open(ANY),
                State::ending(ANY),
            ])
            .length(1, 70)
        };
    }
    type Name = Verbatim<String, Segment>;

    /// Segments of one to 70 bytes, none of them zero, each after a slash.
    struct Slashed;
    impl ValueRule for Slashed {
        const RULE: Rule = Rule::new(&[
            State::open(&[Step::bytes(b'/', b'/', 1)]),
            State::open(&[Step::bytes(1, b'.', 2), Step::bytes(b'0', 0xFF, 2)]),
            State::ending(&[
                Step::bytes(1, b'.', 2),
                Step::bytes(b'/', b'/', 1),
                Step::bytes(b'0', 0xFF, 2),
            ]),
        ])
        .run(&[Step::bytes(b'/', b'/', 0)], 70);
    }
    type Path = Verbatim<ByteString, Slashed>;

    /// The one refusal of `bytes` as a `T` every decoder gives, or none when
    /// every one of them accepts it, unchanged. The bounded decoder and the
    /// projection hold nothing afterwards.
    fn refused<T>(bytes: &[u8], held: fn(&T) -> &[u8]) -> Option<String>
    where
        T: TryFrom<CBOR, Error = Error> + Into<CBOR> + Clone + Schema,
        T: Transferable<Limits> + 'static,
        T: for<'d, 'a> Project<View<'d, 'a>: AsRef<[u8]>>,
    {
        let wire = CBOR::to_byte_string(bytes).to_cbor_data();
        let shown = |error: &Error| format!("{error:?}");
        let symbolic = match T::try_from(CBOR::try_from_data(&wire).unwrap()) {
            Ok(value) => {
                assert_eq!(held(&value), bytes);
                assert_eq!(
                    encode(&value, &mut Limits::unlimited()).unwrap().as_ref(),
                    wire
                );
                let symbolic: CBOR = value.into();
                assert_eq!(symbolic.to_cbor_data(), wire);
                None
            }
            Err(error) => Some(shown(&error)),
        };
        let mut a = Limits::unlimited();
        let bounded = match decode_typed::<T, _>(&wire, &mut a) {
            Ok(decoded) => {
                assert_eq!(held(decoded.value()), bytes);
                None
            }
            Err(DecodeError::Invalid(error)) => Some(shown(&error)),
            Err(error) => panic!("{error:?}"),
        };
        assert_eq!(a.live_bytes(), 0);
        let document = decode(&wire, 0, &mut Limits::unlimited()).unwrap();
        let viewed = match project::<T, _>(document.root(), &mut Limits::unlimited()) {
            Ok(viewed) => {
                let viewed: &[u8] = viewed.as_ref();
                assert_eq!(viewed, bytes);
                assert_eq!(viewed.as_ptr(), wire[wire.len() - bytes.len()..].as_ptr());
                None
            }
            Err(DecodeError::Invalid(error)) => Some(shown(&error)),
            Err(error) => panic!("{error:?}"),
        };
        assert_eq!(symbolic, bounded, "{bytes:02x?}");
        assert_eq!(symbolic, viewed, "{bytes:02x?}");
        symbolic
    }

    /// A text under a rule keeps its spelling and is refused alike by every
    /// decoder: by its length, the first window's first decision; by a code
    /// point, in the first window and past it; as a text that may not end
    /// there; and as bytes that are not UTF-8. A text only beginning with
    /// such a one, or holding it, is a text of the rule.
    #[test]
    fn every_decoder_applies_a_texts_rule_alike() {
        let refused = |bytes: &[u8]| refused::<Name>(bytes, Name::as_bytes);
        let long = "x".repeat(70);
        for admitted in [
            "a",
            "...",
            ".a",
            "a..",
            "e\u{301}",
            "\u{212b}",
            "\u{a0}\u{10ffff}",
            long.as_str(),
        ] {
            assert_eq!(refused(admitted.as_bytes()), None, "{admitted:?}");
        }
        let late = format!("{}/", "x".repeat(66));
        let past = "x".repeat(71);
        for (text, refusal) in [
            ("", "RuleLength { length: 0, min: 1, max: 70 }"),
            (past.as_str(), "RuleLength { length: 71, min: 1, max: 70 }"),
            (".", "Unfinished"),
            ("..", "Unfinished"),
            ("a/b", "OutsideRule(47)"),
            ("\u{85}", "OutsideRule(133)"),
            (late.as_str(), "OutsideRule(47)"),
        ] {
            assert_eq!(refused(text.as_bytes()).as_deref(), Some(refusal));
        }
        assert_eq!(
            refused(b"a\xff").as_deref(),
            Some("InvalidUtf8 { valid_up_to: 1, error_len: Some(1) }")
        );
    }

    /// Bytes under a rule are refused alike by every decoder, bytes that are
    /// not UTF-8 among those admitted: at the first byte, past the first
    /// window, across it, and at the end, which the end of a window is not.
    #[test]
    fn every_decoder_applies_a_byte_strings_rule_alike() {
        let refused = |bytes: &[u8]| refused::<Path>(bytes, Path::as_bytes);
        let segment = |count: usize| "x".repeat(count);
        let long = format!("/{0}/{0}", segment(70));
        // Exactly a window, whose end is no path's, and one byte more.
        let ends = format!("/{}/", segment(62));
        let longer = format!("{ends}a");
        for admitted in [
            &b"/a"[..],
            b"/caf\xe9/\xff\x80",
            long.as_bytes(),
            longer.as_bytes(),
        ] {
            assert_eq!(refused(admitted), None, "{admitted:02x?}");
        }
        let over = format!("/{}", segment(71));
        let zero = format!("/{}\0", segment(66));
        let empty = format!("RuleLength {{ length: 0, min: 1, max: {} }}", usize::MAX);
        for (bytes, refusal) in [
            (&b""[..], empty.as_str()),
            (b"a", "OutsideRule(97)"),
            (b"//a", "OutsideRule(47)"),
            (b"/", "Unfinished"),
            (ends.as_bytes(), "Unfinished"),
            (zero.as_bytes(), "OutsideRule(0)"),
            (over.as_bytes(), "RunTooLong { max: 70 }"),
        ] {
            assert_eq!(refused(bytes).as_deref(), Some(refusal), "{bytes:02x?}");
        }
    }

    /// Every construction of a value under a rule refuses what the rule does,
    /// a borrowed one before it is copied.
    #[test]
    fn every_construction_checks_the_rule() {
        for refused in ["", ".", "a\n"] {
            assert!(Name::new(refused).is_err(), "{refused:?}");
            assert!(Name::check(refused).is_err(), "{refused:?}");
            assert!(refused.parse::<Name>().is_err(), "{refused:?}");
        }
        let name = Name::new("e\u{301}").unwrap();
        assert_eq!("e\u{301}".parse::<Name>().unwrap(), name);
        assert_ne!(Name::new("\u{e9}").unwrap(), name);
        assert_eq!(name.to_string(), "e\u{301}");
        assert_eq!(name.into_inner(), "e\u{301}");
        for refused in [&b""[..], b"a", b"/a\0"] {
            assert!(Path::new(refused.to_vec()).is_err(), "{refused:02x?}");
            assert!(Path::check(refused).is_err(), "{refused:02x?}");
            assert!(Path::try_from(refused).is_err(), "{refused:02x?}");
        }
        let path = Path::try_from(&b"/\xff"[..]).unwrap();
        assert_eq!(Path::new(b"/\xff".to_vec()).unwrap(), path);
        assert_eq!(path.into_inner().data(), b"/\xff");
    }

    /// A value of another kind is refused by its kind, whatever it holds: a
    /// text and bytes alike have one encoding.
    #[test]
    fn any_other_value_is_the_wrong_type() {
        for other in [CBOR::from("/text"), CBOR::from(1u8), CBOR::null()] {
            let wire = other.to_cbor_data();
            assert!(matches!(
                <Verbatim>::try_from(other.clone()),
                Err(Error::WrongType)
            ));
            assert!(matches!(Path::try_from(other), Err(Error::WrongType)));
            assert!(matches!(
                decode_typed::<Verbatim, _>(&wire, &mut Limits::unlimited()).map(|_| ()),
                Err(DecodeError::Invalid(Error::WrongType))
            ));
            assert!(matches!(
                decode_typed::<Path, _>(&wire, &mut Limits::unlimited()).map(|_| ()),
                Err(DecodeError::Invalid(Error::WrongType))
            ));
        }
    }

    /// A CBOR text's refusal names its place in the whole text too, past its
    /// first window.
    #[test]
    fn a_cbor_texts_refusal_names_its_place_in_the_whole_text() {
        let mut wire = vec![0x78, 67];
        wire.extend_from_slice(&[b'x'; 66]);
        wire.push(0xff);
        let refused = decode(&wire, 0, &mut Limits::unlimited()).map(|_| ());
        assert!(
            matches!(
                refused,
                Err(DecodeError::Invalid(Error::InvalidUtf8 {
                    valid_up_to: 66,
                    error_len: Some(1)
                }))
            ),
            "{refused:?}"
        );
    }

    /// A refusal's text names the place and shows nothing of the bytes.
    #[test]
    fn a_refusal_shows_no_byte_of_the_text() {
        let refused = <Verbatim>::try_from(CBOR::to_byte_string(b"secret\xff")).unwrap_err();
        let shown = format!("{refused} {refused:?}");
        assert!(shown.contains('6'), "{shown}");
        assert!(
            !shown.contains("secret") && !shown.contains("255"),
            "{shown}"
        );
    }

    /// The projection's check admits one value per window and each byte once,
    /// the first refusal keeping it where it was.
    #[test]
    fn inspection_admits_each_byte_once() {
        let wire = CBOR::from(Verbatim::from("x".repeat(130))).to_cbor_data();
        let document = decode(&wire, 0, &mut Limits::unlimited()).unwrap();
        let mut a = Limits::unlimited();
        project::<Verbatim, _>(document.root(), &mut a).unwrap();
        // Three windows, then the check's end and its emptied stack's
        // release, one value each.
        assert_eq!(a.used(), WriteWork::new(5, 130));
    }
}
