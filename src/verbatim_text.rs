//! Text whose exact characters are data: UTF-8 in any normalization, carried
//! as a CBOR byte string.
//!
//! A dCBOR text string is in NFC (draft-mcnally-deterministic-cbor,
//! "Strings"), so an encoder must change, or refuse, a text that is not: a
//! file name whose accent is a combining mark names another file once
//! composed, and a signed or searched text no longer matches its bytes. A byte
//! string's one rule is a definite length, so it carries the text unchanged,
//! and one text still has one encoding. What the byte string no longer says,
//! that it holds text, the type and its CDDL do (`bstr .abnf`, RFC 9165,
//! section 3): its decoders refuse bytes that are not UTF-8, and text its
//! rule does not admit.

import_stdlib!();

use core::marker::PhantomData;

use crate::ruled_text::{length_refused, ruled};
use crate::{AnyText, ByteString, CBOR, CBORCase, Error, Result, TextRule};

/// Text kept exactly as given, in the buffer `B`: a `String`, or
/// [`Protected<S, str>`](crate::bounded::decode::construction::in_place::Protected)
/// for a text its owner holds in storage of its own.
///
/// ```
/// use dcbor::prelude::*;
/// use dcbor::VerbatimText;
///
/// # fn main() -> dcbor::Result<()> {
/// // "é" as "e" and a combining acute accent, which is not NFC.
/// let name = VerbatimText::from("re\u{301}sume\u{301}");
/// let cbor = CBOR::from(name.clone());
/// assert_eq!(cbor.diagnostic(), "h'7265cc8173756d65cc81'");
/// assert_eq!(<VerbatimText>::try_from(cbor)?, name);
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
/// Its bounded decoding (`InPlace`) validates the byte string as UTF-8 in
/// windows of at most a quantum, each admitted before it is inspected, before
/// it reserves the buffer, so bytes that are not text are never copied into
/// it; [`crate::Error::InvalidUtf8`] says where they stop being text, and
/// nothing of what they are.
///
/// The text may be under a rule `R` ([`TextRule`]), the same declaration a
/// [`crate::RuledText`] takes: the code points it may hold, its length in
/// bytes, the whole texts it may not be. A name that must keep its spelling
/// and still be a name is one:
///
/// ```
/// use dcbor::{Error, TextRule, VerbatimText};
///
/// /// One path segment: no control character and no separator, at most 255
/// /// bytes, and neither of the names a directory gives itself and its
/// /// parent.
/// struct Segment;
/// impl TextRule for Segment {
///     const PERMITTED: &'static [(char, char)] =
///         &[(' ', '.'), ('0', '~'), ('\u{A0}', char::MAX)];
///     const MIN_BYTES: usize = 1;
///     const MAX_BYTES: usize = 255;
///     const EXCLUDED: &'static [&'static str] = &[".", ".."];
/// }
/// type Name = VerbatimText<String, Segment>;
///
/// assert_eq!(Name::new("re\u{301}sume\u{301}").unwrap().as_str().len(), 10);
/// assert!(matches!(Name::new("a/b"), Err(Error::TextOutsideRule(0x2F))));
/// assert!(matches!(Name::new(".."), Err(Error::TextExcluded)));
/// ```
///
/// Every construction of a text under a rule checks it. Only the rule every
/// text satisfies, [`AnyText`], the default, has conversions that cannot
/// fail, so a rule is never passed by:
///
/// ```compile_fail,E0599
/// use dcbor::{TextRule, VerbatimText};
/// struct Letters;
/// impl TextRule for Letters {
///     const PERMITTED: &'static [(char, char)] = &[('a', 'z')];
/// }
/// let _ = VerbatimText::<String, Letters>::from_inner(String::from("1"));
/// ```
///
/// Transparent over its buffer: the bounded decoding builds the text at the
/// value's own place.
#[repr(transparent)]
pub struct VerbatimText<B = String, R: TextRule = AnyText>(B, PhantomData<fn() -> R>);

impl<B: AsRef<str>, R: TextRule> VerbatimText<B, R> {
    /// The text.
    pub fn as_str(&self) -> &str {
        self.0.as_ref()
    }

    /// The text `buffer` holds, moved and never copied, refused as
    /// [`Self::check`] refuses it.
    pub fn new(buffer: impl Into<B>) -> Result<Self> {
        let buffer = buffer.into();
        ruled::<R>(buffer.as_ref())?;
        Ok(Self(buffer, PhantomData))
    }
}

impl<B, R: TextRule> VerbatimText<B, R> {
    /// Whether `text`, borrowed, is a text of `R`: refused unless of a length
    /// `R` admits ([`Error::TextLength`]), then at its first code point `R`
    /// does not permit ([`Error::TextOutsideRule`]), then when it is a text
    /// `R` excludes ([`Error::TextExcluded`]). Its normalization is never a
    /// reason.
    pub fn check(text: &str) -> Result<()> {
        ruled::<R>(text)
    }

    /// The buffer, taken: the text's own storage, not a copy.
    pub fn into_inner(self) -> B {
        self.0
    }
}

impl<B> VerbatimText<B> {
    /// The text `buffer` holds, moved and never copied. Every text is one.
    pub const fn from_inner(buffer: B) -> Self {
        Self(buffer, PhantomData)
    }
}

impl<B: Clone, R: TextRule> Clone for VerbatimText<B, R> {
    fn clone(&self) -> Self {
        Self(self.0.clone(), PhantomData)
    }
}

impl<B: Copy, R: TextRule> Copy for VerbatimText<B, R> {}

impl<B: fmt::Debug, R: TextRule> fmt::Debug for VerbatimText<B, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("VerbatimText").field(&self.0).finish()
    }
}

/// The buffer's default. A rule may refuse it, so only [`AnyText`]'s has one.
impl<B: Default> Default for VerbatimText<B> {
    fn default() -> Self {
        Self::from_inner(B::default())
    }
}

impl<B: PartialEq, R: TextRule> PartialEq for VerbatimText<B, R> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<B: Eq, R: TextRule> Eq for VerbatimText<B, R> {}

impl<B: PartialOrd, R: TextRule> PartialOrd for VerbatimText<B, R> {
    fn partial_cmp(&self, other: &Self) -> Option<cmp::Ordering> {
        self.0.partial_cmp(&other.0)
    }
}

impl<B: Ord, R: TextRule> Ord for VerbatimText<B, R> {
    fn cmp(&self, other: &Self) -> cmp::Ordering {
        self.0.cmp(&other.0)
    }
}

impl<B: hash::Hash, R: TextRule> hash::Hash for VerbatimText<B, R> {
    fn hash<H: hash::Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

impl<B: AsRef<str>, R: TextRule> AsRef<str> for VerbatimText<B, R> {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

/// `text`, moved and never copied.
impl From<String> for VerbatimText {
    fn from(text: String) -> Self {
        Self::from_inner(text)
    }
}

impl From<&str> for VerbatimText {
    fn from(text: &str) -> Self {
        Self::from_inner(String::from(text))
    }
}

/// A borrowed text, checked ([`VerbatimText::check`]) before it is copied.
impl<R: TextRule> core::str::FromStr for VerbatimText<String, R> {
    type Err = Error;

    fn from_str(text: &str) -> Result<Self> {
        Self::check(text)?;
        Ok(Self(String::from(text), PhantomData))
    }
}

impl<R: TextRule> fmt::Display for VerbatimText<String, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// The byte string of its UTF-8, its bytes never copied.
impl<R: TextRule> From<VerbatimText<String, R>> for CBOR {
    fn from(text: VerbatimText<String, R>) -> Self {
        ByteString::from(text.0.into_bytes()).into()
    }
}

/// A CBOR byte string of UTF-8 its rule admits: refused by its length, then
/// as [`Error::InvalidUtf8`], then as [`VerbatimText::check`] refuses it. Any
/// other value, a CBOR text included, is [`Error::WrongType`], so a text has
/// one encoding. Bounded decoding refuses exactly the same byte strings; of
/// one refused for several reasons it names the first in its first refused
/// window, where this names the first of the order above.
impl<R: TextRule> TryFrom<CBOR> for VerbatimText<String, R> {
    type Error = Error;

    fn try_from(cbor: CBOR) -> Result<Self> {
        let CBORCase::ByteString(bytes) = cbor.into_case() else {
            return Err(Error::WrongType);
        };
        if let Some(refusal) = length_refused::<R>(bytes.len()) {
            return Err(refusal);
        }
        let text = String::from_utf8(bytes.into()).map_err(|error| error.utf8_error())?;
        Self::new(text)
    }
}

/// Bounded encoding: the byte string of its UTF-8, which the value's
/// construction already proved to keep its rule.
impl<B: AsRef<str>, R: TextRule> crate::bounded::encoding::Schema for VerbatimText<B, R> {
    fn instruction(&self, index: usize) -> crate::bounded::encoding::Instruction<'_> {
        crate::bounded::encoding::byte_string(self.as_str().as_bytes(), index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bounded::decode::{DecodeError, decode_typed, project::project};
    use crate::bounded::{Limits, WriteWork, encode};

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
            let value = VerbatimText::from(text);
            let wire = wire(text);
            assert_eq!(CBOR::from(value.clone()).to_cbor_data(), wire);
            assert_eq!(
                encode(&value, &mut Limits::unlimited()).unwrap().as_ref(),
                wire
            );
            let symbolic = CBOR::try_from_data(&wire).unwrap();
            assert_eq!(<VerbatimText>::try_from(symbolic).unwrap(), value);
            let mut a = Limits::unlimited();
            let decoded = decode_typed::<VerbatimText, _>(&wire, &mut a).unwrap();
            assert_eq!(decoded.value().as_str(), text);
            drop(decoded);
            assert_eq!(a.live_bytes(), 0);
            let document =
                crate::bounded::decode::decode(&wire, 0, &mut Limits::unlimited()).unwrap();
            let viewed =
                project::<VerbatimText, _>(document.root(), &mut Limits::unlimited()).unwrap();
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
                    <VerbatimText>::try_from(CBOR::try_from_data(&wire).unwrap()).unwrap_err();
                assert_eq!(place(symbolic), whole);
                let mut a = Limits::unlimited();
                match decode_typed::<VerbatimText, _>(&wire, &mut a).map(|_| ()) {
                    Err(DecodeError::Invalid(error)) => assert_eq!(place(error), whole),
                    other => panic!("{other:?}"),
                }
                assert_eq!(a.live_bytes(), 0);
                let document =
                    crate::bounded::decode::decode(&wire, 0, &mut Limits::unlimited()).unwrap();
                match project::<VerbatimText, _>(document.root(), &mut Limits::unlimited()) {
                    Err(DecodeError::Invalid(error)) => assert_eq!(place(error), whole),
                    other => panic!("{other:?}"),
                }
            }
        }
        for other in [CBOR::from("text"), CBOR::from(1u8), CBOR::null()] {
            let wire = other.to_cbor_data();
            assert!(matches!(
                <VerbatimText>::try_from(other),
                Err(Error::WrongType)
            ));
            assert!(matches!(
                decode_typed::<VerbatimText, _>(&wire, &mut Limits::unlimited()).map(|_| ()),
                Err(DecodeError::Invalid(Error::WrongType))
            ));
        }
    }

    /// No control character and no separator, one to 70 bytes, not `.` or
    /// `..`.
    struct Segment;
    impl TextRule for Segment {
        const PERMITTED: &'static [(char, char)] = &[(' ', '.'), ('0', '~'), ('\u{a0}', char::MAX)];
        const MIN_BYTES: usize = 1;
        const MAX_BYTES: usize = 70;
        const EXCLUDED: &'static [&'static str] = &[".", ".."];
    }
    type Name = VerbatimText<String, Segment>;

    /// The one refusal of `bytes` as a [`Name`] every decoder gives, or none
    /// when every one of them accepts it, unchanged. The bounded decoder and
    /// the projection hold nothing afterwards.
    fn name_refused(bytes: &[u8]) -> Option<String> {
        let wire = CBOR::to_byte_string(bytes).to_cbor_data();
        let shown = |error: &Error| format!("{error:?}");
        let symbolic = match Name::try_from(CBOR::try_from_data(&wire).unwrap()) {
            Ok(name) => {
                assert_eq!(name.as_str().as_bytes(), bytes);
                assert_eq!(CBOR::from(name.clone()).to_cbor_data(), wire);
                assert_eq!(
                    encode(&name, &mut Limits::unlimited()).unwrap().as_ref(),
                    wire
                );
                None
            }
            Err(error) => Some(shown(&error)),
        };
        let mut a = Limits::unlimited();
        let bounded = match decode_typed::<Name, _>(&wire, &mut a) {
            Ok(decoded) => {
                assert_eq!(decoded.value().as_str().as_bytes(), bytes);
                None
            }
            Err(DecodeError::Invalid(error)) => Some(shown(&error)),
            Err(error) => panic!("{error:?}"),
        };
        assert_eq!(a.live_bytes(), 0);
        let document = crate::bounded::decode::decode(&wire, 0, &mut Limits::unlimited()).unwrap();
        let viewed = match project::<Name, _>(document.root(), &mut Limits::unlimited()) {
            Ok(text) => {
                assert_eq!(text.as_bytes(), bytes);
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
    /// point, in the first window and past it; as an excluded text; and as
    /// bytes that are not UTF-8. A text only beginning with an excluded one,
    /// or holding it, is a text of the rule.
    #[test]
    fn every_decoder_applies_the_rule_alike() {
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
            assert_eq!(name_refused(admitted.as_bytes()), None, "{admitted:?}");
        }
        let late = format!("{}/", "x".repeat(66));
        let past = "x".repeat(71);
        for (refused, refusal) in [
            ("", "TextLength { length: 0, min: 1, max: 70 }"),
            (past.as_str(), "TextLength { length: 71, min: 1, max: 70 }"),
            (".", "TextExcluded"),
            ("..", "TextExcluded"),
            ("a/b", "TextOutsideRule(47)"),
            ("\u{85}", "TextOutsideRule(133)"),
            (late.as_str(), "TextOutsideRule(47)"),
        ] {
            assert_eq!(name_refused(refused.as_bytes()).as_deref(), Some(refusal));
        }
        assert_eq!(
            name_refused(b"a\xff").as_deref(),
            Some("InvalidUtf8 { valid_up_to: 1, error_len: Some(1) }")
        );
    }

    /// Every construction of a text under a rule refuses what the rule does,
    /// a borrowed text before it is copied.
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
    }

    /// A CBOR text's refusal names its place in the whole text too, past its
    /// first window.
    #[test]
    fn a_cbor_texts_refusal_names_its_place_in_the_whole_text() {
        let mut wire = vec![0x78, 67];
        wire.extend_from_slice(&[b'x'; 66]);
        wire.push(0xff);
        let refused =
            crate::bounded::decode::decode(&wire, 0, &mut Limits::unlimited()).map(|_| ());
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
        let refused = <VerbatimText>::try_from(CBOR::to_byte_string(b"secret\xff")).unwrap_err();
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
        let wire = CBOR::from(VerbatimText::from("x".repeat(130))).to_cbor_data();
        let document = crate::bounded::decode::decode(&wire, 0, &mut Limits::unlimited()).unwrap();
        let mut a = Limits::unlimited();
        project::<VerbatimText, _>(document.root(), &mut a).unwrap();
        // Three windows, then the check's end and its emptied stack's
        // release, one value each.
        assert_eq!(a.used(), WriteWork::new(5, 130));
    }
}
