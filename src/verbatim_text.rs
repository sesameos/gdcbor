//! Text whose exact characters are data: UTF-8 in any normalization, carried
//! as a CBOR byte string.
//!
//! A dCBOR text string is in NFC (draft-mcnally-deterministic-cbor,
//! "Strings"), so an encoder must change, or refuse, a text that is not: a
//! file name whose accent is a combining mark names another file once
//! composed, and a signed or searched text no longer matches its bytes. A byte
//! string's one rule is a definite length, so it carries the text unchanged,
//! and one text still has one encoding. What the byte string no longer says,
//! that it holds text, the type does: its decoders refuse bytes that are not
//! UTF-8.

import_stdlib!();

use crate::{ByteString, CBOR, CBORCase, Error, Result};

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
/// // As a CBOR text it would be composed, another text.
/// let composed = String::try_from(CBOR::from(name.as_str()))?;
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
/// Transparent over its buffer: the bounded decoding builds the text at the
/// value's own place.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct VerbatimText<B = String>(B);

impl<B: AsRef<str>> VerbatimText<B> {
    /// The text.
    pub fn as_str(&self) -> &str {
        self.0.as_ref()
    }
}

impl<B> VerbatimText<B> {
    /// The text `buffer` holds, moved and never copied. Every text is one.
    pub const fn from_inner(buffer: B) -> Self {
        Self(buffer)
    }

    /// The buffer, taken: the text's own storage, not a copy.
    pub fn into_inner(self) -> B {
        self.0
    }
}

impl<B: AsRef<str>> AsRef<str> for VerbatimText<B> {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

/// `text`, moved and never copied.
impl From<String> for VerbatimText {
    fn from(text: String) -> Self {
        Self(text)
    }
}

impl From<&str> for VerbatimText {
    fn from(text: &str) -> Self {
        Self(String::from(text))
    }
}

impl fmt::Display for VerbatimText {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// The byte string of its UTF-8, its bytes never copied.
impl From<VerbatimText> for CBOR {
    fn from(text: VerbatimText) -> Self {
        ByteString::from(text.0.into_bytes()).into()
    }
}

/// A CBOR byte string of UTF-8, refused as [`Error::InvalidUtf8`] otherwise;
/// any other value, a CBOR text included, is [`Error::WrongType`], so a text
/// has one encoding.
impl TryFrom<CBOR> for VerbatimText {
    type Error = Error;

    fn try_from(cbor: CBOR) -> Result<Self> {
        match cbor.into_case() {
            CBORCase::ByteString(bytes) => String::from_utf8(bytes.into())
                .map(Self)
                .map_err(|error| error.utf8_error().into()),
            _ => Err(Error::WrongType),
        }
    }
}

/// Bounded encoding: the byte string of its UTF-8.
impl<B: AsRef<str>> crate::bounded::encoding::Schema for VerbatimText<B> {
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
