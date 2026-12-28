//! Text of ASCII characters alone: the ruled text ([`crate::RuledText`]) whose
//! every code point is below U+0080.

use crate::{Rule, RuledText, State, Step, ValueRule};

/// The rule of an [`AsciiText`]: U+0000 to U+007F, any length.
#[derive(Clone, Copy, Debug)]
pub struct Ascii;

impl ValueRule for Ascii {
    const RULE: Rule = Rule::new(&[State::ending(&[Step::chars('\0', '\u{7F}', 0)])]);
}

/// Text holding only ASCII characters (U+0000 to U+007F): identifiers,
/// tokens and other machine-read strings, whose canonical form no Unicode
/// version can change and whose decoding needs no normalization.
///
/// ```
/// use dcbor::prelude::*;
/// use dcbor::AsciiText;
///
/// # fn main() -> dcbor::Result<()> {
/// let text = AsciiText::new("kappa-registry")?;
/// let cbor = CBOR::from(text.clone());
/// assert_eq!(AsciiText::try_from(cbor)?, text);
/// // U+00E9 is NFC dCBOR text, but not ASCII.
/// assert!(matches!(
///     AsciiText::new("caf\u{e9}"),
///     Err(dcbor::Error::OutsideRule(0xE9))
/// ));
/// assert!(String::try_from(CBOR::from("caf\u{e9}")).is_ok());
/// # Ok(())
/// # }
/// ```
pub type AsciiText = RuledText<Ascii>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;

    /// The ASCII range's edges: U+0000 and U+007F are accepted, U+0080 is
    /// refused and named, as the first non-ASCII code point of a longer
    /// text is.
    #[test]
    fn the_ascii_range_is_exactly_below_u_0080() {
        const { assert!(AsciiText::ASCII) };
        for accepted in ["\u{0}", "\u{7F}", ""] {
            assert!(AsciiText::new(accepted).is_ok());
        }
        assert!(
            matches!(AsciiText::new("\u{80}"), Err(Error::OutsideRule(0x80))),
            "U+0080 was accepted as ASCII"
        );
        assert!(matches!(
            AsciiText::new("ab\u{E9}\u{1F600}"),
            Err(Error::OutsideRule(0xE9))
        ));
    }
}
