//! Text under a rule its type declares ([`ValueRule`]). [`RuledText`] is dCBOR
//! text, so in NFC; a [`crate::Verbatim`] value keeps any normalization, or
//! bytes that are no text, under the same rules.
//!
//! A rule is data, never code ([`crate::Rule`]): this crate's one checked-text
//! engine checks a text against it, symbolically here ([`RuledText::new`]) and
//! in bounded decoding window by admitted window
//! (`bounded/decode/construction/in_place/checked.rs`). No code of the rule's
//! author runs inside a decoding step, so a rule can neither allocate, unwind
//! nor misstate the cost of its check, and implementing one is safe. A
//! malformed rule fails to compile where its text type is first used (E0080).
//!
//! A rule whose every symbol lies below U+0080 is an ASCII rule: every text
//! it accepts is proven NFC by the quick check (UAX #15, section 9), so its
//! text decodes under [`crate::bounded::decode::TextPolicy::QuickOnly`] and
//! its symbolic construction checks no normalization. Any other rule
//! decodes under strict normalization.

import_stdlib!();

use core::marker::PhantomData;

use unicode_normalization::is_nfc;

use crate::bounded::decode::construction::in_place::text::Content;
use crate::rule::Declared;
use crate::{Error, Result, Rule, State, Step};

/// The rule of a [`RuledText`], over its code points ([`Step::chars`]), or of a
/// [`crate::Verbatim`] value, over its code points or its bytes
/// ([`Step::bytes`]) as its buffer holds text or bytes.
///
/// A text of any code points in some ranges is one state, which every
/// permitted code point leads back to:
///
/// ```
/// use dcbor::prelude::*;
/// use dcbor::{Rule, RuledText, State, Step, ValueRule};
///
/// /// Lowercase letters, digits and hyphens, one to 63 bytes.
/// struct Identifier;
/// impl ValueRule for Identifier {
///     const RULE: Rule = Rule::new(&[State::ending(&[
///         Step::chars('-', '-', 0),
///         Step::chars('0', '9', 0),
///         Step::chars('a', 'z', 0),
///     ])])
///     .length(1, 63);
/// }
///
/// # fn main() -> dcbor::Result<()> {
/// let name = RuledText::<Identifier>::new("kappa-v2")?;
/// assert_eq!(RuledText::<Identifier>::try_from(CBOR::from(name.clone()))?, name);
/// assert!(matches!(
///     RuledText::<Identifier>::new("Kappa"),
///     Err(dcbor::Error::OutsideRule(0x4B))
/// ));
/// assert!(matches!(
///     RuledText::<Identifier>::new(""),
///     Err(dcbor::Error::RuleLength { length: 0, min: 1, max: 63 })
/// ));
/// # Ok(())
/// # }
/// ```
///
/// What a text begins with, ends with, or may not be as a whole is more
/// states. Here `.` and `..` are states no text ends in:
///
/// ```
/// use dcbor::{Rule, RuledText, State, Step, ValueRule};
/// struct Segment;
/// impl ValueRule for Segment {
///     const RULE: Rule = Rule::new(&[
///         State::open(&[Step::chars('.', '.', 1), Step::chars('a', 'z', 3)]),
///         State::open(&[Step::chars('.', '.', 2), Step::chars('a', 'z', 3)]),
///         State::open(&[Step::chars('.', '.', 3), Step::chars('a', 'z', 3)]),
///         State::ending(&[Step::chars('.', '.', 3), Step::chars('a', 'z', 3)]),
///     ]);
/// }
/// assert!(RuledText::<Segment>::new("a.b").is_ok());
/// assert!(RuledText::<Segment>::new("...").is_ok());
/// assert!(matches!(
///     RuledText::<Segment>::new(".."),
///     Err(dcbor::Error::Unfinished)
/// ));
/// ```
///
/// A run is counted beside the states, never spelled out in them:
///
/// ```
/// use dcbor::{Rule, RuledText, State, Step, ValueRule};
/// /// Labels of one to three letters joined by dots.
/// struct Labels;
/// impl ValueRule for Labels {
///     const RULE: Rule = Rule::new(&[
///         State::open(&[Step::chars('a', 'z', 1)]),
///         State::ending(&[Step::chars('.', '.', 0), Step::chars('a', 'z', 1)]),
///     ])
///     .run(&[Step::chars('.', '.', 0)], 3);
/// }
/// assert!(RuledText::<Labels>::new("abc.d").is_ok());
/// assert!(matches!(
///     RuledText::<Labels>::new("a.bcde"),
///     Err(dcbor::Error::RunTooLong { max: 3 })
/// ));
/// ```
///
/// A malformed rule does not compile. One with no state:
///
/// ```compile_fail,E0080
/// use dcbor::{Rule, RuledText, ValueRule};
/// struct Nothing;
/// impl ValueRule for Nothing {
///     const RULE: Rule = Rule::new(&[]);
/// }
/// let _ = RuledText::<Nothing>::new("");
/// ```
///
/// One whose ranges are out of order:
///
/// ```compile_fail,E0080
/// use dcbor::{Rule, RuledText, State, Step, ValueRule};
/// struct Unordered;
/// impl ValueRule for Unordered {
///     const RULE: Rule = Rule::new(&[State::ending(&[
///         Step::chars('a', 'z', 0),
///         Step::chars('0', '9', 0),
///     ])]);
/// }
/// let _ = RuledText::<Unordered>::new("a");
/// ```
///
/// One whose ranges touch and lead to one state, which one range would say:
///
/// ```compile_fail,E0080
/// use dcbor::{Rule, RuledText, State, Step, ValueRule};
/// struct Touching;
/// impl ValueRule for Touching {
///     const RULE: Rule = Rule::new(&[State::ending(&[
///         Step::chars('a', 'm', 0),
///         Step::chars('n', 'z', 0),
///     ])]);
/// }
/// let _ = RuledText::<Touching>::new("a");
/// ```
///
/// One whose step leads to no state:
///
/// ```compile_fail,E0080
/// use dcbor::{Rule, RuledText, State, Step, ValueRule};
/// struct Astray;
/// impl ValueRule for Astray {
///     const RULE: Rule = Rule::new(&[State::ending(&[Step::chars('a', 'z', 1)])]);
/// }
/// let _ = RuledText::<Astray>::new("a");
/// ```
///
/// One with a state from which no text can end:
///
/// ```compile_fail,E0080
/// use dcbor::{Rule, RuledText, State, Step, ValueRule};
/// struct Endless;
/// impl ValueRule for Endless {
///     const RULE: Rule = Rule::new(&[State::open(&[Step::chars('a', 'z', 0)])]);
/// }
/// let _ = RuledText::<Endless>::new("a");
/// ```
///
/// One whose least length exceeds its greatest:
///
/// ```compile_fail,E0080
/// use dcbor::{Rule, RuledText, State, Step, ValueRule};
/// struct Inverted;
/// impl ValueRule for Inverted {
///     const RULE: Rule =
///         Rule::new(&[State::ending(&[Step::chars('a', 'z', 0)])]).length(2, 1);
/// }
/// let _ = RuledText::<Inverted>::new("ab");
/// ```
pub trait ValueRule: 'static {
    /// What the value's symbols may be.
    const RULE: Rule;
}

/// The rule every text satisfies: any code points, any length.
#[derive(Clone, Copy, Debug)]
pub struct AnyText;

impl ValueRule for AnyText {
    const RULE: Rule = Rule::new(&[State::ending(&[Step::chars('\0', char::MAX, 0)])]);
}

/// The rule every byte string satisfies: any bytes, any length.
#[derive(Clone, Copy, Debug)]
pub struct AnyBytes;

impl ValueRule for AnyBytes {
    const RULE: Rule = Rule::new(&[State::ending(&[Step::bytes(0, u8::MAX, 0)])]);
}

/// Whether `point` lies in one of `table`'s ascending, disjoint inclusive
/// ranges: the lookup of the stabilized-text assigned table.
pub(crate) fn in_ranges<T: Copy + Ord>(table: &[(T, T)], point: T) -> bool {
    table
        .binary_search_by(|&(start, end)| {
            if end < point {
                cmp::Ordering::Less
            } else if start > point {
                cmp::Ordering::Greater
            } else {
                cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// Text under the rule `R` ([`ValueRule`]): dCBOR text, in NFC, that `R`
/// admits.
///
/// Its bounded decoding (`InPlace`) builds the text as a `String` is built,
/// in place, after checking the decoded text's length, then every code
/// point of it in windows of at most a quantum, each admitted before it is
/// inspected; its wire profile is quick-only for an ASCII rule and strict
/// normalization otherwise.
///
/// Transparent over its `String`: the bounded decoding builds the text at
/// the value's own place.
#[repr(transparent)]
pub struct RuledText<R: ValueRule>(String, PhantomData<fn() -> R>);

impl<R: ValueRule> RuledText<R> {
    /// Whether `R` is an ASCII rule ([`crate::ruled_text`]).
    pub(crate) const ASCII: bool = R::RULE.below(0x80);

    /// `text`, refused as [`Self::check`] refuses it.
    pub fn new(text: impl Into<String>) -> Result<Self> {
        let text = text.into();
        Self::check(&text)?;
        Ok(Self(text, PhantomData))
    }

    /// Whether `text`, borrowed, is a text of `R`, refused unless in NFC
    /// ([`Error::NonCanonicalString`], checked for a rule that is not ASCII,
    /// whose texts are all NFC), then unless of a length `R` admits
    /// ([`Error::RuleLength`]), then at its first code point `R` does not
    /// take ([`Error::OutsideRule`], [`Error::RunTooLong`]), then when `R`
    /// lets no text end there ([`Error::Unfinished`]): the order bounded
    /// decoding refuses in. A borrowed text is checked here before it is
    /// copied (`FromStr`).
    pub fn check(text: &str) -> Result<()> {
        if !Self::ASCII && !is_nfc(text) {
            return Err(Error::NonCanonicalString);
        }
        const { &Declared::<R, str>::RULE }.admits(
            <str as Content>::GREATEST,
            text.len(),
            <str as Content>::symbols(text),
        )
    }
}

crate::checked_text::checked_text!([R: ValueRule] RuledText<R>);

impl<R: ValueRule> Clone for RuledText<R> {
    fn clone(&self) -> Self {
        Self(self.0.clone(), PhantomData)
    }
}

/// The text's copy, which the rule already admitted.
impl<R: ValueRule> crate::TryClone for RuledText<R> {
    fn try_clone(&self) -> core::result::Result<Self, crate::TryReserveError> {
        Ok(Self(self.0.try_clone()?, PhantomData))
    }
}

impl<R: ValueRule> fmt::Debug for RuledText<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("RuledText").field(&self.0).finish()
    }
}

impl<R: ValueRule> fmt::Display for RuledText<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A borrowed text, checked ([`RuledText::check`]) before it is copied.
impl<R: ValueRule> core::str::FromStr for RuledText<R> {
    type Err = Error;

    fn from_str(text: &str) -> Result<Self> {
        Self::check(text)?;
        Ok(Self(String::from(text), PhantomData))
    }
}

impl<R: ValueRule> AsRef<str> for RuledText<R> {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

/// Its equality, order and hash are its text's, so a collection finds it by a
/// `str`.
impl<R: ValueRule> core::borrow::Borrow<str> for RuledText<R> {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl<R: ValueRule> PartialEq for RuledText<R> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<R: ValueRule> Eq for RuledText<R> {}

impl<R: ValueRule> PartialOrd for RuledText<R> {
    fn partial_cmp(&self, other: &Self) -> Option<cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<R: ValueRule> Ord for RuledText<R> {
    fn cmp(&self, other: &Self) -> cmp::Ordering {
        self.0.cmp(&other.0)
    }
}

impl<R: ValueRule> hash::Hash for RuledText<R> {
    fn hash<H: hash::Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CBOR;

    /// Lowercase letters, digits and hyphens, one to four bytes: ASCII, its
    /// ranges separated by gaps.
    struct Identifier;
    impl ValueRule for Identifier {
        const RULE: Rule = Rule::new(&[State::ending(&[
            Step::chars('-', '-', 0),
            Step::chars('0', '9', 0),
            Step::chars('a', 'z', 0),
        ])])
        .length(1, 4);
    }

    /// Latin-1 letters from U+00C0, any length: a rule that is not ASCII.
    struct Accented;
    impl ValueRule for Accented {
        const RULE: Rule = Rule::new(&[State::ending(&[Step::chars('\u{C0}', '\u{FF}', 0)])]);
    }

    #[test]
    fn the_first_scalar_can_have_a_disjoint_non_ascii_alphabet() {
        struct Accent;
        impl ValueRule for Accent {
            const RULE: Rule = Rule::new(&[
                State::ending(&[Step::chars('é', 'é', 1)]),
                State::ending(&[Step::chars('a', 'z', 1)]),
            ]);
        }
        const { assert!(!RuledText::<Accent>::ASCII) };
        for (text, accepted) in [
            ("", true),
            ("é", true),
            ("éabc", true),
            ("a", false),
            ("éé", false),
        ] {
            assert_eq!(RuledText::<Accent>::check(text).is_ok(), accepted);
            assert_eq!(
                RuledText::<Accent>::try_from(CBOR::from(text)).is_ok(),
                accepted
            );
        }
        assert!(matches!(
            RuledText::<Accent>::check("e\u{301}"),
            Err(Error::NonCanonicalString)
        ));
    }

    /// Construction refuses in the order bounded decoding does: length, then
    /// the first code point outside the rule; a rule that is not ASCII
    /// refuses text not in NFC first. Each length edge is decided exactly.
    #[test]
    fn construction_refuses_length_then_code_points() {
        const {
            assert!(RuledText::<Identifier>::ASCII);
            assert!(!RuledText::<Accented>::ASCII);
        }
        assert!(RuledText::<Identifier>::new("a").is_ok());
        assert!(RuledText::<Identifier>::new("a-09").is_ok());
        assert!(matches!(
            RuledText::<Identifier>::new(""),
            Err(Error::RuleLength {
                length: 0,
                min: 1,
                max: 4
            })
        ));
        assert!(matches!(
            RuledText::<Identifier>::new("abcde"),
            Err(Error::RuleLength { length: 5, .. })
        ));
        assert!(
            matches!(
                RuledText::<Identifier>::new("ABCDE"),
                Err(Error::RuleLength { length: 5, .. })
            ),
            "the length is refused before any code point"
        );
        assert!(matches!(
            RuledText::<Identifier>::new("aB"),
            Err(Error::OutsideRule(0x42))
        ));
        assert_eq!(
            "a-9".parse::<RuledText<Identifier>>().ok(),
            RuledText::<Identifier>::new("a-9").ok(),
            "a borrowed text parses as its owned construction"
        );
        assert!(matches!(
            "".parse::<RuledText<Identifier>>(),
            Err(Error::RuleLength { length: 0, .. })
        ));
        assert!(matches!(
            RuledText::<Identifier>::check("aB"),
            Err(Error::OutsideRule(0x42))
        ));
        assert!(RuledText::<Accented>::new("\u{E9}").is_ok());
        assert!(matches!(
            RuledText::<Accented>::new("e\u{301}"),
            Err(Error::NonCanonicalString)
        ));
        assert!(matches!(
            RuledText::<Accented>::new("\u{E9}e"),
            Err(Error::OutsideRule(0x65))
        ));
    }

    /// A rule whose first state no text ends in refuses the empty text by
    /// its length, without stating a least length: it has no window to
    /// refuse it in.
    #[test]
    fn an_unstated_least_length_follows_from_the_first_state() {
        struct One;
        impl ValueRule for One {
            const RULE: Rule =
                Rule::new(&[State::open(&[Step::chars('a', 'a', 1)]), State::ending(&[])]);
        }
        assert!(RuledText::<One>::new("a").is_ok());
        assert!(matches!(
            RuledText::<One>::new(""),
            Err(Error::RuleLength {
                length: 0,
                min: 1,
                ..
            })
        ));
    }

    /// The rule of any text looks up no code point and refuses nothing.
    #[test]
    fn any_text_is_refused_nothing() {
        const {
            assert!(AnyText::RULE.any(char::MAX as u32));
            assert!(!Accented::RULE.any(char::MAX as u32));
        }
        for text in ["", "\u{0}", "e\u{301}", "\u{10FFFF}"] {
            assert!(<crate::Verbatim>::check(text).is_ok());
        }
    }

    /// The symbolic decoder refuses what construction refuses, and any value
    /// that is no text; it accepts what construction accepts.
    #[test]
    fn the_symbolic_decoder_refuses_what_the_rule_refuses() {
        assert!(matches!(
            RuledText::<Identifier>::try_from(CBOR::from("aB")),
            Err(Error::OutsideRule(0x42))
        ));
        assert!(matches!(
            RuledText::<Identifier>::try_from(CBOR::from("")),
            Err(Error::RuleLength { length: 0, .. })
        ));
        assert!(matches!(
            RuledText::<Identifier>::try_from(CBOR::from(1u8)),
            Err(Error::WrongType)
        ));
        let decoded = RuledText::<Identifier>::try_from(CBOR::from("id-7")).unwrap();
        assert_eq!(decoded.as_str(), "id-7");
        assert_eq!(CBOR::from(decoded), CBOR::from("id-7"));
    }
}
