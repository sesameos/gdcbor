//! Text under a rule its type declares: dCBOR text, so in NFC, whose every
//! code point lies in the rule's permitted ranges and whose length in bytes
//! lies within the rule's bounds ([`TextRule`], [`RuledText`]).
//!
//! A rule is data, never code: its ranges and bounds are constants, and this
//! crate's one checked-text engine checks a text against them, symbolically
//! here ([`RuledText::new`]) and in bounded decoding window by admitted
//! window (`bounded/decode/construction/in_place/checked.rs`). No code of the
//! rule's author runs inside a decoding step, so a rule can neither
//! allocate, unwind nor misstate the cost of its check, and implementing one
//! is safe. A rule whose ranges are malformed, or whose bounds are
//! inverted, fails to compile where its text type is first used (E0080).
//!
//! A rule whose every range lies below U+0080 is an ASCII rule: every text
//! it accepts is proven NFC by the quick check (UAX #15, section 9), so its
//! text decodes under [`crate::bounded::decode::TextPolicy::QuickOnly`] and
//! its symbolic construction checks no normalization. Any other rule
//! decodes under strict normalization.

import_stdlib!();

use core::marker::PhantomData;

use unicode_normalization::is_nfc;

use crate::{Error, Result};

/// The rule of a [`RuledText`]: the code points its text may hold and the
/// lengths, in bytes, it may have.
///
/// `FIRST` and `PERMITTED` list inclusive ranges in ascending order, disjoint and not
/// adjacent (one range for every run of permitted code points, so a rule
/// has one form), and at least one. `MIN_BYTES` is at most `MAX_BYTES`.
/// Each is checked at compile time where the rule's text type is first used.
///
/// ```
/// use dcbor::prelude::*;
/// use dcbor::{RuledText, TextRule};
///
/// /// Lowercase letters, digits and hyphens, one to 63 bytes.
/// struct Identifier;
/// impl TextRule for Identifier {
///     const PERMITTED: &'static [(char, char)] = &[('-', '-'), ('0', '9'), ('a', 'z')];
///     const MIN_BYTES: usize = 1;
///     const MAX_BYTES: usize = 63;
/// }
///
/// # fn main() -> dcbor::Result<()> {
/// let name = RuledText::<Identifier>::new("kappa-v2")?;
/// assert_eq!(RuledText::<Identifier>::try_from(CBOR::from(name.clone()))?, name);
/// assert!(matches!(
///     RuledText::<Identifier>::new("Kappa"),
///     Err(dcbor::Error::TextOutsideRule(0x4B))
/// ));
/// assert!(matches!(
///     RuledText::<Identifier>::new(""),
///     Err(dcbor::Error::TextLength { length: 0, min: 1, max: 63 })
/// ));
/// # Ok(())
/// # }
/// ```
///
/// A rule permitting nothing does not compile:
///
/// ```compile_fail,E0080
/// use dcbor::{RuledText, TextRule};
/// struct Nothing;
/// impl TextRule for Nothing {
///     const PERMITTED: &'static [(char, char)] = &[];
/// }
/// let _ = RuledText::<Nothing>::new("");
/// ```
///
/// Nor does one whose ranges are out of order:
///
/// ```compile_fail,E0080
/// use dcbor::{RuledText, TextRule};
/// struct Unordered;
/// impl TextRule for Unordered {
///     const PERMITTED: &'static [(char, char)] = &[('a', 'z'), ('0', '9')];
/// }
/// let _ = RuledText::<Unordered>::new("a");
/// ```
///
/// Nor one whose ranges touch, which one range would state:
///
/// ```compile_fail,E0080
/// use dcbor::{RuledText, TextRule};
/// struct Touching;
/// impl TextRule for Touching {
///     const PERMITTED: &'static [(char, char)] = &[('a', 'm'), ('n', 'z')];
/// }
/// let _ = RuledText::<Touching>::new("a");
/// ```
///
/// Nor one whose least length exceeds its greatest:
///
/// ```compile_fail,E0080
/// use dcbor::{RuledText, TextRule};
/// struct Inverted;
/// impl TextRule for Inverted {
///     const PERMITTED: &'static [(char, char)] = &[('a', 'z')];
///     const MIN_BYTES: usize = 2;
///     const MAX_BYTES: usize = 1;
/// }
/// let _ = RuledText::<Inverted>::new("ab");
/// ```
/// An invalid first-scalar set fails independently of the continuation set.
///
/// ```compile_fail,E0080
/// use dcbor::{RuledText, TextRule};
/// struct EmptyFirst;
/// impl TextRule for EmptyFirst {
///     const FIRST: &'static [(char, char)] = &[];
///     const PERMITTED: &'static [(char, char)] = &[('a', 'z')];
/// }
/// let _ = RuledText::<EmptyFirst>::new("a");
/// ```
pub trait TextRule: 'static {
    /// The initial scalar of a nonempty text. Later windows never restart this rule.
    const FIRST: &'static [(char, char)] = Self::PERMITTED;
    /// The permitted code points, as ascending, disjoint, non-adjacent
    /// inclusive ranges.
    const PERMITTED: &'static [(char, char)];
    /// The least length of a text, in bytes.
    const MIN_BYTES: usize = 0;
    /// The greatest length of a text, in bytes.
    const MAX_BYTES: usize = usize::MAX;
}

/// Whether `point` lies in one of `table`'s ascending, disjoint inclusive
/// ranges: the one range lookup, over a rule's permitted code points and
/// over the stabilized-text assigned table alike.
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

/// `start` is the window's absolute byte offset within the text.
pub(crate) fn first_outside<R: TextRule>(text: &str, start: usize) -> Option<char> {
    let () = RuledText::<R>::WELL_FORMED;
    let mut scalars = text.chars();
    if start == 0
        && let Some(first) = scalars.next()
        && !in_ranges(R::FIRST, first)
    {
        return Some(first);
    }
    scalars.find(|&c| !in_ranges(R::PERMITTED, c))
}

/// The refusal of a text of `length` bytes under `R`, if `R` does not admit
/// that length: constant work, allocating nothing.
pub(crate) fn length_refused<R: TextRule>(length: usize) -> Option<Error> {
    (length < R::MIN_BYTES || length > R::MAX_BYTES).then_some(Error::TextLength {
        length,
        min: R::MIN_BYTES,
        max: R::MAX_BYTES,
    })
}

/// Whether `permitted` and the bounds form a rule: at least one range, each
/// ascending, after the one before it with a gap, and the bounds in order.
const fn well_formed(permitted: &[(char, char)], min: usize, max: usize) -> bool {
    if permitted.is_empty() || min > max {
        return false;
    }
    let mut at = 0;
    while at < permitted.len() {
        let (start, end) = permitted[at];
        if start as u32 > end as u32 {
            return false;
        }
        if at > 0 && permitted[at - 1].1 as u32 + 1 >= start as u32 {
            return false;
        }
        at += 1;
    }
    true
}

/// Whether every code point `permitted` holds is ASCII: its last range,
/// the greatest, ends below U+0080.
const fn ascii(permitted: &[(char, char)]) -> bool {
    match permitted.last() {
        Some(&(_, end)) => (end as u32) < 0x80,
        None => true,
    }
}

/// Text under the rule `R` ([`TextRule`]): dCBOR text, in NFC, of a length
/// within `R`'s bounds, every code point within `R`'s ranges.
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
pub struct RuledText<R: TextRule>(String, PhantomData<fn() -> R>);

impl<R: TextRule> RuledText<R> {
    /// `R` forms a rule: evaluated where the type is first used, a malformed
    /// rule fails to compile (E0080).
    pub(crate) const WELL_FORMED: () = assert!(
        well_formed(R::FIRST, R::MIN_BYTES, R::MAX_BYTES)
            && well_formed(R::PERMITTED, R::MIN_BYTES, R::MAX_BYTES),
        "a text rule's ranges must be nonempty, ascending, disjoint and non-adjacent, \
         and its least length at most its greatest"
    );

    /// Whether `R` is an ASCII rule ([`crate::ruled_text`]).
    pub(crate) const ASCII: bool = {
        let () = Self::WELL_FORMED;
        ascii(R::FIRST) && ascii(R::PERMITTED)
    };

    /// `text`, refused as [`Self::check`] refuses it.
    pub fn new(text: impl Into<String>) -> Result<Self> {
        let text = text.into();
        Self::check(&text)?;
        Ok(Self(text, PhantomData))
    }

    /// Whether `text`, borrowed, is a text of `R`, refused unless in NFC
    /// ([`Error::NonCanonicalString`], checked for a rule that is not ASCII,
    /// whose texts are all NFC), then unless of a length `R` admits
    /// ([`Error::TextLength`]), then at its first code point `R` does not
    /// permit ([`Error::TextOutsideRule`]): the order bounded decoding
    /// refuses in. A borrowed text is checked here before it is copied
    /// (`FromStr`).
    pub fn check(text: &str) -> Result<()> {
        if !Self::ASCII && !is_nfc(text) {
            return Err(Error::NonCanonicalString);
        }
        if let Some(refusal) = length_refused::<R>(text.len()) {
            return Err(refusal);
        }
        match first_outside::<R>(text, 0) {
            Some(c) => Err(Error::TextOutsideRule(u32::from(c))),
            None => Ok(()),
        }
    }
}

crate::checked_text::checked_text!([R: TextRule] RuledText<R>);

impl<R: TextRule> Clone for RuledText<R> {
    fn clone(&self) -> Self {
        Self(self.0.clone(), PhantomData)
    }
}

impl<R: TextRule> fmt::Debug for RuledText<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("RuledText").field(&self.0).finish()
    }
}

impl<R: TextRule> fmt::Display for RuledText<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A borrowed text, checked ([`RuledText::check`]) before it is copied.
impl<R: TextRule> core::str::FromStr for RuledText<R> {
    type Err = Error;

    fn from_str(text: &str) -> Result<Self> {
        Self::check(text)?;
        Ok(Self(String::from(text), PhantomData))
    }
}

impl<R: TextRule> AsRef<str> for RuledText<R> {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl<R: TextRule> PartialEq for RuledText<R> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<R: TextRule> Eq for RuledText<R> {}

impl<R: TextRule> PartialOrd for RuledText<R> {
    fn partial_cmp(&self, other: &Self) -> Option<cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<R: TextRule> Ord for RuledText<R> {
    fn cmp(&self, other: &Self) -> cmp::Ordering {
        self.0.cmp(&other.0)
    }
}

impl<R: TextRule> hash::Hash for RuledText<R> {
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
    impl TextRule for Identifier {
        const PERMITTED: &'static [(char, char)] = &[('-', '-'), ('0', '9'), ('a', 'z')];
        const MIN_BYTES: usize = 1;
        const MAX_BYTES: usize = 4;
    }

    /// Latin-1 letters from U+00C0, any length: a rule that is not ASCII.
    struct Accented;
    impl TextRule for Accented {
        const PERMITTED: &'static [(char, char)] = &[('\u{C0}', '\u{FF}')];
    }

    /// Every range's edges are looked up exactly: its first and last code
    /// points permitted, the code points just outside it not.
    #[test]
    fn every_range_edge_is_looked_up_exactly() {
        let table = Identifier::PERMITTED;
        for (inside, outside) in [
            ('-', ','),
            ('-', '.'),
            ('0', '/'),
            ('9', ':'),
            ('a', '`'),
            ('z', '{'),
        ] {
            assert!(in_ranges(table, inside), "{inside:?}");
            assert!(!in_ranges(table, outside), "{outside:?}");
        }
        assert_eq!(first_outside::<Identifier>("ab-0", 0), None);
        assert_eq!(first_outside::<Identifier>("ab_c", 0), Some('_'));
    }

    #[test]
    fn the_first_scalar_can_have_a_disjoint_non_ascii_alphabet() {
        struct Accent;
        impl TextRule for Accent {
            const FIRST: &'static [(char, char)] = &[('é', 'é')];
            const PERMITTED: &'static [(char, char)] = &[('a', 'z')];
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

    /// Malformed rules are not rules: none permitted, a descending range,
    /// overlapping, touching or unordered ranges, inverted bounds. Separated
    /// ascending ranges are.
    #[test]
    fn only_well_formed_rules_are_rules() {
        assert!(well_formed(&[('a', 'z')], 0, usize::MAX));
        assert!(well_formed(&[('-', '-'), ('0', '9'), ('a', 'z')], 1, 1));
        assert!(!well_formed(&[], 0, 0));
        assert!(!well_formed(&[('z', 'a')], 0, 0));
        assert!(!well_formed(&[('a', 'm'), ('k', 'z')], 0, 0));
        assert!(!well_formed(&[('a', 'm'), ('n', 'z')], 0, 0));
        assert!(!well_formed(&[('n', 'z'), ('a', 'k')], 0, 0));
        assert!(!well_formed(&[('a', 'z')], 2, 1));
        assert!(ascii(Identifier::PERMITTED));
        assert!(!ascii(Accented::PERMITTED));
        const {
            assert!(RuledText::<Identifier>::ASCII);
            assert!(!RuledText::<Accented>::ASCII);
        }
    }

    /// Construction refuses in the order bounded decoding does: length, then
    /// the first code point outside the rule; a rule that is not ASCII
    /// refuses text not in NFC first. Each length edge is decided exactly.
    #[test]
    fn construction_refuses_length_then_code_points() {
        assert!(RuledText::<Identifier>::new("a").is_ok());
        assert!(RuledText::<Identifier>::new("a-09").is_ok());
        assert!(matches!(
            RuledText::<Identifier>::new(""),
            Err(Error::TextLength {
                length: 0,
                min: 1,
                max: 4
            })
        ));
        assert!(matches!(
            RuledText::<Identifier>::new("abcde"),
            Err(Error::TextLength { length: 5, .. })
        ));
        assert!(
            matches!(
                RuledText::<Identifier>::new("ABCDE"),
                Err(Error::TextLength { length: 5, .. })
            ),
            "the length is refused before any code point"
        );
        assert!(matches!(
            RuledText::<Identifier>::new("aB"),
            Err(Error::TextOutsideRule(0x42))
        ));
        assert_eq!(
            "a-9".parse::<RuledText<Identifier>>().ok(),
            RuledText::<Identifier>::new("a-9").ok(),
            "a borrowed text parses as its owned construction"
        );
        assert!(matches!(
            "".parse::<RuledText<Identifier>>(),
            Err(Error::TextLength { length: 0, .. })
        ));
        assert!(matches!(
            RuledText::<Identifier>::check("aB"),
            Err(Error::TextOutsideRule(0x42))
        ));
        assert!(RuledText::<Accented>::new("\u{E9}").is_ok());
        assert!(matches!(
            RuledText::<Accented>::new("e\u{301}"),
            Err(Error::NonCanonicalString)
        ));
        assert!(matches!(
            RuledText::<Accented>::new("\u{E9}e"),
            Err(Error::TextOutsideRule(0x65))
        ));
    }

    /// The symbolic decoder refuses what construction refuses, and any value
    /// that is no text; it accepts what construction accepts.
    #[test]
    fn the_symbolic_decoder_refuses_what_the_rule_refuses() {
        assert!(matches!(
            RuledText::<Identifier>::try_from(CBOR::from("aB")),
            Err(Error::TextOutsideRule(0x42))
        ));
        assert!(matches!(
            RuledText::<Identifier>::try_from(CBOR::from("")),
            Err(Error::TextLength { length: 0, .. })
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
