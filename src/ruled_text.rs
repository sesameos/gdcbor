//! Text under a rule its type declares ([`TextRule`]): every code point in
//! the rule's permitted ranges, the length in bytes within its bounds, and
//! no text it excludes. [`RuledText`] is dCBOR text, so in NFC; a
//! [`crate::VerbatimText`] keeps any normalization under the same rules.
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

/// The rule of a [`RuledText`] or a [`crate::VerbatimText`]: the code points
/// the text may hold, the lengths, in bytes, it may have, and the whole texts
/// it may not be.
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
///
/// A rule excludes whole texts its ranges and bounds would admit, a name
/// reserved for another meaning:
///
/// ```
/// use dcbor::{RuledText, TextRule};
/// struct Segment;
/// impl TextRule for Segment {
///     const PERMITTED: &'static [(char, char)] = &[('.', '.'), ('a', 'z')];
///     const MIN_BYTES: usize = 1;
///     const EXCLUDED: &'static [&'static str] = &[".", ".."];
/// }
/// assert!(RuledText::<Segment>::new("a.b").is_ok());
/// assert!(matches!(
///     RuledText::<Segment>::new(".."),
///     Err(dcbor::Error::TextExcluded)
/// ));
/// ```
///
/// An excluded text the rule already refuses does not compile:
///
/// ```compile_fail,E0080
/// use dcbor::{RuledText, TextRule};
/// struct Redundant;
/// impl TextRule for Redundant {
///     const PERMITTED: &'static [(char, char)] = &[('a', 'z')];
///     const EXCLUDED: &'static [&'static str] = &["."];
/// }
/// let _ = RuledText::<Redundant>::new("a");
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
    /// Whole texts the rule refuses though its ranges and bounds admit them,
    /// in strictly ascending bytewise order, each of 1 to 61 bytes: at most
    /// what one checked window always holds, so a text is compared with them
    /// within the unit that inspects it. The empty text is excluded by
    /// `MIN_BYTES`.
    const EXCLUDED: &'static [&'static str] = &[];
}

/// The rule every text satisfies: any code points, any length, nothing
/// excluded.
#[derive(Clone, Copy, Debug)]
pub struct AnyText;

impl TextRule for AnyText {
    const PERMITTED: &'static [(char, char)] = &[('\0', char::MAX)];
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

/// The refusal `R` makes of `window`, a whole number of scalars from byte
/// `start` of a text of `length` bytes, if it makes one: of its first code
/// point outside the ranges, then, when the window is the whole text, of a
/// text the rule excludes. An excluded text is at most what one window holds
/// ([`LONGEST_EXCLUDED`]), so it is always met whole.
pub(crate) fn refused<R: TextRule>(window: &str, start: usize, length: usize) -> Option<Error> {
    first_outside::<R>(window, start)
        .map(|c| Error::TextOutsideRule(u32::from(c)))
        .or_else(|| {
            (window.len() == length && R::EXCLUDED.binary_search(&window).is_ok())
                .then_some(Error::TextExcluded)
        })
}

/// `start` is the window's absolute byte offset within the text.
fn first_outside<R: TextRule>(text: &str, start: usize) -> Option<char> {
    let () = RuledText::<R>::WELL_FORMED;
    if RuledText::<R>::ANY {
        return None;
    }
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

/// The most bytes an excluded text has: what every checked window but a
/// text's last covers at least, so a text this short is one window.
const LONGEST_EXCLUDED: u64 = crate::bounded::decode::construction::in_place::checked::CHECKED;

/// Whether `excluded` lists texts the rule would otherwise admit, each once:
/// strictly ascending bytewise, each of 1 to [`LONGEST_EXCLUDED`] bytes and
/// within the bounds, its first code point in `first` and every other in
/// `permitted`.
const fn excluded_formed(
    excluded: &[&str],
    first: &[(char, char)],
    permitted: &[(char, char)],
    min: usize,
    max: usize,
) -> bool {
    let mut at = 0;
    while at < excluded.len() {
        let text = excluded[at].as_bytes();
        let length = text.len();
        if length == 0 || length as u64 > LONGEST_EXCLUDED || length < min || length > max {
            return false;
        }
        if at > 0 && !ascends(excluded[at - 1].as_bytes(), text) {
            return false;
        }
        let mut position = 0;
        while position < length {
            let (point, width) = scalar_at(text, position);
            if !holds(if position == 0 { first } else { permitted }, point) {
                return false;
            }
            position += width;
        }
        at += 1;
    }
    true
}

/// Whether `lesser` comes before `greater` bytewise, a prefix before what it
/// begins.
const fn ascends(lesser: &[u8], greater: &[u8]) -> bool {
    let mut at = 0;
    while at < lesser.len() && at < greater.len() {
        if lesser[at] != greater[at] {
            return lesser[at] < greater[at];
        }
        at += 1;
    }
    lesser.len() < greater.len()
}

/// The code point of the scalar beginning at byte `at` of `text`, which is
/// UTF-8, and its length in bytes. `str::chars` is not usable in a constant.
const fn scalar_at(text: &[u8], at: usize) -> (u32, usize) {
    let lead = text[at];
    let (mut point, width) = match lead {
        0..=0x7F => (lead as u32, 1),
        0x80..=0xDF => ((lead & 0x1F) as u32, 2),
        0xE0..=0xEF => ((lead & 0x0F) as u32, 3),
        _ => ((lead & 0x07) as u32, 4),
    };
    let mut next = 1;
    while next < width {
        point = point << 6 | (text[at + next] & 0x3F) as u32;
        next += 1;
    }
    (point, width)
}

/// Whether one of `ranges` holds `point`, in a constant.
const fn holds(ranges: &[(char, char)], point: u32) -> bool {
    let mut at = 0;
    while at < ranges.len() {
        let (start, end) = ranges[at];
        if start as u32 <= point && point <= end as u32 {
            return true;
        }
        at += 1;
    }
    false
}

/// Whether `ranges` is the one range of every code point.
const fn every(ranges: &[(char, char)]) -> bool {
    matches!(ranges, [('\0', char::MAX)])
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
    pub(crate) const WELL_FORMED: () = {
        assert!(
            well_formed(R::FIRST, R::MIN_BYTES, R::MAX_BYTES)
                && well_formed(R::PERMITTED, R::MIN_BYTES, R::MAX_BYTES),
            "a text rule's ranges must be nonempty, ascending, disjoint and non-adjacent, \
             and its least length at most its greatest"
        );
        assert!(
            excluded_formed(
                R::EXCLUDED,
                R::FIRST,
                R::PERMITTED,
                R::MIN_BYTES,
                R::MAX_BYTES
            ),
            "a text rule's excluded texts must be strictly ascending, of 1 to 61 bytes, \
             and otherwise admitted by its ranges and its bounds"
        );
    };

    /// Whether `R` permits every code point, so that none is looked up.
    const ANY: bool = every(R::FIRST) && every(R::PERMITTED);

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
    /// permit ([`Error::TextOutsideRule`]), then when it is a text `R`
    /// excludes ([`Error::TextExcluded`]): the order bounded decoding
    /// refuses in. A borrowed text is checked here before it is copied
    /// (`FromStr`).
    pub fn check(text: &str) -> Result<()> {
        if !Self::ASCII && !is_nfc(text) {
            return Err(Error::NonCanonicalString);
        }
        ruled::<R>(text)
    }
}

/// Whether `R` admits `text`, its normalization aside: refused by its length,
/// then by a code point, then as an excluded text. The one whole-text check,
/// a ruled text's and a verbatim text's.
pub(crate) fn ruled<R: TextRule>(text: &str) -> Result<()> {
    length_refused::<R>(text.len())
        .or_else(|| refused::<R>(text, 0, text.len()))
        .map_or(Ok(()), Err)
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

    /// An excluded text is refused whole, after its length and its code
    /// points, and a text only containing it is not; a window that is not the
    /// whole text is never compared.
    #[test]
    fn an_excluded_text_is_refused_whole() {
        struct Segment;
        impl TextRule for Segment {
            const PERMITTED: &'static [(char, char)] = &[('.', '.'), ('a', 'z')];
            const MIN_BYTES: usize = 1;
            const MAX_BYTES: usize = 4;
            const EXCLUDED: &'static [&'static str] = &[".", "..", "aux"];
        }
        for excluded in Segment::EXCLUDED {
            assert!(
                matches!(
                    RuledText::<Segment>::check(excluded),
                    Err(Error::TextExcluded)
                ),
                "{excluded:?}"
            );
        }
        for admitted in ["...", "a.", ".a", "auxi", "au", "z"] {
            assert!(
                RuledText::<Segment>::check(admitted).is_ok(),
                "{admitted:?}"
            );
        }
        assert!(refused::<Segment>("..", 0, 3).is_none());
        assert!(matches!(
            refused::<Segment>("..", 0, 2),
            Some(Error::TextExcluded)
        ));
        assert!(!Error::TextExcluded.to_string().contains(".."));
    }

    /// Excluded texts form a rule only when each is needed and each is once:
    /// ascending bytewise, a prefix first, within 61 bytes and the bounds,
    /// and admitted by the ranges, the first code point by its own.
    #[test]
    fn only_needed_excluded_texts_are_a_rule() {
        let formed = |excluded: &[&str]| {
            excluded_formed(excluded, &[('a', 'z')], &[('.', '.'), ('é', '€')], 1, 61)
        };
        // `a`, then dots, `length` bytes in all.
        let dotted = |length: usize| format!("a{}", ".".repeat(length - 1));
        let (longest, longer) = (dotted(61), dotted(62));
        assert!(formed(&[]));
        assert!(formed(&["a", "a.", "aé", "a€", "b"]));
        assert!(formed(&[longest.as_str()]));
        for malformed in [
            &[""][..],
            &["b", "a"],
            &["a", "a"],
            &["a.", "a"],
            &["."],
            &["ab"],
            &["a\u{1F600}"],
            &[longer.as_str()],
        ] {
            assert!(!formed(malformed), "{malformed:?}");
        }
        assert!(!excluded_formed(&["a"], &[('a', 'z')], &[('a', 'z')], 2, 4));
        assert!(!excluded_formed(
            &["aaa"],
            &[('a', 'z')],
            &[('a', 'z')],
            1,
            2
        ));
        assert_eq!(LONGEST_EXCLUDED, 61);
    }

    /// The rule of any text looks up no code point and refuses nothing.
    #[test]
    fn any_text_is_refused_nothing() {
        const {
            assert!(RuledText::<AnyText>::ANY);
            assert!(!RuledText::<Accented>::ANY);
        }
        for text in ["", "\u{0}", "e\u{301}", "\u{10FFFF}"] {
            assert!(ruled::<AnyText>(text).is_ok());
        }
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
