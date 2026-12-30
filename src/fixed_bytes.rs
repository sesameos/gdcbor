//! A byte string of exactly `N` bytes: a digest, a key, an identifier whose
//! length its type fixes, under a rule over those bytes where not every value
//! is one. A CBOR byte string (major type 2) of any other length is refused by
//! every decoder, [`Error::WrongLength`], and its CDDL is `bstr .size N`
//! (RFC 8610, section 3.8.1), intersected with its rule's grammar. Distinct
//! from `[u8; N]`, which is a CBOR array of `N` integers.
//!
//! The bytes are held inline, so the value owns no allocation: its bounded
//! decoding (`InPlace`) copies the document's bytes into the value's own
//! place in units of at most a quantum, each admitted, then checked against
//! the rule, before it is copied.

import_stdlib!();

use core::marker::PhantomData;

use crate::bounded::decode::construction::in_place::text::Content;
use crate::rule::{Declared, Walk};
use crate::{AnyBytes, CBOR, CBORCase, Error, Result, Rule, ValueRule};

/// Exactly `N` bytes, encoded as a CBOR byte string of length `N`.
///
/// ```
/// use dcbor::prelude::*;
/// use dcbor::FixedBytes;
///
/// # fn main() -> dcbor::Result<()> {
/// let digest = FixedBytes::new([0xab; 4]);
/// let cbor = CBOR::from(digest);
/// assert_eq!(cbor.hex(), "44abababab");
/// assert_eq!(FixedBytes::<4>::try_from(cbor)?, digest);
/// // A byte string of another length is refused, naming both lengths.
/// assert!(matches!(
///     FixedBytes::<4>::try_from(CBOR::to_byte_string([1u8, 2, 3])),
///     Err(dcbor::Error::WrongLength { expected: 4, actual: 3 })
/// ));
/// # Ok(())
/// # }
/// ```
///
/// The bytes may be under a rule `R` ([`ValueRule`]) over them
/// ([`Step::bytes`](crate::Step::bytes)), the same declaration a
/// [`crate::Verbatim`] value takes. An identifier that is never all zeroes is
/// a rule of two states, only one of which a value may end in:
///
/// ```
/// use dcbor::prelude::*;
/// use dcbor::{Error, FixedBytes, Rule, State, Step, ValueRule};
///
/// struct Nonzero;
/// impl ValueRule for Nonzero {
///     const RULE: Rule = Rule::new(&[
///         State::open(&[Step::bytes(0, 0, 0), Step::bytes(1, 0xff, 1)]),
///         State::ending(&[Step::bytes(0, 0xff, 1)]),
///     ]);
/// }
/// type Id = FixedBytes<16, Nonzero>;
///
/// # fn main() -> dcbor::Result<()> {
/// let id = Id::try_new([7; 16])?;
/// assert_eq!(Id::try_from(CBOR::from(id))?, id);
/// assert!(matches!(Id::try_new([0; 16]), Err(Error::Unfinished)));
/// # Ok(())
/// # }
/// ```
///
/// Every construction of a value under a rule checks it. Only the rule every
/// byte string satisfies, [`AnyBytes`], the default, has conversions that
/// cannot fail:
///
/// ```compile_fail,E0599
/// use dcbor::{FixedBytes, Rule, State, Step, ValueRule};
/// struct Ones;
/// impl ValueRule for Ones {
///     const RULE: Rule = Rule::new(&[State::ending(&[Step::bytes(1, 1, 0)])]);
/// }
/// let _ = FixedBytes::<2, Ones>::new([0, 0]);
/// ```
///
/// A rule that admits no value of the type's length does not compile:
///
/// ```compile_fail,E0080
/// use dcbor::{FixedBytes, Rule, State, Step, ValueRule};
/// struct Short;
/// impl ValueRule for Short {
///     const RULE: Rule =
///         Rule::new(&[State::ending(&[Step::bytes(0, 0xff, 0)])]).length(0, 3);
/// }
/// let _ = FixedBytes::<4, Short>::try_new([0; 4]);
/// ```
///
/// Transparent over its array: the bounded decoding writes the bytes at the
/// value's own place.
#[repr(transparent)]
pub struct FixedBytes<const N: usize, R: ValueRule = AnyBytes>([u8; N], PhantomData<fn() -> R>);

impl<const N: usize> FixedBytes<N> {
    /// `bytes`. Every array is one.
    pub const fn new(bytes: [u8; N]) -> Self {
        Self(bytes, PhantomData)
    }
}

impl<const N: usize, R: ValueRule> FixedBytes<N, R> {
    /// The length every value of this type has.
    pub const LEN: usize = N;

    /// The rule over the type's one length.
    pub(crate) const RULE: Rule = Declared::<R, [u8]>::RULE.exactly(N);

    /// The rule's walk after `window`, the value's next bytes after those
    /// `walk` took and the last of them when `last`, or its refusal
    /// ([`Rule::window`]): the one check of every construction, of bounded
    /// decoding and of projection.
    pub(crate) fn window(walk: Walk, window: &[u8], last: bool) -> Result<Walk> {
        const { &Self::RULE }.window(<[u8] as Content>::GREATEST, walk, window.symbols(), last)
    }

    /// `bytes` as a value, refused at the first byte `R` does not take
    /// ([`Error::OutsideRule`], [`Error::RunTooLong`]), then when `R` lets no
    /// value end there ([`Error::Unfinished`]).
    pub fn try_new(bytes: [u8; N]) -> Result<Self> {
        Self::window(Walk::START, &bytes, true)?;
        Ok(Self(bytes, PhantomData))
    }

    /// `bytes` as a value, refused [`Error::WrongLength`] unless exactly `N`
    /// bytes long, then as [`Self::try_new`] refuses them.
    pub fn from_slice(bytes: &[u8]) -> Result<Self> {
        let bytes = <[u8; N]>::try_from(bytes).map_err(|_| Error::WrongLength {
            expected: N,
            actual: bytes.len(),
        })?;
        Self::try_new(bytes)
    }

    pub const fn as_array(&self) -> &[u8; N] {
        &self.0
    }

    pub const fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    pub const fn into_array(self) -> [u8; N] {
        self.0
    }
}

impl<const N: usize, R: ValueRule> Clone for FixedBytes<N, R> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<const N: usize, R: ValueRule> Copy for FixedBytes<N, R> {}

/// The value: its bytes are inline.
impl<const N: usize, R: ValueRule> crate::TryClone for FixedBytes<N, R> {
    fn try_clone(&self) -> core::result::Result<Self, crate::TryReserveError> {
        Ok(*self)
    }
}

impl<const N: usize, R: ValueRule> fmt::Debug for FixedBytes<N, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("FixedBytes").field(&self.0).finish()
    }
}

impl<const N: usize, R: ValueRule> PartialEq for FixedBytes<N, R> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<const N: usize, R: ValueRule> Eq for FixedBytes<N, R> {}

impl<const N: usize, R: ValueRule> PartialOrd for FixedBytes<N, R> {
    fn partial_cmp(&self, other: &Self) -> Option<cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<const N: usize, R: ValueRule> Ord for FixedBytes<N, R> {
    fn cmp(&self, other: &Self) -> cmp::Ordering {
        self.0.cmp(&other.0)
    }
}

impl<const N: usize, R: ValueRule> hash::Hash for FixedBytes<N, R> {
    fn hash<H: hash::Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

impl<const N: usize> From<[u8; N]> for FixedBytes<N> {
    fn from(bytes: [u8; N]) -> Self {
        Self::new(bytes)
    }
}

impl<const N: usize, R: ValueRule> From<FixedBytes<N, R>> for [u8; N] {
    fn from(bytes: FixedBytes<N, R>) -> Self {
        bytes.0
    }
}

impl<const N: usize, R: ValueRule> AsRef<[u8]> for FixedBytes<N, R> {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl<const N: usize, R: ValueRule> TryFrom<&[u8]> for FixedBytes<N, R> {
    type Error = Error;

    fn try_from(bytes: &[u8]) -> Result<Self> {
        Self::from_slice(bytes)
    }
}

impl<const N: usize, R: ValueRule> From<FixedBytes<N, R>> for CBOR {
    fn from(bytes: FixedBytes<N, R>) -> Self {
        CBOR::to_byte_string(bytes.0)
    }
}

/// A CBOR byte string of exactly `N` bytes its rule admits, refused as
/// [`FixedBytes::from_slice`] refuses it; any other value is
/// [`Error::WrongType`].
impl<const N: usize, R: ValueRule> TryFrom<CBOR> for FixedBytes<N, R> {
    type Error = Error;

    fn try_from(cbor: CBOR) -> Result<Self> {
        match cbor.as_case() {
            CBORCase::ByteString(bytes) => Self::from_slice(bytes.data()),
            _ => Err(Error::WrongType),
        }
    }
}

impl<const N: usize, R: ValueRule> crate::CBOREncodable for FixedBytes<N, R> {
    fn encode_cbor(&self) -> Result<CBOR> {
        Ok(CBOR::from(*self))
    }
}

/// Bounded encoding: the byte string's head of length `N`, then its bytes,
/// as a [`crate::ByteString`] is written.
impl<const N: usize, R: ValueRule> crate::bounded::encoding::Schema for FixedBytes<N, R> {
    fn instruction(&self, index: usize) -> crate::bounded::encoding::Instruction<'_> {
        crate::bounded::encoding::byte_string(&self.0, index)
    }
}

// SAFETY: references: a head computed from `N`, then the value's own bytes,
// held immutably by the value while it is retained; its marker field holds
// nothing. cursors: none, no instruction is `Entries`. recursion: none, no
// instruction is a child.
unsafe impl<const N: usize, R: ValueRule> crate::bounded::encoding::TransferableSchema
    for FixedBytes<N, R>
{
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bounded::Limits;
    use crate::bounded::decode::{DecodeError, decode, decode_typed, project::project};
    use crate::{State, Step};

    /// Every length but the type's is refused, naming both, by the slice
    /// and the symbolic conversions alike; the type's own length is
    /// accepted, and its bytes kept.
    #[test]
    fn only_the_types_length_is_accepted() {
        for actual in [0usize, 1, 31, 33, 64] {
            let bytes = vec![7u8; actual];
            let expected = Error::WrongLength {
                expected: 32,
                actual,
            };
            assert_eq!(
                FixedBytes::<32>::from_slice(&bytes)
                    .unwrap_err()
                    .to_string(),
                expected.to_string()
            );
            assert!(matches!(
                FixedBytes::<32>::try_from(CBOR::to_byte_string(bytes.clone())),
                Err(Error::WrongLength { expected: 32, actual: a }) if a == actual
            ));
        }
        let value = FixedBytes::<32>::from_slice(&[9; 32]).unwrap();
        assert_eq!(value.as_array(), &[9; 32]);
        assert_eq!(
            FixedBytes::<32>::try_from(CBOR::from(value)).unwrap(),
            value
        );
    }

    /// A value of another kind is the wrong type, whatever its length: a
    /// text of `N` bytes and an array of `N` integers (`[u8; N]`'s form).
    #[test]
    fn a_text_or_an_array_of_the_length_is_the_wrong_type() {
        assert!(matches!(
            FixedBytes::<2>::try_from(CBOR::from("ab")),
            Err(Error::WrongType)
        ));
        assert!(matches!(
            FixedBytes::<2>::try_from(CBOR::from([1u8, 2])),
            Err(Error::WrongType)
        ));
    }

    /// The empty type: a byte string of no bytes, and nothing else.
    #[test]
    fn the_empty_type_is_the_empty_byte_string() {
        let empty = FixedBytes::<0>::new([]);
        assert_eq!(CBOR::from(empty).to_cbor_data(), [0x40]);
        assert_eq!(
            FixedBytes::<0>::try_from(CBOR::to_byte_string([0u8; 0])).unwrap(),
            empty
        );
        assert!(matches!(
            FixedBytes::<0>::try_from(CBOR::to_byte_string([0u8])),
            Err(Error::WrongLength {
                expected: 0,
                actual: 1
            })
        ));
    }

    /// Any bytes but all zeroes.
    struct Nonzero;
    impl ValueRule for Nonzero {
        const RULE: Rule = Rule::new(&[
            State::open(&[Step::bytes(0, 0, 0), Step::bytes(1, 0xFF, 1)]),
            State::ending(&[Step::bytes(0, 0xFF, 1)]),
        ]);
    }

    /// No byte past `0x7F`, and no more than 70 between zeroes.
    struct Runs;
    impl ValueRule for Runs {
        const RULE: Rule = Rule::new(&[State::ending(&[Step::bytes(0, 0x7F, 0)])])
            .run(&[Step::bytes(0, 0, 0)], 70);
    }

    /// The one refusal of `bytes` as a `FixedBytes<N, R>` by every
    /// construction and decoder, or none when each accepts them unchanged.
    /// The bounded decoder's holds nothing afterwards.
    fn refused<const N: usize, R: ValueRule>(bytes: &[u8]) -> Option<String> {
        let shown = |error: &Error| format!("{error:?}");
        let slice = FixedBytes::<N, R>::from_slice(bytes)
            .inspect(|value| assert_eq!(value.as_bytes(), bytes));
        let cbor = CBOR::to_byte_string(bytes);
        let wire = cbor.to_cbor_data();
        let symbolic = FixedBytes::<N, R>::try_from(cbor);
        assert_eq!(symbolic.as_ref().ok(), slice.as_ref().ok());
        let mut a = Limits::unlimited();
        let bounded = match decode_typed::<FixedBytes<N, R>, _>(&wire, &mut a) {
            Ok(decoded) => {
                assert_eq!(decoded.value().as_bytes(), bytes);
                None
            }
            Err(DecodeError::Invalid(error)) => Some(shown(&error)),
            Err(error) => panic!("{error:?}"),
        };
        assert_eq!(a.live_bytes(), 0);
        let document = decode(&wire, 0, &mut Limits::unlimited()).unwrap();
        let viewed = match project::<FixedBytes<N, R>, _>(document.root(), &mut Limits::unlimited())
        {
            Ok(viewed) => {
                assert_eq!(viewed.as_slice(), bytes);
                None
            }
            Err(DecodeError::Invalid(error)) => Some(shown(&error)),
            Err(error) => panic!("{error:?}"),
        };
        let symbolic = symbolic.err().as_ref().map(shown);
        assert_eq!(slice.err().as_ref().map(shown), symbolic, "{bytes:02x?}");
        assert_eq!(bounded, symbolic, "{bytes:02x?}");
        assert_eq!(viewed, symbolic, "{bytes:02x?}");
        symbolic
    }

    /// Every construction and decoder applies a rule alike: at the first
    /// byte, past the first copy window, across it, and at the end, which the
    /// end of a window is not; the length first.
    #[test]
    fn every_decoder_applies_a_rule_alike() {
        let set = |length: usize, at: usize, byte: u8| {
            let mut bytes = vec![0u8; length];
            bytes[at] = byte;
            bytes
        };
        for at in [0, 15] {
            assert_eq!(refused::<16, Nonzero>(&set(16, at, 1)), None);
        }
        assert_eq!(
            refused::<16, Nonzero>(&[0; 16]).as_deref(),
            Some("Unfinished")
        );
        assert_eq!(
            refused::<16, Nonzero>(&[0; 15]).as_deref(),
            Some("WrongLength { expected: 16, actual: 15 }")
        );
        // The first window is all zeroes, which no value ends in.
        assert_eq!(refused::<130, Nonzero>(&set(130, 129, 0xFF)), None);
        assert_eq!(refused::<130, Nonzero>(&set(130, 0, 1)), None);
        assert_eq!(
            refused::<130, Nonzero>(&[0; 130]).as_deref(),
            Some("Unfinished")
        );
        assert_eq!(
            refused::<130, Runs>(&set(130, 70, 0x80)).as_deref(),
            Some("OutsideRule(128)")
        );
        let mut run = [1u8; 130];
        run[70] = 0;
        assert_eq!(refused::<130, Runs>(&run), None);
        run[70] = 1;
        assert_eq!(
            refused::<130, Runs>(&run).as_deref(),
            Some("RunTooLong { max: 70 }")
        );
    }

    /// Its CDDL names its length, and its rule's grammar where it has one.
    #[test]
    fn its_cddl_is_a_sized_byte_string_under_its_rule() {
        use crate::cddl::{Cddl, Rules};
        let mut rules = Rules::new();
        assert_eq!(FixedBytes::<32>::cddl(&mut rules), "bstr .size 32");
        assert_eq!(FixedBytes::<0>::cddl(&mut rules), "bstr .size 0");
        assert_eq!(
            FixedBytes::<16, Nonzero>::cddl(&mut rules),
            r#"(bstr .size 16) .and (bstr .abnfb "s0\ns0 = %x0 s0 / %x1-FF s1\ns1 = [%x0-FF s1]")"#
        );
    }
}
