//! An integer of a declared range: `deranged`'s types, `RangedU32<MIN, MAX>`
//! and its siblings, whose range the compiler checks and whose one checked
//! constructor refuses every value outside it.
//!
//! A value is written as the plain integer, and read as the plain integer
//! then given to that constructor, as `deranged`'s own `serde` binding does.
//! An integer outside the range is [`Error::OutOfRange`], as one outside its
//! primitive's is, by every decoder, and the CDDL is the range (RFC 8610,
//! section 2.2.2.1).
//!
//! The types are stated once, in `ranged_integers!`. This module holds their
//! symbolic conversions; each other form is where the plain integers' is:
//! construction in `in_place/scalars.rs`, the bounded encoding in
//! `encoding/values.rs`, the view in `decode/project.rs`, the CDDL in
//! `cddl.rs`.
//!
//! ```
//! use dcbor::prelude::*;
//! use dcbor::deranged::RangedU32;
//!
//! # fn main() -> dcbor::Result<()> {
//! type Mode = RangedU32<0, 0o7777>;
//! let mode = Mode::new_static::<0o755>();
//! let cbor = CBOR::from(mode);
//! assert_eq!(cbor, CBOR::from(0o755u32));
//! assert_eq!(Mode::try_from(cbor)?, mode);
//! assert!(matches!(
//!     Mode::try_from(CBOR::from(0o10000u32)),
//!     Err(dcbor::Error::OutOfRange)
//! ));
//! # Ok(())
//! # }
//! ```

import_stdlib!();

use crate::{CBOR, CBOREncodable, Error, Result};

/// Expand `$expand` over every integer type of a declared range, each with its
/// primitive.
macro_rules! ranged_integers {
    ($expand:ident) => {
        $expand!(
            RangedU8 => u8,
            RangedU16 => u16,
            RangedU32 => u32,
            RangedU64 => u64,
            RangedUsize => usize,
            RangedI8 => i8,
            RangedI16 => i16,
            RangedI32 => i32,
            RangedI64 => i64,
        );
    };
}
pub(crate) use ranged_integers;

macro_rules! ranged {
    ($($ranged:ident => $integer:ty),* $(,)?) => {$(
        impl<const MIN: $integer, const MAX: $integer> From<deranged::$ranged<MIN, MAX>> for CBOR {
            fn from(value: deranged::$ranged<MIN, MAX>) -> Self {
                Self::from(value.get())
            }
        }

        impl<const MIN: $integer, const MAX: $integer> TryFrom<CBOR>
            for deranged::$ranged<MIN, MAX>
        {
            type Error = Error;

            fn try_from(cbor: CBOR) -> Result<Self> {
                Self::new(<$integer>::try_from(cbor)?).ok_or(Error::OutOfRange)
            }
        }

        impl<const MIN: $integer, const MAX: $integer> CBOREncodable
            for deranged::$ranged<MIN, MAX>
        {
            fn encode_cbor(&self) -> Result<CBOR> {
                Ok(CBOR::from(*self))
            }
        }
    )*};
}
ranged_integers!(ranged);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bounded::decode::project::{Project, project};
    use crate::bounded::decode::{DecodeError, decode, decode_typed};
    use crate::bounded::encoding::Schema;
    use crate::bounded::{Limits, encode};
    use deranged::{RangedI8, RangedU32, RangedU64};

    /// Whether every decoder accepts `wire` as a `T`, all of them alike, an
    /// integer refused as out of range alone; one accepted encodes back to
    /// the same bytes by both encoders.
    fn accepted<T>(wire: &[u8]) -> bool
    where
        T: TryFrom<CBOR, Error = Error>
            + crate::bounded::decode::construction::in_place::Transferable<Limits>
            + for<'d, 'a> Project<View<'d, 'a> = T>
            + Schema
            + CBOREncodable
            + PartialEq
            + fmt::Debug
            + 'static,
    {
        let symbolic = T::try_from(CBOR::try_from_data(wire).unwrap());
        let mut a = Limits::unlimited();
        let document = decode(wire, 1, &mut Limits::unlimited()).unwrap();
        let viewed = project::<T, _>(document.root(), &mut a);
        let bounded = decode_typed::<T, _>(wire, &mut a);
        match (symbolic, bounded, viewed) {
            (Ok(symbolic), Ok(bounded), Ok(viewed)) => {
                assert_eq!(bounded.value(), &symbolic);
                assert_eq!(viewed, symbolic);
                assert_eq!(symbolic.encode_cbor_data().unwrap(), wire);
                let mut a = Limits::unlimited();
                assert_eq!(encode(&symbolic, &mut a).unwrap().as_ref(), wire);
                true
            }
            (
                Err(Error::OutOfRange),
                Err(DecodeError::Invalid(Error::OutOfRange)),
                Err(DecodeError::Invalid(Error::OutOfRange)),
            ) => false,
            (symbolic, bounded, viewed) => panic!(
                "the decoders differ on {wire:02x?}: {symbolic:?}, {:?}, {:?}",
                bounded.map(|_| ()),
                viewed.map(|_| ())
            ),
        }
    }

    /// Both edges of a range are its values and the integers just past them
    /// are not, nor one outside the primitive's own range, in every decoder.
    #[test]
    fn every_decoder_decides_both_edges_alike() {
        let wire = |value: i64| CBOR::from(value).to_cbor_data();
        for (value, holds) in [(-1, false), (0, true), (0o7777, true), (0o10000, false)] {
            assert_eq!(
                accepted::<RangedU32<0, 0o7777>>(&wire(value)),
                holds,
                "{value}"
            );
        }
        for (value, holds) in [
            (-129, false),
            (-6, false),
            (-5, true),
            (7, true),
            (8, false),
            (128, false),
        ] {
            assert_eq!(accepted::<RangedI8<-5, 7>>(&wire(value)), holds, "{value}");
        }
        let greatest = CBOR::from(u64::MAX).to_cbor_data();
        assert!(accepted::<RangedU64<1, { u64::MAX }>>(&greatest));
        assert!(!accepted::<RangedU64<1, { u64::MAX }>>(&wire(0)));
    }

    /// Any value but an integer is the wrong type.
    #[test]
    fn any_other_value_is_the_wrong_type() {
        type Small = RangedU32<0, 9>;
        for cbor in [CBOR::from("7"), CBOR::null(), CBOR::from(1.5)] {
            let wire = cbor.to_cbor_data();
            assert!(matches!(Small::try_from(cbor), Err(Error::WrongType)));
            assert!(matches!(
                decode_typed::<Small, _>(&wire, &mut Limits::unlimited()).map(|_| ()),
                Err(DecodeError::Invalid(Error::WrongType))
            ));
        }
    }
}
