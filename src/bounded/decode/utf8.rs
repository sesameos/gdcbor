use super::*;
use crate::bounded::boundary::{Bound, Predicate, boundary};
use crate::bounded::text::QuickCheck;

/// Validating one scalar, or a text's end: one value and a scalar's most
/// bytes. The parser supplies the place.
pub(super) const SCALAR: Unit<Caller> = Unit::new(Caller, 1, char::MAX.len_utf8() as u64);

/// A text's UTF-8 validation, one scalar per step. Its position is what the
/// unchecked conversion in [`Self::step`] relies on, so only `step` advances
/// it; readers see it and the quick check's verdict through accessors.
pub(super) struct Utf8 {
    position: usize,
    /// The NFC quick check over the scalars validated so far.
    quick: QuickCheck,
}

impl Utf8 {
    /// The bytes validated so far, a prefix of whole scalars.
    pub(super) fn position(&self) -> usize {
        self.position
    }

    /// The quick check's verdict over the scalars validated so far.
    pub(super) fn quick(&self) -> &QuickCheck {
        &self.quick
    }

    pub(super) fn new() -> Self {
        Self {
            position: 0,
            quick: QuickCheck::new(),
        }
    }

    pub(super) fn step<'a, B: Budget>(
        &mut self,
        bytes: &'a [u8],
        budget: &mut B,
    ) -> Result<Option<&'a str>, DecodeError<B::Refusal>> {
        SCALAR.admit(budget)?;
        if boundary!(budget, Predicate::Payload, self.position, bytes.len()).is_eq() {
            // SAFETY: position advances only across complete scalar slices
            // accepted by str::from_utf8 below. It began at zero and now equals
            // the entire slice length. The enclosing parser always supplies
            // the same immutable payload throughout validation.
            return Ok(Some(unsafe { core::str::from_utf8_unchecked(bytes) }));
        }
        // The unchecked conversion above relies on the position, so one past
        // the payload is refused, never subtracted.
        let remaining = bytes
            .len()
            .checked_sub(self.position)
            .ok_or(BoundedError::PlanMismatch)?;
        let width = match bytes[self.position] {
            0..=0x7f => 1,
            0xc2..=0xdf => 2,
            0xe0..=0xef => 3,
            0xf0..=0xf4 => 4,
            _ => 1,
        };
        let end = self
            .position
            .checked_add(Bound::new(Predicate::Payload, remaining).clamp(budget, width))
            .ok_or(BoundedError::Overflow)?;
        let scalar =
            core::str::from_utf8(&bytes[self.position..end]).map_err(Error::InvalidUtf8)?;
        let ch = scalar.chars().next().ok_or(Error::Underrun)?;
        self.quick.scalar(ch);
        self.position = end;
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A position past its payload, which no parse reaches, is refused as a
    /// plan mismatch: never subtracted, never converted unchecked, and the
    /// position unchanged.
    #[test]
    fn a_position_past_the_payload_is_refused() {
        let mut validator = Utf8::new();
        validator.position = 3;
        let mut a = Limits::unlimited();
        let refused = validator.step(b"ab", &mut a);
        assert!(
            matches!(
                refused,
                Err(DecodeError::Resource(BoundedError::PlanMismatch))
            ),
            "{refused:?}"
        );
        assert_eq!(validator.position(), 3);
    }
}
