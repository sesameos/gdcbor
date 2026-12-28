//! UTF-8 validation in admitted windows: the one check of every payload that
//! must be UTF-8, whatever major type carries it.
use super::construction::stable;
use super::*;
use crate::bounded::Capped;
use crate::bounded::boundary::{Bound, Predicate, boundary};
use crate::bounded::text::QuickCheck;

/// Validating one window of a payload: one value and at most a quantum,
/// every byte of the window inspected once. The caller supplies the place.
pub(crate) const WINDOW: Capped<Caller> = Capped::new(Caller, 1, stable::QUANTUM as u64);

/// The end of the window from `start` of a payload of `length` bytes: at most
/// a quantum, wherever that falls. A `start` past the payload is refused.
pub(crate) fn quantum_end<B: Budget>(
    length: usize,
    start: usize,
    budget: &mut B,
) -> BoundedResult<usize, B> {
    let remaining = length
        .checked_sub(start)
        .ok_or(BoundedError::PlanMismatch)?;
    Ok(start + Bound::new(Predicate::Quantum, stable::QUANTUM).clamp(budget, remaining))
}

/// The end of the window of `bytes` from `start`, which are text: at most a
/// quantum ([`quantum_end`]), ending before a byte that begins a scalar, or
/// at the payload's end. A scalar has at most three continuation bytes, so a
/// boundary lies at most three bytes back in valid UTF-8; where none does, the
/// bytes are invalid and the whole quantum is the window, whose validation, or
/// the next window's, refuses them.
pub(crate) fn window_end<B: Budget>(
    bytes: &[u8],
    start: usize,
    budget: &mut B,
) -> BoundedResult<usize, B> {
    let whole = quantum_end(bytes.len(), start, budget)?;
    let begins = |at: &usize| bytes.get(*at).is_none_or(|byte| byte & 0xC0 != 0x80);
    Ok((0..char::MAX.len_utf8())
        .filter_map(|back| whole.checked_sub(back))
        .find(begins)
        .unwrap_or(whole))
}

/// Validate the window of `bytes` from `start`, every byte before which is
/// already validated: the window as text, and its end. The window is admitted
/// before any byte of it is validated, so a refusal changes nothing.
///
/// # Errors
/// [`Error::InvalidUtf8`] with exactly what [`core::str::from_utf8`] reports
/// of the whole payload: a window that ends inside a sequence ends before a
/// byte that does not continue it, so the sequence is invalid, not
/// incomplete, unless the payload itself ends there.
pub(crate) fn validate<'a, B: Budget>(
    bytes: &'a [u8],
    start: usize,
    budget: &mut B,
) -> Result<(&'a str, usize), DecodeError<B::Refusal>> {
    let end = window_end(bytes, start, budget)?;
    let window = &bytes[start..end];
    WINDOW.admit(budget, window.len() as u64)?;
    match core::str::from_utf8(window) {
        Ok(text) => Ok((text, end)),
        Err(error) => {
            let valid_up_to = start + error.valid_up_to();
            Err(DecodeError::Invalid(Error::InvalidUtf8 {
                valid_up_to,
                error_len: error
                    .error_len()
                    .or_else(|| (end != bytes.len()).then_some(end - valid_up_to)),
            }))
        }
    }
}

/// A text's UTF-8 validation, one window per step. Its position is what the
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

    /// Validate the next window: the whole payload as text once its last
    /// window is validated. An empty payload is one window of no bytes.
    pub(super) fn step<'a, B: Budget>(
        &mut self,
        bytes: &'a [u8],
        budget: &mut B,
    ) -> Result<Option<&'a str>, DecodeError<B::Refusal>> {
        let (window, end) = validate(bytes, self.position, budget)?;
        for scalar in window.chars() {
            self.quick.scalar(scalar);
        }
        self.position = end;
        if boundary!(budget, Predicate::Payload, end, bytes.len()).is_ne() {
            return Ok(None);
        }
        // SAFETY: position advances only over windows `validate` accepted as
        // whole valid UTF-8, each beginning where the one before it ended. It
        // began at zero and now equals the entire slice length, and valid
        // strings concatenate to a valid string. The enclosing parser always
        // supplies the same immutable payload throughout validation.
        Ok(Some(unsafe { core::str::from_utf8_unchecked(bytes) }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate alloc;
    use alloc::{string::String, vec::Vec};

    /// A refusal's `valid_up_to` and `error_len`, as [`core::str::Utf8Error`]
    /// reports them.
    type Refusal = (usize, Option<usize>);

    /// `bytes` validated window by window: the result, and the windows'
    /// lengths as admitted.
    fn windowed(bytes: &[u8]) -> (Result<(), Refusal>, Vec<u64>) {
        let mut windows = Vec::new();
        let mut start = 0;
        loop {
            let mut a = Limits::unlimited();
            let step = validate(bytes, start, &mut a);
            windows.push(a.used().bytes);
            assert_eq!(a.used().values, 1);
            match step {
                Ok((text, end)) => {
                    assert_eq!(text.as_bytes(), &bytes[start..end]);
                    if end == bytes.len() {
                        return (Ok(()), windows);
                    }
                    assert!(end > start, "a window made no progress at {start}");
                    start = end;
                }
                Err(DecodeError::Invalid(Error::InvalidUtf8 {
                    valid_up_to,
                    error_len,
                })) => return (Err((valid_up_to, error_len)), windows),
                Err(error) => panic!("{error:?}"),
            }
        }
    }

    /// The oracle is the standard library's validation of the whole payload:
    /// at every offset around a window's edge, every sequence of each length,
    /// whole, cut short, overlong, a surrogate, out of range or a stray run
    /// of continuation bytes, alone at the end or followed by more text,
    /// validates or is refused at the same byte with the same length.
    #[test]
    fn windows_agree_with_the_whole_payloads_validation() {
        let sequences: &[&[u8]] = &[
            b"",
            b"a",
            "\u{e9}".as_bytes(),
            "e\u{301}".as_bytes(),
            "\u{20ac}".as_bytes(),
            "\u{1f600}".as_bytes(),
            b"\xc3",
            b"\xe2\x82",
            b"\xe2",
            b"\xf0\x9f\x98",
            b"\xf0\x9f",
            b"\xf0",
            b"\x80",
            b"\x80\x80\x80\x80",
            b"\x80\x80\x80\x80\x80\x80\x80\x80",
            b"\xf0\x9f\x98\x80\x80",
            b"\xc0\x80",
            b"\xe0\x80\x80",
            b"\xed\xa0\x80",
            b"\xf4\x90\x80\x80",
            b"\xff",
        ];
        for prefix in (0..=6).chain(57..=70).chain(121..=134) {
            for sequence in sequences {
                for suffix in [0, 1, 4, 64, 130] {
                    let mut bytes = alloc::vec![b'x'; prefix];
                    bytes.extend_from_slice(sequence);
                    bytes.resize(bytes.len() + suffix, b'y');
                    let whole = core::str::from_utf8(&bytes)
                        .map(|_| ())
                        .map_err(|error| (error.valid_up_to(), error.error_len()));
                    assert_eq!(
                        windowed(&bytes).0,
                        whole,
                        "{sequence:02x?} after {prefix} bytes, before {suffix}"
                    );
                }
            }
        }
    }

    /// Each byte of a valid payload is inspected once, in windows of at most
    /// a quantum that back off to the scalar's start: derived by hand.
    #[test]
    fn a_valid_payload_is_inspected_once() {
        let cases = [
            (String::new(), alloc::vec![0]),
            (String::from("x"), alloc::vec![1]),
            ("x".repeat(64), alloc::vec![64]),
            ("x".repeat(65), alloc::vec![64, 1]),
            ("\u{e9}".repeat(40), alloc::vec![64, 16]),
            (
                alloc::format!("x{}", "\u{1f600}".repeat(16)),
                alloc::vec![61, 4],
            ),
        ];
        for (text, windows) in cases {
            assert_eq!(windowed(text.as_bytes()), (Ok(()), windows));
        }
    }

    /// A refused window changes nothing, and the same window follows.
    #[test]
    fn a_refused_window_is_retried_alone() {
        let text = "x".repeat(65);
        let mut validator = Utf8::new();
        let mut a = Limits::unlimited();
        for position in [0, 64] {
            assert_eq!(validator.position(), position);
            a.refuse_next();
            assert!(matches!(
                validator.step(text.as_bytes(), &mut a),
                Err(DecodeError::Resource(BoundedError::Refused(_)))
            ));
            assert_eq!(validator.position(), position);
            a.clear_refusal();
            let done = validator.step(text.as_bytes(), &mut a).unwrap();
            assert_eq!(done, (position == 64).then_some(text.as_str()));
        }
    }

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
