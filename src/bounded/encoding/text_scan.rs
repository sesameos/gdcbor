//! A text read one admitted window of whole scalars at a time: the one
//! windowing every text pass shares, the plan pass's quick check and the
//! measurement's shape count.
use super::units::TEXT_WINDOW;
use crate::bounded::boundary::{Bound, Predicate};
use crate::bounded::decode::construction::stable::QUANTUM;
use crate::bounded::text::QuickCheck;
use crate::bounded::text_cursor::TextShape;
use crate::bounded::{BoundedResult, Budget, widen};

/// The next window of `text` after `at`, a scalar boundary a window ended
/// at, never past the text: at most a quantum, ending at the last scalar
/// boundary within it, admitted before it is read ([`TEXT_WINDOW`]). The
/// window's end.
fn window<B: Budget>(text: &str, at: usize, budget: &mut B) -> BoundedResult<usize, B> {
    let mut end = at + Bound::new(Predicate::Quantum, QUANTUM).clamp(budget, text.len() - at);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    TEXT_WINDOW.admit(budget, widen(end - at)?)?;
    Ok(end)
}

/// The quick check of a text being prepared: the bytes it has read and what
/// it found over them.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct TextCheck {
    pub(super) at: usize,
    quick: QuickCheck,
}

impl TextCheck {
    pub(super) const fn new() -> Self {
        Self {
            at: 0,
            quick: QuickCheck::new(),
        }
    }

    /// One admitted window of `text` after what was read: true once the
    /// check is decided, the text then proven normal or not by
    /// [`Self::proven`]. The check stops at the first scalar that leaves it
    /// unproven.
    pub(super) fn step<B: Budget>(&mut self, text: &str, b: &mut B) -> BoundedResult<bool, B> {
        let end = window(text, self.at, b)?;
        for ch in text[self.at..end].chars() {
            self.quick.scalar(ch);
            if !self.proven() {
                return Ok(true);
            }
        }
        self.at = end;
        Ok(end == text.len())
    }

    /// Whether every scalar read so far is proven normal.
    pub(super) fn proven(&self) -> bool {
        *self.quick.result() == unicode_normalization::IsNormalized::Yes
    }
}

/// A text's shape, counted as the measurement scans it: the counts so far,
/// the combining run still open, and the bytes scanned.
#[derive(Default)]
pub(super) struct MeasuredText {
    pub(super) shape: TextShape,
    pub(super) run: u64,
    pub(super) at: usize,
}

impl MeasuredText {
    /// One admitted window of `text` after what was scanned: true once the
    /// whole text is counted ([`Self::finish`]).
    pub(super) fn step<B: Budget>(&mut self, text: &str, b: &mut B) -> BoundedResult<bool, B> {
        let end = window(text, self.at, b)?;
        self.shape.count_chunk(&text[self.at..end], &mut self.run);
        self.at = end;
        Ok(end == text.len())
    }

    /// The scanned text's shape, its last combining run closed.
    pub(super) fn finish(&mut self) -> TextShape {
        self.shape.close(core::mem::take(&mut self.run));
        self.shape
    }
}
