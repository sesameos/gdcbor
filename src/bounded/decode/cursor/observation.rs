use super::*;
use crate::bounded::decode::initialization::InitSteps;
use crate::bounded::decode::storage::StoragePosition;

/// Read-only resource custody at the parser boundary. No allocation or traversal
/// is performed, including during staged normalizer initialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Resources {
    pub entries: StoragePosition,
    pub stack: StoragePosition,
    pub normalizer_initialized: usize,
    pub normalizer_initialization_steps: usize,
    /// Present only after every normalizer field has been initialized.
    pub normalizer: Option<text_cursor::Position>,
    /// An empty output and no output are distinct custody states.
    pub normalized_output: bool,
    pub normalized_bytes: usize,
}

impl<I, P, O: Origin> ParserContinuation<I, P, O> {
    pub fn resources(&self) -> Resources {
        Resources {
            entries: self.entries.position(),
            stack: self.stack.position(),
            normalizer_initialized: self.normalizer.initialized(),
            normalizer_initialization_steps: TextContinuation::<(), P, O>::INIT_STEPS,
            normalizer: self.normalizer.get().map(TextContinuation::position),
            normalized_output: self.normalized.is_some(),
            normalized_bytes: self
                .normalized
                .as_ref()
                .map_or(0, |bytes| bytes.as_ref().len()),
        }
    }
}
