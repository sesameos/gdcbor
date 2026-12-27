//! Bytes staged for the plan and drained into it in admitted appends: a
//! head, a map's gap, or a quantum of a bignum's magnitude. Every producer
//! stages here; one path appends (`preparation::traversal`).
use crate::bounded::decode::construction::stable::QUANTUM;
use crate::bounded::decode::storage::Element;
use crate::bounded::{Argument, MAX_HEAD_LEN, MajorType, write_argument};
#[cfg(feature = "num-bigint")]
use crate::bounded::{
    BoundedError, BoundedResult, Budget,
    boundary::{Bound, Predicate},
};

/// Bytes staged for the plan: a quantum, and the window of it not yet
/// appended.
pub(crate) struct Staged {
    pub(super) bytes: [u8; QUANTUM],
    pub(super) at: usize,
    pub(super) len: usize,
}

impl Staged {
    pub(super) const fn new() -> Self {
        Self {
            bytes: [0; QUANTUM],
            at: 0,
            len: 0,
        }
    }

    /// Whether every staged byte was appended.
    pub(crate) const fn is_empty(&self) -> bool {
        self.at == self.len
    }

    /// The staged bytes not yet appended.
    pub(super) fn pending(&self) -> &[u8] {
        &self.bytes[self.at..self.len]
    }

    /// The bytes staged in all, appended or not: where a map's payload
    /// begins after its staged head or gap.
    pub(super) const fn staged(&self) -> usize {
        self.len
    }

    /// Mark `count` more staged bytes appended.
    pub(super) fn appended(&mut self, count: usize) {
        self.at += count;
    }

    /// Stage the head of `major` carrying `argument`.
    pub(crate) fn head(&mut self, major: MajorType, argument: Argument) {
        let mut head = [0; MAX_HEAD_LEN];
        let len = write_argument(major, argument, &mut head);
        self.bytes[..len].copy_from_slice(&head[..len]);
        self.at = 0;
        self.len = len;
    }

    /// Stage a map's gap: the widest head's bytes, filled once its count
    /// is known.
    pub(super) fn gap(&mut self) {
        self.bytes[..MAX_HEAD_LEN].fill(0);
        self.at = 0;
        self.len = MAX_HEAD_LEN;
    }

    /// Stage what `write` writes to the quantum, the count it returns at most
    /// a quantum, once every staged byte was appended: a bignum's magnitude,
    /// the only producer of more than a head, and of payload. Written in
    /// place, so no other copy of it is made.
    #[cfg(feature = "num-bigint")]
    pub(crate) fn fill<B: Budget>(
        &mut self,
        write: impl FnOnce(&mut [u8; QUANTUM]) -> BoundedResult<usize, B>,
        b: &mut B,
    ) -> BoundedResult<(), B> {
        if !self.is_empty() {
            return Err(BoundedError::PlanMismatch);
        }
        let len = write(&mut self.bytes)?;
        if Bound::new(Predicate::Quantum, self.bytes.len()).exceeded(b, len) {
            return Err(BoundedError::PlanMismatch);
        }
        self.at = 0;
        self.len = len;
        Ok(())
    }

    /// Erase the whole quantum, nothing staged after it. Its caller's unit
    /// admits the write, or its drop makes it.
    pub(crate) fn erase(&mut self) {
        u8::erase(&mut self.bytes);
        self.at = 0;
        self.len = 0;
    }
}

#[cfg(all(test, feature = "num-bigint"))]
mod tests {
    use super::*;
    use crate::bounded::Limits;

    /// A staged magnitude stays in the buffer once appended, until it is
    /// erased; a filled buffer refuses more before it is drained.
    #[test]
    fn a_drained_magnitude_is_erased() {
        let mut limits = Limits::unlimited();
        let mut staged = Staged::new();
        let write = |bytes: &mut [u8; QUANTUM]| {
            bytes.fill(0x5a);
            Ok(QUANTUM)
        };
        staged.fill(write, &mut limits).unwrap();
        assert!(staged.fill(write, &mut limits).is_err());
        staged.appended(QUANTUM);
        assert!(staged.is_empty());
        assert_eq!(staged.bytes, [0x5a; QUANTUM]);
        staged.erase();
        assert!(staged.is_empty());
        assert_eq!(staged.bytes, [0; QUANTUM]);
    }
}
