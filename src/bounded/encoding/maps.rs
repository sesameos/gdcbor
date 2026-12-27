//! Canonical map ordering: the stable merge of an unordered map's entry
//! descriptors by their prepared key bytes.
pub(super) mod order;
pub use order::{OrderPhase, OrderPosition};
