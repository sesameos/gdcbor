//! Retained schema traversal and canonical byte preparation.
//!
//! The routing module: each concern is a child, re-exported here at its one
//! public path.
//!
//! - [`schema`]: the protocol a source answers ([`Schema`], [`Instruction`],
//!   [`Entries`], [`CursorSlot`]) and its transfer contract.
//! - `units`: the admission units the engine charges and its bounds count.
//! - `frame`, `window`, `staged`, `text_scan`: the engine's parts, each
//!   plain data or a custody of its own.
//! - `preparation`: the engine ([`Preparation`]) and its observation
//!   (`position`).
//! - `shape`: what a source's preparation depends on ([`Shape`]).
//! - `bounds`: the engine's resource bounds.
//! - `plan`, [`writer`]: a completed plan and its emission.
//! - `owned`: the owned preparation of a published value.
//! - `values`, [`buckets`], [`maps`], `permutation`: the crate's own
//!   schemas, the bucket traversal, map ordering and in-place permutation.
mod bounds;
#[cfg(any(feature = "hashbrown", feature = "custom-std-collections"))]
pub mod buckets;
#[cfg(test)]
mod fixtures;
mod frame;
pub mod maps;
mod owned;
mod permutation;
mod plan;
mod position;
mod preparation;
pub mod schema;
mod shape;
mod staged;
mod text_scan;
mod units;
mod values;
mod window;
pub mod writer;

/// Kani harness of the preparation's whole-operation bound (register item
/// 4): compiled only by `cargo kani`.
#[cfg(kani)]
mod preparation_proofs;
/// Kani harnesses of the encoding's count recurrences and its smallest
/// whole-operation bound (register item 4): compiled only by `cargo kani`.
#[cfg(kani)]
mod proofs;

#[cfg(all(test, feature = "std"))]
pub(crate) use bounds::owned_prepare_terms;
pub use bounds::{encode_bound, measure_bound, owned_prepare_bound, prepare_bound};
pub use owned::{
    OwnedPreparation, OwnedPrepared, PlanClass, PlanDetail, PlanPhase, PlanStage, Planned, Prepare,
    SourceObservation, ValueObservation,
};
pub use permutation::{PermutationPhase, PermutationPosition};
pub use plan::{Prepared, RetiringPrepared};
pub use position::{End, Position, PreparationClass};
pub use preparation::{DynamicPhase, DynamicPosition, Preparation};
pub use schema::{
    CursorSlot, Entries, EntryStep, Instruction, SLOT_BYTES, Schema, TransferableSchema,
};
pub use shape::{Shape, ShapeFamily, discovery_bound};
#[cfg(feature = "num-bigint")]
pub(crate) use staged::Staged;
pub use units::BUCKET_WINDOW;
#[cfg(feature = "num-bigint")]
pub(crate) use units::PreparationPlace;
pub(crate) use values::byte_string;
pub use values::{ByteSlice, Tagged, tree_height, tree_moves};
pub(crate) use values::{tree_next, tree_start, tree_step_moves};
pub use writer::{
    EmitClass, EmitPosition, OwnedEmitPosition, OwnedEmitStep, OwnedWriter, Writer, emit_bound,
    owned_emit_bound, publish_bound,
};
