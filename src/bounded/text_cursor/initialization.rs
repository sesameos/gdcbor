use super::*;
use crate::bounded::decode::initialization::in_place;

in_place! {
    /// The character arena and the ordering, each its own steps, then the
    /// scalar fields; the decomposition scratch is one field, its extent
    /// checked by [`field`](crate::bounded::decode::initialization::field).
    impl<S, P, O: Origin> InitSteps for TextContinuation<S, P, O> {}
    // SAFETY: each unit is one admitted write through the slot's place, a
    // unit of a part or one scalar field by field syntax, the count advanced
    // by one after it; nothing is acquired, so a partial prefix owns
    // nothing. A continuation that published its output holds nothing, so it
    // is built again the same way for its next text. Refused once built.
    unsafe impl<S: Copy, P, O: Origin, A: Allocator<Permit = P, Origin = O>> Initialize<A>
        for TextContinuation<S, P, O>
    {
        /// The source the continuation reads.
        fn initialize_step(source: S) {
            parts(chars = (), ordering = ());
            fields(
                source = || source,
                phase = || Phase::Read,
                source_at = || 0,
                pending = || ['\0'; text::MAX_SCALAR_PARTS],
                pending_len = || 0,
                pending_at = || 0,
                read = || 0,
                written = || 0,
                starter = || None,
                last_class = || 0,
                measure_at = || 0,
                payload_len = || 0,
                header = || [0; MAX_HEAD_LEN],
                header_len = || 0,
                emit_at = || 0,
                bytes = Vec::new,
                permit = || None,
                // The output acquisition's owner, identity and held release:
                // none until its first entry, which takes the owner.
                owner = || None,
                acquisition = || None,
                output_release = || None,
            );
        }
    }
}
