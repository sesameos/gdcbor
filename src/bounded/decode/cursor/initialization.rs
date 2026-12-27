use super::*;
use crate::bounded::decode::initialization::in_place;

in_place! {
    /// The normalizer's cell, holding no continuation, the node arena and
    /// the frame stack, each its own steps, then the scalar fields: the
    /// parser [`ParserContinuation::new`] builds.
    impl<I, P, O: Origin> InitSteps for ParserContinuation<I, P, O> {}
    // SAFETY: each unit is one admitted write through the slot's place, a
    // unit of a part or one scalar field by field syntax, the count advanced
    // by one after it; a partial prefix owns no resources, and its holder
    // reads it as a parser only once the construction reports it whole.
    // Refused once built.
    unsafe impl<I: Copy, P, O: Origin, A: Allocator<Permit = P, Origin = O>> Initialize<A>
        for ParserContinuation<I, P, O>
    {
        /// The input and the wire profile the parser reads it under.
        fn initialize_step((input, options): (I, Options)) {
            parts(normalizer = (), entries = (), stack = ());
            fields(
                input = || input,
                options = || options,
                phase = || Phase::Header,
                header = HeaderState::new,
                parsed = || None,
                start = || 0,
                position = || 0,
                payload_end = || 0,
                kind = || StoredKind::Null,
                children = || 0,
                completed = || 0,
                child_count = || 0,
                utf8 = || None,
                normalized = || None,
                text_compared = || 0,
                comparison = || None,
            );
        }
    }
}
