//! What a value's symbols may be, as data: a deterministic machine ([`Rule`])
//! read by this crate alone.
//!
//! A rule is its states, the value's least and greatest length in bytes, and
//! the longest run of symbols between two separators. Each state names the
//! symbols it takes and the state each leads to, and whether a value may end
//! in it. Which symbols a value holds, how it begins and ends, and which whole
//! values it may not be are all states, so a rule says each of them once.
//!
//! The symbols are a text's code points or a byte string's bytes. A check
//! ([`Walk`]) takes one symbol at a time by one search of its state's
//! constant steps and keeps a state and a count between symbols, so it
//! continues across windows at any size of value. No code of the rule's
//! author runs in it.
//!
//! A malformed rule does not compile where it is used (E0080): [`Rule::new`]
//! and its builders are evaluated in constants and assert what they are given.

use core::marker::PhantomData;

use crate::bounded::decode::construction::in_place::text::Content;
use crate::{Error, ValueRule};

/// The symbols `first` to `last`, inclusive, and the state they lead to, by
/// its index in the rule's states.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    first: u32,
    last: u32,
    next: u16,
}

impl Step {
    /// The code points `first` to `last` of a text.
    pub const fn chars(first: char, last: char, next: u16) -> Self {
        Self {
            first: first as u32,
            last: last as u32,
            next,
        }
    }

    /// The bytes `first` to `last` of a byte string.
    pub const fn bytes(first: u8, last: u8, next: u16) -> Self {
        Self {
            first: first as u32,
            last: last as u32,
            next,
        }
    }
}

/// One state of a rule: the symbols it takes, in ascending disjoint ranges,
/// and whether a value may end in it.
#[derive(Clone, Copy, Debug)]
pub struct State {
    steps: &'static [Step],
    ends: bool,
}

impl State {
    /// A state no value ends in.
    pub const fn open(steps: &'static [Step]) -> Self {
        Self { steps, ends: false }
    }

    /// A state a value may end in.
    pub const fn ending(steps: &'static [Step]) -> Self {
        Self { steps, ends: true }
    }

    /// The state `symbol` leads to, by one binary search of a constant.
    fn next(&self, symbol: u32) -> Option<u16> {
        self.steps
            .binary_search_by(|step| {
                if step.last < symbol {
                    core::cmp::Ordering::Less
                } else if step.first > symbol {
                    core::cmp::Ordering::Greater
                } else {
                    core::cmp::Ordering::Equal
                }
            })
            .ok()
            .and_then(|at| self.steps.get(at))
            .map(|step| step.next)
    }
}

/// What a value's symbols may be (the module's docs).
#[derive(Clone, Copy, Debug)]
pub struct Rule {
    states: &'static [State],
    min: usize,
    max: usize,
    separators: &'static [Step],
    run: u32,
}

impl Rule {
    /// The rule of `states`, a value beginning in the first: any length, any
    /// run.
    ///
    /// # Panics
    /// In a constant, so that the rule does not compile, unless there is a
    /// state, every state's steps ascend without overlapping and lead to a
    /// state, every state is reached from the first, and every state reaches
    /// one a value may end in.
    pub const fn new(states: &'static [State]) -> Self {
        assert!(!states.is_empty(), "a rule has a state");
        assert!(
            !states[0].steps.is_empty(),
            "a rule takes a symbol: its first state has a step"
        );
        assert!(states.len() <= MOST_STATES, "a rule has at most 64 states");
        let mut at = 0;
        while at < states.len() {
            ascending(states[at].steps);
            let mut step = 0;
            while step < states[at].steps.len() {
                assert!(
                    (states[at].steps[step].next as usize) < states.len(),
                    "a rule's step leads to one of its states"
                );
                step += 1;
            }
            at += 1;
        }
        let all = u64::MAX >> (64 - states.len());
        assert!(
            reached(states) == all,
            "every state of a rule is reached from its first"
        );
        assert!(
            finishing(states) == all,
            "every state of a rule reaches one a value may end in"
        );
        Self {
            states,
            // The empty value has no symbol to check: its refusal is its
            // length's, decided from the state every value begins in.
            min: if states[0].ends { 0 } else { 1 },
            max: usize::MAX,
            separators: &[],
            run: u32::MAX,
        }
    }

    /// This rule over values of `min` to `max` bytes.
    ///
    /// # Panics
    /// In a constant, when `min` exceeds `max`, or is zero for a rule no
    /// empty value keeps.
    pub const fn length(self, min: usize, max: usize) -> Self {
        assert!(min <= max, "a rule's least length is at most its greatest");
        assert!(
            min != 0 || self.states[0].ends,
            "a rule whose first state no value ends in has a least length of 1"
        );
        Self { min, max, ..self }
    }

    /// This rule with at most `run` symbols between two of `separators`,
    /// before the first and after the last. The state a separator's step
    /// names is not read: a separator is a symbol wherever it occurs.
    ///
    /// # Panics
    /// In a constant, unless there is a separator, they ascend without
    /// overlapping, and `run` is not zero.
    pub const fn run(self, separators: &'static [Step], run: u32) -> Self {
        assert!(!separators.is_empty(), "a run lies between separators");
        assert!(run != 0, "a run holds a symbol");
        ascending(separators);
        Self {
            separators,
            run,
            ..self
        }
    }

    /// This rule over values of exactly `length` bytes, a type's own.
    ///
    /// # Panics
    /// In a constant, when the rule admits no value of that length.
    pub(crate) const fn exactly(self, length: usize) -> Self {
        assert!(
            self.min <= length && length <= self.max,
            "a rule admits the length its type fixes"
        );
        Self {
            min: length,
            max: length,
            ..self
        }
    }

    /// The least and greatest length of a value, in bytes.
    pub(crate) const fn bounds(&self) -> (usize, usize) {
        (self.min, self.max)
    }

    /// The states, the first the one a value begins in.
    pub(crate) const fn states(&self) -> &'static [State] {
        self.states
    }

    /// The separators and the longest run between them, if runs are bounded.
    pub(crate) fn runs(&self) -> Option<(&'static [Step], u32)> {
        (!self.separators.is_empty()).then_some((self.separators, self.run))
    }

    /// Whether the rule takes every symbol up to `last` in one state and
    /// bounds no run, so that no symbol is looked up.
    pub(crate) const fn any(&self, last: u32) -> bool {
        self.separators.is_empty()
            && matches!(
                self.states,
                [State { steps: [Step { first: 0, last: end, .. }], .. }] if *end == last
            )
    }

    /// Whether every symbol the rule takes is below `limit`.
    pub(crate) const fn below(&self, limit: u32) -> bool {
        let mut at = 0;
        while at < self.states.len() {
            let steps = self.states[at].steps;
            if !steps.is_empty() && steps[steps.len() - 1].last >= limit {
                return false;
            }
            at += 1;
        }
        true
    }

    /// The refusal of a value of `length` bytes, if the rule does not admit
    /// that length: constant work, allocating nothing.
    pub(crate) fn length_refused(&self, length: usize) -> Option<Error> {
        (length < self.min || length > self.max).then_some(Error::RuleLength {
            length,
            min: self.min,
            max: self.max,
        })
    }

    /// The walk after `symbols`, a value's next window, the last of it when
    /// `last`: or the refusal of the first symbol this rule does not take, or
    /// of a value that ends here. `greatest` is the greatest symbol the value
    /// could hold: a rule that takes every one of them looks none up. The one
    /// check of a window, in construction, in bounded decoding and in
    /// projection, of a text and of a byte string alike.
    pub(crate) fn window(
        &self,
        greatest: u32,
        walk: Walk,
        symbols: impl Iterator<Item = u32>,
        last: bool,
    ) -> Result<Walk, Error> {
        if self.any(greatest) {
            return Ok(walk);
        }
        let walk = walk.over(self, symbols)?;
        match walk.end_refused(self).filter(|_| last) {
            Some(refusal) => Err(refusal),
            None => Ok(walk),
        }
    }

    /// Whether this rule admits a whole value of `length` bytes: refused by
    /// its length, then as one window ([`Self::window`]).
    pub(crate) fn admits(
        &self,
        greatest: u32,
        length: usize,
        symbols: impl Iterator<Item = u32>,
    ) -> Result<(), Error> {
        if let Some(refusal) = self.length_refused(length) {
            return Err(refusal);
        }
        self.window(greatest, Walk::START, symbols, true)
            .map(|_| ())
    }
}

/// The rule `R` declares, over content of `C`: the one constant every reader
/// of it takes. A rule naming a symbol `C` cannot hold, a code point past
/// `0xFF` over bytes, does not compile where it is used (E0080).
pub(crate) struct Declared<R, C: ?Sized>(PhantomData<fn() -> (R, *const C)>);

impl<R: ValueRule, C: Content + ?Sized> Declared<R, C> {
    pub(crate) const RULE: Rule = {
        assert!(
            R::RULE.below(C::GREATEST + 1),
            "a rule names only symbols its content can hold"
        );
        R::RULE
    };
}

impl State {
    pub(crate) const fn steps(&self) -> &'static [Step] {
        self.steps
    }

    pub(crate) const fn ends(&self) -> bool {
        self.ends
    }
}

impl Step {
    /// The symbols, first and last.
    pub(crate) const fn range(&self) -> (u32, u32) {
        (self.first, self.last)
    }

    pub(crate) const fn next(&self) -> u16 {
        self.next
    }
}

/// The most states a rule has: one bit of a word each, for the two walks
/// [`Rule::new`] makes in a constant.
const MOST_STATES: usize = 64;

/// Assert that `steps` are ascending, disjoint ranges, none touching the one
/// before it unless it leads to another state: one range for every run of
/// symbols of one successor, so a state has one form.
const fn ascending(steps: &[Step]) {
    let mut at = 0;
    while at < steps.len() {
        assert!(steps[at].first <= steps[at].last, "a rule's range ascends");
        if at > 0 {
            let before = &steps[at - 1];
            assert!(
                before.last < steps[at].first,
                "a state's ranges ascend and do not overlap"
            );
            assert!(
                before.last + 1 != steps[at].first || before.next != steps[at].next,
                "two touching ranges leading to one state are one range"
            );
        }
        at += 1;
    }
}

/// The states `states[at]` leads to, a bit each.
const fn successors(states: &[State], at: usize) -> u64 {
    let mut found = 0;
    let mut step = 0;
    while step < states[at].steps.len() {
        found |= 1 << states[at].steps[step].next;
        step += 1;
    }
    found
}

/// The states a value can be in, a bit each.
const fn reached(states: &[State]) -> u64 {
    let mut found = 1;
    loop {
        let mut next = found;
        let mut at = 0;
        while at < states.len() {
            if found & (1 << at) != 0 {
                next |= successors(states, at);
            }
            at += 1;
        }
        if next == found {
            return found;
        }
        found = next;
    }
}

/// The states from which a value can still end, a bit each.
const fn finishing(states: &[State]) -> u64 {
    let mut found = 0;
    loop {
        let mut next = found;
        let mut at = 0;
        while at < states.len() {
            if states[at].ends || successors(states, at) & found != 0 {
                next |= 1 << at;
            }
            at += 1;
        }
        if next == found {
            return found;
        }
        found = next;
    }
}

/// Where a check of one value is in its rule: the state reached and the
/// symbols since the last separator. One word, kept between windows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Walk {
    state: u16,
    run: u32,
}

impl Walk {
    /// Before a value's first symbol.
    pub(crate) const START: Self = Self { state: 0, run: 0 };

    /// The walk after `symbols`, or the refusal of the first one `rule` does
    /// not take: outside its state's ranges, or one more than its longest
    /// run. One search of a constant per symbol, and one of the separators
    /// where runs are bounded; allocation-free and non-unwinding.
    pub(crate) fn over(
        mut self,
        rule: &Rule,
        symbols: impl Iterator<Item = u32>,
    ) -> Result<Self, Error> {
        for symbol in symbols {
            let next = rule
                .states
                .get(usize::from(self.state))
                .and_then(|state| state.next(symbol));
            let Some(next) = next else {
                return Err(Error::OutsideRule(symbol));
            };
            self.state = next;
            if !rule.separators.is_empty() {
                if taken(rule.separators, symbol) {
                    self.run = 0;
                } else if self.run == rule.run {
                    return Err(Error::RunTooLong { max: rule.run });
                } else {
                    self.run += 1;
                }
            }
        }
        Ok(self)
    }

    /// The refusal of a value that ends here, if none may.
    pub(crate) fn end_refused(self, rule: &Rule) -> Option<Error> {
        let ends = rule
            .states
            .get(usize::from(self.state))
            .is_some_and(State::ends);
        (!ends).then_some(Error::Unfinished)
    }
}

/// Whether one of `steps` takes `symbol`.
fn taken(steps: &'static [Step], symbol: u32) -> bool {
    State::ending(steps).next(symbol).is_some()
}

#[cfg(test)]
mod tests {
    import_stdlib!();

    use super::*;

    /// A label of letters and digits, hyphens within it, at most `run` long,
    /// two or more joined by dots.
    const DOMAIN: Rule = {
        const FIRST: &[Step] = &[
            Step::chars('0', '9', 1),
            Step::chars('A', 'Z', 1),
            Step::chars('a', 'z', 1),
        ];
        const REST: &[Step] = &[
            Step::chars('0', '9', 4),
            Step::chars('A', 'Z', 4),
            Step::chars('a', 'z', 4),
        ];
        Rule::new(&[
            State::open(FIRST),
            State::open(&[
                Step::chars('-', '-', 2),
                Step::chars('.', '.', 3),
                Step::chars('0', '9', 1),
                Step::chars('A', 'Z', 1),
                Step::chars('a', 'z', 1),
            ]),
            State::open(&[
                Step::chars('-', '-', 2),
                Step::chars('0', '9', 1),
                Step::chars('A', 'Z', 1),
                Step::chars('a', 'z', 1),
            ]),
            State::open(REST),
            State::ending(&[
                Step::chars('-', '-', 5),
                Step::chars('.', '.', 3),
                Step::chars('0', '9', 4),
                Step::chars('A', 'Z', 4),
                Step::chars('a', 'z', 4),
            ]),
            State::open(&[
                Step::chars('-', '-', 5),
                Step::chars('0', '9', 4),
                Step::chars('A', 'Z', 4),
                Step::chars('a', 'z', 4),
            ]),
        ])
        .length(1, 40)
        .run(&[Step::chars('.', '.', 0)], 8)
    };

    /// `text` under `rule`, in windows of `width` code points.
    fn windowed(rule: &Rule, text: &str, width: usize) -> Option<Error> {
        let symbols: Vec<u32> = text.chars().map(u32::from).collect();
        let mut walk = Walk::START;
        for window in symbols.chunks(width) {
            match walk.over(rule, window.iter().copied()) {
                Ok(next) => walk = next,
                Err(refusal) => return Some(refusal),
            }
        }
        walk.end_refused(rule)
    }

    /// Every way a value of the rule can fail is refused by its own name, and
    /// alike whatever window its symbols arrive in.
    #[test]
    fn a_walk_refuses_alike_in_any_window() {
        for (text, refusal) in [
            ("a.b", None),
            ("zip.scope-1.x", None),
            ("abcdefgh.abcdefgh", None),
            ("", Some("Unfinished")),
            ("a", Some("Unfinished")),
            ("a.", Some("Unfinished")),
            ("a.b-", Some("Unfinished")),
            (".a", Some("OutsideRule(46)")),
            ("a..b", Some("OutsideRule(46)")),
            ("-a.b", Some("OutsideRule(45)")),
            ("a-.b", Some("OutsideRule(46)")),
            ("a.\u{e9}", Some("OutsideRule(233)")),
            ("abcdefghi.a", Some("RunTooLong { max: 8 }")),
            ("a.abcdefghi", Some("RunTooLong { max: 8 }")),
        ] {
            for width in 1..=18 {
                let found = windowed(&DOMAIN, text, width).map(|error| format!("{error:?}"));
                assert_eq!(found.as_deref(), refusal, "{text:?} by {width}");
            }
        }
    }

    /// A state's ranges are looked up exactly: each edge taken, the symbols
    /// just past it not.
    #[test]
    fn every_range_edge_is_looked_up_exactly() {
        const STEPS: State = State::ending(&[
            Step::bytes(1, 1, 0),
            Step::bytes(3, 5, 1),
            Step::bytes(6, 0xFF, 2),
        ]);
        for (symbol, next) in [
            (0, None),
            (1, Some(0)),
            (2, None),
            (3, Some(1)),
            (5, Some(1)),
            (6, Some(2)),
            (0xFF, Some(2)),
            (0x100, None),
        ] {
            assert_eq!(STEPS.next(symbol), next, "{symbol}");
        }
    }

    /// Reachability in both directions, over a machine with a dead end and an
    /// island, each found.
    #[test]
    fn unreachable_and_unfinishing_states_are_found() {
        const MACHINE: &[State] = &[
            State::open(&[Step::chars('a', 'a', 1), Step::chars('b', 'b', 2)]),
            State::ending(&[]),
            State::open(&[Step::chars('a', 'a', 2)]),
            State::ending(&[Step::chars('a', 'a', 1)]),
        ];
        assert_eq!(reached(MACHINE), 0b0111);
        assert_eq!(finishing(MACHINE), 0b1011);
        assert_eq!(size_of::<Walk>(), 8);
    }
}
