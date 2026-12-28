//! The stepped check of a validated document against a type's schema: one
//! engine over static rules ([`Rule`]), never code generated per type.
//!
//! Its state is the node being checked and a governed stack of one frame per
//! open container, so it pauses at any unit, resumes at that node, and never
//! uses the native stack for the input's nesting. A frame holds a position
//! among its container's children, never the children, so the stack follows
//! the input's depth and not its width. Tags, options and governed boxes open
//! no frame.
//!
//! Every unit is admitted before anything moves, so a refused one is retried
//! alone and no admitted work is repeated. The rules refuse what typed
//! construction refuses, in its order: a record's required field is missing
//! as soon as a later key is met (`in_place/fields.rs`, `Allocate`), and a
//! negative discriminant is out of range (`in_place/enumeration.rs`).
use super::{big_integer, wrong};
use crate::Error;
use crate::bounded::boundary::{Bound, Predicate};
use crate::bounded::decode::construction::in_place::checked::{Windows, windows_work};
use crate::bounded::decode::construction::reclamation;
use crate::bounded::decode::storage::{Element, Storage};
use crate::bounded::decode::{ConstructResult, DecodeError, Kind, Node};
use crate::bounded::{
    Allocator, BoundedError, BoundedResult, Caller, Origin, ResourceBound, Unit, WriteWork, add,
    mul, storage_growth, widen,
};
use crate::rule::Walk;
use core::mem::size_of;

/// Reading one node and the constant part of its rule: one value.
const VISIT: Unit<Caller> = Unit::new(Caller, 1, 0);

/// Moving an open container to its next child, or closing it: one value.
const ADVANCE: Unit<Caller> = Unit::new(Caller, 1, 0);

/// A type's rule, named by a function: a recursive type's rule names itself
/// without a constant that depends on its own value.
pub type RuleOf = fn() -> Rule;

/// What the check of one node accepts ([`super::Project::rule`]).
#[derive(Clone, Copy)]
pub enum Rule {
    /// A node decided by its kind alone, in constant work.
    Leaf(fn(Kind<'_>) -> Result<(), Error>),
    /// A minimal big integer: an integer, or a bignum's tag and byte string.
    BigInteger,
    /// A text under a checked text's rule, a window per unit.
    Text(Windows),
    /// `null`, or the payload.
    Optional(RuleOf),
    /// A governed box: its payload, never `null`, at most `levels` boxes on
    /// the path from the root.
    Boxed { levels: usize, payload: RuleOf },
    /// The value under one tag.
    Tagged { tag: u64, value: RuleOf },
    /// An array, of exactly `count` elements when given.
    Sequence {
        count: Option<usize>,
        element: RuleOf,
    },
    /// A map of any entries.
    Map { key: RuleOf, value: RuleOf },
    /// A map of named fields.
    Record(&'static Fields),
    /// An enum: a unit variant's bare discriminant, or an array of a
    /// discriminant and its payload.
    Variants(&'static [Variant]),
}

/// One field of a record.
pub struct Field {
    key: u64,
    required: bool,
    /// The required fields of lesser keys: how many have been found when
    /// this one is, unless one of them is absent.
    before: u32,
    rule: RuleOf,
}

impl Field {
    /// The field `key`, `before` required fields having lesser keys.
    pub const fn new(key: u64, required: bool, before: u32, rule: RuleOf) -> Self {
        Self {
            key,
            required,
            before,
            rule,
        }
    }
}

/// A record's fields in ascending key order. A checked map's keys are
/// distinct and its unsigned keys ascend, so the count of required fields
/// found so far is all a check keeps to know that one is missing.
pub struct Fields {
    fields: &'static [Field],
    required: u32,
    closed: bool,
}

impl Fields {
    /// The fields of a record, `closed` when a key none of them names is
    /// refused. Evaluated in a constant: fields out of order, or miscounted,
    /// do not compile.
    pub const fn new(fields: &'static [Field], closed: bool) -> Self {
        let mut required = 0;
        let mut at = 0;
        while at < fields.len() {
            assert!(
                at == 0 || fields[at - 1].key < fields[at].key,
                "a record's keys ascend"
            );
            assert!(
                fields[at].before == required,
                "a field counts the required fields before it"
            );
            if fields[at].required {
                required += 1;
            }
            at += 1;
        }
        Self {
            fields,
            required,
            closed,
        }
    }

    /// The field of `key`, by one binary search of the schema's constant.
    fn find(&self, key: u64) -> Option<&'static Field> {
        let fields = self.fields;
        fields
            .binary_search_by_key(&key, |field| field.key)
            .ok()
            .and_then(|at| fields.get(at))
    }
}

/// One variant of an enum: its discriminant and its payload.
pub struct Variant {
    discriminant: u64,
    payload: Payload,
}

/// A variant's payload after its discriminant.
#[derive(Clone, Copy)]
pub enum Payload {
    /// None: the discriminant stands alone, in no array.
    Unit,
    /// One node per rule, in order.
    Tuple(&'static [RuleOf]),
    /// One map of named fields.
    Named(&'static Fields),
}

impl Variant {
    pub const fn new(discriminant: u64, payload: Payload) -> Self {
        Self {
            discriminant,
            payload,
        }
    }
}

/// The node to check next, under its rule, `boxes` governed boxes above it,
/// the first `checked` bytes of its text checked, leaving that rule at
/// `walk`.
#[derive(Clone, Copy)]
struct Pending {
    node: usize,
    rule: Rule,
    boxes: usize,
    checked: usize,
    walk: Walk,
}

/// One open container: its next child and its end, by node index, the
/// governed boxes above its children, and what its children are checked as.
#[derive(Clone, Copy)]
struct Frame {
    next: usize,
    end: usize,
    boxes: usize,
    open: Open,
}

impl Element for Frame {}

#[derive(Clone, Copy)]
enum Open {
    Elements(RuleOf),
    Key {
        key: RuleOf,
        value: RuleOf,
    },
    Value {
        key: RuleOf,
        value: RuleOf,
    },
    /// A record's entries, `found` of its required fields among those read.
    Fields {
        fields: &'static Fields,
        found: u32,
    },
    /// A tuple variant's rules not yet checked.
    Payload(&'static [RuleOf]),
}

/// What reading a node leads to.
enum Read {
    Accepted,
    Child(Pending),
    Container(Frame),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Check,
    /// Every node accepted: the emptied stack is released.
    Release,
    Done,
}

/// A retained check of one node's subtree, its stack held with permits of
/// `P` and credit of `O`. Dropped at any unit, it releases its stack.
pub struct Check<P, O: Origin> {
    pending: Option<Pending>,
    frames: Storage<Frame, P, O>,
    stage: Stage,
}

/// The node `index` of `document`'s arena.
fn node_at<'d, 'a, R>(
    document: Node<'d, 'a>,
    index: usize,
) -> Result<Node<'d, 'a>, DecodeError<R>> {
    if document.entries.get(index).is_none() {
        return Err(BoundedError::PlanMismatch.into());
    }
    Ok(Node { index, ..document })
}

/// The index past `node`'s subtree.
fn after(node: Node<'_, '_>) -> usize {
    node.entries[node.index].next
}

impl<P, O: Origin> Check<P, O> {
    /// A check of `node`'s subtree under `rule`. Nothing is read or acquired
    /// until its first step.
    pub fn new(node: Node<'_, '_>, rule: Rule) -> Self {
        Self::at(node.index, rule)
    }

    /// A check of a document's root under `rule`, before its parse.
    pub(crate) fn root(rule: Rule) -> Self {
        Self::at(0, rule)
    }

    fn at(node: usize, rule: Rule) -> Self {
        Self {
            pending: Some(Pending {
                node,
                rule,
                boxes: 0,
                checked: 0,
                walk: Walk::START,
            }),
            frames: Storage::new(),
            stage: Stage::Check,
        }
    }

    /// One unit of the check, over any node of the document it began in:
    /// true once every node is accepted and the stack released.
    ///
    /// # Errors
    /// The policy's refusal, which changes nothing; or the input's refusal,
    /// after which only [`Self::reclaim_step`] continues.
    pub fn step<A: Allocator<Permit = P, Origin = O>>(
        &mut self,
        document: Node<'_, '_>,
        a: &mut A,
    ) -> ConstructResult<bool, A> {
        match self.stage {
            Stage::Check => {}
            Stage::Release => {
                let frames = &mut self.frames;
                let released =
                    reclamation::with_cleanup(a, |cleanup| frames.reclaim_copy_step(cleanup))?;
                if released {
                    self.stage = Stage::Done;
                }
                return Ok(released);
            }
            Stage::Done => return Err(BoundedError::PlanMismatch.into()),
        }
        match self.pending {
            Some(pending) => self.visit(document, pending, a)?,
            None => self.advance(document, a)?,
        }
        Ok(false)
    }

    /// One unit of a cancelled or failed check's cleanup, admitted as
    /// cleanup; true once its stack is released. No step continues it.
    pub fn reclaim_step<A: Allocator<Permit = P, Origin = O>>(
        &mut self,
        a: &mut A,
    ) -> BoundedResult<bool, A> {
        self.pending = None;
        self.stage = Stage::Done;
        let frames = &mut self.frames;
        reclamation::with_cleanup(a, |cleanup| frames.reclaim_copy_step(cleanup))
    }

    /// Check the pending node: one unit for the whole of a constant rule, a
    /// window of a text, or one unit of the stack's growth.
    fn visit<A: Allocator<Permit = P, Origin = O>>(
        &mut self,
        document: Node<'_, '_>,
        pending: Pending,
        a: &mut A,
    ) -> ConstructResult<(), A> {
        let node = node_at(document, pending.node)?;
        let (rule, boxes) = match payload(node.kind(), pending, a) {
            Ok(payload) => payload,
            Err(refusal) => {
                VISIT.admit(a)?;
                return Err(refusal);
            }
        };
        if let Some(Rule::Text(windows)) = rule
            && let Some(source) = windows.source(node.kind())
        {
            let (checked, walk) = windows.check(source, pending.checked, pending.walk, a)?;
            self.pending = (checked != source.bytes().len()).then_some(Pending {
                checked,
                walk,
                ..pending
            });
            return Ok(());
        }
        let read = match rule {
            Some(rule) => read(node, rule, boxes),
            None => Ok(Read::Accepted),
        };
        match read {
            Ok(Read::Container(frame)) => {
                let Some(spare) = self.frames.reserve_step(usize::MAX, a)? else {
                    return Ok(());
                };
                VISIT.admit(a)?;
                spare.push(frame);
                self.pending = None;
            }
            Ok(Read::Child(child)) => {
                VISIT.admit(a)?;
                self.pending = Some(child);
            }
            Ok(Read::Accepted) => {
                VISIT.admit(a)?;
                self.pending = None;
            }
            Err(refusal) => {
                VISIT.admit(a)?;
                return Err(refusal);
            }
        }
        Ok(())
    }

    /// Move the innermost container to its next child, or close it; with
    /// none open, the check has accepted every node.
    fn advance<A: Allocator<Permit = P, Origin = O>>(
        &mut self,
        document: Node<'_, '_>,
        a: &mut A,
    ) -> ConstructResult<(), A> {
        let Some(frames) = self.frames.settle_step(a)? else {
            return Ok(());
        };
        ADVANCE.admit(a)?;
        let Some(frame) = frames.as_mut_slice().last_mut() else {
            self.stage = Stage::Release;
            return Ok(());
        };
        if frame.next == frame.end {
            if let Open::Fields { fields, found } = frame.open
                && found != fields.required
            {
                return Err(DecodeError::Invalid(Error::MissingMapKey));
            }
            frames.pop();
            return Ok(());
        }
        let node = node_at(document, frame.next)?;
        let (node, rule) = match frame.open {
            Open::Elements(element) => (node, element),
            Open::Key { key, value } => {
                frame.open = Open::Value { key, value };
                (node, key)
            }
            Open::Value { key, value } => {
                frame.open = Open::Key { key, value };
                (node, value)
            }
            Open::Payload(rules) => {
                let (rule, rest) = rules.split_first().ok_or(BoundedError::PlanMismatch)?;
                frame.open = Open::Payload(rest);
                (node, *rule)
            }
            Open::Fields { fields, found } => {
                let value = node_at(document, after(node))?;
                let field = match node.kind() {
                    Kind::Unsigned(key) => fields.find(key),
                    _ => None,
                };
                let Some(field) = field else {
                    if fields.closed {
                        return Err(DecodeError::Invalid(Error::UnknownMapKey));
                    }
                    // An open record's unknown key: skipped with its value.
                    frame.next = after(value);
                    return Ok(());
                };
                if field.before != found {
                    return Err(DecodeError::Invalid(Error::MissingMapKey));
                }
                frame.open = Open::Fields {
                    fields,
                    found: found + u32::from(field.required),
                };
                (value, field.rule)
            }
        };
        frame.next = after(node);
        self.pending = Some(Pending {
            node: node.index,
            rule: rule(),
            boxes: frame.boxes,
            checked: 0,
            walk: Walk::START,
        });
        Ok(())
    }
}

/// The rule under `pending`'s options and governed boxes, and the boxes then
/// on its path; no rule for an absent option. The type nests finitely many
/// but through a box, whose levels end the loop.
fn payload<A: Allocator>(
    kind: Kind<'_>,
    pending: Pending,
    a: &mut A,
) -> ConstructResult<(Option<Rule>, usize), A> {
    let Pending {
        mut rule,
        mut boxes,
        ..
    } = pending;
    loop {
        match rule {
            Rule::Optional(_) if matches!(kind, Kind::Null) => return Ok((None, boxes)),
            Rule::Optional(payload) => rule = payload(),
            Rule::Boxed { .. } if matches!(kind, Kind::Null) => return Err(wrong()),
            Rule::Boxed { levels, payload } => {
                if Bound::new(Predicate::DispatchDepth, levels).reached(a, boxes) {
                    return Err(DecodeError::DepthLimit { limit: levels });
                }
                boxes += 1;
                rule = payload();
            }
            rule => return Ok((Some(rule), boxes)),
        }
    }
}

/// `node` read under `rule`, which is no option and no box: constant work,
/// over the node and at most its first child.
fn read<R>(node: Node<'_, '_>, rule: Rule, boxes: usize) -> Result<Read, DecodeError<R>> {
    let kind = node.kind();
    let first = node.index + 1;
    let container = |next, open| {
        Ok(Read::Container(Frame {
            next,
            end: after(node),
            boxes,
            open,
        }))
    };
    let child = |node, rule| {
        Ok(Read::Child(Pending {
            node,
            rule,
            boxes,
            checked: 0,
            walk: Walk::START,
        }))
    };
    match (rule, kind) {
        (Rule::Leaf(check), _) => check(kind)
            .map(|()| Read::Accepted)
            .map_err(DecodeError::Invalid),
        (Rule::BigInteger, _) => {
            let content = match kind {
                Kind::Tagged(_) => node.children().next().map(Node::kind),
                _ => None,
            };
            big_integer(kind, content).map(|_| Read::Accepted)
        }
        (Rule::Tagged { tag, value }, Kind::Tagged(found)) => {
            if found != tag {
                return Err(DecodeError::Invalid(Error::WrongTag(
                    crate::Tag::with_value(tag),
                    crate::Tag::with_value(found),
                )));
            }
            child(first, value())
        }
        (Rule::Sequence { count, element }, Kind::Array(found)) => {
            let found = usize::try_from(found).map_err(|_| BoundedError::Overflow)?;
            if count.is_some_and(|count| count != found) {
                return Err(wrong());
            }
            container(first, Open::Elements(element))
        }
        (Rule::Map { key, value }, Kind::Map(_)) => container(first, Open::Key { key, value }),
        (Rule::Record(fields), Kind::Map(_)) => container(first, Open::Fields { fields, found: 0 }),
        (Rule::Variants(variants), Kind::Unsigned(discriminant)) => {
            match selected(variants, discriminant) {
                Some(Payload::Unit) => Ok(Read::Accepted),
                _ => Err(wrong()),
            }
        }
        (Rule::Variants(variants), Kind::Array(length)) => {
            let selector = node.children().next().ok_or_else(wrong)?;
            let discriminant = match selector.kind() {
                Kind::Unsigned(discriminant) => discriminant,
                Kind::Negative(_) => return Err(DecodeError::Invalid(Error::OutOfRange)),
                _ => return Err(wrong()),
            };
            match selected(variants, discriminant) {
                Some(Payload::Tuple(rules)) if length == rules.len() as u64 + 1 => {
                    container(after(selector), Open::Payload(rules))
                }
                Some(Payload::Named(fields)) if length == 2 => {
                    child(after(selector), Rule::Record(fields))
                }
                _ => Err(wrong()),
            }
        }
        _ => Err(wrong()),
    }
}

/// The payload of the variant of `discriminant`, among the schema's.
fn selected(variants: &'static [Variant], discriminant: u64) -> Option<Payload> {
    variants
        .iter()
        .find(|variant| variant.discriminant == discriminant)
        .map(|variant| variant.payload)
}

/// The [`ResourceBound`] of a [`Check`] of a document of at most `input`
/// bytes nested at most `max_depth` deep, from its first step to its
/// acceptance or to any refusal and the cleanup after it, whatever its rule.
///
/// Such a document has at most `input` nodes. Each is read in one unit, or in
/// a text's windows, the first in place of that unit; each is moved to in at
/// most one, and closed in at most one; one more finds none open. The stack
/// holds a frame per open container, an empty one at the deepest level
/// included, and one more slot than it uses.
///
/// # Errors
/// [`BoundedError::Overflow`] when a quantity does not fit in `u64`.
pub fn check_bound<P, O: Origin, R>(
    input: u64,
    max_depth: usize,
) -> Result<ResourceBound, BoundedError<R>> {
    let overflow = || BoundedError::Overflow;
    let frames = add(widen(max_depth)?.min(input), 2)?;
    let (growth, growing) = storage_growth::<R>(frames, widen(size_of::<Frame>())?)?;
    let work = WriteWork::checked_sequence(&[
        VISIT.times(input)?,
        ADVANCE.times(add(mul(input, 2)?, 1)?)?,
        windows_work(input)?,
        growing,
        growth.released()?,
        // The emptied stack's release, or a cancelled one's cleanup.
        Storage::<Frame, P, O>::element_work(frames)?,
        Storage::<Frame, P, O>::cleanup_work(true)?,
        Storage::<Frame, P, O>::step_work(1)?,
    ])
    .ok_or_else(overflow)?;
    ResourceBound::of_work(work)
        .checked_add(ResourceBound {
            allocated: growth.allocated,
            peak: growth.peak,
            retained: growth.held,
            ..ResourceBound::default()
        })
        .and_then(|held| held.checked_followed_by(ResourceBound::default()))
        .ok_or_else(overflow)
}

#[cfg(test)]
mod tests {
    use super::super::Project;
    use super::*;
    use crate::bounded::decode::decode;
    use crate::bounded::{Family, Limits, Reservation};
    use crate::{AsciiText, CBOR};
    extern crate alloc;
    use alloc::string::String;
    use alloc::vec::Vec;

    /// What a check of `wire` under `T` came to: its refusal rendered, if it
    /// refused, and the work it admitted.
    type Checked = (Option<String>, WriteWork);

    /// `wire` checked as a `T`, each admission refused once first when
    /// `refusing`, within the check's bound; everything is released.
    fn checked<T: Project>(wire: &[u8], refusing: bool) -> Checked {
        let document = decode(wire, usize::MAX, &mut Limits::unlimited()).unwrap();
        let bound = check_bound::<Reservation, Family, ()>(wire.len() as u64, usize::MAX).unwrap();
        let mut a = Limits::unlimited();
        if refusing {
            a = a.refusing_each();
        }
        let allowed = a.allowed::<()>(bound.steps::<()>().unwrap()).unwrap();
        let mut check = Check::<Reservation, Family>::new(document.root(), T::rule());
        let mut refusal = None;
        crate::bounded::within_steps("a check", allowed, || {
            if refusal.is_some() {
                return match check.reclaim_step(&mut a) {
                    Ok(true) => core::ops::ControlFlow::Break(()),
                    Ok(false) | Err(BoundedError::Refused(_)) => {
                        core::ops::ControlFlow::Continue(())
                    }
                    Err(error) => panic!("cleanup failed: {error:?}"),
                };
            }
            match check.step(document.root(), &mut a) {
                Ok(true) => core::ops::ControlFlow::Break(()),
                Ok(false) | Err(DecodeError::Resource(BoundedError::Refused(_))) => {
                    core::ops::ControlFlow::Continue(())
                }
                Err(error) => {
                    refusal = Some(alloc::format!("{error:?}"));
                    core::ops::ControlFlow::Continue(())
                }
            }
        });
        assert_eq!(a.live_bytes(), 0, "the stack is released");
        assert!(bound.covers(a.used(), a.requested_bytes(), a.peak_bytes(), 0));
        (refusal, a.used())
    }

    /// A check refused once at every admission comes to the same result, and
    /// admits the same work, as one never refused: nothing is repeated.
    #[test]
    fn a_check_refused_at_every_unit_repeats_nothing() {
        fn same<T: Project>(value: impl Into<CBOR>, accepted: bool) {
            let wire = value.into().to_cbor_data();
            let whole = checked::<T>(&wire, false);
            assert_eq!(whole.0.is_none(), accepted, "{whole:?}");
            assert_eq!(checked::<T>(&wire, true), whole);
        }
        same::<u64>(7u64, true);
        same::<Vec<Vec<u64>>>(CBOR::from(alloc::vec![alloc::vec![1u64; 9]; 9]), true);
        same::<Vec<Option<AsciiText>>>(
            CBOR::from(alloc::vec![
                CBOR::from("x".repeat(200).as_str()),
                CBOR::null()
            ]),
            true,
        );
        same::<Vec<u8>>(CBOR::from(alloc::vec![1u64, 2, 256]), false);
        same::<[u64; 2]>(CBOR::from(alloc::vec![1u64]), false);
    }

    /// The stack follows nesting, not width: a flat array of any length holds
    /// one frame.
    #[test]
    fn a_wide_array_holds_one_frame() {
        let wire = CBOR::from(alloc::vec![0u64; 1000]).to_cbor_data();
        let document = decode(&wire, 1, &mut Limits::unlimited()).unwrap();
        let bound = check_bound::<Reservation, Family, ()>(wire.len() as u64, 1).unwrap();
        let mut a = Limits::unlimited();
        let mut check = Check::<Reservation, Family>::new(document.root(), Vec::<u64>::rule());
        crate::bounded::within("a wide array's check", bound, || {
            if check.step(document.root(), &mut a).unwrap() {
                return core::ops::ControlFlow::Break(());
            }
            assert!(check.frames.len() <= 1);
            core::ops::ControlFlow::Continue(())
        });
        assert_eq!(a.live_bytes(), 0);
    }

    /// Dropped at any unit, a check releases its stack.
    #[test]
    fn a_check_dropped_at_any_unit_releases_its_stack() {
        let wire = CBOR::from(alloc::vec![alloc::vec![1u64, 2], alloc::vec![3u64]]).to_cbor_data();
        let document = decode(&wire, 2, &mut Limits::unlimited()).unwrap();
        let steps = check_bound::<Reservation, Family, ()>(wire.len() as u64, 2)
            .unwrap()
            .steps::<()>()
            .unwrap();
        for cut in 0..=steps {
            let mut a = Limits::unlimited();
            let mut check =
                Check::<Reservation, Family>::new(document.root(), Vec::<Vec<u64>>::rule());
            let done = (0..cut).any(|_| check.step(document.root(), &mut a).unwrap());
            drop(check);
            assert_eq!(a.live_bytes(), 0, "cut {cut}");
            if done {
                return;
            }
        }
        panic!("the check was not done within its bound of {steps} steps");
    }
}
