//! Copying a value whose storage may be refused ([`TryClone`]).
//!
//! A decoded value stays with the owner it is accounted to and is lent. What
//! must outlive that owner, or be changed, is a copy in storage of its own.
//! `Clone` aborts the process where that storage is refused; this reports it.
//!
//! Each carrier states its copy beside its fields, and
//! [`CBORTryClone`](crate::CBORTryClone) generates a derived type's from its
//! schema, so no application writes one. A carrier with one holder
//! (`Protected`) has none, and so neither has any type that holds it.
extern crate alloc;
use alloc::string::String;
use alloc::vec::Vec;

pub use alloc::collections::TryReserveError;

/// A copy in storage of its own, or the refusal of that storage.
///
/// ```
/// use dcbor::TryClone;
/// # fn main() -> Result<(), dcbor::TryReserveError> {
/// let names = vec![String::from("a"), String::from("b")];
/// let copy = names.try_clone()?;
/// assert_eq!(copy, names);
/// assert_ne!(copy[0].as_ptr(), names[0].as_ptr());
/// # Ok(())
/// # }
/// ```
///
/// A secret has one holder, so a type holding one has no copy:
///
/// ```compile_fail,E0277
/// use dcbor::TryClone;
/// use dcbor::bounded::decode::construction::in_place::{Protected, ProtectedStorage};
/// fn copy<S: ProtectedStorage>(secrets: &Vec<Protected<S>>) {
///     let _ = secrets.try_clone();
///     fn copies<T: TryClone>(_: &T) {}
///     copies(secrets);
/// }
/// ```
pub trait TryClone: Sized {
    /// The copy.
    ///
    /// # Errors
    /// An allocation was refused. Whatever was already copied is released
    /// and `self` is unchanged.
    fn try_clone(&self) -> Result<Self, TryReserveError>;
}

/// Values that hold no storage: the copy is the value.
macro_rules! inline {
    ($($ty:ty),* $(,)?) => {$(
        impl TryClone for $ty {
            fn try_clone(&self) -> Result<Self, TryReserveError> {
                Ok(*self)
            }
        }
    )*};
}
inline!(
    u8,
    u16,
    u32,
    u64,
    usize,
    i8,
    i16,
    i32,
    i64,
    f32,
    f64,
    bool,
    ()
);

macro_rules! ranged {
    ($($ranged:ident => $integer:ty),* $(,)?) => {$(
        impl<const MIN: $integer, const MAX: $integer> TryClone
            for deranged::$ranged<MIN, MAX>
        {
            fn try_clone(&self) -> Result<Self, TryReserveError> {
                Ok(*self)
            }
        }
    )*};
}
crate::ranged::ranged_integers!(ranged);

impl TryClone for String {
    fn try_clone(&self) -> Result<Self, TryReserveError> {
        let mut copy = String::new();
        copy.try_reserve_exact(self.len())?;
        copy.push_str(self);
        Ok(copy)
    }
}

/// One allocation of the elements' exact count, then each element's own.
impl<T: TryClone> TryClone for Vec<T> {
    fn try_clone(&self) -> Result<Self, TryReserveError> {
        let mut copy = Vec::new();
        copy.try_reserve_exact(self.len())?;
        for element in self {
            copy.push(element.try_clone()?);
        }
        Ok(copy)
    }
}

impl<T: TryClone> TryClone for Option<T> {
    fn try_clone(&self) -> Result<Self, TryReserveError> {
        self.as_ref().map(T::try_clone).transpose()
    }
}

/// The elements in order; the first refusal ends the copying.
impl<T: TryClone, const N: usize> TryClone for [T; N] {
    fn try_clone(&self) -> Result<Self, TryReserveError> {
        let mut refused = None;
        let copies = self.each_ref().map(|element| {
            if refused.is_some() {
                return None;
            }
            element
                .try_clone()
                .map_err(|refusal| refused = Some(refusal))
                .ok()
        });
        match refused {
            Some(refusal) => Err(refusal),
            None => Ok(copies.map(|copy| copy.expect("no element was refused"))),
        }
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;

    /// Counts the copies that live, and refuses the one numbered `refused`.
    struct Counted {
        live: Rc<Cell<usize>>,
        copies: Rc<Cell<usize>>,
        refused: usize,
    }

    impl Counted {
        fn new(refused: usize) -> Self {
            Self {
                live: Rc::new(Cell::new(1)),
                copies: Rc::default(),
                refused,
            }
        }
    }

    impl TryClone for Counted {
        fn try_clone(&self) -> Result<Self, TryReserveError> {
            let copy = self.copies.get();
            self.copies.set(copy + 1);
            if copy == self.refused {
                Vec::<u8>::new().try_reserve_exact(usize::MAX)?;
            }
            self.live.set(self.live.get() + 1);
            Ok(Self {
                live: Rc::clone(&self.live),
                copies: Rc::clone(&self.copies),
                refused: self.refused,
            })
        }
    }

    impl Drop for Counted {
        fn drop(&mut self) {
            self.live.set(self.live.get() - 1);
        }
    }

    /// A refusal part way releases what was copied, copies nothing more and
    /// leaves the source as it was.
    #[test]
    fn a_refusal_releases_the_copies_before_it() {
        for refused in 0..3 {
            let first = Counted::new(refused);
            let (live, copies) = (Rc::clone(&first.live), Rc::clone(&first.copies));
            // Three elements sharing the counters: the source itself is one.
            let share = |of: &Counted| {
                of.live.set(of.live.get() + 1);
                Counted {
                    live: Rc::clone(&of.live),
                    copies: Rc::clone(&of.copies),
                    refused,
                }
            };
            let (second, third) = (share(&first), share(&first));
            let array = [first, second, third];
            assert!(array.try_clone().is_err());
            assert_eq!((live.get(), copies.get()), (3, refused + 1));
            copies.set(0);
            let list = Vec::from(array);
            assert!(list.try_clone().is_err());
            assert_eq!((live.get(), copies.get()), (3, refused + 1));
            copies.set(4);
            assert_eq!(list.try_clone().map(|copy| copy.len()).ok(), Some(3));
            assert_eq!(live.get(), 3);
        }
    }

    /// A copy shares no storage and takes no more than it needs.
    #[test]
    fn a_copy_has_exact_storage_of_its_own() {
        let mut source = Vec::with_capacity(8);
        source.push(Some(String::from("a")));
        source.push(None);
        let copy = source.try_clone().unwrap();
        assert_eq!(copy, source);
        assert_eq!(copy.capacity(), 2);
        let (Some(from), Some(to)) = (&source[0], &copy[0]) else {
            panic!("the present option was lost");
        };
        assert_ne!(from.as_ptr(), to.as_ptr());
        assert_eq!([1u8, 2].try_clone().unwrap(), [1, 2]);
    }

    /// Every shape the derive takes: optional fields, a newtype, a unit
    /// struct, a generic record, and each kind of variant.
    #[cfg(feature = "derive")]
    #[test]
    fn a_derived_copy_covers_every_shape() {
        use crate::CBORTryClone;

        #[derive(Debug, PartialEq, CBORTryClone)]
        struct Record<T> {
            #[cbor(n = 0)]
            name: T,
            #[cbor(n = 1)]
            note: Option<String>,
        }
        #[derive(Debug, PartialEq, CBORTryClone)]
        struct Wrapped(Vec<String>);
        #[derive(Debug, PartialEq, CBORTryClone)]
        struct Nothing;
        #[derive(Debug, PartialEq, CBORTryClone)]
        enum Choice {
            #[cbor(n = 0)]
            Bare,
            #[cbor(n = 1)]
            Tuple(String, Nothing),
            #[cbor(n = 2)]
            Named {
                #[cbor(n = 0)]
                inner: Record<Wrapped>,
            },
        }
        let choices = || {
            [
                Choice::Bare,
                Choice::Tuple(String::from("t"), Nothing),
                Choice::Named {
                    inner: Record {
                        name: Wrapped(vec![String::from("w")]),
                        note: Some(String::from("n")),
                    },
                },
            ]
        };
        let source = choices();
        let copy = source.try_clone().unwrap();
        assert_eq!(copy, source);
        let (Choice::Named { inner: from }, Choice::Named { inner: to }) = (&source[2], &copy[2])
        else {
            panic!("the variant changed");
        };
        assert_ne!(from.name.0[0].as_ptr(), to.name.0[0].as_ptr());
        drop(source);
        assert_eq!(copy, choices());
    }
}
