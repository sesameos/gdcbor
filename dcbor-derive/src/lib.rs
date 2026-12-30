//! Derive macros for dcbor `CBOREncodable`, `CBORDecodable`, and the
//! bounded encoding and decoding.
//!
//! Every derive parses its input once into a validated `Schema`: field
//! keys, variant discriminants, optional fields, newtype and unit shapes,
//! and the type's tag. Duplicate field keys within one map and duplicate
//! discriminants within one enum are compile errors. Each derive generates
//! from that schema, so the symbolic encoding (`dcbor::CBOREncodable`), the
//! symbolic decoding (`TryFrom<CBOR> for T`) and the bounded encoding
//! (`dcbor::bounded::encoding::Schema`) take every representation decision
//! from one definition.
//!
//! The symbolic encoding is fallible: every field is encoded through its own
//! `CBOREncodable`, and a field that does not encode (a host map whose keys
//! collide after numeric reduction or NFC, at any depth) refuses the whole
//! record with that field's error, propagated, never discarded and never a
//! panic. No field type needs `Clone`: fields are encoded by reference.
//!
//! # Struct encoding
//!
//! Structs are encoded as CBOR maps with integer keys for compactness.
//! Each field must have a `#[cbor(n = N)]` attribute specifying its key.
//! Fields of type `Option<T>` are omitted from the map when `None`.
//! Decoding refuses a required field's absence (`MissingMapKey`) and a
//! present field of another type, an optional one included (its error,
//! never `None`), and refuses unknown keys unless the record explicitly
//! declares `#[cbor(open)]`. Each field's value is moved out of the decoded map into
//! its conversion, never copied.
//!
//! ```
//! use dcbor::prelude::*;
//! use dcbor_derive::{CBOREncodable, CBORDecodable};
//!
//! #[derive(CBOREncodable, CBORDecodable)]
//! struct Person {
//!     #[cbor(n = 0)]
//!     name: String,
//!     #[cbor(n = 1)]
//!     age: u8,
//!     #[cbor(n = 2)]
//!     email: Option<String>,
//! }
//!
//! let person = Person { name: "Ada".into(), age: 37, email: None };
//! let bytes = person.encode_cbor_data().unwrap();
//! assert_eq!(bytes, [0xa2, 0x00, 0x63, b'A', b'd', b'a', 0x01, 0x18, 37]);
//! let decoded = Person::try_from(CBOR::try_from_data(bytes).unwrap()).unwrap();
//! assert_eq!(decoded.name, "Ada");
//! assert_eq!(decoded.age, 37);
//! assert_eq!(decoded.email, None);
//! ```
//!
//! A field whose value does not encode refuses the record:
//!
//! ```
//! use std::collections::BTreeMap;
//! use dcbor::prelude::*;
//! use dcbor_derive::CBOREncodable;
//!
//! #[derive(CBOREncodable)]
//! struct Labels {
//!     #[cbor(n = 0)]
//!     names: BTreeMap<String, u8>,
//! }
//!
//! // "\u{e9}" and "e\u{301}" are distinct Rust strings, one NFC key.
//! let names = BTreeMap::from([("\u{e9}".to_string(), 1), ("e\u{301}".to_string(), 2)]);
//! assert!(matches!(
//!     Labels { names }.encode_cbor(),
//!     Err(dcbor::Error::DuplicateMapKey)
//! ));
//! ```
//!
//! # Closed records
//!
//! Records and named variants are closed by default. `#[cbor(closed)]`
//! states this explicitly. A key no field names is refused as `UnknownMapKey` by
//! the symbolic decoder, by the bounded decoder in the step that searched
//! for it, and by the type's CDDL, which has no open member. A closed
//! record's wire profile is its fields' (`InPlace::WIRE`). `#[cbor(open)]`
//! admits arbitrary extensions in this type's own maps only. On a
//! type that decodes no map of its own, a newtype, a unit struct or an enum
//! of no named variant, the attribute is a compile error.
//!
//! ```
//! use dcbor::prelude::*;
//! use dcbor_derive::CBORDecodable;
//!
//! #[derive(CBORDecodable)]
//! #[cbor(closed)]
//! struct Config {
//!     #[cbor(n = 0)]
//!     version: u8,
//! }
//!
//! let mut map = Map::new();
//! map.insert(0u64, 1u64).unwrap();
//! assert_eq!(Config::try_from(CBOR::from(map.clone())).unwrap().version, 1);
//! map.insert(1u64, "unknown").unwrap();
//! assert!(matches!(
//!     Config::try_from(CBOR::from(map)),
//!     Err(dcbor::Error::UnknownMapKey)
//! ));
//! ```
//!
//! # Newtype structs
//!
//! Single-field tuple structs delegate to the inner type:
//!
//! ```
//! use dcbor::prelude::*;
//! use dcbor_derive::{CBOREncodable, CBORDecodable};
//! #[derive(CBOREncodable, CBORDecodable)]
//! struct Wrapper(String);
//!
//! let bytes = Wrapper("hello".into()).encode_cbor_data().unwrap();
//! assert_eq!(bytes, [0x65, b'h', b'e', b'l', b'l', b'o']);
//! let decoded = Wrapper::try_from(CBOR::try_from_data(bytes).unwrap()).unwrap();
//! assert_eq!(decoded.0, "hello");
//! ```
//!
//! The bounded decoding of a newtype is built in its field's own state, which
//! its public associated types name. So the field's type, and every type
//! named in it, is as public as the newtype. A type no caller should name is
//! declared `pub` in a private module:
//!
//! ```
//! # #[cfg(feature = "std")] {
//! mod storage {
//!     #[derive(dcbor_derive::CBORBoundedDecodable)]
//!     pub struct Unnamed(u64);
//! }
//! #[derive(dcbor_derive::CBORBoundedDecodable)]
//! pub struct Named(storage::Unnamed);
//! # }
//! ```
//!
//! ```compile_fail,E0446
//! #[derive(dcbor_derive::CBORBoundedDecodable)]
//! struct Private(u64);
//! #[derive(dcbor_derive::CBORBoundedDecodable)]
//! pub struct Named(Private);
//! # fn main() {}
//! ```
//!
//! # Enums
//!
//! Enums encode as CBOR arrays `[variant_index, ...fields]`.
//! Unit variants encode as a bare integer.
//! Tuple variants encode as `[variant_index, field0, field1, ...]`.
//! Struct variants encode as `[variant_index, {map of fields}]`.
//!
//! Use `#[cbor(n = N)]` on each variant to set the discriminant.
//!
//! ```
//! use dcbor::prelude::*;
//! use dcbor_derive::{CBOREncodable, CBORDecodable};
//! #[derive(CBOREncodable, CBORDecodable)]
//! enum Shape {
//!     #[cbor(n = 0)]
//!     Circle { #[cbor(n = 0)] radius: f64 },
//!     #[cbor(n = 1)]
//!     Rectangle {
//!         #[cbor(n = 0)] width: f64,
//!         #[cbor(n = 1)] height: f64,
//!     },
//!     #[cbor(n = 2)]
//!     Point,
//! }
//!
//! assert_eq!(Shape::Point.encode_cbor_data().unwrap(), [0x02]);
//! let bytes = Shape::Rectangle { width: 2.0, height: 3.0 }
//!     .encode_cbor_data()
//!     .unwrap();
//! assert_eq!(bytes, [0x82, 0x01, 0xa2, 0x00, 0x02, 0x01, 0x03]);
//! let decoded = Shape::try_from(CBOR::try_from_data(bytes).unwrap()).unwrap();
//! assert!(matches!(decoded, Shape::Rectangle { width: 2.0, height: 3.0 }));
//! ```
//!
//! # Tagged types
//!
//! Use `#[cbor(tag = N)]` on the type to generate `CBORTagged`,
//! `CBORTaggedEncodable`, and `CBORTaggedDecodable` implementations.
//! The `TryFrom<CBOR>` impl will expect and validate the tag. The
//! `CBOREncodable` encoding, and the bounded encoding (`CBORBoundedEncodable`),
//! emit the untagged value; the tagged form is
//! `CBORTaggedEncodable::tagged_cbor`, whose untagged part is the
//! `CBOREncodable` encoding, its failure propagated.
//!
//! ```
//! use dcbor::prelude::*;
//! use dcbor_derive::{CBOREncodable, CBORDecodable};
//! #[derive(CBOREncodable, CBORDecodable)]
//! #[cbor(tag = 42)]
//! struct Tagged {
//!     #[cbor(n = 0)]
//!     data: Vec<u8>,
//! }
//!
//! # fn main() -> dcbor::Result<()> {
//! let value = Tagged { data: vec![1, 2] };
//! assert_eq!(value.encode_cbor_data()?, [0xa1, 0x00, 0x82, 0x01, 0x02]);
//! let bytes = value.tagged_cbor_data()?;
//! assert_eq!(bytes, [0xd8, 42, 0xa1, 0x00, 0x82, 0x01, 0x02]);
//! let decoded = Tagged::try_from(CBOR::try_from_data(bytes)?)?;
//! assert_eq!(decoded.data, [1, 2]);
//! assert!(Tagged::try_from(value.untagged_cbor()?).is_err());
//! # Ok(())
//! # }
//! ```
//!
//! # Bounded encoding
//!
//! `CBORBoundedEncodable` generates `dcbor::bounded::encoding::Schema`: the
//! type's encoding as constant-work instructions, prepared by the bounded
//! engine into the bytes the symbolic conversion produces. A map's head
//! carries its count at once: the required fields and each optional field
//! present, its presence checks announced first so they are admitted
//! before they are made. Map fields are written in the order of their
//! encoded keys, decided here from the schema: the keys are unsigned
//! integers, whose shortest encodings order as the integers do.
//!
//! ```
//! use dcbor::bounded::{BoundedError, LimitRefusal, Limits, encode, prepare};
//! use dcbor_derive::CBORBoundedEncodable;
//!
//! #[derive(CBORBoundedEncodable)]
//! struct Record {
//!     #[cbor(n = 1)] count: u64,
//!     #[cbor(n = 0)] enabled: bool,
//!     #[cbor(n = 2)] note: Option<String>,
//! }
//! let value = Record { count: 24, enabled: true, note: None };
//! let encoded = encode(&value, &mut Limits::unlimited()).unwrap();
//! assert_eq!(encoded.as_ref(), [0xa2, 0x00, 0xf5, 0x01, 0x18, 0x18]);
//!
//! // Preparation refuses at its first allocation, its measurement's first
//! // traversal frame, when no storage is allowed: a request beyond the
//! // whole ceiling, which no release makes room for.
//! assert!(matches!(
//!     prepare(&value, &mut Limits::new(1_000, 1_000, 0)).map(|prepared| prepared.len()),
//!     Err(BoundedError::Refused(LimitRefusal::TooLarge))
//! ));
//! ```

use proc_macro::TokenStream;
use proc_macro2::TokenStream as TokenStream2;
use quote::quote;
use syn::{Data, DeriveInput, Error, Fields, Ident, Result, Type, parse_macro_input};
mod canonical;
mod cddl;
mod construction;
mod encoding;
mod try_clone;

/// Derive `dcbor::CBOREncodable`: the fallible symbolic encoding, every field
/// encoded through its own `CBOREncodable` by reference, a field's failure
/// propagated. A tagged type also gets `CBORTagged` and `CBORTaggedEncodable`.
#[proc_macro_derive(CBOREncodable, attributes(cbor))]
pub fn derive_cbor_encodable(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match Schema::parse(&input).map(|schema| schema.encodable()) {
        Ok(tokens) => tokens.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// Derive `TryFrom<dcbor::CBOR> for T`, making the type CBORDecodable.
#[proc_macro_derive(CBORDecodable, attributes(cbor))]
pub fn derive_cbor_decodable(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match Schema::parse(&input).map(|schema| schema.decodable()) {
        Ok(tokens) => tokens.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// Derive both `dcbor::CBOREncodable` and `TryFrom<CBOR> for T`.
#[proc_macro_derive(CBORCodable, attributes(cbor))]
pub fn derive_cbor_codable(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match Schema::parse(&input) {
        Ok(schema) => {
            let enc = schema.encodable();
            let dec = schema.decodable();
            quote! { #enc #dec }.into()
        }
        Err(e) => e.to_compile_error().into(),
    }
}

/// Derive `dcbor::bounded::encoding::Schema`, the bounded encoding, from the
/// same schema as the symbolic conversions.
///
/// A recursive field may omit its where predicate. The field must still
/// support transfer of every retained cursor, even when it is `Sync`.
///
/// ```compile_fail,E0277
/// use dcbor::bounded::encoding::{Instruction, Schema};
/// use dcbor_derive::CBORBoundedEncodable;
/// struct Local;
/// impl Schema for Local {
///     fn instruction(&self, _: usize) -> Instruction<'_> { Instruction::End }
/// }
/// #[derive(CBORBoundedEncodable)]
/// struct Envelope(#[cbor(omit_bounds)] Local);
/// ```
#[proc_macro_derive(CBORBoundedEncodable, attributes(cbor))]
pub fn derive_cbor_bounded_encodable(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match Schema::parse(&input).map(|schema| encoding::expand(&schema)) {
        Ok(tokens) => tokens.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// Derive retained in-place construction
/// (`dcbor::bounded::decode::construction::in_place::InPlace` and
/// `reclamation::Reclaim`) from the same schema as `TryFrom<CBOR>`: the same
/// field keys, optional-field omission, unknown keys refused unless explicitly
/// open, discriminants and tag, read from a strictly
/// decoded document without a symbolic tree, and the type's wire profile
/// (`InPlace::WIRE`) composed from its parts. The one typed-construction
/// engine: `decode_typed` drives it to completion.
#[proc_macro_derive(CBORBoundedDecodable, attributes(cbor))]
pub fn derive_cbor_bounded_decodable(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match Schema::parse(&input).map(|schema| construction::expand(&schema)) {
        Ok(tokens) => tokens.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// Derive `CanonicalKey`
/// (`dcbor::bounded::decode::construction::in_place`): how two values'
/// encodings stand bytewise, decided from the values without encoding
/// either, from the same schema as the bounded encoding. What makes a
/// derived type a canonical map's key and a canonical set's member.
///
/// ```
/// use core::cmp::Ordering;
/// use dcbor::bounded::decode::construction::in_place::CanonicalKey;
/// use dcbor_derive::CBORCanonicalKey;
///
/// #[derive(CBORCanonicalKey)]
/// enum Grant {
///     #[cbor(n = 9)]
///     All,
///     #[cbor(n = 0)]
///     Read { #[cbor(n = 0)] depth: u64, #[cbor(n = 1)] note: Option<bool> },
/// }
/// // A bare discriminant, `09`, encodes before any array, `82 00 ..`.
/// let read = |note| Grant::Read { depth: 1, note };
/// assert_eq!(Grant::All.canonical_cmp(&read(None)), Ordering::Less);
/// // A map of one entry, `a1 ..`, encodes before a map of two, `a2 ..`.
/// assert_eq!(read(None).canonical_cmp(&read(Some(false))), Ordering::Less);
/// assert_eq!(read(Some(false)).canonical_cmp(&read(Some(true))), Ordering::Less);
/// ```
#[proc_macro_derive(CBORCanonicalKey, attributes(cbor))]
pub fn derive_cbor_canonical_key(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match Schema::parse(&input).map(|schema| canonical::expand(&schema)) {
        Ok(tokens) => tokens.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// Derive `dcbor::TryClone`: a copy of the value in storage of its own, each
/// field copied through its own `TryClone`, or the refusal of that storage.
/// What makes a lent value one that outlives its owner or can be changed.
///
/// ```
/// use dcbor::TryClone;
/// use dcbor_derive::CBORTryClone;
///
/// #[derive(Debug, PartialEq, CBORTryClone)]
/// struct Entry {
///     #[cbor(n = 0)]
///     name: String,
///     #[cbor(n = 1)]
///     note: Option<String>,
/// }
/// # fn main() -> Result<(), dcbor::TryReserveError> {
/// let entry = Entry { name: "a".into(), note: None };
/// let mut copy = entry.try_clone()?;
/// copy.name.push('b');
/// assert_eq!((entry.name.as_str(), copy.name.as_str()), ("a", "ab"));
/// # Ok(())
/// # }
/// ```
///
/// A field with no copy refuses the derive:
///
/// ```compile_fail,E0277
/// struct Single;
/// #[derive(dcbor_derive::CBORTryClone)]
/// struct Holder(Single);
/// ```
#[proc_macro_derive(CBORTryClone, attributes(cbor))]
pub fn derive_cbor_try_clone(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match Schema::parse(&input).map(|schema| try_clone::expand(&schema)) {
        Ok(tokens) => tokens.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// Derive `dcbor::cddl::Cddl`: the type's CDDL rule, generated from the
/// same schema as the symbolic and bounded decoders, so the published
/// schema and the decoders take every representation decision from one
/// definition.
#[proc_macro_derive(CBORCddl, attributes(cbor))]
pub fn derive_cbor_cddl(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match Schema::parse(&input).map(|schema| cddl::expand(&schema)) {
        Ok(tokens) => tokens.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

// ---------------------------------------------------------------------------
// Attribute parsing
// ---------------------------------------------------------------------------

/// The `n = N` of a variant's `#[cbor(...)]` attribute among `attrs`, or
/// `None` when there is no `cbor` attribute.
fn parse_n(attrs: &[syn::Attribute]) -> Result<Option<(u64, proc_macro2::Span)>> {
    parse_keyed(attrs, false).map(|(key, _)| key)
}

/// The `n = N` of a named field's `#[cbor(...)]` attribute among `attrs`,
/// and whether it declares `omit_bounds` ([`omits_bounds`]); `None` for the
/// key when there is no `cbor` attribute.
fn parse_field(attrs: &[syn::Attribute]) -> Result<(Option<(u64, proc_macro2::Span)>, bool)> {
    parse_keyed(attrs, true)
}

/// The one `#[cbor(...)]` attribute of a keyed item, a named field or a
/// variant: its key, required once present, and, where `omittable` (a
/// field), the `omit_bounds` flag, each at most once.
fn parse_keyed(
    attrs: &[syn::Attribute],
    omittable: bool,
) -> Result<(Option<(u64, proc_macro2::Span)>, bool)> {
    let mut key = None;
    let mut omit = false;
    let mut seen = false;
    for attr in attrs {
        if attr.path().is_ident("cbor") {
            if seen {
                return Err(Error::new_spanned(
                    attr,
                    "repeated #[cbor(n = N)] attribute",
                ));
            }
            seen = true;
            attr.parse_nested_meta(|meta| {
                if meta.path.is_ident("n") {
                    if key.is_some() {
                        return Err(meta.error("repeated `n`"));
                    }
                    let value = meta.value()?;
                    let lit: syn::LitInt = value.parse()?;
                    key = Some((lit.base10_parse::<u64>()?, lit.span()));
                    Ok(())
                } else if omittable && meta.path.is_ident("omit_bounds") {
                    omit_bounds(&meta, &mut omit)
                } else if omittable {
                    Err(meta.error("expected `n = N` or `omit_bounds`"))
                } else {
                    Err(meta.error("expected `n = N`"))
                }
            })?;
            if key.is_none() {
                return Err(Error::new_spanned(attr, "missing `n = N` in #[cbor(...)]"));
            }
        }
    }
    Ok((key, omit))
}

/// The `omit_bounds` flag of one meta item, recorded in `omit`: taking no
/// value, at most once.
fn omit_bounds(meta: &syn::meta::ParseNestedMeta<'_>, omit: &mut bool) -> Result<()> {
    if *omit {
        return Err(meta.error("repeated `omit_bounds`"));
    }
    if meta.input.peek(syn::Token![=]) || meta.input.peek(syn::token::Paren) {
        return Err(meta.error("`omit_bounds` takes no value"));
    }
    *omit = true;
    Ok(())
}

/// Whether `field` declares `#[cbor(omit_bounds)]`: its type stated in no
/// generated where clause, as rkyv's
/// `#[rkyv(omit_bounds)]` (`rkyv_derive/src/attributes.rs:212–214,255–257`).
/// A field whose type reaches the deriving type, directly or through other
/// types, declares it: its bound would require the impl being proven, an
/// overflow in the trait solver. The generated body still uses the field
/// through its trait, so the compiler checks it there, where the impl
/// exists. The attribute was validated when the schema was parsed
/// ([`parse_field`], [`reject_tuple_attributes`]).
fn omits_bounds(field: &syn::Field) -> bool {
    field
        .attrs
        .iter()
        .filter(|attr| attr.path().is_ident("cbor"))
        .any(|attr| {
            let mut omit = false;
            attr.parse_nested_meta(|meta| {
                if meta.path.is_ident("omit_bounds") {
                    omit = true;
                } else if meta.path.is_ident("n") {
                    meta.value()?.parse::<syn::LitInt>()?;
                }
                Ok(())
            })
            .is_ok()
                && omit
        })
}

/// A type's own `#[cbor(...)]` attributes: its tag, and whether its maps
/// are closed, with the span of the explicit policy when present.
struct TypeAttributes {
    tag: Option<u64>,
    closed: Option<(bool, proc_macro2::Span)>,
}

/// The tag and map policy of the type's `#[cbor(...)]` attributes, in
/// one attribute or several, each at most once.
fn parse_type_attributes(input: &DeriveInput) -> Result<TypeAttributes> {
    use syn::spanned::Spanned;
    let mut tag = None;
    let mut closed = None;
    for attr in &input.attrs {
        if !attr.path().is_ident("cbor") {
            continue;
        }
        let mut named = false;
        attr.parse_nested_meta(|meta| {
            named = true;
            if meta.path.is_ident("tag") {
                if tag.is_some() {
                    return Err(meta.error("repeated `tag`"));
                }
                let value = meta.value()?;
                let lit: syn::LitInt = value.parse()?;
                tag = Some(lit.base10_parse::<u64>()?);
                Ok(())
            } else if meta.path.is_ident("closed") || meta.path.is_ident("open") {
                let policy = meta.path.is_ident("closed");
                let name = if policy { "closed" } else { "open" };
                if let Some((previous, _)) = closed {
                    if previous != policy {
                        return Err(meta.error("`open` and `closed` are mutually exclusive"));
                    }
                    return Err(meta.error(format!("repeated `{name}`")));
                }
                if meta.input.peek(syn::Token![=]) || meta.input.peek(syn::token::Paren) {
                    return Err(meta.error(format!("`{name}` takes no value")));
                }
                closed = Some((policy, meta.path.span()));
                Ok(())
            } else {
                Err(meta.error("expected `tag = N`, `closed` or `open`"))
            }
        })?;
        if !named {
            return Err(Error::new_spanned(
                attr,
                "missing `tag = N`, `closed` or `open` in #[cbor(...)]",
            ));
        }
    }
    Ok(TypeAttributes { tag, closed })
}

/// The `T` of a field type `Option<T>`, as written: what an optional map
/// field holds when present. `None` for any other type.
fn option_inner(ty: &Type) -> Option<&Type> {
    if let Type::Path(path) = ty
        && let Some(segment) = path.path.segments.last()
        && segment.ident == "Option"
        && let syn::PathArguments::AngleBracketed(args) = &segment.arguments
        && let Some(syn::GenericArgument::Type(inner)) = args.args.first()
    {
        return Some(inner);
    }
    None
}

fn is_option(ty: &Type) -> bool {
    if let Type::Path(p) = ty
        && let Some(seg) = p.path.segments.last()
    {
        return seg.ident == "Option";
    }
    false
}

/// Tuple fields carry no key or tag; `#[cbor(omit_bounds)]`
/// ([`omits_bounds`]) is the one option a tuple field takes, at most once.
fn reject_tuple_attributes(fields: &syn::FieldsUnnamed) -> Result<()> {
    for field in &fields.unnamed {
        let mut omit = false;
        for attr in &field.attrs {
            if attr.path().is_ident("cbor") {
                attr.parse_nested_meta(|meta| {
                    if meta.path.is_ident("omit_bounds") {
                        omit_bounds(&meta, &mut omit)
                    } else {
                        Err(Error::new_spanned(
                            attr,
                            "tuple fields do not have CBOR keys or tags",
                        ))
                    }
                })?;
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Schema
// ---------------------------------------------------------------------------

/// One field of a map: its identifier, key, and whether it is optional.
struct MapField {
    ident: Ident,
    key: u64,
    optional: bool,
}

/// The fields of one map, in declaration order, their keys validated
/// unique.
struct MapFields(Vec<MapField>);

impl MapFields {
    fn parse(fields: &syn::FieldsNamed) -> Result<Self> {
        let mut parsed: Vec<MapField> = Vec::new();
        for field in &fields.named {
            let (key, span) = parse_field(&field.attrs)?
                .0
                .ok_or_else(|| Error::new_spanned(field, "missing #[cbor(n = N)] attribute"))?;
            if let Some(earlier) = parsed.iter().find(|earlier| earlier.key == key) {
                return Err(Error::new(
                    span,
                    format!("field key {key} is already the key of `{}`", earlier.ident),
                ));
            }
            parsed.push(MapField {
                ident: field
                    .ident
                    .clone()
                    .ok_or_else(|| Error::new_spanned(field, "a map field must be named"))?,
                key,
                optional: is_option(&field.ty),
            });
        }
        Ok(Self(parsed))
    }

    /// The fields in the order of their encoded keys: unsigned integer
    /// keys' shortest encodings order as the integers do.
    fn in_key_order(&self) -> Vec<&MapField> {
        let mut ordered: Vec<&MapField> = self.0.iter().collect();
        ordered.sort_by_key(|field| field.key);
        ordered
    }

    fn idents(&self) -> Vec<&Ident> {
        self.0.iter().map(|field| &field.ident).collect()
    }
}

/// One enum variant.
struct Variant {
    ident: Ident,
    discriminant: u64,
    kind: VariantKind,
}

enum VariantKind {
    Unit,
    Tuple(usize),
    Named(MapFields),
}

/// A schema's representation. A newtype's one field is read from the input
/// itself where a generator needs its type.
enum Shape {
    Map(MapFields),
    Newtype,
    Unit,
    Enum(Vec<Variant>),
}

/// A derive input parsed and validated once; every derive generates from
/// it. Only an explicit `open` admits keys outside the declared fields.
struct Schema<'a> {
    input: &'a DeriveInput,
    tag: Option<u64>,
    closed: bool,
    shape: Shape,
}

impl<'a> Schema<'a> {
    fn parse(input: &'a DeriveInput) -> Result<Self> {
        let TypeAttributes { tag, closed } = parse_type_attributes(input)?;
        let shape = match &input.data {
            Data::Struct(data) => match &data.fields {
                Fields::Named(fields) => Shape::Map(MapFields::parse(fields)?),
                Fields::Unnamed(fields) if fields.unnamed.len() == 1 => {
                    reject_tuple_attributes(fields)?;
                    Shape::Newtype
                }
                Fields::Unnamed(_) => {
                    return Err(Error::new_spanned(
                        &input.ident,
                        "tuple structs with more than one field are not supported; \
                         use a named struct with #[cbor(n = N)] attributes",
                    ));
                }
                Fields::Unit => Shape::Unit,
            },
            Data::Enum(data) => {
                let mut variants: Vec<Variant> = Vec::new();
                for variant in &data.variants {
                    if let Some((_, discriminant)) = &variant.discriminant {
                        return Err(Error::new_spanned(
                            discriminant,
                            "use #[cbor(n = N)] instead of a Rust discriminant",
                        ));
                    }
                    let (discriminant, span) = parse_n(&variant.attrs)?.ok_or_else(|| {
                        Error::new_spanned(variant, "missing #[cbor(n = N)] attribute on variant")
                    })?;
                    if let Some(earlier) = variants
                        .iter()
                        .find(|earlier| earlier.discriminant == discriminant)
                    {
                        return Err(Error::new(
                            span,
                            format!(
                                "discriminant {discriminant} is already the discriminant of `{}`",
                                earlier.ident
                            ),
                        ));
                    }
                    let kind = match &variant.fields {
                        Fields::Unit => VariantKind::Unit,
                        Fields::Unnamed(fields) => {
                            reject_tuple_attributes(fields)?;
                            VariantKind::Tuple(fields.unnamed.len())
                        }
                        Fields::Named(fields) => VariantKind::Named(MapFields::parse(fields)?),
                    };
                    variants.push(Variant {
                        ident: variant.ident.clone(),
                        discriminant,
                        kind,
                    });
                }
                Shape::Enum(variants)
            }
            Data::Union(_) => return Err(Error::new_spanned(input, "unions are not supported")),
        };
        let has_map = match &shape {
            Shape::Map(_) => true,
            Shape::Enum(variants) => variants
                .iter()
                .any(|variant| matches!(variant.kind, VariantKind::Named(_))),
            Shape::Newtype | Shape::Unit => false,
        };
        let closed = match closed {
            None => has_map,
            Some((policy, _)) if has_map => policy,
            Some((false, span)) => {
                return Err(Error::new(
                    span,
                    "`open` requires a record or an enum with named variants",
                ));
            }
            Some((true, span)) => {
                return Err(Error::new(
                    span,
                    "`closed` applies to a record or an enum with named variants: it refuses \
                     map keys no field names, and this type decodes no map of its own",
                ));
            }
        };
        Ok(Self {
            input,
            tag,
            closed,
            shape,
        })
    }

    fn name(&self) -> &Ident {
        &self.input.ident
    }

    /// A generic parameter name for a generated method, `prefix` extended
    /// with `_` until it differs from every type and const parameter of the
    /// input, at mixed-site hygiene.
    fn fresh(&self, prefix: &str) -> Ident {
        let mut candidate = prefix.to_string();
        while self.input.generics.params.iter().any(|param| match param {
            syn::GenericParam::Type(p) => p.ident == candidate,
            syn::GenericParam::Const(p) => p.ident == candidate,
            syn::GenericParam::Lifetime(_) => false,
        }) {
            candidate.push('_');
        }
        Ident::new(&candidate, proc_macro2::Span::mixed_site())
    }

    /// Bounds apply to the representation's field types, not indiscriminately
    /// to every type parameter. Optional map entries encode their inner type.
    /// A field declaring `#[cbor(omit_bounds)]` ([`omits_bounds`]) is not
    /// among them.
    fn field_types(&self) -> Vec<&Type> {
        self.representation_types(false)
    }

    /// Ordinary predicates and recursive transfer checks must select the
    /// same representation for optional map fields.
    fn representation_types(&self, omitted: bool) -> Vec<&Type> {
        let groups: Vec<&Fields> = match &self.input.data {
            Data::Struct(data) => vec![&data.fields],
            Data::Enum(data) => data.variants.iter().map(|v| &v.fields).collect(),
            Data::Union(_) => unreachable!(),
        };
        let mut types = Vec::new();
        for fields in groups {
            for field in fields.iter().filter(|field| omits_bounds(field) == omitted) {
                let ty = match (fields, option_inner(&field.ty)) {
                    (Fields::Named(_), Some(inner)) => inner,
                    _ => &field.ty,
                };
                types.push(ty);
            }
        }
        types
    }

    /// Whether `ty` names a generic parameter of the input, a type, const or
    /// lifetime parameter, anywhere in its tokens: a type that does is
    /// checked against its bound only where the impl's where clause states
    /// it, so the bound is the impl's to state.
    fn mentions_parameter(&self, ty: &Type) -> bool {
        use quote::ToTokens;
        let mut names = Vec::new();
        let mut lifetimes = Vec::new();
        for param in &self.input.generics.params {
            match param {
                syn::GenericParam::Type(p) => names.push(p.ident.to_string()),
                syn::GenericParam::Const(p) => names.push(p.ident.to_string()),
                syn::GenericParam::Lifetime(p) => lifetimes.push(p.lifetime.ident.to_string()),
            }
        }
        names_any(ty.to_token_stream(), &names, &lifetimes)
    }

    /// The field types ([`Self::field_types`]) a where clause bounds: those
    /// naming a generic parameter ([`Self::mentions_parameter`]). A bound on
    /// a type naming none is a trivial bound: it constrains nothing the impl
    /// is generic over, a concrete field's trait is checked where the
    /// generated body uses it, the same error at the field, and rustc
    /// reports an unmet trivial bound with a suggestion of the unstable
    /// `trivial_bounds` feature on nightly alone, so one derive would
    /// diagnose differently by channel.
    fn generic_field_types(&self) -> Vec<&Type> {
        self.field_types()
            .into_iter()
            .filter(|ty| self.mentions_parameter(ty))
            .collect()
    }

    /// The field types naming no generic parameter: the complement of
    /// [`Self::generic_field_types`], each deduplicated by its tokens. An
    /// unsafe impl whose obligation is a bound on every field type asserts
    /// these in its body instead ([`assert_bounds`]).
    fn concrete_field_types(&self) -> Vec<&Type> {
        use quote::ToTokens;
        let mut seen: Vec<String> = Vec::new();
        self.field_types()
            .into_iter()
            .filter(|ty| !self.mentions_parameter(ty))
            .filter(|ty| {
                let key = ty.to_token_stream().to_string();
                if seen.contains(&key) {
                    false
                } else {
                    seen.push(key);
                    true
                }
            })
            .collect()
    }
}

/// Whether `tokens` name any of `names`, or, after a `'`, any of
/// `lifetimes`, at any depth of grouping ([`Schema::mentions_parameter`]).
fn names_any(tokens: proc_macro2::TokenStream, names: &[String], lifetimes: &[String]) -> bool {
    let mut lifetime = false;
    for token in tokens {
        match token {
            proc_macro2::TokenTree::Group(group) => {
                if names_any(group.stream(), names, lifetimes) {
                    return true;
                }
                lifetime = false;
            }
            proc_macro2::TokenTree::Punct(punct) => {
                lifetime = punct.as_char() == '\'';
            }
            proc_macro2::TokenTree::Ident(ident) => {
                let ident = ident.to_string();
                let pool = if lifetime { lifetimes } else { names };
                if pool.contains(&ident) {
                    return true;
                }
                lifetime = false;
            }
            proc_macro2::TokenTree::Literal(_) => lifetime = false,
        }
    }
    false
}

/// An item asserting that each of `types`, field types naming no generic
/// parameter, implements `bound`: where a where clause would state a trivial
/// bound ([`Schema::generic_field_types`]), an unsafe impl whose obligation
/// is that bound on every field type states it here, so the obligation is
/// still the compiler's to check, refused `E0277` at the field type.
fn assert_bounds(types: &[&Type], bound: TokenStream2) -> TokenStream2 {
    if types.is_empty() {
        return quote!();
    }
    quote! {
        const _: () = {
            fn __dcbor_bound<__T: ?::core::marker::Sized + #bound>() {}
            fn __dcbor_fields() {
                #(__dcbor_bound::<#types>();)*
            }
        };
    }
}

fn bindings(count: usize) -> Vec<Ident> {
    (0..count)
        .map(|i| Ident::new(&format!("f{}", i), proc_macro2::Span::call_site()))
        .collect()
}

// ---------------------------------------------------------------------------
// Encodable expansion
// ---------------------------------------------------------------------------

/// `map.insert` of every field of `fields`, each the alias `access` names
/// (owned or a reference: `Map::insert` moves an owned field into its
/// encoding and borrows a referenced one), its encoding's failure (a field
/// that does not encode, or a key
/// refused) propagated with `?`, never discarded and never a panic. The keys
/// are the field keys this derive refuses to repeat at compile time
/// (`duplicate_keys`), so a refusal comes from a field's own encoding.
fn map_inserts(
    fields: &MapFields,
    map: &Ident,
    access: impl Fn(&Ident) -> TokenStream2,
) -> Vec<TokenStream2> {
    fields
        .0
        .iter()
        .map(|field| {
            let key = field.key;
            let value = access(&field.ident);
            if field.optional {
                quote! {
                    if let ::core::option::Option::Some(v) = #value {
                        #map.insert(#key, v)?;
                    }
                }
            } else {
                quote! {
                    #map.insert(#key, #value)?;
                }
            }
        })
        .collect()
}

impl Schema<'_> {
    fn encodable(&self) -> TokenStream2 {
        let name = self.name();
        let mut generics = self.input.generics.clone();
        for ty in self.generic_field_types() {
            generics
                .make_where_clause()
                .predicates
                .push(syn::parse_quote!(#ty: dcbor::CBOREncodable));
        }
        let (tag_generics, tag_types, tag_where) = self.input.generics.split_for_impl();
        let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();

        let tagged_impls = match self.tag {
            Some(tag_value) => quote! {
                impl #tag_generics dcbor::CBORTagged for #name #tag_types #tag_where {
                    fn cbor_tags() -> dcbor::Vec<dcbor::Tag> {
                        dcbor::__derive::tags(#tag_value)
                    }
                }

                impl #impl_generics dcbor::CBORTaggedEncodable for #name #ty_generics #where_clause {
                    fn untagged_cbor(&self) -> dcbor::Result<dcbor::CBOR> {
                        <Self as dcbor::CBOREncodable>::encode_cbor(self)
                    }
                }
            },
            None => quote! {},
        };

        let borrowed = self.encode_body(false);
        let owned = self.encode_body(true);
        quote! {
            impl #impl_generics dcbor::CBOREncodable for #name #ty_generics #where_clause {
                fn encode_cbor(&self) -> dcbor::Result<dcbor::CBOR> {
                    #borrowed
                }

                fn into_encoded_cbor(self) -> dcbor::Result<dcbor::CBOR> {
                    #owned
                }
            }
            #tagged_impls
        }
    }

    /// The body of the symbolic encoding, by reference (`owned` false, the
    /// receiver `&self`) or by value (`owned` true, the receiver `self`):
    /// one definition for both. The value is destructured into
    /// expansion-owned aliases (`f0`, `f1`, ...), so a field never shadows a
    /// local of the expansion; under a reference, match ergonomics bind the
    /// aliases as references. Every field is encoded through
    /// `CBOREncodable::into_encoded_cbor` (a map insertion calls it too): an
    /// owned field moves into its encoding, and a borrowed one, a `&T`,
    /// encodes through the reference's impl, which borrows. Every path is
    /// fully qualified (`dcbor::__derive`, `dcbor`'s types, `::core`), so
    /// the expansion resolves whatever the user's crate names `Vec`, `vec!`,
    /// `From`, `Ok` or `Some`.
    ///
    /// A type that implements `Drop` cannot be destructured by value, so it
    /// cannot derive this encoding; it implements `CBOREncodable` by hand.
    fn encode_body(&self, owned: bool) -> TokenStream2 {
        let name = self.name();
        let value = if owned {
            quote! { self }
        } else {
            quote! { *self }
        };
        let ok = quote! { ::core::result::Result::Ok };
        match &self.shape {
            Shape::Map(fields) => {
                let names = fields.idents();
                let aliases = bindings(names.len());
                let map = Ident::new("map", proc_macro2::Span::call_site());
                let inserts = map_inserts(fields, &map, |field| {
                    let index = names.iter().position(|name| *name == field).unwrap();
                    let alias = &aliases[index];
                    quote! { #alias }
                });
                let pattern = if owned {
                    quote! { #name { #(#names: #aliases),* } }
                } else {
                    quote! { #name { #(#names: ref #aliases),* } }
                };
                quote! {
                    let #pattern = #value;
                    let mut map = dcbor::Map::new();
                    #(#inserts)*
                    #ok(dcbor::__derive::map(map))
                }
            }
            Shape::Newtype => {
                let pattern = if owned {
                    quote! { #name(f0) }
                } else {
                    quote! { #name(ref f0) }
                };
                quote! {
                    let #pattern = #value;
                    dcbor::CBOREncodable::into_encoded_cbor(f0)
                }
            }
            Shape::Unit => quote! { #ok(dcbor::CBOR::null()) },
            Shape::Enum(variants) if variants.is_empty() => quote! { match #value {} },
            Shape::Enum(variants) => {
                let binding = if owned {
                    quote! {}
                } else {
                    quote! { ref }
                };
                let arms = variants.iter().map(|variant| {
                    let disc = variant.discriminant;
                    let vname = &variant.ident;
                    match &variant.kind {
                        VariantKind::Unit => quote! {
                            #name::#vname => #ok(dcbor::__derive::discriminant(#disc)),
                        },
                        VariantKind::Tuple(count) => {
                            let bindings = bindings(*count);
                            quote! {
                                #name::#vname(#(#binding #bindings),*) => {
                                    #ok(dcbor::__derive::variant(#disc, [
                                        #(dcbor::CBOREncodable::into_encoded_cbor(#bindings)?),*
                                    ]))
                                }
                            }
                        }
                        VariantKind::Named(fields) => {
                            let names = fields.idents();
                            let aliases = bindings(names.len());
                            let map = Ident::new("inner_map", proc_macro2::Span::call_site());
                            let inserts = map_inserts(fields, &map, |field| {
                                let index = names.iter().position(|name| *name == field).unwrap();
                                let alias = &aliases[index];
                                quote! { #alias }
                            });
                            quote! {
                                #name::#vname { #(#names: #binding #aliases),* } => {
                                    let mut inner_map = dcbor::Map::new();
                                    #(#inserts)*
                                    #ok(dcbor::__derive::variant(#disc, [
                                        dcbor::__derive::map(inner_map),
                                    ]))
                                }
                            }
                        }
                    }
                });
                quote! {
                    match #value {
                        #(#arms)*
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Decodable expansion
// ---------------------------------------------------------------------------

/// A closed map's check once every field is taken from `map`
/// (`dcbor::__derive::closed`): an entry left is a key no field names,
/// refused `UnknownMapKey`. Nothing for an open map, which ignores it.
fn closed_check(closed: bool, map: &Ident) -> TokenStream2 {
    if closed {
        quote! { dcbor::__derive::closed(#map)?; }
    } else {
        quote! {}
    }
}

/// The extraction of every field of `fields` from `map`, a `&mut dcbor::Map`
/// the decoder owns: each field's value removed and moved into its
/// conversion (`dcbor::__derive::field`, `optional`), never a clone of a
/// handle the map keeps. A required field absent is `MissingMapKey`; a
/// present field that does not convert is its conversion's error, an
/// optional one included; keys no field names are left in the map, ignored
/// by an open record and refused by a closed one ([`closed_check`]).
fn map_extracts(fields: &MapFields, map: &Ident) -> Vec<TokenStream2> {
    fields
        .0
        .iter()
        .map(|field| {
            let fname = &field.ident;
            let key = field.key;
            if field.optional {
                quote! { #fname: dcbor::__derive::optional(#map, #key)? }
            } else {
                quote! { #fname: dcbor::__derive::field(#map, #key)? }
            }
        })
        .collect()
}

impl Schema<'_> {
    fn decodable(&self) -> TokenStream2 {
        let name = self.name();
        let mut generics = self.input.generics.clone();
        for ty in self.generic_field_types() {
            generics
                .make_where_clause()
                .predicates
                .push(syn::parse_quote!(#ty: ::core::convert::TryFrom<dcbor::CBOR>));
        }
        // Every field's conversion error propagates as a dcbor::Error: a
        // required or positional field's through `?`, and an optional field
        // present in the map but not converting through `Map::get`, which
        // refuses rather than reading the field as absent.
        for ty in self.generic_field_types() {
            generics
                .make_where_clause()
                .predicates
                .push(syn::parse_quote!(
                    dcbor::Error: ::core::convert::From<
                        <#ty as ::core::convert::TryFrom<dcbor::CBOR>>::Error,
                    >
                ));
        }
        if self.tag.is_some() {
            let (_, types, _) = self.input.generics.split_for_impl();
            generics
                .make_where_clause()
                .predicates
                .push(syn::parse_quote!(#name #types: dcbor::CBORTagged));
        }
        let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();

        let ok = quote! { ::core::result::Result::Ok };
        let err = quote! { ::core::result::Result::Err };
        let core_decode = match &self.shape {
            Shape::Map(fields) => {
                let map = Ident::new("map", proc_macro2::Span::call_site());
                let extracts = map_extracts(fields, &map);
                let closed = closed_check(self.closed, &map);
                // `ref mut`: a record of no fields never takes from the map,
                // and a `mut` binding left unmutated would warn in the
                // user's crate.
                quote! {
                    match cbor.into_case() {
                        dcbor::CBORCase::Map(ref mut map) => {
                            let value = #name { #(#extracts),* };
                            #closed
                            #ok(value)
                        }
                        _ => #err(dcbor::Error::WrongType),
                    }
                }
            }
            Shape::Newtype => quote! {
                #ok(#name(dcbor::__derive::convert(cbor)?))
            },
            Shape::Unit => quote! {
                if cbor.is_null() {
                    #ok(#name)
                } else {
                    #err(dcbor::Error::WrongType)
                }
            },
            Shape::Enum(variants) => decodable_enum(name, variants, self.closed),
        };

        match self.tag {
            // For tagged types, TryFrom<CBOR> expects a tagged wrapper
            Some(_) => quote! {
                impl #impl_generics dcbor::CBORTaggedDecodable for #name #ty_generics #where_clause {
                    fn from_untagged_cbor(cbor: dcbor::CBOR) -> dcbor::Result<Self> {
                        #core_decode
                    }
                }

                impl #impl_generics ::core::convert::TryFrom<dcbor::CBOR> for #name #ty_generics #where_clause {
                    type Error = dcbor::Error;

                    fn try_from(cbor: dcbor::CBOR) -> dcbor::Result<Self> {
                        <Self as dcbor::CBORTaggedDecodable>::from_tagged_cbor(cbor)
                    }
                }
            },
            // For untagged types, TryFrom<CBOR> decodes directly
            None => quote! {
                impl #impl_generics ::core::convert::TryFrom<dcbor::CBOR> for #name #ty_generics #where_clause {
                    type Error = dcbor::Error;

                    fn try_from(cbor: dcbor::CBOR) -> dcbor::Result<Self> {
                        #core_decode
                    }
                }
            },
        }
    }
}

/// The decoding of an enum: a unit variant from its bare discriminant, a
/// variant with a payload from the array of its discriminant and payload,
/// whose length must be exactly the variant's. The array is moved apart
/// (`dcbor::__derive::variant_array`) and each payload value moved into its
/// conversion; a named payload's map is moved out and each field removed
/// from it into its conversion ([`map_extracts`]). No handle is cloned, so
/// a case held only by the decoded value moves rather than being copied.
/// A closed enum's named payload refuses a key no field names
/// ([`closed_check`]). Every path is fully qualified, as the encoding
/// expansion's are.
fn decodable_enum(name: &Ident, variants: &[Variant], closed: bool) -> TokenStream2 {
    let ok = quote! { ::core::result::Result::Ok };
    let err = quote! { ::core::result::Result::Err };
    let mut unit_arms = Vec::new();
    let mut array_arms = Vec::new();

    for variant in variants {
        let disc = variant.discriminant;
        let vname = &variant.ident;
        match &variant.kind {
            VariantKind::Unit => {
                unit_arms.push(quote! {
                    #disc => #ok(#name::#vname),
                });
            }
            VariantKind::Tuple(field_count) => {
                let field_extracts = (0..*field_count)
                    .map(|_| quote! { dcbor::__derive::convert(payload.take_value()?)? });
                array_arms.push(quote! {
                    #disc => {
                        if payload.len() != #field_count {
                            return #err(dcbor::Error::WrongType);
                        }
                        #ok(#name::#vname(#(#field_extracts),*))
                    }
                });
            }
            VariantKind::Named(fields) => {
                let map = Ident::new("inner_map", proc_macro2::Span::call_site());
                let extracts = map_extracts(fields, &map);
                let closed = closed_check(closed, &map);
                array_arms.push(quote! {
                    #disc => {
                        if payload.len() != 1 {
                            return #err(dcbor::Error::WrongType);
                        }
                        match payload.take_value()?.into_case() {
                            dcbor::CBORCase::Map(ref mut inner_map) => {
                                let value = #name::#vname { #(#extracts),* };
                                #closed
                                #ok(value)
                            }
                            _ => #err(dcbor::Error::WrongType),
                        }
                    }
                });
            }
        }
    }

    let unit = (!unit_arms.is_empty()).then(|| {
        quote! {
            dcbor::CBORCase::Unsigned(disc) => match disc {
                #(#unit_arms)*
                _ => #err(dcbor::Error::WrongType),
            },
        }
    });
    let array = (!array_arms.is_empty()).then(|| {
        quote! {
            dcbor::CBORCase::Array(items) => {
                // `ref mut`: a variant of no payload reads only its length,
                // and a `mut` binding left unmutated would warn in the
                // user's crate.
                let (disc, ref mut payload) = dcbor::__derive::variant_array(items)?;
                match disc {
                    #(#array_arms)*
                    _ => #err(dcbor::Error::WrongType),
                }
            }
        }
    });
    quote! {
        match cbor.into_case() {
            #unit
            #array
            _ => #err(dcbor::Error::WrongType),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rejected(input: DeriveInput) -> String {
        match Schema::parse(&input) {
            Ok(_) => panic!("the schema was accepted"),
            Err(error) => error.to_string(),
        }
    }

    /// A key given twice in one map would let one field silently replace
    /// another in the symbolic map; it is refused at expansion.
    #[test]
    fn duplicate_field_keys_are_refused() {
        let message = rejected(syn::parse_quote! {
            struct Twice {
                #[cbor(n = 1)]
                first: u64,
                #[cbor(n = 1)]
                second: u64,
            }
        });
        assert_eq!(message, "field key 1 is already the key of `first`");
        let message = rejected(syn::parse_quote! {
            enum Inner {
                #[cbor(n = 0)]
                Variant {
                    #[cbor(n = 4)]
                    a: u64,
                    #[cbor(n = 4)]
                    b: u64,
                },
            }
        });
        assert_eq!(message, "field key 4 is already the key of `a`");
    }

    #[test]
    fn only_an_explicit_open_map_accepts_extensions() -> Result<()> {
        for (input, closed) in [
            (
                syn::parse_quote!(
                    struct Record {}
                ),
                true,
            ),
            (
                syn::parse_quote!(
                    #[cbor(closed)]
                    struct Record {}
                ),
                true,
            ),
            (
                syn::parse_quote!(
                    #[cbor(open)]
                    struct Record {}
                ),
                false,
            ),
            (
                syn::parse_quote!(
                    enum Event {
                        #[cbor(n = 0)]
                        Named {},
                    }
                ),
                true,
            ),
            (
                syn::parse_quote!(
                    #[cbor(tag = 42, open)]
                    enum Event {
                        #[cbor(n = 0)]
                        Named {},
                    }
                ),
                false,
            ),
        ] {
            assert_eq!(Schema::parse(&input)?.closed, closed);
        }
        for input in [
            syn::parse_quote!(
                #[cbor(open, closed)]
                struct Record {}
            ),
            syn::parse_quote!(
                #[cbor(closed)]
                #[cbor(open)]
                struct Record {}
            ),
        ] {
            assert_eq!(
                rejected(input),
                "`open` and `closed` are mutually exclusive"
            );
        }
        assert_eq!(
            rejected(syn::parse_quote!(
                #[cbor(open, open)]
                struct Record {}
            )),
            "repeated `open`"
        );
        assert_eq!(
            rejected(syn::parse_quote!(
                #[cbor(open = true)]
                struct Record {}
            )),
            "`open` takes no value"
        );
        for input in [
            syn::parse_quote!(
                #[cbor(open)]
                struct Unit;
            ),
            syn::parse_quote!(
                #[cbor(open)]
                struct Wrapper(u64);
            ),
            syn::parse_quote!(
                #[cbor(open)]
                enum Event {
                    #[cbor(n = 0)]
                    Empty,
                }
            ),
        ] {
            assert_eq!(
                rejected(input),
                "`open` requires a record or an enum with named variants"
            );
        }
        Ok(())
    }

    #[test]
    fn duplicate_discriminants_are_refused() {
        let message = rejected(syn::parse_quote! {
            enum Twice {
                #[cbor(n = 3)]
                First,
                #[cbor(n = 3)]
                Second(u64),
            }
        });
        assert_eq!(
            message,
            "discriminant 3 is already the discriminant of `First`"
        );
    }

    /// A field type is bound in a where clause exactly when it names a
    /// generic parameter of the input, a type, lifetime or const parameter,
    /// anywhere within it; every other field type is concrete, asserted by
    /// an unsafe impl's obligation instead, each once.
    #[test]
    fn only_field_types_naming_a_parameter_are_bound() -> Result<()> {
        use quote::ToTokens;
        let input: DeriveInput = syn::parse_quote! {
            struct Mixed<'a, T, const N: usize> {
                #[cbor(n = 0)]
                plain: u64,
                #[cbor(n = 1)]
                generic: Vec<T>,
                #[cbor(n = 2)]
                borrowed: &'a str,
                #[cbor(n = 3)]
                sized: [u8; N],
                #[cbor(n = 4)]
                again: u64,
                #[cbor(n = 5)]
                named_like: Option<TT>,
            }
        };
        let schema = Schema::parse(&input)?;
        let text = |types: Vec<&Type>| -> Vec<String> {
            types
                .into_iter()
                .map(|ty| ty.to_token_stream().to_string())
                .collect()
        };
        assert_eq!(
            text(schema.generic_field_types()),
            ["Vec < T >", "& 'a str", "[u8 ; N]"]
        );
        assert_eq!(text(schema.concrete_field_types()), ["u64", "TT"]);
        Ok(())
    }

    /// Fields are written in encoded-key order whatever their declaration
    /// order.
    #[test]
    fn map_fields_are_ordered_by_key() -> Result<()> {
        let input: DeriveInput = syn::parse_quote! {
            struct Scrambled {
                #[cbor(n = 256)]
                c: u64,
                #[cbor(n = 24)]
                b: u64,
                #[cbor(n = 0)]
                a: Option<u64>,
            }
        };
        let schema = Schema::parse(&input)?;
        let Shape::Map(fields) = &schema.shape else {
            panic!("a named struct is a map");
        };
        let keys: Vec<u64> = fields
            .in_key_order()
            .iter()
            .map(|field| field.key)
            .collect();
        assert_eq!(keys, [0, 24, 256]);
        assert!(fields.0[2].optional);
        Ok(())
    }

    /// `#[cbor(omit_bounds)]` is accepted on a named field beside its key
    /// and alone on a tuple field, and the field leaves the bounded field
    /// types; repeated, given a value, or on a variant it is refused, and a
    /// tuple field still takes no key.
    #[test]
    fn omitted_bounds_are_declared_per_field() -> Result<()> {
        use quote::ToTokens;
        let input: DeriveInput = syn::parse_quote! {
            struct Node<T> {
                #[cbor(n = 0)]
                value: T,
                #[cbor(n = 1, omit_bounds)]
                next: Option<Box<Node<T>>>,
            }
        };
        let schema = Schema::parse(&input)?;
        let types: Vec<String> = schema
            .generic_field_types()
            .into_iter()
            .map(|ty| ty.to_token_stream().to_string())
            .collect();
        assert_eq!(types, ["T"]);
        let omitted = schema.representation_types(true);
        assert_eq!(omitted.len(), 1);
        assert_eq!(
            omitted[0].to_token_stream().to_string(),
            "Box < Node < T > >"
        );
        let input: DeriveInput = syn::parse_quote! {
            enum Chain<T> {
                #[cbor(n = 0)]
                End(T),
                #[cbor(n = 1)]
                Link(#[cbor(omit_bounds)] Box<Chain<T>>),
            }
        };
        let schema = Schema::parse(&input)?;
        let types: Vec<String> = schema
            .generic_field_types()
            .into_iter()
            .map(|ty| ty.to_token_stream().to_string())
            .collect();
        assert_eq!(types, ["T"]);
        assert_eq!(
            rejected(syn::parse_quote! {
                struct Twice {
                    #[cbor(n = 0, omit_bounds, omit_bounds)]
                    field: u64,
                }
            }),
            "repeated `omit_bounds`"
        );
        assert_eq!(
            rejected(syn::parse_quote! {
                struct Valued {
                    #[cbor(n = 0, omit_bounds = true)]
                    field: u64,
                }
            }),
            "`omit_bounds` takes no value"
        );
        assert_eq!(
            rejected(syn::parse_quote! {
                struct Keyed(#[cbor(n = 0)] u64);
            }),
            "tuple fields do not have CBOR keys or tags"
        );
        assert_eq!(
            rejected(syn::parse_quote! {
                enum Event {
                    #[cbor(n = 0, omit_bounds)]
                    Empty,
                }
            }),
            "expected `n = N`"
        );
        Ok(())
    }
}
