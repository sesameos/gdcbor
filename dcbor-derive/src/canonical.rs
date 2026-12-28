//! A derived type's canonical order from the validated schema: how two
//! values' encodings stand bytewise, decided from the values without
//! encoding either, so a derived value is a canonical map's key and a
//! canonical set's member.
//!
//! The order follows the encoding the bounded derive writes
//! (`encoding.rs`), form by form:
//!
//! - a record is a map: its count of present fields, then each field in key
//!   order. Where one value holds a field the other omits, every earlier
//!   entry being equal, the other's next key is a greater one, so the holder
//!   encodes first.
//! - an enum's unit variant is its bare discriminant, an unsigned integer,
//!   which encodes before any array; a variant with a payload is an array,
//!   ordered by its length, then its discriminant, then its payload.
//! - a newtype is its field; a unit struct is `null`, equal to itself.
use super::*;

/// The comparison of two maps of `fields`, each field of the two values
/// read through `access` as a pair of references: the present counts, then
/// each field in key order.
fn map(
    fields: &MapFields,
    access: impl Fn(&Ident) -> (TokenStream2, TokenStream2),
) -> TokenStream2 {
    let ordered = fields.in_key_order();
    let required = ordered.iter().filter(|field| !field.optional).count() as u64;
    let (left_present, right_present): (Vec<_>, Vec<_>) = ordered
        .iter()
        .filter(|field| field.optional)
        .map(|field| access(&field.ident))
        .unzip();
    let steps = ordered.iter().map(|field| {
        let (left, right) = access(&field.ident);
        if field.optional {
            quote!(.then_with(|| match (#left, #right) {
                (::core::option::Option::Some(__l), ::core::option::Option::Some(__r)) => {
                    __k::canonical_cmp(__l, __r)
                }
                (::core::option::Option::Some(_), ::core::option::Option::None) => __lt,
                (::core::option::Option::None, ::core::option::Option::Some(_)) => __gt,
                (::core::option::Option::None, ::core::option::Option::None) => __eq,
            }))
        } else {
            quote!(.then_with(|| __k::canonical_cmp(#left, #right)))
        }
    });
    quote!(
        __k::canonical_cmp(
            &(#required #(+ u64::from((#left_present).is_some()))*),
            &(#required #(+ u64::from((#right_present).is_some()))*),
        )
        #(#steps)*
    )
}

/// `count` identifiers `{prefix}0`, `{prefix}1`, ...: one value's bindings.
fn side(prefix: &str, count: usize) -> Vec<Ident> {
    (0..count)
        .map(|i| Ident::new(&format!("{prefix}{i}"), proc_macro2::Span::mixed_site()))
        .collect()
}

pub(super) fn expand(schema: &Schema<'_>) -> TokenStream2 {
    let name = schema.name();
    let mut generics = schema.input.generics.clone();
    for ty in schema.generic_field_types() {
        generics
            .make_where_clause()
            .predicates
            .push(syn::parse_quote!(
                #ty: dcbor::bounded::decode::construction::in_place::CanonicalKey
            ));
    }
    let (ig, tg, wc) = generics.split_for_impl();
    let body = match &schema.shape {
        Shape::Unit => quote!(__eq),
        Shape::Newtype => quote!(__k::canonical_cmp(&self.0, &__other.0)),
        Shape::Map(fields) => map(fields, |f| (quote!(&self.#f), quote!(&__other.#f))),
        Shape::Enum(variants) if variants.is_empty() => quote!(match *self {}),
        Shape::Enum(variants) => {
            let heads = variants.iter().map(|variant| {
                let v = &variant.ident;
                let disc = variant.discriminant;
                match &variant.kind {
                    VariantKind::Unit => quote!(Self::#v => (false, 0u64, #disc)),
                    VariantKind::Tuple(count) => {
                        let len = *count as u64 + 1;
                        quote!(Self::#v(..) => (true, #len, #disc))
                    }
                    VariantKind::Named(_) => quote!(Self::#v { .. } => (true, 2u64, #disc)),
                }
            });
            let payloads = variants.iter().filter_map(|variant| {
                let v = &variant.ident;
                match &variant.kind {
                    VariantKind::Unit => None,
                    VariantKind::Tuple(count) => {
                        let left = side("__l", *count);
                        let right = side("__r", *count);
                        Some(quote!(
                            (Self::#v(#(#left),*), Self::#v(#(#right),*)) => {
                                __eq #(.then_with(|| __k::canonical_cmp(#left, #right)))*
                            }
                        ))
                    }
                    VariantKind::Named(fields) => {
                        let names = fields.idents();
                        let left = side("__l", names.len());
                        let right = side("__r", names.len());
                        let compared = map(fields, |field| {
                            let at = names
                                .iter()
                                .position(|name| *name == field)
                                .expect("a field of its own map");
                            let (l, r) = (&left[at], &right[at]);
                            (quote!(#l), quote!(#r))
                        });
                        Some(quote!(
                            (
                                Self::#v { #(#names: #left),* },
                                Self::#v { #(#names: #right),* },
                            ) => { #compared }
                        ))
                    }
                }
            });
            quote!(
                // Whether the value is an array, the array's length, and
                // the discriminant: an integer encodes before any array.
                let __head = |__value: &Self| match *__value { #(#heads),* };
                let (__la, __ll, __ld) = __head(self);
                let (__ra, __rl, __rd) = __head(__other);
                __k::canonical_cmp(&__la, &__ra)
                    .then_with(|| __k::canonical_cmp(&__ll, &__rl))
                    .then_with(|| __k::canonical_cmp(&__ld, &__rd))
                    .then_with(|| match (self, __other) {
                        #(#payloads)*
                        // Equal heads are one variant's: a unit variant's
                        // values, or none of another pairing.
                        #[allow(unreachable_patterns)]
                        _ => __eq,
                    })
            )
        }
    };
    quote! {
        impl #ig dcbor::bounded::decode::construction::in_place::CanonicalKey
            for #name #tg #wc
        {
            fn canonical_cmp(&self, __other: &Self) -> ::core::cmp::Ordering {
                #[allow(unused_imports)]
                use ::core::cmp::Ordering::{Equal as __eq, Greater as __gt, Less as __lt};
                #[allow(unused_imports)]
                use dcbor::bounded::decode::construction::in_place::CanonicalKey as __k;
                let _ = __other;
                #body
            }
        }
    }
}
