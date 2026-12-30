//! A derived type's fallible copy (`dcbor::TryClone`) from the validated
//! schema: each field copied through its own `TryClone`, in declaration
//! order, the first refusal returned and the fields copied before it dropped.
use super::*;

/// The copy of a map's fields, each bound to a reference of its own name:
/// the initializers of the struct or the variant.
fn named(fields: &MapFields) -> TokenStream2 {
    let names = fields.idents();
    let aliases = bindings(names.len());
    quote!(#(#names: dcbor::TryClone::try_clone(#aliases)?),*)
}

/// The pattern binding a map's fields, `{ name: f0, .. }`.
fn pattern(fields: &MapFields) -> TokenStream2 {
    let names = fields.idents();
    let aliases = bindings(names.len());
    quote!(#(#names: #aliases),*)
}

pub(super) fn expand(schema: &Schema<'_>) -> TokenStream2 {
    let name = schema.name();
    let mut generics = schema.input.generics.clone();
    for ty in schema.generic_field_types() {
        generics
            .make_where_clause()
            .predicates
            .push(syn::parse_quote!(#ty: dcbor::TryClone));
    }
    let (ig, tg, wc) = generics.split_for_impl();
    let ok = quote!(::core::result::Result::Ok);
    let body = match &schema.shape {
        Shape::Unit => quote!(#ok(#name)),
        Shape::Newtype => quote!(#ok(#name(dcbor::TryClone::try_clone(&self.0)?))),
        Shape::Map(fields) => {
            let (pattern, copies) = (pattern(fields), named(fields));
            quote! {
                let #name { #pattern } = self;
                #ok(#name { #copies })
            }
        }
        Shape::Enum(variants) if variants.is_empty() => quote!(match *self {}),
        Shape::Enum(variants) => {
            let arms = variants.iter().map(|variant| {
                let v = &variant.ident;
                match &variant.kind {
                    VariantKind::Unit => quote!(#name::#v => #name::#v),
                    VariantKind::Tuple(count) => {
                        let fields = bindings(*count);
                        quote! {
                            #name::#v(#(#fields),*) => {
                                #name::#v(#(dcbor::TryClone::try_clone(#fields)?),*)
                            }
                        }
                    }
                    VariantKind::Named(fields) => {
                        let (pattern, copies) = (pattern(fields), named(fields));
                        quote!(#name::#v { #pattern } => #name::#v { #copies })
                    }
                }
            });
            quote!(#ok(match self { #(#arms),* }))
        }
    };
    quote! {
        impl #ig dcbor::TryClone for #name #tg #wc {
            fn try_clone(&self) -> ::core::result::Result<Self, dcbor::TryReserveError> {
                #body
            }
        }
    }
}
