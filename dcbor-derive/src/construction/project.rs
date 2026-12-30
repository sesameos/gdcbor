//! Borrowed projection (`dcbor::bounded::decode::project::Project`)
//! generated from the same schema as typed construction: the same field keys,
//! optional-field omission, closedness, discriminants and tag. A record or an
//! enum gets a view type, `{Name}View`, beside it (rkyv's `Archived{Name}`,
//! `rkyv_derive/src/archive/struct.rs:150–199`), each field its type's view;
//! a newtype's view is its field's, a unit struct's is `()`, and an enum's
//! whose variants all hold nothing is the enum itself.
use super::super::*;

/// The projection module's path in generated code.
fn p() -> TokenStream2 {
    quote!(dcbor::bounded::decode::project)
}

/// The view of a field of type `ty` over the generated lifetimes.
fn view_of(ty: &Type) -> TokenStream2 {
    let p = p();
    quote!(<#ty as #p::Project>::View<'__dcbor_d, '__dcbor_a>)
}

/// One map field: its identifier, key, declared type and the type its value
/// is checked as (an optional field's `T`).
struct Keyed<'f> {
    ident: &'f Ident,
    key: u64,
    optional: bool,
    declared: &'f Type,
    checked: &'f Type,
}

fn keyed<'f>(fields: &MapFields, declared: &'f syn::FieldsNamed) -> Vec<Keyed<'f>> {
    fields
        .0
        .iter()
        .map(|field| {
            let named = declared
                .named
                .iter()
                .find(|named| named.ident.as_ref() == Some(&field.ident))
                .expect("a parsed map field is declared");
            let ident = named.ident.as_ref().expect("a map field is named");
            let checked = if field.optional {
                option_inner(&named.ty).expect("an optional field is an Option")
            } else {
                &named.ty
            };
            Keyed {
                ident,
                key: field.key,
                optional: field.optional,
                declared: &named.ty,
                checked,
            }
        })
        .collect()
}

/// `elements` as one static array: a constant of its own, since an array of
/// constructor calls passed as an argument is a temporary, never promoted.
fn static_array(elements: impl IntoIterator<Item = TokenStream2>) -> TokenStream2 {
    let elements = elements.into_iter();
    quote!(const { &[#(#elements),*] })
}

/// The rule of a map's fields, a static `Fields`: in ascending key order,
/// each with the count of required fields before it.
fn fields_rule(fields: &[Keyed<'_>], closed: bool) -> TokenStream2 {
    let p = p();
    let mut ordered: Vec<&Keyed<'_>> = fields.iter().collect();
    ordered.sort_by_key(|field| field.key);
    let mut before = 0u32;
    let fields = static_array(ordered.into_iter().map(|field| {
        let key = field.key;
        let ty = field.checked;
        let required = !field.optional;
        let found = before;
        before += u32::from(required);
        quote!(#p::Field::new(#key, #required, #found, <#ty as #p::Project>::rule))
    }));
    quote!(const { &#p::Fields::new(#fields, #closed) })
}

/// The field initializers of a view of the checked map at `__dcbor_node`.
fn map_view(fields: &[Keyed<'_>]) -> Vec<TokenStream2> {
    let p = p();
    fields
        .iter()
        .map(|field| {
            let ident = field.ident;
            let key = field.key;
            let ty = field.checked;
            if field.optional {
                quote! {
                    #ident: #p::__field(__dcbor_node, #key).map(|__dcbor_part| {
                        <#ty as #p::Project>::view(#p::Checked::__part(__dcbor_part))
                    })
                }
            } else {
                quote! {
                    #ident: <#ty as #p::Project>::view(
                        #p::Checked::__part(#p::__required(__dcbor_node, #key)),
                    )
                }
            }
        })
        .collect()
}

/// The declarations of a view's map fields, each with its declared
/// visibility: the declared type's view (an optional field's is an `Option`
/// of its value's).
fn map_declarations(fields: &[Keyed<'_>], declared: &syn::FieldsNamed) -> Vec<TokenStream2> {
    fields
        .iter()
        .map(|field| {
            let vis = &declared
                .named
                .iter()
                .find(|named| named.ident.as_ref() == Some(field.ident))
                .expect("a parsed map field is declared")
                .vis;
            let ident = field.ident;
            let ty = view_of(field.declared);
            quote!(#vis #ident: #ty)
        })
        .collect()
}

pub(super) fn expand(schema: &Schema<'_>) -> TokenStream2 {
    let p = p();
    let name = schema.name();
    let vis = &schema.input.vis;
    let view_name = Ident::new(&format!("{name}View"), name.span());
    let (_, tg, _) = schema.input.generics.split_for_impl();
    let mut generics = schema.input.generics.clone();
    generics.params.insert(0, syn::parse_quote!('__dcbor_a));
    generics.params.insert(0, syn::parse_quote!('__dcbor_d));
    let mut bounded = schema.input.generics.clone();
    for ty in schema.generic_field_types() {
        let predicate: syn::WherePredicate = syn::parse_quote!(#ty: #p::Project);
        generics
            .make_where_clause()
            .predicates
            .push(predicate.clone());
        bounded.make_where_clause().predicates.push(predicate);
    }
    let (vig, vtg, vwc) = generics.split_for_impl();
    let (ig, _, wc) = bounded.split_for_impl();
    // Every lifetime and parameter of the view is used, whatever its fields.
    let marker = quote! {
        ::core::marker::PhantomData<fn() -> (&'__dcbor_d (), &'__dcbor_a (), #name #tg)>
    };
    let tagged = match schema.tag {
        Some(_) => quote!(let __dcbor_node = #p::__tagged(__dcbor_node);),
        None => quote!(),
    };
    let (definition, view_type, rule, view) = match (&schema.shape, &schema.input.data) {
        (Shape::Map(fields), Data::Struct(data)) => {
            let Fields::Named(declared) = &data.fields else {
                unreachable!("a map is a struct of named fields");
            };
            let fields = keyed(fields, declared);
            let declarations = map_declarations(&fields, declared);
            let initializers = map_view(&fields);
            let rule = fields_rule(&fields, schema.closed);
            (
                quote! {
                    /// The view of a checked value over a validated document
                    /// (`dcbor::bounded::decode::project`).
                    #vis struct #view_name #vig #vwc {
                        #(#declarations,)*
                        __dcbor_marker: #marker,
                    }
                },
                quote!(#view_name #vtg),
                quote!(#p::Rule::Record(#rule)),
                quote! {
                    #view_name {
                        #(#initializers,)*
                        __dcbor_marker: ::core::marker::PhantomData,
                    }
                },
            )
        }
        (Shape::Newtype, Data::Struct(data)) => {
            let ty = &data
                .fields
                .iter()
                .next()
                .expect("a newtype has one field")
                .ty;
            (
                quote!(),
                view_of(ty),
                quote!(<#ty as #p::Project>::rule()),
                quote!(<#ty as #p::Project>::view(#p::Checked::__part(__dcbor_node))),
            )
        }
        (Shape::Unit, _) => (
            quote!(),
            quote!(()),
            quote!(<() as #p::Project>::rule()),
            quote!(<() as #p::Project>::view(#p::Checked::__part(__dcbor_node))),
        ),
        // An enum without payloads is read by value, as a scalar is: a second
        // type of the same variants would hold nothing more.
        (Shape::Enum(variants), Data::Enum(_))
            if variants
                .iter()
                .all(|variant| matches!(variant.kind, VariantKind::Unit)) =>
        {
            let discriminants: Vec<_> = variants.iter().map(|v| v.discriminant).collect();
            let idents = variants.iter().map(|variant| &variant.ident);
            let rules = static_array(
                discriminants
                    .iter()
                    .map(|n| quote!(#p::Variant::new(#n, #p::Payload::Unit))),
            );
            (
                quote!(),
                quote!(#name #tg),
                quote!(#p::Rule::Variants(#rules)),
                quote! {
                    match #p::__variant_of(__dcbor_node).0 {
                        #(#discriminants => #name::#idents,)*
                        _ => #p::__unchecked(),
                    }
                },
            )
        }
        (Shape::Enum(variants), Data::Enum(data)) => {
            let mut declarations = Vec::new();
            let mut rules = Vec::new();
            let mut views = Vec::new();
            for (variant, native) in variants.iter().zip(&data.variants) {
                let discriminant = variant.discriminant;
                let ident = &variant.ident;
                match (&variant.kind, &native.fields) {
                    (VariantKind::Unit, _) => {
                        declarations.push(quote!(#ident));
                        rules.push(quote!(#p::Variant::new(#discriminant, #p::Payload::Unit)));
                        views.push(quote!(#discriminant => #view_name::#ident));
                    }
                    (VariantKind::Tuple(_), Fields::Unnamed(fields)) => {
                        let types: Vec<&Type> = fields.unnamed.iter().map(|f| &f.ty).collect();
                        let viewed = types.iter().map(|ty| view_of(ty));
                        declarations.push(quote!(#ident(#(#viewed),*)));
                        let payload = static_array(
                            types
                                .iter()
                                .map(|ty| quote!(<#ty as #p::Project>::rule as #p::RuleOf)),
                        );
                        rules.push(quote! {
                            #p::Variant::new(#discriminant, #p::Payload::Tuple(#payload))
                        });
                        views.push(quote! {
                            #discriminant => #view_name::#ident(#(
                                <#types as #p::Project>::view(
                                    #p::Checked::__part(#p::__next(&mut __dcbor_payload)),
                                )
                            ),*)
                        });
                    }
                    (VariantKind::Named(fields), Fields::Named(declared)) => {
                        let fields = keyed(fields, declared);
                        let named = map_declarations(&fields, declared);
                        declarations.push(quote!(#ident { #(#named),* }));
                        let rule = fields_rule(&fields, schema.closed);
                        rules.push(quote! {
                            #p::Variant::new(#discriminant, #p::Payload::Named(#rule))
                        });
                        let initializers = map_view(&fields);
                        views.push(quote! {
                            #discriminant => {
                                let __dcbor_node = #p::__next(&mut __dcbor_payload);
                                #view_name::#ident { #(#initializers),* }
                            }
                        });
                    }
                    _ => unreachable!("validated variant kinds match their fields"),
                }
            }
            let rules = static_array(rules);
            (
                quote! {
                    /// The view of a checked value over a validated document
                    /// (`dcbor::bounded::decode::project`).
                    #vis enum #view_name #vig #vwc {
                        #(#declarations,)*
                        #[doc(hidden)]
                        __DcborMarker(::core::convert::Infallible, #marker),
                    }
                },
                quote!(#view_name #vtg),
                quote!(#p::Rule::Variants(#rules)),
                quote! {
                    #[allow(unused_mut, unused_variables)]
                    let (__dcbor_discriminant, mut __dcbor_payload) =
                        #p::__variant_of(__dcbor_node);
                    match __dcbor_discriminant {
                        #(#views,)*
                        _ => #p::__unchecked(),
                    }
                },
            )
        }
        _ => unreachable!("validated schema shapes match their data"),
    };
    let rule = match schema.tag {
        Some(tag) => quote!(#p::Rule::Tagged { tag: #tag, value: || #rule }),
        None => rule,
    };
    quote! {
        #definition
        impl #ig #p::Project for #name #tg #wc {
            type View<'__dcbor_d, '__dcbor_a> = #view_type;

            fn rule() -> #p::Rule {
                #rule
            }

            fn view<'__dcbor_d, '__dcbor_a>(
                __dcbor_checked: #p::Checked<'__dcbor_d, '__dcbor_a, Self>,
            ) -> Self::View<'__dcbor_d, '__dcbor_a> {
                let __dcbor_node = __dcbor_checked.node();
                #tagged
                #view
            }
        }
    }
}
