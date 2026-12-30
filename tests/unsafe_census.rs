//! The census of this crate's unsafe trust boundaries: every module whose
//! own code holds `unsafe`, and every module that can write state such code
//! relies on. The soundness of unsafe code rests on state the safe code
//! within its privacy boundary maintains (a length, a capacity, a phase, an
//! offset, which variant pairs a slot with its source), so the unit of trust
//! is that privacy boundary, not the `unsafe fn` body: a mutant of safe code
//! anywhere in it can set up what the unsafe code relies on. The mutation
//! campaign's Miri layer (`mutation-evidence.sh`) judges every native
//! survivor inside such a module under Miri, and every comparison there goes
//! through the boundary seam ([`boundary_violations`]).
//!
//! A module's own code is its items outside its nested inline modules. It
//! holds `unsafe` when its tokens contain the keyword (a block, a function,
//! an impl, a trait, or a macro's tokens), or when it invokes a macro of this
//! crate whose definition contains it: the expansion is the invoking module's
//! code and reaches its private items. Doc text is a literal, never a
//! keyword.
//!
//! A module is tainted when it lies in the trust boundary of a shipped module
//! holding `unsafe`: that module and its descendants, which see its private
//! items, and every scope a field or an enum it declares is exposed to by a
//! restricted visibility (`pub(crate)`, `pub(super)`, `pub(in path)`), whose
//! code can construct or write that state ([`Module::exposures`]). A `pub`
//! field or enum extends no boundary: code outside the crate reaches it too,
//! so the unsafe code may not rely on it, and its module's API must be sound
//! against any value of it.
//!
//! A module is test code when it or an ancestor is compiled only under
//! `cfg(test)` (`source_tree::test_only`): it is never mutated (cargo-mutants
//! skips every node so attributed, `visit.rs` `attrs_excluded`), so it is no
//! trust boundary of the shipped crate, and the reach map does not require it
//! reached under Miri. So is an item of a shipped module so compiled, or an
//! item of one of its impls or traits: its line span is recorded with its
//! module.
//!
//! The walk is the crate's one module walk (`source_tree`). With
//! `DCBOR_UNSAFE_CENSUS` naming a file, the census is published there, a
//! record of one row per module (`dcbor_census`, the one definition of its
//! rows, which the gate reads): its file, path, line span, whether its own
//! code holds `unsafe`, whether it is tainted, whether it is test code, and
//! the line spans of its own test-only items; then one row per `cfg`
//! predicate of the crate's sources and tests, which the gate requires to
//! hold in some build it makes (`tests/gate`, `cfgs`).

mod source_tree;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use dcbor_census::CensusModule;
use proc_macro2::{Delimiter, Spacing, TokenStream, TokenTree};
use quote::ToTokens;
use source_tree::Tree;
use syn::spanned::Spanned;
use syn::visit::Visit;
use syn::{Attribute, ImplItem, Item, ItemMod, TraitItem, UseTree};

/// The variable naming the file the census is written to.
const OUTPUT: &str = "DCBOR_UNSAFE_CENSUS";

/// One module of the crate.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Module {
    /// The file it lies in, relative to the crate root.
    file: String,
    /// Its path from the crate root, `crate` for the root.
    path: String,
    /// Its line span within `file`: the whole file for a file module, its
    /// braces for an inline one.
    start: usize,
    end: usize,
    /// The index of its parent in the census, `None` for the root.
    parent: Option<usize>,
    /// Its own declaration compiles it only under `cfg(test)`.
    test_only: bool,
    /// Its own declaration compiles it only under `cfg(kani)`: a
    /// verification harness, compiled only by `cargo kani`, never shipped.
    verification_only: bool,
    /// The line spans of its own items compiled only under `cfg(test)`,
    /// and of such items of its impls and traits.
    test_items: Vec<(usize, usize)>,
    /// The `unsafe` keyword in its own code.
    unsafe_tokens: bool,
    /// The macros its own code invokes, by name.
    invoked: BTreeSet<String>,
    /// The statics its own code defines outside its test-only items, a
    /// function's included, by name and line; a `thread_local!` as
    /// `thread_local!`.
    statics: Vec<(String, usize)>,
    /// The paths into the standard library's `sync` its own code names
    /// outside its test-only items (`core::sync::atomic::AtomicBool`,
    /// `alloc::sync::Arc`), `use` trees flattened, by path and line.
    sync_paths: Vec<(String, usize)>,
    /// The paths into the standard library's `thread` its own code names
    /// outside its test-only items (`std::thread`, `std::thread::current`),
    /// as [`Module::sync_paths`].
    thread_paths: Vec<(String, usize)>,
    /// The routes into a tag store ([`TAG_STORE_ROUTES`]) its own code names
    /// outside its test-only items, by name and line.
    tag_routes: Vec<(String, usize)>,
    /// The bucket accessors ([`BUCKET_ACCESSORS`]) its own code names outside
    /// its test-only items, by name and line.
    bucket_reads: Vec<(String, usize)>,
    /// What its own code names outside its test-only items that would
    /// allocate other than through the global allocator: a name of
    /// [`ALLOCATOR_NAMES`], or a path into the standard library's `alloc`
    /// module ending in `Allocator`, by name and line.
    allocators: Vec<(String, usize)>,
    /// The comparisons and bound calls its own code makes outside its
    /// test-only items and outside the seam ([`BoundarySites`]).
    boundary_sites: Vec<BoundarySite>,
    /// Each call its own code makes of a binding's own method
    /// ([`BINDING_METHODS`]) outside its test-only items, by the function it
    /// lies in, the method and the line ([`binding_calls`]).
    binding_calls: Vec<(String, String, usize)>,
    /// Each `unsafe impl` of a governed trait ([`UNSAFE_TRAITS`]) its own
    /// code writes outside its test-only items, a macro's transcribers
    /// included ([`UnsafeImpls`]).
    unsafe_impls: Vec<UnsafeImpl>,
    /// The scopes its own code's state is writable in beyond itself: each
    /// struct or union field, and each enum (its variants constructible
    /// wherever it is visible), declared outside its test-only items with a
    /// restricted visibility, by the absolute path of the module that
    /// visibility names (`crate` for `pub(crate)`) and the declaration's
    /// line ([`exposures`]).
    exposures: Vec<(String, usize)>,
}

/// Why a module lies in an unsafe trust boundary ([`Census::taints`]).
#[derive(Clone, Debug, PartialEq, Eq)]
enum Taint {
    /// It or the ancestor at this index holds `unsafe`: it sees that
    /// module's private items.
    Holder(usize),
    /// The shipped module at `holder`, holding `unsafe`, declares a field or
    /// an enum at `line` of its file with a restricted visibility naming
    /// `scope`, which contains it: its code can construct or write that
    /// state.
    Exposure {
        holder: usize,
        scope: String,
        line: usize,
    },
}

/// One `unsafe impl` of a governed trait ([`UNSAFE_TRAITS`]) in a module's
/// own code: the trait, the site writing it (the implementing type, or the
/// `macro_rules!` definition whose transcriber holds it) and the line of its
/// `unsafe`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct UnsafeImpl {
    trait_name: String,
    site: String,
    line: usize,
}

/// One comparison or bound call the boundary rule governs: the function or
/// constant it lies in (the outermost named one, a method as
/// `Owner::method`, a macro's definition as `macro_rules! name`), its line,
/// what it is (`<`, `min`, `checked_add`, `+`, ...), and whether an operand
/// extracts a bound's raw limit (`raw_limit`), a bypass of the seam.
#[derive(Clone, Debug, PartialEq, Eq)]
struct BoundarySite {
    function: String,
    line: usize,
    what: String,
    raw: bool,
}

/// Whether a method or function of this name is one the boundary rule
/// governs: a limit taken (`min`, `max`, `clamp`), an ordering (`cmp`,
/// `partial_cmp`), or arithmetic whose overflow it handles (`checked_`,
/// `saturating_`, `wrapping_`, `overflowing_`).
fn governed(name: &str) -> bool {
    matches!(name, "min" | "max" | "clamp" | "cmp" | "partial_cmp")
        || ["checked_", "saturating_", "wrapping_", "overflowing_"]
            .iter()
            .any(|prefix| name.starts_with(prefix))
}

/// The operator the boundary rule governs in `expr`, if any: an ordering;
/// plain arithmetic, `+`, `-` or `*`, assigning or not, whose overflow
/// nothing handles; or an equality one side of which is a measure
/// ([`measures`]), a length tested against a limit. Any other equality is
/// not governed: its tokens do not tell a count held in a variable from a
/// phase, a flag or a tag, so an equality of two such counts is not found.
fn governed_operator(expr: &syn::ExprBinary) -> Option<&'static str> {
    use syn::BinOp;
    Some(match expr.op {
        BinOp::Lt(_) => "<",
        BinOp::Le(_) => "<=",
        BinOp::Gt(_) => ">",
        BinOp::Ge(_) => ">=",
        BinOp::Add(_) => "+",
        BinOp::Sub(_) => "-",
        BinOp::Mul(_) => "*",
        BinOp::AddAssign(_) => "+=",
        BinOp::SubAssign(_) => "-=",
        BinOp::MulAssign(_) => "*=",
        BinOp::Eq(_) if measures(&expr.left) || measures(&expr.right) => "==",
        BinOp::Ne(_) if measures(&expr.left) || measures(&expr.right) => "!=",
        _ => return None,
    })
}

/// Whether `expr` is a measure: a call of `len` or `capacity`, through
/// references, parentheses, casts and the operands of arithmetic
/// (`parts.len() + 1`).
fn measures(expr: &syn::Expr) -> bool {
    use syn::BinOp;
    match expr {
        syn::Expr::MethodCall(call) => call.method == "len" || call.method == "capacity",
        syn::Expr::Binary(binary) => {
            matches!(
                binary.op,
                BinOp::Add(_) | BinOp::Sub(_) | BinOp::Mul(_) | BinOp::Div(_) | BinOp::Rem(_)
            ) && (measures(&binary.left) || measures(&binary.right))
        }
        syn::Expr::Reference(reference) => measures(&reference.expr),
        syn::Expr::Paren(paren) => measures(&paren.expr),
        syn::Expr::Cast(cast) => measures(&cast.expr),
        _ => false,
    }
}

/// The comparisons, arithmetic and bound calls of the visited items that do
/// not go through the seam: every operator [`governed_operator`] names, and
/// every call of a [`governed`] name, except `clamp` on a bound
/// (`Bound::new(..)` or a local bound from one), which is the seam's own. A
/// macro's arguments are code
/// too: they are visited as expressions (`cost!(..)`, `assert!(..)`; for
/// `matches!`, its scrutinee and guard), except a `boundary!` invocation's,
/// the seam's own comparison; a macro whose arguments are not expressions is
/// a site of its own, so no form of code hides a comparison from the rule.
#[derive(Default)]
struct BoundarySites {
    function: Option<String>,
    /// The type of the `impl` block, or the trait, whose items are being
    /// visited: a method's site is `Owner::method`, so an exemption names
    /// exactly one function, never every function of that name in its
    /// module.
    owner: Option<String>,
    bounds: BTreeSet<String>,
    found: Vec<BoundarySite>,
}

/// The name of an `impl` block's self type: its path's last segment
/// (`Storage` for `Storage<T, P, O>`), through references and groups; the
/// whole type's tokens for any other type.
fn self_type_name(ty: &syn::Type) -> String {
    match ty {
        syn::Type::Path(path) => path
            .path
            .segments
            .last()
            .map(|last| last.ident.to_string())
            .unwrap_or_else(|| ty.to_token_stream().to_string()),
        syn::Type::Reference(reference) => self_type_name(&reference.elem),
        syn::Type::Group(group) => self_type_name(&group.elem),
        syn::Type::Paren(paren) => self_type_name(&paren.elem),
        other => other.to_token_stream().to_string(),
    }
}

impl BoundarySites {
    /// Visit `visit` with `owner` as the owner of the items it reaches.
    fn owned(&mut self, owner: String, visit: impl FnOnce(&mut Self)) {
        let outer = self.owner.replace(owner);
        visit(self);
        self.owner = outer;
    }

    /// `name` as its site names it: `Owner::name` inside an `impl` block or
    /// a trait, `name` otherwise.
    fn qualified(&self, name: &syn::Ident) -> String {
        match &self.owner {
            Some(owner) => format!("{owner}::{name}"),
            None => name.to_string(),
        }
    }

    /// Visit `visit` as the item `name`, unless already within one: a nested
    /// item counts toward its outermost named item.
    fn within(&mut self, name: String, visit: impl FnOnce(&mut Self)) {
        if self.function.is_some() {
            visit(self);
            return;
        }
        self.function = Some(name);
        visit(self);
        self.function = None;
        self.bounds.clear();
    }

    fn record(&mut self, line: usize, what: String, raw: bool) {
        let function = self
            .function
            .clone()
            .unwrap_or_else(|| "<item>".to_string());
        self.found.push(BoundarySite {
            function,
            line,
            what,
            raw,
        });
    }

    /// The sites of a `macro_rules!` definition, `tokens` (its name and body,
    /// or its arms): each arm's transcriber ([`macro_arguments::transcribers`])
    /// visited as code is ([`macro_arguments::code`]). A transcriber that
    /// parses as no code, or an arm that is not `(matcher) => {transcriber}`,
    /// is a site of its own.
    fn definition(&mut self, tokens: TokenStream) {
        let (arms, unparsed) = macro_arguments::transcribers(tokens);
        for (body, line) in arms {
            match macro_arguments::code(body) {
                Some(code) => code.visit(self),
                None => self.record(line, "macro_rules!: a body not parsed".to_string(), false),
            }
        }
        if let Some(line) = unparsed {
            self.record(line, "macro_rules!: an arm not parsed".to_string(), false);
        }
    }

    /// Whether `expr` is a bound: `Bound::new(..)`, or a local bound from one.
    fn is_bound(&self, expr: &syn::Expr) -> bool {
        match expr {
            syn::Expr::Call(call) => matches!(&*call.func, syn::Expr::Path(path)
                if path.path.segments.len() >= 2
                    && path.path.segments[path.path.segments.len() - 2].ident == "Bound"
                    && path.path.segments[path.path.segments.len() - 1].ident == "new"),
            syn::Expr::Path(path) => path
                .path
                .get_ident()
                .is_some_and(|ident| self.bounds.contains(&ident.to_string())),
            syn::Expr::Paren(paren) => self.is_bound(&paren.expr),
            _ => false,
        }
    }
}

/// Whether `expr` names `raw_limit`: an operand extracting a bound's limit.
fn extracts(expr: &syn::Expr) -> bool {
    names(expr.to_token_stream(), "raw_limit")
}

impl<'ast> Visit<'ast> for BoundarySites {
    fn visit_item_fn(&mut self, item: &'ast syn::ItemFn) {
        self.within(item.sig.ident.to_string(), |this| {
            syn::visit::visit_item_fn(this, item)
        });
    }

    fn visit_item_impl(&mut self, item: &'ast syn::ItemImpl) {
        self.owned(self_type_name(&item.self_ty), |this| {
            syn::visit::visit_item_impl(this, item)
        });
    }

    fn visit_item_trait(&mut self, item: &'ast syn::ItemTrait) {
        self.owned(item.ident.to_string(), |this| {
            syn::visit::visit_item_trait(this, item)
        });
    }

    fn visit_impl_item_fn(&mut self, item: &'ast syn::ImplItemFn) {
        self.within(self.qualified(&item.sig.ident), |this| {
            syn::visit::visit_impl_item_fn(this, item)
        });
    }

    fn visit_trait_item_fn(&mut self, item: &'ast syn::TraitItemFn) {
        self.within(self.qualified(&item.sig.ident), |this| {
            syn::visit::visit_trait_item_fn(this, item)
        });
    }

    // A definition's sites are its own, by the macro's name, whatever
    // function its transcribers write them in: one exemption names one
    // definition, never every one of its module.
    fn visit_item_macro(&mut self, item: &'ast syn::ItemMacro) {
        match &item.ident {
            Some(name) => self.within(format!("macro_rules! {name}"), |this| {
                syn::visit::visit_item_macro(this, item)
            }),
            None => syn::visit::visit_item_macro(self, item),
        }
    }

    // A constant, and a `const` block, is evaluated at compile time from
    // types and constants alone: no comparison in it depends on data, and a
    // failed assertion in it is a compile error (E0080). Its sites are not
    // visited. A `const fn` is not one: it runs at run time too.
    fn visit_item_const(&mut self, _: &'ast syn::ItemConst) {}

    fn visit_impl_item_const(&mut self, _: &'ast syn::ImplItemConst) {}

    fn visit_trait_item_const(&mut self, _: &'ast syn::TraitItemConst) {}

    fn visit_expr_const(&mut self, _: &'ast syn::ExprConst) {}

    fn visit_local(&mut self, local: &'ast syn::Local) {
        if let (syn::Pat::Ident(pattern), Some(init)) = (&local.pat, &local.init)
            && self.is_bound(&init.expr)
        {
            self.bounds.insert(pattern.ident.to_string());
        }
        syn::visit::visit_local(self, local);
    }

    fn visit_expr_binary(&mut self, expr: &'ast syn::ExprBinary) {
        if let Some(what) = governed_operator(expr) {
            let raw = extracts(&expr.left) || extracts(&expr.right);
            self.record(expr.op.span().start().line, what.to_string(), raw);
        }
        syn::visit::visit_expr_binary(self, expr);
    }

    fn visit_expr_method_call(&mut self, expr: &'ast syn::ExprMethodCall) {
        let name = expr.method.to_string();
        if governed(&name) && !(name == "clamp" && self.is_bound(&expr.receiver)) {
            let raw = extracts(&expr.receiver) || expr.args.iter().any(extracts);
            self.record(expr.method.span().start().line, name, raw);
        }
        syn::visit::visit_expr_method_call(self, expr);
    }

    fn visit_expr_call(&mut self, expr: &'ast syn::ExprCall) {
        if let syn::Expr::Path(path) = &*expr.func
            && let Some(last) = path.path.segments.last()
            && governed(&last.ident.to_string())
        {
            let raw = expr.args.iter().any(extracts);
            self.record(last.ident.span().start().line, last.ident.to_string(), raw);
        }
        syn::visit::visit_expr_call(self, expr);
    }

    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        let Some(name) = mac.path.segments.last().map(|last| last.ident.to_string()) else {
            return;
        };
        if name == "boundary" {
            return;
        }
        if name == "macro_rules" {
            // A definition: its body is code once it expands, but holds `$`
            // fragments no parser reads as expressions. Its tokens are
            // scanned instead: each governed call and each comparison is a
            // site of the item defining it.
            self.definition(mac.tokens.clone());
            return;
        }
        let line = mac.path.span().start().line;
        // The arguments are parsed from the invocation's own tokens, so each
        // site keeps its line; they are visited under this item.
        match macro_arguments::invocation(&name, mac.tokens.clone()) {
            Some(macro_arguments::Arguments::Expressions(arguments)) => {
                for argument in &arguments {
                    <Self as Visit<'_>>::visit_expr(self, argument);
                }
            }
            Some(macro_arguments::Arguments::Items(items)) => {
                for item in &items {
                    <Self as Visit<'_>>::visit_item(self, item);
                }
            }
            None => self.record(line, format!("{name}!: arguments not expressions"), false),
        }
    }
}

/// The parsers of macro code the boundary rule visits: an invocation's
/// arguments, and a definition's transcribers.
mod macro_arguments {
    use std::collections::BTreeMap;

    use proc_macro2::{Delimiter, Group, Ident, Literal, Punct, Spacing, TokenStream, TokenTree};
    use syn::parse::{ParseStream, Parser};
    use syn::punctuated::Punctuated;
    use syn::visit::Visit;
    use syn::{Expr, Item, Pat, Stmt, Token, Type};

    /// What a substituted transcriber parsed as: the code a definition
    /// expands to, visited as written code is.
    pub(super) enum Code {
        Items(Vec<Item>),
        Statements(Vec<Stmt>),
        Expression(Box<Expr>),
    }

    impl Code {
        /// Visit the code with `visitor`, as its items, its statements or
        /// its one expression.
        pub(super) fn visit<V>(&self, visitor: &mut V)
        where
            V: for<'ast> Visit<'ast>,
        {
            match self {
                Self::Items(items) => {
                    for item in items {
                        Visit::visit_item(visitor, item);
                    }
                }
                Self::Statements(statements) => {
                    for statement in statements {
                        Visit::visit_stmt(visitor, statement);
                    }
                }
                Self::Expression(expr) => Visit::visit_expr(visitor, expr),
            }
        }
    }

    /// A substituted transcriber, `body`, parsed as items, statements or one
    /// expression, the first it parses as; `None` when it is none of them.
    pub(super) fn code(body: TokenStream) -> Option<Code> {
        if let Ok(file) = syn::parse2::<syn::File>(body.clone()) {
            Some(Code::Items(file.items))
        } else if let Ok(statements) = syn::Block::parse_within.parse2(body.clone()) {
            Some(Code::Statements(statements))
        } else {
            syn::parse2::<Expr>(body)
                .ok()
                .map(|expr| Code::Expression(Box::new(expr)))
        }
    }

    /// The arms of a `macro_rules!` definition, `tokens` (its name and body,
    /// or its arms): each arm's transcriber with its fragments substituted
    /// by their kinds ([`substitute`]), and the line it begins on, in order;
    /// then the line of the first arm that is not `(matcher) =>
    /// {transcriber}`, if one is not, the arms after it unread.
    pub(super) fn transcribers(tokens: TokenStream) -> (Vec<(TokenStream, usize)>, Option<usize>) {
        let mut trees: Vec<TokenTree> = tokens.into_iter().collect();
        if let [TokenTree::Ident(_), TokenTree::Group(body)] = trees.as_slice() {
            trees = body.stream().into_iter().collect();
        }
        let mut arms = Vec::new();
        let mut at = 0;
        while at < trees.len() {
            let arm = (
                trees.get(at),
                trees.get(at + 1),
                trees.get(at + 2),
                trees.get(at + 3),
            );
            let (
                Some(TokenTree::Group(matcher)),
                Some(TokenTree::Punct(equals)),
                Some(TokenTree::Punct(greater)),
                Some(TokenTree::Group(transcriber)),
            ) = arm
            else {
                return (arms, Some(trees[at].span().start().line));
            };
            if equals.as_char() != '=' || greater.as_char() != '>' {
                return (arms, Some(equals.span().start().line));
            }
            let mut kinds = BTreeMap::new();
            fragment_kinds(matcher.stream(), &mut kinds);
            arms.push((
                substitute(transcriber.stream(), &kinds),
                transcriber.span().start().line,
            ));
            at += 4;
            if matches!(trees.get(at), Some(TokenTree::Punct(punct)) if punct.as_char() == ';') {
                at += 1;
            }
        }
        (arms, None)
    }

    /// What an invocation's arguments parsed as.
    pub(super) enum Arguments {
        Expressions(Vec<Expr>),
        Items(Vec<Item>),
    }

    /// The arguments of an invocation of `name`, `tokens`: for `matches!`,
    /// its scrutinee and guard; otherwise comma-separated expressions, then
    /// items, then pieces separated by commas and `=>`, each an expression
    /// or a type (`floats!(f16 => f16::ZERO)`). None when they are none of
    /// these.
    pub(super) fn invocation(name: &str, tokens: TokenStream) -> Option<Arguments> {
        if name == "matches" {
            return matched.parse2(tokens).ok().map(Arguments::Expressions);
        }
        if let Ok(expressions) = expressions.parse2(tokens.clone()) {
            return Some(Arguments::Expressions(expressions));
        }
        if let Ok(file) = syn::parse2::<syn::File>(tokens.clone()) {
            return Some(Arguments::Items(file.items));
        }
        mapped(tokens).map(Arguments::Expressions)
    }

    /// Pieces separated by top-level commas and `=>`: each an expression,
    /// collected, or a type, which holds none; any other piece refuses all.
    fn mapped(tokens: TokenStream) -> Option<Vec<Expr>> {
        let trees: Vec<TokenTree> = tokens.into_iter().collect();
        let mut pieces: Vec<Vec<TokenTree>> = vec![Vec::new()];
        let mut at = 0;
        while at < trees.len() {
            match &trees[at] {
                TokenTree::Punct(comma) if comma.as_char() == ',' => pieces.push(Vec::new()),
                TokenTree::Punct(equals)
                    if equals.as_char() == '='
                        && equals.spacing() == Spacing::Joint
                        && matches!(trees.get(at + 1),
                            Some(TokenTree::Punct(greater)) if greater.as_char() == '>') =>
                {
                    pieces.push(Vec::new());
                    at += 1;
                }
                other => pieces
                    .last_mut()
                    .expect("pieces start with one")
                    .push(other.clone()),
            }
            at += 1;
        }
        let mut found = Vec::new();
        for piece in pieces.into_iter().filter(|piece| !piece.is_empty()) {
            let tokens: TokenStream = piece.into_iter().collect();
            if let Ok(expr) = syn::parse2::<Expr>(tokens.clone()) {
                found.push(expr);
            } else if syn::parse2::<Type>(tokens).is_err() {
                return None;
            }
        }
        Some(found)
    }

    /// Each fragment a matcher declares, `$name:kind`, by name.
    pub(super) fn fragment_kinds(tokens: TokenStream, kinds: &mut BTreeMap<String, String>) {
        let trees: Vec<TokenTree> = tokens.into_iter().collect();
        for (at, tree) in trees.iter().enumerate() {
            match tree {
                TokenTree::Group(group) => fragment_kinds(group.stream(), kinds),
                TokenTree::Punct(dollar) if dollar.as_char() == '$' => {
                    if let (
                        Some(TokenTree::Ident(name)),
                        Some(TokenTree::Punct(colon)),
                        Some(TokenTree::Ident(kind)),
                    ) = (trees.get(at + 1), trees.get(at + 2), trees.get(at + 3))
                        && colon.as_char() == ':'
                    {
                        kinds.insert(name.to_string(), kind.to_string());
                    }
                }
                _ => {}
            }
        }
    }

    /// A transcriber with each fragment `$name` replaced by code of its kind
    /// at the fragment's span, `$crate` by `crate`, and each repetition
    /// `$( .. ) sep op` by one copy of its contents: a visibility, an item or
    /// a statement by nothing, a block by `{}`, a literal by `0`, a lifetime
    /// by one, any other kind by an identifier, which parses as an
    /// expression, a type, a pattern, a path or a name.
    pub(super) fn substitute(tokens: TokenStream, kinds: &BTreeMap<String, String>) -> TokenStream {
        let trees: Vec<TokenTree> = tokens.into_iter().collect();
        let mut out: Vec<TokenTree> = Vec::new();
        let mut at = 0;
        while at < trees.len() {
            match &trees[at] {
                TokenTree::Punct(dollar) if dollar.as_char() == '$' => match trees.get(at + 1) {
                    Some(TokenTree::Ident(name)) => {
                        let span = name.span();
                        let placeholder = || TokenTree::Ident(Ident::new("__fragment", span));
                        if name == "crate" {
                            out.push(TokenTree::Ident(name.clone()));
                        } else {
                            match kinds.get(&name.to_string()).map(String::as_str) {
                                Some("vis" | "item" | "stmt") => {}
                                Some("block") => {
                                    let mut block =
                                        Group::new(Delimiter::Brace, TokenStream::new());
                                    block.set_span(span);
                                    out.push(TokenTree::Group(block));
                                }
                                Some("literal") => {
                                    let mut zero = Literal::usize_unsuffixed(0);
                                    zero.set_span(span);
                                    out.push(TokenTree::Literal(zero));
                                }
                                Some("lifetime") => {
                                    let mut quote = Punct::new('\'', Spacing::Joint);
                                    quote.set_span(span);
                                    out.push(TokenTree::Punct(quote));
                                    out.push(placeholder());
                                }
                                _ => out.push(placeholder()),
                            }
                        }
                        at += 2;
                    }
                    Some(TokenTree::Group(repeated)) => {
                        out.extend(substitute(repeated.stream(), kinds));
                        at += 2;
                        let operator = |tree: Option<&TokenTree>| {
                            matches!(tree, Some(TokenTree::Punct(op))
                                if matches!(op.as_char(), '*' | '+' | '?'))
                        };
                        if operator(trees.get(at)) {
                            at += 1;
                        } else if trees.get(at).is_some() && operator(trees.get(at + 1)) {
                            at += 2;
                        }
                    }
                    _ => {
                        out.push(trees[at].clone());
                        at += 1;
                    }
                },
                TokenTree::Group(group) => {
                    let mut copied =
                        Group::new(group.delimiter(), substitute(group.stream(), kinds));
                    copied.set_span(group.span());
                    out.push(TokenTree::Group(copied));
                    at += 1;
                }
                other => {
                    out.push(other.clone());
                    at += 1;
                }
            }
        }
        out.into_iter().collect()
    }

    /// Comma-separated expressions, a trailing comma allowed.
    pub(super) fn expressions(input: ParseStream) -> syn::Result<Vec<Expr>> {
        Ok(Punctuated::<Expr, Token![,]>::parse_terminated(input)?
            .into_iter()
            .collect())
    }

    /// `matches!(scrutinee, pattern if guard)`: the scrutinee and the guard,
    /// the expressions of the invocation; the pattern holds none.
    pub(super) fn matched(input: ParseStream) -> syn::Result<Vec<Expr>> {
        let scrutinee: Expr = input.parse()?;
        input.parse::<Token![,]>()?;
        Pat::parse_multi_with_leading_vert(input)?;
        let mut found = vec![scrutinee];
        if input.peek(Token![if]) {
            input.parse::<Token![if]>()?;
            found.push(input.parse()?);
        }
        if input.peek(Token![,]) {
            input.parse::<Token![,]>()?;
        }
        if !input.is_empty() {
            return Err(input.error("tokens after a matches! guard"));
        }
        Ok(found)
    }
}

/// The accessors that read a hash table's buckets: a group scan, one
/// bucket's entry, one control byte. The engine's one bucket traversal
/// (`encoding::buckets::BucketCursor`) is the only shipped code that reads
/// them, each window admitted before it is inspected; any other reader would
/// inspect controls no admission covers.
const BUCKET_ACCESSORS: &[&str] = &["next_full_bucket", "get_bucket", "bucket_state"];

/// The one module whose shipped code reads buckets ([`BUCKET_ACCESSORS`]).
const BUCKET_TRAVERSAL: &str = "crate::bounded::encoding::buckets";

/// The names through which code allocates other than through the global
/// allocator, or replaces it: a global allocator's trait and attribute, and
/// the unstable allocator API's feature.
const ALLOCATOR_NAMES: &[&str] = &["GlobalAlloc", "global_allocator", "allocator_api"];

/// Every name through which code reaches a tag store: the store and its
/// trait, the registration of this crate's tags, the lookup over a store,
/// a store's summarizers, and every formatting entry point that takes a
/// store (the options' `tags`, the annotated forms and the summary). The
/// crate keeps no store of its own (no shipped static,
/// [`no_shipped_code_keeps_state_in_a_static`]), so a store reaches code
/// only through one of these names.
const TAG_STORE_ROUTES: &[&str] = &[
    "TagsStore",
    "TagsStoreTrait",
    "register_tags_in",
    "tags_for_values",
    "CBORSummarizer",
    "DiagFormatOpts",
    "HexFormatOpts",
    "diagnostic_annotated",
    "summary",
    "hex_annotated",
    "diagnostic_opt",
    "hex_opt",
];

/// The paths into the standard library's modules `modules` (`core::sync`,
/// `std::thread`, under `core`, `std` or `alloc`) that the visited items
/// name: every path written in code, and every leaf of a `use` tree as its
/// full path, the module itself included (`use std::thread;`).
struct StdPaths {
    modules: &'static [&'static str],
    found: Vec<(String, usize)>,
}

impl StdPaths {
    fn new(modules: &'static [&'static str]) -> Self {
        Self {
            modules,
            found: Vec::new(),
        }
    }

    fn record(&mut self, segments: &[String], line: usize) {
        if let [root, module, ..] = segments
            && matches!(root.as_str(), "core" | "std" | "alloc")
            && self.modules.contains(&module.as_str())
        {
            self.found.push((segments.join("::"), line));
        }
    }

    fn use_tree(&mut self, prefix: &mut Vec<String>, tree: &UseTree) {
        let leaf = |this: &mut Self, prefix: &mut Vec<String>, name: String, line: usize| {
            prefix.push(name);
            this.record(prefix, line);
            prefix.pop();
        };
        match tree {
            UseTree::Path(path) => {
                prefix.push(path.ident.to_string());
                self.use_tree(prefix, &path.tree);
                prefix.pop();
            }
            UseTree::Name(name) => leaf(
                self,
                prefix,
                name.ident.to_string(),
                name.ident.span().start().line,
            ),
            UseTree::Rename(rename) => leaf(
                self,
                prefix,
                rename.ident.to_string(),
                rename.ident.span().start().line,
            ),
            UseTree::Glob(glob) => leaf(
                self,
                prefix,
                "*".to_string(),
                glob.star_token.span.start().line,
            ),
            UseTree::Group(group) => {
                for tree in &group.items {
                    self.use_tree(prefix, tree);
                }
            }
        }
    }
}

impl<'ast> Visit<'ast> for StdPaths {
    fn visit_path(&mut self, path: &'ast syn::Path) {
        let segments: Vec<String> = path
            .segments
            .iter()
            .map(|segment| segment.ident.to_string())
            .collect();
        self.record(&segments, path.span().start().line);
        syn::visit::visit_path(self, path);
    }

    fn visit_item_use(&mut self, item: &'ast syn::ItemUse) {
        self.use_tree(&mut Vec::new(), &item.tree);
    }
}

/// What one walk found: every module, the macros of the crate whose
/// definitions contain `unsafe`, and the shared tree's faults.
struct Census {
    tree: Tree,
    modules: Vec<Module>,
    unsafe_macros: BTreeSet<String>,
}

/// The `unsafe` keyword, invoked macro names and `unsafe`-bearing macro
/// definitions in `tokens`.
#[derive(Default)]
struct Scanned {
    unsafe_tokens: bool,
    invoked: BTreeSet<String>,
    unsafe_macros: BTreeSet<String>,
    /// Each `static` item defined (the `'static` lifetime is no item), by
    /// name and line, and each `thread_local!`.
    statics: Vec<(String, usize)>,
    /// Each route into a tag store ([`TAG_STORE_ROUTES`]) named, by name and
    /// line. Doc text is a literal, never a name.
    tag_routes: Vec<(String, usize)>,
    /// Each bucket accessor ([`BUCKET_ACCESSORS`]) named, by name and line.
    bucket_reads: Vec<(String, usize)>,
    /// Each name of [`ALLOCATOR_NAMES`], by name and line.
    allocators: Vec<(String, usize)>,
}

impl Scanned {
    fn scan(&mut self, tokens: TokenStream) {
        let trees: Vec<TokenTree> = tokens.into_iter().collect();
        for (at, tree) in trees.iter().enumerate() {
            match tree {
                TokenTree::Group(group) => self.scan(group.stream()),
                TokenTree::Ident(ident) => {
                    let name = ident.to_string();
                    if name == "unsafe" {
                        self.unsafe_tokens = true;
                    }
                    if TAG_STORE_ROUTES.contains(&name.as_str()) {
                        self.tag_routes
                            .push((name.clone(), ident.span().start().line));
                    }
                    if BUCKET_ACCESSORS.contains(&name.as_str()) {
                        self.bucket_reads
                            .push((name.clone(), ident.span().start().line));
                    }
                    if ALLOCATOR_NAMES.contains(&name.as_str()) {
                        self.allocators
                            .push((name.clone(), ident.span().start().line));
                    }
                    if name == "static" {
                        let lifetime = at
                            .checked_sub(1)
                            .and_then(|before| trees.get(before))
                            .is_some_and(|before| {
                                matches!(before, TokenTree::Punct(punct) if punct.as_char() == '\'')
                            });
                        // `static mut NAME`, and a lazy static's `static ref
                        // NAME` (`lazy_static!`): the name after the word.
                        let mut next = at + 1;
                        if matches!(trees.get(next), Some(TokenTree::Ident(word))
                            if word == "mut" || word == "ref")
                        {
                            next += 1;
                        }
                        if let (false, Some(TokenTree::Ident(defined))) =
                            (lifetime, trees.get(next))
                        {
                            self.statics
                                .push((defined.to_string(), ident.span().start().line));
                        }
                    }
                    let bang = matches!(trees.get(at + 1), Some(TokenTree::Punct(punct))
                        if punct.as_char() == '!' && punct.spacing() == Spacing::Alone);
                    if !bang {
                        continue;
                    }
                    if name == "thread_local" {
                        self.statics
                            .push(("thread_local!".to_string(), ident.span().start().line));
                    }
                    if name == "macro_rules" {
                        // A definition: `macro_rules! name { body }`.
                        if let (Some(TokenTree::Ident(defined)), Some(TokenTree::Group(body))) =
                            (trees.get(at + 2), trees.get(at + 3))
                        {
                            let mut inner = Scanned::default();
                            inner.scan(body.stream());
                            if inner.unsafe_tokens {
                                self.unsafe_macros.insert(defined.to_string());
                            }
                        }
                    } else if matches!(trees.get(at + 2), Some(TokenTree::Group(_))) {
                        self.invoked.insert(name);
                    }
                }
                TokenTree::Punct(_) | TokenTree::Literal(_) => {}
            }
        }
    }
}

impl Census {
    /// The module file at `path`, at `module_path`, under `parent`, compiled
    /// only under `cfg(test)` when `test_only`.
    fn module_file(
        &mut self,
        path: &Path,
        module_path: String,
        parent: Option<usize>,
        test_only: bool,
    ) {
        let Some(file) = self.tree.load(path) else {
            return;
        };
        let index = self.modules.len();
        self.module(
            &file.shown,
            &file.module_dir,
            module_path,
            (parent, test_only),
            (1, file.lines),
            &file.syntax.items,
        );
        // A file's inner attributes (`#![feature(..)]`) are its module's own
        // code, though no item carries them.
        let mut inner = Scanned::default();
        for attr in &file.syntax.attrs {
            inner.scan(attr.to_token_stream());
        }
        self.modules[index].allocators.extend(inner.allocators);
    }

    /// One module: its own items scanned, its nested modules recorded as
    /// its children, each with whether its declaration compiles it only
    /// under `cfg(test)`.
    fn module(
        &mut self,
        file: &str,
        module_dir: &Path,
        module_path: String,
        (parent, test_only): (Option<usize>, bool),
        (start, end): (usize, usize),
        items: &[Item],
    ) {
        let index = self.modules.len();
        self.modules.push(Module {
            file: file.to_string(),
            path: module_path.clone(),
            start,
            end,
            parent,
            test_only,
            verification_only: false,
            test_items: Vec::new(),
            unsafe_tokens: false,
            invoked: BTreeSet::new(),
            statics: Vec::new(),
            sync_paths: Vec::new(),
            thread_paths: Vec::new(),
            tag_routes: Vec::new(),
            bucket_reads: Vec::new(),
            allocators: Vec::new(),
            boundary_sites: Vec::new(),
            binding_calls: Vec::new(),
            unsafe_impls: Vec::new(),
            exposures: Vec::new(),
        });
        let mut calls = Vec::new();
        let mut exposed = Vec::new();
        let mut impls = UnsafeImpls::default();
        let mut own = Scanned::default();
        let mut sync = StdPaths::new(&["sync"]);
        let mut threads = StdPaths::new(&["thread"]);
        let mut alloc_paths = StdPaths::new(&["alloc"]);
        let mut boundaries = BoundarySites::default();
        let mut nested: Vec<&ItemMod> = Vec::new();
        let mut test_items = Vec::new();
        for item in items {
            match item {
                Item::Mod(module) => {
                    // A module's attributes are its declaration, in its
                    // parent's code; its contents are its own.
                    for attr in &module.attrs {
                        own.scan(attr.to_token_stream());
                    }
                    if module.unsafety.is_some() {
                        own.unsafe_tokens = true;
                    }
                    nested.push(module);
                }
                other => {
                    own.scan(other.to_token_stream());
                    if let Err(fault) = exposures(&module_path, other, &mut exposed) {
                        self.tree
                            .faults
                            .push(format!("{file}: {module_path}: {fault}"));
                    }
                    binding_calls(other, &mut calls);
                    impls.visit_item(other);
                    sync.visit_item(other);
                    threads.visit_item(other);
                    alloc_paths.visit_item(other);
                    boundaries.visit_item(other);
                    self.test_items(file, &module_path, other, &mut test_items);
                }
            }
        }
        self.unsafe_macros.extend(own.unsafe_macros);
        let shipped = |found: Vec<(String, usize)>| -> Vec<(String, usize)> {
            found
                .into_iter()
                .filter(|(_, line)| {
                    !test_items
                        .iter()
                        .any(|&(start, end)| start <= *line && *line <= end)
                })
                .collect()
        };
        let statics = shipped(own.statics);
        let sync_paths = shipped(sync.found);
        let thread_paths = shipped(threads.found);
        let tag_routes = shipped(own.tag_routes);
        let bucket_reads = shipped(own.bucket_reads);
        let exposures = shipped(exposed);
        let allocators = shipped(
            own.allocators
                .into_iter()
                .chain(
                    alloc_paths
                        .found
                        .into_iter()
                        .filter(|(path, _)| path.ends_with("::Allocator")),
                )
                .collect(),
        );
        let boundary_sites: Vec<BoundarySite> = boundaries
            .found
            .into_iter()
            .filter(|site| {
                !test_items
                    .iter()
                    .any(|&(start, end)| start <= site.line && site.line <= end)
            })
            .collect();
        let binding_calls: Vec<(String, String, usize)> = calls
            .into_iter()
            .filter(|(_, _, line)| {
                !test_items
                    .iter()
                    .any(|&(start, end)| start <= *line && *line <= end)
            })
            .collect();
        let unsafe_impls: Vec<UnsafeImpl> = impls
            .found
            .into_iter()
            .filter(|found| {
                !test_items
                    .iter()
                    .any(|&(start, end)| start <= found.line && found.line <= end)
            })
            .collect();
        let record = &mut self.modules[index];
        record.binding_calls = binding_calls;
        record.unsafe_impls = unsafe_impls;
        record.unsafe_tokens = own.unsafe_tokens;
        record.invoked = own.invoked;
        record.test_items = test_items;
        record.statics = statics;
        record.sync_paths = sync_paths;
        record.thread_paths = thread_paths;
        record.tag_routes = tag_routes;
        record.bucket_reads = bucket_reads;
        record.exposures = exposures;
        record.allocators = allocators;
        record.boundary_sites = boundary_sites;
        for module in nested {
            let name = module.ident.to_string();
            let child_path = format!("{module_path}::{name}");
            let test_only = match source_tree::test_only(&module.attrs) {
                Ok(test_only) => test_only,
                Err(error) => {
                    self.tree.faults.push(format!(
                        "{file}: {child_path}: its `cfg` does not parse: {error}"
                    ));
                    continue;
                }
            };
            // `#[cfg(kani)]` exactly: compiled only by `cargo kani`.
            let verification_only = module.attrs.iter().any(|attr| {
                attr.path().is_ident("cfg")
                    && attr
                        .parse_args::<syn::Path>()
                        .is_ok_and(|predicate| predicate.is_ident("kani"))
            });
            // The child is the next module recorded, if its file loads.
            let child = self.modules.len();
            match &module.content {
                Some((_, items)) => {
                    let span = module.span();
                    self.module(
                        file,
                        &module_dir.join(&name),
                        child_path,
                        (Some(index), test_only),
                        (span.start().line, span.end().line),
                        items,
                    );
                }
                None => {
                    let shown = file.to_string();
                    let declared_path = child_path.clone();
                    if let Some(path) = self.tree.declared(module_dir, module, |what| {
                        format!("{shown}: {declared_path}: {what}")
                    }) {
                        self.module_file(&path, child_path, Some(index), test_only);
                    }
                }
            }
            if let Some(recorded) = self.modules.get_mut(child) {
                recorded.verification_only = verification_only;
            }
        }
    }

    /// The line span of `item`, a module's own item, into `spans` when it is
    /// compiled only under `cfg(test)`; otherwise those of its impl's or
    /// trait's items that are. An attribute that does not parse is a fault.
    fn test_items(
        &mut self,
        file: &str,
        module: &str,
        item: &Item,
        spans: &mut Vec<(usize, usize)>,
    ) {
        let faults = &mut self.tree.faults;
        // An attribute that does not parse is a fault of the walk, and the
        // item is taken as shipped code, which the reach map still requires.
        let mut test_only = |attrs: &[Attribute]| {
            source_tree::test_only(attrs).unwrap_or_else(|error| {
                faults.push(format!(
                    "{file}: {module}: an item's `cfg` does not parse: {error}"
                ));
                false
            })
        };
        let lines = |span: proc_macro2::Span| (span.start().line, span.end().line);
        if test_only(item_attrs(item)) {
            spans.push(lines(item.span()));
            return;
        }
        match item {
            Item::Impl(implementation) => {
                for member in &implementation.items {
                    if test_only(impl_item_attrs(member)) {
                        spans.push(lines(member.span()));
                    }
                }
            }
            Item::Trait(definition) => {
                for member in &definition.items {
                    if test_only(trait_item_attrs(member)) {
                        spans.push(lines(member.span()));
                    }
                }
            }
            _ => {}
        }
    }

    /// Whether module `index`'s own code holds `unsafe`, directly or through
    /// a macro of this crate whose definition contains it.
    fn holds_unsafe(&self, index: usize) -> bool {
        let module = &self.modules[index];
        module.unsafe_tokens
            || module
                .invoked
                .iter()
                .any(|name| self.unsafe_macros.contains(name))
    }

    /// Every reason module `index` lies in the trust boundary of a shipped
    /// module holding `unsafe` ([`Taint`]), in walk order: the nearest of it
    /// and its ancestors that holds it, then each field or enum such a module
    /// declares that is exposed to a scope containing it
    /// ([`Module::exposures`]). Empty when it lies in none.
    fn taints(&self, index: usize) -> Vec<Taint> {
        let mut taints = Vec::new();
        let mut at = Some(index);
        while let Some(module) = at {
            if self.holds_unsafe(module) {
                taints.push(Taint::Holder(module));
                break;
            }
            at = self.modules[module].parent;
        }
        let path = &self.modules[index].path;
        for (holder, module) in self.modules.iter().enumerate() {
            if !self.holds_unsafe(holder) || self.test(holder) {
                continue;
            }
            for (scope, line) in &module.exposures {
                if within(path, scope) {
                    taints.push(Taint::Exposure {
                        holder,
                        scope: scope.clone(),
                        line: *line,
                    });
                }
            }
        }
        taints
    }

    /// Whether module `index` lies in the trust boundary of a shipped module
    /// holding `unsafe` ([`Self::taints`]).
    fn tainted(&self, index: usize) -> bool {
        !self.taints(index).is_empty()
    }

    /// A taint as a reader traces it to its source: the holding module, or
    /// the exposing declaration's file, line, module and scope.
    fn shown(&self, taint: &Taint) -> String {
        match taint {
            Taint::Holder(holder) => format!("holds unsafe: {}", self.modules[*holder].path),
            Taint::Exposure {
                holder,
                scope,
                line,
            } => {
                let holder = &self.modules[*holder];
                format!(
                    "{}:{line}: {} exposes its state to `{scope}`",
                    holder.file, holder.path
                )
            }
        }
    }

    /// Whether module `index` or an ancestor is compiled only under
    /// `cfg(test)`.
    fn test(&self, index: usize) -> bool {
        let mut at = Some(index);
        while let Some(index) = at {
            if self.modules[index].test_only {
                return true;
            }
            at = self.modules[index].parent;
        }
        false
    }

    /// Whether module `index` is shipped: neither it nor an ancestor is
    /// compiled only under `cfg(test)` ([`Self::test`]) or only under
    /// `cfg(kani)`, a verification harness `cargo kani` alone compiles.
    fn shipped(&self, index: usize) -> bool {
        let mut at = Some(index);
        while let Some(index) = at {
            let module = &self.modules[index];
            if module.test_only || module.verification_only {
                return false;
            }
            at = module.parent;
        }
        true
    }

    /// The census's rows (`dcbor_census`), one per module.
    fn rows(&self) -> Vec<CensusModule> {
        self.modules
            .iter()
            .enumerate()
            .map(|(index, module)| CensusModule {
                file: module.file.clone(),
                module: module.path.clone(),
                start: module.start,
                end: module.end,
                holds_unsafe: self.holds_unsafe(index),
                tainted: self.tainted(index),
                test: self.test(index),
                test_items: module.test_items.clone(),
            })
            .collect()
    }
}

/// The absolute path of the module a restricted visibility of an item of
/// `module` names: `crate` for `pub(crate)`, `module`'s parent for
/// `pub(super)`, `module` itself for `pub(self)`, the path for
/// `pub(in path)`, its `self` and `super` segments resolved against
/// `module`. `None` for no visibility or `pub`, which extend no trust
/// boundary. A path naming no module the walk can resolve is an error.
fn restricted_scope(module: &str, visibility: &syn::Visibility) -> Result<Option<String>, String> {
    let syn::Visibility::Restricted(restricted) = visibility else {
        return Ok(None);
    };
    let shown = || {
        let path = restricted.path.to_token_stream().to_string();
        match restricted.in_token {
            Some(_) => format!("in {path}"),
            None => path,
        }
    };
    let mut scope: Vec<String> = module.split("::").map(str::to_string).collect();
    let up = |scope: &mut Vec<String>| {
        if scope.len() < 2 {
            return Err(format!("`pub({})` reaches above the crate", shown()));
        }
        scope.pop();
        Ok(())
    };
    let mut segments = restricted
        .path
        .segments
        .iter()
        .map(|segment| segment.ident.to_string());
    match segments.next().as_deref() {
        Some("crate") => scope = vec!["crate".to_string()],
        Some("self") => {}
        Some("super") => up(&mut scope)?,
        _ => return Err(format!("`pub({})` names no module of the crate", shown())),
    }
    for segment in segments {
        match segment.as_str() {
            "super" => up(&mut scope)?,
            "self" => {}
            _ => scope.push(segment),
        }
    }
    Ok(Some(scope.join("::")))
}

/// What `item`, an item of `module`'s own code, exposes beyond the module
/// ([`Module::exposures`]): each struct or union field, and the enum itself,
/// declared with a restricted visibility ([`restricted_scope`]), by the
/// scope it names and the declaration's line, into `found`. An enum exposes
/// the values of its variants, so one of no variants, which has no value (a
/// type-level marker, `enum Core {}`), exposes nothing: no code anywhere can
/// construct or write one.
fn exposures(module: &str, item: &Item, found: &mut Vec<(String, usize)>) -> Result<(), String> {
    let mut expose = |visibility: &syn::Visibility, line: usize| -> Result<(), String> {
        if let Some(scope) = restricted_scope(module, visibility)? {
            found.push((scope, line));
        }
        Ok(())
    };
    match item {
        Item::Struct(item) => {
            for field in &item.fields {
                expose(&field.vis, field.span().start().line)?;
            }
        }
        Item::Union(item) => {
            for field in &item.fields.named {
                expose(&field.vis, field.span().start().line)?;
            }
        }
        Item::Enum(item) if !item.variants.is_empty() => {
            expose(&item.vis, item.ident.span().start().line)?;
        }
        _ => {}
    }
    Ok(())
}

/// Whether the module at `path` lies in `scope`: the scope's own module or
/// one of its descendants.
fn within(path: &str, scope: &str) -> bool {
    path == scope
        || path
            .strip_prefix(scope)
            .is_some_and(|rest| rest.starts_with("::"))
}

/// An item's own attributes. Unparsed tokens (`Verbatim`), and any form a
/// later `syn` adds, carry none the walk can read.
fn item_attrs(item: &Item) -> &[Attribute] {
    match item {
        Item::Const(item) => &item.attrs,
        Item::Enum(item) => &item.attrs,
        Item::ExternCrate(item) => &item.attrs,
        Item::Fn(item) => &item.attrs,
        Item::ForeignMod(item) => &item.attrs,
        Item::Impl(item) => &item.attrs,
        Item::Macro(item) => &item.attrs,
        Item::Mod(item) => &item.attrs,
        Item::Static(item) => &item.attrs,
        Item::Struct(item) => &item.attrs,
        Item::Trait(item) => &item.attrs,
        Item::TraitAlias(item) => &item.attrs,
        Item::Type(item) => &item.attrs,
        Item::Union(item) => &item.attrs,
        Item::Use(item) => &item.attrs,
        _ => &[],
    }
}

/// An impl item's own attributes, as [`item_attrs`].
fn impl_item_attrs(item: &ImplItem) -> &[Attribute] {
    match item {
        ImplItem::Const(item) => &item.attrs,
        ImplItem::Fn(item) => &item.attrs,
        ImplItem::Type(item) => &item.attrs,
        ImplItem::Macro(item) => &item.attrs,
        _ => &[],
    }
}

/// A trait item's own attributes, as [`item_attrs`].
fn trait_item_attrs(item: &TraitItem) -> &[Attribute] {
    match item {
        TraitItem::Const(item) => &item.attrs,
        TraitItem::Fn(item) => &item.attrs,
        TraitItem::Type(item) => &item.attrs,
        TraitItem::Macro(item) => &item.attrs,
        _ => &[],
    }
}

/// The census of the crate at `root`, walked from `src/lib.rs`, every
/// unreached source file a fault.
fn census(root: &Path) -> Census {
    let mut census = Census {
        tree: Tree::new(root.to_path_buf()),
        modules: Vec::new(),
        unsafe_macros: BTreeSet::new(),
    };
    census.module_file(
        &root.join("src").join("lib.rs"),
        "crate".to_string(),
        None,
        false,
    );
    census.tree.unreached();
    census
}

/// The census of this crate: the walk is complete, the modules known to
/// hold `unsafe` are found holding it, and a module whose only unsafe is a
/// crate macro's expansion is found tainted. Written out when
/// `DCBOR_UNSAFE_CENSUS` names a file.
#[test]
fn every_unsafe_trust_boundary_of_this_crate_is_found() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let census = census(root);
    assert!(census.tree.faults.is_empty(), "{:#?}", census.tree.faults);
    let find = |path: &str| {
        census
            .modules
            .iter()
            .position(|module| module.path == path)
            .unwrap_or_else(|| panic!("the census has no module {path}"))
    };
    for path in [
        "crate::bounded::decode::construction::reclamation",
        "crate::bounded::decode::construction::stable",
        "crate::bounded::decode::initialization",
    ] {
        assert!(census.holds_unsafe(find(path)), "{path} holds unsafe");
    }
    for name in ["init_field", "init_parts", "in_place"] {
        assert!(
            census.unsafe_macros.contains(name),
            "the initialization macro `{name}!`'s unsafe is found: {:?}",
            census.unsafe_macros
        );
    }
    let ordering = find("crate::bounded::text_cursor::ordering");
    assert!(
        census.modules[ordering].invoked.contains("in_place") && census.holds_unsafe(ordering),
        "a module declaring its construction through `in_place!` holds its expansion's unsafe"
    );
    assert!(
        census.test(find("crate::bounded::places")),
        "the test builds' place attribution is test code"
    );
    assert!(
        !census.test(find("crate::bounded::decode::construction::reclamation")),
        "the reclamation engine is shipped code"
    );
    // The retained parser's test-only cleanup charge is a test item of its
    // shipped module.
    let cursor = &census.modules[find("crate::bounded::decode::cursor")];
    let source = fs::read_to_string(root.join(&cursor.file)).expect("the cursor is readable");
    let line = source
        .lines()
        .position(|line| line.contains("fn finished_cleanup"))
        .expect("the cursor defines finished_cleanup")
        + 1;
    assert!(
        cursor
            .test_items
            .iter()
            .any(|&(start, end)| start <= line && line <= end),
        "finished_cleanup, line {line}, is not among {:?}",
        cursor.test_items
    );
    let rows = census.rows();
    let cfgs = cfg_rows(root).unwrap_or_else(|faults| panic!("{faults:#?}"));
    assert!(
        cfgs.iter()
            .any(|cfg| cfg.file == "src/sync.rs" && cfg.predicate == "all (loom , shuttle)"),
        "the census records the checker guard's predicate"
    );
    let configuration = "census";
    assert_eq!(
        dcbor_census::parse(&dcbor_census::render(configuration, &rows, &cfgs)),
        Ok((configuration.to_string(), rows.clone(), cfgs.clone())),
        "the census reads back as written"
    );
    if let Some(output) = std::env::var(OUTPUT)
        .ok()
        .filter(|output| !output.is_empty())
    {
        dcbor_record::publish(
            &output,
            &dcbor_census::render(&dcbor_record::recording_configuration(), &rows, &cfgs),
        );
    }
}

/// The statics of shipped code, every module and item compiled outside
/// `cfg(test)`, by module path and name.
fn shipped_statics(census: &Census) -> Vec<(String, String)> {
    census
        .modules
        .iter()
        .enumerate()
        .filter(|&(index, _)| !census.test(index))
        .flat_map(|(_, module)| {
            module
                .statics
                .iter()
                .map(|(name, _)| (module.path.clone(), name.clone()))
        })
        .collect()
}

/// No shipped code keeps state in a static. Miri reports memory still
/// allocated when a run ends only when no static reaches it, so an
/// allocation a static holds is a leak no Miri run can see; and state a
/// static keeps is shared by every operation of the process, so an outcome
/// would depend on what ran before it. The tag store is the caller's,
/// passed to what reads it (`diag.rs`, `dump.rs`), never the crate's. A
/// static added anywhere, a function's included, a lazy static, or a
/// `thread_local!`, fails here.
#[test]
fn no_shipped_code_keeps_state_in_a_static() {
    let census = census(Path::new(env!("CARGO_MANIFEST_DIR")));
    assert!(census.tree.faults.is_empty(), "{:#?}", census.tree.faults);
    assert_eq!(
        shipped_statics(&census),
        Vec::<(String, String)>::new(),
        "shipped code keeps state in a static: Miri cannot report a leak it holds"
    );
}

/// Where a shipped module of `crate::bounded` names a route into a tag
/// store ([`TAG_STORE_ROUTES`]), by module path and name.
fn bounded_tag_routes(census: &Census) -> Vec<(String, String)> {
    census
        .modules
        .iter()
        .enumerate()
        .filter(|&(index, module)| {
            !census.test(index)
                && (module.path == "crate::bounded" || module.path.starts_with("crate::bounded::"))
        })
        .flat_map(|(_, module)| {
            module
                .tag_routes
                .iter()
                .map(|(name, _)| (module.path.clone(), name.clone()))
        })
        .collect()
}

/// The bounded engine reaches no tag store: a store is the caller's, reached
/// only through a name of [`TAG_STORE_ROUTES`], and no shipped module of
/// `crate::bounded` names one. A bounded outcome is a function of its input
/// and its policy alone, never of what any store registers.
#[test]
fn no_bounded_module_reaches_a_tag_store() {
    let census = census(Path::new(env!("CARGO_MANIFEST_DIR")));
    assert!(census.tree.faults.is_empty(), "{:#?}", census.tree.faults);
    assert_eq!(
        bounded_tag_routes(&census),
        Vec::<(String, String)>::new(),
        "a bounded module reaches a tag store"
    );
}

/// The route check's pass and fail scenarios: a store's type, a store
/// registered and a summary taken in a bounded module, and in one nested
/// beneath it, are found; the same names in a module outside
/// `crate::bounded`, in a bounded module's test-only item, in a test-only
/// bounded module and in doc text are not.
#[test]
fn the_tag_store_check_finds_every_route_from_the_bounded_engine_and_nothing_else() {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("tag_store_census_tree");
    if root.exists() {
        fs::remove_dir_all(&root).expect("the previous fixture tree is removable");
    }
    let src = root.join("src");
    fs::create_dir_all(src.join("bounded")).expect("the fixture tree is writable");
    for (name, source) in [
        ("lib.rs", "mod bounded;\nmod diag;\n"),
        (
            "bounded.rs",
            "mod encoding;\n\
             #[cfg(test)]\nmod checks { fn probe(t: &TagsStore) {} }\n\
             /// Names no TagsStore: doc text.\n\
             pub fn named(cbor: &CBOR) -> String {\n\
             \x20   let mut tags = TagsStore::default();\n\
             \x20   register_tags_in(&mut tags).ok();\n\
             \x20   cbor.summary(&tags)\n\
             }\n\
             #[cfg(test)]\n\
             fn fixture() -> DiagFormatOpts<'static> { DiagFormatOpts::default() }\n",
        ),
        (
            "bounded/encoding.rs",
            "pub fn noted(o: HexFormatOpts<'_>) -> HexFormatOpts<'_> { o }\n",
        ),
        (
            "diag.rs",
            "pub fn annotated(c: &CBOR, t: &dyn TagsStoreTrait) -> String { c.diagnostic_annotated(t) }\n",
        ),
    ] {
        fs::write(src.join(name), source).expect("the fixture tree is writable");
    }
    let scanned = census(&root);
    assert!(scanned.tree.faults.is_empty(), "{:#?}", scanned.tree.faults);
    let found = |module: &str, name: &str| (module.to_string(), name.to_string());
    assert_eq!(
        bounded_tag_routes(&scanned),
        vec![
            found("crate::bounded", "TagsStore"),
            found("crate::bounded", "register_tags_in"),
            found("crate::bounded", "summary"),
            found("crate::bounded::encoding", "HexFormatOpts"),
            found("crate::bounded::encoding", "HexFormatOpts"),
        ]
    );
}

/// Where shipped code outside [`BUCKET_TRAVERSAL`] names a bucket accessor
/// ([`BUCKET_ACCESSORS`]), by module path and name.
fn bucket_reads_outside_the_traversal(census: &Census) -> Vec<(String, String)> {
    census
        .modules
        .iter()
        .enumerate()
        .filter(|&(index, module)| !census.test(index) && module.path != BUCKET_TRAVERSAL)
        .flat_map(|(_, module)| {
            module
                .bucket_reads
                .iter()
                .map(|(name, _)| (module.path.clone(), name.clone()))
        })
        .collect()
}

/// Only the engine's one bucket traversal reads a hash table's buckets: no
/// other shipped module names a bucket accessor, so no source, schema
/// implementation or engine path inspects a control its window did not
/// admit. The traversal itself reads them.
#[test]
fn only_the_bucket_traversal_reads_buckets() {
    let census = census(Path::new(env!("CARGO_MANIFEST_DIR")));
    assert!(census.tree.faults.is_empty(), "{:#?}", census.tree.faults);
    assert_eq!(
        bucket_reads_outside_the_traversal(&census),
        Vec::<(String, String)>::new(),
        "read buckets only through encoding::buckets::BucketCursor"
    );
    let traversal = census
        .modules
        .iter()
        .find(|module| module.path == BUCKET_TRAVERSAL)
        .expect("the census has the bucket traversal");
    for accessor in BUCKET_ACCESSORS {
        assert!(
            traversal
                .bucket_reads
                .iter()
                .any(|(name, _)| name == accessor),
            "the traversal names {accessor}: {:?}",
            traversal.bucket_reads
        );
    }
}

/// The bucket check's pass and fail scenarios: a group scan in an engine
/// module and a bucket read in a module outside `crate::bounded` are found;
/// every accessor in the traversal's own module, one in a test-only item and
/// one named only in doc text are not.
#[test]
fn the_bucket_check_finds_every_read_outside_the_traversal_and_nothing_else() {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("bucket_census_tree");
    if root.exists() {
        fs::remove_dir_all(&root).expect("the previous fixture tree is removable");
    }
    let src = root.join("src");
    fs::create_dir_all(src.join("bounded").join("encoding")).expect("the fixture tree is writable");
    for (name, source) in [
        ("lib.rs", "mod bounded;\nmod symbolic;\n"),
        ("bounded.rs", "pub mod encoding;\n"),
        (
            "bounded/encoding.rs",
            "pub mod buckets;\n\
             /// Reads no bucket_state: doc text.\n\
             pub fn scanned(t: &T) -> Option<usize> { t.next_full_bucket(0, 64) }\n\
             #[cfg(test)]\n\
             fn probe(t: &T) { t.get_bucket(0); }\n",
        ),
        (
            "bounded/encoding/buckets.rs",
            "pub fn all(t: &T) { t.next_full_bucket(0, 1); t.get_bucket(0); t.bucket_state(0); }\n",
        ),
        ("symbolic.rs", "pub fn peek(m: &M) { m.get_bucket(1); }\n"),
    ] {
        fs::write(src.join(name), source).expect("the fixture tree is writable");
    }
    let scanned = census(&root);
    assert!(scanned.tree.faults.is_empty(), "{:#?}", scanned.tree.faults);
    let found = |module: &str, name: &str| (module.to_string(), name.to_string());
    assert_eq!(
        bucket_reads_outside_the_traversal(&scanned),
        vec![
            found("crate::bounded::encoding", "next_full_bucket"),
            found("crate::symbolic", "get_bucket"),
        ]
    );
}

/// A binding's own methods (`InPlace`'s and `Reclaim`'s): the engine alone
/// dispatches them, so a binding is stepped only with its own context and,
/// at the root, only under its session.
const BINDING_METHODS: &[&str] = &[
    "build_step",
    "build_present",
    "build_absent",
    "reclaim_step",
    "remaining",
];

/// The qualifiers of calls that share those names but dispatch no binding:
/// a binding's delegation to its own method (`Self`), and the inherent
/// methods of the record wrappers and the typed value, records the scope
/// engine steps, and the retained obligation's remaining credit.
/// A qualifier beginning in lower case is a module (the
/// engine's own entries, `in_place::remaining`, or a binding's helper
/// module, `cleanup::remaining`), never a type.
const NOT_BINDING_DISPATCH: &[&str] = &[
    "Self",
    "OwnedInitialized",
    "OwnedDocument",
    "OwnedRecord",
    "TypedValue",
    "Record",
    "Retained",
];

const IN_PLACE: &str = "crate::bounded::decode::construction::in_place";

/// Where a binding's methods are dispatched, by module and function: the
/// construction engine's entries, at the root under a session and for a
/// part; the scope engine's dispatch of a record's cleanup and count; and an
/// owned record's count. Each must dispatch at least one: a stale entry is
/// reported.
const BINDING_DISPATCH: &[(&str, &str)] = &[
    (IN_PLACE, "build"),
    (IN_PLACE, "build_present"),
    (IN_PLACE, "build_absent"),
    (IN_PLACE, "reclaim"),
    (IN_PLACE, "remaining"),
    (IN_PLACE, "build_part"),
    (IN_PLACE, "build_part_present"),
    (IN_PLACE, "build_part_absent"),
    (IN_PLACE, "reclaim_part"),
    (IN_PLACE, "remaining_part"),
    (
        "crate::bounded::decode::construction::reclamation",
        "advance",
    ),
    (
        "crate::bounded::decode::construction::reclamation",
        "finish",
    ),
    (
        "crate::bounded::decode::construction::reclamation::owned",
        "remaining",
    ),
];

/// The binding-method calls ([`BINDING_METHODS`]) of `item`, by the function
/// they lie in (a free function, an impl's or a trait's method), the method
/// and the line: a path call `Q::method` or `<_ as Trait>::method`, whose
/// qualifier is neither [`NOT_BINDING_DISPATCH`] nor a module. A method
/// call (`value.reclaim_step(..)`) is an inherent method of a value, never
/// a binding's, which are associated functions taking a slot. Doc text is a
/// literal, never a name.
fn binding_calls(item: &Item, calls: &mut Vec<(String, String, usize)>) {
    fn scan(function: &str, tokens: TokenStream, calls: &mut Vec<(String, String, usize)>) {
        let trees: Vec<TokenTree> = tokens.into_iter().collect();
        for (at, tree) in trees.iter().enumerate() {
            match tree {
                TokenTree::Group(group) => scan(function, group.stream(), calls),
                TokenTree::Ident(ident) => {
                    let name = ident.to_string();
                    if !BINDING_METHODS.contains(&name.as_str()) {
                        continue;
                    }
                    let colon = |back: usize| {
                        at.checked_sub(back)
                            .and_then(|before| trees.get(before))
                            .is_some_and(|before| {
                                matches!(before, TokenTree::Punct(punct) if punct.as_char() == ':')
                            })
                    };
                    if !(colon(1) && colon(2)) {
                        continue;
                    }
                    let dispatch = match at.checked_sub(3).and_then(|before| trees.get(before)) {
                        // A transcriber's fragment (`$t::build_step`): a
                        // type, never a module, whatever its name's case.
                        Some(TokenTree::Ident(_))
                            if at
                                .checked_sub(4)
                                .and_then(|before| trees.get(before))
                                .is_some_and(|before| {
                                    matches!(before, TokenTree::Punct(punct) if punct.as_char() == '$')
                                }) =>
                        {
                            true
                        }
                        Some(TokenTree::Ident(qualifier)) => {
                            let qualifier = qualifier.to_string();
                            !NOT_BINDING_DISPATCH.contains(&qualifier.as_str())
                                && !qualifier.starts_with(|c: char| c.is_ascii_lowercase())
                        }
                        // `<T as InPlace<A>>::method`.
                        Some(TokenTree::Punct(punct)) => punct.as_char() == '>',
                        _ => false,
                    };
                    if dispatch {
                        calls.push((function.to_string(), name, ident.span().start().line));
                    }
                }
                TokenTree::Punct(_) | TokenTree::Literal(_) => {}
            }
        }
    }
    match item {
        Item::Fn(function) => scan(
            &function.sig.ident.to_string(),
            function.block.to_token_stream(),
            calls,
        ),
        Item::Impl(block) => {
            for inner in &block.items {
                if let syn::ImplItem::Fn(method) = inner {
                    scan(
                        &method.sig.ident.to_string(),
                        method.block.to_token_stream(),
                        calls,
                    );
                }
            }
        }
        Item::Trait(block) => {
            for inner in &block.items {
                if let syn::TraitItem::Fn(method) = inner
                    && let Some(body) = &method.default
                {
                    scan(&method.sig.ident.to_string(), body.to_token_stream(), calls);
                }
            }
        }
        // A macro's definition (`macro_rules! name`) or invocation at item
        // level, its transcribers included: no dispatch entry is one, so a
        // binding call it makes or generates is reported.
        Item::Macro(invocation) => {
            let name = match &invocation.ident {
                Some(defined) => format!("macro_rules! {defined}"),
                None => format!(
                    "{}!",
                    invocation
                        .mac
                        .path
                        .segments
                        .last()
                        .map_or_else(String::new, |segment| segment.ident.to_string())
                ),
            };
            scan(&name, invocation.mac.tokens.clone(), calls);
        }
        // A constant's or static's initializer, under its name: a binding's
        // method stored as a function pointer is a dispatch too.
        Item::Const(constant) => scan(
            &constant.ident.to_string(),
            constant.expr.to_token_stream(),
            calls,
        ),
        Item::Static(item) => scan(&item.ident.to_string(), item.expr.to_token_stream(), calls),
        _ => {}
    }
}

/// Every binding-method call shipped code makes outside the engine's
/// dispatch ([`BINDING_DISPATCH`]), by module, function and method.
fn binding_dispatch_violations(census: &Census) -> Vec<(String, String, String)> {
    let mut violations = Vec::new();
    for (index, module) in census.modules.iter().enumerate() {
        if census.test(index) {
            continue;
        }
        for (function, method, _) in &module.binding_calls {
            if !BINDING_DISPATCH
                .iter()
                .any(|&(path, name)| path == module.path && name == function)
            {
                violations.push((module.path.clone(), function.clone(), method.clone()));
            }
        }
    }
    violations
}

/// The dispatch entries ([`BINDING_DISPATCH`]) that dispatch no binding
/// method in `census`: stale declarations.
fn stale_binding_dispatch(census: &Census) -> Vec<(String, String)> {
    BINDING_DISPATCH
        .iter()
        .filter(|&&(path, name)| {
            !census.modules.iter().enumerate().any(|(index, module)| {
                !census.test(index)
                    && module.path == path
                    && module
                        .binding_calls
                        .iter()
                        .any(|(function, _, _)| function == name)
            })
        })
        .map(|&(path, name)| (path.to_string(), name.to_string()))
        .collect()
}

/// Only the engine dispatches a binding's own methods: no shipped code
/// outside the construction engine's entries ([`IN_PLACE`]'s `build*`,
/// `reclaim*`, `remaining*`) and the scope engine's record dispatch calls
/// `build_step`, `build_present`, `build_absent`, `reclaim_step` or
/// `remaining` of a binding, so every binding is stepped with a context the
/// engine made, at the root under its session. Generated code reaches
/// bindings only through those entries (`dcbor-derive`'s expansions name
/// `in_place::build_part*`, `reclaim_part`, `remaining_part`). Every entry
/// dispatches something.
#[test]
fn only_the_engine_dispatches_a_bindings_methods() {
    let census = census(Path::new(env!("CARGO_MANIFEST_DIR")));
    assert!(census.tree.faults.is_empty(), "{:#?}", census.tree.faults);
    assert_eq!(
        binding_dispatch_violations(&census),
        Vec::<(String, String, String)>::new(),
        "a binding's method dispatched outside the engine"
    );
    assert_eq!(
        stale_binding_dispatch(&census),
        Vec::<(String, String)>::new(),
        "a declared dispatch entry dispatches nothing"
    );
}

/// The dispatch check's pass and fail scenarios: a binding stepped directly
/// by a container (`T::build_step`), by a qualified path
/// (`<T as Reclaim<A>>::remaining`) and from an engine module's other
/// function are found; the engine's declared entries, a binding's
/// delegation to itself (`Self::build_step`), a record wrapper's inherent
/// method, a helper module's function, a value's method call, a test-only
/// item and doc text are not.
#[test]
fn the_dispatch_check_finds_every_binding_call_outside_the_engine_and_nothing_else() {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("dispatch_census_tree");
    if root.exists() {
        fs::remove_dir_all(&root).expect("the previous fixture tree is removable");
    }
    let src = root.join("src");
    let construction = src.join("bounded").join("decode").join("construction");
    for directory in ["in_place", "reclamation"] {
        fs::create_dir_all(construction.join(directory)).expect("the fixture tree is writable");
    }
    for (name, source) in [
        ("lib.rs", "mod bounded;\nmod symbolic;\n"),
        ("bounded.rs", "pub mod decode;\n"),
        ("bounded/decode.rs", "pub mod construction;\n"),
        (
            "bounded/decode/construction.rs",
            "pub mod in_place;\npub mod reclamation;\n",
        ),
        (
            "bounded/decode/construction/in_place.rs",
            "pub mod vector;\n\
             pub fn build<T>() { enter(T::build_step) }\n\
             pub fn build_present<T>() { T::build_present() }\n\
             pub fn build_absent<T>() { T::build_absent() }\n\
             pub fn reclaim<T>() { T::reclaim_step() }\n\
             pub fn remaining<T>() { T::remaining() }\n\
             pub fn build_part<T>() { T::build_step() }\n\
             pub fn build_part_present<T>() { T::build_present() }\n\
             pub fn build_part_absent<T>() { T::build_absent() }\n\
             pub fn reclaim_part<T>() { T::reclaim_step() }\n\
             pub fn remaining_part<T>() { T::remaining() }\n\
             pub fn shortcut<T>() { T::reclaim_step() }\n\
             trait InPlace { fn build_present() { Self::build_step() } fn build_step(); }\n\
             /// Never T::build_step: doc text.\n\
             pub fn helper() { cleanup::remaining(); in_place::remaining::<u8>(); }\n",
        ),
        (
            "bounded/decode/construction/in_place/vector.rs",
            "pub fn build<T>() { T::build_step(); OwnedInitialized::reclaim_step(); }\n\
             pub fn count<T, A>() { <T as Reclaim<A>>::remaining(); storage.reclaim_step(); }\n\
             pub fn credit() { window.map(Retained::remaining); }\n\
             #[cfg(test)]\n\
             fn probe<T>() { T::build_step(); }\n",
        ),
        (
            "bounded/decode/construction/reclamation.rs",
            "pub mod owned;\n\
             unsafe fn advance<T>() { T::reclaim_step() }\n\
             unsafe fn finish<T>() { T::remaining() }\n",
        ),
        (
            "bounded/decode/construction/reclamation/owned.rs",
            "impl<T> OwnedRecord<T> { fn remaining() { T::remaining() } }\n",
        ),
        (
            "symbolic.rs",
            "pub fn decode<T>() { T::build_step(); }\n\
             macro_rules! direct { ($t:ty) => { fn f() { <$t as InPlace>::build_step() } } }\n\
             macro_rules! fragment { ($t:ident) => { fn g() { $t::reclaim_step() } } }\n\
             macro_rules! through { ($t:ty) => { fn h() { $crate::in_place::build_part::<$t>() } } }\n\
             const STORED: fn() = Value::remaining;\n",
        ),
    ] {
        fs::write(src.join(name), source).expect("the fixture tree is writable");
    }
    let scanned = census(&root);
    assert!(scanned.tree.faults.is_empty(), "{:#?}", scanned.tree.faults);
    let found = |module: &str, function: &str, method: &str| {
        (module.to_string(), function.to_string(), method.to_string())
    };
    assert_eq!(
        binding_dispatch_violations(&scanned),
        vec![
            found(IN_PLACE, "shortcut", "reclaim_step"),
            found(&format!("{IN_PLACE}::vector"), "build", "build_step"),
            found(&format!("{IN_PLACE}::vector"), "count", "remaining"),
            found("crate::symbolic", "decode", "build_step"),
            found("crate::symbolic", "macro_rules! direct", "build_step"),
            found("crate::symbolic", "macro_rules! fragment", "reclaim_step"),
            found("crate::symbolic", "STORED", "remaining"),
        ]
    );
    assert_eq!(
        stale_binding_dispatch(&scanned),
        Vec::<(String, String)>::new()
    );
}

/// Every `unsafe` trait an implementation upholds for the engine, public or
/// crate-private, each with the obligations the `// SAFETY:` comment on
/// every implementation names, each as `label:`: the labels of the trait's
/// `# Safety` section, and for `Entries` its resource obligation, `moves`,
/// too (not memory safety, but the trusted domain the resource bounds hold
/// under, `tests/resumable/CONTRACT.md`).
const UNSAFE_TRAITS: &[(&str, &[&str])] = &[
    (
        "TransferableSchema",
        &["references", "cursors", "recursion"],
    ),
    (
        "Entries",
        &["cursor type", "self-reference", "transfer", "moves"],
    ),
    // `src/bounded/terminal.rs`.
    (
        "TerminalAllocator",
        &["terminal", "traverse", "allocate", "borrow"],
    ),
    // `src/bounded/decode/construction/reclamation.rs`.
    (
        "Reclaim",
        &[
            "initial",
            "state",
            "admission",
            "cleanup",
            "done",
            "order",
            "depth",
            "count",
        ],
    ),
    // `src/bounded/decode/construction/in_place.rs`.
    (
        "InPlace",
        &[
            "admission",
            "state",
            "done",
            "escape",
            "provenance",
            "order",
            "cost",
        ],
    ),
    // `src/bounded/decode/construction/input.rs`.
    ("DecodeInput", &["bytes"]),
    // `src/bounded/decode/construction/operation.rs`.
    ("Task", &["prefix", "advance", "detail", "provenance"]),
    // `src/bounded/decode/construction/in_place/btree.rs`.
    ("TreeKey", &["view", "order", "variant", "span"]),
    // `src/bounded/decode/construction/in_place/enumeration.rs`.
    (
        "Variants",
        &[
            "discriminants",
            "start",
            "projection",
            "tag",
            "reference",
            "order",
        ],
    ),
    // `src/bounded/decode/construction/in_place/tagged.rs`.
    ("Payload", &["initial", "projection", "tag", "order"]),
    // `src/bounded/decode/construction/in_place/fields.rs`.
    (
        "Fields",
        &["keys", "count", "layout", "start", "delegation", "order"],
    ),
    // `src/bounded/decode/construction/in_place/checked.rs`.
    ("CheckedBuffer", &["layout", "checks"]),
    // `src/bounded/decode/construction/in_place/text.rs`.
    ("Buffer", &["empty", "storage", "drop", "length"]),
    // `src/bounded/decode/construction/in_place/vector.rs`.
    ("Sequence", &["elements", "length", "release"]),
    ("Element", &["parts", "count", "delegation", "cost"]),
];

const POLICY: &str = "crate::bounded::policy";

const GOVERNANCE: &str = "crate::bounded::governance";

const CHECKED: &str = "crate::bounded::decode::construction::in_place::checked";

const INPUT: &str = "crate::bounded::decode::construction::input";

const OPTIONAL: &str = "crate::bounded::decode::construction::in_place::optional";

const SCALARS: &str = "crate::bounded::decode::construction::in_place::scalars";

const FIXED: &str = "crate::bounded::decode::construction::in_place::fixed_bytes";

const BTREE: &str = "crate::bounded::decode::construction::in_place::btree";

const VECTOR: &str = "crate::bounded::decode::construction::in_place::vector";

const ENTRIES: &str = "crate::bounded::decode::construction::in_place::entries";

const TEXT: &str = "crate::bounded::decode::construction::in_place::text";

const PROTECTED: &str = "crate::bounded::decode::construction::in_place::protected";

const BYTES: &str = "crate::byte_string::bounded";

const NAMED: &str = "dcbor-derive/src/construction/in_place/named.rs";

const VARIANTS: &str = "dcbor-derive/src/construction/in_place/enumeration.rs";

const RECORDS: &str = "dcbor-derive/src/construction/in_place.rs";

const SCHEMA: &str = "crate::bounded::encoding::schema";

const OWNED: &str = "crate::bounded::encoding::owned";

const VALUES: &str = "crate::bounded::encoding::values";

const PREPARATION: &str = "crate::bounded::encoding::preparation";

const DYNAMIC: &str = "crate::bounded::encoding::preparation::dynamic";

const SHAPE: &str = "crate::bounded::encoding::shape";

/// Every shipped `unsafe impl` of a governed trait ([`UNSAFE_TRAITS`]), by
/// where it is written, the trait and the site: in the library, a module
/// path and the implementing type as its tokens render, or the
/// `macro_rules!` definition whose transcriber writes it; in the derive, the
/// source file and the generator function whose expansion writes it. Test
/// impls are not listed: test code is no trust boundary of the shipped
/// crate. A new impl fails until it is listed here, and an entry no impl
/// matches is stale.
const UNSAFE_IMPLS: &[(&str, &str, &str)] = &[
    (
        SCHEMA,
        "TransferableSchema",
        "macro_rules! transferable_scalars",
    ),
    (SCHEMA, "TransferableSchema", "Vec < T >"),
    (SCHEMA, "TransferableSchema", "[T ; N]"),
    (SCHEMA, "TransferableSchema", "Box < T >"),
    (VALUES, "Entries", "BTreeMap < K , V >"),
    (VALUES, "TransferableSchema", "ByteSlice < '_ >"),
    (VALUES, "TransferableSchema", "[T]"),
    (VALUES, "TransferableSchema", "Option < T >"),
    (VALUES, "TransferableSchema", "& T"),
    (VALUES, "TransferableSchema", "Arc < T >"),
    (VALUES, "TransferableSchema", "Tagged < T >"),
    (VALUES, "TransferableSchema", "BTreeMap < K , V >"),
    (VALUES, "TransferableSchema", "StableOption < T , A >"),
    (VALUES, "TransferableSchema", "StableBox < T , LEVELS >"),
    (
        VALUES,
        "TransferableSchema",
        "std :: collections :: HashMap < K , V , S >",
    ),
    (
        VALUES,
        "TransferableSchema",
        "hashbrown :: HashMap < K , V , S >",
    ),
    (
        VALUES,
        "TransferableSchema",
        "hashbrown :: HashTable < (K , V) >",
    ),
    (VALUES, "TransferableSchema", "Date"),
    (VALUES, "TransferableSchema", "Simple"),
    (VALUES, "TransferableSchema", "()"),
    (VALUES, "TransferableSchema", "usize"),
    (VALUES, "TransferableSchema", "f16"),
    (VALUES, "TransferableSchema", "f32"),
    (VALUES, "TransferableSchema", "f64"),
    (VALUES, "TransferableSchema", "CBOR"),
    (VALUES, "TransferableSchema", "crate :: Map"),
    (VALUES, "TransferableSchema", "num_bigint :: BigUint"),
    (VALUES, "TransferableSchema", "num_bigint :: BigInt"),
    (VALUES, "TransferableSchema", "crate :: MinimalBigInt"),
    (VALUES, "TransferableSchema", "macro_rules! ranged"),
    (
        "crate::bounded::decode::construction::in_place::checked",
        "TransferableSchema",
        "StabilizedText",
    ),
    (
        "crate::bounded::decode::construction::in_place::checked",
        "TransferableSchema",
        "RuledText < R >",
    ),
    (
        "crate::fixed_bytes",
        "TransferableSchema",
        "FixedBytes < N , R >",
    ),
    (
        "crate::checked_text",
        "TransferableSchema",
        "InlineText < N >",
    ),
    ("crate::map", "Entries", "Map"),
    (
        "crate::bounded::governance::codec",
        "TransferableSchema",
        "Inspected < '_ , T >",
    ),
    (
        "dcbor-derive/src/encoding.rs",
        "TransferableSchema",
        "expand",
    ),
    ("crate::bounded::policy", "TerminalAllocator", "Limits"),
    (
        "crate::bounded::governance",
        "TerminalAllocator",
        "OperationBudget",
    ),
    (OWNED, "Reclaim", "Planned < 's , I , T , A >"),
    (
        "crate::bounded::encoding::owned::task",
        "Task",
        "Prepare < 's , I , T , A >",
    ),
    (INPUT, "DecodeInput", "ByteString"),
    (INPUT, "Reclaim", "Borrowed < '_ , KEPT >"),
    (INPUT, "DecodeInput", "Borrowed < '_ , KEPT >"),
    (INPUT, "Task", "CopyInput < '_ , 's , A >"),
    (INPUT, "Task", "BorrowInput < 's , A , KEPT >"),
    (
        "crate::bounded::decode::construction::parse",
        "Reclaim",
        "Parsed < 's , I , A >",
    ),
    (
        "crate::bounded::decode::construction::parse",
        "Task",
        "Parse < 's , I , A >",
    ),
    (
        "crate::bounded::decode::construction::construct",
        "Reclaim",
        "Constructed < '_ , I , T , A >",
    ),
    (
        "crate::bounded::decode::construction::construct",
        "Task",
        "Construct < 's , I , T , A >",
    ),
    (SCALARS, "Reclaim", "macro_rules! scalar"),
    (SCALARS, "InPlace", "macro_rules! scalar"),
    (OPTIONAL, "Reclaim", "Option < T >"),
    (OPTIONAL, "InPlace", "Option < T >"),
    (
        "crate::bounded::decode::construction::in_place::stable_option",
        "InPlace",
        "StableOption < T , A >",
    ),
    (
        "crate::bounded::decode::construction::in_place::stable_option",
        "Reclaim",
        "StableOption < T , A >",
    ),
    (
        "crate::bounded::decode::construction::in_place::stable_option",
        "InPlace",
        "StableBox < T , LEVELS >",
    ),
    (
        "crate::bounded::decode::construction::in_place::stable_option",
        "Reclaim",
        "StableBox < T , LEVELS >",
    ),
    (
        "crate::bounded::decode::construction::in_place::minimal_bigint",
        "Reclaim",
        "MinimalBigInt",
    ),
    (
        "crate::bounded::decode::construction::in_place::minimal_bigint",
        "InPlace",
        "MinimalBigInt",
    ),
    (
        "crate::bounded::decode::construction::in_place::checked",
        "Reclaim",
        "StabilizedText",
    ),
    (
        "crate::bounded::decode::construction::in_place::checked",
        "InPlace",
        "StabilizedText",
    ),
    (
        "crate::bounded::decode::construction::in_place::checked",
        "Reclaim",
        "RuledText < R >",
    ),
    (
        "crate::bounded::decode::construction::in_place::checked",
        "InPlace",
        "RuledText < R >",
    ),
    (FIXED, "Reclaim", "FixedBytes < N , R >"),
    (FIXED, "InPlace", "FixedBytes < N , R >"),
    (BTREE, "InPlace", "BTreeMap < K , V >"),
    (BTREE, "Reclaim", "BTreeMap < K , V >"),
    (BTREE, "TreeKey", "String"),
    (BTREE, "TreeKey", "crate :: RuledText < R >"),
    (BTREE, "TreeKey", "crate :: ByteString"),
    (BTREE, "TreeKey", "macro_rules! integer_keys"),
    (BTREE, "TreeKey", "bool"),
    (VECTOR, "InPlace", "Vec < T >"),
    (VECTOR, "Reclaim", "Vec < T >"),
    (VECTOR, "InPlace", "[T ; N]"),
    (VECTOR, "Reclaim", "[T ; N]"),
    (ENTRIES, "InPlace", "CanonicalMap < K , V >"),
    (ENTRIES, "Reclaim", "CanonicalMap < K , V >"),
    (ENTRIES, "TransferableSchema", "CanonicalMap < K , V >"),
    (TEXT, "Reclaim", "String"),
    (TEXT, "InPlace", "String"),
    (TEXT, "Reclaim", "crate :: InlineText < N >"),
    (TEXT, "InPlace", "crate :: InlineText < N >"),
    (PROTECTED, "Reclaim", "Protected < S , T >"),
    (PROTECTED, "InPlace", "Protected < S , T >"),
    (PROTECTED, "TransferableSchema", "Protected < S , T >"),
    (BYTES, "InPlace", "ByteString"),
    (BYTES, "Reclaim", "ByteString"),
    (RECORDS, "Payload", "expand"),
    (RECORDS, "InPlace", "expand"),
    (RECORDS, "Reclaim", "expand"),
    (NAMED, "Fields", "expand_fields"),
    (NAMED, "InPlace", "expand_fields"),
    (NAMED, "Reclaim", "expand_fields"),
    (VARIANTS, "Variants", "expand"),
    (VARIANTS, "InPlace", "expand"),
    (VARIANTS, "Reclaim", "expand"),
    (CHECKED, "CheckedBuffer", "StabilizedText"),
    (CHECKED, "CheckedBuffer", "RuledText < R >"),
    (CHECKED, "CheckedBuffer", "Verbatim < B , R >"),
    (CHECKED, "Reclaim", "Verbatim < B , R >"),
    (CHECKED, "InPlace", "Verbatim < B , R >"),
    (CHECKED, "TransferableSchema", "Verbatim < B , R >"),
    (TEXT, "Buffer", "String"),
    (BYTES, "Buffer", "ByteString"),
    (PROTECTED, "Buffer", "Protected < S , T >"),
    (VECTOR, "Sequence", "Vec < T >"),
    (VECTOR, "Sequence", "[T ; N]"),
    (ENTRIES, "Sequence", "CanonicalMap < K , V >"),
    (VECTOR, "Element", "One < T >"),
    (ENTRIES, "Element", "Pair < K , V >"),
];

/// The `unsafe impl`s of the governed traits ([`UNSAFE_TRAITS`]) among the
/// visited items: each impl, nested ones included, by its type; each impl a
/// `macro_rules!` transcriber writes, its fragments substituted
/// ([`macro_arguments::transcribers`], read as the boundary rule reads
/// them), by the macro; an invocation's arguments visited as code. A
/// transcriber or an invocation that parses as no code but whose tokens
/// write a governed impl ([`quoted_impls`]) has that impl recorded at a site
/// naming the failure, so no form of code hides an impl from the listing.
/// Doc text is a literal, never code.
#[derive(Default)]
struct UnsafeImpls {
    /// The `macro_rules!` definition being read, the site of every impl its
    /// transcribers write.
    definition: Option<String>,
    found: Vec<UnsafeImpl>,
}

impl UnsafeImpls {
    /// The governed impls `tokens` write, recorded at `site`.
    fn unparsed(&mut self, site: &str, tokens: TokenStream) {
        let mut quoted = Vec::new();
        quoted_impls(tokens, &mut quoted);
        for (trait_name, line) in quoted {
            self.found.push(UnsafeImpl {
                trait_name,
                site: site.to_string(),
                line,
            });
        }
    }
}

impl<'ast> Visit<'ast> for UnsafeImpls {
    fn visit_item_impl(&mut self, item: &'ast syn::ItemImpl) {
        if let (Some(unsafety), Some((path, _))) = (&item.unsafety, &item.trait_)
            && let Some(last) = path.segments.last()
            && UNSAFE_TRAITS.iter().any(|(name, _)| last.ident == *name)
        {
            let site = self
                .definition
                .clone()
                .unwrap_or_else(|| item.self_ty.to_token_stream().to_string());
            self.found.push(UnsafeImpl {
                trait_name: last.ident.to_string(),
                site,
                line: unsafety.span.start().line,
            });
        }
        syn::visit::visit_item_impl(self, item);
    }

    fn visit_item_macro(&mut self, item: &'ast syn::ItemMacro) {
        let Some(name) = item
            .ident
            .as_ref()
            .filter(|_| item.mac.path.is_ident("macro_rules"))
        else {
            syn::visit::visit_item_macro(self, item);
            return;
        };
        let site = format!("macro_rules! {name}");
        let outer = self.definition.replace(site.clone());
        let (arms, unparsed) = macro_arguments::transcribers(item.mac.tokens.clone());
        for (body, _) in arms {
            match macro_arguments::code(body.clone()) {
                Some(code) => code.visit(self),
                None => self.unparsed(&format!("{site}: a body not parsed"), body),
            }
        }
        if unparsed.is_some() {
            self.unparsed(
                &format!("{site}: an arm not parsed"),
                item.mac.tokens.clone(),
            );
        }
        self.definition = outer;
    }

    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        let name = mac
            .path
            .segments
            .last()
            .map_or_else(String::new, |last| last.ident.to_string());
        match macro_arguments::invocation(&name, mac.tokens.clone()) {
            Some(macro_arguments::Arguments::Items(items)) => {
                for item in &items {
                    Visit::visit_item(self, item);
                }
            }
            Some(macro_arguments::Arguments::Expressions(expressions)) => {
                for expr in &expressions {
                    Visit::visit_expr(self, expr);
                }
            }
            None => self.unparsed(
                &format!("{name}!: arguments not parsed"),
                mac.tokens.clone(),
            ),
        }
    }
}

/// The `unsafe impl`s of the governed traits ([`UNSAFE_TRAITS`]) `tokens`
/// write as token sequences, as a derive's `quote!` body writes them
/// (`unsafe impl #ig dcbor::bounded::encoding::TransferableSchema for #name
/// #tg #wc {}`), each by trait and the line of its `unsafe`: after `unsafe
/// impl`, the trait is the last name outside angle brackets before `for`,
/// read up to the impl's body or a `;`. Groups are descended into; doc text
/// is a literal, never a name.
fn quoted_impls(tokens: TokenStream, found: &mut Vec<(String, usize)>) {
    let trees: Vec<TokenTree> = tokens.into_iter().collect();
    for (at, tree) in trees.iter().enumerate() {
        if let TokenTree::Group(group) = tree {
            quoted_impls(group.stream(), found);
            continue;
        }
        let opens = matches!(tree, TokenTree::Ident(word) if word == "unsafe")
            && matches!(trees.get(at + 1), Some(TokenTree::Ident(word)) if word == "impl");
        if !opens {
            continue;
        }
        let mut depth = 0usize;
        // A `>` closing `->` closes no angle bracket.
        let mut arrow = false;
        let mut named: Option<String> = None;
        for header in &trees[at + 2..] {
            match header {
                TokenTree::Group(group) if depth == 0 && group.delimiter() == Delimiter::Brace => {
                    break;
                }
                TokenTree::Punct(punct) if depth == 0 && punct.as_char() == ';' => break,
                TokenTree::Ident(word) if depth == 0 && word == "for" => {
                    if let Some(name) = named.take().filter(|name| {
                        UNSAFE_TRAITS
                            .iter()
                            .any(|(governed, _)| name.as_str() == *governed)
                    }) {
                        found.push((name, tree.span().start().line));
                    }
                    break;
                }
                TokenTree::Ident(word) if depth == 0 => named = Some(word.to_string()),
                TokenTree::Punct(punct) => match punct.as_char() {
                    '<' => depth += 1,
                    '>' if !arrow => depth = depth.saturating_sub(1),
                    _ => {}
                },
                TokenTree::Group(_) | TokenTree::Ident(_) | TokenTree::Literal(_) => {}
            }
            arrow = matches!(header, TokenTree::Punct(punct)
                if punct.as_char() == '-' && punct.spacing() == Spacing::Joint);
        }
    }
}

/// A governed `unsafe impl` as the listing names it ([`UNSAFE_IMPLS`]):
/// where it is written (a library module's path, or a derive source file),
/// the trait and the site; and the file, relative to the crate root, and the
/// line of its `unsafe`, which its SAFETY comment sits above.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Governed {
    location: String,
    trait_name: String,
    site: String,
    file: String,
    line: usize,
}

/// The governed impls of the library's shipped modules ([`Module::unsafe_impls`]).
fn shipped_impls(census: &Census) -> Vec<Governed> {
    census
        .modules
        .iter()
        .enumerate()
        .filter(|&(index, _)| !census.test(index))
        .flat_map(|(_, module)| {
            module.unsafe_impls.iter().map(|found| Governed {
                location: module.path.clone(),
                trait_name: found.trait_name.clone(),
                site: found.site.clone(),
                file: module.file.clone(),
                line: found.line,
            })
        })
        .collect()
}

/// The governed impls the derive's generators write into their expansions
/// (`dcbor-derive/src` under `root`): each function's body read as tokens
/// ([`quoted_impls`]), test-only functions excluded ([`collect_fns`]), each
/// impl by its file and generator function. The census walks the library
/// alone and never sees generated code; a file that does not parse is a
/// fault.
fn generated_impls(root: &Path) -> Result<Vec<Governed>, Vec<String>> {
    let mut files = BTreeSet::new();
    source_tree::sources(&root.join("dcbor-derive").join("src"), &mut files);
    let mut found = Vec::new();
    let mut faults = Vec::new();
    for file in files {
        let shown = file
            .strip_prefix(root)
            .unwrap_or(&file)
            .display()
            .to_string();
        let source = fs::read_to_string(&file)
            .unwrap_or_else(|error| panic!("{}: cannot be read: {error}", file.display()));
        let syntax = match syn::parse_file(&source) {
            Ok(syntax) => syntax,
            Err(error) => {
                faults.push(format!("{shown}: does not parse: {error}"));
                continue;
            }
        };
        let mut fns: Vec<(&syn::Signature, &syn::Block)> = Vec::new();
        collect_fns(&syntax.items, &mut fns);
        for (signature, block) in fns {
            let mut quoted = Vec::new();
            quoted_impls(block.to_token_stream(), &mut quoted);
            for (trait_name, line) in quoted {
                found.push(Governed {
                    location: shown.clone(),
                    trait_name,
                    site: signature.ident.to_string(),
                    file: shown.clone(),
                    line,
                });
            }
        }
    }
    if faults.is_empty() {
        Ok(found)
    } else {
        Err(faults)
    }
}

/// The text of the `// SAFETY:` comment directly above `line` (1-based) of
/// `source`, attribute lines between them skipped: of the contiguous `//`
/// comment lines ending there (a doc comment is none), those from the one
/// beginning `SAFETY:` on, each line's text after its `//` joined by a
/// space, so a label broken across lines reads whole. `None` when no such
/// comment is there.
fn safety_comment(source: &str, line: usize) -> Option<String> {
    let lines: Vec<&str> = source.lines().collect();
    let mut above = line.checked_sub(1)?.min(lines.len());
    while above > 0 && lines[above - 1].trim_start().starts_with("#[") {
        above -= 1;
    }
    let end = above;
    let comment = |text: &str| {
        let text = text.trim_start();
        text.starts_with("//") && !text.starts_with("///") && !text.starts_with("//!")
    };
    while above > 0 && comment(lines[above - 1]) {
        above -= 1;
    }
    let texts: Vec<&str> = lines[above..end]
        .iter()
        .map(|text| text.trim_start().trim_start_matches("//").trim())
        .collect();
    let first = texts.iter().position(|text| text.starts_with("SAFETY:"))?;
    Some(texts[first..].join(" "))
}

/// Every governed impl of `impls` that `listed` does not name; every one
/// whose SAFETY comment ([`safety_comment`], read from its file under
/// `root`) is missing or does not name each obligation of its trait
/// ([`UNSAFE_TRAITS`]) as `label:`; and every entry of `listed` no impl
/// matches.
fn unsafe_impl_violations(
    root: &Path,
    impls: &[Governed],
    listed: &[(&str, &str, &str)],
) -> Vec<String> {
    let mut violations = Vec::new();
    let mut sources: BTreeMap<String, String> = BTreeMap::new();
    for found in impls {
        let shown = format!(
            "{}: unsafe impl {} for {}",
            found.location, found.trait_name, found.site
        );
        if !listed.iter().any(|&(location, trait_name, site)| {
            location == found.location && trait_name == found.trait_name && site == found.site
        }) {
            violations.push(format!("{shown}: not listed"));
        }
        let source = sources.entry(found.file.clone()).or_insert_with(|| {
            fs::read_to_string(root.join(&found.file))
                .unwrap_or_else(|error| panic!("{}: cannot be read: {error}", found.file))
        });
        let obligations: &[&str] = UNSAFE_TRAITS
            .iter()
            .find(|(name, _)| *name == found.trait_name)
            .map_or(&[][..], |(_, obligations)| *obligations);
        match safety_comment(source, found.line) {
            None => violations.push(format!(
                "{}:{}: {shown}: no adjacent `// SAFETY:` comment",
                found.file, found.line
            )),
            Some(text) => {
                let missing: Vec<&str> = obligations
                    .iter()
                    .copied()
                    .filter(|label| !text.contains(&format!("{label}:")))
                    .collect();
                if !missing.is_empty() {
                    violations.push(format!(
                        "{}:{}: {shown}: its SAFETY comment names no {missing:?}",
                        found.file, found.line
                    ));
                }
            }
        }
    }
    for &(location, trait_name, site) in listed {
        if !impls.iter().any(|found| {
            found.location == location && found.trait_name == trait_name && found.site == site
        }) {
            violations.push(format!(
                "{location}: unsafe impl {trait_name} for {site}: listed, but no such impl"
            ));
        }
    }
    violations
}

/// What an implementer upholds for the engine is known and stated at every
/// site: every shipped `unsafe impl` of every public unsafe trait
/// ([`UNSAFE_TRAITS`]), in the library and in what the derive generates, is
/// listed ([`UNSAFE_IMPLS`]), and the `// SAFETY:` comment on each names
/// every obligation of its trait, `Entries`' `moves` included. The derive's
/// generated impls are exercised under Miri (`tests/miri-suites.txt`):
/// `TransferableSchema` by `owned_pipeline_interleavings`'
/// `a_derived_records_preparation_transfers_between_workers`; `Fields`,
/// `InPlace` and `Reclaim` of field maps, newtypes and units by
/// `resumable_contract`'s `derive::derived_nested_fields_resume_*` and
/// `derive::derived_unit_and_newtype_resume_*`; `Variants` and `Payload` by
/// `derive::every_enum_shape_resumes_*` and
/// `derive::tagged_and_generic_nested_values_resume_*`.
#[test]
fn every_unsafe_impl_of_a_governed_trait_is_listed_and_names_its_obligations() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let census = census(root);
    assert!(census.tree.faults.is_empty(), "{:#?}", census.tree.faults);
    let mut impls = shipped_impls(&census);
    impls.extend(generated_impls(root).unwrap_or_else(|faults| panic!("{faults:#?}")));
    let violations = unsafe_impl_violations(root, &impls, UNSAFE_IMPLS);
    assert!(violations.is_empty(), "{violations:#?}");
}

/// The listing's pass and fail scenarios: a listed impl naming its
/// obligations, one nested in a function, one a macro's transcriber writes
/// and a derive generator's naming them pass; an impl with no adjacent
/// SAFETY comment, one whose comment (above an attribute) names some
/// obligations only, an unlisted impl and a listed impl that is gone fail; a
/// test-only impl, a generator's test-only function, an impl of another
/// unsafe trait and impls named only in doc text are not counted.
#[test]
fn the_unsafe_impl_check_finds_every_unlisted_or_unjustified_impl_and_nothing_else() {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("unsafe_impl_census_tree");
    if root.exists() {
        fs::remove_dir_all(&root).expect("the previous fixture tree is removable");
    }
    for directory in ["src", "dcbor-derive/src"] {
        fs::create_dir_all(root.join(directory)).expect("the fixture tree is writable");
    }
    for (name, source) in [
        (
            "src/lib.rs",
            "mod schemas;\n\
             /// unsafe impl Entries for Documented {}\n\
             pub struct Documented;\n\
             // SAFETY: references: held. cursors: none. recursion: none.\n\
             unsafe impl TransferableSchema for Listed {}\n\
             unsafe impl TransferableSchema for Bare {}\n\
             // SAFETY: cursor type: one. self-reference:\n\
             #[cfg(feature = \"std\")]\n\
             unsafe impl<T: Schema> crate::encoding::Entries for Wrapped<T> where T: Sync {}\n\
             unsafe impl Send for Other {}\n\
             #[cfg(test)]\n\
             unsafe impl TransferableSchema for Probe {}\n\
             pub fn nested() {\n\
             \x20   // SAFETY: references: none. cursors: none.\n\
             \x20   // recursion: none.\n\
             \x20   unsafe impl TransferableSchema for Inner {}\n\
             }\n",
        ),
        (
            "src/schemas.rs",
            "macro_rules! scalars { ($($ty:ty),*) => {$(\n\
             \x20   // SAFETY: references: none. cursors: none. recursion: none.\n\
             \x20   unsafe impl TransferableSchema for $ty {}\n\
             )*}; }\n\
             // SAFETY: references: none. cursors: none.\n\
             unsafe impl TransferableSchema for Unlisted {}\n",
        ),
        (
            "dcbor-derive/src/lib.rs",
            "pub fn expand() -> TokenStream {\n\
             \x20   /// unsafe impl dcbor::bounded::encoding::Entries for Doc {}\n\
             \x20   let ig = 0;\n\
             \x20   quote! {\n\
             \x20       // SAFETY: references: fields. cursors: none.\n\
             \x20       unsafe impl #ig dcbor::bounded::encoding::TransferableSchema for #name #tg #wc {}\n\
             \x20   }\n\
             }\n\
             #[cfg(test)]\n\
             fn probe() -> TokenStream { quote! { unsafe impl dcbor::bounded::encoding::Entries for Probe {} } }\n",
        ),
    ] {
        fs::write(root.join(name), source).expect("the fixture tree is writable");
    }
    let scanned = census(&root);
    assert!(scanned.tree.faults.is_empty(), "{:#?}", scanned.tree.faults);
    let mut impls = shipped_impls(&scanned);
    impls.extend(generated_impls(&root).unwrap_or_else(|faults| panic!("{faults:#?}")));
    let listed = [
        ("crate", "TransferableSchema", "Listed"),
        ("crate", "TransferableSchema", "Bare"),
        ("crate", "Entries", "Wrapped < T >"),
        ("crate", "TransferableSchema", "Inner"),
        (
            "crate::schemas",
            "TransferableSchema",
            "macro_rules! scalars",
        ),
        ("dcbor-derive/src/lib.rs", "TransferableSchema", "expand"),
        ("crate", "TransferableSchema", "Gone"),
    ];
    assert_eq!(
        unsafe_impl_violations(&root, &impls, &listed),
        vec![
            "src/lib.rs:6: crate: unsafe impl TransferableSchema for Bare: no adjacent \
             `// SAFETY:` comment"
                .to_string(),
            "src/lib.rs:9: crate: unsafe impl Entries for Wrapped < T >: its SAFETY comment \
             names no [\"transfer\", \"moves\"]"
                .to_string(),
            "crate::schemas: unsafe impl TransferableSchema for Unlisted: not listed".to_string(),
            "src/schemas.rs:6: crate::schemas: unsafe impl TransferableSchema for Unlisted: its \
             SAFETY comment names no [\"recursion\"]"
                .to_string(),
            "dcbor-derive/src/lib.rs:6: dcbor-derive/src/lib.rs: unsafe impl TransferableSchema \
             for expand: its SAFETY comment names no [\"recursion\"]"
                .to_string(),
            "crate: unsafe impl TransferableSchema for Gone: listed, but no such impl".to_string(),
        ]
    );
}

/// Where shipped code names a way to allocate other than through the global
/// allocator ([`Module::allocators`]), by module path and name.
fn foreign_allocators(census: &Census) -> Vec<(String, String)> {
    census
        .modules
        .iter()
        .enumerate()
        .filter(|&(index, _)| !census.test(index))
        .flat_map(|(_, module)| {
            module
                .allocators
                .iter()
                .map(|(name, _)| (module.path.clone(), name.clone()))
        })
        .collect()
}

/// The library allocates memory only through the global allocator: no
/// shipped code defines or installs one, enables the allocator API or names
/// the standard library's `Allocator`. The crate's own `Allocator` grants
/// permits, never memory, so no allocator handed to a scope can allocate.
/// This is what the physical witness rests on: a global heap observer sees
/// every physical allocation the library makes, natively and under Miri,
/// and inside a model checker, whose runtime allocates on the same threads,
/// nothing could attribute them (`src/sync/models.rs`; the support crate's
/// `pipeline::Unwitnessed`).
#[test]
fn the_library_allocates_only_through_the_global_allocator() {
    let census = census(Path::new(env!("CARGO_MANIFEST_DIR")));
    assert!(census.tree.faults.is_empty(), "{:#?}", census.tree.faults);
    assert_eq!(
        foreign_allocators(&census),
        Vec::<(String, String)>::new(),
        "shipped code allocates past the global allocator: the heap observer would not see it"
    );
}

/// The allocator check's pass and fail scenarios: a global allocator
/// installed, the allocator API enabled and the standard library's
/// `Allocator` named are found; the global allocator's own functions, the
/// crate's own `Allocator`, a test-only global allocator and a name in doc
/// text are not.
#[test]
fn the_allocator_check_finds_every_allocator_past_the_global_one_and_nothing_else() {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("allocator_census_tree");
    if root.exists() {
        fs::remove_dir_all(&root).expect("the previous fixture tree is removable");
    }
    let src = root.join("src");
    fs::create_dir_all(&src).expect("the fixture tree is writable");
    for (name, source) in [
        (
            "lib.rs",
            "#![feature(allocator_api)]\nmod engine;\nmod policy;\n",
        ),
        (
            "engine.rs",
            "struct Counting;\n\
             unsafe impl core::alloc::GlobalAlloc for Counting {}\n\
             #[global_allocator]\nstatic HEAP: Counting = Counting;\n\
             pub fn boxed<A: std::alloc::Allocator>(a: A) {}\n\
             /// Never a GlobalAlloc: doc text.\n\
             pub fn raw(l: core::alloc::Layout) { unsafe { alloc::alloc::dealloc(alloc::alloc::alloc(l), l) } }\n",
        ),
        (
            "policy.rs",
            "pub trait Allocator { fn allocate(&mut self); }\n\
             #[cfg(test)]\nmod checks { #[global_allocator] static T: super::Heap = super::Heap; }\n",
        ),
    ] {
        fs::write(src.join(name), source).expect("the fixture tree is writable");
    }
    let scanned = census(&root);
    assert!(scanned.tree.faults.is_empty(), "{:#?}", scanned.tree.faults);
    let found = |module: &str, name: &str| (module.to_string(), name.to_string());
    assert_eq!(
        foreign_allocators(&scanned),
        vec![
            found("crate", "allocator_api"),
            found("crate::engine", "GlobalAlloc"),
            found("crate::engine", "global_allocator"),
            found("crate::engine", "std::alloc::Allocator"),
        ]
    );
}

/// Every function, of a shipped module within an unsafe trust boundary
/// ([`Census::tainted`]), whose comparisons, arithmetic and bound calls stay
/// outside the seam, by module, function (a method as `Owner::method`, its
/// `impl` block's type or its trait) and why: none of them derives a
/// pointer, an offset, a length or a capacity that unsafe code relies on,
/// or each is checked at compile time or by what the reason names. One entry
/// names one function, never a module. Everything else in such a module goes
/// through the seam (`bounded::boundary`). An exemption whose function has
/// no such site is stale.
const BOUNDARY_EXEMPTIONS: &[(&str, &str, &str)] = &[
    (
        "crate::bounded::decode::construction::construct",
        "Constructed::pending_units",
        "the pending field's units within the recorded initialization prefix, re-used by terminal destruction without a policy",
    ),
    (
        "crate::bounded::decode::construction::construct",
        "Constructed::observe_permits",
        "read-only custody traversal re-checks the prefix recorded by initialization, no policy",
    ),
    (
        "crate::bounded::decode::construction::parse",
        "Parsed::observe_permits",
        "read-only custody traversal re-checks the prefix recorded by initialization, no policy",
    ),
    (
        "crate::bounded::decode::cursor::publication",
        "PublishedArena::observe_prefix",
        "read-only custody traversal re-checks recorded transfer and release prefixes, no policy",
    ),
    (
        "crate::bounded::decode::construction::in_place::btree",
        "drop_prefix_arenas",
        "terminal destruction projects the recorded prefix onto four fixed arena fields; no admission or policy",
    ),
    (
        "crate::bounded::decode::construction::stable",
        "drop_pending",
        "terminal destruction selects fixed fields from their recorded initialized prefix, no policy",
    ),
    (
        "crate::bounded::decode::storage",
        "Storage::drop_prefix",
        "terminal destruction selects fixed fields from their recorded initialized prefix, no policy",
    ),
    (
        "crate::bounded::decode::construction::reclamation",
        "Depth::descend",
        "dispatch recursion count checked against the root's declaration, no pointer or allocation length",
    ),
    (
        "crate::bounded::decode::construction::reclamation",
        "recounted",
        "a count of cleanup calls against the count before the call, no pointer and no policy",
    ),
    (
        "crate::bounded::decode::construction::reclamation",
        "admitted_depth",
        "const evaluation of the root's declared dispatch depth before admission (E0080)",
    ),
    (
        "crate::bounded::decode::construction::reclamation",
        "Prefix::set",
        "niche encoding of an initialization count whose task bounds it before writing; no field or offset selected here",
    ),
    (
        "crate::bounded::decode::construction::reclamation",
        "record_cost",
        "bound composition of the production record's fixed-size writes, overflow refused",
    ),
    (
        "crate::bounded::decode::construction::reclamation",
        "Depth::ascend",
        "the dispatch level left, called only by Cleanup::descend after the level it entered, so never below zero; no pointer",
    ),
    (
        "crate::bounded::decode::construction::reclamation",
        "Prefix::initialized",
        "the niche encoding undone: one less than a nonzero stored count, never below zero",
    ),
    (
        "crate::bounded::decode::construction::reclamation",
        "Prefix::advance",
        "one more unit initialized, recorded after its write, which its task refuses past INIT_STEPS; the stored count is checked in Prefix::set",
    ),
    (
        "crate::bounded::decode::construction::reclamation",
        "Reclaimer::step",
        "a record's cleanup calls left, refused as PlanMismatch at zero before one is taken, no pointer",
    ),
    (
        "crate::bounded::decode::construction::reclamation",
        "Reclaimer::queue_position",
        "observation without a policy: the queued records counted as the walk visits them, at most one per live block",
    ),
    (
        "crate::bounded::decode::construction::reclamation::owned",
        "defer",
        "deferred reference counter overflow guard, no pointer derived and no policy",
    ),
    (
        "crate::bounded::decode::construction::reclamation::owned",
        "process",
        "the deferred releases performed, one less than the count read, in the match arm of a count of two or more; the one kept holds the block allocated",
    ),
    (
        "crate::bounded::decode::construction::reclamation::owned",
        "drain_terminally",
        "test-only drain nesting instrumentation; the shipped drain has no comparison",
    ),
    (
        "crate::bounded::policy::record",
        "claim",
        "a recording counter's claim limit; indexes derived from it are bounds-checked slice indexes, no policy",
    ),
    (
        "crate::bounded::policy::record",
        "raise",
        "a monotone verified-prefix counter; read back only through bounds-checked slice ranges, no policy",
    ),
    (
        "crate::bounded::policy::record",
        "Session::boundary",
        "clamps the verified prefix to the claimed count before a checked `get` range, and names an unpublished slot by its place in that range, no policy",
    ),
    (
        "crate::bounded::policy::record",
        "Session::finish",
        "the holders besides the reader, reported: one less than a strong count the refused unwrap's own reference keeps above zero, no pointer",
    ),
    (
        "crate::bounded::policy::record",
        "Recording::join",
        "a family's number, one past a count claimed below u64::MAX, no pointer",
    ),
    (
        "crate::bounded::policy::record",
        "Recording::mint",
        "an identity's sequence, one past a count claimed below u64::MAX, no pointer",
    ),
    (
        "crate::bounded::policy::record",
        "Recording::policy",
        "a policy's number, one past a count claimed below u64::MAX, no pointer",
    ),
    (
        POLICY,
        "Ceilings::foreground_after",
        "the lifetime work ceiling over a checked sum, refused as Work",
    ),
    (
        POLICY,
        "Ceilings::requested_after",
        "a request against the live and requested ceilings, refused as TooLarge or Requested",
    ),
    (
        POLICY,
        "Authority::plan_reclaim",
        "cleanup's account, saturating: never refused for its arithmetic",
    ),
    (
        POLICY,
        "Authority::turn_after",
        "the turn's allowance over a checked sum, refused as Turn",
    ),
    (
        POLICY,
        "Authority::used",
        "two accounts summed for reporting, saturating",
    ),
    (
        POLICY,
        "Authority::begin_turn",
        "a turn's allowance capped at the quantum",
    ),
    (
        POLICY,
        "Authority::remaining",
        "the work still admissible, reported, never read by an admission",
    ),
    (
        POLICY,
        "saturating_then",
        "two accounts summed for reporting, saturating",
    ),
    (
        POLICY,
        "Count::add",
        "whether a wait-free addition fit, its overflow a sticky flag",
    ),
    (
        POLICY,
        "Storage::reserve",
        "live capacity against its ceiling, refused as Storage",
    ),
    (
        POLICY,
        "Storage::release",
        "a release of bytes not held, a defect that panics",
    ),
    (
        POLICY,
        "Reservation::split",
        "a permit's bytes divided, refused as Insufficient",
    ),
    (
        POLICY,
        "Reservation::merge",
        "two permits' bytes summed, refused as Overflow",
    ),
    (POLICY, "less", "a ledger difference, None below zero"),
    (
        POLICY,
        "Credits::checked_add",
        "two families' ledgers summed, None on overflow",
    ),
    (
        POLICY,
        "Credits::conserved_with",
        "consumed, forfeited and held credit summed, None on overflow",
    ),
    (
        POLICY,
        "AdmissionTrace::last",
        "the last admission's index, read through a bounds-checked slice index",
    ),
    (
        POLICY,
        "AdmissionTrace::recent",
        "the first admission kept, read through bounds-checked slice indexes",
    ),
    (
        POLICY,
        "AdmissionTrace::assert_calls",
        "a diagnostic's windows, read through bounds-checked slice ranges",
    ),
    (
        POLICY,
        "Limits::share_within",
        "a share's live ceiling, at most its family's",
    ),
    (
        POLICY,
        "Limits::requesting_at_most",
        "the requested ceiling, only ever lowered",
    ),
    (
        POLICY,
        "HistoryCounts::of",
        "a recorded history's answers counted, each at most the history's length, no pointer",
    ),
    (
        POLICY,
        "AdmissionTrace::record",
        "the admissions traced, one more per call; its place in the fixed storage is the remainder by that storage's length, read through a bounds-checked index",
    ),
    (
        POLICY,
        "Limits::measure",
        "the calls a report skips: this policy's slots of one preallocated store, whose length is a usize, no pointer",
    ),
    (
        POLICY,
        "Limits::admit_traced",
        "the instrument's refusals counted, and the call's index, one less than the attempts admit has just raised; a terminal policy returns before either",
    ),
    (
        POLICY,
        "Limits::admit",
        "the admission clock against its simulated expiry, the attempts and requests counted, and the scheduled refusals left, one fewer only when some are; no terminal policy reaches it, no pointer",
    ),
    (
        POLICY,
        "Limits::assert_units",
        "a test instrument's assertion over recorded units",
    ),
    (
        GOVERNANCE,
        "Governor::operation",
        "an operation's live ceiling, at most its group's",
    ),
    (
        GOVERNANCE,
        "Governor::used",
        "two accounts summed for reporting, saturating",
    ),
    (
        GOVERNANCE,
        "Governor::remaining",
        "the work still admissible, reported, never read by an admission",
    ),
    (
        GOVERNANCE,
        "OperationBudget::tighten_deadline",
        "the earlier of two instants",
    ),
    (
        GOVERNANCE,
        "OperationBudget::standing",
        "the monotonic clock against the deadline, refused as Deadline",
    ),
    (
        GOVERNANCE,
        "OperationBudget::with_terminal",
        "two accounts summed for reporting, saturating",
    ),
    (
        "crate::bounded::decode::storage",
        "Storage::reclaim_remaining",
        "a count of cleanup calls",
    ),
    (
        "crate::bounded::decode::storage",
        "Storage::reclaim_copy_remaining",
        "a count of cleanup calls",
    ),
    (
        "crate::bounded::decode::storage::element",
        "erase_newest",
        "the elements past those kept, underflow refused as PlanMismatch; the window is clamped through the seam and erased through a bounds-checked slice",
    ),
    (
        "crate::bounded::decode::storage",
        "Storage::settle_remaining",
        "a count of settlement calls",
    ),
    (
        "crate::bounded::decode::storage",
        "StoragePosition::class",
        "a cleanup class read from a position without a policy, no pointer derived",
    ),
    (
        "crate::bounded::decode::storage",
        "Spare::push_pair",
        "the free slots against the two a pair takes, checked before Vec::push within reserved capacity, no pointer",
    ),
    (
        "crate::bounded::decode::cursor",
        "RetainedTerms::of",
        "bound arithmetic of the retained parse",
    ),
    (
        "crate::bounded::decode::cursor",
        "RetainedTerms::peak_of",
        "bound arithmetic of the retained parse",
    ),
    (
        "crate::bounded::decode::cursor",
        "ParserContinuation::reclaim_remaining",
        "a count of cleanup calls",
    ),
    (
        "crate::bounded::decode::cursor",
        "ParserContinuation::advance",
        "checked lengths refused as Overflow, and the phase chosen by children remaining; the input position advances only over bytes a head or a checked payload read, and every slice at it is bounds-checked, no pointer",
    ),
    (
        "crate::bounded::decode::storage",
        "Spare::room",
        "the free slots: an arena's tracked capacity less its elements, which only a push into a free slot adds, never past it",
    ),
    (
        "crate::bounded::decode::storage",
        "Storage::len",
        "the elements of two allocations counted together, no pointer",
    ),
    (
        "crate::bounded::decode::storage",
        "Storage::is_empty",
        "an arena's elements tested for none, no pointer",
    ),
    (
        "crate::bounded::decode::storage",
        "Storage::reclaim_under",
        "the drained element's place among those held, recorded as an observation alone: a relocating arena holds at least one, and the element is taken through safe vector and iterator calls",
    ),
    (
        "crate::bounded::decode::storage",
        "Storage::transfer_step",
        "the parts transferred, refused past the last through the seam, advanced by one after the part's write",
    ),
    (
        "crate::bounded::decode::storage",
        "Storage::truncate_copy_step",
        "an arena's length against the length it is truncated to, no pointer",
    ),
    (
        "crate::bounded::decode::storage",
        "Storage::initialize_step",
        "the units written, refused past the last through the seam, the pending custody's the units past the first two, advanced by one after the write",
    ),
    (
        "crate::bounded::decode",
        "StoredKind::retain",
        "a payload's start, its end less its length, None for a payload longer than its end, which the parser refuses as PlanMismatch: the range the unchecked conversion reads never wraps, and the parser passes the validated slice with that slice's own end",
    ),
    (
        "crate::bounded::decode",
        "Node::children",
        "the first child's index, one past a node's own, read only through a bounds-checked slice",
    ),
    (
        "crate::bounded::decode",
        "Children::next",
        "checked indexing of a published document's children, no policy",
    ),
    (
        "crate::bounded::decode",
        "decode_with",
        "a count of shared parser driver steps within its bound, no pointer",
    ),
    (
        "crate::bounded::decode",
        "Options::nested",
        "wire profile composition in a constant: one level deeper, saturating at the unrestricted depth, no policy",
    ),
    (
        "crate::bounded::decode",
        "Options::either",
        "wire profile composition in a constant: the deeper of two depths, no policy",
    ),
    (
        "crate::bounded::decode",
        "scoped_decode_bound",
        "bound composition of the one-call typed decode, overflow refused",
    ),
    (
        "crate::bounded::decode",
        "decode_typed",
        "a count of driver steps within the bound, no pointer",
    ),
    (
        "crate::bounded::decode",
        "complete",
        "a count of driver steps within the bound, no pointer",
    ),
    (
        "crate::bounded::decode",
        "shut_down",
        "a count of driver steps within the bound, no pointer",
    ),
    (
        "crate::bounded::decode::project",
        "__field",
        "a field key against the canonical order of a checked map's keys, no policy and no pointer",
    ),
    (
        TEXT,
        "inline",
        "a carrier's capacity against a text's length, no policy and no pointer: the copy compares them again through the seam",
    ),
    (
        TEXT,
        "copy_inline",
        "a window's ends: its start and its source refused past the capacity through the seam before the start is subtracted, its end clamped through it to what remains, and the copied part's length taken only where the seam finds its end past the start; whether that part ends the source is told to the value's rule alone",
    ),
    (
        TEXT,
        "admit_window",
        "a window's start, its end less a width clamped to that end through the seam, never below zero",
    ),
    (
        OPTIONAL,
        "OptionalState::release_scratch",
        "an erasure window's width within the scratch, its end less its start, both clamped to the scratch's size through the seam and the end never below the start",
    ),
    (
        TEXT,
        "copy_buffer",
        "a copy window's ends: its start refused past the source through the seam before it is subtracted, its end clamped through it to what remains, backed off to a boundary only while past the start, and refused past the storage's capacity through it before a byte is written",
    ),
    (
        TEXT,
        "scalar_window",
        "a window's least bytes, its cap less a scalar's three continuation bytes, evaluated in a constant by every caller",
    ),
    (
        PROTECTED,
        "Protected::new",
        "supplied storage's length against the content's, refused when they differ before the bounds-checked copy",
    ),
    (
        PROTECTED,
        "Protected::acquire",
        "supplied storage's length against the bytes asked for, refused when they differ; the copy compares each window with the storage's own answer again through the seam",
    ),
    (
        "crate::bounded::decode::project",
        "MapView::get_encoded",
        "a sought key's encoding against the canonical order of a checked map's keys, no pointer",
    ),
    (
        ENTRIES,
        "[u8]::canonical_cmp",
        "two keys' canonical order, no pointer",
    ),
    (
        ENTRIES,
        "macro_rules! integer_keys",
        "two integer keys' canonical order, no pointer",
    ),
    (
        ENTRIES,
        "CanonicalMap::instruction",
        "an entry's index, one less than an instruction index past the head's, read through a bounds-checked get",
    ),
    (
        "crate::bounded::decode::project",
        "project",
        "a count of check steps within its bound, no pointer",
    ),
    (
        "crate::bounded::decode::project::check",
        "Fields::new",
        "a schema's key order and required counts, asserted in a constant",
    ),
    (
        "crate::bounded::decode::project::check",
        "check_bound",
        "bound composition of a schema check, overflow refused",
    ),
    (
        "crate::bounded::decode::project::check",
        "Check::visit",
        "a text's checked bytes against its length, choosing whether another window follows; the window's own start is refused past the text through the seam",
    ),
    (
        "crate::bounded::decode::project::check",
        "Check::advance",
        "a record's required fields found, one more at most per field of the schema, whose own count of them is a u32; compared with that count, no pointer",
    ),
    (
        "crate::bounded::decode::project::check",
        "payload",
        "the governed boxes on a path, one more only below the box's declared levels, compared through the seam first; no pointer",
    ),
    (
        "crate::bounded::decode::project::check",
        "read",
        "a node's first child, one past its own index within the arena, read only through node_at's checked index; and an enum array's length against its variant's part count, no pointer",
    ),
    (
        "crate::bounded::decode::construction",
        "node_at",
        "a node index checked against the document before a safe slice index, no pointer, no policy",
    ),
    (
        "crate::bounded::decode::construction::construct",
        "ConstructTerms::of",
        "bound composition of the owned construction, overflow None",
    ),
    (
        "crate::bounded::decode::construction::construct",
        "typed_decode_bound",
        "bound composition of the typed decode, overflow refused",
    ),
    (
        "crate::bounded::decode::construction::in_place",
        "root_cost",
        "the construction cost algebra: a root's session units, overflow None",
    ),
    (
        "crate::bounded::decode::construction::in_place",
        "remaining",
        "a count of cleanup calls, observed without a policy",
    ),
    (
        "crate::bounded::decode::construction::in_place::vector",
        "build_sequence",
        "checked lengths refused as Overflow, the committed count set_len records among them, and the parts begun of the element in progress checked against its part count before a record is pushed or committed",
    ),
    (
        "crate::bounded::decode::construction::in_place::vector",
        "remaining_sequence",
        "a count of cleanup calls, observed without a policy; a record's slot from its checked place in the count, none computed for a record past it",
    ),
    (
        "crate::bounded::decode::construction::in_place::vector",
        "permits_sequence",
        "custody observed without a policy: a record's slot from its checked place in the count, none computed for a record past it",
    ),
    (
        "crate::bounded::decode::construction::in_place::vector",
        "State::observe",
        "observation without a policy: the newest record's commitment read from the records past the committed elements' parts, checked arithmetic, no pointer",
    ),
    (
        "crate::bounded::decode::construction::in_place::vector",
        "reclaim_sequence",
        "the newest record's place, one less than the records held, none when there are none, and the records past the committed elements' parts, checked arithmetic read as committed on overflow; the slot's prefix comparison goes through the seam",
    ),
    (
        "crate::bounded::decode::construction::in_place::fixed_bytes",
        "inline_passes",
        "the construction cost algebra",
    ),
    (
        "crate::bounded::decode::construction::in_place",
        "deeper",
        "a declared dispatch depth, the deeper of two constants, evaluated in a constant",
    ),
    (
        "crate::bounded::decode::construction::in_place::btree",
        "permits_tree",
        "custody observed without a policy: the metadata prefix re-checked before it is read, as observe",
    ),
    (
        "crate::bounded::decode::construction::in_place::btree::cleanup",
        "Owed::new",
        "a count of cleanup calls, overflow None",
    ),
    (
        "crate::bounded::decode::construction::in_place::btree::cleanup",
        "Owed::record",
        "a count of cleanup calls, overflow None",
    ),
    (
        "crate::bounded::decode::construction::input",
        "copy_terms",
        "bound composition of the input copy, overflow refused",
    ),
    (
        "crate::bounded::decode::construction::operation",
        "OperationTerms::of",
        "bound composition of an owned operation, overflow refused",
    ),
    (
        "crate::bounded::decode::construction::operation",
        "OperationTerms::peak",
        "bound composition of an owned operation, overflow refused",
    ),
    (
        "crate::bounded::decode::construction::operation",
        "Position::partial",
        "a cleanup class read from a position without a policy, no pointer derived",
    ),
    (
        "crate::bounded::decode::construction::parse",
        "ParseTerms::of",
        "bound composition of the owned parse, overflow refused",
    ),
    (
        "crate::bounded::decode::construction::reclamation::owned",
        "ScopeTerms::of",
        "bound composition of an owned record, overflow refused",
    ),
    (
        "crate::bounded::decode::construction::stable",
        "Pending::bind",
        "acquisition ticket counter, overflow refused before minting, no pointer",
    ),
    (
        "crate::bounded::decode::construction::stable",
        "Contract::of",
        "a header's size and its permit's summed, evaluated in a constant by every shipped caller, where a sum past a quantum fails to compile",
    ),
    (
        "crate::bounded::decode::construction::stable",
        "Stack::push",
        "the records in the chain, one more once the new record is its head: at most one per live block, and a walk over the count stops at the chain's end too",
    ),
    (
        "crate::bounded::decode::construction::stable",
        "Stack::pop",
        "the records in the chain, one fewer once its head, present, is unlinked: each was counted by its push, so never below zero",
    ),
    (
        "crate::bounded::decode::cursor::publication",
        "PublishedArena::transfer_work",
        "work composition of a publication's field transfers, overflow refused",
    ),
    (
        "crate::bounded::decode::cursor::publication",
        "PublishedArena::release_work",
        "work composition of a publication's releases, overflow refused",
    ),
    (
        "crate::bounded::decode::storage",
        "Storage::transfer_work",
        "work composition of a transfer, overflow refused",
    ),
    (
        "crate::bounded::decode::storage",
        "Storage::cleanup_work",
        "work composition of a cleanup, overflow refused",
    ),
    (
        OWNED,
        "Planned::observe_permits",
        "read-only custody traversal re-checks the prefix recorded by initialization, no policy",
    ),
    (
        PREPARATION,
        "Preparation::prepare_step",
        "a count of plan-pass steps within the measured shape's bound, underflow refused as PlanMismatch, no pointer",
    ),
    (
        SHAPE,
        "walked_counts",
        "bound arithmetic: declared counts summed, overflow refused, the depth capped at the symbolic limit, no pointer",
    ),
    (
        "crate::bounded::governance::codec",
        "Decoder::advance",
        "a count of continuation steps within the typed decode's bound, underflow refused as PlanMismatch, no pointer",
    ),
    (
        "crate::bounded::governance::codec",
        "Inspecting::left",
        "a count of continuation steps within the parse's and the check's bound, underflow refused as PlanMismatch, no pointer",
    ),
    (
        "crate::bounded::decode::construction::reclamation::owned",
        "add_reference",
        "a reference count's overflow guard, no policy",
    ),
    (
        "crate::bounded::decode::construction::parse",
        "Parsed::custody",
        "a re-check of a prefix the calling step records",
    ),
    (
        "crate::bounded::decode::construction::parse",
        "Parsed::parser_cell",
        "a re-check of a prefix the calling step records",
    ),
    (
        OWNED,
        "Planned::preparation_cell",
        "a re-check of a prefix the calling step records",
    ),
    (
        "crate::bounded::decode::construction::parse",
        "Parsed::remaining",
        "a count of cleanup calls, observed without a policy",
    ),
    (
        "crate::bounded::decode::construction::parse",
        "Parsed::detail",
        "observation without a policy: the one parse observation its task and a holding construction read",
    ),
    (
        "crate::bounded::decode::construction::construct",
        "Constructed::custody",
        "a re-check of a prefix the calling step records",
    ),
    (
        "crate::bounded::decode::construction::construct",
        "Constructed::remaining",
        "a count of cleanup calls, observed without a policy",
    ),
    (
        "crate::bounded::decode::construction::construct",
        "Constructed::detail",
        "observation without a policy: the one construction observation its task and a holding preparation read",
    ),
    (
        "crate::bounded::decode::construction::in_place",
        "ConstructionCost::checked_per_byte",
        "the construction cost algebra, overflow None",
    ),
    (
        "crate::bounded::decode::construction::in_place",
        "ConstructionCost::checked_add",
        "the construction cost algebra, overflow None",
    ),
    (
        "crate::bounded::decode::construction::in_place",
        "ConstructionCost::checked_children",
        "the construction cost algebra, overflow None",
    ),
    (
        "crate::bounded::decode::construction::in_place",
        "scalar_cost",
        "the construction cost algebra",
    ),
    (
        "crate::bounded::decode::construction::in_place",
        "both_children",
        "the construction cost algebra, overflow None",
    ),
    (
        "crate::bounded::decode::construction::in_place::stable_option",
        "box_cost",
        "the construction cost algebra, overflow None",
    ),
    (
        "crate::bounded::decode::construction::reclamation",
        "Depth::enter_box",
        "a count of governed boxes on a path, overflow refused; its bound is compared through the seam, no pointer",
    ),
    (
        "crate::bounded::decode::construction::in_place::text",
        "buffer_cost",
        "the construction cost algebra",
    ),
    (
        "crate::bounded::decode::construction::in_place::text",
        "buffer_cleanup",
        "the construction cost algebra, overflow None",
    ),
    (
        "crate::bounded::decode::construction::in_place::text",
        "buffer_remaining",
        "a count of cleanup calls, observed without a policy",
    ),
    (
        "crate::bounded::decode::construction::in_place::text",
        "inline_cost",
        "the construction cost algebra",
    ),
    (
        "crate::bounded::decode::construction::in_place::vector",
        "sequence_cost",
        "the construction cost algebra",
    ),
    (
        "crate::bounded::decode::construction::in_place::fields",
        "cost",
        "the construction cost algebra",
    ),
    (
        "crate::bounded::decode::construction::in_place::fields",
        "entry",
        "the construction cost algebra",
    ),
    (
        "crate::bounded::decode::construction::in_place::fields",
        "entries",
        "the construction cost algebra",
    ),
    (
        "crate::bounded::decode::construction::in_place::fields",
        "build",
        "checked lengths refused as Overflow, and the key search's bounds, narrowed only while the seam finds the low below the high: its middle lies between them, and the field it finds is started by an index the schema refuses past its last",
    ),
    (
        "crate::bounded::decode::construction::in_place::enumeration",
        "cost",
        "the construction cost algebra",
    ),
    (
        "crate::bounded::decode::construction::in_place::enumeration",
        "selection",
        "the construction cost algebra",
    ),
    (
        "crate::bounded::decode::construction::in_place::enumeration",
        "build",
        "checked lengths refused as Overflow, the array form's nonempty check, and the variant compared next, one more only below the variant count through the seam",
    ),
    (
        "crate::bounded::decode::construction::in_place::tagged",
        "cost",
        "the construction cost algebra",
    ),
    (
        "crate::bounded::decode::construction::in_place::tagged",
        "build",
        "checked lengths refused as Overflow",
    ),
    (
        "crate::bounded::decode::construction::in_place::checked",
        "checked_cost",
        "the construction cost algebra",
    ),
    (
        "crate::bounded::decode::construction::in_place::fixed_bytes",
        "fixed_cost",
        "the construction cost algebra",
    ),
    (
        "crate::bounded::decode::construction::in_place::minimal_bigint",
        "minimal_cost",
        "the construction cost algebra, overflow None",
    ),
    (
        "crate::bounded::decode::construction::in_place::minimal_bigint",
        "read",
        "a tag's child index, checked and refused as Overflow",
    ),
    (
        "crate::bounded::decode::construction::in_place::minimal_bigint",
        "MinimalBigInt::remaining",
        "a count of cleanup calls, observed without a policy",
    ),
    (
        "crate::bounded::decode::construction::in_place::btree",
        "raised",
        "plan arithmetic certified for every count through 20,000 (plan_tests); its class recorded at PlanRoot",
    ),
    (
        "crate::bounded::decode::construction::in_place::btree",
        "shape",
        "plan arithmetic certified with raised",
    ),
    (
        "crate::bounded::decode::construction::in_place::btree",
        "Shape::child",
        "plan arithmetic certified with raised",
    ),
    (
        "crate::bounded::decode::construction::in_place::btree",
        "Shape::rank",
        "plan arithmetic certified with raised",
    ),
    (
        "crate::bounded::decode::construction::in_place::btree",
        "height",
        "the height recurrence, certified with raised; allocates nothing",
    ),
    (
        "crate::bounded::decode::construction::in_place::btree",
        "meta",
        "a re-check of a prefix the calling step records",
    ),
    (
        "crate::bounded::decode::construction::in_place::btree",
        "State::observe",
        "observation without a policy",
    ),
    (
        "crate::bounded::decode::construction::in_place::btree",
        "build",
        "checked lengths refused as Overflow, and run widths before their clamp records them; the merge's positions and the entries' ranks index bounds-checked slices; a node's slot is projected only below its keys, an edge linked only as the plan's seam comparison with them admitted it, and the last node read only where the seam finds more than one",
    ),
    (
        "crate::bounded::decode::construction::in_place::btree",
        "initialize",
        "the metadata's units: past the first by its own branch, within the arenas' or past them through the seam, and refused past the last by the match before the count advances by one",
    ),
    (
        "crate::bounded::decode::construction::in_place::btree::cost",
        "allocate_write",
        "a node allocation's written bytes, three type sizes summed, evaluated in a constant by the engine, where a sum past a quantum fails to compile",
    ),
    (
        "crate::bounded::decode::construction::in_place::btree",
        "compare",
        "a window's end before its clamp records it",
    ),
    (
        "crate::bounded::decode::construction::in_place::btree::cleanup",
        "remaining",
        "a count of cleanup calls",
    ),
    (
        "crate::map",
        "Map::insert_next",
        "symbolic key order, no offset",
    ),
    (
        "crate::map",
        "MapKey::partial_cmp",
        "two keys' canonical order, no pointer",
    ),
    (
        "crate::map",
        "MapKey::cmp",
        "two keys' canonical order, no pointer",
    ),
    (
        "crate::fixed_bytes",
        "FixedBytes::partial_cmp",
        "two values' order, that of their bytes, no pointer",
    ),
    (
        "crate::fixed_bytes",
        "FixedBytes::cmp",
        "two values' order, that of their bytes, no pointer",
    ),
    (SHAPE, "levels", "bound arithmetic: merge levels of a count"),
    (
        VALUES,
        "tree_height",
        "bound arithmetic: a tree's height for a count",
    ),
    (
        VALUES,
        "tree_moves",
        "bound arithmetic: twice a tree's height, at most a few dozen",
    ),
    (
        VALUES,
        "[T]::instruction",
        "an element's index, one less than an instruction index past the head's, read through a bounds-checked get",
    ),
    (
        SHAPE,
        "Measurement::frames",
        "the measured depth, the larger of two counts",
    ),
    (
        SHAPE,
        "Measurement::open_map",
        "bound arithmetic: the measured unordered nesting, the larger of two counts",
    ),
    (
        SHAPE,
        "Measurement::close_map",
        "bound arithmetic: a closed map's measured counts, underflow refused as PlanMismatch",
    ),
    (
        SHAPE,
        "Measurement::text",
        "bound composition of a measured text's normalization, overflow refused",
    ),
    (
        "crate::bounded::encoding::preparation::dispatch",
        "Preparation::dispatch",
        "checked counts refused as Overflow, a window pair's room checked before its infallible push and refused as PlanMismatch, an inspection's nonzero count, no pointer",
    ),
    (
        "crate::bounded::encoding::preparation::dispatch",
        "Preparation::complete",
        "the published length less the omitted gap bytes, underflow refused as PlanMismatch",
    ),
    (
        "crate::bounded::encoding::preparation::dispatch",
        "end_map",
        "a map's yielded entries and its omitted gap bytes, checked and refused; a head's place in its gap, a widest head less the head written, compared with the plan's bytes through the seam and written through a bounds-checked slice",
    ),
    (
        "crate::bounded::encoding::preparation::traversal",
        "Preparation::drain_step",
        "the normalized text's bytes copied, advanced by what a clamped append took, and an inspection's values left past the clamped count; no pointer",
    ),
    (
        PREPARATION,
        "Preparation::position",
        "observation without a policy: the pending bytes, a staged quantum's and one slice's",
    ),
    (
        "crate::bounded::encoding::owned::task",
        "Prepare::initialize",
        "the record's prefix: its own units and those the preparation's cell counts, overflow refused; the sum at their most is INIT_STEPS, past which the seam refuses another unit",
    ),
    (
        "crate::bounded::encoding::owned::task",
        "OwnedPrepared::is_empty",
        "a published plan's length tested for none, no pointer",
    ),
    (
        "crate::bounded::decode::comparison",
        "KeyComparison::next_work",
        "the next turn's admission bound, a count, no pointer; none for a position past the shorter key, where compare_step refuses the turn",
    ),
    (
        "crate::bounded::decode::comparison",
        "compare_step",
        "two bytes' and two lengths' order, the comparison's result; the position is refused past the shorter key through the seam before it is subtracted, advances within the clamped window, and indexes slices bounds-checked",
    ),
    (
        "crate::bounded::decode::comparison",
        "comparison_bound",
        "bound arithmetic of a key comparison",
    ),
    (
        "crate::bounded::decode::initialization",
        "macro_rules! init_parts",
        "a part's end, overflow refused, and its units, the parent's less the part's start, underflow refused as PlanMismatch before the part's place is built in; both compared through the seam, and the parent's new count is at most the checked end",
    ),
    (
        "crate::bounded::decode::initialization",
        "macro_rules! in_place",
        "the units past the parts, a count short of them refused as PlanMismatch before a field is chosen; the count left falls by one only when it is not zero, and the count written rises by one after its unit's write, below INIT_STEPS",
    ),
    (
        "crate::bounded::decode::utf8",
        "quantum_end",
        "a window's end: a start past the payload refused as PlanMismatch, the width clamped through the seam to what remains, so the end lies within the payload",
    ),
    (
        "crate::bounded::decode::utf8",
        "window_end",
        "a text window's end, backed off at most three bytes from a quantum's; the byte there is read through a bounds-checked get",
    ),
    (
        "crate::bounded::decode::utf8",
        "validate",
        "a refusal's place in the whole payload: the window's start and end, each within the payload, around the prefix from_utf8 accepted; reported, never read by unsafe code",
    ),
    (
        "crate::bounded::decode::string_cursor",
        "StringDecoder::advance",
        "a copy's window, clamped through the seam to what remains of the source and shortened to a scalar's boundary, never below its start; read through a bounds-checked slice, no pointer",
    ),
    (
        "crate::bounded::decode::cursor::publication",
        "ParserContinuation::publish_arena_step",
        "the parts transferred, refused past the last through the seam, advanced by one after the part's write",
    ),
    (
        "crate::bounded::decode::cursor::publication",
        "PublishedArena::release_parts_step",
        "the parts released, matched before the part is dropped and refused past the last, advanced by one after it",
    ),
    (
        "crate::bounded::decode::construction::parse",
        "Parse::initialize",
        "the record's prefix: its own units and those the parser's cell counts, overflow refused; the sum at their most is INIT_STEPS, past which the seam refuses another unit",
    ),
    (
        "crate::bounded::decode::header",
        "HeaderCursor::step",
        "a head's acquired bytes against its input's end, choosing the place charged; no pointer",
    ),
    (
        "crate::bounded::decode::header",
        "HeaderState::step",
        "a head's acquired bytes, complete at the input's end or the bytes needed, advanced by one after a bounds-checked read; no pointer",
    ),
    (
        "crate::bounded::decode::header",
        "header_bound",
        "bound composition of one head, at most ten values and eighteen bytes",
    ),
    (
        "crate::bounded::decode::header",
        "HeaderTerms::of",
        "bound arithmetic: a head's bytes capped at its most",
    ),
    (
        "crate::bounded::decode::header",
        "heads_work",
        "work composition of an input's heads, overflow refused",
    ),
    (
        "crate::bounded::decode::string_cursor",
        "StringTerms::of",
        "bound composition of a string decode, overflow refused",
    ),
    (
        "crate::bounded::decode::string_cursor",
        "StringTerms::peak",
        "bound composition of a string decode's peak, overflow refused",
    ),
    (
        "crate::bounded::decode::construction::in_place::btree::cost",
        "arena",
        "the construction cost algebra, overflow None",
    ),
    (
        "crate::bounded::decode::construction::in_place::btree::cost",
        "cost",
        "the construction cost algebra, overflow None",
    ),
    (
        "crate::bounded::policy::record::codec",
        "decode",
        "a recorded word stream's codes checked, a malformed record refused as None; an identity's second word and the first unused one, each one past a fixed place in the slot's words, read through bounds-checked indexes, no pointer",
    ),
    (
        "crate::bounded::policy::record::codec",
        "encode",
        "a refused answer's code, three more than a refusal's own, at most eleven, no pointer",
    ),
    (
        "crate::bounded::encoding::preparation::fetch",
        "fetch",
        "an entry cursor's admitted node moves against those it states (a count, admitted in units), and the top cursor's index, checked and refused as PlanMismatch before the safe pair accessor",
    ),
    (
        "crate::bounded::encoding::preparation::fetch",
        "close_cursor",
        "the top cursor's index, checked and refused as PlanMismatch before the safe pair accessor",
    ),
    (
        VALUES,
        "CBOR::instruction",
        "the numeric profile: a negative argument above i64::MAX is out of range, no offset",
    ),
    (
        "crate::bounded::decode::construction::in_place::enumeration",
        "remaining",
        "a count of cleanup calls, observed without a policy",
    ),
    (
        "crate::bounded::decode::construction::in_place::fields",
        "remaining",
        "a count of cleanup calls, observed without a policy",
    ),
    (
        "crate::bounded::decode::construction::in_place::optional",
        "Option::remaining",
        "a count of cleanup calls, observed without a policy",
    ),
    (
        "crate::bounded::decode::construction::in_place::optional",
        "cost",
        "the construction cost algebra, overflow None",
    ),
    (
        "crate::bounded::decode::construction::in_place::stable_option",
        "StableOption::remaining",
        "a count of cleanup calls, observed without a policy",
    ),
    (
        "crate::bounded::decode::construction::in_place::stable_option",
        "cost",
        "the construction cost algebra, overflow None",
    ),
    (
        "crate::bounded::decode::construction::in_place::tagged",
        "remaining",
        "a count of cleanup calls, observed without a policy",
    ),
    (
        PREPARATION,
        "Preparation::plan_len",
        "a plan's length, checked",
    ),
    (
        OWNED,
        "Planned::custody",
        "a re-check of a prefix the calling step records",
    ),
    (
        OWNED,
        "Planned::remaining",
        "a count of cleanup calls, observed without a policy",
    ),
    (
        OWNED,
        "Planned::detail",
        "observation without a policy: the one plan observation its task and an owned writer read",
    ),
    (
        DYNAMIC,
        "Dynamic::reclaim_remaining",
        "a count of cleanup calls",
    ),
    (
        DYNAMIC,
        "Preparation::compact_child",
        "the omitted gap bytes' checked subtraction, refused as PlanMismatch; the source and destination advance within the payload's end, compared through the seam, and move bytes through a bounds-checked slice",
    ),
    (
        DYNAMIC,
        "Preparation::dynamic_step",
        "a measured key's length, underflow refused as PlanMismatch, and the gaps' start, overflow refused: read only through bounds-checked slices and get, and through the ArenaLength bound before truncation",
    ),
    (
        DYNAMIC,
        "Preparation::sort_map",
        "the current and the previous key's index, each read only through a bounds-checked get",
    ),
    (
        "crate::bounded::encoding::permutation",
        "Permutation::step",
        "the payload's length past its base and the output offsets, checked and refused; cycle, probe and bitmap positions index the payload, the entries and the bitmap through bounds-checked slices, no pointer",
    ),
    (
        "crate::bounded::text_cursor::ordering",
        "Ordering::step",
        "a run's positions and its digits' counters, each at most the run's parts, which fit u32 or are refused as Overflow; they index the characters and the scratch through bounds-checked slices, no pointer",
    ),
    (
        "crate::bounded::encoding::maps::order",
        "Order::step",
        "the run width's checked doubling refused as Overflow; a run's bounds are clamped through the seam to the entries that remain, and merge positions index the entries and the scratch through bounds-checked slices, no pointer",
    ),
];

/// Every violation of the boundary rule in the crate at `census` under
/// `exemptions`: a governed site of a shipped module within an unsafe trust
/// boundary ([`Census::tainted`]) that is outside the seam and not
/// exempted, as `module: function:line: what`; any such site comparing a
/// bound's raw limit, even exempted; an exemption with no reason; and an
/// exemption whose module or function holds no such site (stale).
fn boundary_violations(census: &Census, exemptions: &[(&str, &str, &str)]) -> Vec<String> {
    let mut violations = Vec::new();
    let mut used = vec![false; exemptions.len()];
    for (index, module) in census.modules.iter().enumerate() {
        if !census.shipped(index) || !census.tainted(index) {
            continue;
        }
        for site in &module.boundary_sites {
            let exempt = exemptions
                .iter()
                .position(|&(path, function, _)| path == module.path && function == site.function);
            if site.raw {
                // An exemption covering the function has a site; it cannot
                // excuse a bypass of the seam.
                if let Some(at) = exempt {
                    used[at] = true;
                }
                violations.push(format!(
                    "{}: {}:{}: a raw limit compared ({})",
                    module.path, site.function, site.line, site.what
                ));
            } else if let Some(at) = exempt {
                used[at] = true;
            } else {
                violations.push(format!(
                    "{}: {}:{}: {}",
                    module.path, site.function, site.line, site.what
                ));
            }
        }
    }
    for (at, &(path, function, reason)) in exemptions.iter().enumerate() {
        if reason.is_empty() {
            violations.push(format!("{path}: {function}: an exemption without a reason"));
        }
        if !used[at] {
            violations.push(format!("{path}: {function}: a stale exemption, no site"));
        }
    }
    violations
}

/// In every shipped module within an unsafe trust boundary, each comparison
/// and bound call goes through the seam or lies in a function exempted by
/// name with its reason; no raw limit is compared; no exemption is stale
/// ([`boundary_violations`]). P2: pointer arithmetic depends on data only
/// through the boundary predicates the seam records, wherever that data is
/// written: the boundary is the privacy scope of the state the unsafe code
/// relies on, not the files holding the keyword.
#[test]
fn every_boundary_in_an_unsafe_trust_boundary_goes_through_the_seam() {
    let census = census(Path::new(env!("CARGO_MANIFEST_DIR")));
    assert!(census.tree.faults.is_empty(), "{:#?}", census.tree.faults);
    let violations = boundary_violations(&census, BOUNDARY_EXEMPTIONS);
    assert!(
        violations.is_empty(),
        "{violations:#?}\nwhy each flagged module is in a trust boundary:\n{:#?}",
        boundary_provenance(&census, &violations)
    );
}

/// Each module some of `violations` name, with every reason it lies in an
/// unsafe trust boundary ([`Census::taints`]): what the boundary rule's
/// failure traces each site back to.
fn boundary_provenance(census: &Census, violations: &[String]) -> BTreeMap<String, Vec<String>> {
    census
        .modules
        .iter()
        .enumerate()
        .filter(|(_, module)| {
            let prefix = format!("{}: ", module.path);
            violations
                .iter()
                .any(|violation| violation.starts_with(&prefix))
        })
        .map(|(index, module)| {
            let reasons = census
                .taints(index)
                .iter()
                .map(|taint| census.shown(taint))
                .collect();
            (module.path.clone(), reasons)
        })
        .collect()
}

/// The boundary rule's pass and fail scenarios: in a module holding
/// `unsafe`, an unwrapped comparison fails; a comparison over a raw limit
/// fails even exempted; a method sharing an exempted free function's name
/// fails, its exemption naming its owner (`S::owned`) passes; a governed
/// call inside a macro's arguments, a
/// comparison in a `matches!` guard, a macro whose arguments are not
/// expressions, and a governed call and a comparison in a `macro_rules!`
/// body fail, and so does one in a `const fn`, which runs at run time; an
/// exemption without a reason, one naming a function with no site and one
/// naming no module fail; a `boundary!` comparison, in code or in a
/// definition's body, a comparison in a constant or a `const` block, a clamp
/// on a bound and on a local bound, an exempted call and a test-only
/// comparison pass. Plain arithmetic, assigning or not, and a length tested
/// for equality, alone or within arithmetic, fail; an equality of a phase
/// passes. Beyond the modules holding `unsafe`: a sibling module in the
/// scope of a holder's `pub(super)` field is in its trust boundary, and its
/// unwrapped comparison fails; a module holding no `unsafe` and in no such
/// scope is out of scope. A holder's child compiled only under `cfg(kani)`,
/// a verification harness, is not shipped and is out of scope; one gated on
/// an ordinary feature is shipped, and its comparison fails.
#[test]
fn the_boundary_check_finds_every_unwrapped_site_and_nothing_else() {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("boundary_census_tree");
    if root.exists() {
        fs::remove_dir_all(&root).expect("the previous fixture tree is removable");
    }
    let src = root.join("src");
    fs::create_dir_all(&src).expect("the fixture tree is writable");
    fs::create_dir_all(src.join("grouped")).expect("the fixture tree is writable");
    fs::create_dir_all(src.join("engine")).expect("the fixture tree is writable");
    for (name, source) in [
        ("lib.rs", "mod engine;\nmod safe;\nmod grouped;\n"),
        (
            "engine.rs",
            "pub unsafe fn raw() {}\n\
             pub fn compared(a: usize, b: usize) -> bool { a < b }\n\
             pub fn exempted(a: usize) -> usize { a.min(4) }\n\
             pub fn wrapped(a: &mut A, b: usize) -> bool { boundary!(a, P, b, 4).is_lt() }\n\
             pub fn bypass(l: Bound<usize>, b: usize) -> bool { b < l.raw_limit() }\n\
             pub fn reasonless(a: usize) -> usize { a.max(1) }\n\
             pub fn clamped(a: &mut A, b: usize) -> usize {\n\
             \x20   let limit = Bound::new(P, 4);\n\
             \x20   Bound::new(P, 8).clamp(a, b) + limit.clamp(a, b)\n\
             }\n\
             #[cfg(test)]\n\
             fn probe(a: usize) -> bool { a > 1 }\n\
             pub fn macroed(a: usize) -> Option<usize> { cost!(a.checked_add(1)) }\n\
             pub fn guarded(a: Option<usize>) -> bool { matches!(a, Some(x) if x < 2) }\n\
             pub fn opaque() { places! { A: B } }\n\
             macro_rules! step { ($a:expr) => { if $a.saturating_sub(1) > 0 { boundary!(a, P, $a, 4) } } }\n\
             pub const LIMIT: usize = if 3 > 2 { 4usize.saturating_add(1) } else { 2 };\n\
             pub fn sized<T>() { const { assert!(core::mem::size_of::<T>() <= 8) } }\n\
             pub const fn runs(a: usize) -> usize { a.saturating_sub(1) }\n\
             pub struct S;\n\
             impl S { pub fn exempted(a: usize) -> usize { a.max(4) } }\n\
             impl S { pub fn owned(a: usize) -> usize { a.max(2) } }\n\
             pub fn whole(a: &[u8], b: usize) -> bool { a.len() == b }\n\
             pub fn spent(a: usize) -> usize { let mut a = a; a -= 1; a * 2 }\n\
             pub fn phase(a: Phase) -> bool { a == Phase::Done }\n\
             pub fn headed(a: &[u8], b: usize) -> bool { b == a.len() as usize + 1 }\n\
             #[cfg(kani)]\n\
             mod proofs;\n\
             #[cfg(feature = \"gated\")]\n\
             mod gated;\n",
        ),
        // A verification harness `cargo kani` alone compiles is not shipped;
        // a module gated on an ordinary feature is.
        (
            "engine/proofs.rs",
            "pub fn holds(a: usize) -> bool { a < 2 }\n",
        ),
        (
            "engine/gated.rs",
            "pub fn fits(a: usize) -> bool { a < 2 }\n",
        ),
        ("safe.rs", "pub fn ignored(a: usize) -> bool { a < 2 }\n"),
        // A holder whose field its parent's other children can write, a
        // sibling comparing what that state could hold, and the parent.
        ("grouped.rs", "mod core;\nmod window;\n"),
        (
            "grouped/core.rs",
            "pub unsafe fn raw() {}\npub(super) struct Pair { pub(super) len: usize }\n",
        ),
        (
            "grouped/window.rs",
            "pub fn fits(a: usize) -> bool { a < 4 }\n",
        ),
    ] {
        fs::write(src.join(name), source).expect("the fixture tree is writable");
    }
    let scanned = census(&root);
    assert!(scanned.tree.faults.is_empty(), "{:#?}", scanned.tree.faults);
    assert_eq!(
        boundary_violations(
            &scanned,
            &[
                ("crate::engine", "exempted", "a limit with no pointer"),
                (
                    "crate::engine",
                    "S::owned",
                    "a method exempted by its owner"
                ),
                (
                    "crate::engine",
                    "bypass",
                    "claimed, but a raw limit is compared"
                ),
                ("crate::engine", "reasonless", ""),
                ("crate::engine", "gone", "a function with no site"),
                ("crate::other", "anything", "a module that does not exist"),
            ],
        ),
        vec![
            "crate::engine: compared:2: <".to_string(),
            "crate::engine: bypass:5: a raw limit compared (<)".to_string(),
            "crate::engine: clamped:9: +".to_string(),
            "crate::engine: macroed:13: checked_add".to_string(),
            "crate::engine: guarded:14: <".to_string(),
            "crate::engine: opaque:15: places!: arguments not expressions".to_string(),
            "crate::engine: macro_rules! step:16: >".to_string(),
            "crate::engine: macro_rules! step:16: saturating_sub".to_string(),
            "crate::engine: runs:19: saturating_sub".to_string(),
            "crate::engine: S::exempted:21: max".to_string(),
            "crate::engine: whole:23: ==".to_string(),
            "crate::engine: spent:24: -=".to_string(),
            "crate::engine: spent:24: *".to_string(),
            "crate::engine: headed:26: ==".to_string(),
            "crate::engine: headed:26: +".to_string(),
            "crate::engine::gated: fits:1: <".to_string(),
            "crate::grouped::window: fits:1: <".to_string(),
            "crate::engine: reasonless: an exemption without a reason".to_string(),
            "crate::engine: gone: a stale exemption, no site".to_string(),
            "crate::other: anything: a stale exemption, no site".to_string(),
        ]
    );
}

/// The files that register tags in a store and read it.
const TAG_STORE_FILES: &[&str] = &["src/tags.rs", "src/tags_store.rs"];

/// Every function of the tag store's files under `root` ([`TAG_STORE_FILES`],
/// test items excluded) whose body names a panicking macro or method
/// ([`PANICKING`]), each `file: function`. A registration the store cannot
/// take is a typed refusal through the crate's one error taxonomy
/// (`Error::UnnamedTag`, `EmptyTagName`, `ConflictingTagName`,
/// `ConflictingTagValue`), never a panic through public API.
fn panicking_registration(root: &Path) -> Vec<String> {
    let mut violations = Vec::new();
    for shown in TAG_STORE_FILES {
        let source = fs::read_to_string(root.join(shown))
            .unwrap_or_else(|error| panic!("{shown}: cannot be read: {error}"));
        let syntax = match syn::parse_file(&source) {
            Ok(syntax) => syntax,
            Err(error) => {
                violations.push(format!("{shown}: does not parse: {error}"));
                continue;
            }
        };
        let mut fns: Vec<(&syn::Signature, &syn::Block)> = Vec::new();
        collect_fns(&syntax.items, &mut fns);
        for (signature, block) in fns {
            if PANICKING
                .iter()
                .any(|token| names(block.to_token_stream(), token))
            {
                violations.push(format!("{shown}: {}", signature.ident));
            }
        }
    }
    violations
}

/// No registration or lookup of a tag store panics ([`panicking_registration`]).
#[test]
fn no_tag_registration_panics() {
    assert_eq!(
        panicking_registration(Path::new(env!("CARGO_MANIFEST_DIR"))),
        Vec::<String>::new()
    );
}

/// The registration check's pass and fail scenarios: a refusal returned
/// passes; a name unwrapped, a conflict asserted and a conflict panicked on
/// fail, in a free function and in an impl; a test-only function that
/// unwraps does not count, nor does a panic named only in doc text.
#[test]
fn the_registration_check_finds_every_panicking_registration_and_nothing_else() {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("registration_census_tree");
    if root.exists() {
        fs::remove_dir_all(&root).expect("the previous fixture tree is removable");
    }
    fs::create_dir_all(root.join("src")).expect("the fixture tree is writable");
    fs::write(
        root.join("src/tags.rs"),
        "/// Never calls panic!.\n\
         pub fn register(store: &mut TagsStore) -> Result<()> { store.insert(tag())?; Ok(()) }\n\
         pub fn named(tag: &Tag) -> String { tag.name().unwrap() }\n\
         #[cfg(test)]\n\
         fn probe(tag: &Tag) -> String { tag.name().unwrap() }\n",
    )
    .expect("the fixture tree is writable");
    fs::write(
        root.join("src/tags_store.rs"),
        "impl TagsStore {\n\
         \x20   pub fn insert(&mut self, tag: Tag) { assert!(tag.name().is_some()); }\n\
         \x20   pub fn conflict(&self) { panic!(\"conflicting name\") }\n\
         \x20   pub fn refused(&self) -> Result<()> { Err(Error::UnnamedTag(0)) }\n\
         }\n",
    )
    .expect("the fixture tree is writable");
    assert_eq!(
        panicking_registration(&root),
        vec![
            "src/tags.rs: named".to_string(),
            "src/tags_store.rs: insert".to_string(),
            "src/tags_store.rs: conflict".to_string(),
        ]
    );
}

/// The static scan's pass and fail scenarios: a static at module level, one
/// inside a function, a `static mut`, a lazy static by its name and a
/// `thread_local!` are found; the `'static` lifetime, a static of a
/// test-only module and a test-only item of a shipped module are not.
#[test]
fn the_static_scan_finds_every_shipped_static_and_nothing_else() {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("static_census_tree");
    if root.exists() {
        fs::remove_dir_all(&root).expect("the previous fixture tree is removable");
    }
    let src = root.join("src");
    fs::create_dir_all(&src).expect("the fixture tree is writable");
    fs::write(
        src.join("lib.rs"),
        "pub static TABLE: [u8; 2] = [1, 2];\n\
         pub fn named(text: &'static str) -> &'static str {\n\
             static NEXT: u8 = 0;\n\
             let _ = NEXT;\n\
             text\n\
         }\n\
         static mut COUNT: u8 = 0;\n\
         std::thread_local! { static DEPTH: u8 = const { 0 }; }\n\
         loom::lazy_static! { static ref LAZY: u8 = 0; }\n\
         #[cfg(test)]\nmod checks { static PROBE: u8 = 0; }\n\
         #[cfg(test)]\nstatic FIXTURE: u8 = 0;\n",
    )
    .expect("the fixture tree is writable");
    let scanned = census(&root);
    assert!(scanned.tree.faults.is_empty(), "{:#?}", scanned.tree.faults);
    let found = |name: &str| ("crate".to_string(), name.to_string());
    assert_eq!(
        shipped_statics(&scanned),
        vec![
            found("TABLE"),
            found("NEXT"),
            found("COUNT"),
            found("thread_local!"),
            found("DEPTH"),
            found("LAZY"),
        ]
    );
}

/// The model checker's facade: the one shipped module that names the
/// standard library's atomics (`src/sync.rs`).
const FACADE: &str = "crate::sync";

/// Where shipped code names an atomic of the standard library outside
/// [`FACADE`], by module path and path named. `Arc` is not the facade's: a
/// permit holding loom's `Arc` (two of the standard library's) would exceed
/// `PERMIT_BYTES`, so no model substitutes it, and `CBOR` derives `Eq` over
/// its own, which loom's `Arc` does not implement.
fn sync_bypasses(census: &Census) -> Vec<(String, String)> {
    census
        .modules
        .iter()
        .enumerate()
        .filter(|&(index, module)| !census.test(index) && module.path != FACADE)
        .flat_map(|(_, module)| {
            module
                .sync_paths
                .iter()
                .filter(|(path, _)| path.split("::").nth(2) == Some("atomic"))
                .map(|(path, _)| (module.path.clone(), path.clone()))
        })
        .collect()
}

/// Every atomic the library holds is named through the facade, so a model
/// checker that substitutes the facade's atomics substitutes all of them: an
/// atomic named past it would stay a real one under loom, its orderings
/// unexplored.
#[test]
fn no_library_module_names_an_atomic_past_the_facade() {
    let census = census(Path::new(env!("CARGO_MANIFEST_DIR")));
    assert!(census.tree.faults.is_empty(), "{:#?}", census.tree.faults);
    assert_eq!(
        sync_bypasses(&census),
        Vec::<(String, String)>::new(),
        "name these through crate::sync, or the models do not check them"
    );
    let facade = census
        .modules
        .iter()
        .find(|module| module.path == FACADE)
        .expect("the census has the facade");
    assert!(
        facade
            .sync_paths
            .iter()
            .any(|(path, _)| path == "core::sync::atomic::AtomicPtr"),
        "the facade names core's atomics: {:?}",
        facade.sync_paths
    );
}

/// The facade check's pass and fail scenarios: an atomic in an expression
/// and in a nested `use` group are found; the facade's own atomics, an
/// `Arc` and a `Mutex` of the standard library, a path through the facade
/// and a test-only item are not.
#[test]
fn the_facade_check_finds_every_atomic_past_it_and_nothing_else() {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("sync_census_tree");
    if root.exists() {
        fs::remove_dir_all(&root).expect("the previous fixture tree is removable");
    }
    let src = root.join("src");
    fs::create_dir_all(&src).expect("the fixture tree is writable");
    for (name, source) in [
        (
            "lib.rs",
            "mod sync;\nmod bounded;\nmod symbolic;\n\
             pub fn fenced() { core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst) }\n",
        ),
        (
            "sync.rs",
            "pub(crate) use core::sync::atomic::{AtomicBool, Ordering};\n",
        ),
        (
            "bounded.rs",
            "use alloc::{sync::Arc, vec::Vec};\n\
             use std::sync::{atomic::AtomicU64, Mutex};\n\
             use crate::sync::AtomicBool;\n\
             #[cfg(test)]\n\
             fn probe() -> std::sync::atomic::AtomicUsize { todo!() }\n",
        ),
        ("symbolic.rs", "use std::sync::Arc;\n"),
    ] {
        fs::write(src.join(name), source).expect("the fixture tree is writable");
    }
    let scanned = census(&root);
    assert!(scanned.tree.faults.is_empty(), "{:#?}", scanned.tree.faults);
    let found = |module: &str, path: &str| (module.to_string(), path.to_string());
    assert_eq!(
        sync_bypasses(&scanned),
        vec![
            found("crate", "core::sync::atomic::fence"),
            found("crate", "core::sync::atomic::Ordering::SeqCst"),
            found("crate::bounded", "std::sync::atomic::AtomicU64"),
        ]
    );
}

/// Where shipped code names the standard library's `thread`, by module path
/// and path named: a thread's identity, its spawning, its locals.
fn thread_names(census: &Census) -> Vec<(String, String)> {
    census
        .modules
        .iter()
        .enumerate()
        .filter(|&(index, _)| !census.test(index))
        .flat_map(|(_, module)| {
            module
                .thread_paths
                .iter()
                .map(|(path, _)| (module.path.clone(), path.clone()))
        })
        .collect()
}

/// The state threads share, by file and type: the decode scope's queue,
/// links, flags and counter (`Reclaimer`), its reference count beside it
/// (`ScopeHead`), each queued record's link and published cells (`Header`),
/// and the storage counters every reservation and shared policy holds
/// (`Counters`, `policy.rs`; a `Limits` itself is one operation's, never
/// shared: `share` builds a fresh one over the same counters), with the
/// family's credit ledgers inside them (`Ledgers`), each total a `Count`,
/// and their live storage (`Storage`), which a governed group and
/// operation hold too; and a governed group's and operation's counters
/// (`Group`, `Operation`,
/// `governance.rs`), which every permit, cancellation and terminal policy of
/// them shares (an `OperationBudget` itself is one operation's). FF-13's
/// premise that no per-worker identity enters the protocol is checked over
/// exactly these.
const PROTOCOL: &[(&str, &str)] = &[
    (
        "src/bounded/decode/construction/reclamation.rs",
        "Reclaimer",
    ),
    ("src/bounded/decode/construction/reclamation.rs", "Header"),
    (
        "src/bounded/decode/construction/reclamation/owned.rs",
        "ScopeHead",
    ),
    ("src/bounded/policy.rs", "Counters"),
    ("src/bounded/policy.rs", "Ledgers"),
    ("src/bounded/policy.rs", "Count"),
    ("src/bounded/policy.rs", "Storage"),
    ("src/bounded/governance.rs", "Group"),
    ("src/bounded/governance.rs", "Operation"),
];

/// A record's dispatch, written once by its acquisition before the record is
/// published and only read after: fixed per record type, no shared state.
const DISPATCH: &[&str] = &["Advance", "Finish"];

/// The build's family types by their aliases (`src/sync.rs`): what a type
/// not generic over the family holds of it.
const FAMILY_ALIASES: &[&str] = &[
    "AtomicBool",
    "AtomicUsize",
    "AtomicPtr",
    "AtomicU64",
    "Plain",
];

/// Fields written only before their holder is shared, then only read, each
/// by type and field: the release observer, which `observe_releases` sets
/// through `Arc::get_mut`, refused once the counters are shared; the
/// recording family, installed by `Limits::recorded` before `Arc::new`; a
/// governed group's ceilings and its notification, fixed by `Governor::with`;
/// and an operation's group, the `Arc` it is made over by
/// `Governor::operation`.
const CONFIGURED: &[(&str, &str)] = &[
    ("Counters", "release_observer"),
    ("Counters", "recording"),
    ("Group", "ceilings"),
    ("Group", "changed"),
    ("Operation", "group"),
];

/// Arrays of the family's primitives, or of a protocol type, indexed by a
/// fixed enumeration, never by a worker, each by type and field: the
/// boundary valuations reached, one bitmask per `Predicate`
/// (`Predicate::COUNT` of them), which any thread only ORs into; and the
/// credit ledgers A, C and F, one `Count` per quantity (values, bytes),
/// which any thread advances by one wait-free addition (`Ledgers::record`,
/// `Count::add`). An array is otherwise refused: indexed by a worker, it
/// would carry the worker's identity into the protocol.
const ENUMERATED: &[(&str, &str)] = &[
    ("Counters", "reached"),
    ("Ledgers", "admitted"),
    ("Ledgers", "consumed"),
    ("Ledgers", "forfeited"),
];

/// Every field of the `protocol` types under `root` that is not protocol
/// state the atomics family carries, each `file: Type.field: type`, and
/// every protocol type that is gone. A field is the family's (its type's
/// first segment is the family parameter `S`, or one of the build's
/// [`FAMILY_ALIASES`]: a flag, a counter, a link, a total or a published
/// cell), another protocol type, a marker (`PhantomData`, `PhantomPinned`),
/// a record's [`DISPATCH`], or a field [`CONFIGURED`] before sharing. So the
/// state threads share is the family's primitives alone, which the models
/// substitute and the orderings the models explore govern; a plain field
/// shared between threads, or a worker's index or identity, would be none of
/// these.
fn protocol_state(root: &Path, protocol: &[(&str, &str)]) -> Vec<String> {
    let names: Vec<&str> = protocol.iter().map(|(_, name)| *name).collect();
    let mut violations = Vec::new();
    for (file, name) in protocol {
        let source = fs::read_to_string(root.join(file))
            .unwrap_or_else(|error| panic!("{file}: cannot be read: {error}"));
        let syntax = match syn::parse_file(&source) {
            Ok(syntax) => syntax,
            Err(error) => {
                violations.push(format!("{file}: does not parse: {error}"));
                continue;
            }
        };
        let found = syntax.items.iter().find_map(|item| match item {
            Item::Struct(definition) if definition.ident == name => Some(definition),
            _ => None,
        });
        let Some(definition) = found else {
            violations.push(format!("{file}: no protocol type {name}"));
            continue;
        };
        for (at, field) in definition.fields.iter().enumerate() {
            let field_name = field
                .ident
                .as_ref()
                .map_or_else(|| at.to_string(), ToString::to_string);
            let first = match &field.ty {
                syn::Type::Path(path) => path
                    .path
                    .segments
                    .first()
                    .map(|segment| segment.ident.to_string()),
                _ => None,
            };
            let configured = CONFIGURED.contains(&(*name, field_name.as_str()));
            // An enumerated array holds the family's primitives, or protocol
            // state, alone.
            let enumerated = ENUMERATED.contains(&(*name, field_name.as_str()))
                && matches!(&field.ty, syn::Type::Array(array)
                if matches!(&*array.elem, syn::Type::Path(element)
                    if element.path.segments.first().is_some_and(|segment| {
                        let segment = segment.ident.to_string();
                        FAMILY_ALIASES.contains(&segment.as_str())
                            || segment == "S"
                            || names.contains(&segment.as_str())
                    })));
            let allowed = configured
                || enumerated
                || first.as_deref().is_some_and(|first| {
                    first == "S"
                        || first == "PhantomData"
                        || first == "PhantomPinned"
                        || FAMILY_ALIASES.contains(&first)
                        || names.contains(&first)
                        || DISPATCH.contains(&first)
                });
            if !allowed {
                violations.push(format!(
                    "{file}: {name}.{field_name}: {}",
                    field.ty.to_token_stream()
                ));
            }
        }
    }
    violations
}

/// FF-13's premises that workers are interchangeable and no per-worker
/// identity enters the protocol, structurally: the protocol's state is its
/// atomics family's primitives alone ([`protocol_state`]). The sole thread
/// API is governance's scheduler yield, which reads no worker identity.
/// The dynamic half runs every assignment of a scope's
/// operations to threads (`reclamation/owned.rs`,
/// `which_thread_performs_an_operation_changes_nothing`).
#[test]
fn the_protocol_holds_no_worker_identity() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    assert_eq!(protocol_state(root, PROTOCOL), Vec::<String>::new());
    let census = census(root);
    assert!(census.tree.faults.is_empty(), "{:#?}", census.tree.faults);
    assert_eq!(
        thread_names(&census),
        vec![(
            "crate::bounded::governance".to_string(),
            "std::thread::yield_now".to_string(),
        )],
        "shipped code names a thread API beyond the identity-free scheduler yield"
    );
}

/// The premise checks' pass and fail scenarios: a family primitive, a
/// marker, a nested protocol type, a record's dispatch and the enumerated
/// arrays (the valuations reached, a ledger's quantities) pass; a plain
/// counter, a worker's index, an array by worker and a reference fail, and a
/// protocol type that
/// is gone is reported. A thread named in shipped code, through a path, a
/// `use` of the module and a group, is found; one in a test-only item and
/// another module's `thread` are not.
#[test]
fn the_premise_checks_find_identity_and_plain_state_and_nothing_else() {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("protocol_census_tree");
    if root.exists() {
        fs::remove_dir_all(&root).expect("the previous fixture tree is removable");
    }
    let src = root.join("src");
    fs::create_dir_all(&src).expect("the fixture tree is writable");
    fs::write(
        src.join("queue.rs"),
        "struct Reclaimer<A, S: Atomics> {\n\
             head: S::Link<Header<A, S>>,\n\
             stepping: S::Flag,\n\
             confined: PhantomData<*mut ()>,\n\
             steps: usize,\n\
             worker: [S::Counter; 4],\n\
         }\n\
         struct Header<A, S: Atomics> {\n\
             next: S::Link<Header<A, S>>,\n\
             advance: Advance<A>,\n\
             custody: S::Cell<Holder>,\n\
             owner: &'static Reclaimer<A, S>,\n\
             _pin: PhantomPinned,\n\
         }\n\
         struct ScopeHead<A, S: Atomics> {\n\
             owner: Reclaimer<A, S>,\n\
             references: S::Counter,\n\
         }\n\
         struct Counters {\n\
             live: AtomicU64,\n\
             release_observer: Option<fn(u64)>,\n\
             recording: Option<Recording>,\n\
             reached: [AtomicU64; 12],\n\
             credits: Ledgers,\n\
             thread: Option<std::thread::ThreadId>,\n\
         }\n\
         struct Ledgers {\n\
             admitted: [AtomicU64; 2],\n\
             violated: AtomicU64,\n\
             by_worker: [AtomicU64; 4],\n\
         }\n",
    )
    .expect("the fixture tree is writable");
    let fixture = [
        ("src/queue.rs", "Reclaimer"),
        ("src/queue.rs", "Header"),
        ("src/queue.rs", "ScopeHead"),
        ("src/queue.rs", "Counters"),
        ("src/queue.rs", "Ledgers"),
        ("src/queue.rs", "Scope"),
    ];
    assert_eq!(
        protocol_state(&root, &fixture),
        vec![
            "src/queue.rs: Reclaimer.steps: usize".to_string(),
            "src/queue.rs: Reclaimer.worker: [S :: Counter ; 4]".to_string(),
            "src/queue.rs: Header.owner: & 'static Reclaimer < A , S >".to_string(),
            "src/queue.rs: Counters.thread: Option < std :: thread :: ThreadId >".to_string(),
            "src/queue.rs: Ledgers.by_worker: [AtomicU64 ; 4]".to_string(),
            "src/queue.rs: no protocol type Scope".to_string(),
        ]
    );
    fs::write(
        src.join("lib.rs"),
        "mod queue;\n\
         mod other;\n\
         use std::thread;\n\
         pub fn who() -> std::thread::ThreadId { thread::current().id() }\n\
         pub use std::thread::{self as threads, yield_now};\n\
         #[cfg(test)]\n\
         fn probe() { std::thread::sleep(core::time::Duration::ZERO) }\n",
    )
    .expect("the fixture tree is writable");
    fs::write(
        src.join("other.rs"),
        "pub mod thread { pub fn current() {} }\npub fn f() { thread::current() }\n",
    )
    .expect("the fixture tree is writable");
    let scanned = census(&root);
    assert!(scanned.tree.faults.is_empty(), "{:#?}", scanned.tree.faults);
    let found = |path: &str| ("crate".to_string(), path.to_string());
    assert_eq!(
        thread_names(&scanned),
        vec![
            found("std::thread"),
            found("std::thread::ThreadId"),
            found("std::thread::self"),
            found("std::thread::yield_now"),
            (
                "crate::queue".to_string(),
                "std::thread::ThreadId".to_string()
            ),
        ]
    );
}

/// The cost algebra's items deleted with its panicking copy: costs compose
/// through `ResourceBound::checked_add` and `checked_mul` and the
/// `ConstructionCost::checked_*` methods alone.
const DELETED_COST_ITEMS: &[&str] = &["plus", "times", "sum", "product"];

/// The tokens through which a cost composition could panic instead of
/// refusing.
const PANICKING: &[&str] = &[
    "panic",
    "assert",
    "assert_eq",
    "assert_ne",
    "unwrap",
    "expect",
    "unreachable",
    "todo",
    "unimplemented",
];

/// Every function of the construction cost algebra under `root`
/// (`src/bounded/decode/construction/in_place.rs` and its modules, test
/// items excluded) that could panic on a cost instead of refusing it: a
/// `const fn` returning a cost (`ConstructionCost` or `ResourceBound`, bare
/// or in an `Option`) whose body names a panicking macro or method, and any
/// of the [`DELETED_COST_ITEMS`] defined again. A cost that does not fit in
/// `u64` is `None`: a compile error in a `COST` item (`const_cost!`), a
/// refusal at run time, never a panic.
fn panicking_costs(root: &Path) -> Vec<String> {
    let base = root.join("src/bounded/decode/construction");
    let mut files = BTreeSet::new();
    files.insert(base.join("in_place.rs"));
    source_tree::sources(&base.join("in_place"), &mut files);
    let mut violations = Vec::new();
    for file in files {
        let shown = file
            .strip_prefix(root)
            .unwrap_or(&file)
            .display()
            .to_string();
        let source = fs::read_to_string(&file)
            .unwrap_or_else(|error| panic!("{}: cannot be read: {error}", file.display()));
        let syntax = match syn::parse_file(&source) {
            Ok(syntax) => syntax,
            Err(error) => {
                violations.push(format!("{shown}: does not parse: {error}"));
                continue;
            }
        };
        let mut fns: Vec<(&syn::Signature, &syn::Block)> = Vec::new();
        collect_fns(&syntax.items, &mut fns);
        for (signature, block) in fns {
            let name = signature.ident.to_string();
            if DELETED_COST_ITEMS.contains(&name.as_str()) {
                violations.push(format!(
                    "{shown}: {name}: a deleted cost item, defined again"
                ));
            }
            let returns_cost = match &signature.output {
                syn::ReturnType::Type(_, ty) => {
                    let shown = ty.to_token_stream().to_string();
                    shown.contains("ConstructionCost") || shown.contains("ResourceBound")
                }
                syn::ReturnType::Default => false,
            };
            if signature.constness.is_some()
                && returns_cost
                && PANICKING
                    .iter()
                    .any(|token| names(block.to_token_stream(), token))
            {
                violations.push(format!("{shown}: {name}: a cost that can panic"));
            }
        }
    }
    violations
}

/// Every function of `items`, free or in an impl, inline modules descended
/// into, test-only items excluded.
fn collect_fns<'a>(items: &'a [Item], fns: &mut Vec<(&'a syn::Signature, &'a syn::Block)>) {
    for item in items {
        if source_tree::test_only(item_attrs(item)).unwrap_or(false) {
            continue;
        }
        match item {
            Item::Fn(function) => fns.push((&function.sig, &function.block)),
            Item::Impl(implementation) => {
                for member in &implementation.items {
                    if let ImplItem::Fn(function) = member
                        && !source_tree::test_only(&function.attrs).unwrap_or(false)
                    {
                        fns.push((&function.sig, &function.block));
                    }
                }
            }
            Item::Mod(module) => {
                if let Some((_, items)) = &module.content {
                    collect_fns(items, fns);
                }
            }
            _ => {}
        }
    }
}

/// No construction cost can panic: every composition is checked, its
/// overflow `None` ([`panicking_costs`]).
#[test]
fn no_construction_cost_panics_on_overflow() {
    assert_eq!(
        panicking_costs(Path::new(env!("CARGO_MANIFEST_DIR"))),
        Vec::<String>::new()
    );
}

/// The cost check's pass and fail scenarios: a checked composition passes;
/// a const cost that panics, one that unwraps, and the deleted `plus`
/// defined again fail; a test-only panicking cost and a non-const function
/// returning a cost do not count.
#[test]
fn the_cost_check_finds_every_panicking_cost_and_nothing_else() {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("cost_census_tree");
    if root.exists() {
        fs::remove_dir_all(&root).expect("the previous fixture tree is removable");
    }
    let base = root.join("src/bounded/decode/construction");
    fs::create_dir_all(base.join("in_place")).expect("the fixture tree is writable");
    fs::write(
        base.join("in_place.rs"),
        "pub const fn plus(a: ResourceBound, b: ResourceBound) -> ResourceBound { a }\n\
         pub const fn checked(a: ResourceBound) -> Option<ResourceBound> { a.checked_mul(2) }\n\
         pub const fn summed(a: u64) -> ResourceBound {\n\
         \x20   match a.checked_add(1) { Some(_) => todo(), None => panic!(\"overflow\") }\n\
         }\n\
         pub fn at_run_time(a: ResourceBound) -> ResourceBound { a.checked_mul(2).unwrap() }\n\
         #[cfg(test)]\n\
         const fn probe(a: ResourceBound) -> ResourceBound { a.checked_mul(2).unwrap() }\n",
    )
    .expect("the fixture tree is writable");
    fs::write(
        base.join("in_place/text.rs"),
        "impl Cost {\n\
         \x20   pub const fn wrapped(self) -> ConstructionCost { self.checked().expect(\"fits\") }\n\
         }\n",
    )
    .expect("the fixture tree is writable");
    // Files in path order, by component: the directory `in_place` before
    // the file `in_place.rs`.
    assert_eq!(
        panicking_costs(&root),
        vec![
            "src/bounded/decode/construction/in_place/text.rs: wrapped: a cost that can panic"
                .to_string(),
            "src/bounded/decode/construction/in_place.rs: plus: a deleted cost item, defined again"
                .to_string(),
            "src/bounded/decode/construction/in_place.rs: summed: a cost that can panic"
                .to_string(),
        ]
    );
}

/// Where `source`, one file's text, names `miri` in a `cfg`: in `cfg(..)`,
/// `cfg!(..)` or `cfg_attr(..)`, except `cfg_attr(miri, ignore)` exactly.
/// The reach map (`tests/reach-map.sh`) records the paths each test executes
/// natively and the campaign judges a mutant under Miri on the tests those
/// paths name, so a test must execute under Miri what it executes natively:
/// ignoring one under Miri drops it from Miri's own listing, and any other
/// `miri` predicate would make the map describe paths Miri does not run.
/// Witness sizes for Miri are chosen at run time (`DCBOR_WITNESS`), on the
/// same path in both.
fn miri_divergences(source: &str) -> Result<Vec<String>, String> {
    Ok(cfg_predicates(source)?
        .into_iter()
        .filter_map(|(name, predicate, _)| {
            let shown = predicate.to_string();
            (names(predicate, "miri")
                && !(name == "cfg_attr" && shown.replace(' ', "") == "miri,ignore"))
                .then(|| format!("{name}({shown})"))
        })
        .collect())
}

/// Where `source`, one file's text, names a model checker (`loom`,
/// `shuttle`) in a `cfg`: in `cfg(..)`, `cfg!(..)` or `cfg_attr(..)`, each
/// rendered with its line. A feature merely named `loom` is a string, not
/// the cfg, and is not found.
fn checker_cfgs(source: &str) -> Result<Vec<(String, usize)>, String> {
    Ok(cfg_predicates(source)?
        .into_iter()
        .filter_map(|(name, predicate, line)| {
            let shown = predicate.to_string();
            (names(predicate.clone(), "loom") || names(predicate, "shuttle"))
                .then(|| (format!("{name}({shown})"), line))
        })
        .collect())
}

/// Every `cfg` predicate in `source`: the form's name (`cfg`, `cfg!`,
/// `cfg_attr`), the predicate's tokens (a `cfg_attr`'s whole group, its
/// attributes after its predicate) and the line of the form, as `cfg(..)`,
/// `cfg!(..)` and `cfg_attr(..)` write them, in order.
fn cfg_predicates(source: &str) -> Result<Vec<(String, TokenStream, usize)>, String> {
    let tokens: TokenStream = source
        .parse()
        .map_err(|error| format!("does not lex: {error}"))?;
    let mut found = Vec::new();
    collect_cfg_predicates(tokens, &mut found);
    Ok(found)
}

fn collect_cfg_predicates(tokens: TokenStream, found: &mut Vec<(String, TokenStream, usize)>) {
    let trees: Vec<TokenTree> = tokens.into_iter().collect();
    for (at, tree) in trees.iter().enumerate() {
        match tree {
            TokenTree::Group(group) => collect_cfg_predicates(group.stream(), found),
            TokenTree::Ident(ident) if ident.to_string().starts_with("cfg") => {
                let name = ident.to_string();
                let predicate = match (trees.get(at + 1), trees.get(at + 2)) {
                    (Some(TokenTree::Group(group)), _) if name == "cfg" || name == "cfg_attr" => {
                        Some(group.stream())
                    }
                    (Some(TokenTree::Punct(bang)), Some(TokenTree::Group(group)))
                        if name == "cfg" && bang.as_char() == '!' =>
                    {
                        Some(group.stream())
                    }
                    _ => None,
                };
                if let Some(predicate) = predicate {
                    // The macro form named apart: its predicate is an
                    // expression, each value of which is a path.
                    let form = if matches!(trees.get(at + 1), Some(TokenTree::Punct(_))) {
                        "cfg!".to_string()
                    } else {
                        name
                    };
                    found.push((form, predicate, ident.span().start().line));
                }
            }
            TokenTree::Ident(_) | TokenTree::Punct(_) | TokenTree::Literal(_) => {}
        }
    }
}

/// The predicate of a `cfg_attr`'s group: its tokens before the first
/// top-level comma, the attributes after it dropped.
fn cfg_attr_predicate(group: TokenStream) -> TokenStream {
    group
        .into_iter()
        .take_while(|tree| !matches!(tree, TokenTree::Punct(punct) if punct.as_char() == ','))
        .collect()
}

/// Every `cfg` predicate of the crate's sources and its tests (the files
/// built in the crate's own feature domains; the derive crate has features
/// of its own), as census rows: its file relative to `root`, line, form and
/// whole expression. A file that does not lex is a fault.
fn cfg_rows(root: &Path) -> Result<Vec<dcbor_census::CensusCfg>, Vec<String>> {
    let mut files = BTreeSet::new();
    source_tree::sources(&root.join("src"), &mut files);
    source_tree::sources(&root.join("tests"), &mut files);
    let mut rows = Vec::new();
    let mut faults = Vec::new();
    for file in files {
        let shown = file
            .strip_prefix(root)
            .unwrap_or(&file)
            .display()
            .to_string();
        let source = fs::read_to_string(&file)
            .unwrap_or_else(|error| panic!("{}: cannot be read: {error}", file.display()));
        match cfg_predicates(&source) {
            Ok(found) => {
                for (name, predicate, line) in found {
                    let (form, predicate) = match name.as_str() {
                        "cfg" => (dcbor_census::CfgForm::Attribute, predicate),
                        "cfg!" => (dcbor_census::CfgForm::Macro, predicate),
                        _ => (dcbor_census::CfgForm::Attr, cfg_attr_predicate(predicate)),
                    };
                    rows.push(dcbor_census::CensusCfg {
                        file: shown.clone(),
                        line,
                        form,
                        predicate: predicate.to_string(),
                    });
                }
            }
            Err(error) => faults.push(format!("{shown}: {error}")),
        }
    }
    if faults.is_empty() {
        Ok(rows)
    } else {
        Err(faults)
    }
}

/// The cfg rows' pass and fail scenarios: an attribute, a macro and a
/// `cfg_attr` in the sources and the tests are each recorded with its whole
/// expression, the `cfg_attr` cut at its predicate; a predicate inside a
/// string literal is not one, and the derive crate is not read.
#[test]
fn the_cfg_rows_record_every_predicate_whole_and_nothing_else() {
    use dcbor_census::{CensusCfg, CfgForm};
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("cfg_census_tree");
    if root.exists() {
        fs::remove_dir_all(&root).expect("the previous fixture tree is removable");
    }
    for directory in ["src", "tests", "dcbor-derive/src"] {
        fs::create_dir_all(root.join(directory)).expect("the fixture tree is writable");
    }
    for (name, source) in [
        (
            "src/lib.rs",
            "#[cfg(all(test, feature = \"std\"))]\nmod checks {}\n\
             pub fn wide() -> bool { cfg!(feature = \"num-bigint\") }\n\
             pub const TEXT: &str = \"#[cfg(windows)]\";\n",
        ),
        (
            "tests/a.rs",
            "#[cfg_attr(miri, ignore)]\n#[test]\nfn slow() {}\n",
        ),
        (
            "dcbor-derive/src/lib.rs",
            "#[cfg(feature = \"derived\")]\nfn f() {}\n",
        ),
    ] {
        fs::write(root.join(name), source).expect("the fixture tree is writable");
    }
    let row = |file: &str, line, form, predicate: &str| CensusCfg {
        file: file.to_string(),
        line,
        form,
        predicate: predicate.to_string(),
    };
    assert_eq!(
        cfg_rows(&root),
        Ok(vec![
            row(
                "src/lib.rs",
                1,
                CfgForm::Attribute,
                "all (test , feature = \"std\")"
            ),
            row("src/lib.rs", 3, CfgForm::Macro, "feature = \"num-bigint\""),
            row("tests/a.rs", 1, CfgForm::Attr, "miri"),
        ])
    );
}

/// Every source file of the crate, its tests and the derive crate.
fn crate_sources(root: &Path) -> BTreeSet<PathBuf> {
    let mut files = BTreeSet::new();
    source_tree::sources(&root.join("src"), &mut files);
    source_tree::sources(&root.join("tests"), &mut files);
    source_tree::sources(&root.join("dcbor-derive").join("src"), &mut files);
    files
}

/// Whether `file` is the checker seam: `src/sync.rs` or a file of its
/// module tree, `src/sync/`.
fn in_checker_seam(root: &Path, file: &Path) -> bool {
    file == root.join("src").join("sync.rs") || file.starts_with(root.join("src").join("sync"))
}

/// The functions that enter a model checker's execution outside the seam,
/// each by its file, relative to the crate root, and its function, from the
/// one table of them (`dcbor_model_bounds::ENTRY_POINTS`), which the gate
/// runs from too: under a checker's cfg the library holds that checker's
/// atomics in every build (`src/sync.rs`), and they exist only inside a
/// model, so a test that runs under the cfg enters one. Which test enters a
/// model is a choice of the tests, never behaviour of the library.
fn model_entry_points() -> Vec<(&'static str, &'static str)> {
    dcbor_model_bounds::ENTRY_POINTS
        .iter()
        .map(|entry| (entry.file, entry.function))
        .collect()
}

/// Each function of `source`, a test file, by name and line span, its
/// attributes included, inline modules descended into.
fn function_spans(source: &str) -> Result<Vec<(String, usize, usize)>, String> {
    let file = syn::parse_file(source).map_err(|error| format!("does not parse: {error}"))?;
    let mut spans = Vec::new();
    collect_function_spans(&file.items, &mut spans);
    Ok(spans)
}

fn collect_function_spans(items: &[Item], spans: &mut Vec<(String, usize, usize)>) {
    for item in items {
        match item {
            Item::Fn(function) => {
                let span = function.span();
                spans.push((
                    function.sig.ident.to_string(),
                    span.start().line,
                    span.end().line,
                ));
            }
            Item::Mod(module) => {
                if let Some((_, items)) = &module.content {
                    collect_function_spans(items, spans);
                }
            }
            _ => {}
        }
    }
}

/// Every place the crate at `root` names a model checker in a `cfg` that is
/// not allowed there, and every declared entry point of `entry_points` that
/// names none: no violation when the checker cfg appears in the library
/// only at its seam (`src/sync.rs` and `src/sync/`), which substitutes the
/// atomics by type, so no accounting or protocol code branches on the
/// build; in the tests only inside a declared entry point; and in the
/// derive crate nowhere. A declared entry point that is gone or enters no
/// model is stale and reported too.
fn checker_sites(root: &Path, entry_points: &[(&str, &str)]) -> Vec<String> {
    let mut violations = Vec::new();
    let mut entered: BTreeSet<(String, String)> = BTreeSet::new();
    for file in crate_sources(root) {
        if in_checker_seam(root, &file) {
            continue;
        }
        let relative = file.strip_prefix(root).unwrap_or(&file).to_path_buf();
        let shown = relative.display().to_string();
        let source = fs::read_to_string(&file)
            .unwrap_or_else(|error| panic!("{}: cannot be read: {error}", file.display()));
        let found = match checker_cfgs(&source) {
            Ok(found) => found,
            Err(error) => {
                violations.push(format!("{shown}: {error}"));
                continue;
            }
        };
        if found.is_empty() {
            continue;
        }
        let declared: Vec<&str> = entry_points
            .iter()
            .filter(|(path, _)| relative.starts_with("tests") && Path::new(path) == relative)
            .map(|(_, name)| *name)
            .collect();
        let spans = if declared.is_empty() {
            Vec::new()
        } else {
            match function_spans(&source) {
                Ok(spans) => spans,
                Err(error) => {
                    violations.push(format!("{shown}: {error}"));
                    continue;
                }
            }
        };
        for (cfg, line) in found {
            let entry = spans.iter().find(|(name, start, end)| {
                declared.contains(&name.as_str()) && *start <= line && line <= *end
            });
            match entry {
                Some((name, ..)) => {
                    entered.insert((shown.clone(), name.clone()));
                }
                None => violations.push(format!("{shown}:{line}: {cfg}")),
            }
        }
    }
    for (path, name) in entry_points {
        if !entered.contains(&((*path).to_string(), (*name).to_string())) {
            violations.push(format!(
                "{path}: {name}: a declared model entry point that enters no model"
            ));
        }
    }
    violations
}

/// A model checker is named in a `cfg` only at the seam and at the declared
/// entry points, and every declared entry point enters a model
/// ([`checker_sites`]).
#[test]
fn checkers_are_named_only_at_the_seam_and_the_declared_entry_points() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let violations = checker_sites(root, &model_entry_points());
    assert!(violations.is_empty(), "{violations:#?}");
}

/// The checker scan's pass and fail scenarios: a checker named in an
/// attribute, nested in `all(..)`, in `cfg!` and in `cfg_attr` is found with
/// its line; a feature named `loom` (a string) and the identifier outside a
/// `cfg` are not. Over a tree: the seam's file and a declared entry point's
/// function pass; a library module, the derive crate and an undeclared test
/// function fail; a declared entry point that enters no model, and one that
/// does not exist, are stale.
#[test]
fn the_checker_check_finds_every_checker_cfg_and_nothing_else() {
    assert_eq!(
        checker_cfgs(
            "#[cfg(loom)] fn a() {}\n\
             #[cfg(all(test, shuttle))] mod b {}\n\
             fn c() -> bool { cfg!(loom) }\n\
             #[cfg_attr(shuttle, allow(unused))] fn d() {}\n\
             #[cfg(feature = \"loom\")] fn e() {}\n\
             fn f() { let loom = 1; let _ = loom; }\n"
        ),
        Ok(vec![
            ("cfg(loom)".to_string(), 1),
            ("cfg(all (test , shuttle))".to_string(), 2),
            ("cfg!(loom)".to_string(), 3),
            ("cfg_attr(shuttle , allow (unused))".to_string(), 4),
        ])
    );
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("checker_census_tree");
    if root.exists() {
        fs::remove_dir_all(&root).expect("the previous fixture tree is removable");
    }
    for directory in ["src", "tests", "dcbor-derive/src"] {
        fs::create_dir_all(root.join(directory)).expect("the fixture tree is writable");
    }
    for (name, source) in [
        ("src/lib.rs", "mod sync;\n#[cfg(loom)]\nfn branched() {}\n"),
        ("src/sync.rs", "#[cfg(loom)]\npub(crate) enum Loom {}\n"),
        (
            "tests/models.rs",
            "#[test]\n\
             fn entered() {\n\
             \x20   #[cfg(loom)]\n\
             \x20   loom_model();\n\
             }\n\
             fn undeclared() { if cfg!(shuttle) {} }\n\
             fn idle() {}\n",
        ),
        (
            "dcbor-derive/src/lib.rs",
            "#[cfg(shuttle)]\nfn derived() {}\n",
        ),
    ] {
        fs::write(root.join(name), source).expect("the fixture tree is writable");
    }
    assert_eq!(
        checker_sites(
            &root,
            &[
                ("tests/models.rs", "entered"),
                ("tests/models.rs", "idle"),
                ("tests/models.rs", "missing"),
            ],
        ),
        vec![
            "dcbor-derive/src/lib.rs:1: cfg(shuttle)".to_string(),
            "src/lib.rs:2: cfg(loom)".to_string(),
            "tests/models.rs:6: cfg!(shuttle)".to_string(),
            "tests/models.rs: idle: a declared model entry point that enters no model".to_string(),
            "tests/models.rs: missing: a declared model entry point that enters no model"
                .to_string(),
        ]
    );
    let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
    assert!(in_checker_seam(
        crate_root,
        &crate_root.join("src").join("sync.rs")
    ));
    assert!(in_checker_seam(
        crate_root,
        &crate_root.join("src").join("sync").join("models.rs")
    ));
    assert!(!in_checker_seam(
        crate_root,
        &crate_root.join("src").join("bounded").join("policy.rs")
    ));
}

/// What a file read by the window-custody rules holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WindowRole {
    /// The obligation and acquisition capabilities: `Retained`'s rules.
    Capabilities,
    /// The window custody: the window arena, the preparation that owns it,
    /// and every module of the preparation that names a part or reaches the
    /// arena. Its rules hold jointly over these files.
    Custody,
    /// Code that must not name a window part: the bucket traversal and the
    /// storage engine.
    Foreign,
}

/// The files the window-custody rules read, relative to the crate root, each
/// with its role.
const WINDOW_FILES: [(&str, WindowRole); 9] = [
    ("src/bounded.rs", WindowRole::Capabilities),
    ("src/bounded/encoding/window.rs", WindowRole::Custody),
    ("src/bounded/encoding/preparation.rs", WindowRole::Custody),
    (
        "src/bounded/encoding/preparation/cleanup.rs",
        WindowRole::Custody,
    ),
    (
        "src/bounded/encoding/preparation/dispatch.rs",
        WindowRole::Custody,
    ),
    (
        "src/bounded/encoding/preparation/fetch.rs",
        WindowRole::Custody,
    ),
    ("src/bounded/encoding/bounds/terms.rs", WindowRole::Custody),
    ("src/bounded/encoding/buckets.rs", WindowRole::Foreign),
    ("src/bounded/decode/storage.rs", WindowRole::Foreign),
];

/// The names of the removed parallel acquisition arena and its position.
const WINDOW_ARENA_REMOVED: [&str; 2] = ["window_acquisitions", "window_acquisition_storage"];

/// The removed methods by which an obligation published acquisition ends.
const RETAINED_END_METHODS: [&str; 3] = ["ends", "absorbing", "end_settled"];

/// What would move a window part other than as a whole typed element:
/// partial initialization, suppressed destruction, raw copies, byte views.
const WINDOW_RAW_MOVES: [&str; 5] = [
    "MaybeUninit",
    "ManuallyDrop",
    "copy_nonoverlapping",
    "transmute",
    "from_raw_parts",
];

/// The slice accessors by which a window part would be indexed.
const WINDOW_SLICE_ACCESSORS: [&str; 11] = [
    "as_slice",
    "as_mut_slice",
    "get",
    "get_mut",
    "split_at_mut",
    "first",
    "first_mut",
    "last",
    "last_mut",
    "iter",
    "iter_mut",
];

/// The one function that indexes a cursor's window parts.
const WINDOW_PAIR: &str = "window_pair";

/// The shipped items of `items`, inline modules flattened, test-only items
/// and modules excluded.
fn shipped_items(items: &[Item]) -> Vec<&Item> {
    let mut shipped = Vec::new();
    for item in items {
        if source_tree::test_only(item_attrs(item)).unwrap_or(false) {
            continue;
        }
        if let Item::Mod(module) = item
            && let Some((_, inner)) = &module.content
        {
            shipped.extend(shipped_items(inner));
        } else {
            shipped.push(item);
        }
    }
    shipped
}

/// The last path segment of a type, `None` for a type that is no path.
fn type_last_ident(ty: &syn::Type) -> Option<String> {
    match ty {
        syn::Type::Path(path) => path
            .path
            .segments
            .last()
            .map(|segment| segment.ident.to_string()),
        _ => None,
    }
}

/// An item as the window rules name it.
fn window_item_name(item: &Item) -> String {
    match item {
        Item::Fn(function) => function.sig.ident.to_string(),
        Item::Struct(structure) => structure.ident.to_string(),
        Item::Enum(enumeration) => enumeration.ident.to_string(),
        Item::Const(constant) => constant.ident.to_string(),
        Item::Static(constant) => constant.ident.to_string(),
        Item::Trait(definition) => definition.ident.to_string(),
        Item::Type(alias) => alias.ident.to_string(),
        Item::Impl(implementation) => {
            type_last_ident(&implementation.self_ty).unwrap_or_else(|| "<impl>".to_string())
        }
        _ => "<item>".to_string(),
    }
}

/// The shipped struct `name` of `items`.
fn shipped_struct<'a>(items: &[&'a Item], name: &str) -> Option<&'a syn::ItemStruct> {
    items.iter().find_map(|item| match item {
        Item::Struct(structure) if structure.ident == name => Some(structure),
        _ => None,
    })
}

/// Whether `expr` is the window arena: a binding or field named `windows`,
/// through references and parentheses.
fn windows_receiver(expr: &syn::Expr) -> bool {
    match expr {
        syn::Expr::Path(path) => path.path.is_ident("windows"),
        syn::Expr::Field(field) => {
            matches!(&field.member, syn::Member::Named(name) if name == "windows")
        }
        syn::Expr::Reference(reference) => windows_receiver(&reference.expr),
        syn::Expr::Paren(paren) => windows_receiver(&paren.expr),
        _ => false,
    }
}

/// The window arena's accesses in one function's body that bypass the one
/// pair accessor: a slice accessor or an index on the arena, except the
/// arena's slice passed directly to [`WINDOW_PAIR`]; and every `unsafe`
/// block that reaches the arena or names its element.
struct WindowSites<'a> {
    function: &'a str,
    sites: Vec<String>,
}

impl<'ast> Visit<'ast> for WindowSites<'_> {
    fn visit_expr_unsafe(&mut self, node: &'ast syn::ExprUnsafe) {
        let tokens = node.block.to_token_stream();
        if names(tokens.clone(), "WindowPart") || names(tokens, "windows") {
            self.sites.push(format!(
                "{}:{}: an unsafe block reaches the window arena",
                self.function,
                node.span().start().line
            ));
        }
        syn::visit::visit_expr_unsafe(self, node);
    }

    fn visit_expr_call(&mut self, node: &'ast syn::ExprCall) {
        if let syn::Expr::Path(callee) = &*node.func
            && callee
                .path
                .segments
                .last()
                .is_some_and(|segment| segment.ident == WINDOW_PAIR)
        {
            for argument in &node.args {
                match argument {
                    syn::Expr::MethodCall(call)
                        if windows_receiver(&call.receiver)
                            && (call.method == "as_slice" || call.method == "as_mut_slice") => {}
                    other => self.visit_expr(other),
                }
            }
            return;
        }
        syn::visit::visit_expr_call(self, node);
    }

    fn visit_expr_method_call(&mut self, node: &'ast syn::ExprMethodCall) {
        let method = node.method.to_string();
        if windows_receiver(&node.receiver) && WINDOW_SLICE_ACCESSORS.contains(&method.as_str()) {
            self.sites.push(format!(
                "{}:{}: indexes the window arena by `{method}` outside {WINDOW_PAIR}",
                self.function,
                node.method.span().start().line
            ));
        }
        syn::visit::visit_expr_method_call(self, node);
    }

    fn visit_expr_index(&mut self, node: &'ast syn::ExprIndex) {
        if windows_receiver(&node.expr) {
            self.sites.push(format!(
                "{}:{}: indexes the window arena by `[]` outside {WINDOW_PAIR}",
                self.function,
                node.span().start().line
            ));
        }
        syn::visit::visit_expr_index(self, node);
    }
}

/// Every violation of the window-custody structure in the crate at `root`
/// ([`WINDOW_FILES`], test-only items excluded), sorted, as `file: what`:
///
/// - the preparation holds exactly one window arena (one `Preparation`
///   field whose type names `WindowPart`), defined in exactly one custody
///   file, and no shipped item names the removed parallel acquisition arena
///   ([`WINDOW_ARENA_REMOVED`]);
/// - `Retained` holds no acquisition and has no acquisition-end authority:
///   no field naming `Acquisition`, none of [`RETAINED_END_METHODS`], no
///   method naming `end` or `Acquisition`;
/// - a window part moves only as a whole typed element: no shipped function
///   of the custody naming `WindowPart` names a raw move
///   ([`WINDOW_RAW_MOVES`]), no `unsafe` block reaches the window arena, and
///   no foreign file names `WindowPart`;
/// - one pair-indexing implementation across the custody: [`WINDOW_PAIR`] is
///   the one function naming `WindowPart` that splits a slice, and no other
///   function indexes the window arena ([`WindowSites`]).
fn window_custody_violations(root: &Path) -> Vec<String> {
    let mut violations = Vec::new();
    let mut parsed = Vec::new();
    for (shown, role) in WINDOW_FILES {
        let source = match fs::read_to_string(root.join(shown)) {
            Ok(source) => source,
            Err(error) => {
                violations.push(format!("{shown}: cannot be read: {error}"));
                continue;
            }
        };
        match syn::parse_file(&source) {
            Ok(syntax) => parsed.push((shown, role, syntax)),
            Err(error) => violations.push(format!("{shown}: does not parse: {error}")),
        }
    }
    let mut custody = CustodyFacts::default();
    for (shown, role, syntax) in &parsed {
        let items = shipped_items(&syntax.items);
        for item in &items {
            for name in WINDOW_ARENA_REMOVED {
                if names(item.to_token_stream(), name) {
                    violations.push(format!(
                        "{shown}: {}: names the removed arena's `{name}`",
                        window_item_name(item)
                    ));
                }
            }
        }
        match role {
            WindowRole::Capabilities => retained_violations(shown, &items, &mut violations),
            WindowRole::Custody => {
                custody_violations(shown, &syntax.items, &items, &mut custody, &mut violations);
            }
            WindowRole::Foreign => {
                for item in &items {
                    if names(item.to_token_stream(), "WindowPart") {
                        violations.push(format!(
                            "{shown}: {}: names WindowPart",
                            window_item_name(item)
                        ));
                    }
                }
            }
        }
    }
    if custody.preparations.len() != 1 {
        violations.push(format!(
            "window custody: Preparation defined in {:?}, not one file",
            custody.preparations
        ));
    }
    let splitting: Vec<&str> = custody
        .splitting
        .iter()
        .map(|(_, name)| name.as_str())
        .collect();
    if splitting != [WINDOW_PAIR] {
        let shown: Vec<String> = custody
            .splitting
            .iter()
            .map(|(file, name)| format!("{file}: {name}"))
            .collect();
        violations.push(format!(
            "window custody: window pair indexing in {shown:?}, not {WINDOW_PAIR} alone"
        ));
    }
    violations.sort();
    violations
}

/// What the custody files hold jointly: the files defining `Preparation`,
/// and every function naming `WindowPart` that splits a slice, by file.
#[derive(Default)]
struct CustodyFacts {
    preparations: Vec<String>,
    splitting: Vec<(String, String)>,
}

/// The `Retained` rules of [`window_custody_violations`].
fn retained_violations(shown: &str, items: &[&Item], violations: &mut Vec<String>) {
    match shipped_struct(items, "Retained") {
        Some(structure) => {
            for field in &structure.fields {
                let name = field
                    .ident
                    .as_ref()
                    .map_or_else(|| "<unnamed>".to_string(), ToString::to_string);
                if names(field.ty.to_token_stream(), "Acquisition")
                    || field.ident.as_ref().is_some_and(|name| name == "ends")
                {
                    violations.push(format!(
                        "{shown}: Retained: holds an acquisition in `{name}`"
                    ));
                } else if RETAINED_END_METHODS.contains(&name.as_str()) {
                    violations.push(format!(
                        "{shown}: Retained: holds acquisition-end state in `{name}`"
                    ));
                }
            }
        }
        None => violations.push(format!("{shown}: Retained: not found")),
    }
    for item in items {
        let Item::Impl(implementation) = item else {
            continue;
        };
        if type_last_ident(&implementation.self_ty).as_deref() != Some("Retained") {
            continue;
        }
        for member in &implementation.items {
            let ImplItem::Fn(function) = member else {
                continue;
            };
            if source_tree::test_only(&function.attrs).unwrap_or(false) {
                continue;
            }
            let name = function.sig.ident.to_string();
            if RETAINED_END_METHODS.contains(&name.as_str()) {
                violations.push(format!(
                    "{shown}: Retained::{name}: an acquisition-end method"
                ));
            } else if names(function.block.to_token_stream(), "end")
                || names(function.block.to_token_stream(), "Acquisition")
            {
                violations.push(format!("{shown}: Retained::{name}: ends an acquisition"));
            }
        }
    }
}

/// The custody rules of [`window_custody_violations`] over one custody file,
/// `shown`; what holds jointly over the custody is gathered into `custody`.
fn custody_violations(
    shown: &str,
    all: &[Item],
    items: &[&Item],
    custody: &mut CustodyFacts,
    violations: &mut Vec<String>,
) {
    if let Some(structure) = shipped_struct(items, "Preparation") {
        custody.preparations.push(shown.to_string());
        let arenas: Vec<_> = structure
            .fields
            .iter()
            .filter(|field| names(field.ty.to_token_stream(), "WindowPart"))
            .collect();
        if arenas.len() != 1 {
            violations.push(format!(
                "{shown}: Preparation: {} window arenas, not one",
                arenas.len()
            ));
        } else if arenas[0]
            .ident
            .as_ref()
            .is_none_or(|name| name != "windows")
            || arenas[0].ty.to_token_stream().to_string() != "Storage < WindowPart < O > , P , O >"
        {
            violations.push(format!(
                "{shown}: Preparation must own exactly windows: Storage<WindowPart<O>, P, O>"
            ));
        }
    }
    let mut fns = Vec::new();
    collect_fns(all, &mut fns);
    for (signature, block) in fns {
        let name = signature.ident.to_string();
        let tokens = quote::quote!(#signature #block);
        let part = names(tokens.clone(), "WindowPart");
        if part {
            if let Some(raw) = WINDOW_RAW_MOVES
                .iter()
                .find(|raw| names(tokens.clone(), raw))
            {
                violations.push(format!("{shown}: {name}: moves a window part by `{raw}`"));
            }
            if names(block.to_token_stream(), "split_at_mut") {
                custody.splitting.push((shown.to_string(), name.clone()));
            }
        }
        if name == WINDOW_PAIR {
            continue;
        }
        let mut sites = WindowSites {
            function: &name,
            sites: Vec::new(),
        };
        sites.visit_block(block);
        violations.extend(
            sites
                .sites
                .into_iter()
                .map(|site| format!("{shown}: {site}")),
        );
    }
}

/// The window custody's structure holds in this crate
/// ([`window_custody_violations`]).
#[test]
fn window_custody_has_one_arena_one_pair_accessor_and_no_retained_end() {
    assert_eq!(
        window_custody_violations(Path::new(env!("CARGO_MANIFEST_DIR"))),
        Vec::<String>::new()
    );
}

/// The window rules' pass and fail scenarios: a second window arena, the
/// removed arena's name, an acquisition in `Retained`, a removed end method
/// and an end call in its impl, a `WindowPart` in the bucket traversal and
/// in the storage engine, a second slice-splitting pair accessor in another
/// custody file, a `Preparation` defined in two custody files, arena
/// indexing outside the accessor and an unsafe block reaching the arena,
/// and a `MaybeUninit` part all fail; the arena's slice passed to the
/// accessor, a plain obligation method, an empty custody file and test-only
/// items pass.
#[test]
fn the_window_check_finds_every_structural_violation_and_nothing_else() {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("window_census_tree");
    if root.exists() {
        fs::remove_dir_all(&root).expect("the previous fixture tree is removable");
    }
    for directory in [
        "src/bounded/encoding/preparation",
        "src/bounded/encoding/bounds",
        "src/bounded/decode",
    ] {
        fs::create_dir_all(root.join(directory)).expect("the fixture tree is writable");
    }
    for (name, source) in [
        (
            "src/bounded.rs",
            "pub struct Retained<O> { origin: O, acquisition: Option<Acquisition<O>> }\n\
             impl<O> Retained<O> {\n\
             \x20   pub fn absorbing(self) {}\n\
             \x20   pub fn settle(self) { self.origin.end(1, 2, 3) }\n\
             \x20   pub fn spend(self) { self.origin.settle() }\n\
             }\n\
             #[cfg(test)]\n\
             mod checks { impl super::Retained<()> { fn end_settled(self) {} } }\n",
        ),
        (
            "src/bounded/encoding/window.rs",
            "enum WindowPart<O> { Acquisition(Option<O>), Credit(Option<O>) }\n\
             fn window_pair<O>(parts: &mut [WindowPart<O>], cursor: usize) { let (a, b) = parts.split_at_mut(cursor); }\n",
        ),
        (
            "src/bounded/encoding/preparation.rs",
            "pub struct Preparation<O> { windows: Storage<WindowPart<O>>, window_acquisitions: Storage<Option<O>>, spare: Storage<WindowPart<O>> }\n\
             fn other_pair<O>(parts: &mut [WindowPart<O>]) { parts.split_at_mut(1); }\n\
             fn advance<O>(windows: &mut Spare<WindowPart<O>>) {\n\
             \x20   window_pair(windows.as_mut_slice(), 0);\n\
             \x20   let first = windows.as_slice()[0];\n\
             \x20   let last = windows.last_mut();\n\
             \x20   unsafe { core::ptr::read(&windows) };\n\
             }\n\
             fn moved<O>(part: WindowPart<O>) -> core::mem::MaybeUninit<WindowPart<O>> { core::mem::MaybeUninit::new(part) }\n\
             #[cfg(test)]\n\
             mod tests { fn probe(windows: &mut [u8]) { windows[0] = 1; } }\n",
        ),
        (
            "src/bounded/encoding/preparation/cleanup.rs",
            "pub struct Preparation<O> { windows: Storage<WindowPart<O>, P, O> }\n",
        ),
        ("src/bounded/encoding/preparation/dispatch.rs", ""),
        ("src/bounded/encoding/preparation/fetch.rs", ""),
        ("src/bounded/encoding/bounds/terms.rs", ""),
        (
            "src/bounded/encoding/buckets.rs",
            "pub struct BucketCursor<'c, O> { part: &'c mut WindowPart<O> }\n",
        ),
        (
            "src/bounded/decode/storage.rs",
            "pub fn push_pair<T>(values: [T; 2]) {}\n\
             fn relocate_part(part: &WindowPart<()>) {}\n\
             #[cfg(test)]\n\
             mod t { fn f(_: WindowPart<()>) {} }\n",
        ),
    ] {
        fs::write(root.join(name), source).expect("the fixture tree is writable");
    }
    let mut expected = vec![
        "src/bounded.rs: Retained: holds an acquisition in `acquisition`".to_string(),
        "src/bounded.rs: Retained::absorbing: an acquisition-end method".to_string(),
        "src/bounded.rs: Retained::settle: ends an acquisition".to_string(),
        "src/bounded/encoding/preparation.rs: Preparation: names the removed arena's \
         `window_acquisitions`"
            .to_string(),
        "src/bounded/encoding/preparation.rs: Preparation: 2 window arenas, not one".to_string(),
        "src/bounded/encoding/preparation.rs: advance:5: indexes the window arena by `as_slice` \
         outside window_pair"
            .to_string(),
        "src/bounded/encoding/preparation.rs: advance:6: indexes the window arena by `last_mut` \
         outside window_pair"
            .to_string(),
        "src/bounded/encoding/preparation.rs: advance:7: an unsafe block reaches the window arena"
            .to_string(),
        "src/bounded/encoding/preparation.rs: moved: moves a window part by `MaybeUninit`"
            .to_string(),
        "window custody: Preparation defined in [\"src/bounded/encoding/preparation.rs\", \
         \"src/bounded/encoding/preparation/cleanup.rs\"], not one file"
            .to_string(),
        "window custody: window pair indexing in [\"src/bounded/encoding/window.rs: window_pair\", \
         \"src/bounded/encoding/preparation.rs: other_pair\"], not window_pair alone"
            .to_string(),
        "src/bounded/encoding/buckets.rs: BucketCursor: names WindowPart".to_string(),
        "src/bounded/decode/storage.rs: relocate_part: names WindowPart".to_string(),
    ];
    expected.sort();
    assert_eq!(window_custody_violations(&root), expected);
}

/// Whether `tokens` contain the identifier `name`.
fn names(tokens: TokenStream, name: &str) -> bool {
    tokens.into_iter().any(|tree| match tree {
        TokenTree::Group(group) => names(group.stream(), name),
        TokenTree::Ident(ident) => ident == name,
        TokenTree::Punct(_) | TokenTree::Literal(_) => false,
    })
}

/// No code of this crate, nor of its tests, executes differently under Miri
/// except by being ignored there.
#[test]
fn no_code_diverges_under_miri() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let files = crate_sources(root);
    let mut violations = Vec::new();
    for file in &files {
        let source = fs::read_to_string(file)
            .unwrap_or_else(|error| panic!("{}: cannot be read: {error}", file.display()));
        match miri_divergences(&source) {
            Ok(found) => violations.extend(
                found
                    .into_iter()
                    .map(|cfg| format!("{}: {cfg}", file.display())),
            ),
            Err(error) => violations.push(format!("{}: {error}", file.display())),
        }
    }
    assert!(violations.is_empty(), "{violations:#?}");
}

/// The divergence check's pass and fail scenarios: ignoring under Miri
/// passes; every other `miri` predicate, in an attribute, a `cfg_attr` or
/// `cfg!`, fails; `miri` outside a `cfg` and a `!=` pass.
#[test]
fn only_ignoring_under_miri_is_not_a_divergence() {
    assert_eq!(
        miri_divergences(
            "#[test]\n#[cfg_attr(miri, ignore)]\nfn slow() {}\n\
             fn named() { let miri = 1; let _ = miri != 2; }\n"
        ),
        Ok(Vec::new())
    );
    assert_eq!(
        miri_divergences(
            "#[cfg(miri)] fn a() {}\n\
             #[cfg(not(miri))] fn b() {}\n\
             #[cfg_attr(miri, allow(unused))] fn c() {}\n\
             fn d() -> usize { if cfg!(miri) { 3 } else { 3000 } }\n"
        ),
        Ok(vec![
            "cfg(miri)".to_string(),
            "cfg(not (miri))".to_string(),
            "cfg_attr(miri , allow (unused))".to_string(),
            "cfg!(miri)".to_string(),
        ])
    );
}

/// The trust boundary follows the state a holder exposes: a `pub(super)`
/// field and a `pub(in path)` enum of a module holding `unsafe` taint every
/// module of the scope they name, its parent and its siblings, each taint
/// traced to its declaration; a `pub` field, a test-only `pub(crate)` field,
/// a field of no visibility and a `pub(crate)` enum of no variants, which
/// has no value to construct, taint nothing beyond the holder, so the crate
/// root and the module outside the scope are clean; and a visibility naming
/// no module of the crate is a fault.
#[test]
fn the_trust_boundary_follows_restricted_exposures_and_nothing_else() {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("exposure_census_tree");
    if root.exists() {
        fs::remove_dir_all(&root).expect("the previous fixture tree is removable");
    }
    let src = root.join("src");
    fs::create_dir_all(src.join("engine")).expect("the fixture tree is writable");
    for (name, source) in [
        ("lib.rs", "mod engine;\nmod outside;\n"),
        ("engine.rs", "mod core;\nmod window;\nmod cursor;\n"),
        (
            "engine/core.rs",
            "pub fn read(p: *const u8) -> u8 { unsafe { *p } }\n\
             pub(super) struct Pair { pub(super) len: usize, hidden: usize }\n\
             pub struct Public { pub value: usize }\n\
             #[cfg(test)]\n\
             pub(crate) struct Probe { pub(crate) value: usize }\n\
             pub(crate) enum Family {}\n",
        ),
        ("engine/window.rs", "pub fn pair() -> usize { 1 }\n"),
        (
            "engine/cursor.rs",
            "pub fn read(p: *const u8) -> u8 { unsafe { *p } }\n\
             pub(in crate::engine) enum Entry { Slot(usize) }\n",
        ),
        ("outside.rs", "pub fn apart() -> usize { 2 }\n"),
    ] {
        fs::write(src.join(name), source).expect("the fixture tree is writable");
    }
    let scanned = census(&root);
    assert!(scanned.tree.faults.is_empty(), "{:#?}", scanned.tree.faults);
    let tainted: Vec<(String, bool)> = scanned
        .modules
        .iter()
        .enumerate()
        .map(|(index, module)| (module.path.clone(), scanned.tainted(index)))
        .collect();
    assert_eq!(
        tainted,
        vec![
            ("crate".to_string(), false),
            ("crate::engine".to_string(), true),
            ("crate::engine::core".to_string(), true),
            ("crate::engine::window".to_string(), true),
            ("crate::engine::cursor".to_string(), true),
            ("crate::outside".to_string(), false),
        ]
    );
    let exposed = |path: &str| {
        scanned
            .modules
            .iter()
            .find(|module| module.path == path)
            .map(|module| module.exposures.clone())
            .unwrap_or_else(|| panic!("the census has no module {path}"))
    };
    assert_eq!(
        exposed("crate::engine::core"),
        vec![("crate::engine".to_string(), 2)]
    );
    assert_eq!(
        exposed("crate::engine::cursor"),
        vec![("crate::engine".to_string(), 2)]
    );
    // A sibling of the holders is in their boundary for exactly the two
    // declarations that expose state to its scope, each traced to its line.
    let window = scanned
        .modules
        .iter()
        .position(|module| module.path == "crate::engine::window")
        .expect("the census has the window module");
    assert_eq!(
        scanned
            .taints(window)
            .iter()
            .map(|taint| scanned.shown(taint))
            .collect::<Vec<_>>(),
        vec![
            "src/engine/core.rs:2: crate::engine::core exposes its state to `crate::engine`"
                .to_string(),
            "src/engine/cursor.rs:2: crate::engine::cursor exposes its state to `crate::engine`"
                .to_string(),
        ]
    );
    // A visibility naming no module of the crate.
    fs::write(
        src.join("outside.rs"),
        "pub fn apart() -> usize { 2 }\npub struct Lost { pub(in other::path) value: usize }\n",
    )
    .expect("the fixture tree is writable");
    assert_eq!(
        census(&root).tree.faults,
        vec![
            "src/outside.rs: crate::outside: `pub(in other :: path)` names no module of the crate"
                .to_string()
        ]
    );
}

/// The census's pass and fail scenarios over a module tree: a module with an
/// `unsafe` block, an inline module beneath it (tainted), a module holding
/// only `unsafe` in doc text (clean), a module invoking a macro whose
/// definition holds `unsafe` (holding it), a module with only `!=` (clean),
/// and a declared module with no file (a fault).
#[test]
fn the_census_finds_unsafe_by_tokens_and_macros_and_nothing_else() {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("unsafe_census_tree");
    if root.exists() {
        fs::remove_dir_all(&root).expect("the previous fixture tree is removable");
    }
    let src = root.join("src");
    fs::create_dir_all(&src).expect("the fixture tree is writable");
    for (name, source) in [
        (
            "lib.rs",
            "mod raw;\nmod docs;\nmod invoking;\nmod comparing;\nmod missing;\n\
             macro_rules! poke { ($p:expr) => { unsafe { *$p = 0 } }; }\n",
        ),
        (
            "raw.rs",
            "pub fn zero(p: *mut u8) { unsafe { *p = 0 } }\n\
             mod inner {\n    pub fn safe() -> usize { 1 }\n}\n",
        ),
        (
            "docs.rs",
            "/// Calls nothing unsafe.\npub fn safe() -> usize { 1 }\n",
        ),
        ("invoking.rs", "pub fn zero(p: *mut u8) { poke!(p) }\n"),
        (
            "comparing.rs",
            "pub fn differ(a: u8, b: u8) -> bool { a != b }\n",
        ),
    ] {
        fs::write(src.join(name), source).expect("the fixture tree is writable");
    }
    let rooted = census(&root);
    let candidates = [src.join("missing.rs"), src.join("missing").join("mod.rs")];
    assert_eq!(
        rooted.tree.faults,
        vec![format!(
            "src/lib.rs: crate::missing: `mod missing` resolves to none of {candidates:?}"
        )]
    );
    let summary: Vec<(String, usize, usize, bool, bool)> = rooted
        .modules
        .iter()
        .enumerate()
        .map(|(index, module)| {
            (
                module.path.clone(),
                module.start,
                module.end,
                rooted.holds_unsafe(index),
                rooted.tainted(index),
            )
        })
        .collect();
    assert_eq!(
        summary,
        vec![
            ("crate".to_string(), 1, 6, true, true),
            ("crate::raw".to_string(), 1, 4, true, true),
            ("crate::raw::inner".to_string(), 2, 4, false, true),
            ("crate::docs".to_string(), 1, 2, false, true),
            ("crate::invoking".to_string(), 1, 1, true, true),
            ("crate::comparing".to_string(), 1, 1, false, true),
        ],
        "the crate root holds the macro definition, so every module is tainted beneath it"
    );
    // The same tree without the macro at the root: only the modules whose own
    // code holds unsafe, and their descendants, are tainted.
    fs::write(
        src.join("lib.rs"),
        "mod raw;\nmod docs;\nmod invoking;\nmod comparing;\n\
         mod macros { macro_rules! poke { ($p:expr) => { unsafe { *$p = 0 } }; } }\n",
    )
    .expect("the fixture tree is writable");
    let nested = census(&root);
    assert!(nested.tree.faults.is_empty(), "{:#?}", nested.tree.faults);
    let tainted: Vec<(String, bool, bool)> = nested
        .modules
        .iter()
        .enumerate()
        .map(|(index, module)| {
            (
                module.path.clone(),
                nested.holds_unsafe(index),
                nested.tainted(index),
            )
        })
        .collect();
    assert_eq!(
        tainted,
        vec![
            ("crate".to_string(), false, false),
            ("crate::raw".to_string(), true, true),
            ("crate::raw::inner".to_string(), false, true),
            ("crate::docs".to_string(), false, false),
            ("crate::invoking".to_string(), true, true),
            ("crate::comparing".to_string(), false, false),
            ("crate::macros".to_string(), true, true),
        ]
    );
    // Test code: a module compiled only under `cfg(test)`, alone or in an
    // `all(..)`, is test code with every descendant; `any(test, ..)` and
    // `not(test)` compile outside tests too and are not.
    fs::write(
        src.join("lib.rs"),
        "mod raw;\nmod docs;\nmod invoking;\nmod comparing;\n\
         mod macros { macro_rules! poke { ($p:expr) => { unsafe { *$p = 0 } }; } }\n\
         #[cfg(test)]\nmod checks { mod deeper { pub fn probe() {} } }\n\
         #[cfg(all(test, feature = \"std\"))]\nmod gated { pub fn probe() {} }\n\
         #[cfg(any(test, feature = \"std\"))]\nmod either { pub fn probe() {} }\n\
         #[cfg(not(test))]\nmod shipped { pub fn probe() {} }\n\
         mod items {\n\
             pub fn shipped() {}\n\
             #[cfg(test)]\n\
             pub fn probe() {}\n\
             pub struct Kept;\n\
             impl Kept {\n\
                 pub fn kept(&self) {}\n\
                 #[cfg(test)]\n\
                 fn checked(&self) {}\n\
             }\n\
         }\n",
    )
    .expect("the fixture tree is writable");
    let testing = census(&root);
    assert!(testing.tree.faults.is_empty(), "{:#?}", testing.tree.faults);
    let test: Vec<(String, bool)> = testing
        .modules
        .iter()
        .enumerate()
        .map(|(index, module)| (module.path.clone(), testing.test(index)))
        .collect();
    assert_eq!(
        test,
        vec![
            ("crate".to_string(), false),
            ("crate::raw".to_string(), false),
            ("crate::raw::inner".to_string(), false),
            ("crate::docs".to_string(), false),
            ("crate::invoking".to_string(), false),
            ("crate::comparing".to_string(), false),
            ("crate::macros".to_string(), false),
            ("crate::checks".to_string(), true),
            ("crate::checks::deeper".to_string(), true),
            ("crate::gated".to_string(), true),
            ("crate::either".to_string(), false),
            ("crate::shipped".to_string(), false),
            ("crate::items".to_string(), false),
        ]
    );
    // A shipped module's test-only items, its own and its impl's, each by
    // its whole span, attribute included: lines 16-17 and 21-22.
    let items = testing
        .modules
        .iter()
        .find(|module| module.path == "crate::items")
        .expect("the census has crate::items");
    assert_eq!(items.test_items, vec![(16, 17), (21, 22)]);
    assert!(
        testing
            .modules
            .iter()
            .filter(|module| module.path != "crate::items")
            .all(|module| module.test_items.is_empty()),
        "no other module holds a test-only item"
    );
}
