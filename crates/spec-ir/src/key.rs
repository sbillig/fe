//! The keys the serialized IR names its types and functions by: readable
//! renderings of what the compiler identifies a type or an instance by,
//! independent of the order a serialization reaches them in.
//!
//! An item is named by its path from its ingot (`core`, `std`, or the
//! ingot's name, [`ingot_name`]; two ingots of one name in one serialization
//! are refused). A type is rendered as Fe writes it, with every item by its
//! path, every capability (`view`, `ref`, `mut`) shown and every constant
//! argument evaluated, a default among them ([`Keys::canonical`]): one type
//! has one key however a body writes it. An instance is the function
//! or constant it is an instance of, by the type its impl is for and the trait
//! it implements at the instance's types, with its own type arguments, its
//! receiver unless it is `self`, the body mode of a `mut?` function, the
//! providers its effects are bound to, and the spaces of the places its
//! parameters name.
//!
//! A key names what an entry is, not where its source is: a recv arm is the
//! arm for the msg variant it handles (`C::recv<M::V>`, `C::recv<_>` for the
//! arm that takes any other call) and a contract field is named, so adding
//! an arm or a field renames no other key. A closure has no name: it is
//! numbered among the closures of the body it is written in.
//!
//! An entry is the contract's when anything its key names is defined in the
//! contract's ingot: an item, the scope of a method or a body, or a constant.
//! The environment an instance was resolved in (`ImplEnv`) and the proofs
//! its caller supplied are not part of it: a closed instance means the same
//! wherever it is resolved, and the serializer checks that each instance
//! under one key serializes the same.

use common::ingot::{Ingot, IngotKind};
use hir::{
    analysis::{
        HirAnalysisDb,
        semantic::{SemConstId, SemConstScalar, SemConstValue, SemanticInstanceKey},
        ty::{
            AddressSpace, ProviderKind, RootProviderScope, RootProviderSiteKind,
            binder::Binder,
            const_ty::{ConstCanonEnv, ConstCanonMode, ConstTyData, canonicalize_ty_for_mode},
            trait_resolution::PredicateListId,
            ty_check::{BodyOwner, EffectParamSite, recv_arm_resolution},
            ty_def::{BorrowKind, ClosureDef, PrimTy, TyBase, TyData, TyId},
            ty_lower::{CompleteSubst, ParamSchemaId},
        },
    },
    hir_def::{
        CallableDef, Contract, Expr, GenericParamOwner, HirIngot, ItemKind, Partial, TopLevelMod,
        params::FuncParamMode, scope_graph::ScopeId,
    },
    semantic::{ProviderBinding, ProviderSource},
};
use mir::runtime::stable_key::module_path_components_for_scope;
use rustc_hash::FxHashMap;

use crate::{Unsupported, assoc_const_name, ir::space};

/// Renders keys for a serialization of a contract of `ingot`, and records
/// whether a key names an item of `ingot`: such an entry is the contract's,
/// any other the library's.
pub(crate) struct Keys<'db> {
    db: &'db dyn HirAnalysisDb,
    ingot: Ingot<'db>,
    local: bool,
    /// The ingot each name names so far.
    ingots: FxHashMap<String, Ingot<'db>>,
    /// Why the key being rendered is refused.
    refused: Option<String>,
}

impl<'db> Keys<'db> {
    pub(crate) fn new(db: &'db dyn HirAnalysisDb, ingot: Ingot<'db>) -> Self {
        Self {
            db,
            ingot,
            local: false,
            ingots: FxHashMap::default(),
            refused: None,
        }
    }

    /// The type `ty` is, however it is written: with every constant argument evaluated, an
    /// omitted default among them. A body has a type as its source wrote it, `Tagged<1>` with
    /// the default of the second parameter unevaluated beside `Tagged<1, 2>`, and the compiler
    /// compares types in this form. A closed type is the same in every scope, so the scope
    /// is the contract's ingot.
    pub(crate) fn canonical(&self, ty: TyId<'db>) -> TyId<'db> {
        let db = self.db;
        let env = ConstCanonEnv::new(
            self.ingot.root_mod(db).scope(),
            PredicateListId::empty_list(db),
            None,
        );
        canonicalize_ty_for_mode(db, ty, env, ConstCanonMode::Identity)
    }

    /// The key of `ty`, and whether it names something defined in the contract's ingot.
    pub(crate) fn ty_key(&mut self, ty: TyId<'db>) -> Result<(String, bool), Unsupported> {
        self.local = false;
        let key = self.ty(ty);
        self.finish(key)
    }

    /// The key of the instance `key`, and whether it names something defined in the
    /// contract's ingot.
    pub(crate) fn func_key(
        &mut self,
        key: SemanticInstanceKey<'db>,
    ) -> Result<(String, bool), Unsupported> {
        self.local = false;
        let rendered = self.instance(key);
        self.finish(rendered)
    }

    fn finish(&mut self, key: String) -> Result<(String, bool), Unsupported> {
        match self.refused.take() {
            Some(reason) => Err(Unsupported(format!("no key for `{key}`: {reason}"))),
            None => Ok((key, self.local)),
        }
    }

    /// The name of `ingot` in keys, recording that `ingot` has it: two ingots under one name
    /// would give their items one key.
    fn ingot(&mut self, ingot: Ingot<'db>, top_mod: TopLevelMod<'db>) -> String {
        let db = self.db;
        self.local |= ingot == self.ingot;
        let name = ingot_name(db, ingot, top_mod);
        let named = *self.ingots.entry(name.clone()).or_insert(ingot);
        if named != ingot {
            self.refused = Some(format!(
                "two ingots are named `{name}`: {} and {}",
                named.base(db),
                ingot.base(db)
            ));
        }
        name
    }

    /// The path of `scope`, a body or an item, from its ingot.
    fn scope(&mut self, scope: ScopeId<'db>) -> String {
        let db = self.db;
        let top_mod = scope.top_mod(db);
        let root = self.ingot(top_mod.ingot(db), top_mod);
        let path = scope.pretty_path(db).unwrap_or_default();
        match path.split_once("::") {
            Some((_, rest)) => format!("{root}::{rest}"),
            None => root,
        }
    }

    /// The path of `item` from its ingot.
    fn item(&mut self, item: ItemKind<'db>) -> String {
        let db = self.db;
        let top_mod = item.top_mod(db);
        let root = self.ingot(top_mod.ingot(db), top_mod);
        let modules = module_path_components_for_scope(db, item.scope());
        let name = item.name(db).map_or_else(
            || item.kind_name().replace(' ', "_"),
            |name| name.data(db).to_string(),
        );
        let mut path = vec![root];
        path.extend(modules.into_iter().skip(1));
        path.push(name);
        path.join("::")
    }

    /// `ty` in its canonical form, rendered. A type the compiler compiles can have none: a
    /// default whose evaluation faults, in a type whose layout never asks for it.
    fn ty(&mut self, ty: TyId<'db>) -> String {
        let db = self.db;
        let canonical = self.canonical(ty);
        let key = self.rendered(canonical);
        if canonical.has_invalid(db) {
            self.refused = Some(format!(
                "the compiler cannot evaluate `{}`: {}",
                ty.pretty_print(db),
                canonical.pretty_print(db)
            ));
        }
        key
    }

    /// The canonical type `ty` as Fe writes it.
    fn rendered(&mut self, ty: TyId<'db>) -> String {
        let db = self.db;
        match ty.data(db) {
            TyData::TyApp(..) => {
                let (base, args) = ty.decompose_ty_app(db);
                let args: Vec<_> = args.iter().map(|arg| self.rendered(*arg)).collect();
                match base.data(db) {
                    TyData::TyBase(TyBase::Prim(PrimTy::Tuple(1))) => format!("({},)", args[0]),
                    TyData::TyBase(TyBase::Prim(PrimTy::Tuple(_))) => {
                        format!("({})", args.join(", "))
                    }
                    TyData::TyBase(TyBase::Prim(PrimTy::Array)) => match args.as_slice() {
                        [elem, len] => format!("[{elem}; {len}]"),
                        _ => format!("[{}]", args.join(", ")),
                    },
                    TyData::TyBase(TyBase::Prim(
                        prim @ (PrimTy::View | PrimTy::BorrowRef | PrimTy::BorrowMut),
                    )) => {
                        let kind = match prim {
                            PrimTy::View => "view",
                            PrimTy::BorrowRef => "ref",
                            _ => "mut",
                        };
                        format!("{kind} {}", args.join(", "))
                    }
                    TyData::TyBase(TyBase::Prim(PrimTy::Ptr(AddressSpace::Memory))) => {
                        format!("*{}", args.join(", "))
                    }
                    _ => format!("{}<{}>", self.rendered(base), args.join(", ")),
                }
            }
            TyData::TyBase(base) => match base {
                TyBase::Prim(_) => ty.pretty_print(db).to_string(),
                TyBase::Shape(_) => ty.pretty_print(db).to_string(),
                TyBase::Adt(adt) => self.item(adt.adt_ref(db).as_item()),
                TyBase::Contract(contract) => self.item((*contract).into()),
                TyBase::Func(callable) => match callable {
                    CallableDef::Func(func) => format!("fn {}", self.item((*func).into())),
                    CallableDef::VariantCtor(variant) => format!(
                        "fn {}::{}",
                        self.item(variant.enum_.into()),
                        variant.name(db).unwrap_or("variant")
                    ),
                    CallableDef::StructCtor(item) => format!("fn {}", self.item((*item).into())),
                },
                TyBase::Closure(closure) => {
                    self.closure(closure.def(db)) + &self.args(closure.parent_args(db))
                }
            },
            // A value as Fe writes it. A canonical type a closed instance names holds no other
            // constant, and no part that is not a type, unless the compiler cannot evaluate
            // one: a default whose evaluation faults, in a type whose layout never asks for
            // it. One is refused by what it is.
            TyData::ConstTy(constant) => {
                let printed = constant.pretty_print_concrete(db);
                self.ty(constant.ty(db));
                let kind = match constant.data(db) {
                    ConstTyData::Value(value) => return self.value(value.value()),
                    ConstTyData::Computation { .. } => "computation",
                    ConstTyData::UnEvaluated { .. } => "unevaluated constant",
                    ConstTyData::TyVar(..) => "variable",
                    ConstTyData::TyParam(..) => "parameter",
                    ConstTyData::Description(_) => "description",
                    ConstTyData::Invalid(_) => "invalid constant",
                    ConstTyData::Abstract(..) => "abstract expression",
                };
                self.refused = Some(format!("a constant `{printed}` that is a {kind}"));
                format!("{{{kind} {printed}}}")
            }
            TyData::Never => "!".to_string(),
            TyData::TyParam(_)
            | TyData::AssocTy(_)
            | TyData::QualifiedTy(_)
            | TyData::TyVar(_)
            | TyData::Invalid(_) => {
                let printed = ty.pretty_print(db);
                let kind = match ty.data(db) {
                    TyData::Invalid(_) => "invalid",
                    _ => "not closed",
                };
                self.refused = Some(format!("a type `{printed}` that is {kind}"));
                format!("{{{printed}}}")
            }
        }
    }

    /// The constant `value` as Fe writes it, with the type of a struct or an enum by its key.
    fn value(&mut self, value: SemConstId<'db>) -> String {
        let db = self.db;
        let mut list = |values: &[SemConstId<'db>]| {
            let values: Vec<_> = values.iter().map(|value| self.value(*value)).collect();
            values.join(", ")
        };
        match value.value(db) {
            SemConstValue::Unit => "()".to_string(),
            SemConstValue::Scalar { value, .. } => match value {
                SemConstScalar::Bool(value) => value.to_string(),
                SemConstScalar::Int { value } => value.to_string(),
                SemConstScalar::Bytes(bytes) => {
                    let hex: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
                    format!("0x{hex}")
                }
            },
            SemConstValue::Tuple { elems, .. } => match &**elems {
                [_] => format!("({},)", list(elems)),
                elems => format!("({})", list(elems)),
            },
            SemConstValue::Array { elems, .. } => format!("[{}]", list(elems)),
            SemConstValue::Struct { ty, fields } => {
                let fields = list(fields);
                format!("{}({fields})", self.ty(*ty))
            }
            SemConstValue::Enum {
                ty,
                variant,
                fields,
            } => {
                let fields = match list(fields) {
                    fields if fields.is_empty() => fields,
                    fields => format!("({fields})"),
                };
                let name = ty
                    .as_enum(db)
                    .and_then(|def| def.variants(db).nth(variant.0 as usize))
                    .and_then(|variant| variant.name(db));
                let name = name.map_or("variant", |name| name.data(db));
                format!("{}::{name}{fields}", self.ty(*ty))
            }
            SemConstValue::Description(term) => {
                let printed = term.pretty_print_concrete(db);
                self.refused = Some(format!("a constant `{printed}` that has no value"));
                format!("{{description {printed}}}")
            }
        }
    }

    /// The closure `def` by its place among the closures of the body it is written in, in the
    /// order of their expressions: an expression's own number changes with any edit before it.
    fn closure(&mut self, def: ClosureDef<'db>) -> String {
        let db = self.db;
        let owner = match BodyOwner::closure_parent(db, def) {
            Some(owner) => self.owner_path(owner),
            None => self.scope(def.body.scope()),
        };
        let earlier = def.body.exprs(db).iter().filter(|(expr, data)| {
            *expr < def.expr && matches!(data, Partial::Present(Expr::Closure { .. }))
        });
        format!("{{closure {} in {owner}}}", earlier.count())
    }

    /// The recv arm `arm_idx` of block `recv_idx` of `contract` by the msg variant it handles,
    /// which no other arm of the contract does, or as the arm that takes any other call.
    fn recv_arm(&mut self, contract: Contract<'db>, recv_idx: u32, arm_idx: u32) -> String {
        let db = self.db;
        let arm = contract.recv_arm(db, recv_idx as usize, arm_idx as usize);
        let handled = match recv_arm_resolution(db, contract, recv_idx, arm_idx).variant {
            Some(variant) => self.ty(variant.ty),
            None if arm.is_some_and(|arm| arm.is_fallback(db)) => "_".to_string(),
            None => {
                self.refused = Some(format!(
                    "arm {arm_idx} of recv block {recv_idx} handles no msg variant"
                ));
                "?".to_string()
            }
        };
        format!("{}::recv<{handled}>", self.item(contract.into()))
    }

    /// `<args>`, or nothing if there are none.
    fn args(&mut self, args: &[TyId<'db>]) -> String {
        if args.is_empty() {
            return String::new();
        }
        let args: Vec<_> = args.iter().map(|arg| self.ty(*arg)).collect();
        format!("<{}>", args.join(", "))
    }

    /// The body `owner` names, without the types of an instance of it.
    fn owner_path(&mut self, owner: BodyOwner<'db>) -> String {
        match owner {
            BodyOwner::Func(func, mode) => {
                format!("{}{}", self.item(func.into()), mode_suffix(mode))
            }
            BodyOwner::Const(constant) => self.item(constant.into()),
            BodyOwner::ContractInit { contract } => format!("{}::init", self.item(contract.into())),
            BodyOwner::ContractRecvArm {
                contract,
                recv_idx,
                arm_idx,
            } => self.recv_arm(contract, recv_idx, arm_idx),
            BodyOwner::AnonConstBody { body, .. } => {
                format!("const block in {}", self.scope(body.scope()))
            }
            BodyOwner::Closure { ty, receiver, .. } => {
                self.closure_body(TyId::closure(self.db, ty), receiver)
            }
        }
    }

    fn closure_body(&mut self, closure: TyId<'db>, receiver: FuncParamMode) -> String {
        format!("{}::call{}", self.ty(closure), receiver_suffix(receiver))
    }

    fn instance(&mut self, key: SemanticInstanceKey<'db>) -> String {
        let db = self.db;
        let owner = key.owner(db);
        let args = key.subst(db).generic_args(db);
        // The item the instance's types are for, its scope and its name.
        let (generic, scope, name, mode) = match owner {
            BodyOwner::Func(func, mode) => {
                let name = func.name(db).to_opt().map(|name| name.data(db).to_string());
                (
                    Some(GenericParamOwner::Func(func)),
                    func.scope(),
                    name,
                    mode,
                )
            }
            BodyOwner::AnonConstBody { body, expected } => {
                let parent = body.scope().parent_item(db);
                let generic = match parent {
                    Some(ItemKind::Impl(item)) => Some(GenericParamOwner::Impl(item)),
                    Some(ItemKind::ImplTrait(item)) => Some(GenericParamOwner::ImplTrait(item)),
                    _ => None,
                };
                let name = match parent {
                    Some(ItemKind::Trait(item)) => item
                        .assoc_consts(db)
                        .find(|constant| constant.default_body(db) == Some(body))
                        .and_then(|constant| constant.name(db))
                        .map(|name| name.data(db).to_string()),
                    _ => assoc_const_name(db, body).map(str::to_string),
                };
                match name {
                    Some(name) => (generic, body.scope(), Some(name), None),
                    // A body reaches a constant body through a constant reference, which names
                    // a `const` item or an associated constant (`resolve_semantic_const_ref`),
                    // so a body that is neither has no name to key it by.
                    None => {
                        let path = self.scope(body.scope());
                        let expected = self.ty(expected);
                        self.refused = Some(format!(
                            "a constant body of type `{expected}` in `{path}` that is no named \
                             constant"
                        ));
                        return format!("const block in {path}");
                    }
                }
            }
            BodyOwner::Closure { ty, receiver, .. } => {
                return self.closure_body(TyId::closure(db, ty), receiver)
                    + &self.specialization(key);
            }
            owner => return self.owner_path(owner) + &self.args(args) + &self.specialization(key),
        };
        let name = name.unwrap_or_else(|| "?".to_string());
        // A method defined in the contract's ingot is the contract's, whatever it is for.
        self.local |= scope.ingot(db) == self.ingot;
        // The type an impl is for and the trait it implements, at the
        // instance's types, and the number of those the impl takes.
        let mut instantiate = |ty: TyId<'db>, parent: GenericParamOwner<'db>| {
            let owner = generic.unwrap_or(parent);
            let subst = CompleteSubst::for_owner(db, owner, args.to_vec()).ok();
            let ty = subst
                .and_then(|subst| Binder::bind(owner, ty).instantiate_subst(db, &subst).ok())
                .unwrap_or(ty);
            self.ty(ty)
        };
        let (path, taken) = match scope.parent_item(db) {
            Some(ItemKind::Impl(item)) => {
                let parent = GenericParamOwner::Impl(item);
                let ty = instantiate(item.ty(db), parent);
                let taken = ParamSchemaId::full(db, parent).keys(db).len();
                (format!("{ty}::{name}"), taken)
            }
            Some(ItemKind::ImplTrait(item)) => {
                let parent = GenericParamOwner::ImplTrait(item);
                let ty = instantiate(item.ty(db), parent);
                let trait_args: Vec<_> = item
                    .trait_inst(db)
                    .map(|inst| {
                        inst.trait_ref(db)
                            .args(db)
                            .iter()
                            .skip(1)
                            .copied()
                            .collect()
                    })
                    .unwrap_or_default();
                let trait_args: Vec<_> = trait_args
                    .into_iter()
                    .map(|arg| instantiate(arg, parent))
                    .collect();
                let trait_path = match item.trait_def(db) {
                    Some(def) => self.item(def.into()),
                    None => "?".to_string(),
                };
                let trait_args = match trait_args.as_slice() {
                    [] => String::new(),
                    args => format!("<{}>", args.join(", ")),
                };
                let taken = ParamSchemaId::full(db, parent).keys(db).len();
                (format!("<{ty} as {trait_path}{trait_args}>::{name}"), taken)
            }
            Some(ItemKind::Trait(item)) => (format!("{}::{name}", self.item(item.into())), 0),
            _ => match owner {
                BodyOwner::Func(func, _) => (self.item(func.into()), 0),
                _ => (format!("{}::{name}", self.scope(scope)), 0),
            },
        };
        let own = self.args(args.get(taken..).unwrap_or_default());
        // An impl can implement a `mut?` method by one function per mode, both of its name:
        // the `mut` body is the method at `mut`.
        let mode = match owner {
            BodyOwner::Func(func, None) if func.is_mut_body(db) => Some(BorrowKind::Mut),
            _ => mode,
        };
        format!(
            "{path}{own}{}{}",
            mode_suffix(mode),
            self.specialization(key)
        )
    }

    /// What `key` is specialized on beyond its types: the providers its
    /// effects are bound to, and the spaces of the places its parameters
    /// name, if any.
    fn specialization(&mut self, key: SemanticInstanceKey<'db>) -> String {
        let db = self.db;
        let effects = key.effect_providers(db);
        let mut out = String::new();
        if !effects.providers(db).is_empty() {
            let providers: Vec<_> = effects
                .providers(db)
                .iter()
                .map(|provider| self.provider(provider))
                .collect();
            out.push_str(&format!(" uses ({})", providers.join(", ")));
        }
        if !effects.param_spaces(db).is_empty() {
            let spaces: Vec<_> = effects
                .param_spaces(db)
                .iter()
                .map(|(param, at)| format!("{param}: {}", space(*at)))
                .collect();
            out.push_str(&format!(" at ({})", spaces.join(", ")));
        }
        out
    }

    fn provider(&mut self, binding: &ProviderBinding<'db>) -> String {
        let db = self.db;
        let source = match &binding.source {
            ProviderSource::UsesParam {
                site,
                requirement_idx,
            } => format!("{} uses {requirement_idx}", self.site(*site)),
            ProviderSource::ContractField { field } => {
                let contract = self.item(field.contract.into());
                match field.scope(db).and_then(|scope| scope.name(db)) {
                    Some(name) => format!("{contract}.{}", name.data(db)),
                    None => {
                        self.refused =
                            Some(format!("field {} of `{contract}` has no name", field.index));
                        format!("{contract}.?")
                    }
                }
            }
            ProviderSource::RootProvider {
                scope,
                registration,
            } => {
                let scope = match scope {
                    RootProviderScope::Func(func) => self.item((*func).into()),
                    RootProviderScope::Contract(contract) => self.item((*contract).into()),
                };
                let site = match registration.site_kind {
                    RootProviderSiteKind::Func => "func",
                    RootProviderSiteKind::Contract => "contract",
                    RootProviderSiteKind::ContractInit => "init",
                    RootProviderSiteKind::ContractRecvArm => "recv",
                };
                format!(
                    "root {} of {scope} {site}: {}",
                    registration.idx,
                    self.ty(registration.provider_ty)
                )
            }
        };
        let semantics = &binding.semantics;
        let target = semantics
            .target_ty
            .map(|ty| format!(" -> {}", self.ty(ty)))
            .unwrap_or_default();
        let kind = match semantics.kind {
            ProviderKind::RootObject => "object",
            ProviderKind::Place => "place",
        };
        format!(
            "{}{}: {} = {source} as {kind} {}{target} {}",
            binding.provider_idx,
            if binding.is_mut { " mut" } else { "" },
            self.ty(binding.provider_ty),
            space(semantics.address_space),
            self.ty(semantics.provider_ty),
        )
    }

    fn site(&mut self, site: EffectParamSite<'db>) -> String {
        match site {
            EffectParamSite::Func(func, mode) => {
                format!("{}{}", self.item(func.into()), mode_suffix(mode))
            }
            EffectParamSite::Contract(contract) => self.item(contract.into()),
            EffectParamSite::ContractInit { contract } => {
                format!("{}::init", self.item(contract.into()))
            }
            EffectParamSite::ContractRecvArm {
                contract,
                recv_idx,
                arm_idx,
            } => self.recv_arm(contract, recv_idx, arm_idx),
            EffectParamSite::Closure(def) => self.closure(def),
        }
    }
}

/// The name of `ingot`, whose module `top_mod` is, in keys: `core`, `std`, a standalone file's
/// module name, or the ingot's declared name (else the last segment of its base URL), as
/// `--emit metadata` and the spec IR's provenance name it.
pub fn ingot_name(db: &dyn HirAnalysisDb, ingot: Ingot<'_>, top_mod: TopLevelMod<'_>) -> String {
    match ingot.kind(db) {
        IngotKind::Core => "core".to_string(),
        IngotKind::Std => "std".to_string(),
        IngotKind::StandAlone => top_mod.name(db).data(db).to_string(),
        _ => ingot_namespace(db, ingot),
    }
}

/// An ingot's declared name, falling back to the last segment of its base URL.
pub fn ingot_namespace(db: &dyn HirAnalysisDb, ingot: Ingot<'_>) -> String {
    if let Some(name) = ingot
        .config(db)
        .as_ref()
        .and_then(|config| config.metadata.name.as_ref())
    {
        return name.to_string();
    }
    ingot
        .base(db)
        .path()
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .filter(|segment| !segment.is_empty())
        .unwrap_or("dep")
        .to_string()
}

/// A closure body's receiver, unless it is `self`.
fn receiver_suffix(receiver: FuncParamMode) -> &'static str {
    match receiver {
        FuncParamMode::View => "",
        FuncParamMode::Own => "#own",
        FuncParamMode::Mut => "#mut",
    }
}

/// A `mut?` function's bodies, one per mode, are distinct.
fn mode_suffix(mode: Option<BorrowKind>) -> &'static str {
    match mode {
        None => "",
        Some(BorrowKind::Ref) => "#ref",
        Some(BorrowKind::Mut) => "#mut",
    }
}
