//! The compiler's implementations of `core::marker::Clearable` and
//! `core::marker::PlainData`, which share one decomposition of a type into
//! the component types a goal on it is proved through.
//!
//! A type is clearable when its all-zero representation is a value, so
//! zeroing the slots and lanes of a stored value returns it to its zero
//! value: scalars, raw pointers, and aggregates of clearable types with no
//! `unsafe` fields. An `unsafe` field carries an invariant zero need not
//! satisfy, as a zeroed `FixedMemBuffer` would claim memory at address 0. A
//! pinned type (a collection) is not clearable, since its entries lie outside
//! the slots its own place takes, so a value holding one has no finite set
//! of stores that clears it.
//!
//! A type is plain data when every byte of a value of it in memory is one its
//! construction wrote and none holds a memory or code address, so reading the
//! bytes depends on neither where the backend placed an allocation nor on
//! stale memory. It is clearable's decomposition without memory and code
//! pointers, and without layouts that leave bytes unwritten: an enum whose
//! variants differ in payload, and, where memory aligns fields (native and
//! WebAssembly), any aggregate with more than one field or an enum with a
//! payload, which may hold padding. It looks at every variant of an enum,
//! uninhabited or not, as the layout does.
//!
//! No `impl` item implements either trait; the trait solver proves a goal
//! through the components named here.

use common::indexmap::IndexMap;

use super::{
    adt_def::AdtRef,
    corelib::resolve_core_trait,
    normalize::normalize_ty,
    provider::AddressSpace,
    trait_def::{ImplementorId, ImplementorOrigin, TraitInstId},
    trait_resolution::PredicateListId,
    ty_def::{PrimTy, TyBase, TyData, TyId},
};
use crate::{analysis::HirAnalysisDb, hir_def::Trait};

/// A marker trait the compiler implements through a type's components.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Marker {
    Clearable,
    PlainData,
}

impl Marker {
    fn name(self) -> &'static str {
        match self {
            Self::Clearable => "Clearable",
            Self::PlainData => "PlainData",
        }
    }

    /// The marker `trait_` is, if it is one of core's.
    fn of<'db>(db: &'db dyn HirAnalysisDb, trait_: Trait<'db>) -> Option<Self> {
        [Self::Clearable, Self::PlainData]
            .into_iter()
            .find(|marker| {
                resolve_core_trait(db, trait_.scope(), &["marker", marker.name()]) == Some(trait_)
            })
    }
}

/// Whether `trait_` is a marker trait only the compiler implements.
pub(crate) fn is_compiler_marker<'db>(db: &'db dyn HirAnalysisDb, trait_: Trait<'db>) -> bool {
    Marker::of(db, trait_).is_some()
}

/// The implementation proving `goal` when it is a `Clearable` or `PlainData`
/// goal on a type the compiler decomposes, with the goals proving it in
/// turn: one per component type.
pub(crate) fn marker_implementor<'db>(
    db: &'db dyn HirAnalysisDb,
    goal: TraitInstId<'db>,
) -> Option<(ImplementorId<'db>, Vec<TraitInstId<'db>>)> {
    let trait_ = goal.def(db);
    let marker = Marker::of(db, trait_)?;
    let components = marker_components(db, goal.self_ty(db), marker)?
        .into_iter()
        .map(|component| TraitInstId::new_simple(db, trait_, vec![component]))
        .collect();
    let implementor = ImplementorId::new(
        db,
        goal,
        Vec::new(),
        IndexMap::new(),
        ImplementorOrigin::Structural,
    );
    Some((implementor, components))
}

/// The types `ty` has `marker` through, or `None` when it does not: a
/// pinned type, one with `unsafe` fields, a type the compiler does not
/// decompose, or one still to be inferred; for `PlainData`, also a memory or
/// code pointer and a layout that leaves bytes unwritten.
fn marker_components<'db>(
    db: &'db dyn HirAnalysisDb,
    ty: TyId<'db>,
    marker: Marker,
) -> Option<Vec<TyId<'db>>> {
    if ty.is_uninhabited(db) {
        return None;
    }
    let plain = marker == Marker::PlainData;
    // Memory that aligns fields leaves padding between and after them.
    let padded = plain
        && db
            .compilation_settings()
            .target(db)
            .memory_has_object_layout();
    let (base, args) = ty.decompose_ty_app(db);
    let elems = || {
        args.iter()
            .copied()
            .filter(|arg| !matches!(arg.data(db), TyData::ConstTy(_)))
            .collect()
    };
    match base.data(db) {
        TyData::TyBase(TyBase::Prim(PrimTy::Array)) if ty.array_len(db) == Some(0) => {
            Some(Vec::new())
        }
        TyData::TyBase(TyBase::Prim(PrimTy::Array)) => Some(elems()),
        TyData::TyBase(TyBase::Prim(PrimTy::Tuple(len))) => (!padded || *len <= 1).then(elems),
        TyData::TyBase(TyBase::Prim(PrimTy::View | PrimTy::BorrowMut | PrimTy::BorrowRef)) => None,
        // The backend chooses where memory and code lie; a state or calldata
        // pointer's slot or offset is the program's.
        TyData::TyBase(TyBase::Prim(PrimTy::Ptr(AddressSpace::Memory | AddressSpace::Code)))
            if plain =>
        {
            None
        }
        TyData::TyBase(TyBase::Prim(_)) => Some(Vec::new()),
        TyData::TyBase(TyBase::Adt(adt)) => {
            if ty.may_be_pinned(db)
                || adt.has_unsafe_field(db)
                || args.len() != adt.params(db).len()
            {
                return None;
            }
            let is_enum = matches!(adt.adt_ref(db), AdtRef::Enum(_));
            if marker == Marker::Clearable && is_enum && ty.is_enum_variant_uninhabited(db, 0) {
                return None;
            }
            // A clearable value is never of an uninhabited variant. Plain data
            // is about bytes, and the layout sizes the payload by every
            // variant, inhabited or not.
            let variants: Vec<_> = adt
                .fields(db)
                .iter()
                .enumerate()
                .filter(|&(variant_idx, _)| {
                    plain || !is_enum || !ty.is_enum_variant_uninhabited(db, variant_idx)
                })
                .map(|(_, variant)| variant)
                .collect();
            // A variant shorter than another leaves the rest of the payload
            // unwritten, and may hold stale bytes there.
            if plain
                && if is_enum {
                    variants.iter().any(|variant| variant.num_types() > 0)
                        && (padded || variants.len() > 1)
                } else {
                    padded && variants.iter().any(|variant| variant.num_types() > 1)
                }
            {
                return None;
            }
            Some(
                variants
                    .into_iter()
                    .flat_map(|variant| variant.iter_types(db))
                    .map(|field| {
                        normalize_ty(
                            db,
                            field.instantiate(db, args),
                            adt.scope(db),
                            PredicateListId::empty_list(db),
                        )
                    })
                    .collect(),
            )
        }
        _ => None,
    }
}
