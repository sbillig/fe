//! What lowering a function of a runtime package to Sonatina emitted, which
//! the link-2 record (`fe build --emit link2`) joins with what MIR lowering
//! recorded of the normalized body (`RuntimeBody::normalized_sites`).

use hir::analysis::{semantic::SemanticInstance, ty::ty_check::LocalBinding};

use crate::{
    db::MirDb,
    instance::RuntimeInstance,
    runtime::{RLocalId, lower::interface::runtime_visible_binding_plans},
};

/// A Sonatina value as the module text writes it: `v<id>`, or an immediate
/// of `bits` bits whose two's-complement pattern is `word`, in decimal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UValue {
    Value(u32),
    Imm { bits: u16, word: String },
}

/// An instruction by its place in the module text: its block, and its index
/// among the block's instructions other than phis and the terminator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct UPosition {
    pub block: u32,
    pub index: u32,
}

/// What lowering one MIR statement or terminator emitted.
#[derive(Clone, Debug, Default)]
pub struct LoweredStmt {
    /// Its instructions other than phis and terminators, in order.
    pub insts: Vec<UPosition>,
    /// The blocks whose terminator it emitted, other than shared helpers.
    pub terms: Vec<u32>,
    /// The phis it built itself, a join inside its own code, by block and
    /// index among the block's phis.
    pub phis: Vec<UPosition>,
    /// The value it gave each local it defined, in order.
    pub defs: Vec<(RLocalId, UValue)>,
    /// The blocks it made, other than shared helpers.
    pub blocks: Vec<u32>,
    /// Where lowering went on after it; none when it ended its block.
    pub end: Option<UPosition>,
}

/// A block several sites share, which reverts: a panic with its code, or a
/// revert without data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UHelper {
    Panic(u64),
    EmptyRevert,
}

/// A phi: its block, its index among the block's phis, its value, and the
/// local whose value it is, when lowering placed it for one.
#[derive(Clone, Copy, Debug)]
pub struct LoweredPhi {
    pub block: u32,
    pub index: u32,
    pub value: u32,
    pub local: Option<RLocalId>,
}

/// A phi lowering placed in `block` for `local` where it read the local, and
/// the value it stands for once trivial phis are removed: itself, or what
/// replaced it.
#[derive(Clone, Debug)]
pub struct PlacedPhi {
    pub block: u32,
    pub local: RLocalId,
    pub value: UValue,
}

/// The slot root the prologue allocates for `local`: an object
/// (`obj.alloc`), or stack memory (`alloca`).
#[derive(Clone, Debug)]
pub struct LoweredSlot {
    pub local: RLocalId,
    pub value: UValue,
    pub object: bool,
}

/// What lowering one function to Sonatina emitted.
#[derive(Clone, Debug)]
pub struct LoweredFunction<'db> {
    pub instance: RuntimeInstance<'db>,
    pub symbol: String,
    /// Each signature parameter's value at entry: its argument, or its load
    /// from the argument pack.
    pub params: Vec<UValue>,
    /// Whether the arguments come in one argument pack.
    pub packed: bool,
    /// Per parameter, the prologue's instructions for it: its load from the
    /// pack, and its store into its slot root.
    pub param_insts: Vec<Vec<UPosition>>,
    pub slots: Vec<LoweredSlot>,
    /// Per MIR block, its Sonatina blocks in order: the one it starts in,
    /// then each one lowering went on in after a statement; empty when the
    /// block is unreachable.
    pub blocks: Vec<Vec<u32>>,
    /// Per MIR block, its statements' lowerings, up to one that ended the
    /// block.
    pub stmts: Vec<Vec<LoweredStmt>>,
    /// Per MIR block, its terminator's lowering, unless a statement ended the
    /// block.
    pub terminators: Vec<Option<LoweredStmt>>,
    pub phis: Vec<LoweredPhi>,
    pub placed: Vec<PlacedPhi>,
    pub helpers: Vec<(u32, UHelper)>,
}

/// The binding each runtime parameter of `semantic`'s instances carries, in
/// order; an unwinding variant takes its halt record after them.
pub fn runtime_param_bindings<'db>(
    db: &'db dyn MirDb,
    semantic: SemanticInstance<'db>,
) -> Vec<LocalBinding<'db>> {
    runtime_visible_binding_plans(db, semantic)
        .iter()
        .map(|entry| entry.binding)
        .collect()
}
