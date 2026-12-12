//! The sidecar of a compiled object: the Sonatina IR the EVM backend compiled it from, and the
//! bytes, symbol table and lowering record of each section of the result, taken from the one
//! compilation. A proof that the bytecode implements the IR starts from it; nothing in it is
//! trusted.
//!
//! In a lowering record values are numbered as `v<n>` and blocks as `block<n>` in the text of
//! the module they belong to: `sources`, `mallocs` and `allocas` name the source IR, everything
//! else the machine IR. Immediates and other 256-bit words are decimal strings of their unsigned value;
//! only the signed bounds of a range are signed. A point of a function's code is `"entry"`, or
//! `{"before": {"block", "index"}}`, `{"after": {"block", "index"}}` or
//! `{"case": {"block", "index", "case"}}`, where `index` is an instruction's position in its
//! block, phis included. In `machine_steps`, the values, blocks and instructions of a step's
//! facts are those of the function before the step, except the inserted phis of `phis` and
//! `value_phis`, which are of the function after it.
//!
//! Version 6 adds the placement record: each function's `lowered_blocks` and `allocas`
//! (location and size), the `rule` of each fixed malloc, `needs_dyn_sp_clamp` and
//! `free_ptr_floor` of each heap malloc, each function's `restores_free_ptr` and
//! `spill_reserve`, and the section's `fixed_slot_spills`. Frame words are counted from the
//! arena base: frame word `w` is the bytes at `arena_base + 32 * w`.
//!
//! Version 7 adds each section's `pre_machine_steps`: the critical-edge split that makes
//! `source_ir` from the module the IR pipeline left.
//!
//! Version 8 records four more passes in it, before the split: the IR pipeline's last passes
//! `fold_fresh`, `keccak_words`, `promote_mallocs` and `unit_erasure`, and `lowered` is the
//! module just before `fold_fresh`.
//!
//! Version 9 records the memory legalization and the cleanup after it in front of those, as four
//! passes: `legalize_edge_split`, `mem_legalize`, `mem_cleanup` (steps of kinds `dead_slots` and
//! `mem_adce`) and `raw_memory_cleanup`, and `lowered` is the module just before the memory
//! legalization. (Version 12 splits `raw_memory_cleanup` into its passes.)
//!
//! Version 10 records the `CfgCleanup` that ends each run of the dead code elimination in the
//! cleanup as its own step: `mem_cleanup` has steps of kinds `dead_slots`, `mem_adce` (the dead
//! code removed, before the cleanup) and `mem_cfg_cleanup` (after it).
//!
//! Version 11 records the sixteen passes of the EVM pipeline from the selection of a section's
//! functions to the memory legalization in front of those, and `lowered` is each function just
//! after the selection, with the declarations of the module, `start_decls`; a pass may change the
//! declarations (`decls`), and add (`added`) or drop (`removed`) functions.
//!
//! Version 12 adds `ir_unoptimized`, the module as Fe hands it to Sonatina, dumped before the
//! optimizer runs; `ir` stays the module the backend compiles. It records the passes of the
//! constref specialization, the aggregate cleanup and the raw memory cleanup one by one, so that
//! `pre_machine_steps` has seventy-one passes, each dead code elimination round and each pass of a
//! round of passes with the steps it takes, and `reuse_terminal_word_buffers` and
//! `dead_alloca_trees` as passes of their own. A pass lists the function behavior it reads only if it
//! ran. A terminal word the raw memory cleanup reuses is returned by `evm_return_word` (reverted by
//! `evm_revert_bare_word`), which names no memory, where it was stored at address 0 and returned.
//!
//! Version 13 lists what four more kinds of step relied on or did, in their `facts`: `ranges` of a
//! `range_branch_simplify` step that decides a branch (the range analysis of the function before
//! it, as a `known_bits_simplify` step lists it); `hoists` of a `licm` step (each loop's
//! preheader and its hoisted statements, with their blocks and reasons); `strength` of a
//! `loop_strength_reduce` step (each address recurrence, with its induction variable, init, step,
//! base, new phi and the accesses it serves); and `load_store` of a `load_store` step that changed
//! the function (the loads it replaced, with where the value came from, the stores it removed,
//! with why, and the instructions of dead allocations).
//!
//! Version 14 adds `profile`, the Sonatina profile the object was compiled at, and `module_steps`,
//! the record of the module optimizer: the steps from `ir_unoptimized` to `ir`
//! (`SidecarModuleSteps`).
//!
//! Version 15 changes `profile.passes`: `storage_forwarding` is gone (`load_store` always forwards
//! storage reads), and `object_module_facts`, `scalarize_module_facts`, `sccp_removes_dead_calls`
//! and `gvn_merges_calls` join `return_data_size_bound`.
//!
//! Version 16 adds `gvn_merges_object_reads`, `object_noalias_roots`, `calldata_size_bound`,
//! `code_size_bound`, `ext_code_size_bound` and `msize_bound` to `profile.passes`, eleven keys in
//! all (`SidecarPassOptions`).

use std::collections::{BTreeMap, HashMap};

use common::ingot::Ingot;
use driver::DriverDataBase;
use hir::hir_def::TopLevelMod;
use mir::{RuntimePackage, build_runtime_package};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use sonatina_codegen::{
    OptLevel as SonatinaOptLevel, Profile,
    isa::evm::{ImmediateMaterializationMode, LateCleanupProfile},
    object::{
        ObjectArtifact,
        lowering::{
            AvailSource, CodeLabel, CodePoint, DynSpInitLowering, FixedMallocRule, FuncSnap,
            GvnOperand, GvnTerm, HoistReason, LoadStoreFacts, MachinePass, MachinePassKind,
            MachineSteps, MallocLowering, ObjLocLowering, SectionLowering, SpillLocation,
            StableLowering, StackSlot, StepFacts, StepKind, StoreRemoval, WordRange,
        },
        module_steps::{
            IdRun, InlineShape, InlineSite, LineEdit, ModuleFuncStep, ModulePass, ModuleStep,
            ModuleSteps,
        },
    },
    optim::{PassOptions, Pipeline, Step, inliner::InlinerConfig},
    stackalloc::StackifySearchProfile,
};
use sonatina_ir::{BlockId, Immediate};

use super::{
    IsolatedObjectCompiler, LowerError, ModuleTexts, select_ingot_runtime_packages,
    select_runtime_package_contract,
};
use crate::{Optimization, runtime_package::ensure_runtime_package_has_roots};

/// The version of the sidecar format, raised with each change to it.
pub const SIDECAR_VERSION: u32 = 16;

#[derive(Debug, Clone, Serialize)]
pub struct SonatinaSidecar {
    pub version: u32,
    pub object: String,
    /// The profile Sonatina compiled the object at.
    pub profile: SidecarProfile,
    /// The module the backend compiled, after optimization, in Sonatina's text format.
    pub ir: String,
    /// The module as Fe hands it to Sonatina, before the optimizer runs, in the same format.
    pub ir_unoptimized: String,
    pub sections: Vec<SidecarSection>,
    /// How the module optimizer made `ir` from `ir_unoptimized`: a `SidecarModuleSteps`, written
    /// on one line, as the check of `SonatinaSidecar::new` read it back.
    pub module_steps: Box<RawValue>,
}

/// The record of the module optimizer (`ModuleSteps` of Sonatina): replaying its passes in order
/// on the functions of `ir_unoptimized` gives the functions of `ir`. A function is named without
/// its `%`; its text runs from its `func` line to its closing `}` line, each line ending in a
/// newline, as in the module's text.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SidecarModuleSteps {
    /// `fold_fresh`, then a pass for each step of the module schedule and each pass of its steps
    /// of function passes, in the order they ran.
    pub passes: Vec<SidecarModulePass>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SidecarModulePass {
    /// The pass, as the snake case of `MachinePassKind`.
    pub kind: String,
    /// The declarations after the pass, as the module writer writes them, if it changed them.
    pub decls: Option<String>,
    /// `[name, text]` of each function the pass added; they follow the others.
    pub added: Vec<(String, String)>,
    /// The functions the pass dropped.
    pub removed: Vec<String>,
    /// The steps that changed some function, in order.
    pub steps: Vec<SidecarModulePassStep>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SidecarModulePassStep {
    /// The step, as the snake case of `StepKind`.
    pub kind: String,
    /// The functions the step changed, in the module's order, each once.
    pub funcs: Vec<SidecarModuleFuncStep>,
}

/// A function's change in a step: `edits` and `facts` for a step not of the inliner, `inline`
/// for `inline_trivial` and `inline_full`, `inline` and `edits` for `inline_diff`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SidecarModuleFuncStep {
    pub func: String,
    /// `[start, removed, inserted]`: lines `start..start + removed` of the function's text before
    /// the step, numbered from 0, replaced by `inserted`. In order, apart, and all numbering the
    /// lines of the text before the step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edits: Option<Vec<(u32, u32, String)>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inline: Option<SidecarInlineSite>,
    #[serde(default, skip_serializing_if = "Option::is_none", skip_deserializing)]
    pub facts: Option<SidecarStepFacts>,
}

/// `[callee, block, index, shape, blocks, values, cont, returns, results]`, an `InlineSite` of
/// Sonatina: `shape` is `remove`, `splice`, `splice_term` or `full` (`rewrite` is written as
/// `inline_diff`); `blocks` and `values` are runs `[callee id, caller id, length]`; `cont` is a
/// block or null; `returns` blocks of the callee; `results` the texts the call's results stand for.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SidecarInlineSite(
    pub String,
    pub u32,
    pub u32,
    pub String,
    pub Vec<(u32, u32, u32)>,
    pub Vec<(u32, u32, u32)>,
    pub Option<u32>,
    pub Vec<u32>,
    pub Vec<String>,
);

/// The kinds of the passes of the module optimizer's record.
const MODULE_PASSES: [MachinePassKind; 24] = [
    MachinePassKind::FoldFresh,
    MachinePassKind::Inline,
    MachinePassKind::DeadFuncElim,
    MachinePassKind::DeadArgElim,
    MachinePassKind::PromoteObjectArgs,
    MachinePassKind::CfgCleanup,
    MachinePassKind::AggregateCombine,
    MachinePassKind::BranchCanonicalize,
    MachinePassKind::ObjectLoadStore,
    MachinePassKind::AggregateScalarize,
    MachinePassKind::LoadStore,
    MachinePassKind::CheckedArithElim,
    MachinePassKind::JumpThread,
    MachinePassKind::MergeIndexChecks,
    MachinePassKind::RangeBranchSimplify,
    MachinePassKind::LoopRotate,
    MachinePassKind::LoopUnrollSmall,
    MachinePassKind::Sccp,
    MachinePassKind::ScalarCanonicalize,
    MachinePassKind::Gvn,
    MachinePassKind::Licm,
    MachinePassKind::KnownBitsSimplify,
    MachinePassKind::CodeSink,
    MachinePassKind::BitScan,
];

/// The kinds of the steps of the module optimizer's record.
const MODULE_STEPS: [StepKind; 28] = [
    StepKind::FoldFresh,
    StepKind::InlineTrivial,
    StepKind::InlineFull,
    StepKind::InlineDiff,
    StepKind::DeadArgElim,
    StepKind::PromoteObjectArgs,
    StepKind::CfgCleanup,
    StepKind::AggregateCombine,
    StepKind::BranchCanonicalize,
    StepKind::ObjectLoadStore,
    StepKind::AggregateScalarize,
    StepKind::LoadStore,
    StepKind::CheckedArithElim,
    StepKind::JumpThread,
    StepKind::MergeIndexChecks,
    StepKind::RangeBranchSimplify,
    StepKind::LoopRotate,
    StepKind::LoopUnrollSmall,
    StepKind::SccpPrune,
    StepKind::SccpFold,
    StepKind::Adce,
    StepKind::ScalarCanonicalize,
    StepKind::GvnPrune,
    StepKind::GvnRewrite,
    StepKind::Licm,
    StepKind::KnownBitsSimplify,
    StepKind::CodeSink,
    StepKind::BitScan,
];

const SHAPES: [(InlineShape, &str); 5] = [
    (InlineShape::Remove, "remove"),
    (InlineShape::Rewrite, "rewrite"),
    (InlineShape::Splice, "splice"),
    (InlineShape::SpliceTerm, "splice_term"),
    (InlineShape::Full, "full"),
];

impl From<&ModuleSteps> for SidecarModuleSteps {
    fn from(steps: &ModuleSteps) -> Self {
        let runs = |runs: &[IdRun]| runs.iter().map(|r| (r.callee, r.caller, r.len)).collect();
        Self {
            passes: steps
                .passes
                .iter()
                .map(|pass| SidecarModulePass {
                    kind: pass_name(pass.kind).to_string(),
                    decls: pass.decls.clone(),
                    added: pass.added.clone(),
                    removed: pass.removed.clone(),
                    steps: pass
                        .steps
                        .iter()
                        .map(|step| {
                            let witness_only =
                                matches!(step.kind, StepKind::InlineTrivial | StepKind::InlineFull);
                            let inliner = witness_only || step.kind == StepKind::InlineDiff;
                            SidecarModulePassStep {
                                kind: step_name(step.kind).to_string(),
                                funcs: step
                                    .funcs
                                    .iter()
                                    .map(|func| SidecarModuleFuncStep {
                                        func: func.func.clone(),
                                        edits: (!witness_only).then(|| {
                                            func.edits
                                                .iter()
                                                .map(|edit| {
                                                    (
                                                        edit.start,
                                                        edit.removed,
                                                        edit.inserted.clone(),
                                                    )
                                                })
                                                .collect()
                                        }),
                                        inline: func.inline.as_ref().map(|site| {
                                            SidecarInlineSite(
                                                site.callee.clone(),
                                                site.block.as_u32(),
                                                site.index,
                                                SHAPES
                                                    .iter()
                                                    .find(|(shape, _)| *shape == site.shape)
                                                    .map(|(_, name)| name.to_string())
                                                    .expect("every shape is named"),
                                                runs(&site.blocks),
                                                runs(&site.values),
                                                site.cont.map(|block| block.as_u32()),
                                                site.returns.iter().map(|b| b.as_u32()).collect(),
                                                site.results.clone(),
                                            )
                                        }),
                                        facts: (!inliner).then(|| (&func.facts).into()),
                                    })
                                    .collect(),
                            }
                        })
                        .collect(),
                })
                .collect(),
        }
    }
}

impl TryFrom<SidecarModuleSteps> for ModuleSteps {
    type Error = String;

    /// The record as a reader reads it: everything but the facts, which no replay reads.
    fn try_from(steps: SidecarModuleSteps) -> Result<Self, String> {
        let runs = |runs: Vec<(u32, u32, u32)>| {
            runs.into_iter()
                .map(|(callee, caller, len)| IdRun {
                    callee,
                    caller,
                    len,
                })
                .collect()
        };
        let passes = steps
            .passes
            .into_iter()
            .map(|pass| {
                let kind = MODULE_PASSES
                    .into_iter()
                    .find(|&kind| pass_name(kind) == pass.kind)
                    .ok_or_else(|| format!("unknown pass `{}`", pass.kind))?;
                let steps = pass
                    .steps
                    .into_iter()
                    .map(|step| {
                        let kind = MODULE_STEPS
                            .into_iter()
                            .find(|&kind| step_name(kind) == step.kind)
                            .ok_or_else(|| format!("unknown step `{}`", step.kind))?;
                        let funcs = step
                            .funcs
                            .into_iter()
                            .map(|func| {
                                let inline = func
                                    .inline
                                    .map(|site| {
                                        let shape = SHAPES
                                            .iter()
                                            .find(|(_, name)| *name == site.3)
                                            .map(|&(shape, _)| shape)
                                            .ok_or_else(|| format!("unknown shape `{}`", site.3))?;
                                        Ok::<_, String>(InlineSite {
                                            callee: site.0,
                                            block: BlockId(site.1),
                                            index: site.2,
                                            shape,
                                            blocks: runs(site.4),
                                            values: runs(site.5),
                                            cont: site.6.map(BlockId),
                                            returns: site.7.into_iter().map(BlockId).collect(),
                                            results: site.8,
                                        })
                                    })
                                    .transpose()?;
                                Ok(ModuleFuncStep {
                                    func: func.func,
                                    edits: func
                                        .edits
                                        .unwrap_or_default()
                                        .into_iter()
                                        .map(|(start, removed, inserted)| LineEdit {
                                            start,
                                            removed,
                                            inserted,
                                        })
                                        .collect(),
                                    inline,
                                    facts: StepFacts::default(),
                                })
                            })
                            .collect::<Result<_, String>>()?;
                        Ok(ModuleStep { kind, funcs })
                    })
                    .collect::<Result<_, String>>()?;
                Ok(ModulePass {
                    kind,
                    decls: pass.decls,
                    added: pass.added,
                    removed: pass.removed,
                    steps,
                })
            })
            .collect::<Result<_, String>>()?;
        Ok(Self { passes })
    }
}

/// Sonatina's `Profile`, whole: what the module optimizer and the EVM backend ran.
#[derive(Debug, Clone, Serialize)]
pub struct SidecarProfile {
    /// `O0`, `O1`, `Os` or `O2` for a level's profile, `verified` for the verified profile.
    pub name: &'static str,
    /// `O0`, `O1`, `Os` or `O2`.
    pub level: &'static str,
    pub module: SidecarModuleSchedule,
    pub passes: SidecarPassOptions,
    /// `off`, `speed` or `size`.
    pub late_cleanup: &'static str,
    /// `fast`, `greedy_wide` or `exact`.
    pub stackify_search: &'static str,
    /// `gas`, `balanced` or `size`.
    pub immediates: &'static str,
    pub constref_specialization: bool,
    pub object_combine: bool,
    pub object_abi_cleanup: bool,
    pub aggregate_cleanup: bool,
    pub post_legalize_cfg_cleanup: bool,
    pub raw_memory_cleanup: bool,
    pub malloc_promotion: bool,
    pub free_ptr_restore: bool,
    pub machine_round: bool,
    pub fallthrough_layout: bool,
    pub late_block_merge: bool,
    pub section_merge: bool,
}

/// The module optimizer's schedule (Sonatina `Pipeline`).
#[derive(Debug, Clone, Serialize)]
pub struct SidecarModuleSchedule {
    /// The steps in the order they run.
    pub steps: Vec<SidecarModuleStep>,
    /// The configuration of every `inline` step (Sonatina `InlinerConfig`).
    pub inliner: SidecarInliner,
    pub keep_tail_callee_args: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct SidecarModuleStep {
    /// `inline`, `func_passes`, `dead_arg_elim`, `promote_object_args` or `dead_func_elim`.
    pub kind: &'static str,
    /// The passes of a `func_passes` step in order, by Sonatina's pass names; empty for the others.
    pub passes: Vec<&'static str>,
}

/// What the function passes may assume, know and merge (Sonatina `PassOptions`).
#[derive(Debug, Clone, Serialize)]
pub struct SidecarPassOptions {
    /// The range analysis bounds the return data size.
    pub return_data_size_bound: bool,
    /// `object_load_store` reads the module's object facts; if not, its steps in the module
    /// record are of its function alone and the `obj_load_store` pass of a section is empty.
    pub object_module_facts: bool,
    /// `aggregate_scalarize` reads the module's object facts.
    pub scalarize_module_facts: bool,
    /// The dead-code removal of `sccp` removes calls; if not, it keeps every call.
    pub sccp_removes_dead_calls: bool,
    /// `gvn` merges equal calls without effects; if not, every call has a class of its own.
    pub gvn_merges_calls: bool,
    /// `gvn` merges equal reads of an object that nothing writes between; if not, every object
    /// read has a class of its own.
    pub gvn_merges_object_reads: bool,
    /// A `noalias` parameter is a root of the object memory of every pass that tracks objects;
    /// if not, no pass takes a parameter for `noalias`.
    pub object_noalias_roots: bool,
    /// The largest calldata size, in bytes, that the range analysis assumes; `null` assumes nothing.
    pub calldata_size_bound: Option<u64>,
    /// The largest size of the running code, in bytes, that the range analysis assumes; `null` assumes nothing.
    pub code_size_bound: Option<u64>,
    /// The largest size of another account's code, in bytes, that the range analysis assumes; `null` assumes nothing.
    pub ext_code_size_bound: Option<u64>,
    /// The largest memory size, in bytes, that the range analysis assumes; `null` assumes nothing.
    pub msize_bound: Option<u64>,
}

/// Sonatina's `InlinerConfig`, field for field.
#[derive(Debug, Clone, Serialize)]
pub struct SidecarInliner {
    pub enable_noop: bool,
    pub enable_return_alias: bool,
    pub enable_wrapper_rewrite: bool,
    pub enable_single_block_splice: bool,
    pub splice_max_insts: usize,
    pub splice_require_pure: bool,
    pub enable_full_inliner: bool,
    pub max_inlinee_blocks: usize,
    pub max_inlinee_insts: usize,
    pub free_casts: bool,
    pub max_growth_per_caller: usize,
    pub max_total_growth: usize,
    pub max_inline_depth: usize,
    pub allow_inline_recursive: bool,
    pub call_site_insts: usize,
    pub max_single_use_caller_insts: usize,
    pub inline_threshold: i32,
    pub inline_threshold_cold: i32,
    pub small_function_block_limit: usize,
    pub small_function_inst_limit: usize,
    pub small_function_bonus: i32,
    pub callsite_known_arg_use_bonus: i32,
    pub callsite_known_arg_bonus_cap: i32,
    pub single_use_bonus: i32,
    pub leaf_bonus: i32,
    pub call_overhead_bonus: i32,
    pub call_return_overhead_bonus: i32,
    pub call_arg_shuffle_bonus: i32,
    pub call_result_shuffle_bonus: i32,
    pub loop_call_overhead_scale: i32,
    pub duplicated_block_penalty: i32,
    pub multi_use_inst_free_allowance: usize,
    pub multi_use_excess_inst_penalty: i32,
    pub loop_calls_skip_multi_use_penalty: bool,
    pub loop_penalty: i32,
    pub scalarization_bonus_cap: i32,
    pub scalarization_helper_cluster_bonus: i32,
}

// Each conversion takes its source apart field by field, so that a field Sonatina adds fails to
// compile here until the sidecar records it.
impl From<&Profile> for SidecarProfile {
    fn from(profile: &Profile) -> Self {
        let Profile {
            name,
            level,
            module,
            passes,
            late_cleanup,
            stackify_search,
            immediates,
            constref_specialization,
            object_combine,
            object_abi_cleanup,
            aggregate_cleanup,
            post_legalize_cfg_cleanup,
            raw_memory_cleanup,
            malloc_promotion,
            free_ptr_restore,
            machine_round,
            fallthrough_layout,
            late_block_merge,
            section_merge,
        } = profile;
        let PassOptions {
            return_data_size_bound,
            object_module_facts,
            scalarize_module_facts,
            sccp_removes_dead_calls,
            gvn_merges_calls,
            gvn_merges_object_reads,
            object_noalias_roots,
            calldata_size_bound,
            code_size_bound,
            ext_code_size_bound,
            msize_bound,
        } = *passes;
        Self {
            name,
            level: match level {
                SonatinaOptLevel::O0 => "O0",
                SonatinaOptLevel::O1 => "O1",
                SonatinaOptLevel::Os => "Os",
                SonatinaOptLevel::O2 => "O2",
            },
            module: module.into(),
            passes: SidecarPassOptions {
                return_data_size_bound,
                object_module_facts,
                scalarize_module_facts,
                sccp_removes_dead_calls,
                gvn_merges_calls,
                gvn_merges_object_reads,
                object_noalias_roots,
                calldata_size_bound,
                code_size_bound,
                ext_code_size_bound,
                msize_bound,
            },
            late_cleanup: profile_name(*late_cleanup),
            stackify_search: match stackify_search {
                StackifySearchProfile::Fast => "fast",
                StackifySearchProfile::GreedyWide => "greedy_wide",
                StackifySearchProfile::Exact => "exact",
            },
            immediates: match immediates {
                ImmediateMaterializationMode::Gas => "gas",
                ImmediateMaterializationMode::Balanced => "balanced",
                ImmediateMaterializationMode::Size => "size",
            },
            constref_specialization: *constref_specialization,
            object_combine: *object_combine,
            object_abi_cleanup: *object_abi_cleanup,
            aggregate_cleanup: *aggregate_cleanup,
            post_legalize_cfg_cleanup: *post_legalize_cfg_cleanup,
            raw_memory_cleanup: *raw_memory_cleanup,
            malloc_promotion: *malloc_promotion,
            free_ptr_restore: *free_ptr_restore,
            machine_round: *machine_round,
            fallthrough_layout: *fallthrough_layout,
            late_block_merge: *late_block_merge,
            section_merge: *section_merge,
        }
    }
}

impl From<&Pipeline> for SidecarModuleSchedule {
    fn from(pipeline: &Pipeline) -> Self {
        let InlinerConfig {
            enable_noop,
            enable_return_alias,
            enable_wrapper_rewrite,
            enable_single_block_splice,
            splice_max_insts,
            splice_require_pure,
            enable_full_inliner,
            max_inlinee_blocks,
            max_inlinee_insts,
            free_casts,
            max_growth_per_caller,
            max_total_growth,
            max_inline_depth,
            allow_inline_recursive,
            call_site_insts,
            max_single_use_caller_insts,
            inline_threshold,
            inline_threshold_cold,
            small_function_block_limit,
            small_function_inst_limit,
            small_function_bonus,
            callsite_known_arg_use_bonus,
            callsite_known_arg_bonus_cap,
            single_use_bonus,
            leaf_bonus,
            call_overhead_bonus,
            call_return_overhead_bonus,
            call_arg_shuffle_bonus,
            call_result_shuffle_bonus,
            loop_call_overhead_scale,
            duplicated_block_penalty,
            multi_use_inst_free_allowance,
            multi_use_excess_inst_penalty,
            loop_calls_skip_multi_use_penalty,
            loop_penalty,
            scalarization_bonus_cap,
            scalarization_helper_cluster_bonus,
        } = pipeline.inliner_config;
        Self {
            steps: pipeline
                .steps()
                .iter()
                .map(|step| SidecarModuleStep {
                    kind: step.as_str(),
                    passes: match step {
                        Step::FuncPasses(passes) => {
                            passes.iter().map(|pass| pass.as_str()).collect()
                        }
                        Step::Inline
                        | Step::DeadArgElim
                        | Step::PromoteObjectArgs
                        | Step::DeadFuncElim => Vec::new(),
                    },
                })
                .collect(),
            inliner: SidecarInliner {
                enable_noop,
                enable_return_alias,
                enable_wrapper_rewrite,
                enable_single_block_splice,
                splice_max_insts,
                splice_require_pure,
                enable_full_inliner,
                max_inlinee_blocks,
                max_inlinee_insts,
                free_casts,
                max_growth_per_caller,
                max_total_growth,
                max_inline_depth,
                allow_inline_recursive,
                call_site_insts,
                max_single_use_caller_insts,
                inline_threshold,
                inline_threshold_cold,
                small_function_block_limit,
                small_function_inst_limit,
                small_function_bonus,
                callsite_known_arg_use_bonus,
                callsite_known_arg_bonus_cap,
                single_use_bonus,
                leaf_bonus,
                call_overhead_bonus,
                call_return_overhead_bonus,
                call_arg_shuffle_bonus,
                call_result_shuffle_bonus,
                loop_call_overhead_scale,
                duplicated_block_penalty,
                multi_use_inst_free_allowance,
                multi_use_excess_inst_penalty,
                loop_calls_skip_multi_use_penalty,
                loop_penalty,
                scalarization_bonus_cap,
                scalarization_helper_cluster_bonus,
            },
            keep_tail_callee_args: pipeline.keep_tail_callee_args(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SidecarSection {
    pub name: String,
    /// The section's bytes, in hex.
    pub bytecode: String,
    /// The symbols the section defines, by offset, as the section's IR (`lowering.source_ir`)
    /// names them.
    pub symbols: Vec<SidecarSymbol>,
    pub lowering: SidecarLowering,
}

/// How the backend lowered the section (`SectionLowering` of Sonatina).
#[derive(Debug, Clone, Serialize)]
pub struct SidecarLowering {
    /// The section's module after the backend's IR pipeline and its critical-edge split, which
    /// machine lowering reads.
    pub source_ir: String,
    /// The machine module the section's code is emitted from.
    pub machine_ir: String,
    pub code_size: u32,
    pub arena_base: u32,
    pub dyn_base: u32,
    pub entry_free_ptr: Option<u32>,
    /// Some function spills to the fixed slots, the words at `0` and `0x20`.
    pub fixed_slot_spills: bool,
    pub funcs: Vec<SidecarFunc>,
    pub units: Vec<SidecarUnit>,
    pub redirects: Vec<SidecarRedirect>,
    /// How the machine stage turned the machine IR lowering built into `machine_ir`.
    pub machine_steps: SidecarMachineSteps,
    /// Every pass from the selection of the section's functions to the critical-edge split
    /// before machine lowering: `lowered` is each function just after the selection and
    /// `start_decls` the declarations of the module; the passes are always the seventy-one of
    /// `PRE_PASSES` of the tests, `constref_specialize` to `edge_split`, in that order, each
    /// listing the functions it changed as it left them, those of `edge_split` as `source_ir`
    /// writes them, and a pass that did not run listing none. A pass of a round of passes
    /// takes the steps the pass takes in `machine_steps`; the others have at most one step, of
    /// their own kind, but `mem_cleanup` and `dead_alloca_trees`, whose steps are `dead_slots`,
    /// `mem_adce` and `mem_cfg_cleanup`, each round of the cleanup loop taking them in turn, and
    /// `licm`, which takes `licm` and `cfg_cleanup`; a step that changed no function is left out,
    /// and `prune_funcs` and `post_validate_prune` have none.
    pub pre_machine_steps: SidecarPreMachineSteps,
}

/// Each step of the machine stage (`MachineSteps` of Sonatina): `lowered`, with the `out` of
/// each step's functions put in place in order, is `machine_ir`.
#[derive(Debug, Clone, Serialize)]
pub struct SidecarMachineSteps {
    /// `off`, `speed` or `size`.
    pub profile: &'static str,
    /// Every function of the section as lowering built it, in the section's order.
    pub lowered: Vec<SidecarFuncSnap>,
    /// The passes in the order they ran.
    pub passes: Vec<SidecarMachinePass>,
}

/// `SidecarMachineSteps` of the passes before the machine stage, which add and drop functions
/// and change the declarations of the module.
#[derive(Debug, Clone, Serialize)]
pub struct SidecarPreMachineSteps {
    /// `off`, `speed` or `size`.
    pub profile: &'static str,
    /// The target, the fixed memory limit, the struct and enum types and the global variables
    /// of the section's module when `lowered` was taken, as the module writer writes them.
    pub start_decls: String,
    /// Every function of the section just after its functions were selected, in the order
    /// the pipeline kept them in.
    pub lowered: Vec<SidecarFuncSnap>,
    /// The passes in the order they ran.
    pub passes: Vec<SidecarPrePass>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SidecarPrePass {
    /// The pass, as the snake case of `MachinePassKind`.
    pub kind: &'static str,
    /// The behavior the pass read of every function of the module, if it reads any.
    pub func_behavior: Option<Vec<SidecarFuncSummary>>,
    /// The declarations after the pass, if it changed them.
    pub decls: Option<String>,
    /// The functions the pass added, as they were when it ended, and the names of those it
    /// dropped.
    pub added: Vec<SidecarFuncSnap>,
    pub removed: Vec<String>,
    /// The steps that changed some function, in order.
    pub steps: Vec<SidecarMachineStep>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SidecarMachinePass {
    /// The pass, as the snake case of `MachinePassKind`.
    pub kind: &'static str,
    /// The behavior the pass read of every function of the module, if it reads any.
    pub func_behavior: Option<Vec<SidecarFuncSummary>>,
    /// The steps that changed some function, in order.
    pub steps: Vec<SidecarMachineStep>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SidecarFuncSummary {
    pub func: String,
    pub noreturn: bool,
    pub will_return: bool,
    pub reads: bool,
    pub writes: bool,
    pub mutates: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct SidecarMachineStep {
    /// The step, as the snake case of `StepKind`.
    pub kind: &'static str,
    /// The functions the step changed, in the section's order.
    pub funcs: Vec<SidecarFuncStep>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SidecarFuncStep {
    /// The whole function after the step.
    pub out: SidecarFuncSnap,
    pub facts: SidecarStepFacts,
}

/// A function of the machine module at one point of the machine stage.
#[derive(Debug, Clone, Serialize)]
pub struct SidecarFuncSnap {
    pub func: String,
    pub func_ref: u32,
    /// The function's IR text, values and blocks named by their ids.
    pub text: String,
    /// The instruction id of each line of each block of `text`, phis and terminators included.
    pub insts: Vec<Vec<u32>>,
}

/// What a step relied on, of the function before it. A value without a fact is unknown, except
/// that a value `demanded_bits` does not list has no bit demanded.
#[derive(Debug, Clone, Serialize)]
pub struct SidecarStepFacts {
    /// `[value, known_zero, known_one]`.
    pub known_bits: Vec<(u32, String, String)>,
    /// `[value, mask]`.
    pub demanded_bits: Option<Vec<(u32, String)>>,
    pub sccp: Option<SidecarSccpFacts>,
    pub finite_loops: Vec<SidecarFiniteLoop>,
    pub gvn: Option<SidecarGvnFacts>,
    pub ranges: Option<SidecarRangeFacts>,
    /// For a `licm` step: the loops it hoisted statements out of, in the order it did.
    pub hoists: Vec<SidecarLoopHoist>,
    /// For a `loop_strength_reduce` step: the address recurrences it made, in the order it did.
    pub strength: Vec<SidecarStrengthFamily>,
    /// For a `load_store` step that changed the function.
    pub load_store: Option<SidecarLoadStoreFacts>,
}

/// The memory accesses of a loop whose addresses `loop_strength_reduce` made one recurrence of: an
/// access with `old_addr` for operand now reads `phi + offset_bytes`, where `phi` is, in each
/// iteration, the integer address `base + const_bytes + coeff_bytes * iv` (`base` is a pointer
/// as its integer address, and a missing base is address zero).
///
/// A value of the step's input is the value before the step; one the step made earlier is its
/// value there.
#[derive(Debug, Clone, Serialize)]
pub struct SidecarStrengthFamily {
    /// The loop's header and latch, blocks of the function before the step.
    pub header: u32,
    pub latch: u32,
    /// A block of the function after the step, which the step may have made.
    pub preheader: u32,
    /// A phi of `header` that takes `init` from `preheader` and `iv + step` from `latch`.
    pub iv: u32,
    pub init: SidecarGvnOperand,
    pub step: i64,
    pub base: Option<SidecarGvnOperand>,
    pub coeff_bytes: i64,
    pub const_bytes: i64,
    /// `coeff_bytes * step`.
    pub step_bytes: i64,
    /// A phi of `header` that takes `init_addr` from `preheader` and `step_value` from `latch`.
    pub phi: u32,
    /// The address of the first iteration, computed in `preheader`.
    pub init_addr: u32,
    /// `phi + step_bytes`, computed in `latch`.
    pub step_value: u32,
    pub users: Vec<SidecarStrengthUser>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SidecarStrengthUser {
    pub inst: u32,
    /// Its address operand before the step.
    pub old_addr: u32,
    /// Its address operand after the step is `phi + offset_bytes`.
    pub offset_bytes: i64,
}

/// What a `load_store` step removed, in the order it did, of the function before it. It makes no
/// instruction or value.
#[derive(Debug, Clone, Serialize)]
pub struct SidecarLoadStoreFacts {
    /// The loads whose result a value replaced.
    pub forwarded: Vec<SidecarForwardedLoad>,
    pub removed_stores: Vec<SidecarRemovedStore>,
    /// The instructions the removal of dead allocations took, in the order of the function: each
    /// `evm_malloc`, the address arithmetic derived from it and the stores into it.
    pub dead_mallocs: Vec<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SidecarForwardedLoad {
    pub load: u32,
    /// What replaced the load's result, which may be the result of a load an earlier entry
    /// replaced.
    pub value: SidecarGvnOperand,
    pub source: SidecarAvailSource,
}

/// Where the value a location holds came from: the last access of the location, on the way to the
/// instruction, that made it available.
#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SidecarAvailSource {
    /// A store of the value earlier in the block.
    Store(u32),
    /// A load earlier in the block, whose result is the value.
    Load(u32),
    /// The block's entry: the value was available there on every path.
    Entry,
}

#[derive(Debug, Clone, Serialize)]
pub struct SidecarRemovedStore {
    pub inst: u32,
    pub why: SidecarStoreRemoval,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SidecarStoreRemoval {
    /// It wrote what its location already held: `value`, from `source`.
    Redundant {
        value: SidecarGvnOperand,
        source: SidecarAvailSource,
    },
    /// Nothing reads what it wrote before the location is written again or no longer matters.
    Dead,
}

impl From<AvailSource> for SidecarAvailSource {
    fn from(source: AvailSource) -> Self {
        match source {
            AvailSource::Store(inst) => Self::Store(inst.as_u32()),
            AvailSource::Load(inst) => Self::Load(inst.as_u32()),
            AvailSource::Entry => Self::Entry,
        }
    }
}

impl From<&LoadStoreFacts> for SidecarLoadStoreFacts {
    fn from(facts: &LoadStoreFacts) -> Self {
        Self {
            forwarded: facts
                .forwarded
                .iter()
                .map(|forwarded| SidecarForwardedLoad {
                    load: forwarded.load.as_u32(),
                    value: (&forwarded.value).into(),
                    source: forwarded.source.into(),
                })
                .collect(),
            removed_stores: facts
                .removed_stores
                .iter()
                .map(|removed| SidecarRemovedStore {
                    inst: removed.inst.as_u32(),
                    why: match &removed.why {
                        StoreRemoval::Redundant { value, source } => {
                            SidecarStoreRemoval::Redundant {
                                value: value.into(),
                                source: (*source).into(),
                            }
                        }
                        StoreRemoval::Dead => SidecarStoreRemoval::Dead,
                    },
                })
                .collect(),
            dead_mallocs: facts
                .dead_mallocs
                .iter()
                .map(|inst| inst.as_u32())
                .collect(),
        }
    }
}

/// The statements `licm` moved out of the loop with `header` to its `preheader`.
#[derive(Debug, Clone, Serialize)]
pub struct SidecarLoopHoist {
    /// A block of the function before the step.
    pub header: u32,
    /// A block of the function after the step.
    pub preheader: u32,
    /// The preheader is a block the step made.
    pub created: bool,
    /// In the order moved. The statements keep their ids.
    pub hoisted: Vec<SidecarHoisted>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SidecarHoisted {
    pub inst: u32,
    /// The block of the loop it was in when moved: a block of the function before the step, or
    /// the preheader the hoist of an inner loop made.
    pub from: u32,
    pub why: SidecarHoistReason,
}

/// Why a statement may run in the preheader.
#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SidecarHoistReason {
    /// A read of an object that no write in the loop reaches.
    ObjectRead,
    /// It has no effect, cannot fault and may run on a path that did not run it.
    Speculable,
    /// It has no effect, but may fault or depend on a guard, and the first iteration of every
    /// entry to the loop reaches it.
    FirstIteration,
}

impl From<HoistReason> for SidecarHoistReason {
    fn from(reason: HoistReason) -> Self {
        match reason {
            HoistReason::ObjectRead => Self::ObjectRead,
            HoistReason::Speculable => Self::Speculable,
            HoistReason::FirstIteration => Self::FirstIteration,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SidecarSccpFacts {
    /// `[value, constant]`.
    pub consts: Vec<(u32, String)>,
    /// `[block, slot]`, slots numbered in the order of the terminator's destinations.
    pub dead_edges: Vec<(u32, u32)>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SidecarFiniteLoop {
    pub header: u32,
    pub latch: u32,
    pub iv: u32,
    pub step: u32,
    pub exit: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct SidecarGvnFacts {
    /// `[block, slot]`.
    pub dead_edges: Vec<(u32, u32)>,
    /// `[value, representative]`.
    pub class: Vec<(u32, SidecarGvnOperand)>,
    /// `[block, slot, lhs, rhs]`: `lhs` equals `rhs` once the edge is taken.
    pub preds: Vec<(u32, u32, SidecarGvnOperand, SidecarGvnOperand)>,
    /// The phis the step inserted, of the function after it, in the order inserted.
    pub phis: Vec<SidecarInsertedPhi>,
    /// `[value, phi]`: the step replaced `value` with `phi`, one of `phis`.
    pub value_phis: Vec<(u32, u32)>,
}

/// A phi a `gvn_rewrite` step inserted at the top of `block`, with the term of the step input
/// it stands for there, if GVN's reasoning reduces to one.
#[derive(Debug, Clone, Serialize)]
pub struct SidecarInsertedPhi {
    pub phi: u32,
    pub block: u32,
    pub term: Option<SidecarGvnTerm>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SidecarGvnTerm {
    Value(u32),
    Imm(String),
    /// The operation of instruction `inst` of the step input, on `args` in place of its
    /// operands.
    Inst {
        inst: u32,
        args: Vec<SidecarGvnTerm>,
    },
}

impl From<&GvnTerm> for SidecarGvnTerm {
    fn from(term: &GvnTerm) -> Self {
        match term {
            GvnTerm::Value(value) => Self::Value(value.as_u32()),
            GvnTerm::Imm(imm) => Self::Imm(word(*imm)),
            GvnTerm::Inst { inst, args } => Self::Inst {
                inst: inst.as_u32(),
                args: args.iter().map(Self::from).collect(),
            },
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SidecarGvnOperand {
    Value(u32),
    Imm(String),
}

impl From<&GvnOperand> for SidecarGvnOperand {
    fn from(operand: &GvnOperand) -> Self {
        match *operand {
            GvnOperand::Value(value) => Self::Value(value.as_u32()),
            GvnOperand::Imm(imm) => Self::Imm(word(imm)),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SidecarRangeFacts {
    pub unreachable: Vec<u32>,
    /// `[block, ranges]`, the ranges of values at the block's entry.
    pub entry: Vec<(u32, Vec<SidecarValueRange>)>,
    /// Instruction ids.
    pub guarded_subs: Vec<u32>,
}

/// The value is in both intervals, bounds included; `signed` bounds are signed decimals.
#[derive(Debug, Clone, Serialize)]
pub struct SidecarValueRange {
    pub value: u32,
    pub unsigned: (String, String),
    pub signed: (String, String),
}

/// An immediate as a decimal string of its unsigned value.
fn word(imm: Immediate) -> String {
    imm.as_i256().to_u256().to_string()
}

impl From<&FuncSnap> for SidecarFuncSnap {
    fn from(snap: &FuncSnap) -> Self {
        Self {
            func: snap.func.clone(),
            func_ref: snap.func_ref.as_u32(),
            text: snap.text.clone(),
            insts: snap
                .insts
                .iter()
                .map(|block| block.iter().map(|inst| inst.as_u32()).collect())
                .collect(),
        }
    }
}

impl From<&StepFacts> for SidecarStepFacts {
    fn from(facts: &StepFacts) -> Self {
        let edges = |edges: &[(BlockId, u32)]| {
            edges
                .iter()
                .map(|&(block, slot)| (block.as_u32(), slot))
                .collect()
        };
        Self {
            known_bits: facts
                .known_bits
                .iter()
                .map(|(value, zero, one)| (value.as_u32(), zero.to_string(), one.to_string()))
                .collect(),
            demanded_bits: facts.demanded_bits.as_ref().map(|demanded| {
                demanded
                    .iter()
                    .map(|(value, mask)| (value.as_u32(), mask.to_string()))
                    .collect()
            }),
            sccp: facts.sccp.as_ref().map(|sccp| SidecarSccpFacts {
                consts: sccp
                    .consts
                    .iter()
                    .map(|&(value, imm)| (value.as_u32(), word(imm)))
                    .collect(),
                dead_edges: edges(&sccp.dead_edges),
            }),
            finite_loops: facts
                .finite_loops
                .iter()
                .map(|finite| SidecarFiniteLoop {
                    header: finite.header.as_u32(),
                    latch: finite.latch.as_u32(),
                    iv: finite.iv.as_u32(),
                    step: finite.step.as_u32(),
                    exit: finite.exit.as_u32(),
                })
                .collect(),
            gvn: facts.gvn.as_ref().map(|gvn| SidecarGvnFacts {
                dead_edges: edges(&gvn.dead_edges),
                class: gvn
                    .class
                    .iter()
                    .map(|(value, rep)| (value.as_u32(), rep.into()))
                    .collect(),
                preds: gvn
                    .preds
                    .iter()
                    .map(|(block, slot, lhs, rhs)| (block.as_u32(), *slot, lhs.into(), rhs.into()))
                    .collect(),
                phis: gvn
                    .phis
                    .iter()
                    .map(|inserted| SidecarInsertedPhi {
                        phi: inserted.phi.as_u32(),
                        block: inserted.block.as_u32(),
                        term: inserted.term.as_ref().map(SidecarGvnTerm::from),
                    })
                    .collect(),
                value_phis: gvn
                    .value_phis
                    .iter()
                    .map(|(value, phi)| (value.as_u32(), phi.as_u32()))
                    .collect(),
            }),
            hoists: facts
                .hoists
                .iter()
                .map(|hoist| SidecarLoopHoist {
                    header: hoist.header.as_u32(),
                    preheader: hoist.preheader.as_u32(),
                    created: hoist.created,
                    hoisted: hoist
                        .hoisted
                        .iter()
                        .map(|hoisted| SidecarHoisted {
                            inst: hoisted.inst.as_u32(),
                            from: hoisted.from.as_u32(),
                            why: hoisted.why.into(),
                        })
                        .collect(),
                })
                .collect(),
            strength: facts
                .strength
                .iter()
                .map(|family| SidecarStrengthFamily {
                    header: family.header.as_u32(),
                    latch: family.latch.as_u32(),
                    preheader: family.preheader.as_u32(),
                    iv: family.iv.as_u32(),
                    init: (&family.init).into(),
                    step: family.step,
                    base: family.base.as_ref().map(Into::into),
                    coeff_bytes: family.coeff_bytes,
                    const_bytes: family.const_bytes,
                    step_bytes: family.step_bytes,
                    phi: family.phi.as_u32(),
                    init_addr: family.init_addr.as_u32(),
                    step_value: family.step_value.as_u32(),
                    users: family
                        .users
                        .iter()
                        .map(|user| SidecarStrengthUser {
                            inst: user.inst.as_u32(),
                            old_addr: user.old_addr.as_u32(),
                            offset_bytes: user.offset_bytes,
                        })
                        .collect(),
                })
                .collect(),
            load_store: facts.load_store.as_ref().map(Into::into),
            ranges: facts.ranges.as_ref().map(|ranges| SidecarRangeFacts {
                unreachable: ranges
                    .unreachable
                    .iter()
                    .map(|block| block.as_u32())
                    .collect(),
                entry: ranges
                    .entry
                    .iter()
                    .map(|(block, env)| {
                        let env = env
                            .iter()
                            .map(|range| SidecarValueRange {
                                value: range.value.as_u32(),
                                unsigned: (
                                    range.unsigned.0.to_string(),
                                    range.unsigned.1.to_string(),
                                ),
                                signed: (range.signed.0.to_string(), range.signed.1.to_string()),
                            })
                            .collect();
                        (block.as_u32(), env)
                    })
                    .collect(),
                guarded_subs: ranges
                    .guarded_subs
                    .iter()
                    .map(|inst| inst.as_u32())
                    .collect(),
            }),
        }
    }
}

fn profile_name(profile: LateCleanupProfile) -> &'static str {
    match profile {
        LateCleanupProfile::Off => "off",
        LateCleanupProfile::Speed => "speed",
        LateCleanupProfile::Size => "size",
    }
}

fn pass_name(kind: MachinePassKind) -> &'static str {
    match kind {
        MachinePassKind::CfgCleanup => "cfg_cleanup",
        MachinePassKind::BranchCanonicalize => "branch_canonicalize",
        MachinePassKind::ScalarCanonicalize => "scalar_canonicalize",
        MachinePassKind::KnownBitsSimplify => "known_bits_simplify",
        MachinePassKind::Sccp => "sccp",
        MachinePassKind::Gvn => "gvn",
        MachinePassKind::Adce => "adce",
        MachinePassKind::LowerSwitches => "lower_switches",
        MachinePassKind::BranchConditions => "branch_conditions",
        MachinePassKind::CoalesceCopies => "coalesce_copies",
        MachinePassKind::ConstrefSpecialize => "constref_specialize",
        MachinePassKind::ConstData => "const_data",
        MachinePassKind::ObjectCombine => "object_combine",
        MachinePassKind::ObjOutParam => "obj_out_param",
        MachinePassKind::ObjByvalAbi => "obj_byval_abi",
        MachinePassKind::ObjAbiElide => "obj_abi_elide",
        MachinePassKind::ObjLoadStore => "obj_load_store",
        MachinePassKind::ObjLower => "obj_lower",
        MachinePassKind::ExpandAbi => "expand_abi",
        MachinePassKind::PruneFuncs => "prune_funcs",
        MachinePassKind::EvmLegalize => "evm_legalize",
        MachinePassKind::EvmLegalizeAdce => "evm_legalize_adce",
        MachinePassKind::EvmLegalizeCfgCleanup => "evm_legalize_cfg_cleanup",
        MachinePassKind::PostEvmLegalizeCfgCleanup => "post_evm_legalize_cfg_cleanup",
        MachinePassKind::AggregateCombine => "aggregate_combine",
        MachinePassKind::AggregateScalarize => "aggregate_scalarize",
        MachinePassKind::UniformConstArg => "uniform_const_arg",
        MachinePassKind::DeadArgElim => "dead_arg_elim",
        MachinePassKind::ForwardedRetElim => "forwarded_ret_elim",
        MachinePassKind::DeadRetElim => "dead_ret_elim",
        MachinePassKind::Licm => "licm",
        MachinePassKind::LoadStore => "load_store",
        MachinePassKind::CheckedArithElim => "checked_arith_elim",
        MachinePassKind::MergeIndexChecks => "merge_index_checks",
        MachinePassKind::RangeBranchSimplify => "range_branch_simplify",
        MachinePassKind::LoopStrengthReduce => "loop_strength_reduce",
        MachinePassKind::PostValidatePrune => "post_validate_prune",
        MachinePassKind::LegalizeEdgeSplit => "legalize_edge_split",
        MachinePassKind::MemLegalize => "mem_legalize",
        MachinePassKind::MemCleanup => "mem_cleanup",
        MachinePassKind::DeadAllocaTrees => "dead_alloca_trees",
        MachinePassKind::ReuseTerminalWordBuffers => "reuse_terminal_word_buffers",
        MachinePassKind::FoldFresh => "fold_fresh",
        MachinePassKind::KeccakWords => "keccak_words",
        MachinePassKind::PromoteMallocs => "promote_mallocs",
        MachinePassKind::UnitErasure => "unit_erasure",
        MachinePassKind::EdgeSplit => "edge_split",
        MachinePassKind::Inline => "inline",
        MachinePassKind::DeadFuncElim => "dead_func_elim",
        MachinePassKind::PromoteObjectArgs => "promote_object_args",
        MachinePassKind::ObjectLoadStore => "object_load_store",
        MachinePassKind::JumpThread => "jump_thread",
        MachinePassKind::LoopRotate => "loop_rotate",
        MachinePassKind::LoopUnrollSmall => "loop_unroll_small",
        MachinePassKind::CodeSink => "code_sink",
        MachinePassKind::BitScan => "bit_scan",
    }
}

fn step_name(kind: StepKind) -> &'static str {
    match kind {
        StepKind::CfgCleanup => "cfg_cleanup",
        StepKind::BranchCanonicalize => "branch_canonicalize",
        StepKind::ScalarCanonicalize => "scalar_canonicalize",
        StepKind::KnownBitsSimplify => "known_bits_simplify",
        StepKind::SccpPrune => "sccp_prune",
        StepKind::SccpFold => "sccp_fold",
        StepKind::Adce => "adce",
        StepKind::GvnPrune => "gvn_prune",
        StepKind::GvnRewrite => "gvn_rewrite",
        StepKind::LowerSwitches => "lower_switches",
        StepKind::BranchConditions => "branch_conditions",
        StepKind::CoalesceCopies => "coalesce_copies",
        StepKind::ConstrefSpecialize => "constref_specialize",
        StepKind::ConstData => "const_data",
        StepKind::ObjectCombine => "object_combine",
        StepKind::ObjOutParam => "obj_out_param",
        StepKind::ObjByvalAbi => "obj_byval_abi",
        StepKind::ObjAbiElide => "obj_abi_elide",
        StepKind::ObjLoadStore => "obj_load_store",
        StepKind::ObjLower => "obj_lower",
        StepKind::ExpandAbi => "expand_abi",
        StepKind::EvmLegalize => "evm_legalize",
        StepKind::EvmLegalizeAdce => "evm_legalize_adce",
        StepKind::EvmLegalizeCfgCleanup => "evm_legalize_cfg_cleanup",
        StepKind::PostEvmLegalizeCfgCleanup => "post_evm_legalize_cfg_cleanup",
        StepKind::AggregateCombine => "aggregate_combine",
        StepKind::AggregateScalarize => "aggregate_scalarize",
        StepKind::UniformConstArg => "uniform_const_arg",
        StepKind::DeadArgElim => "dead_arg_elim",
        StepKind::ForwardedRetElim => "forwarded_ret_elim",
        StepKind::DeadRetElim => "dead_ret_elim",
        StepKind::Licm => "licm",
        StepKind::LoadStore => "load_store",
        StepKind::CheckedArithElim => "checked_arith_elim",
        StepKind::MergeIndexChecks => "merge_index_checks",
        StepKind::RangeBranchSimplify => "range_branch_simplify",
        StepKind::LoopStrengthReduce => "loop_strength_reduce",
        StepKind::LegalizeEdgeSplit => "legalize_edge_split",
        StepKind::MemLegalize => "mem_legalize",
        StepKind::DeadSlots => "dead_slots",
        StepKind::MemAdce => "mem_adce",
        StepKind::MemCfgCleanup => "mem_cfg_cleanup",
        StepKind::ReuseTerminalWordBuffers => "reuse_terminal_word_buffers",
        StepKind::FoldFresh => "fold_fresh",
        StepKind::KeccakWords => "keccak_words",
        StepKind::PromoteMallocs => "promote_mallocs",
        StepKind::UnitErasure => "unit_erasure",
        StepKind::EdgeSplit => "edge_split",
        StepKind::InlineTrivial => "inline_trivial",
        StepKind::InlineFull => "inline_full",
        StepKind::InlineDiff => "inline_diff",
        StepKind::PromoteObjectArgs => "promote_object_args",
        StepKind::ObjectLoadStore => "object_load_store",
        StepKind::JumpThread => "jump_thread",
        StepKind::LoopRotate => "loop_rotate",
        StepKind::LoopUnrollSmall => "loop_unroll_small",
        StepKind::CodeSink => "code_sink",
        StepKind::BitScan => "bit_scan",
    }
}

fn func_behavior(pass: &MachinePass) -> Option<Vec<SidecarFuncSummary>> {
    pass.func_behavior.as_ref().map(|summaries| {
        summaries
            .iter()
            .map(|summary| SidecarFuncSummary {
                func: summary.func.clone(),
                noreturn: summary.noreturn,
                will_return: summary.will_return,
                reads: summary.reads,
                writes: summary.writes,
                mutates: summary.mutates,
            })
            .collect()
    })
}

fn steps_of(pass: &MachinePass) -> Vec<SidecarMachineStep> {
    pass.steps
        .iter()
        .map(|step| SidecarMachineStep {
            kind: step_name(step.kind),
            funcs: step
                .funcs
                .iter()
                .map(|func| SidecarFuncStep {
                    out: (&func.out).into(),
                    facts: (&func.facts).into(),
                })
                .collect(),
        })
        .collect()
}

impl From<&MachineSteps> for SidecarMachineSteps {
    fn from(steps: &MachineSteps) -> Self {
        Self {
            profile: profile_name(steps.profile),
            lowered: steps.lowered.iter().map(SidecarFuncSnap::from).collect(),
            passes: steps
                .passes
                .iter()
                .map(|pass| SidecarMachinePass {
                    kind: pass_name(pass.kind),
                    func_behavior: func_behavior(pass),
                    steps: steps_of(pass),
                })
                .collect(),
        }
    }
}

impl From<&MachineSteps> for SidecarPreMachineSteps {
    fn from(steps: &MachineSteps) -> Self {
        Self {
            profile: profile_name(steps.profile),
            start_decls: steps
                .decls
                .clone()
                .expect("the record before the machine stage has declarations"),
            lowered: steps.lowered.iter().map(SidecarFuncSnap::from).collect(),
            passes: steps
                .passes
                .iter()
                .map(|pass| SidecarPrePass {
                    kind: pass_name(pass.kind),
                    func_behavior: func_behavior(pass),
                    decls: pass.decls.clone(),
                    added: pass.added.iter().map(SidecarFuncSnap::from).collect(),
                    removed: pass.removed.clone(),
                    steps: steps_of(pass),
                })
                .collect(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SidecarFunc {
    pub name: String,
    pub offset: Option<u32>,
    pub blocks: Vec<SidecarBlock>,
    /// `[source block, lowered block]`: each block of the source IR, in layout order, with the
    /// block of `machine_steps.lowered` lowering made for it.
    pub lowered_blocks: Vec<(u32, u32)>,
    pub spills: Vec<SidecarSpill>,
    pub frame: SidecarFrame,
    pub mallocs: Vec<SidecarMalloc>,
    pub allocas: Vec<SidecarAlloca>,
    /// Each `return` stores back at `0x40` the free pointer the function loaded at entry.
    pub restores_free_ptr: bool,
    pub spill_reserve: SidecarSpillReserve,
}

/// An `alloca`'s `words` words at `loc`, its type's size rounded up to a word.
#[derive(Debug, Clone, Serialize)]
pub struct SidecarAlloca {
    pub value: u32,
    pub loc: SidecarObjLoc,
    pub words: u32,
}

/// A frame word, counted from the arena base: `scratch_abs` (in the scratch overlay) and
/// `stable_abs` (in the stable frame) word `w` is at `arena_base + 32 * w`; `stable_frame` is a
/// word of the dynamic frame.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SidecarObjLoc {
    ScratchAbs(u32),
    StableAbs(u32),
    StableFrame(u32),
}

/// The words reserved for the function's spills; `stable` is `None` without an `abs` stable
/// frame.
#[derive(Debug, Clone, Serialize)]
pub struct SidecarSpillReserve {
    pub scratch: SidecarWordRange,
    pub stable: Option<SidecarWordRange>,
}

/// The frame words `[start, start + words)`, frame word `w` being the bytes at
/// `arena_base + 32 * w`.
#[derive(Debug, Clone, Serialize)]
pub struct SidecarWordRange {
    pub start: u32,
    pub words: u32,
}

impl From<WordRange> for SidecarWordRange {
    fn from(range: WordRange) -> Self {
        Self {
            start: range.start,
            words: range.words,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SidecarBlock {
    pub block: u32,
    pub sources: Vec<u32>,
    pub offset: Option<u32>,
    pub alias: Option<u32>,
    /// Top first.
    pub entry_stack: Vec<SidecarSlot>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SidecarSlot {
    Value(u32),
    Imm(String),
    FuncReturn,
    CallReturn,
}

#[derive(Debug, Clone, Serialize)]
pub struct SidecarSpill {
    pub value: u32,
    pub location: SidecarLocation,
    /// The points at which the code stores the value into its location, in emission order:
    /// after its definition, at entry for an argument, and before the terminator of each
    /// predecessor (an edge block, for a critical edge) that gives a phi an operand other than
    /// the phi itself, except where the edge would reload that operand from the phi's own
    /// location. The stack top holds the value stored, a phi's operand on its edge, and the
    /// store may take it off the stack.
    pub stores: Vec<SidecarPoint>,
    /// The points at which the code reloads the value from its location onto the stack, in
    /// emission order. A reload of a phi's operand from the phi's own location, for the phi's
    /// store on the edge, is left out with that store, so a value may have stores and no
    /// reloads. A function without code of its own has no points.
    pub reloads: Vec<SidecarPoint>,
}

/// A point of a function's machine IR at which its code runs the stack allocator's moves.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SidecarPoint {
    /// Function entry, before the entry block's first instruction.
    Entry,
    /// Before the instruction's opcodes: its operands, and for a terminator the moves into its
    /// successors.
    Before { block: u32, index: u32 },
    /// After the instruction's opcodes, where its results are stored.
    After { block: u32, index: u32 },
    /// Before the comparison of case `case` of the `br_table` instruction.
    Case { block: u32, index: u32, case: u32 },
}

impl From<&CodePoint> for SidecarPoint {
    fn from(point: &CodePoint) -> Self {
        match *point {
            CodePoint::Entry => Self::Entry,
            CodePoint::Before { block, index } => Self::Before {
                block: block.as_u32(),
                index,
            },
            CodePoint::After { block, index } => Self::After {
                block: block.as_u32(),
                index,
            },
            CodePoint::Case { block, index, case } => Self::Case {
                block: block.as_u32(),
                index,
                case,
            },
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SidecarLocation {
    Memory(u32),
    Frame(u32),
    Rematerialized,
}

#[derive(Debug, Clone, Serialize)]
pub struct SidecarFrame {
    pub stable: SidecarStable,
    pub scratch_words: u32,
    pub stable_words: u32,
    pub lazy_frame: bool,
    /// `always` or `checked` when the function's entry initializes the dynamic stack pointer.
    pub dyn_sp_entry_init: Option<String>,
    pub dyn_sp_init_calls: u32,
    /// The calls, as block and position in it, around which scratch objects are saved.
    pub call_preserves: Vec<(u32, u32)>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SidecarStable {
    None,
    Abs { base_word: u32 },
    DynamicFrame,
}

#[derive(Debug, Clone, Serialize)]
pub struct SidecarMalloc {
    pub value: u32,
    pub placement: SidecarPlacement,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SidecarPlacement {
    Fixed {
        base: u32,
        /// `terminal`, `program`, `exact_entry` or `private_static`.
        rule: &'static str,
    },
    Heap {
        min_base: u32,
        exact_base: Option<u32>,
        update_free_ptr: bool,
        /// The base is also raised to the dynamic stack pointer at `0x80`.
        needs_dyn_sp_clamp: bool,
        /// A lower bound of the free pointer before the malloc; at least `min_base`, it drops
        /// the raise to `min_base`.
        free_ptr_floor: Option<u32>,
    },
}

#[derive(Debug, Clone, Serialize)]
pub struct SidecarUnit {
    pub name: String,
    pub offset: u32,
    pub size: u32,
}

/// Code that went to `from` goes to `to`.
#[derive(Debug, Clone, Serialize)]
pub struct SidecarRedirect {
    pub from: SidecarLabel,
    pub to: SidecarLabel,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SidecarLabel {
    Block { func: String, block: u32 },
    Func(String),
    Unit(String),
    Inst,
}

impl From<&SectionLowering> for SidecarLowering {
    fn from(lowering: &SectionLowering) -> Self {
        let label = |label: &CodeLabel| match label {
            CodeLabel::Block { func, block } => SidecarLabel::Block {
                func: func.clone(),
                block: block.as_u32(),
            },
            CodeLabel::Func(func) => SidecarLabel::Func(func.clone()),
            CodeLabel::Unit(unit) => SidecarLabel::Unit(unit.clone()),
            CodeLabel::Inst => SidecarLabel::Inst,
        };
        let funcs = lowering
            .funcs
            .iter()
            .map(|func| SidecarFunc {
                name: func.name.clone(),
                offset: func.offset,
                blocks: func
                    .blocks
                    .iter()
                    .map(|block| SidecarBlock {
                        block: block.block.as_u32(),
                        sources: block.sources.iter().map(|source| source.as_u32()).collect(),
                        offset: block.offset,
                        alias: block.alias.map(|alias| alias.as_u32()),
                        entry_stack: block
                            .entry_stack
                            .iter()
                            .map(|slot| match slot {
                                StackSlot::Value(value) => SidecarSlot::Value(value.as_u32()),
                                StackSlot::Imm(imm) => SidecarSlot::Imm(word(*imm)),
                                StackSlot::FuncReturn => SidecarSlot::FuncReturn,
                                StackSlot::CallReturn => SidecarSlot::CallReturn,
                            })
                            .collect(),
                    })
                    .collect(),
                lowered_blocks: func
                    .lowered_blocks
                    .iter()
                    .map(|(source, lowered)| (source.as_u32(), lowered.as_u32()))
                    .collect(),
                spills: func
                    .spills
                    .iter()
                    .map(|spill| SidecarSpill {
                        value: spill.value.as_u32(),
                        location: match spill.location {
                            SpillLocation::Memory(addr) => SidecarLocation::Memory(addr),
                            SpillLocation::Frame(slot) => SidecarLocation::Frame(slot),
                            SpillLocation::Rematerialized => SidecarLocation::Rematerialized,
                        },
                        stores: spill.stores.iter().map(SidecarPoint::from).collect(),
                        reloads: spill.reloads.iter().map(SidecarPoint::from).collect(),
                    })
                    .collect(),
                frame: SidecarFrame {
                    stable: match func.frame.stable {
                        StableLowering::None => SidecarStable::None,
                        StableLowering::Abs { base_word } => SidecarStable::Abs { base_word },
                        StableLowering::DynamicFrame => SidecarStable::DynamicFrame,
                    },
                    scratch_words: func.frame.scratch_words,
                    stable_words: func.frame.stable_words,
                    lazy_frame: func.frame.lazy_frame,
                    dyn_sp_entry_init: func.frame.dyn_sp_entry_init.map(|kind| {
                        match kind {
                            DynSpInitLowering::Always => "always",
                            DynSpInitLowering::Checked => "checked",
                        }
                        .to_string()
                    }),
                    dyn_sp_init_calls: func.frame.dyn_sp_init_calls,
                    call_preserves: func
                        .frame
                        .call_preserves
                        .iter()
                        .map(|(block, position)| (block.as_u32(), *position))
                        .collect(),
                },
                mallocs: func
                    .mallocs
                    .iter()
                    .map(|(value, malloc)| SidecarMalloc {
                        value: value.as_u32(),
                        placement: match *malloc {
                            MallocLowering::Fixed { base, rule } => SidecarPlacement::Fixed {
                                base,
                                rule: match rule {
                                    FixedMallocRule::Terminal => "terminal",
                                    FixedMallocRule::Program => "program",
                                    FixedMallocRule::ExactEntry => "exact_entry",
                                    FixedMallocRule::PrivateStatic => "private_static",
                                },
                            },
                            MallocLowering::Heap {
                                min_base,
                                exact_base,
                                update_free_ptr,
                                needs_dyn_sp_clamp,
                                free_ptr_floor,
                            } => SidecarPlacement::Heap {
                                min_base,
                                exact_base,
                                update_free_ptr,
                                needs_dyn_sp_clamp,
                                free_ptr_floor,
                            },
                        },
                    })
                    .collect(),
                allocas: func
                    .allocas
                    .iter()
                    .map(|(value, alloca)| SidecarAlloca {
                        value: value.as_u32(),
                        loc: match alloca.loc {
                            ObjLocLowering::ScratchAbs(word) => SidecarObjLoc::ScratchAbs(word),
                            ObjLocLowering::StableAbs(word) => SidecarObjLoc::StableAbs(word),
                            ObjLocLowering::StableFrame(word) => SidecarObjLoc::StableFrame(word),
                        },
                        words: alloca.words,
                    })
                    .collect(),
                restores_free_ptr: func.restores_free_ptr,
                spill_reserve: SidecarSpillReserve {
                    scratch: func.spill_reserve.scratch.into(),
                    stable: func.spill_reserve.stable.map(SidecarWordRange::from),
                },
            })
            .collect();
        Self {
            source_ir: lowering.source_ir.clone(),
            machine_ir: lowering.machine_ir.clone(),
            code_size: lowering.code_size,
            arena_base: lowering.arena_base,
            dyn_base: lowering.dyn_base,
            entry_free_ptr: lowering.entry_free_ptr,
            fixed_slot_spills: lowering.fixed_slot_spills,
            funcs,
            units: lowering
                .units
                .iter()
                .map(|(name, offset, size)| SidecarUnit {
                    name: name.clone(),
                    offset: *offset,
                    size: *size,
                })
                .collect(),
            redirects: lowering
                .redirects
                .iter()
                .map(|(from, to)| SidecarRedirect {
                    from: label(from),
                    to: label(to),
                })
                .collect(),
            machine_steps: (&lowering.machine_steps).into(),
            pre_machine_steps: (&lowering.pre_machine_steps).into(),
        }
    }
}

/// A symbol as the IR writes it (`%func`, `$global`, `&embed`, or `.` for the section itself),
/// and the bytes it takes in the section.
#[derive(Debug, Clone, Serialize)]
pub struct SidecarSymbol {
    pub symbol: String,
    pub offset: u32,
    pub size: u32,
}

impl SonatinaSidecar {
    /// The sidecar of `object`, compiled at `profile` to `artifact` from the module whose texts,
    /// before and after the optimizer, are `texts`.
    pub(super) fn new(
        texts: ModuleTexts,
        object: &str,
        profile: &Profile,
        artifact: &ObjectArtifact,
    ) -> Result<Self, LowerError> {
        let sections = artifact
            .sections
            .iter()
            .map(|(name, section)| {
                let lowering = section.lowering.as_ref().ok_or_else(|| {
                    LowerError::Internal(format!(
                        "section `{}` of `{object}` has no lowering record",
                        name.0
                    ))
                })?;
                // The record says which free pointer the entry stores, not that
                // it stores it only while the slot holds zero. Fe declares its
                // fixed memory region, so no section of Fe's shares the slot.
                if lowering.entry_free_ptr_checked {
                    return Err(LowerError::Internal(format!(
                        "section `{}` of `{object}` stores its entry free pointer only while \
                         the slot holds zero, which the sidecar cannot record",
                        name.0
                    )));
                }
                Ok(SidecarSection {
                    name: name.0.to_string(),
                    bytecode: hex::encode(&section.bytes),
                    symbols: lowering
                        .symbols
                        .iter()
                        .map(|(symbol, def)| SidecarSymbol {
                            symbol: symbol.clone(),
                            offset: def.offset,
                            size: def.size,
                        })
                        .collect(),
                    lowering: lowering.into(),
                })
            })
            .collect::<Result<_, LowerError>>()?;
        // The record replays as written: read back from its JSON, as a reader reads it. The
        // sidecar keeps that JSON as it is, which the pretty printing of the rest would make about
        // four times as large.
        let module_steps = serde_json::to_string(&SidecarModuleSteps::from(&texts.module_steps))
            .and_then(RawValue::from_string)
            .map_err(|error| error.to_string())
            .and_then(|json| {
                let read = serde_json::from_str::<SidecarModuleSteps>(json.get())
                    .map_err(|error| error.to_string())?;
                ModuleSteps::try_from(read)?
                    .check(&texts.unoptimized, &texts.optimized)
                    .map_err(|error| error.to_string())?;
                Ok(json)
            })
            .map_err(|error| {
                LowerError::Internal(format!(
                    "the module optimizer's record of `{object}` does not replay: {error}"
                ))
            })?;
        Ok(Self {
            version: SIDECAR_VERSION,
            object: object.to_string(),
            profile: profile.into(),
            ir: texts.optimized,
            ir_unoptimized: texts.unoptimized,
            sections,
            module_steps,
        })
    }
}

/// The sidecar of each root object of `package`, compiled as its bytecode is.
fn emit_runtime_package_sonatina_sidecar(
    db: &DriverDataBase,
    package: &RuntimePackage<'_>,
    optimization: Optimization,
) -> Result<BTreeMap<String, SonatinaSidecar>, LowerError> {
    ensure_runtime_package_has_roots(db, package, "Sonatina sidecar")?;
    // Observability gives the symbol tables; it does not change the bytes.
    let mut compiler = IsolatedObjectCompiler {
        db,
        package,
        optimization,
        emit_observability: true,
        compiled: HashMap::new(),
        trace_owner: None,
        trace_facts: BTreeMap::new(),
        sidecars: Some(HashMap::new()),
        link2: None,
    };
    let roots: Vec<_> = package
        .root_objects(db)
        .iter()
        .map(|object| object.name(db).clone())
        .collect();
    compiler.compile(&roots)?;
    let mut sidecars = compiler.sidecars.unwrap_or_default();
    roots
        .into_iter()
        .map(|name| {
            let sidecar = sidecars.remove(&name).ok_or_else(|| {
                LowerError::Internal(format!("no sidecar for compiled object `{name}`"))
            })?;
            Ok((name, sidecar))
        })
        .collect()
}

pub fn emit_module_sonatina_sidecar(
    db: &DriverDataBase,
    top_mod: TopLevelMod<'_>,
    optimization: impl Into<Optimization>,
    contract: Option<&str>,
) -> Result<BTreeMap<String, SonatinaSidecar>, LowerError> {
    let optimization = optimization.into();
    let package = build_runtime_package(db, top_mod)?;
    let package = select_runtime_package_contract(db, package, contract)?;
    emit_runtime_package_sonatina_sidecar(db, &package, optimization)
}

pub fn emit_ingot_sonatina_sidecar(
    db: &DriverDataBase,
    ingot: Ingot<'_>,
    optimization: impl Into<Optimization>,
    contract: Option<&str>,
) -> Result<BTreeMap<String, SonatinaSidecar>, LowerError> {
    let optimization = optimization.into();
    let mut sidecars = BTreeMap::new();
    for package in select_ingot_runtime_packages(db, ingot, contract)? {
        for (name, sidecar) in emit_runtime_package_sonatina_sidecar(db, &package, optimization)? {
            if sidecars.insert(name.clone(), sidecar).is_some() {
                return Err(LowerError::Internal(format!(
                    "duplicate root object `{name}` across ingot modules"
                )));
            }
        }
    }
    Ok(sidecars)
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use sonatina_codegen::object::lowering::{
        ForwardedLoad, Hoisted, LoopHoist, RemovedStore, StrengthFamily, StrengthUser,
    };
    use sonatina_ir::{Immediate, InstId, ValueId};

    use super::*;

    /// The record of the module optimizer: edits and facts for a step not of the inliner, the
    /// call alone, positional, for an inline step; it reads back as written but for the facts.
    #[test]
    fn writes_the_module_steps_compactly() {
        let pass = |kind, steps| ModulePass {
            kind,
            decls: None,
            added: Vec::new(),
            removed: Vec::new(),
            steps,
        };
        let step = |kind, edits, inline| ModuleStep {
            kind,
            funcs: vec![ModuleFuncStep {
                func: "f".to_string(),
                edits,
                inline,
                facts: StepFacts::default(),
            }],
        };
        let site = InlineSite {
            callee: "g".to_string(),
            block: BlockId(1),
            index: 2,
            shape: InlineShape::Full,
            blocks: vec![IdRun {
                callee: 0,
                caller: 7,
                len: 3,
            }],
            values: vec![IdRun {
                callee: 1,
                caller: 20,
                len: 2,
            }],
            cont: Some(BlockId(6)),
            returns: vec![BlockId(1), BlockId(2)],
            results: vec!["v22".to_string()],
        };
        let edit = LineEdit {
            start: 1,
            removed: 2,
            inserted: "        jump block3;\n".to_string(),
        };
        let steps = ModuleSteps {
            passes: vec![
                pass(
                    MachinePassKind::CfgCleanup,
                    vec![step(StepKind::CfgCleanup, vec![edit], None)],
                ),
                pass(
                    MachinePassKind::Inline,
                    vec![step(StepKind::InlineFull, Vec::new(), Some(site))],
                ),
            ],
        };
        let json = serde_json::to_value(SidecarModuleSteps::from(&steps)).unwrap();
        assert_eq!(
            json["passes"][1],
            json!({"kind": "inline", "decls": null, "added": [], "removed": [], "steps": [
                {"kind": "inline_full", "funcs": [{"func": "f", "inline":
                    ["g", 1, 2, "full", [[0, 7, 3]], [[1, 20, 2]], 6, [1, 2], ["v22"]]}]}]})
        );
        let changed = &json["passes"][0]["steps"][0]["funcs"][0];
        assert_eq!(changed["edits"], json!([[1, 2, "        jump block3;\n"]]));
        assert!(changed["facts"].is_object() && changed.get("inline").is_none());
        let read: SidecarModuleSteps = serde_json::from_value(json).unwrap();
        assert_eq!(ModuleSteps::try_from(read), Ok(steps));
    }

    #[test]
    fn records_the_whole_profile() {
        let json = |profile: &Profile| serde_json::to_value(SidecarProfile::from(profile)).unwrap();
        let verified = json(&Profile::verified(SonatinaOptLevel::O1));
        let keys: Vec<_> = verified.as_object().unwrap().keys().cloned().collect();
        let mut expected = vec![
            "name",
            "level",
            "module",
            "passes",
            "late_cleanup",
            "stackify_search",
            "immediates",
            "constref_specialization",
            "object_combine",
            "object_abi_cleanup",
            "aggregate_cleanup",
            "post_legalize_cfg_cleanup",
            "raw_memory_cleanup",
            "malloc_promotion",
            "free_ptr_restore",
            "machine_round",
            "fallthrough_layout",
            "late_block_merge",
            "section_merge",
        ];
        expected.sort_unstable();
        assert_eq!(keys, expected);
        assert_eq!(verified["name"], "verified");
        assert_eq!(verified["level"], "O1");
        assert_eq!(
            verified["passes"],
            json!({
                "return_data_size_bound": false,
                "object_module_facts": false,
                "scalarize_module_facts": false,
                "sccp_removes_dead_calls": false,
                "gvn_merges_calls": false,
                "gvn_merges_object_reads": false,
                "object_noalias_roots": false,
                "calldata_size_bound": u64::MAX,
                "code_size_bound": u64::MAX,
                "ext_code_size_bound": null,
                "msize_bound": null,
            })
        );
        assert_eq!(verified["late_cleanup"], "speed");
        assert_eq!(verified["stackify_search"], "greedy_wide");
        assert_eq!(verified["immediates"], "gas");
        assert_eq!(verified["module"]["inliner"].as_object().unwrap().len(), 37);
        assert_eq!(verified["module"]["keep_tail_callee_args"], false);
        let steps = verified["module"]["steps"].as_array().unwrap();
        assert_eq!(steps[0], json!({"kind": "inline", "passes": []}));
        assert!(
            steps
                .iter()
                .all(|step| step["kind"] != "promote_object_args")
        );
        assert!(steps.iter().any(|step| {
            step["passes"]
                .as_array()
                .unwrap()
                .contains(&json!("cfg_cleanup"))
        }));

        assert_eq!(
            json(&SonatinaOptLevel::O1.profile())["passes"],
            json!({
                "return_data_size_bound": true,
                "object_module_facts": true,
                "scalarize_module_facts": true,
                "sccp_removes_dead_calls": true,
                "gvn_merges_calls": true,
                "gvn_merges_object_reads": true,
                "object_noalias_roots": true,
                "calldata_size_bound": 4611686018427387903u64,
                "code_size_bound": 4611686018427387903u64,
                "ext_code_size_bound": 4611686018427387903u64,
                "msize_bound": 4611686018427387903u64,
            })
        );

        let o0 = json(&SonatinaOptLevel::O0.profile());
        assert_eq!(o0["name"], "O0");
        assert_eq!(o0["module"]["steps"], json!([]));
        assert_eq!(o0["late_cleanup"], "off");
        assert_eq!(o0["post_legalize_cfg_cleanup"], true);
        assert_eq!(o0["machine_round"], false);
    }

    #[test]
    fn lists_the_statements_licm_hoisted() {
        let hoisted = |inst, from, why| Hoisted {
            inst: InstId(inst),
            from: BlockId(from),
            why,
        };
        let facts = StepFacts {
            hoists: vec![
                LoopHoist {
                    header: BlockId(3),
                    preheader: BlockId(0),
                    created: false,
                    hoisted: vec![hoisted(7, 5, HoistReason::Speculable)],
                },
                LoopHoist {
                    header: BlockId(56),
                    preheader: BlockId(1109),
                    created: true,
                    hoisted: vec![
                        hoisted(12, 178, HoistReason::ObjectRead),
                        hoisted(13, 178, HoistReason::FirstIteration),
                    ],
                },
            ],
            ..StepFacts::default()
        };
        let json = serde_json::to_value(SidecarStepFacts::from(&facts)).unwrap();
        assert_eq!(
            json["hoists"],
            json!([
                {"header": 3, "preheader": 0, "created": false, "hoisted": [
                    {"inst": 7, "from": 5, "why": "speculable"}]},
                {"header": 56, "preheader": 1109, "created": true, "hoisted": [
                    {"inst": 12, "from": 178, "why": "object_read"},
                    {"inst": 13, "from": 178, "why": "first_iteration"}]},
            ])
        );
        assert_eq!(
            serde_json::to_value(SidecarStepFacts::from(&StepFacts::default())).unwrap()["hoists"],
            json!([])
        );
    }

    #[test]
    fn lists_the_recurrences_loop_strength_reduce_made() {
        let facts = StepFacts {
            strength: vec![StrengthFamily {
                header: BlockId(3),
                latch: BlockId(3),
                preheader: BlockId(0),
                iv: ValueId(45),
                init: GvnOperand::Imm(Immediate::zero(sonatina_ir::Type::I256)),
                step: 1,
                base: Some(GvnOperand::Value(ValueId(59))),
                coeff_bytes: -32,
                const_bytes: 224,
                step_bytes: -32,
                phi: ValueId(95),
                init_addr: ValueId(94),
                step_value: ValueId(96),
                users: vec![StrengthUser {
                    inst: InstId(30),
                    old_addr: ValueId(29),
                    offset_bytes: 0,
                }],
            }],
            ..StepFacts::default()
        };
        let json = serde_json::to_value(SidecarStepFacts::from(&facts)).unwrap();
        assert_eq!(
            json["strength"],
            json!([{
                "header": 3, "latch": 3, "preheader": 0, "iv": 45, "init": {"imm": "0"},
                "step": 1, "base": {"value": 59}, "coeff_bytes": -32, "const_bytes": 224,
                "step_bytes": -32, "phi": 95, "init_addr": 94, "step_value": 96,
                "users": [{"inst": 30, "old_addr": 29, "offset_bytes": 0}]
            }])
        );
    }

    #[test]
    fn lists_what_load_store_removed() {
        let facts = StepFacts {
            load_store: Some(LoadStoreFacts {
                forwarded: vec![
                    ForwardedLoad {
                        load: InstId(7),
                        value: GvnOperand::Value(ValueId(3)),
                        source: AvailSource::Store(InstId(5)),
                    },
                    ForwardedLoad {
                        load: InstId(9),
                        value: GvnOperand::Imm(Immediate::zero(sonatina_ir::Type::I256)),
                        source: AvailSource::Entry,
                    },
                ],
                removed_stores: vec![
                    RemovedStore {
                        inst: InstId(5),
                        why: StoreRemoval::Dead,
                    },
                    RemovedStore {
                        inst: InstId(11),
                        why: StoreRemoval::Redundant {
                            value: GvnOperand::Value(ValueId(4)),
                            source: AvailSource::Load(InstId(2)),
                        },
                    },
                ],
                dead_mallocs: vec![InstId(1), InstId(2)],
            }),
            ..StepFacts::default()
        };
        let json = serde_json::to_value(SidecarStepFacts::from(&facts)).unwrap();
        assert_eq!(
            json["load_store"],
            json!({
                "forwarded": [
                    {"load": 7, "value": {"value": 3}, "source": {"store": 5}},
                    {"load": 9, "value": {"imm": "0"}, "source": "entry"},
                ],
                "removed_stores": [
                    {"inst": 5, "why": "dead"},
                    {"inst": 11, "why": {"redundant": {"value": {"value": 4}, "source": {"load": 2}}}},
                ],
                "dead_mallocs": [1, 2],
            })
        );
        assert_eq!(
            serde_json::to_value(SidecarStepFacts::from(&StepFacts::default())).unwrap()["load_store"],
            json!(null)
        );
    }
}
