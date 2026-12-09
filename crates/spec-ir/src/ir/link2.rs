//! The link-2 record of a contract (`fe build --emit link2`,
//! `<Contract>.link2.json`): for each function of the module Fe hands to
//! Sonatina (`ir_unoptimized` of the sidecar), the plan that fixes what its
//! lowering chose (the proof's `Fe.Link2.FnRec`), and for each body lowered,
//! that body after folding and the cut, with its folds and executable control
//! flow. The plans name the values, roots, statements and blocks of those
//! bodies, and the module text's values and blocks.

use cranelift_entity::EntityRef;
use hir::{
    analysis::{
        semantic::{
            ExecutableBlock, NBlockId, NExpr, NStatementKind, NValueDefinition, NValueId,
            NormalizedBody, SemanticInstance, normalize_runtime_semantic_body,
            normalize_semantic_body, semantic_executable_control_flow,
        },
        ty::{
            AddressSpace,
            ty_check::{BodyOwner, LocalBinding},
        },
    },
    hir_def::Contract,
};
use mir::{
    RuntimeClass,
    instance::RuntimeInstanceSource,
    runtime::{
        NSite, RBlockSite, RLocalId, RefKind, RefView, RuntimeBody, RuntimeCarrier,
        RuntimeLocalRoot, RuntimeSyntheticSpec, ScalarClass, ScalarRepr, ScalarRole,
        link2::{LoweredFunction, LoweredStmt, UHelper, UPosition, UValue, runtime_param_bindings},
    },
};
use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::{Value, json};

use super::{BodyWriter, IrExport, arm_pats};
use crate::{Unsupported, arg_position, arm_names, effect_input};

/// The version of the format [`export_link2`] writes. A change to the format
/// changes it.
pub const LINK2_VERSION: u32 = 3;

/// The link-2 record of `contract`, whose module's functions lowering emitted
/// `functions` for (`codegen::emit_module_link2_lowering`). Bodies and
/// functions are named by their spec IR keys; a body the spec IR does not
/// serialize keeps its key and says so.
pub fn export_link2<'db>(
    db: &'db dyn mir::MirDb,
    contract: Contract<'db>,
    functions: &[LoweredFunction<'db>],
) -> Value {
    let mut ir = IrExport::new(db, contract);
    let spec_ir_error = ir.export().err().map(|error| error.0);
    let mut writer = Link2Writer {
        ir,
        bodies: Vec::new(),
        runtime: FxHashMap::default(),
    };
    let plans: Vec<_> = functions
        .iter()
        .map(|function| writer.plan(function))
        .collect();
    json!({
        "version": LINK2_VERSION,
        "object": contract.name(db).to_opt().map(|name| name.data(db).to_string()),
        "specIrError": spec_ir_error,
        "bodies": writer.bodies,
        "plans": plans,
    })
}

struct Link2Writer<'db> {
    ir: IrExport<'db>,
    bodies: Vec<Value>,
    /// The body runtime lowering lowers, of each instance written so far.
    runtime: FxHashMap<SemanticInstance<'db>, Option<NormalizedBody<'db>>>,
}

impl<'db> Link2Writer<'db> {
    /// The key of `instance`: the spec IR's, and whether the spec IR
    /// serializes the instance.
    fn key(&mut self, instance: SemanticInstance<'db>) -> (String, bool) {
        let key = instance.key(self.ir.db);
        match self.ir.func_ids.get(&key) {
            Some((name, _)) => (name.clone(), true),
            None => match self.ir.keys.func_key(key) {
                Ok((name, _)) => (name, false),
                Err(error) => (error.0, false),
            },
        }
    }

    /// The body runtime lowering lowers for `instance`, with its entry in
    /// the record's bodies on first use.
    fn runtime_body(&mut self, instance: SemanticInstance<'db>) -> Option<NormalizedBody<'db>> {
        if let Some(body) = self.runtime.get(&instance) {
            return body.clone();
        }
        let db = self.ir.db;
        // Recomputed as `RuntimeSemanticBody::admitted` computes it: the folded
        // body, cut to the control flow that executes. C1
        // (`fork/runtime-body-result`, Fe PR #2125) makes this read the value
        // MIR lowered.
        let executable = semantic_executable_control_flow(db, instance);
        let runtime = normalize_runtime_semantic_body(db, instance)
            .ok()
            .zip(executable)
            .map(|(artifacts, executable)| {
                let mut body = artifacts.body;
                executable.restrict(&mut body);
                body
            });
        let checked = normalize_semantic_body(db, instance)
            .ok()
            .map(|artifacts| artifacts.body);
        let (key, exported) = self.key(instance);
        let mut entry = json!({ "key": key, "exported": exported });
        if let (Some(runtime), Some(checked), Some(executable)) = (&runtime, &checked, executable) {
            match (
                self.write(instance, runtime, true),
                self.write(instance, checked, false),
            ) {
                (Ok(runtime_json), Ok(checked_json)) => {
                    // Statements of the two bodies that name one raw statement, by
                    // block (`ExecutableControlFlow`: normalization keeps blocks).
                    let pairs: Vec<_> = runtime
                        .blocks
                        .iter()
                        .zip(&checked.blocks)
                        .enumerate()
                        .flat_map(|(block, (runtime, checked))| {
                            runtime.statements.iter().enumerate().filter_map(
                                move |(at, statement)| {
                                    let source = statement.source?;
                                    let paired = checked
                                        .statements
                                        .iter()
                                        .position(|other| other.source == Some(source))?;
                                    Some((block, at, paired))
                                },
                            )
                        })
                        .collect();
                    // A fold leaves its statement's identity and makes its
                    // expression a constant.
                    let folds: Vec<_> = pairs
                        .iter()
                        .filter(|&&(block, at, paired)| {
                            matches!(
                                runtime.blocks[block].statements[at].kind,
                                NStatementKind::Define {
                                    expr: NExpr::Const(_),
                                    ..
                                }
                            ) && matches!(
                                &checked.blocks[block].statements[paired].kind,
                                NStatementKind::Define { expr, .. }
                                    if !matches!(expr, NExpr::Const(_))
                            )
                        })
                        .map(|&(block, at, paired)| {
                            let expr = |body: &Value, at: usize| {
                                body["blocks"][block]["statements"][at]["kind"]["define"]["expr"]
                                    .clone()
                            };
                            json!({
                                "statement": runtime.blocks[block].statements[at].id.index(),
                                "checked": checked.blocks[block].statements[paired].id.index(),
                                "expr": expr(&checked_json, paired),
                                "value": expr(&runtime_json, at),
                            })
                        })
                        .collect();
                    let named = |block: usize, raw| {
                        runtime.blocks[block]
                            .statements
                            .iter()
                            .find(|statement| statement.source == Some(raw))
                            .map(|statement| statement.id.index())
                    };
                    let flow: Vec<_> = executable
                        .0
                        .iter()
                        .enumerate()
                        .map(|(block, executable)| match executable {
                            ExecutableBlock::Unreachable => json!("unreachable"),
                            ExecutableBlock::Diverges(call) => {
                                json!({ "diverges": { "statement": named(block, *call) } })
                            }
                            ExecutableBlock::TrapsAfter(anchor) => json!({ "trapsAfter": {
                                "statement": anchor.and_then(|anchor| named(block, anchor)),
                            }}),
                            ExecutableBlock::Continues(feasible) => {
                                json!({ "continues": feasible })
                            }
                        })
                        .collect();
                    entry["body"] = runtime_json;
                    entry["trap"] = json!(
                        (runtime.blocks.len() > executable.0.len()).then_some(executable.0.len())
                    );
                    entry["executable"] = json!(flow);
                    entry["folds"] = json!(folds);
                    entry["correspondence"] = json!(
                        pairs
                            .iter()
                            .map(|&(block, at, paired)| [
                                runtime.blocks[block].statements[at].id.index(),
                                checked.blocks[block].statements[paired].id.index(),
                            ])
                            .collect::<Vec<_>>()
                    );
                }
                (Err(error), _) | (_, Err(error)) => entry["error"] = json!(error.0),
            }
        } else {
            entry["error"] = json!("the body does not normalize");
        }
        self.bodies.push(entry);
        self.runtime.insert(instance, runtime.clone());
        runtime
    }

    /// `body`, a normalization of `instance`, in the spec IR's format.
    fn write(
        &mut self,
        instance: SemanticInstance<'db>,
        body: &NormalizedBody<'db>,
        runtime: bool,
    ) -> Result<Value, Unsupported> {
        let outer = std::mem::replace(&mut self.ir.scope, instance);
        let written = BodyWriter {
            ir: &mut self.ir,
            body,
            runtime,
        }
        .write();
        self.ir.scope = outer;
        written
    }

    /// The plan of the function lowering emitted `function` for.
    fn plan(&mut self, function: &LoweredFunction<'db>) -> Value {
        let db = self.ir.mir;
        let body = function.instance.body(db);
        let mut gaps = Vec::new();
        let mut plan = json!({
            "symbol": function.symbol,
            "params": [],
            "ret": body.signature.ret.as_ref().map_or(json!("erased"), |ret| class(ret, &mut gaps)),
            "prologue": [],
            "paramStores": [],
            "blocks": [],
            "edges": [],
            "sides": [],
            "helpers": function.helpers.iter().map(|(block, helper)| json!({
                "u": block,
                "kind": match helper {
                    UHelper::Panic(code) => json!({ "panic": code }),
                    UHelper::EmptyRevert => json!("emptyRevert"),
                },
            })).collect::<Vec<_>>(),
            "values": [],
            "elided": [],
            "roots": [],
            "stmts": [],
            "terms": [],
            "phis": [],
            "coercions": [],
        });
        let semantic = match function.instance.key(db).source(db) {
            RuntimeInstanceSource::Semantic(semantic) => semantic,
            RuntimeInstanceSource::Synthetic(synthetic) => {
                let origin = match synthetic.spec(db) {
                    RuntimeSyntheticSpec::ContractInitRoot { .. } => json!("initRoot"),
                    RuntimeSyntheticSpec::ContractInitAbi { plan } => {
                        json!({ "initAbi": { "userInit": plan.user_init.is_some() } })
                    }
                    RuntimeSyntheticSpec::ContractRuntimeRoot { .. } => json!("runtimeRoot"),
                    RuntimeSyntheticSpec::ContractRecvAbi { plan } => {
                        json!({ "recvAbi": { "arm": self.arm(plan.user_recv) } })
                    }
                    _ => {
                        gaps.push(json!({ "kind": "synthetic" }));
                        json!("other")
                    }
                };
                plan["origin"] = json!({ "synthetic": origin });
                plan["gaps"] = json!(gaps);
                return plan;
            }
        };
        let key = semantic.key(db);
        let (name, exported) = self.key(semantic);
        if !exported {
            gaps.push(json!({ "kind": "notExported" }));
        }
        let pats = arm_pats(db, key);
        let input = |binding: &LocalBinding<'db>| match *binding {
            LocalBinding::Param { idx, .. } => Some(json!({ "param": idx })),
            LocalBinding::EffectParam { .. } => {
                Some(json!({ "effect": effect_input(Some(*binding))? }))
            }
            LocalBinding::Local { .. } => {
                Some(json!({ "param": arg_position(Some(*binding), &pats)? }))
            }
            LocalBinding::ParamPart { .. } => None,
        };
        let bindings = runtime_param_bindings(db, semantic);
        let key_params = function.instance.key(db).params(db);
        // The class of each argument a caller passes the body, erased ones
        // included.
        let arguments = if pats.is_empty() {
            key.typed_body(db).input_bindings().len()
        } else {
            pats.len()
        };
        let origin_params: Vec<_> = (0..arguments)
            .map(|argument| {
                bindings
                    .iter()
                    .position(|binding| input(binding) == Some(json!({ "param": argument })))
                    .and_then(|position| key_params.get(position))
                    .map_or(json!("erased"), |param| class(param, &mut gaps))
            })
            .collect();
        plan["origin"] = json!({ "body": {
            "key": name,
            "params": origin_params,
            "unwinds": function.instance.key(db).unwinds(db),
        }});
        plan["params"] = json!(
            body.signature
                .params
                .iter()
                .enumerate()
                .map(|(index, param)| {
                    let input = bindings.get(index).and_then(input).unwrap_or_else(|| {
                        gaps.push(json!({
                            "kind": if index < bindings.len() { "paramPart" } else { "haltRecord" },
                        }));
                        Value::Null
                    });
                    json!({ "input": input, "class": class(&param.class, &mut gaps) })
                })
                .collect::<Vec<_>>()
        );
        if function.packed {
            gaps.push(json!({ "kind": "argumentPack" }));
        }
        match (self.runtime_body(semantic), &body.normalized_sites) {
            (Some(runtime), Some(_)) => {
                plan_body(&mut plan, &mut gaps, db, function, body, &runtime)
            }
            _ => gaps.push(json!({ "kind": "noRuntimeBody" })),
        }
        plan["gaps"] = json!(gaps);
        plan
    }

    /// The place among the contract's arms (the spec IR's `runtime.arms`) of
    /// the arm `user_recv` is an instance of.
    fn arm(&self, user_recv: mir::RuntimeInstance<'db>) -> Option<usize> {
        let db = self.ir.db;
        let semantic = user_recv.key(self.ir.mir).semantic(self.ir.mir)?;
        let BodyOwner::ContractRecvArm {
            recv_idx, arm_idx, ..
        } = semantic.key(db).owner(db)
        else {
            return None;
        };
        arm_names(db, self.ir.contract).iter().position(|(arm, _)| {
            arm.recv(db).recv_idx(db) == recv_idx && arm.arm_idx(db) == arm_idx
        })
    }
}

/// The plan's fields that follow the body: blocks and their chains, values,
/// roots, statement ranges and phis.
fn plan_body<'db>(
    plan: &mut Value,
    gaps: &mut Vec<Value>,
    db: &'db dyn mir::MirDb,
    function: &LoweredFunction<'db>,
    body: &RuntimeBody<'db>,
    runtime: &NormalizedBody<'db>,
) {
    let sites = body
        .normalized_sites
        .as_ref()
        .expect("a lowered body records its sites");
    // The lowerings of each piece of normalized code, in MIR order, and the
    // instructions and terminators no normalized code owns.
    let mut lowered: FxHashMap<NSite, Vec<&LoweredStmt>> = FxHashMap::default();
    let (mut unsited, mut unsited_terms) = (Vec::new(), Vec::new());
    for (block, origins) in body.stmt_origins.iter().enumerate() {
        let stmts = function.stmts.get(block).map_or(&[][..], Vec::as_slice);
        let terminator = function.terminators.get(block).and_then(Option::as_ref);
        let terminator_site = body
            .terminator_origins
            .get(block)
            .and_then(|origin| origin.site);
        for (stmt, site) in stmts
            .iter()
            .zip(origins.iter().map(|origin| origin.site))
            .chain(terminator.map(|terminator| (terminator, terminator_site)))
        {
            match site {
                Some(site) => lowered.entry(site).or_default().push(stmt),
                None => {
                    unsited.extend_from_slice(&stmt.insts);
                    unsited_terms.extend_from_slice(&stmt.terms);
                }
            }
        }
    }
    if !unsited.is_empty() || !unsited_terms.is_empty() {
        unsited.sort_unstable();
        unsited_terms.sort_unstable();
        gaps.push(json!({ "kind": "unsited", "at": runs(unsited), "terms": unsited_terms }));
    }
    if sites.unwound {
        gaps.push(json!({ "kind": "unwound" }));
    }
    let mut projection_calls: Vec<_> = runtime
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter(|statement| {
            matches!(&statement.kind, NStatementKind::Define {
                expr: NExpr::Call { callee, .. }, ..
            } if SemanticInstance::new(db, callee.key).is_projection(db))
        })
        .map(|statement| statement.id.index())
        .collect();
    if !projection_calls.is_empty() {
        projection_calls.sort_unstable();
        gaps.push(json!({ "kind": "projectionCall", "n": projection_calls }));
    }

    // Blocks: each normalized block's chain, the edges that pass arguments,
    // and the blocks one statement or terminator made beside a chain.
    let mut chains: FxHashMap<NBlockId, Vec<(u32, usize)>> = FxHashMap::default();
    let mut edges = Vec::new();
    let mut sides = Vec::new();
    for (block, site) in body.block_sites.iter().enumerate() {
        let module_blocks = function.blocks.get(block).map_or(&[][..], Vec::as_slice);
        match site {
            Some(RBlockSite::Chain { block: of, index }) => {
                chains.entry(*of).or_default().push((*index, block))
            }
            Some(RBlockSite::Edge {
                block: of,
                successor,
            }) => edges.push(json!({
                "n": { "block": of.index(), "successor": successor },
                "u": module_blocks,
            })),
            Some(RBlockSite::Side(site)) => sides.extend(
                module_blocks
                    .iter()
                    .map(|module_block| json!({ "u": module_block, "n": site_json(*site) })),
            ),
            None if !module_blocks.is_empty() => {
                gaps.push(json!({ "kind": "unsitedBlock", "u": module_blocks }))
            }
            None => {}
        }
    }
    let chain: FxHashMap<NBlockId, Vec<u32>> = chains
        .into_iter()
        .map(|(of, mut blocks)| {
            blocks.sort_unstable();
            let module_blocks = blocks
                .into_iter()
                .flat_map(|(_, block)| function.blocks.get(block).cloned().unwrap_or_default())
                .collect();
            (of, module_blocks)
        })
        .collect();
    // A block a statement made that no MIR block starts in or goes on in.
    let mut owned: FxHashSet<u32> = function.blocks.iter().flatten().copied().collect();
    for (site, stmts) in &lowered {
        for module_block in stmts.iter().flat_map(|stmt| &stmt.blocks) {
            if owned.insert(*module_block) {
                sides.push(json!({ "u": module_block, "n": site_json(*site) }));
            }
        }
    }
    // Where each module block lies: its chain's order first.
    let order: FxHashMap<u32, usize> = (0..runtime.blocks.len())
        .flat_map(|block| {
            chain
                .get(&NBlockId::new(block))
                .cloned()
                .unwrap_or_default()
        })
        .enumerate()
        .map(|(order, block)| (block, order))
        .collect();
    let ranges = |mut positions: Vec<UPosition>| -> Vec<Value> {
        positions.sort_by_key(|position| {
            (
                order.get(&position.block).copied().unwrap_or(usize::MAX),
                position.block,
                position.index,
            )
        });
        runs(positions)
    };
    let positions = |site: NSite| -> Vec<UPosition> {
        lowered
            .get(&site)
            .into_iter()
            .flatten()
            .flat_map(|stmt| stmt.insts.iter().copied())
            .collect()
    };

    // Statements: their instructions; one with none sits where lowering stood.
    let mut stmts = Vec::new();
    let mut terms = Vec::new();
    for (index, block) in runtime.blocks.iter().enumerate() {
        let of = NBlockId::new(index);
        let mut cursor = chain
            .get(&of)
            .and_then(|blocks| blocks.first())
            .map(|block| UPosition {
                block: *block,
                index: 0,
            });
        for statement in &block.statements {
            let site = NSite::Statement(statement.id);
            let at = positions(site);
            let at = if at.is_empty() {
                cursor
                    .map(|cursor| range_json((cursor.block, cursor.index, cursor.index)))
                    .into_iter()
                    .collect()
            } else {
                ranges(at)
            };
            if let Some(last) = lowered.get(&site).and_then(|stmts| stmts.last()) {
                cursor = last.end;
            }
            stmts.push(json!({ "n": statement.id.index(), "at": at }));
        }
        terms.push(json!({
            "n": index,
            "at": ranges(positions(NSite::Terminator(of))),
        }));
    }

    // Values: what the definition gave the local it left the value in.
    let erased = |local: RLocalId| {
        body.locals
            .get(local.index())
            .is_none_or(|local| matches!(local.carrier, RuntimeCarrier::Erased))
    };
    let param = |local: RLocalId| {
        let index = body
            .signature
            .params
            .iter()
            .position(|param| param.local == local)?;
        function.params.get(index).cloned()
    };
    let last_def = |site: NSite, local: RLocalId| {
        lowered.get(&site)?.iter().rev().find_map(|stmt| {
            stmt.defs
                .iter()
                .rev()
                .find(|(defined, _)| *defined == local)
                .map(|(_, value)| value.clone())
        })
    };
    let phi = |of: NBlockId, local: RLocalId| {
        let blocks = chain.get(&of)?;
        blocks.iter().find_map(|block| {
            function
                .phis
                .iter()
                .find(|phi| phi.block == *block && phi.local == Some(local))
                .map(|phi| UValue::Value(phi.value))
                .or_else(|| {
                    function
                        .placed
                        .iter()
                        .find(|placed| placed.block == *block && placed.local == local)
                        .map(|placed| placed.value.clone())
                })
        })
    };
    let elided: FxHashSet<NValueId> = sites.elided.iter().copied().collect();
    // Each value's: `Some(None)` erased, `Some(Some(_))` held, `None` unknown.
    let mut values: Vec<Option<Option<UValue>>> = vec![None; runtime.values.len()];
    // In id order, a forward's source comes first.
    for (index, value) in runtime.values.iter().enumerate() {
        let Some(local) = sites.values.get(index).copied().flatten() else {
            values[index] = Some(None);
            continue;
        };
        if elided.contains(&NValueId::new(index)) {
            continue;
        }
        let held = match value.definition {
            NValueDefinition::EntryParam { .. } => param(local),
            NValueDefinition::BlockParam { block, .. } => phi(block, local),
            NValueDefinition::Statement { block, statement } => {
                let statement = &runtime.blocks[block.index()].statements[statement as usize];
                last_def(NSite::Statement(statement.id), local).or_else(|| {
                    // A forward into its source's local emits nothing.
                    let NStatementKind::Define {
                        expr: NExpr::Forward { src } | NExpr::StructuralRepack { value: src, .. },
                        ..
                    } = &statement.kind
                    else {
                        return None;
                    };
                    let source = src.value.index();
                    (sites.values.get(source).copied().flatten() == Some(local))
                        .then(|| values.get(source).cloned().flatten().flatten())
                        .flatten()
                })
            }
        };
        values[index] = match held {
            Some(held) => Some(Some(held)),
            None if erased(local) => Some(None),
            None => None,
        };
    }
    plan["values"] = json!(
        values
            .iter()
            .enumerate()
            .filter_map(|(index, value)| {
                let held = value.as_ref()?.as_ref().map_or(json!("erased"), value_json);
                Some(json!({ "n": index, "u": held }))
            })
            .collect::<Vec<_>>()
    );
    plan["elided"] = json!(
        sites
            .elided
            .iter()
            .map(|value| value.index())
            .collect::<Vec<_>>()
    );
    // A value a lowered block defines and no definition gave.
    let defined: Vec<usize> = runtime
        .blocks
        .iter()
        .enumerate()
        .filter(|(block, _)| chain.contains_key(&NBlockId::new(*block)))
        .flat_map(|(_, block)| &block.statements)
        .filter_map(|statement| match &statement.kind {
            NStatementKind::Define { result, .. } => Some(result.index()),
            _ => None,
        })
        .filter(|value| values[*value].is_none() && !elided.contains(&NValueId::new(*value)))
        .collect();
    if !defined.is_empty() {
        gaps.push(json!({ "kind": "valueWithoutDefinition", "n": defined }));
    }

    // Roots: the object, parameter or variable that holds each. A rooted
    // parameter's object holds it once the prologue stored it there.
    let slot = |local: RLocalId| function.slots.iter().find(|slot| slot.local == local);
    let mut roots = Vec::new();
    for (index, local) in sites.roots.iter().enumerate() {
        let held = match local {
            None => Some(json!("erased")),
            Some(local) => match (
                body.locals.get(local.index()).map(|data| &data.root),
                param(*local),
            ) {
                (Some(RuntimeLocalRoot::Slot(_)), _) => match slot(*local) {
                    Some(slot) if slot.object => match &slot.value {
                        UValue::Value(value) => Some(json!({ "obj": value })),
                        UValue::Imm { .. } => None,
                    },
                    _ => None,
                },
                (_, Some(UValue::Value(value))) => Some(json!({ "param": value })),
                (Some(RuntimeLocalRoot::None), _) if erased(*local) => Some(json!("erased")),
                (Some(RuntimeLocalRoot::None), _) => Some(json!("ssa")),
                _ => None,
            },
        };
        match held {
            Some(held) => roots.push(json!({ "n": index, "u": held })),
            None => gaps.push(json!({ "kind": "root", "n": index })),
        }
    }
    plan["roots"] = json!(roots);
    let root_of = |local: RLocalId| sites.roots.iter().position(|root| *root == Some(local));
    let mut prologue = Vec::new();
    for slot in &function.slots {
        match (slot.object, root_of(slot.local), &slot.value) {
            (true, Some(root), UValue::Value(value)) => {
                prologue.push(json!({ "root": root, "value": value }))
            }
            (object, _, value) => gaps.push(json!({
                "kind": if object { "slotWithoutRoot" } else { "alloca" },
                "u": value_json(value),
            })),
        }
    }
    plan["prologue"] = json!(prologue);
    plan["paramStores"] = json!(
        function
            .param_insts
            .iter()
            .enumerate()
            .filter(|(_, insts)| !insts.is_empty())
            .map(|(param, insts)| json!({ "param": param, "at": ranges(insts.clone()) }))
            .collect::<Vec<_>>()
    );

    // Phis: the parameter of the block whose chain holds them, a slot, or
    // the join a statement built inside its own code.
    let built: FxHashMap<(u32, u32), NSite> = lowered
        .iter()
        .flat_map(|(site, stmts)| {
            stmts
                .iter()
                .flat_map(|stmt| &stmt.phis)
                .map(move |phi| ((phi.block, phi.index), *site))
        })
        .collect();
    let mut phis = Vec::new();
    for phi in &function.phis {
        let carried = phi.local.and_then(|local| {
            runtime
                .blocks
                .iter()
                .enumerate()
                .find_map(|(block, data)| {
                    let in_chain = chain
                        .get(&NBlockId::new(block))
                        .is_some_and(|blocks| blocks.contains(&phi.block));
                    let param = data.params.iter().position(|param| {
                        sites.values.get(param.index()).copied().flatten() == Some(local)
                    })?;
                    in_chain.then(|| json!({ "blockParam": { "block": block, "param": param } }))
                })
                .or_else(|| Some(json!({ "slot": root_of(local)? })))
        });
        let carried = carried.or_else(|| {
            built
                .get(&(phi.block, phi.index))
                .map(|site| json!({ "built": site_json(*site) }))
        });
        let u = json!({ "block": phi.block, "index": phi.index });
        match carried {
            Some(carried) => phis.push(json!({ "u": u, "n": carried })),
            None => gaps.push(json!({ "kind": "phi", "u": u })),
        }
    }
    plan["phis"] = json!(phis);

    // Coercions: the value emitted, and the value coerced to another class.
    let mut coercions = Vec::new();
    for coercion in &sites.coercions {
        let held = |local: RLocalId| {
            coercion
                .site
                .and_then(|site| last_def(site, local))
                .or_else(|| param(local))
                .or_else(|| lowered.keys().find_map(|site| last_def(*site, local)))
        };
        let (from, to) = (held(coercion.from), held(coercion.to));
        if from != to {
            gaps.push(json!({ "kind": "coercion" }));
        }
        coercions.push(json!({
            "at": coercion.site.map(site_json),
            "from": from.as_ref().map(value_json),
            "to": to.as_ref().map(value_json),
        }));
    }
    plan["coercions"] = json!(coercions);
    plan["blocks"] = json!(
        (0..runtime.blocks.len())
            .filter_map(|block| {
                let blocks = chain.get(&NBlockId::new(block))?;
                Some(json!({ "n": block, "u": blocks }))
            })
            .collect::<Vec<_>>()
    );
    plan["edges"] = json!(edges);
    plan["sides"] = json!(sides);
    plan["stmts"] = json!(stmts);
    plan["terms"] = json!(terms);
}

fn value_json(value: &UValue) -> Value {
    match value {
        UValue::Value(value) => json!({ "value": value }),
        UValue::Imm { bits, word } => json!({ "imm": { "bits": bits, "word": word } }),
    }
}

fn site_json(site: NSite) -> Value {
    match site {
        NSite::Statement(statement) => json!({ "stmt": statement.index() }),
        NSite::Terminator(block) => json!({ "term": block.index() }),
    }
}

fn range_json((block, start, stop): (u32, u32, u32)) -> Value {
    json!({ "block": block, "start": start, "stop": stop })
}

/// The ranges of `positions`, in their order: one range for each run of
/// consecutive instructions of a block.
fn runs(positions: Vec<UPosition>) -> Vec<Value> {
    let mut ranges: Vec<(u32, u32, u32)> = Vec::new();
    for position in positions {
        match ranges.last_mut() {
            Some((block, _, stop)) if *block == position.block && *stop == position.index => {
                *stop += 1
            }
            _ => ranges.push((position.block, position.index, position.index + 1)),
        }
    }
    ranges.into_iter().map(range_json).collect()
}

/// How the plan carries a value of runtime class `class`. The proof's
/// `Fe.Link2.Class` has constructors for words, `erased` and whole storage
/// references; any other class is a `class` gap of its kind, written as far
/// as the record describes it: a memory pointer as its word, a code or lane
/// provider as its space and view, a constant or an object reference as its
/// view, and the rest as `{"unsupported": kind}`.
fn class(class: &RuntimeClass<'_>, gaps: &mut Vec<Value>) -> Value {
    let (kind, written) = match class {
        RuntimeClass::Scalar(ScalarClass {
            repr: ScalarRepr::Int { bits, signed },
            role: ScalarRole::Plain,
        }) => return json!({ "word": { "bits": bits, "signed": signed } }),
        RuntimeClass::Scalar(ScalarClass {
            repr: ScalarRepr::Bool,
            role: ScalarRole::Plain,
        }) => return json!({ "word": { "bits": 1, "signed": false } }),
        RuntimeClass::Ref {
            kind:
                RefKind::Provider {
                    space: space @ (AddressSpace::Storage | AddressSpace::Transient),
                    ..
                },
            view: RefView::Whole,
            ..
        } => return json!({ "stateRef": super::space(*space) }),
        RuntimeClass::Scalar(ScalarClass {
            repr: ScalarRepr::Int { bits, signed },
            role: ScalarRole::Pointer,
        }) => (
            "scalar",
            Some(json!({ "scalar": {
                "role": "pointer",
                "space": "memory",
                "word": { "bits": bits, "signed": signed },
            } })),
        ),
        RuntimeClass::Ref {
            kind:
                RefKind::Provider {
                    space: space @ AddressSpace::Code,
                    ..
                },
            view,
            ..
        }
        | RuntimeClass::Ref {
            kind: RefKind::Provider { space, .. },
            view: view @ RefView::Lane(_),
            ..
        } => (
            "providerRef",
            Some(
                json!({ "providerRef": { "space": super::space(*space), "view": view_json(view) } }),
            ),
        ),
        RuntimeClass::Ref {
            kind: RefKind::Const,
            view,
            ..
        } => (
            "constRef",
            Some(json!({ "constRef": { "view": view_json(view) } })),
        ),
        RuntimeClass::Ref {
            kind: RefKind::Object,
            view,
            ..
        } => (
            "objectRef",
            Some(json!({ "objectRef": { "view": view_json(view) } })),
        ),
        RuntimeClass::Scalar(_) => ("scalar", None),
        RuntimeClass::AggregateValue { .. } => ("aggregate", None),
        RuntimeClass::Ref {
            kind: RefKind::Provider { .. },
            ..
        } => ("providerRef", None),
        RuntimeClass::Ref {
            kind: RefKind::Native,
            ..
        } => ("nativeRef", None),
        RuntimeClass::RawAddr { .. } => ("rawAddr", None),
    };
    gaps.push(json!({ "kind": "class", "class": kind }));
    written.unwrap_or_else(|| json!({ "unsupported": kind }))
}

/// What a reference views of its referent: `"whole"`, `{"variant": i}` (an
/// enum variant's fields), or `{"lane": {"offset", "width", "shared"}}` (the
/// bytes of a storage word a packed field takes, from the low-order end, and
/// whether other fields share the word).
fn view_json(view: &RefView<'_>) -> Value {
    match view {
        RefView::Whole => json!("whole"),
        RefView::EnumVariant(variant) => json!({ "variant": variant.index }),
        RefView::Lane(lane) => json!({ "lane": {
            "offset": lane.byte_offset,
            "width": lane.byte_width,
            "shared": lane.shared,
        } }),
    }
}
