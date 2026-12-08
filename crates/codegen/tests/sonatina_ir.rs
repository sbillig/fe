//! Snapshot tests for Sonatina IR output.
//!
//! These tests compile Fe fixtures to Sonatina IR and snapshot the human-readable
//! IR text. This helps catch IR lowering bugs and makes it easy to review what
//! IR is generated for each fixture.
//!
//! Snapshots are stored in `fixtures/sonatina_ir/`.

use common::InputDb;
use dir_test::{Fixture, dir_test};
use driver::DriverDataBase;
use fe_codegen::{
    OptLevel, SonatinaSidecar, emit_module_sonatina_ir, emit_module_sonatina_ir_optimized,
};
use hir::hir_def::TopLevelMod;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    path::Path,
};
use test_utils::{
    _macro_support::_insta::{self, Settings},
    fixture_shards,
};
use tracing::info;
use url::Url;

fn with_top_mod_for_source<T>(
    fixture: &Fixture<&str>,
    f: impl for<'db> FnOnce(&'db DriverDataBase, TopLevelMod<'db>) -> T,
) -> T {
    let mut db = DriverDataBase::default();
    let file_url = Url::from_file_path(fixture.path()).expect("fixture path should be absolute");
    db.workspace().touch(
        &mut db,
        file_url.clone(),
        Some(fixture.content().to_string()),
    );
    let file = db
        .workspace()
        .get(&db, &file_url)
        .expect("file should be loaded");
    let top_mod = db.top_mod(file);
    f(&db, top_mod)
}

#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures/sonatina_ir_semantic", glob: "black_box_keeps_measured_work_between_gas_reads.fe")]
fn black_box_keeps_measured_work_between_gas_reads(fixture: Fixture<&str>) {
    for level in [OptLevel::O1, OptLevel::O2, OptLevel::Os] {
        let ir = with_top_mod_for_source(&fixture, |db, top_mod| {
            emit_module_sonatina_ir_optimized(db, top_mod, level, None)
                .expect("optimized Sonatina IR should emit")
        });

        // Each recv arm reads the gas twice in one block; collect the instruction
        // names between the two reads.
        let measured: Vec<Vec<&str>> = ir
            .split("\n\n")
            .filter_map(|block| {
                let insts: Vec<&str> = block
                    .lines()
                    .filter_map(|line| line.split(" = ").nth(1)?.split_whitespace().next())
                    .map(|inst| inst.trim_end_matches(';'))
                    .collect();
                let first = insts.iter().position(|&inst| inst == "evm_gas")?;
                let len = insts[first + 1..]
                    .iter()
                    .position(|&inst| inst == "evm_gas")?;
                Some(insts[first + 1..first + 1 + len].to_vec())
            })
            .collect();
        let [kept, discarded] = [true, false].map(|boxed| {
            measured
                .iter()
                .find(|insts| insts.contains(&"black_box") == boxed)
                .unwrap_or_else(|| panic!("missing measured arm (black_box: {boxed}):\n{ir}"))
        });

        assert!(
            kept.iter()
                .position(|&inst| inst == "xor")
                .is_some_and(|work| {
                    kept[..work].contains(&"black_box") && kept[work..].contains(&"black_box")
                }),
            "the boxed input, the work and the boxed result must stay between the gas reads: \
         {kept:?}\n{ir}"
        );
        assert!(
            !discarded.contains(&"xor"),
            "discarded pure work is expected to be removed: {discarded:?}\n{ir}"
        );
    }
}

#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures/sonatina_ir_semantic", glob: "black_box_rejects_*.fe")]
fn black_box_rejects_non_scalar_arguments(fixture: Fixture<&str>) {
    let message = with_top_mod_for_source(&fixture, |db, top_mod| {
        let diagnostics = db.run_on_top_mod(top_mod);
        // Known aggregate and pointer arguments are rejected at their source
        // call. Keep the lowering guard for types only known after instantiation.
        if !diagnostics.is_empty() {
            return diagnostics.format_diags(db);
        }
        emit_module_sonatina_ir(db, top_mod)
            .expect_err("black_box only accepts scalars")
            .to_string()
    });
    assert!(
        message.contains("`core::hint::black_box` requires a scalar argument"),
        "unexpected error message:\n{message}"
    );
}

fn sonatina_function_names(ir: &str) -> Vec<String> {
    ir.lines()
        .filter_map(|line| {
            let rest = line.trim_start().strip_prefix("func ")?;
            let (_, rest) = rest.split_once('%')?;
            let end = rest.find('(')?;
            Some(rest[..end].to_string())
        })
        .collect()
}

#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures/sonatina_ir_semantic", glob: "observability_preserves_creation_and_runtime_bytecode.fe")]
fn observability_preserves_creation_and_runtime_bytecode(fixture: Fixture<&str>) {
    with_top_mod_for_source(&fixture, |db, top_mod| {
        for level in [OptLevel::O0, OptLevel::O2] {
            let plain = fe_codegen::emit_module_sonatina_bytecode(db, top_mod, level, None)
                .expect("ordinary bytecode compilation");
            let observed = fe_codegen::emit_module_sonatina_bytecode_with_observability(
                db, top_mod, level, None,
            )
            .expect("observable bytecode compilation");
            assert!(!plain.is_empty());
            assert_eq!(
                plain.keys().collect::<Vec<_>>(),
                observed.keys().collect::<Vec<_>>()
            );
            for (name, ordinary) in &plain {
                let instrumented = &observed[name];
                assert!(!ordinary.deploy.is_empty());
                assert!(!ordinary.runtime.is_empty());
                assert_eq!(
                    ordinary.deploy, instrumented.deploy,
                    "creation: {name}, {level:?}"
                );
                assert_eq!(
                    ordinary.runtime, instrumented.runtime,
                    "runtime: {name}, {level:?}"
                );
                assert!(instrumented.deploy_observability.is_some());
                assert!(instrumented.runtime_observability.is_some());
                assert!(ordinary.deploy_observability.is_none());
                assert!(ordinary.runtime_observability.is_none());
            }
        }
    });
}

/// The passes of the machine stage's pass round, which `-O0` does not run.
const MACHINE_ROUND: [&str; 7] = [
    "cfg_cleanup",
    "branch_canonicalize",
    "scalar_canonicalize",
    "known_bits_simplify",
    "sccp",
    "gvn",
    "adce",
];

/// When a pass of `pre_machine_steps` runs: one that does not is in the record all the same, without a
/// step, an added or a dropped function, or function behavior.
#[derive(Clone, Copy, PartialEq, Eq)]
enum When {
    Always,
    /// At the levels that clean up, which `-O0` does not.
    Cleaning,
    /// At `-O0` alone.
    Unoptimized,
    /// Where the specialization of constant references cloned a function.
    Specialized,
    /// Where the elimination of return lanes removed some.
    RetsRemoved,
    /// Where the reuse of terminal word buffers changed a function.
    PayloadsReused,
}
use When::{Always, Cleaning, PayloadsReused, RetsRemoved, Specialized, Unoptimized};

/// The passes of `pre_machine_steps`, in order, with the kinds of the steps each takes and when it runs:
/// the passes of the rounds of the cleanups take the steps of the passes they are, `mem_cleanup` and
/// `dead_alloca_trees` a `dead_slots`, a `mem_adce` and a `mem_cfg_cleanup` for each of their rounds, and
/// the two prunes none.
const PRE_PASSES: [(&str, &[&str], When); 71] = [
    ("constref_specialize", &["constref_specialize"], Cleaning),
    ("dead_arg_elim", &["dead_arg_elim"], Specialized),
    ("prune_funcs", &[], Specialized),
    (
        "sccp",
        &["cfg_cleanup", "sccp_prune", "sccp_fold", "adce"],
        Specialized,
    ),
    ("cfg_cleanup", &["cfg_cleanup"], Specialized),
    ("prune_funcs", &[], Specialized),
    ("const_data", &["const_data"], Always),
    ("object_combine", &["object_combine"], Always),
    ("obj_out_param", &["obj_out_param"], Always),
    ("obj_byval_abi", &["obj_byval_abi"], Always),
    ("obj_abi_elide", &["obj_abi_elide"], Always),
    ("obj_load_store", &["obj_load_store"], Always),
    ("obj_lower", &["obj_lower"], Always),
    ("expand_abi", &["expand_abi"], Always),
    ("prune_funcs", &[], Always),
    ("evm_legalize", &["evm_legalize"], Always),
    ("evm_legalize_adce", &["evm_legalize_adce"], Always),
    (
        "evm_legalize_cfg_cleanup",
        &["evm_legalize_cfg_cleanup"],
        Always,
    ),
    (
        "post_evm_legalize_cfg_cleanup",
        &["post_evm_legalize_cfg_cleanup"],
        Unoptimized,
    ),
    ("cfg_cleanup", &["cfg_cleanup"], Cleaning),
    ("aggregate_combine", &["aggregate_combine"], Cleaning),
    ("aggregate_scalarize", &["aggregate_scalarize"], Cleaning),
    ("cfg_cleanup", &["cfg_cleanup"], Cleaning),
    ("scalar_canonicalize", &["scalar_canonicalize"], Cleaning),
    ("known_bits_simplify", &["known_bits_simplify"], Cleaning),
    (
        "sccp",
        &["cfg_cleanup", "sccp_prune", "sccp_fold", "adce"],
        Cleaning,
    ),
    ("cfg_cleanup", &["cfg_cleanup"], Cleaning),
    ("uniform_const_arg", &["uniform_const_arg"], Cleaning),
    ("dead_arg_elim", &["dead_arg_elim"], Cleaning),
    ("forwarded_ret_elim", &["forwarded_ret_elim"], Cleaning),
    ("dead_ret_elim", &["dead_ret_elim"], Cleaning),
    ("dead_arg_elim", &["dead_arg_elim"], RetsRemoved),
    ("cfg_cleanup", &["cfg_cleanup"], Cleaning),
    ("branch_canonicalize", &["branch_canonicalize"], Cleaning),
    ("load_store", &["load_store"], Cleaning),
    ("scalar_canonicalize", &["scalar_canonicalize"], Cleaning),
    ("known_bits_simplify", &["known_bits_simplify"], Cleaning),
    (
        "sccp",
        &["cfg_cleanup", "sccp_prune", "sccp_fold", "adce"],
        Cleaning,
    ),
    ("branch_canonicalize", &["branch_canonicalize"], Cleaning),
    ("cfg_cleanup", &["cfg_cleanup"], Cleaning),
    ("post_validate_prune", &[], Always),
    ("legalize_edge_split", &["legalize_edge_split"], Always),
    ("mem_legalize", &["mem_legalize"], Always),
    (
        "mem_cleanup",
        &["dead_slots", "mem_adce", "mem_cfg_cleanup"],
        Always,
    ),
    ("cfg_cleanup", &["cfg_cleanup"], Cleaning),
    ("branch_canonicalize", &["branch_canonicalize"], Cleaning),
    ("scalar_canonicalize", &["scalar_canonicalize"], Cleaning),
    ("gvn", &["gvn_prune", "gvn_rewrite"], Cleaning),
    ("licm", &["licm", "cfg_cleanup"], Cleaning),
    ("cfg_cleanup", &["cfg_cleanup"], Cleaning),
    ("branch_canonicalize", &["branch_canonicalize"], Cleaning),
    ("load_store", &["load_store"], Cleaning),
    ("checked_arith_elim", &["checked_arith_elim"], Cleaning),
    ("merge_index_checks", &["merge_index_checks"], Cleaning),
    (
        "range_branch_simplify",
        &["range_branch_simplify"],
        Cleaning,
    ),
    (
        "sccp",
        &["cfg_cleanup", "sccp_prune", "sccp_fold", "adce"],
        Cleaning,
    ),
    ("loop_strength_reduce", &["loop_strength_reduce"], Cleaning),
    ("scalar_canonicalize", &["scalar_canonicalize"], Cleaning),
    ("load_store", &["load_store"], Cleaning),
    (
        "sccp",
        &["cfg_cleanup", "sccp_prune", "sccp_fold", "adce"],
        Cleaning,
    ),
    ("branch_canonicalize", &["branch_canonicalize"], Cleaning),
    ("cfg_cleanup", &["cfg_cleanup"], Cleaning),
    (
        "dead_alloca_trees",
        &["dead_slots", "mem_adce", "mem_cfg_cleanup"],
        Cleaning,
    ),
    (
        "reuse_terminal_word_buffers",
        &["reuse_terminal_word_buffers"],
        Cleaning,
    ),
    (
        "sccp",
        &["cfg_cleanup", "sccp_prune", "sccp_fold", "adce"],
        PayloadsReused,
    ),
    ("load_store", &["load_store"], PayloadsReused),
    ("fold_fresh", &["fold_fresh"], Always),
    ("keccak_words", &["keccak_words"], Always),
    ("promote_mallocs", &["promote_mallocs"], Always),
    ("unit_erasure", &["unit_erasure"], Always),
    ("edge_split", &["edge_split"], Always),
];

/// The passes that read the function behavior of the module.
const READS_BEHAVIOR: [&str; 12] = [
    "cfg_cleanup",
    "scalar_canonicalize",
    "sccp",
    "gvn",
    "adce",
    "evm_legalize_cfg_cleanup",
    "post_evm_legalize_cfg_cleanup",
    "mem_cleanup",
    "dead_alloca_trees",
    "dead_arg_elim",
    "licm",
    "load_store",
];

/// The passes and the steps of `machine_steps`.
const MACHINE_PASSES: [&str; 11] = [
    "cfg_cleanup",
    "branch_canonicalize",
    "scalar_canonicalize",
    "known_bits_simplify",
    "sccp",
    "gvn",
    "adce",
    "lower_switches",
    "branch_conditions",
    "coalesce_copies",
    "edge_split",
];
const MACHINE_STEPS: [&str; 13] = [
    "cfg_cleanup",
    "branch_canonicalize",
    "scalar_canonicalize",
    "known_bits_simplify",
    "sccp_prune",
    "sccp_fold",
    "adce",
    "gvn_prune",
    "gvn_rewrite",
    "lower_switches",
    "branch_conditions",
    "coalesce_copies",
    "edge_split",
];

fn array(value: &Value) -> &Vec<Value> {
    value.as_array().expect("a JSON array")
}

/// The sidecars of `top_mod` at `level`, checked against its bytecode and IR: each symbol is
/// a function or global of its section's IR, and each function's symbol is where its code starts.
/// In the JSON of each sidecar, the profile is the level's, the machine steps of each section
/// compose to its `machine_ir`,
/// every `alloca` and `evm_malloc` of a function's source IR has its placement, and at `-O0`
/// no pass of the pass round runs and no function restores the free pointer. The passes of
/// `pre_machine_steps` are `PRE_PASSES`, each with steps of the kinds it takes, the facts of the
/// kinds that have them, and the behavior of the module it reads where it runs, and
/// `machine_steps` has no pass or step of them but `edge_split` and those of the machine kinds.
fn checked_sidecars(
    db: &DriverDataBase,
    top_mod: TopLevelMod<'_>,
    level: OptLevel,
) -> BTreeMap<String, SonatinaSidecar> {
    let bytecode = fe_codegen::emit_module_sonatina_bytecode(db, top_mod, level, None)
        .expect("bytecode compilation");
    let sidecars = fe_codegen::emit_module_sonatina_sidecar(db, top_mod, level, None)
        .expect("sidecar compilation");
    let ir = emit_module_sonatina_ir_optimized(db, top_mod, level, None)
        .expect("optimized Sonatina IR should emit");
    assert_eq!(
        bytecode.keys().collect::<Vec<_>>(),
        sidecars.keys().collect::<Vec<_>>()
    );
    for (name, sidecar) in &sidecars {
        assert_eq!(sidecar.ir, ir, "{name}, {level:?}");
        assert!(
            sidecar.ir_unoptimized.starts_with("target = "),
            "{name}, {level:?}"
        );
        let section = |section: &str| {
            sidecar
                .sections
                .iter()
                .find(|s| s.name == section)
                .unwrap_or_else(|| panic!("{name} has no {section} section"))
        };
        let (init, runtime) = (section("init"), section("runtime"));
        assert_eq!(init.bytecode, hex::encode(&bytecode[name].deploy));
        assert_eq!(runtime.bytecode, hex::encode(&bytecode[name].runtime));
        let embed = init
            .symbols
            .iter()
            .find(|symbol| symbol.symbol == format!("&{name}_runtime"))
            .expect("init embeds the runtime");
        let start = 2 * embed.offset as usize;
        assert_eq!(
            &init.bytecode[start..start + 2 * embed.size as usize],
            runtime.bytecode
        );
        for section in [init, runtime] {
            let whole = section.symbols.iter().find(|symbol| symbol.symbol == ".");
            assert_eq!(
                whole.map(|symbol| (symbol.offset, 2 * symbol.size as usize)),
                Some((0, section.bytecode.len()))
            );
            let lowering = &section.lowering;
            assert!(lowering.machine_ir.contains("func "));
            for func in &lowering.funcs {
                let symbol = section
                    .symbols
                    .iter()
                    .find(|symbol| symbol.symbol == format!("%{}", func.name));
                assert_eq!(func.offset, symbol.map(|symbol| symbol.offset));
            }
            let declares = |keyword: &str, name: &str| {
                lowering
                    .source_ir
                    .lines()
                    .any(|line| line.starts_with(keyword) && line.contains(name))
            };
            for symbol in &section.symbols {
                let text = &symbol.symbol;
                if text.starts_with('%') {
                    assert!(declares("func ", &format!("{text}(")), "{name}: {text}");
                    assert!(symbol.offset + symbol.size <= lowering.code_size);
                } else if text.starts_with('$') {
                    assert!(declares("global ", &format!("{text} =")), "{name}: {text}");
                    assert!(symbol.offset >= lowering.code_size);
                }
            }
        }
        let json: Value = serde_json::from_str(&serde_json::to_string(sidecar).unwrap()).unwrap();
        assert_eq!(json["version"], 14);
        assert_eq!(json["profile"]["name"], format!("O{level}"));
        assert_eq!(json["profile"]["level"], format!("O{level}"));
        for section in array(&json["sections"]) {
            let lowering = &section["lowering"];
            let source_ir = lowering["source_ir"].as_str().unwrap();
            for func in array(&lowering["funcs"]) {
                let fname = func["name"].as_str().unwrap();
                let start = source_ir.find(&format!("%{fname}(")).unwrap();
                let text = &source_ir[start..start + source_ir[start..].find("\n}").unwrap()];
                for (key, inst) in [("allocas", " = alloca "), ("mallocs", " = evm_malloc ")] {
                    let defined: BTreeSet<_> = text
                        .lines()
                        .filter_map(|line| {
                            let (def, _) = line.trim().split_once(inst)?;
                            def.strip_prefix('v')?
                                .split('.')
                                .next()?
                                .parse::<u64>()
                                .ok()
                        })
                        .collect();
                    let recorded: BTreeSet<_> = array(&func[key])
                        .iter()
                        .map(|site| site["value"].as_u64().unwrap())
                        .collect();
                    assert_eq!(recorded, defined, "{name}, {level:?}: the {key} of {fname}");
                }
                assert!(
                    level != OptLevel::O0 || func["restores_free_ptr"] == false,
                    "{name}: {fname} restores the free pointer at -O0"
                );
            }
            // The passes from the selection of the section's functions to the split before
            // machine lowering.
            let pre = array(&lowering["pre_machine_steps"]["passes"]);
            assert_eq!(
                pre.iter()
                    .map(|pass| pass["kind"].as_str().unwrap())
                    .collect::<Vec<_>>(),
                PRE_PASSES.map(|(pass, ..)| pass),
                "{name}"
            );
            let changed = |kinds: &[&str]| {
                pre.iter().any(|pass| {
                    kinds.contains(&pass["kind"].as_str().unwrap())
                        && !array(&pass["steps"]).is_empty()
                })
            };
            for (at, (pass, (kind, kinds, when))) in pre.iter().zip(PRE_PASSES).enumerate() {
                let cleaning = level != OptLevel::O0;
                let ran = match when {
                    Always => true,
                    Cleaning => cleaning,
                    Unoptimized => !cleaning,
                    Specialized => {
                        cleaning
                            && !(array(&pre[0]["steps"]).is_empty()
                                && array(&pre[0]["added"]).is_empty())
                    }
                    RetsRemoved => cleaning && changed(&["forwarded_ret_elim", "dead_ret_elim"]),
                    PayloadsReused => cleaning && changed(&["reuse_terminal_word_buffers"]),
                };
                // The passes that read function behavior list it where they run.
                assert_eq!(
                    !pass["func_behavior"].is_null(),
                    READS_BEHAVIOR.contains(&kind) && ran,
                    "{name}: {at} {kind}"
                );
                assert!(
                    ran || (array(&pass["steps"]).is_empty()
                        && array(&pass["added"]).is_empty()
                        && array(&pass["removed"]).is_empty()
                        && pass["decls"].is_null()),
                    "{name}: {at} {kind} did not run"
                );
                assert!(
                    pass["decls"].is_null() || pass["decls"].is_string(),
                    "{name}"
                );
                assert!(
                    array(&pass["removed"]).iter().all(Value::is_string),
                    "{name}"
                );
                // A prune has no step and adds no function.
                assert!(
                    !kinds.is_empty() || array(&pass["added"]).is_empty(),
                    "{name}: {kind} adds a function"
                );
                assert!(
                    array(&pass["added"])
                        .iter()
                        .all(|snap| snap["func"].is_string()),
                    "{name}: {kind}"
                );
                let steps = array(&pass["steps"]);
                // The passes that run rounds take a step for each, and those of several steps
                // take each in turn.
                let rounds = matches!(
                    kind,
                    "mem_cleanup"
                        | "dead_alloca_trees"
                        | "evm_legalize_adce"
                        | "scalar_canonicalize"
                        | "known_bits_simplify"
                        | "sccp"
                        | "gvn"
                        | "licm"
                );
                assert!(steps.len() <= 1 || rounds, "{name}: {at} {kind}");
                assert!(!kinds.is_empty() || steps.is_empty(), "{name}");
                for step in steps {
                    assert!(kinds.contains(&step["kind"].as_str().unwrap()), "{name}");
                    // The steps of the machine kinds have the facts they have in `machine_steps`,
                    // and the dead code eliminations the loops they prove finite.
                    let step_kind = step["kind"].as_str().unwrap();
                    let machine = MACHINE_STEPS.contains(&step_kind) && step_kind != "edge_split";
                    let dead_code = matches!(step_kind, "mem_adce" | "evm_legalize_adce");
                    for func in array(&step["funcs"]) {
                        let mut facts = func["facts"].clone();
                        let finite_loops = facts["finite_loops"].take();
                        assert!(
                            dead_code || machine || finite_loops == json!([]),
                            "{name}: {step_kind}"
                        );
                        facts["finite_loops"] = json!([]);
                        // These steps list what their rewrites relied on.
                        if step_kind == "range_branch_simplify" {
                            assert!(facts["ranges"].is_object(), "{name}: {step_kind}");
                            facts["ranges"] = json!(null);
                        }
                        if step_kind == "licm" {
                            assert!(
                                !facts["hoists"].as_array().unwrap().is_empty(),
                                "{name}: {step_kind}"
                            );
                            facts["hoists"] = json!([]);
                        }
                        if step_kind == "loop_strength_reduce" {
                            assert!(
                                !facts["strength"].as_array().unwrap().is_empty(),
                                "{name}: {step_kind}"
                            );
                            facts["strength"] = json!([]);
                        }
                        if step_kind == "load_store" {
                            assert!(facts["load_store"].is_object(), "{name}: {step_kind}");
                            facts["load_store"] = json!(null);
                        }
                        assert!(
                            machine
                                || facts
                                    == json!({
                                        "known_bits": [],
                                        "demanded_bits": null,
                                        "sccp": null,
                                        "finite_loops": [],
                                        "gvn": null,
                                        "ranges": null,
                                        "hoists": [],
                                        "strength": [],
                                        "load_store": null
                                    }),
                            "{name}: {step_kind}"
                        );
                    }
                }
            }
            for pass in array(&lowering["machine_steps"]["passes"]) {
                let kind = pass["kind"].as_str().unwrap();
                assert!(MACHINE_PASSES.contains(&kind), "{name}: {kind}");
                for step in array(&pass["steps"]) {
                    let kind = step["kind"].as_str().unwrap();
                    assert!(MACHINE_STEPS.contains(&kind), "{name}: {kind}");
                }
            }
            for (key, ir) in [
                ("machine_steps", "machine_ir"),
                ("pre_machine_steps", "source_ir"),
            ] {
                let steps = &lowering[key];
                let text = |snap: &Value| snap["text"].as_str().unwrap().to_string();
                let mut funcs: BTreeMap<_, _> = array(&steps["lowered"])
                    .iter()
                    .map(|snap| (snap["func"].as_str().unwrap().to_string(), snap))
                    .collect();
                assert_eq!(
                    funcs.len(),
                    array(&steps["lowered"]).len(),
                    "{name}: {key}: `lowered` lists a function twice"
                );
                // Only the record before the machine stage has declarations and passes that
                // add and drop functions.
                let empty = Vec::new();
                let mut decls = steps.get("start_decls");
                assert_eq!(decls.is_some(), key == "pre_machine_steps", "{name}");
                assert!(
                    decls.is_none_or(|decls| decls.as_str().unwrap().starts_with("target = ")),
                    "{name}"
                );
                for pass in array(&steps["passes"]) {
                    let kind = pass["kind"].as_str().unwrap();
                    assert_eq!(pass.get("decls").is_some(), decls.is_some(), "{name}");
                    if let Some(new) = pass.get("decls").filter(|new| !new.is_null()) {
                        assert_ne!(Some(new), decls, "{name}: declarations listed unchanged");
                        assert!(
                            new.as_str().is_some_and(|new| new.starts_with("target = ")),
                            "{name}: {kind}"
                        );
                        decls = Some(new);
                    }
                    // A pass that reads function behavior lists it for every function of the
                    // section, none both never and always returning.
                    if let Some(behavior) = pass.get("func_behavior").filter(|b| !b.is_null()) {
                        let listed: BTreeSet<_> = array(behavior)
                            .iter()
                            .map(|summary| summary["func"].as_str().unwrap())
                            .collect();
                        assert!(
                            funcs.keys().all(|func| listed.contains(func.as_str())),
                            "{name}: {kind} lists the behavior of too few functions"
                        );
                        assert!(
                            array(behavior)
                                .iter()
                                .all(|s| !(s["noreturn"] == true && s["will_return"] == true)),
                            "{name}: {kind}"
                        );
                    }
                    for dropped in pass.get("removed").map_or(&empty, array) {
                        assert!(
                            funcs.remove(dropped.as_str().unwrap()).is_some(),
                            "{name}: drops {dropped}"
                        );
                    }
                    for step in array(&pass["steps"]) {
                        // A step lists each function it changed once, and at least one.
                        let listed: BTreeSet<_> = array(&step["funcs"])
                            .iter()
                            .map(|func| func["out"]["func"].as_str().unwrap())
                            .collect();
                        assert!(!listed.is_empty(), "{name}: {kind}: an empty step");
                        assert_eq!(
                            listed.len(),
                            array(&step["funcs"]).len(),
                            "{name}: {kind}: a step lists a function twice"
                        );
                    }
                    for func in array(&pass["steps"])
                        .iter()
                        .flat_map(|step| array(&step["funcs"]))
                    {
                        let out = &func["out"];
                        let input = funcs
                            .insert(out["func"].as_str().unwrap().to_string(), out)
                            .unwrap_or_else(|| panic!("{name}: a new function"));
                        assert_ne!(
                            input, out,
                            "{name}: {kind}: lists {} unchanged",
                            out["func"]
                        );
                        // Each inserted phi heads its block of the output, each replaced value
                        // has one, and each term's instructions are of the step input.
                        let gvn = &func["facts"]["gvn"];
                        if gvn.is_null() {
                            continue;
                        }
                        let inserted = array(&gvn["phis"]);
                        for phi in inserted {
                            let line = format!("v{}.i256 = phi ", phi["phi"]);
                            assert!(
                                text(out).split("\n\n").any(|block| block
                                    .contains(&format!("    block{}:\n", phi["block"]))
                                    && block.contains(&line)),
                                "{name}: no inserted {line} in block{}",
                                phi["block"]
                            );
                        }
                        for value_phi in array(&gvn["value_phis"]) {
                            assert!(inserted.iter().any(|phi| phi["phi"] == value_phi[1]));
                        }
                        let insts: HashSet<_> = array(&input["insts"])
                            .iter()
                            .flat_map(array)
                            .filter_map(Value::as_u64)
                            .collect();
                        let mut terms: Vec<_> = inserted.iter().map(|phi| &phi["term"]).collect();
                        while let Some(term) = terms.pop() {
                            match term.get("inst") {
                                Some(inst) => {
                                    assert!(
                                        inst["inst"].as_u64().is_some_and(|id| insts.contains(&id)),
                                        "{name}: {term}"
                                    );
                                    terms.extend(array(&inst["args"]));
                                }
                                None => assert!(
                                    term.is_null()
                                        || term.get("value").is_some_and(Value::is_u64)
                                        || term.get("imm").is_some_and(Value::is_string),
                                    "{name}: {term}"
                                ),
                            }
                        }
                    }
                    for added in pass.get("added").map_or(&empty, array) {
                        let func = added["func"].as_str().unwrap().to_string();
                        assert!(
                            funcs.insert(func.clone(), added).is_none(),
                            "{name}: adds {func}, which the section has"
                        );
                    }
                }
                if let Some(decls) = decls {
                    assert!(
                        lowering[ir]
                            .as_str()
                            .unwrap()
                            .starts_with(decls.as_str().unwrap()),
                        "{name}: the declarations of the steps"
                    );
                }
                let funcs: BTreeMap<_, _> = funcs
                    .into_iter()
                    .map(|(func, snap)| (func, text(snap)))
                    .collect();
                let mut written = BTreeMap::new();
                let mut current: Option<(String, String)> = None;
                for line in lowering[ir].as_str().unwrap().split_inclusive('\n') {
                    if line.starts_with("func ") {
                        let func = line.split_once('%').unwrap().1.split('(').next().unwrap();
                        current = Some((func.to_string(), String::new()));
                    }
                    if let Some((func, text)) = &mut current {
                        text.push_str(line);
                        if line == "}\n" {
                            written.insert(func.clone(), text.clone());
                            current = None;
                        }
                    }
                }
                assert_eq!(funcs, written, "{name}, {level:?}: the composed {key}");
                if level == OptLevel::O0 {
                    assert_eq!(steps["profile"], "off");
                    // The record before the machine stage has the passes of the cleanups, empty.
                    assert!(
                        array(&steps["passes"])
                            .iter()
                            .filter(|pass| MACHINE_ROUND.contains(&pass["kind"].as_str().unwrap()))
                            .all(|pass| key == "pre_machine_steps"
                                && array(&pass["steps"]).is_empty()),
                        "{name}: a pass of the pass round at -O0"
                    );
                }
            }
        }
    }
    sidecars
}

#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures/sonatina_ir_semantic", glob: "observability_preserves_creation_and_runtime_bytecode.fe")]
fn sidecar_holds_compiled_ir_and_sections(fixture: Fixture<&str>) {
    with_top_mod_for_source(&fixture, |db, top_mod| {
        checked_sidecars(db, top_mod, OptLevel::O0);
        let sidecars = checked_sidecars(db, top_mod, OptLevel::O1);
        let round_steps = sidecars
            .values()
            .flat_map(|sidecar| &sidecar.sections)
            .flat_map(|section| &section.lowering.machine_steps.passes)
            .filter(|pass| MACHINE_ROUND.contains(&pass.kind))
            .map(|pass| pass.steps.len())
            .sum::<usize>();
        assert!(round_steps > 0, "-O1 records no step of the pass round");
    });
}

/// A function a step of `pre_machine_steps` changed: the pass and step it is in and the function's text
/// before and after.
struct PreStepChange<'a> {
    pass: &'a str,
    step: &'a str,
    before: &'a str,
    after: &'a str,
}

/// Each function each step of `pre_machine_steps` of `lowering` changed, in order.
fn pre_step_changes(lowering: &Value) -> Vec<PreStepChange<'_>> {
    let steps = &lowering["pre_machine_steps"];
    let mut current: BTreeMap<&str, &str> = array(&steps["lowered"])
        .iter()
        .map(|snap| {
            (
                snap["func"].as_str().unwrap(),
                snap["text"].as_str().unwrap(),
            )
        })
        .collect();
    let mut changes = Vec::new();
    for pass in array(&steps["passes"]) {
        for dropped in array(&pass["removed"]) {
            current.remove(dropped.as_str().unwrap());
        }
        for step in array(&pass["steps"]) {
            for func in array(&step["funcs"]) {
                let (name, after) = (
                    func["out"]["func"].as_str().unwrap(),
                    func["out"]["text"].as_str().unwrap(),
                );
                changes.push(PreStepChange {
                    pass: pass["kind"].as_str().unwrap(),
                    step: step["kind"].as_str().unwrap(),
                    before: current.insert(name, after).unwrap(),
                    after,
                });
            }
        }
        for added in array(&pass["added"]) {
            current.insert(
                added["func"].as_str().unwrap(),
                added["text"].as_str().unwrap(),
            );
        }
    }
    changes
}

/// How a step changes a function, from its text before to its text after.
type Does<'a> = Box<dyn Fn(&str, &str) -> bool + 'a>;

/// Some function that the step `step` of the pass `pass` changed is changed as `does` says.
fn assert_step_does(
    changes: &[PreStepChange<'_>],
    (pass, step): (&str, &str),
    does: impl Fn(&str, &str) -> bool,
) {
    assert!(
        changes
            .iter()
            .any(|c| (c.pass, c.step) == (pass, step) && does(c.before, c.after)),
        "no function of the step {step} of {pass} is changed as the step does"
    );
}

/// The passes before the memory legalization that run at `-O0` have steps, written under the names of the
/// pass and the step, each of which changes the functions as the pass does. The names of the three
/// steps of `mem_cleanup` and of `evm_legalize_adce` and its cleanup are told apart by what they remove:
/// swapping two of them fails here, not only in the order of the passes.
#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures/sonatina_ir_semantic", glob: "sidecar_names_the_passes_before_memory_legalization.fe")]
fn sidecar_names_the_steps_before_memory_legalization(fixture: Fixture<&str>) {
    let count = |text: &str, needle: &str| text.matches(needle).count();
    let blocks = |text: &str| count(text, "\n    block");
    with_top_mod_for_source(&fixture, |db, top_mod| {
        let sidecars = checked_sidecars(db, top_mod, OptLevel::O0);
        let json = serde_json::to_value(&sidecars["Snapshot"]).unwrap();
        let mut changes = Vec::new();
        for section in array(&json["sections"]) {
            let lowering = &section["lowering"];
            // The passes the optimizing levels run have nothing to do at `-O0`.
            for (at, pass) in array(&lowering["pre_machine_steps"]["passes"])
                .iter()
                .enumerate()
            {
                // The passes of the groups that the optimizing levels run are in `-O0`'s record, empty.
                let optimizing = |at: usize| [0..6, 19..40, 44..66].iter().any(|r| r.contains(&at));
                if matches!(
                    pass["kind"].as_str().unwrap(),
                    "constref_specialize"
                        | "object_combine"
                        | "obj_out_param"
                        | "obj_abi_elide"
                        | "obj_load_store"
                        | "prune_funcs"
                ) || optimizing(at)
                {
                    assert!(
                        array(&pass["steps"]).is_empty()
                            && array(&pass["added"]).is_empty()
                            && array(&pass["removed"]).is_empty()
                            && pass["decls"].is_null(),
                        "{}: a pass that `-O0` does not run changes the section",
                        pass["kind"]
                    );
                }
            }
            changes.extend(pre_step_changes(lowering));
        }
        let steps: Vec<((&str, &str), Does<'_>)> = vec![
            (
                ("const_data", "const_data"),
                Box::new(|b, a| count(b, "const.") > count(a, "const.")),
            ),
            (
                ("obj_byval_abi", "obj_byval_abi"),
                Box::new(|b, a| count(a, "objref") > count(b, "objref")),
            ),
            (
                ("obj_lower", "obj_lower"),
                Box::new(|b, a| {
                    count(b, "obj.") > 0
                        && count(a, "obj.") == 0
                        && count(a, "alloca") > count(b, "alloca")
                }),
            ),
            (
                ("expand_abi", "expand_abi"),
                Box::new(|b, a| count(a, "agg.make") > count(b, "agg.make")),
            ),
            (
                ("evm_legalize", "evm_legalize"),
                Box::new(|b, a| count(a, "trunc") < count(b, "trunc")),
            ),
            (
                ("evm_legalize_adce", "evm_legalize_adce"),
                Box::new(|b, a| count(a, "agg.make") < count(b, "agg.make")),
            ),
            (
                ("evm_legalize_cfg_cleanup", "evm_legalize_cfg_cleanup"),
                Box::new(|b, a| blocks(a) < blocks(b)),
            ),
            (
                ("mem_cleanup", "dead_slots"),
                Box::new(|b, a| {
                    count(a, "alloca") < count(b, "alloca")
                        && count(a, "agg.make") == count(b, "agg.make")
                }),
            ),
            (
                ("mem_cleanup", "mem_adce"),
                Box::new(|b, a| {
                    count(a, "agg.make") < count(b, "agg.make")
                        && count(a, "alloca") == count(b, "alloca")
                }),
            ),
            (
                ("mem_cleanup", "mem_cfg_cleanup"),
                Box::new(|b, a| {
                    blocks(a) < blocks(b) && count(a, "agg.make") == count(b, "agg.make")
                }),
            ),
        ];
        for (kinds, does) in &steps {
            assert_step_does(&changes, *kinds, does);
        }
    });
}

/// `%return_value` and the functions it calls are only called after a call that never returns, which
/// the cleanup after the legalization trims, so the prune before the validation drops them: it lists
/// their names, which the section's IR no longer has, and the cleanup read that the callee never
/// returns.
#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures/sonatina_ir_semantic", glob: "semantic_never_returning_recv_returns_emit_sonatina_ir.fe")]
fn sidecar_lists_the_functions_the_prune_before_validation_drops(fixture: Fixture<&str>) {
    with_top_mod_for_source(&fixture, |db, top_mod| {
        let sidecars = checked_sidecars(db, top_mod, OptLevel::O0);
        let json = serde_json::to_value(&sidecars["C"]).unwrap();
        let runtime = array(&json["sections"])
            .iter()
            .find(|section| section["name"] == "runtime")
            .unwrap();
        let lowering = &runtime["lowering"];
        let passes = array(&lowering["pre_machine_steps"]["passes"]);
        let pass = |kind: &str| passes.iter().find(|pass| pass["kind"] == kind).unwrap();
        let dropped = array(&pass("post_validate_prune")["removed"]);
        assert!(!dropped.is_empty(), "the prune drops no function");
        let source_ir = lowering["source_ir"].as_str().unwrap();
        for name in dropped {
            let name = name.as_str().unwrap();
            assert!(
                array(&lowering["pre_machine_steps"]["lowered"])
                    .iter()
                    .any(|snap| snap["func"] == name),
                "{name} was not a function of the section"
            );
            assert!(
                !source_ir.contains(&format!("%{name}(")),
                "{name} is dropped, and still in the section's IR"
            );
        }
        let cleanup = pass("post_evm_legalize_cfg_cleanup");
        let behavior = array(&cleanup["func_behavior"]);
        assert!(
            behavior.iter().any(|summary| summary["noreturn"] == true),
            "no function never returns"
        );
        let changes = pre_step_changes(lowering);
        assert_step_does(
            &changes,
            (
                "post_evm_legalize_cfg_cleanup",
                "post_evm_legalize_cfg_cleanup",
            ),
            |before, after| after.len() < before.len(),
        );
    });
}

/// `ir_unoptimized` is the module as Fe hands it to Sonatina, and `ir` the module the backend compiles:
/// at `-O0` the optimizer changes nothing of this contract, and at `-O1` and `-Os` it inlines most of
/// its functions away.
#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures/sonatina_ir_semantic", glob: "sidecar_names_the_passes_before_memory_legalization.fe")]
fn sidecar_keeps_the_module_before_the_optimizer(fixture: Fixture<&str>) {
    let functions = |ir: &str| ir.lines().filter(|line| line.starts_with("func ")).count();
    with_top_mod_for_source(&fixture, |db, top_mod| {
        let sidecars = checked_sidecars(db, top_mod, OptLevel::O0);
        let sidecar = &sidecars["Snapshot"];
        assert_eq!(sidecar.ir_unoptimized, sidecar.ir);
        for level in [OptLevel::O1, OptLevel::Os] {
            let sidecars = checked_sidecars(db, top_mod, level);
            let sidecar = &sidecars["Snapshot"];
            assert_ne!(sidecar.ir_unoptimized, sidecar.ir, "{level:?}");
            assert!(
                functions(&sidecar.ir) < functions(&sidecar.ir_unoptimized),
                "{level:?}: the optimizer leaves no function fewer"
            );
        }
    });
}

/// The paymaster's runtime gets a phi from GVN's rewrite, so the checks of `checked_sidecars`
/// see an inserted phi with an instruction term.
#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures/sonatina_ir_semantic", glob: "sidecar_gvn_inserted_phi.fe")]
fn sidecar_records_phis_gvn_inserts(fixture: Fixture<&str>) {
    with_top_mod_for_source(&fixture, |db, top_mod| {
        let sidecars = checked_sidecars(db, top_mod, OptLevel::O1);
        let json = serde_json::to_value(&sidecars["Paymaster"]).unwrap();
        let terms = array(&json["sections"])
            .iter()
            .flat_map(|section| array(&section["lowering"]["machine_steps"]["passes"]))
            .flat_map(|pass| array(&pass["steps"]))
            .filter(|step| step["kind"] == "gvn_rewrite")
            .flat_map(|step| array(&step["funcs"]))
            .flat_map(|func| {
                func["facts"]["gvn"]["phis"]
                    .as_array()
                    .into_iter()
                    .flatten()
            })
            .filter(|phi| phi["term"].get("inst").is_some())
            .count();
        assert!(terms > 0, "no inserted phi with an instruction term");
    });
}

#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures/sonatina_ir_semantic", glob: "sidecar_names_constant_table_symbols.fe")]
fn sidecar_names_symbols_of_the_section_ir(fixture: Fixture<&str>) {
    let mut word = [0; 32];
    word[28..].copy_from_slice(&1234567u32.to_be_bytes());
    with_top_mod_for_source(&fixture, |db, top_mod| {
        for level in [OptLevel::O0, OptLevel::O1, OptLevel::Os] {
            let sidecars = checked_sidecars(db, top_mod, level);
            let runtime = sidecars["Table"]
                .sections
                .iter()
                .find(|section| section.name == "runtime")
                .expect("a runtime section");
            let table = runtime
                .symbols
                .iter()
                .find(|symbol| symbol.symbol.starts_with('$'))
                .unwrap_or_else(|| panic!("{level:?}: the runtime has no data"));
            let bytes = hex::decode(&runtime.bytecode).expect("hex");
            assert!(
                bytes[table.offset as usize..(table.offset + table.size) as usize]
                    .windows(32)
                    .any(|window| window == word),
                "{level:?}: {} does not hold the table",
                table.symbol
            );
        }
    });
}

fn sonatina_function_body<'a>(ir: &'a str, symbol_segment: &str) -> Option<&'a str> {
    let header = ir
        .lines()
        .find(|line| line.starts_with("func ") && line.contains(symbol_segment))?;
    let start = ir.find(header)?;
    let body = &ir[start..];
    let end = body.find("\n}\n").map_or(body.len(), |end| end + 2);
    Some(&body[..end])
}

#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures/sonatina_ir_semantic", glob: "packed_hash_words.fe")]
fn packed_hash_exports_only_numeric_words(fixture: Fixture<&str>) {
    with_top_mod_for_source(&fixture, |db, top_mod| {
        for level in [OptLevel::O1, OptLevel::O2] {
            let ir = emit_module_sonatina_ir_optimized(db, top_mod, level, None)
                .expect("packed hash IR should emit");
            let body = sonatina_function_body(&ir, "%contract_runtime_root_Hashes(")
                .expect("hash runtime should emit");
            assert!(
                !body.contains("mstore8"),
                "byte stores in {level:?}:\n{body}"
            );
            assert!(
                !body.contains("[i8;"),
                "expanded byte object in {level:?}:\n{body}"
            );
            assert!(
                !body.contains("obj."),
                "unscalarized hash input in {level:?}:\n{body}"
            );
            assert!(
                !body.contains("phi "),
                "conversion loop in {level:?}:\n{body}"
            );
            // Four ABI return stores, in addition to each preimage's numeric words.
            assert_eq!(
                body.matches("mstore ").count(),
                1 + 1 + 2 + 3 + 4,
                "stores in {level:?}:\n{body}"
            );
            let mut widths = Vec::new();
            for block in body.split("\n    block") {
                if let Some((preimage, hash)) = block.split_once("evm_keccak256 ") {
                    let width: usize = hash
                        .lines()
                        .next()
                        .unwrap()
                        .split_whitespace()
                        .last()
                        .unwrap()
                        .trim_end_matches(".i256;")
                        .parse()
                        .unwrap();
                    assert_eq!(
                        preimage.matches("mstore ").count(),
                        width.div_ceil(32),
                        "preimage in {level:?}:\n{block}"
                    );
                    assert!(
                        !block.contains("br "),
                        "conversion branch in {level:?}:\n{block}"
                    );
                    widths.push(width);
                }
            }
            widths.sort_unstable();
            assert_eq!(widths, [5, 32, 64, 69]);
        }
    });
}

#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures/sonatina_ir_semantic", glob: "zero_sized_const_aggregates_do_not_emit_const_regions.fe")]
fn zero_sized_const_aggregates_do_not_emit_const_regions(fixture: Fixture<&str>) {
    let ir = with_top_mod_for_source(&fixture, |db, top_mod| {
        emit_module_sonatina_ir(db, top_mod).expect("Sonatina IR should emit")
    });

    assert!(
        !ir.contains("global private const"),
        "zero-sized const aggregate should not emit a const global:\n{ir}"
    );
    assert!(
        !ir.contains("const.ref"),
        "zero-sized const aggregate should not emit a const ref:\n{ir}"
    );
    assert!(
        !ir.contains("data $const_region"),
        "zero-sized const aggregate should not emit section data:\n{ir}"
    );
}

#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures/sonatina_ir_semantic", glob: "assert_macro_message_lowers_to_direct_revert_payload.fe")]
fn assert_macro_message_lowers_to_direct_revert_payload(fixture: Fixture<&str>) {
    let ir = with_top_mod_for_source(&fixture, |db, top_mod| {
        emit_module_sonatina_ir(db, top_mod).expect("Sonatina IR should emit")
    });

    assert!(
        ir.contains("evm_revert") && ir.contains("100.i256"),
        "`assert!` with a message should lower to direct Solidity Error(string) revert data:\n{ir}"
    );
}

#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures/sonatina_ir_semantic", glob: "sonatina_function_names_disambiguate_module_conflicts.fe")]
fn sonatina_function_names_disambiguate_module_conflicts(fixture: Fixture<&str>) {
    let ir = with_top_mod_for_source(&fixture, |db, top_mod| {
        emit_module_sonatina_ir(db, top_mod).expect("Sonatina IR should emit")
    });

    let names = sonatina_function_names(&ir);
    let unique_names = names.iter().collect::<HashSet<_>>();
    assert_eq!(
        names.len(),
        unique_names.len(),
        "Sonatina function names must be unique across source modules:\n{ir}"
    );
    assert!(
        names
            .iter()
            .filter(|name| name.ends_with("__same") || name.contains("__same_"))
            .all(|name| name.contains("__left__same") || name.contains("__right__same")),
        "colliding module functions should include their module paths:\n{ir}"
    );
}

#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures/sonatina_ir_semantic", glob: "sonatina_function_names_disambiguate_generic_specializations.fe")]
fn sonatina_function_names_disambiguate_generic_specializations(fixture: Fixture<&str>) {
    let ir = with_top_mod_for_source(&fixture, |db, top_mod| {
        emit_module_sonatina_ir(db, top_mod).expect("Sonatina IR should emit")
    });

    let names = sonatina_function_names(&ir);
    let unique_names = names.iter().collect::<HashSet<_>>();
    assert_eq!(
        names.len(),
        unique_names.len(),
        "Sonatina function names must be unique across generic specializations:\n{ir}"
    );
    assert!(
        names
            .iter()
            .filter(|name| name.starts_with("identity"))
            .all(|name| name.starts_with("identity__g")),
        "colliding generic specializations should include generic identity components:\n{ir}"
    );
}

#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures", glob: "pointer_first_class.fe")]
fn first_class_pointer_fixture_lowers_to_sonatina_ir(fixture: Fixture<&str>) {
    let ir = with_top_mod_for_source(&fixture, |db, top_mod| {
        emit_module_sonatina_ir(db, top_mod).expect("Sonatina IR should emit")
    });

    assert!(
        ir.contains("evm_malloc") && ir.contains("mstore") && ir.contains("mload"),
        "first-class pointer fixture should lower through memory operations:\n{ir}"
    );
}

#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures/sonatina_ir_semantic", glob: "fixed_mem_buffer_exposes_constant_nonescaping_malloc_to_backend.fe")]
fn fixed_mem_buffer_exposes_constant_nonescaping_malloc_to_backend(fixture: Fixture<&str>) {
    let ir = with_top_mod_for_source(&fixture, |db, top_mod| {
        emit_module_sonatina_ir_optimized(db, top_mod, OptLevel::O1, None)
            .expect("optimized Sonatina IR should emit")
    });

    assert!(
        ir.split("\n}\n")
            .any(|body| body.contains("evm_malloc 64.i256") && body.contains("evm_keccak256")),
        "fixed buffers must expose a constant malloc in the consuming function so backend \
         non-escape planning can place it in static scratch memory:\n{ir}"
    );
    assert!(
        ir.split("\n}\n").any(|body| {
            body.contains("evm_malloc 128.i256")
                && body.contains("evm_malloc 64.i256")
                && body.contains("evm_static_call")
        }),
        "fixed precompile input/output buffers must remain constant allocations in the consuming \
         function so backend non-escape planning can place them in static scratch memory:\n{ir}"
    );
}

#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures/sonatina_ir_semantic", glob: "fixed_array_pair_read_leaves_no_loop.fe")]
fn fixed_array_pair_read_leaves_no_loop(fixture: Fixture<&str>) {
    let ir = with_top_mod_for_source(&fixture, |db, top_mod| {
        emit_module_sonatina_ir_optimized(db, top_mod, OptLevel::O1, None)
            .expect("optimized Sonatina IR should emit")
    });
    assert!(
        ir.contains("evm_calldata_load 4.i256") && ir.contains("evm_calldata_load 36.i256"),
        "the elements should load straight from calldata:\n{ir}"
    );
    assert!(
        !ir.contains("obj.") && !ir.contains("phi") && !ir.contains("mload"),
        "the pair should leave no array object, loop or load from memory:\n{ir}"
    );
    // The only allocation left holds the return value.
    assert_eq!(ir.matches("evm_malloc").count(), 1, "{ir}");
}

#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures/sonatina_ir_semantic", glob: "dynamically_indexed_value_is_stored_once.fe")]
fn dynamically_indexed_value_is_stored_once(fixture: Fixture<&str>) {
    let ir = with_top_mod_for_source(&fixture, |db, top_mod| {
        emit_module_sonatina_ir(db, top_mod).expect("Sonatina IR should emit")
    });
    let start = ir.find("%sum(").expect("`sum` should be emitted");
    let body = &ir[start..start + ir[start..].find("\n}\n").expect("`sum` should end")];
    // Each read used to copy the whole array into an object of its own.
    assert_eq!(
        body.matches("obj.alloc [i8; 64]").count(),
        1,
        "one object should hold `block` for every read:\n{body}"
    );
    assert!(
        body.find("obj.alloc [i8; 64]") < body.find("phi"),
        "`block` should be stored where it is defined, before the loop:\n{body}"
    );
}

#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures/sonatina_ir_semantic", glob: "folded_const_data_leaves_no_runtime_data.fe")]
fn folded_const_data_leaves_no_runtime_data(fixture: Fixture<&str>) {
    let lo = {
        let mut word = [0; 32];
        word[28..].copy_from_slice(&0x1234567u32.to_be_bytes());
        word
    };
    with_top_mod_for_source(&fixture, |db, top_mod| {
        // `-O0` neither specializes `clamp` for `LIMITS` nor runs the machine pass round, so
        // the loads stay.
        for level in [OptLevel::O1, OptLevel::Os] {
            let bytecode = fe_codegen::emit_module_sonatina_bytecode(db, top_mod, level, None)
                .expect("bytecode should emit");
            let runtime = &bytecode["Clamp"].runtime;
            // Every load of `LIMITS` folds, so its words have no reader.
            assert!(
                !runtime.windows(32).any(|window| window == lo),
                "`LIMITS` data in the runtime at {level:?}: {}",
                hex::encode(runtime)
            );
        }
    });
}

#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures/sonatina_ir_semantic", glob: "storage_map_root_effect_reports_runtime_root_error.fe")]
fn storage_map_root_effect_reports_runtime_root_error(fixture: Fixture<&str>) {
    let err = with_top_mod_for_source(&fixture, |db, top_mod| {
        emit_module_sonatina_ir(db, top_mod)
            .expect_err("a standalone root cannot take a StorageMap effect")
    });
    let message = err.to_string();
    assert!(
        message.contains("standalone root")
            && message.contains("no caller to supply ordinary effect parameters")
            && message.contains("with (...)"),
        "unexpected error message:\n{message}"
    );
}

#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures/sonatina_ir_semantic", glob: "manual_root_trait_effect_reports_missing_provider.fe")]
fn manual_root_trait_effect_reports_missing_provider(fixture: Fixture<&str>) {
    let err = with_top_mod_for_source(&fixture, |db, top_mod| {
        emit_module_sonatina_ir(db, top_mod)
            .expect_err("a manual contract root cannot take a trait effect")
    });
    let message = err.to_string();
    assert!(
        message.contains("function `runtime`")
            && message.contains("nothing provides its effect `k`")
            && message.contains("with (...)"),
        "unexpected error message:\n{message}"
    );
}

#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures/sonatina_ir_semantic", glob: "storage_map_free_function_compiles_with_concrete_provider.fe")]
fn storage_map_free_function_compiles_with_concrete_provider(fixture: Fixture<&str>) {
    let output = with_top_mod_for_source(&fixture, |db, top_mod| {
        emit_module_sonatina_ir(db, top_mod)
            .expect("StorageMap helpers should compile from a concrete provider")
    });
    assert!(
        output.contains("func private %get_balance") && output.contains("object @C"),
        "concrete-provider StorageMap helper should emit real Sonatina IR:\n{output}"
    );
}

#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures/sonatina_ir_semantic", glob: "sonatina_ir_rejects_target_only_output.fe")]
fn sonatina_ir_rejects_target_only_output(fixture: Fixture<&str>) {
    let err = with_top_mod_for_source(&fixture, |db, top_mod| {
        emit_module_sonatina_ir(db, top_mod).expect_err("empty packages should not emit IR")
    });
    let message = err.to_string();
    assert!(
        message.contains("no root objects") && message.contains("target-only Sonatina IR"),
        "unexpected error message:\n{message}"
    );
}

#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures", glob: "raw_log_emit.fe")]
fn raw_log_emit_sonatina_ir_lowers_native_pointer_provider(fixture: Fixture<&str>) {
    let output = with_top_mod_for_source(&fixture, |db, top_mod| {
        emit_module_sonatina_ir(db, top_mod)
            .expect("native pointer providers should lower for Sonatina")
    });

    assert!(
        output.contains("func private %raw_emit") && output.contains("object @main"),
        "raw_log_emit should emit real Sonatina IR, not target-only output:\n{output}"
    );
}

#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures/sonatina_ir_semantic", glob: "constant_oob_index_terminates_without_continuation_projection.fe")]
fn constant_oob_index_terminates_without_continuation_projection(fixture: Fixture<&str>) {
    let output = with_top_mod_for_source(&fixture, |db, top_mod| {
        emit_module_sonatina_ir(db, top_mod)
            .expect("constant out-of-bounds array access should lower to a panic")
    });

    assert!(
        output.contains("evm_revert_word 1313373041.i32 50.i256;"),
        "constant out-of-bounds array access should lower to a `Panic(0x32)` revert:\n{output}"
    );
    assert!(
        !output.contains("br 1.i1"),
        "constant out-of-bounds array access should not emit a conditional true branch plus continuation:\n{output}"
    );
    assert!(
        !output.contains("obj_index") && !output.contains("const_index"),
        "constant out-of-bounds array access should not continue into index projection IR:\n{output}"
    );
}

#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures/sonatina_ir_semantic", glob: "nonreturning_continuation_does_not_root_live_storage.fe")]
fn nonreturning_continuation_does_not_root_live_storage(fixture: Fixture<&str>) {
    let output = with_top_mod_for_source(&fixture, |db, top_mod| {
        emit_module_sonatina_ir(db, top_mod).expect("Sonatina IR should emit")
    });
    let demand = sonatina_function_body(&output, "%demand(").expect("`demand` should be emitted");

    assert!(
        !demand.contains("obj.alloc"),
        "a borrow after a nonreturning call must not give the value returned on the live path runtime storage:\n{demand}"
    );
}

#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures/sonatina_ir_semantic", glob: "semantic_never_returning_recv_returns_emit_sonatina_ir.fe")]
fn semantic_never_returning_recv_returns_emit_sonatina_ir(fixture: Fixture<&str>) {
    let output = with_top_mod_for_source(&fixture, |db, top_mod| {
        emit_module_sonatina_ir(db, top_mod)
            .expect("semantic never-returning recv arms should emit Sonatina IR")
    });

    assert!(
        output.contains("object @C") && output.contains("evm_invalid"),
        "never-returning recv arms should lower to real terminating IR:\n{output}"
    );
}

#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures/sonatina_ir_semantic", glob: "runtime_abi_head_guard_matches_modern_solidity_signed_size_check.fe")]
fn runtime_abi_head_guard_matches_modern_solidity_signed_size_check(fixture: Fixture<&str>) {
    let output = with_top_mod_for_source(&fixture, |db, top_mod| {
        emit_module_sonatina_ir(db, top_mod).expect("Sonatina IR should emit")
    });

    assert!(
        output.lines().any(|line| {
            line.contains("call %")
                && line.contains("validate_runtime_head")
                && line.contains("4.i256 32.i256")
        }),
        "runtime decoder should validate its one-word head after the selector:\n{output}"
    );
    assert!(
        output.lines().any(|line| {
            line.contains("call %")
                && line.contains("validate_runtime_head")
                && line.contains("4.i256 0.i256")
        }),
        "zero-argument runtime decoder should retain its empty-head path:\n{output}"
    );

    let guard = sonatina_function_body(&output, "validate_runtime_head")
        .expect("Sol ABI should provide runtime head validation");
    let comparisons = guard
        .lines()
        .filter(|line| line.contains(" = lt ") || line.contains(" = slt "))
        .collect::<Vec<_>>();
    assert_eq!(
        comparisons.len(),
        1,
        "Sol runtime head validation should use one size comparison:\n{guard}"
    );
    assert!(
        comparisons[0].contains(" = slt "),
        "Sol runtime head validation should use Solidity's signed size comparison:\n{guard}"
    );
}

// Sonatina IR tests only run on fixtures that the backend currently supports. Unsupported
// fixtures will produce LowerError::Unsupported, which we skip gracefully.
fixture_shards!(
    sonatina_ir_snap,
    concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures"),
    "*.fe",
    DriverDataBase::default,
    check_sonatina_ir,
);

fn check_sonatina_ir(db: &mut DriverDataBase, fixture: &test_utils::fixtures::Fixture) {
    let _logging = test_utils::setup_test_tracing();
    let file_url = Url::from_file_path(fixture.path()).expect("fixture path should be absolute");
    let file = db
        .workspace()
        .touch(db, file_url, Some(fixture.content().to_string()));
    let top_mod = db.top_mod(file);

    let output = match emit_module_sonatina_ir(db, top_mod) {
        Ok(ir) => ir,
        Err(fe_codegen::LowerError::Unsupported(msg)) => {
            info!("SKIP {}: unsupported ({msg})", fixture.path());
            return;
        }
        Err(err) => panic!("Sonatina IR lowering failed: {err}"),
    };

    // Store snapshots in the sonatina_ir/ subdirectory.
    let fixture_path = Path::new(fixture.path());
    let fixture_name = fixture_path.file_stem().unwrap().to_str().unwrap();
    let snapshot_dir = fixture_path.parent().unwrap().join("sonatina_ir");

    let mut settings = Settings::new();
    settings.set_snapshot_path(snapshot_dir);
    settings.set_input_file(fixture.path());
    settings.set_prepend_module_to_snapshot(false);
    settings.bind(|| {
        _insta::assert_snapshot!(fixture_name, output);
    });
}

#[dir_test(dir: "$CARGO_MANIFEST_DIR/tests/fixtures/sonatina_ir_semantic", glob: "maybe_mut_bodies_share_callees.fe")]
fn maybe_mut_bodies_share_callees(fixture: Fixture<&str>) {
    let ir = with_top_mod_for_source(&fixture, |db, top_mod| {
        emit_module_sonatina_ir(db, top_mod).expect("Sonatina IR should emit")
    });

    let notes = ir
        .lines()
        .filter(|line| line.starts_with("func ") && line.contains("note"))
        .count();
    assert_eq!(
        notes, 1,
        "both bodies of `slot` should call one instance of `note`:\n{ir}"
    );
}
