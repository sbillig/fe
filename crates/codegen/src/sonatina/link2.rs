//! What lowering emitted for each function of a contract's Sonatina module
//! (`ir_unoptimized` of its sidecar), for the link-2 record.

use std::collections::{BTreeMap, HashMap};

use common::ingot::Ingot;
use driver::DriverDataBase;
use hir::hir_def::TopLevelMod;
use mir::{RuntimePackage, build_runtime_package, runtime::link2::LoweredFunction};

use super::{
    IsolatedObjectCompiler, LowerError, select_ingot_runtime_packages,
    select_runtime_package_contract,
};
use crate::{Optimization, runtime_package::ensure_runtime_package_has_roots};

/// What lowering emitted for each function of each root object of `package`,
/// lowered as its bytecode and its sidecar are.
fn emit_runtime_package_link2_lowering<'db>(
    db: &'db DriverDataBase,
    package: &RuntimePackage<'db>,
    optimization: Optimization,
) -> Result<BTreeMap<String, Vec<LoweredFunction<'db>>>, LowerError> {
    ensure_runtime_package_has_roots(db, package, "link-2 record")?;
    let mut compiler = IsolatedObjectCompiler {
        db,
        package,
        optimization,
        emit_observability: false,
        compiled: HashMap::new(),
        trace_owner: None,
        trace_facts: BTreeMap::new(),
        sidecars: None,
        link2: Some(HashMap::new()),
    };
    let roots: Vec<_> = package
        .root_objects(db)
        .iter()
        .map(|object| object.name(db).clone())
        .collect();
    compiler.compile(&roots)?;
    let mut lowered = compiler.link2.unwrap_or_default();
    roots
        .into_iter()
        .map(|name| {
            let functions = lowered.remove(&name).ok_or_else(|| {
                LowerError::Internal(format!("no link-2 record for compiled object `{name}`"))
            })?;
            Ok((name, functions))
        })
        .collect()
}

pub fn emit_module_link2_lowering<'db>(
    db: &'db DriverDataBase,
    top_mod: TopLevelMod<'db>,
    optimization: impl Into<Optimization>,
    contract: Option<&str>,
) -> Result<BTreeMap<String, Vec<LoweredFunction<'db>>>, LowerError> {
    let package = build_runtime_package(db, top_mod)?;
    let package = select_runtime_package_contract(db, package, contract)?;
    emit_runtime_package_link2_lowering(db, &package, optimization.into())
}

pub fn emit_ingot_link2_lowering<'db>(
    db: &'db DriverDataBase,
    ingot: Ingot<'db>,
    optimization: impl Into<Optimization>,
    contract: Option<&str>,
) -> Result<BTreeMap<String, Vec<LoweredFunction<'db>>>, LowerError> {
    let optimization = optimization.into();
    let mut lowered = BTreeMap::new();
    for package in select_ingot_runtime_packages(db, ingot, contract)? {
        for (name, functions) in emit_runtime_package_link2_lowering(db, &package, optimization)? {
            if lowered.insert(name.clone(), functions).is_some() {
                return Err(LowerError::Internal(format!(
                    "duplicate root object `{name}` across ingot modules"
                )));
            }
        }
    }
    Ok(lowered)
}
