mod load;

use std::fmt::Write;

use load::{FIXTURES, compare, with_fixture};
use serde_json::{Value, json};
use spec_ir::{SpecIr, export_ir, ir_text, merge_library};

/// The fixtures with IR golden files, by `tests/fixtures` path.
const GOLDEN: &[&str] = &[
    "scalar_store",
    "erc20",
    "ints",
    "enums",
    "loops",
    "lane_holds",
    "trust",
    "immutables",
    "ir/review",
    "ir/review2",
    "ir/review3",
    "ir/review4",
    "ir/init_pattern",
];

/// The serialized IR of the last contract of `tests/fixtures/<name>.fe`.
fn serialize(name: &str) -> SpecIr {
    with_fixture(name, |db, contracts| {
        export_ir(db, *contracts.last().unwrap()).expect("serialized")
    })
}

/// The contract file of the last contract of `tests/fixtures/<name>.fe`, as
/// `golden/ir/<file>.json` has it, for the last component `file` of `name`.
fn golden(name: &str) {
    let file = name.rsplit('/').next().unwrap();
    compare(
        &format!("ir/{file}.json"),
        &ir_text(&serialize(name).contract),
    );
}

/// The library of all of the golden fixtures, merged, as
/// `golden/ir/library.json` has it: the library each of their contract
/// files is linked against.
#[test]
fn library() {
    let mut libraries = GOLDEN.iter().map(|name| serialize(name).library);
    let mut library = libraries.next().unwrap();
    for other in libraries {
        merge_library(&mut library, &other).expect("libraries merge");
    }
    compare("ir/library.json", &ir_text(&library));
}

/// The keys of the entries of `table` of `file`, in its order.
fn keys(file: &Value, table: &str) -> Vec<String> {
    let entries = file[table].as_array().unwrap().iter();
    entries
        .map(|entry| entry["key"].as_str().unwrap().to_string())
        .collect()
}

/// A key names an entry by what it is: a recv arm by the msg variant it handles, a contract
/// field by its name, a closure by its place among its body's closures, a constant of an enum
/// by the enum's path. So `grown/key_names`, which is `key_names` with a variant and its arm,
/// a field and a statement added before its own, has every key of `key_names`.
#[test]
fn keys_name_entries_by_meaning() {
    let all = |name: &str| -> Vec<String> {
        let ir = serialize(name);
        let tables = [&ir.contract, &ir.library]
            .map(|file| [keys(file, "types"), keys(file, "funcs")].concat());
        tables.concat()
    };
    let (base, grown) = (all("key_names"), all("grown/key_names"));
    let own: Vec<_> = keys(&serialize("key_names").contract, "funcs")
        .into_iter()
        .filter(|key| key.contains("KeyNames") || key.contains("Mode"))
        .collect();
    assert_eq!(
        own,
        [
            "<u256 as key_names::Run<key_names::Mode::Slow>>::run",
            "core::iter::Collection::fold<[u256; 2], u256, {closure 0 in \
             key_names::KeyNames::recv<key_names::KeysMsg::Sum>}>",
            "core::iter::Collection::fold<[u256; 2], u256, {closure 1 in \
             key_names::KeyNames::recv<key_names::KeysMsg::Sum>}>",
            "key_names::KeyNames::init",
            "key_names::KeyNames::recv<_>",
            "key_names::KeyNames::recv<key_names::KeysMsg::Bump>",
            "key_names::KeyNames::recv<key_names::KeysMsg::Sum>",
            "key_names::bump uses (0 mut: key_names::Store = key_names::KeyNames.store as place \
             storage -> key_names::Store key_names::Store)",
            "{closure 0 in key_names::KeyNames::recv<key_names::KeysMsg::Sum>}::call#mut",
            "{closure 1 in key_names::KeyNames::recv<key_names::KeysMsg::Sum>}::call#mut",
        ]
    );
    let renamed: Vec<_> = base.iter().filter(|key| !grown.contains(key)).collect();
    assert!(renamed.is_empty(), "{renamed:?}");
    assert!(grown.contains(&"key_names::KeyNames::recv<key_names::KeysMsg::First>".to_string()));
}

/// A type is keyed in its canonical form: `Tagged<1>`, which leaves the default of its second
/// parameter to the compiler, and `Tagged<1, 2>` are one entry, as a type and as the type an
/// impl is for, and a field that takes the default has its length.
#[test]
fn defaulted_constant_is_evaluated() {
    let ir = serialize("const_default");
    let named = |keys: Vec<String>| -> Vec<String> {
        let of = ["Tagged", "Padded", "Row", "pass"];
        keys.into_iter()
            .filter(|key| of.iter().any(|name| key.contains(name)))
            .collect()
    };
    assert_eq!(
        named(keys(&ir.contract, "types")),
        [
            "const_default::Padded<1, 2>",
            "const_default::Row<const_default::Narrow, 3>",
            "const_default::Tagged<1, 2>",
            "view const_default::Tagged<1, 2>",
        ]
    );
    assert_eq!(
        named(keys(&ir.contract, "funcs")),
        [
            "<const_default::Tagged<1, 2> as const_default::Weigh>::BASE",
            "<const_default::Tagged<1, 2> as const_default::Weigh>::weigh",
            "const_default::pass<const_default::Tagged<1, 2>>",
        ]
    );
    let library = keys(&ir.library, "types");
    for key in ["String<2>", "[u8; 2]", "[u8; 3]"] {
        assert!(
            library.iter().any(|other| other == key),
            "{key}: {library:?}"
        );
    }
}

/// A type the compiler compiles can have no canonical form: a default whose evaluation
/// faults, in a type whose layout never asks for it. It is refused by name.
#[test]
fn unevaluable_default_is_refused() {
    let error = with_fixture("const_default_fault", |db, contracts| {
        export_ir(db, *contracts.last().unwrap()).map(|_| ())
    })
    .expect_err("refused");
    assert!(
        error
            .0
            .contains("the compiler cannot evaluate `Phantom<0, (1 / 0)>`"),
        "{error:?}"
    );
}

/// An impl's two bodies of a `mut?` method, one per mode, have keys of their own, whether a
/// receiver or another parameter tells them apart: the `mut` body is the method at `mut`.
#[test]
fn mode_bodies_have_their_own_keys() {
    let ir = serialize("mode_bodies");
    let keys: Vec<_> = ir.contract["funcs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["key"].as_str().unwrap())
        .filter(|key| key.contains(" as mode_bodies::"))
        .collect();
    assert_eq!(
        keys,
        [
            "<mode_bodies::Halved as mode_bodies::Slot>::slot",
            "<mode_bodies::Halved as mode_bodies::Slot>::slot#mut",
            "<mode_bodies::Picker as mode_bodies::Pick>::pick",
            "<mode_bodies::Picker as mode_bodies::Pick>::pick#mut",
        ]
    );
}

/// Merging is independent of order, and refuses an entry that differs.
#[test]
fn merge() {
    let (a, b) = (
        serialize("scalar_store").library,
        serialize("erc20").library,
    );
    let (mut ab, mut ba) = (a.clone(), b.clone());
    merge_library(&mut ab, &b).unwrap();
    merge_library(&mut ba, &a).unwrap();
    assert_eq!(ab, ba);
    let mut changed = b.clone();
    let entry = changed["funcs"]
        .as_array_mut()
        .unwrap()
        .first_mut()
        .unwrap();
    let key = entry["key"].as_str().unwrap().to_string();
    entry["mayReturn"] = json!(!entry["mayReturn"].as_bool().unwrap());
    let mut merged = a.clone();
    merge_library(&mut merged, &b).unwrap();
    assert_eq!(
        merge_library(&mut merged, &changed),
        Err(format!("the libraries differ in `{key}`"))
    );
    let mut no_funcs = b.clone();
    no_funcs.as_object_mut().unwrap().remove("funcs");
    assert_eq!(
        merge_library(&mut a.clone(), &no_funcs),
        Err("a library without a `funcs` table".to_string())
    );
    let mut other_target = b;
    other_target["target"]["usizeBits"] = json!(64);
    assert!(merge_library(&mut ab, &other_target).is_err());
}

#[test]
fn scalar_store() {
    golden("scalar_store");
}

#[test]
fn erc20() {
    golden("erc20");
}

#[test]
fn ints() {
    golden("ints");
}

#[test]
fn enums() {
    golden("enums");
}

#[test]
fn loops() {
    golden("loops");
}

#[test]
fn lane_holds() {
    golden("lane_holds");
}

#[test]
fn trust() {
    golden("trust");
}

#[test]
fn immutables() {
    golden("immutables");
}

#[test]
fn review4() {
    golden("ir/review4");
}

#[test]
fn review2() {
    golden("ir/review2");
}

#[test]
fn review3() {
    golden("ir/review3");
}

#[test]
fn init_pattern() {
    golden("ir/init_pattern");
}

#[test]
fn review() {
    golden("ir/review");
}

/// Whether each contract of each fixture serializes, or the construct that
/// stops it, as `golden/ir/coverage.txt` has it.
#[test]
fn coverage() {
    let mut report = String::new();
    for &(name, _) in FIXTURES {
        with_fixture(name, |db, contracts| {
            for &contract in contracts {
                let contract_name = contract.name(db).unwrap().data(db);
                let outcome = match export_ir(db, contract) {
                    Ok(_) => "ok".to_string(),
                    Err(error) => error.0,
                };
                writeln!(report, "{name} {contract_name}: {outcome}").unwrap();
            }
        });
    }
    compare("ir/coverage.txt", &report);
}
