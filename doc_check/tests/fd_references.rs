//! A committed finite-difference reference names its generator and is
//! guarded (`docs/testing.md`, "Finite-difference references are
//! generated, not recomputed").
//!
//! Every `tests/data/<test>_fd.json` in the workspace's members carries a
//! `provenance` with its `command`, its `revision` and its `card`. The
//! command runs `--test <test>` and `--exact <case>`, and the crate's
//! `tests/<test>.rs` defines that case, which writes only under
//! `FB_WRITE_FD_REFERENCES` (it calls `fd::writing()`), and reads the
//! reference elsewhere (`fd::read(`), where the guard is. It is a text scan:
//! that no test takes a difference outside its generator is not seen.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::path::Path;

use fb_doc_check::{code_only, fn_items, workspace_root};

/// The string value of `key` in `json`'s text, the first one.
fn string_value<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let at = json.find(&format!("\"{key}\""))?;
    let rest = &json[at + key.len() + 2..];
    let open = rest.find('"')?;
    let rest = &rest[open + 1..];
    Some(&rest[..rest.find('"')?])
}

/// The word after `flag` in `command`.
fn after<'a>(command: &'a str, flag: &str) -> Option<&'a str> {
    let mut words = command.split_whitespace();
    words.find(|w| *w == flag)?;
    words.next()
}

/// What is wrong with the reference `name` whose text is `json`, `source`
/// the text of the test file its command names (`None` when the crate has
/// no such file).
fn problems(name: &str, json: &str, source: Option<&str>) -> Vec<String> {
    let mut out = Vec::new();
    if !json.contains("\"provenance\"") {
        out.push(format!("{name}: no provenance"));
    }
    for key in ["revision", "card"] {
        if string_value(json, key).is_none_or(str::is_empty) {
            out.push(format!("{name}: no provenance {key}"));
        }
    }
    let Some(command) = string_value(json, "command") else {
        out.push(format!("{name}: no command that writes it"));
        return out;
    };
    let (Some(test), Some(case)) = (after(command, "--test"), after(command, "--exact")) else {
        out.push(format!(
            "{name}: its command `{command}` names no --test and --exact case"
        ));
        return out;
    };
    let Some(source) = source else {
        out.push(format!(
            "{name}: its command's test `{test}` has no tests/{test}.rs"
        ));
        return out;
    };
    let code = code_only(source);
    let generator = fn_items(&code).into_iter().find(|f| f.name == case);
    match generator.and_then(|f| f.body) {
        None => out.push(format!(
            "{name}: tests/{test}.rs defines no generator case `{case}`"
        )),
        Some((open, close)) => {
            if !code[open..close].contains("fd::writing()") {
                out.push(format!(
                    "{name}: `{case}` writes without asking fd::writing(), so a gate would \
                     take the difference"
                ));
            }
            let outside = format!("{}{}", &code[..open], &code[close..]);
            if !outside.contains("fd::read(") {
                out.push(format!(
                    "{name}: tests/{test}.rs reads the reference nowhere outside its \
                     generator, so no check or guard holds it"
                ));
            }
        }
    }
    out
}

#[test]
fn every_fd_reference_names_its_generator_and_is_guarded() {
    let root = workspace_root();
    let mut found = BTreeSet::new();
    fb_doc_check::files_under(&root, &["json"], &mut found);
    let references: Vec<_> = found
        .into_iter()
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with("_fd.json"))
                && p.parent().is_some_and(|d| d.ends_with("tests/data"))
        })
        .collect();
    assert!(
        references
            .iter()
            .any(|p| p.ends_with("integrals/gpu/tests/data/three_center_hessian_fd.json")),
        "the scan finds the kernel tests' references: {references:?}"
    );
    let mut failures = Vec::new();
    for path in &references {
        let json = std::fs::read_to_string(path).unwrap();
        let name = path.strip_prefix(&root).unwrap().display().to_string();
        let tests = path.parent().and_then(Path::parent).unwrap();
        let source = string_value(&json, "command")
            .and_then(|c| after(c, "--test"))
            .and_then(|t| std::fs::read_to_string(tests.join(format!("{t}.rs"))).ok());
        failures.extend(problems(&name, &json, source.as_deref()));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The fixture: a reference with everything passes, and each missing part
/// fails, named.
#[test]
fn a_reference_without_its_generator_or_guard_fails() {
    let json = r#"{"provenance": {"command": "FB_WRITE_FD_REFERENCES=1 cargo test --test t -- --exact gen", "revision": "abc", "card": "X"}}"#;
    let good = "fn check() { let r = fd::read(TEST); }\n\
                fn gen() { if !fd::writing() { return; } fd::write(); }\n";
    assert!(problems("r", json, Some(good)).is_empty());

    let no_card = json.replace(r#""card": "X""#, r#""card": """#);
    assert!(problems("r", &no_card, Some(good))[0].contains("no provenance card"));
    let no_command = r#"{"provenance": {"revision": "abc", "card": "X"}}"#;
    assert!(problems("r", no_command, Some(good))[0].contains("no command"));
    assert!(problems("r", json, None)[0].contains("has no tests/t.rs"));
    let no_generator = "fn check() { let r = fd::read(TEST); }\n";
    assert!(problems("r", json, Some(no_generator))[0].contains("no generator case `gen`"));
    let always = "fn check() { let r = fd::read(TEST); }\nfn gen() { fd::write(); }\n";
    assert!(problems("r", json, Some(always))[0].contains("fd::writing()"));
    let unguarded = "fn gen() { if !fd::writing() { return; } fd::write(); }\n";
    assert!(problems("r", json, Some(unguarded))[0].contains("reads the reference nowhere"));
}
