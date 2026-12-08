//! One rule of the register (`docs/rules.md`) that a scan of the Rust
//! sources holds, as a ratchet:
//!
//! - **A helper is written once** (`docs/design.md`, "What already
//!   exists"): a free function of the workspace's non-test code whose name
//!   and signature are those of one in another file is a copy, and the
//!   second file uses the first's instead. Today's copies are [`COPIES`],
//!   and the list may only shrink.
//!
//! A free function is a `fn` item whose every enclosing block is a `mod`'s
//! (top-level, or in an inline module): a method, an associated function, a
//! `fn` nested in another's body, one in an `extern` block or a macro's
//! body is none. Non-test code is every `.rs` of every member that is no
//! test path (`is_test_path`) with its `#[cfg(test)]` modules
//! (`test_modules`) cut. Its signature is the text from `fn` to its body's
//! `{`, generics, parameters, return type and `where` clause, with every
//! space dropped and a trailing comma before a `)` or a `>` dropped, so
//! rustfmt's wrapping does not tell two copies apart. Its qualifiers and
//! visibility are not part of it. `main`, an entry point whose name and
//! signature the toolchain fixes, is no helper.
//!
//! A heuristic: a copy renamed, or with a parameter renamed or retyped,
//! passes (the two `to_mo`s of `steps/src/steps/hessian_response.rs` and
//! `mp2/hessian/response.rs` take different parameters, so are not seen);
//! a function whose body differs but whose name and signature
//! match is still one, as it should be. It covers functions, not
//! constants. Each entry of [`COPIES`] names a function and the files that
//! hold its copies, and it must match the tree exactly: a third copy fails,
//! and so does an entry one of whose copies has gone (the list is shrunk in
//! the PR that removes a copy). Tier 3: it reads files and nothing else.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use fb_doc_check::{code_only, fn_items, is_test_path, test_modules, words, workspace_sources};

/// Today's copies: a function's name and the files, from the repository
/// root, that each hold a free function of that name and one signature.
/// It may only shrink.
const COPIES: &[(&str, &[&str])] = &[
    (
        "batch_width",
        &[
            "integrals/gpu/src/df_eri/lambda.rs",
            "integrals/gpu/src/df_eri/transform.rs",
        ],
    ),
    (
        "block",
        &[
            "integrals/host/src/s_overlap.rs",
            "integrals/host/src/t_kinetic.rs",
        ],
    ),
    (
        "cartesian_block",
        &[
            "integrals/host/src/s_overlap.rs",
            "integrals/host/src/t_kinetic.rs",
        ],
    ),
    (
        "check_library",
        &[
            "core/gpu/src/lib.rs",
            "integrals/sys/src/lib.rs",
            "localization/sys/src/lib.rs",
            "mp2/gpu/src/lib.rs",
            "recipes/gpu/src/lib.rs",
        ],
    ),
    (
        "dot",
        &[
            "orbital_opt/gpu/src/gdm.rs",
            "steps/src/steps/mp2/hessian/response.rs",
        ],
    ),
    (
        "expand",
        &[
            "integrals/host/src/v_potential_en_cubic.rs",
            "integrals/host/src/v_potential_en_hessian.rs",
        ],
    ),
    (
        "has_files",
        &[
            "steps/src/steps/orthogonalizer.rs",
            "steps/src/steps/scf/mod.rs",
        ],
    ),
    (
        "is_negligible",
        &[
            "integrals/host/src/s_overlap.rs",
            "integrals/host/src/t_kinetic.rs",
        ],
    ),
    (
        "least",
        &[
            "steps/src/steps/mo_store.rs",
            "steps/src/steps/mp2/gradient/mod.rs",
            "steps/src/steps/mp2/hessian/df.rs",
            "steps/src/steps/mp2/hessian/mod.rs",
        ],
    ),
    (
        "orbitals_of",
        &[
            "steps/src/steps/mp2/gradient/mod.rs",
            "steps/src/steps/mp2/mod.rs",
        ],
    ),
    (
        "order",
        &["core/gpu/src/device/gpu.rs", "recipes/gpu/src/launch.rs"],
    ),
    (
        "pair_is_negligible",
        &[
            "integrals/host/src/s_overlap.rs",
            "integrals/host/src/t_kinetic.rs",
        ],
    ),
    (
        "planned",
        &[
            "steps/src/steps/mp2/gradient/mod.rs",
            "steps/src/steps/mp2/hessian/mod.rs",
        ],
    ),
    (
        "read_record",
        &[
            "steps/src/steps/hessian_response.rs",
            "steps/src/steps/scf/mod.rs",
        ],
    ),
    (
        "rows",
        &[
            "steps/src/steps/hessian/sum.rs",
            "steps/src/steps/mp2/hessian/sum.rs",
        ],
    ),
    (
        "run",
        &["tools/stamps/src/accd.rs", "tools/stamps/src/main.rs"],
    ),
    (
        "subspace",
        &[
            "orbital_opt/gpu/src/follow.rs",
            "steps/src/steps/scf/stability.rs",
        ],
    ),
    (
        "sum_rule",
        &[
            "steps/src/steps/hessian/sum.rs",
            "steps/src/steps/mp2/hessian/sum.rs",
        ],
    ),
    (
        "terms",
        &[
            "integrals/host/src/v_potential_en_cubic.rs",
            "integrals/host/src/v_potential_en_hessian.rs",
        ],
    ),
];

/// A binary's or a build script's entry point, whose name and signature
/// the toolchain fixes: no helper.
const ENTRY: &str = "main";

/// The `(open, close)` byte offsets of every `{…}` block of `code`
/// ([`code_only`]), in order of their opening.
fn blocks(code: &str) -> Vec<(usize, usize)> {
    let mut open = Vec::new();
    let mut out = Vec::new();
    for (i, c) in code.bytes().enumerate() {
        match c {
            b'{' => {
                open.push(out.len());
                out.push((i, code.len()));
            }
            b'}' => {
                if let Some(k) = open.pop() {
                    out[k].1 = i;
                }
            }
            _ => {}
        }
    }
    out
}

/// Whether the block opening at `open` in `code` is a `mod`'s: the last
/// two words before its `{` are `mod` and the module's name.
fn is_mod_block(code: &str, open: usize) -> bool {
    let head = &code[..open];
    let start = head.rfind([';', '{', '}']).map_or(0, |i| i + 1);
    let w = words(&head[start..]);
    w.len() >= 2 && w[w.len() - 2].1 == "mod"
}

/// `text` with every whitespace character dropped, and a comma before a
/// `)` or a `>` dropped with it.
fn normalized(text: &str) -> String {
    let squeezed: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    squeezed.replace(",)", ")").replace(",>", ">")
}

/// The free functions of one file's non-test code, each its name and
/// signature.
fn free_functions(path: &str, text: &str) -> Vec<(String, String)> {
    if is_test_path(path) {
        return Vec::new();
    }
    let code = code_only(text);
    let tests = test_modules(&code);
    let blocks = blocks(&code);
    fn_items(&code)
        .into_iter()
        .filter(|f| !tests.iter().any(|&(s, e)| s <= f.at && f.at < e))
        .filter(|f| {
            blocks
                .iter()
                .filter(|&&(o, c)| o < f.at && f.at < c)
                .all(|&(o, _)| is_mod_block(&code, o))
        })
        .filter(|f| f.name != ENTRY)
        .filter_map(|f| {
            let (open, _) = f.body?;
            Some((f.name.to_owned(), normalized(&code[f.at..open])))
        })
        .collect()
}

/// Every free function whose name and signature are in two files or more:
/// its name and those files, sorted.
fn copies(files: &[(String, String)]) -> BTreeMap<String, BTreeSet<String>> {
    let mut seen: BTreeMap<(String, String), BTreeSet<String>> = BTreeMap::new();
    for (path, text) in files {
        for key in free_functions(path, text) {
            seen.entry(key).or_default().insert(path.clone());
        }
    }
    let mut out: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for ((name, _), paths) in seen {
        if paths.len() > 1 {
            out.entry(name).or_default().extend(paths);
        }
    }
    out
}

/// Each departure of `files` from `listed`: a copy not listed, a listed one
/// with a file more or fewer, and a listed one no longer copied.
fn failures(files: &[(String, String)], listed: &[(&str, &[&str])]) -> Vec<String> {
    let found = copies(files);
    let listed: BTreeMap<&str, BTreeSet<String>> = listed
        .iter()
        .map(|&(n, ps)| (n, ps.iter().map(|&p| p.to_owned()).collect()))
        .collect();
    let mut out = Vec::new();
    for (name, paths) in &found {
        match listed.get(name.as_str()) {
            None => out.push(format!(
                "`fn {name}` is copied, name and signature, in {paths:?}: use one of them"
            )),
            Some(l) if l != paths => out.push(format!(
                "`fn {name}` is listed in COPIES as in {l:?} but is in {paths:?}: \
                 a copy is never added, and the PR that removes one shrinks its entry"
            )),
            Some(_) => {}
        }
    }
    for (name, l) in &listed {
        if !found.contains_key(*name) {
            out.push(format!(
                "`fn {name}` is listed in COPIES as in {l:?} but is copied no more: drop its entry"
            ));
        }
    }
    out
}

#[test]
fn a_helper_is_written_once() {
    let failures = failures(&workspace_sources(), COPIES);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The two files of the planted cases: `a.rs` holds `helper`.
fn planted(second: &str) -> Vec<(String, String)> {
    vec![
        (
            "a/src/a.rs".to_owned(),
            "pub fn helper(x: u8) -> u8 {\n    x\n}\n".to_owned(),
        ),
        ("b/src/b.rs".to_owned(), second.to_owned()),
    ]
}

#[test]
fn a_function_copied_into_a_second_file_fails() {
    let files = planted(
        "mod inner {\n    fn helper(\n        x: u8,\n    ) -> u8 {\n        x + 1\n    }\n}\n",
    );
    let got = failures(&files, &[]);
    assert_eq!(got.len(), 1, "{got:?}");
    assert!(got[0].contains("`fn helper` is copied"), "{got:?}");
    // Listed, it passes; listed with a file it is no longer in, it fails.
    assert!(failures(&files, &[("helper", &["a/src/a.rs", "b/src/b.rs"])]).is_empty());
    let stale = failures(&planted(""), &[("helper", &["a/src/a.rs", "b/src/b.rs"])]);
    assert!(stale[0].contains("copied no more"), "{stale:?}");
}

#[test]
fn a_method_a_test_and_a_renamed_copy_are_no_copies() {
    let second = "struct S;\nimpl S {\n    fn helper(x: u8) -> u8 { x }\n}\n\
                  fn outer() {\n    fn helper(x: u8) -> u8 { x }\n}\n\
                  #[cfg(test)]\nmod tests {\n    fn helper(x: u8) -> u8 { x }\n}\n\
                  fn helper2(x: u8) -> u8 { x }\nfn helper(x: u16) -> u8 { 0 }\n";
    assert!(failures(&planted(second), &[]).is_empty());
    let mut in_tests = planted("pub fn helper(x: u8) -> u8 { x }\n");
    in_tests[1].0 = "b/tests/b.rs".to_owned();
    assert!(failures(&in_tests, &[]).is_empty());
}
