//! The path rules of `devtools/test.py` match the workspace's layout
//! (`docs/testing.md`, "Selection: the workspace graph is the selection
//! graph", "Selecting GPU tiers in cargo"). A path rule gives a crate the
//! files that lie in none ([`fb_doc_check::graph::parse_rules`]), and this
//! fails when a rule names a source that does not exist or a crate that is
//! not a member, or a `kernels/` directory of the workspace is one the rule
//! does not cover or has no crate beside it that links it (`<module>/sys/`,
//! or `<module>/gpu/` for a module with no `-sys` crate), or a kernel
//! library links or includes another ([`cross_links`]), which the rule's
//! mapping of a module's kernels to that one crate alone would then miss.
//! It reads the same `CMakeLists.txt` files for a CUDA device link
//! ([`device_links`]), which `docs/gpu_layer.md`, "Build", rules out.
//!
//! Tier 3: it reads text and runs `cargo metadata`, and links nothing.

#![expect(clippy::unwrap_used, reason = "a test binary")]
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use fb_doc_check::graph::{
    Graph, KERNELS_ACTION, RULES_FN, Rule, parse_rules, read_graph, rule_actions,
};
use fb_doc_check::{workspace_dirs, workspace_root};

/// One alternative of a rule's pattern as a path: `^` and `$` dropped and
/// `\.` unescaped, with `[^/]+` (one path component) split out: the part
/// before it, and the part after it if there is one.
fn literal(alternative: &str) -> (String, Option<String>) {
    let a = alternative
        .trim_start_matches('^')
        .trim_end_matches('$')
        .replace("\\.", ".");
    match a.split_once("[^/]+") {
        Some((head, tail)) => (head.to_owned(), Some(tail.to_owned())),
        None => (a, None),
    }
}

/// Every directory named `kernels` under `dir`, relative to `base`, with
/// `target` and hidden directories skipped.
fn kernels_dirs(dir: &Path, base: &Path, out: &mut Vec<String>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = entries.map(|e| e.unwrap().path()).collect();
    entries.sort();
    for e in entries.into_iter().filter(|e| e.is_dir()) {
        let name = e.file_name().unwrap().to_string_lossy().into_owned();
        if name == "target" || name.starts_with('.') || name.starts_with("build") {
            continue;
        }
        if name == "kernels" {
            let rel = e.strip_prefix(base).unwrap_or(&e);
            out.push(format!("{}/", rel.to_string_lossy()));
        } else {
            kernels_dirs(&e, base, out);
        }
    }
}

/// The path rules' failures. `exists` says whether a repo-relative path
/// exists; `kernels` is every `kernels/` directory of the workspace,
/// repo-relative.
fn check_rules(
    rules: &[Rule],
    g: &Graph,
    exists: &dyn Fn(&str) -> bool,
    kernels: &[String],
) -> Vec<String> {
    let mut failures = Vec::new();
    if !rules.iter().any(|r| r.target.is_none()) {
        failures.push(format!(
            "devtools/test.py: no kernels rule (`{KERNELS_ACTION}`) found in {RULES_FN}"
        ));
    }
    let member_dirs: BTreeMap<String, &str> = g
        .members
        .iter()
        .map(|(name, (dir, _))| (format!("{dir}/"), name.as_str()))
        .collect();
    for r in rules {
        let edge = format!(
            "{} -> {}",
            r.source,
            r.target.as_deref().unwrap_or("its module's -sys crate")
        );
        if let Some(target) = &r.target
            && !member_dirs.contains_key(target)
        {
            failures.push(format!(
                "devtools/test.py: path rule {edge}: {target} is no member's directory"
            ));
        }
        if r.pattern.is_empty() {
            if !exists(&r.source) {
                failures.push(format!(
                    "devtools/test.py: path rule {edge}: {} does not exist",
                    r.source
                ));
            }
            continue;
        }
        for alternative in r.pattern.split('|') {
            let (head, tail) = literal(alternative);
            if !exists(&head) {
                failures.push(format!(
                    "devtools/test.py: path rule {edge}: {head} does not exist"
                ));
            }
            if tail.is_some() && r.target.is_some() {
                failures.push(format!(
                    "devtools/test.py: path rule {edge}: a pattern over a path component \
                     this test reads only for the kernels rule"
                ));
            }
        }
        if r.target.is_none() {
            for dir in kernels {
                let covered = r.pattern.split('|').any(|alt| match literal(alt) {
                    (head, Some(tail)) => dir.strip_prefix(&head).is_some_and(|rest| {
                        rest.strip_suffix(&tail)
                            .is_some_and(|m| !m.is_empty() && !m.contains('/'))
                    }),
                    (head, None) => dir.starts_with(&head),
                });
                if !covered {
                    failures.push(format!(
                        "devtools/test.py: path rule {edge}: {dir} is a kernels directory \
                         the rule does not cover"
                    ));
                }
                // The crate beside the kernels that links them: `sys/`, or
                // `gpu/` for a module with no `-sys` crate (`fb-recipes`, `fb-mp2`,
                // `fb-cc`, `fb-ci`, `fb-core-gpu`).
                let module = dir.trim_end_matches("kernels/");
                let sys = [format!("{module}sys/"), format!("{module}gpu/")]
                    .into_iter()
                    .find(|d| member_dirs.contains_key(d))
                    .unwrap_or_else(|| format!("{module}sys/"));
                match member_dirs.get(&sys) {
                    Some(name) if g.members[*name].1 => {}
                    Some(name) => failures.push(format!(
                        "devtools/test.py: path rule {edge}: {dir} is wrapped by {name} \
                         ({sys}), which declares no links, so the rule does not reach it"
                    )),
                    None => failures.push(format!(
                        "devtools/test.py: path rule {edge}: {dir} has no -sys crate at {sys} \
                         wrapping it"
                    )),
                }
            }
        }
    }
    failures
}

/// A kernel library's links to or includes of another, from the
/// `CMakeLists.txt` of `<module>/kernels/`: outside comments, a
/// `fb_<other>_kernels` target or a `../<other>/kernels` path. The kernels
/// rule gives a module's kernels to its own `-sys` crate only, so a library
/// that reached another's would leave that one's crates unselected.
fn cross_links(module: &str, cmake: &str) -> Vec<String> {
    let own = format!("fb_{module}_kernels");
    let mut failures = Vec::new();
    for line in cmake.lines() {
        let code = line.split('#').next().unwrap_or("");
        for word in code.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
            if word.starts_with("fb_") && word.ends_with("_kernels") && word != own {
                failures.push(format!(
                    "{module}/kernels/CMakeLists.txt: names {word}: a kernel library \
                     that links another breaks devtools/test.py's kernels rule"
                ));
            }
        }
        if code.contains("../") && code.contains("/kernels") {
            failures.push(format!(
                "{module}/kernels/CMakeLists.txt: `{}` reaches another module's \
                 kernels, which devtools/test.py's kernels rule does not follow",
                code.trim()
            ));
        }
    }
    failures
}

/// A CUDA device link in `file`'s CMake, outside comments: separable
/// compilation on, its device link resolved, or relocatable device code.
/// Each `.cu` of a kernel library is its own module, which the runtime
/// loads alone at its first launch; one device link makes the library one
/// module, loaded whole at every process's first launch. And the
/// library's link must refuse an undefined symbol, which is where a
/// launcher's specialization that no unit defines shows with no device link:
/// `requires_no_undefined` says whether `file` is the one that makes the
/// targets, the root's `fb_add_kernel_library`.
fn device_links(file: &str, cmake: &str, requires_no_undefined: bool) -> Vec<String> {
    const LINKING: [&str; 3] = [
        "CUDA_SEPARABLE_COMPILATION ON",
        "CUDA_RESOLVE_DEVICE_SYMBOLS",
        "-rdc",
    ];
    let mut failures = Vec::new();
    let mut no_undefined = false;
    for line in cmake.lines() {
        let code = line.split('#').next().unwrap_or("");
        let code = code.split_whitespace().collect::<Vec<_>>().join(" ");
        no_undefined |= code.contains("--no-undefined");
        if let Some(word) = LINKING.iter().find(|w| code.contains(*w)) {
            failures.push(format!(
                "{file}: `{code}` ({word}) gives a kernel library a CUDA device link, \
                 which loads it whole at a process's first launch (docs/gpu_layer.md, \"Build\")"
            ));
        }
    }
    if requires_no_undefined && !no_undefined {
        failures.push(format!(
            "{file}: a kernel library's link passes no --no-undefined, so a launcher's \
             specialization that no unit defines links (docs/gpu_layer.md, \"Build\")"
        ));
    }
    failures
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: runs cargo as a child, a process Miri cannot spawn"
)]
fn the_path_rules_match_the_layout() {
    let root = workspace_root();
    let test_py =
        std::fs::read_to_string(root.join("devtools/testpy/selection.py")).expect("selection.py");
    let rules = parse_rules(&test_py);
    assert_eq!(
        rules.len(),
        rule_actions(&test_py),
        "devtools/test.py: {RULES_FN} gives files to crates in a form this test does not read: {rules:?}"
    );
    let mut kernels = Vec::new();
    for dir in workspace_dirs() {
        kernels_dirs(&dir, &root, &mut kernels);
    }
    let mut failures = check_rules(&rules, read_graph(), &|p| root.join(p).exists(), &kernels);
    for dir in &kernels {
        let module = dir.strip_suffix("/kernels/").unwrap_or(dir);
        let cmake =
            std::fs::read_to_string(root.join(dir).join("CMakeLists.txt")).unwrap_or_default();
        failures.extend(cross_links(module, &cmake));
        failures.extend(device_links(&format!("{dir}CMakeLists.txt"), &cmake, false));
    }
    let top = std::fs::read_to_string(root.join("CMakeLists.txt")).expect("CMakeLists.txt");
    failures.extend(device_links("CMakeLists.txt", &top, true));
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Catches a path rule that drifted from the layout: a rule naming a crate
/// that is not a member, a source that is gone, and a kernels directory
/// with no `-sys` crate.
#[test]
fn path_rules_parse_and_fail_on_drift() {
    let test_py = "\
KERNELS_PATH = re.compile(r\"^[^/]+/kernels/\")
DOC_PATHS = re.compile(r\"^docs/|^README\\.md$\")


def affected_crates(files):
    for f in files:
        if KERNELS_PATH.match(f):
            f = kernels_sys_dir(f)
        elif f == \"devtools/gone.py\":
            f = \"doc_check/\"
        elif DOC_PATHS.match(f):
            f = \"doc_chek/\"


def other():
    if f == \"x\":
        f = \"y\"
";
    let rules = parse_rules(test_py);
    assert_eq!(rules.len(), 3, "{rules:?}");
    assert_eq!(rule_actions(test_py), 3);
    assert_eq!(rules[2].pattern, "^docs/|^README\\.md$");
    let g = Graph {
        members: [
            ("fb-doc-check".to_owned(), ("doc_check".to_owned(), false)),
            (
                "fb-recipes-sys".to_owned(),
                ("recipes/sys".to_owned(), true),
            ),
        ]
        .into(),
        deps: BTreeMap::new(),
        normal: BTreeMap::new(),
        linking: BTreeSet::new(),
    };
    let exists = |p: &str| ["", "docs/", "README.md"].contains(&p);
    let kernels = ["recipes/kernels/".to_owned(), "fft/kernels/".to_owned()];
    let failures = check_rules(&rules, &g, &exists, &kernels);
    assert_eq!(failures.len(), 3, "{failures:#?}");
    assert!(failures[0].contains("fft/kernels/ has no -sys crate at fft/sys/"));
    assert!(failures[1].contains("devtools/gone.py does not exist"));
    assert!(failures[2].contains("DOC_PATHS -> doc_chek/: doc_chek/ is no member"));
}

/// Catches a kernel library's CUDA device link, in any of its spellings,
/// and a link that accepts an undefined symbol, while comments and the
/// whole-program form pass.
#[test]
fn a_kernel_library_with_a_device_link_fails() {
    let cmake = "\
# one device link, as CUDA_SEPARABLE_COMPILATION ON had
set_target_properties(fb_integrals_kernels PROPERTIES CUDA_SEPARABLE_COMPILATION   ON)
set_target_properties(fb_integrals_kernels PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS ON)
target_compile_options(fb_integrals_kernels PRIVATE -fgpu-rdc)
";
    let failures = device_links("CMakeLists.txt", cmake, true);
    assert_eq!(failures.len(), 4, "{failures:#?}");
    assert!(failures[0].contains("CUDA_SEPARABLE_COMPILATION ON"));
    assert!(failures[1].contains("CUDA_RESOLVE_DEVICE_SYMBOLS"));
    assert!(failures[2].contains("-fgpu-rdc"));
    assert!(failures[3].contains("--no-undefined"));
    let whole = "\
set_target_properties(fb_integrals_kernels PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
target_link_options(fb_integrals_kernels PRIVATE LINKER:--no-undefined)
";
    assert_eq!(
        device_links("CMakeLists.txt", whole, true),
        [] as [String; 0]
    );
    assert_eq!(
        device_links(
            "integrals/kernels/CMakeLists.txt",
            "add_library(x)\n",
            false
        ),
        [] as [String; 0]
    );
}

/// Catches a kernel library that reaches another's, which the kernels rule
/// would leave unselected, while comments and its own target pass.
#[test]
fn a_kernel_library_linking_another_fails() {
    let cmake = "\
# as in ../../recipes/kernels, and fb_recipes_kernels's query
add_library(fb_integrals_kernels SHARED abi.cu)
target_link_libraries(fb_integrals_kernels PRIVATE fb_recipes_kernels)
target_include_directories(fb_integrals_kernels PRIVATE ../../recipes/kernels)
";
    let failures = cross_links("integrals", cmake);
    assert_eq!(failures.len(), 2, "{failures:#?}");
    assert!(failures[0].contains("names fb_recipes_kernels"));
    assert!(failures[1].contains("../../recipes/kernels"));
    assert_eq!(
        cross_links(
            "integrals",
            "add_library(fb_integrals_kernels SHARED abi.cu)\n"
        ),
        [] as [String; 0]
    );
}
