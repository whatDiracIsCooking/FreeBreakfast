//! The workspace graph is the selection graph, and is tested
//! (`docs/testing.md`, "Selection: the workspace graph is the selection
//! graph"; `docs/design.md`, "What it depends on, and what depends on it").
//! It reads the package graph with `guppy` (through `cargo metadata`, so
//! the manifests' own text) and fails when:
//!
//! - a member's reverse dependents pass the bar ([`bar`]), unless [`GLOBAL`]
//!   names it as allowed to be global;
//! - a member is an umbrella: it re-exports a whole workspace crate, or
//!   items of two or more of them, or its crate root holds nothing but
//!   re-exports of them;
//! - a crate that only logs ([`LOG_ONLY`]), or one that offers the logging
//!   macros by re-exporting them ([`LOG_MACROS`]), reaches a handle crate
//!   ([`HANDLES`]) through any edge;
//! - a path rule in `devtools/test.py` (the files that lie in no crate but
//!   belong to one) names a source that does not exist or a crate that is
//!   not a member, or a `kernels/` directory under `rust/` is one the rule
//!   does not cover or has no `-sys` crate wrapping it, or a kernel library
//!   links or includes another ([`cross_links`]), which the rule's mapping
//!   of a module's kernels to its own `-sys` crate alone would then miss;
//! - a member declares a direct dependency its sources never name
//!   ([`check_unused`]), unless [`UNNAMED`] gives the reason;
//! - a member reaches a thread-pool crate ([`POOL_CRATES`]) through any
//!   edge, but rayon and the pool crates below it through
//!   [`RAYON_MEMBER`]'s own edge to rayon, and rustflow and the pool
//!   crates below it through [`RUSTFLOW_MEMBER`]'s own edge to rustflow
//!   (`docs/programming_model.md`, "CPU workers");
//! - a member has no entry in [`REASONS`], an entry names no member, or
//!   an entry's claim ([`Reason`]) is not borne out by the graph, the
//!   `unsafe` list or the path rules, and two members of one directory
//!   family are alike in link footprint, `unsafe` status and dependents
//!   ([`check_reasons`]; `docs/testing.md`, "Selection").
//!
//! Tier 3: it reads text and runs `cargo metadata`, and links nothing.

#![forbid(unsafe_code)]

use fb_doc_check::{code_only, holds_unsafe, is_ident, unsafe_list};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// The members allowed any number of reverse dependents. `fb-core` is
/// depended on by nearly every crate because nearly every crate logs or
/// returns an error, which is the C++ tree's `core` without its handles,
/// and it reaches no handle type ([`LOG_ONLY`]).
const GLOBAL: &[&str] = &["fb-core"];

/// The crates that only log, which must not depend on the handle types
/// (`docs/testing.md`, "Selection": "`core` is split so that a crate which
/// only logs does not depend on the handle types"). `fb-core` holds the
/// logger and the error value over it, and links nothing.
const LOG_ONLY: &[&str] = &["fb-core"];

/// The logging macros' paths, as [`reexports`] flattens them. A crate that
/// re-exports any of them offers itself as a way to log, so a crate that
/// only logs may come to depend on it, and it is held to [`LOG_ONLY`]'s
/// rule: one that also depends on a handle crate would hand the handles to
/// every crate that logs through it. The macros are imported from where
/// they are defined.
const LOG_MACROS: &[&str] = &[
    "log::*",
    "log::trace",
    "log::debug",
    "log::info",
    "log::warn",
    "log::error",
    "log::log",
    "fb_core::*",
    "fb_core::critical",
];

/// The handle types: the safe wrappers over wwr's handles, and the C ABI
/// they wrap.
const HANDLES: &[&str] = &["fb-core-gpu", "wwr-sys"];

/// The most reverse dependents a member outside [`GLOBAL`] may have, for a
/// workspace of `members` members: two thirds of the others, rounded down.
///
/// A fraction, so the bar grows with the tree rather than being outgrown by
/// it. Two thirds sits in the gap between the global crate and the rest:
/// at 19 members (18 others, a bar of 12) the global crate, `fb-core`, sits
/// at 16, 89%, and every other member at 9 or fewer (`fb-molecule` 9,
/// `fb-basis` 7), 50% at most. The highest ordinary crate has three
/// members of headroom, and a crate everything above the core leaves
/// depends on (the C++ tree's `free_breakfast.core`, imported by 154 of
/// 157 GPU test files) fails.
fn bar(members: usize) -> usize {
    members.saturating_sub(1) * 2 / 3
}

/// The graph as the checks see it.
struct Graph {
    /// Each member's package name, with its directory relative to `rust/`
    /// and whether it declares `links`.
    members: BTreeMap<String, (String, bool)>,
    /// Every package's direct dependencies through any edge (normal, build
    /// or dev), by name, members and external crates alike. A dev edge is
    /// followed past its first hop too, as `devtools/test.py`'s selection
    /// follows `cargo metadata`'s resolve graph, so the bar measures the
    /// selection the gate runs.
    deps: BTreeMap<String, BTreeSet<String>>,
    /// [`Graph::deps`]'s normal and build edges alone: what a package's
    /// own build needs, without the edges only its tests add.
    normal: BTreeMap<String, BTreeSet<String>>,
    /// The packages that declare `links` and are not from a registry: each
    /// `-sys` member and `wwr-sys`, the native libraries of this tree's
    /// (rayon-core's key guards against two rayons, and links nothing).
    linking: BTreeSet<String>,
}

impl Graph {
    /// The members that depend on `name` through member edges of `edges`
    /// ([`Graph::deps`] or [`Graph::normal`]) alone, transitively.
    fn reverse_dependents(
        &self,
        edges: &BTreeMap<String, BTreeSet<String>>,
        name: &str,
    ) -> BTreeSet<String> {
        let mut seen = BTreeSet::new();
        let mut todo = vec![name.to_owned()];
        while let Some(n) = todo.pop() {
            for (user, deps) in edges {
                if self.members.contains_key(user) && deps.contains(&n) && seen.insert(user.clone())
                {
                    todo.push(user.clone());
                }
            }
        }
        seen.remove(name);
        seen
    }

    /// A chain of edges from `from` to `to`, `from` first, if there is one.
    fn path(&self, from: &str, to: &str) -> Option<Vec<String>> {
        self.path_without(from, to, &|_, _| false)
    }

    /// [`Graph::path`] with every edge `(a, b)` for which `skip(a, b)` holds
    /// left out.
    fn path_without(
        &self,
        from: &str,
        to: &str,
        skip: &dyn Fn(&str, &str) -> bool,
    ) -> Option<Vec<String>> {
        let mut parent: BTreeMap<String, String> = BTreeMap::new();
        let mut todo = std::collections::VecDeque::from([from.to_owned()]);
        while let Some(n) = todo.pop_front() {
            if n == to {
                let mut chain = vec![n];
                while let Some(p) = parent.get(chain.last().unwrap()) {
                    chain.push(p.clone());
                }
                chain.reverse();
                return Some(chain);
            }
            for d in self.deps.get(&n).into_iter().flatten() {
                if d != from && !parent.contains_key(d) && !skip(&n, d) {
                    parent.insert(d.clone(), n.clone());
                    todo.push_back(d.clone());
                }
            }
        }
        None
    }
}

/// The bar's failures, each naming the crate and its direct reverse edges.
fn check_bar(g: &Graph) -> Vec<String> {
    let mut failures = Vec::new();
    for name in GLOBAL {
        if !g.members.contains_key(*name) {
            failures.push(format!("{name}: in GLOBAL but no member is named so"));
        }
    }
    let limit = bar(g.members.len());
    for name in g.members.keys() {
        if GLOBAL.contains(&name.as_str()) {
            continue;
        }
        let users = g.reverse_dependents(&g.deps, name);
        if users.len() > limit {
            let direct: Vec<String> = g
                .deps
                .iter()
                .filter(|(u, d)| g.members.contains_key(*u) && d.contains(name))
                .map(|(u, _)| format!("{u} -> {name}"))
                .collect();
            failures.push(format!(
                "{name}: {} of the {} other members depend on it, over the bar of {limit} \
                 (two thirds); a crate everything depends on is an umbrella by another name. \
                 Its direct edges: {}",
                users.len(),
                g.members.len() - 1,
                direct.join(", ")
            ));
        }
    }
    failures
}

/// The members that offer the logging macros, each with the first
/// [`LOG_MACROS`] path it re-exports.
fn logging_facades(crates: &[Sources]) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for c in crates {
        let offered = c
            .files
            .iter()
            .flat_map(|(_, text)| reexports(text))
            .find(|path| LOG_MACROS.contains(&path.as_str()));
        if let Some(path) = offered {
            out.insert(c.name.clone(), path);
        }
    }
    out
}

/// The handle check's failures, each naming the chain of edges: for each
/// [`LOG_ONLY`] crate, and for each crate in `facades` (from
/// [`logging_facades`]).
fn check_log_only(g: &Graph, facades: &BTreeMap<String, String>) -> Vec<String> {
    let mut failures = Vec::new();
    for (name, path) in facades {
        for handle in HANDLES {
            if let Some(chain) = g.path(name, handle) {
                failures.push(format!(
                    "{name}: offers the logging macros (`pub use {path}`), so a crate that only \
                     logs may depend on it, but it depends on the handle crate {handle}: {}; \
                     drop the re-export and log through `log` and `fb-core` directly",
                    chain.join(" -> ")
                ));
            }
        }
    }
    for name in LOG_ONLY {
        if !g.members.contains_key(*name) {
            failures.push(format!("{name}: in LOG_ONLY but no member is named so"));
            continue;
        }
        for handle in HANDLES {
            if let Some(chain) = g.path(name, handle) {
                failures.push(format!(
                    "{name}: only logs, but depends on the handle crate {handle}: {}",
                    chain.join(" -> ")
                ));
            }
        }
    }
    failures
}

/// `use` trees flattened to paths, whitespace removed but around `as`:
/// `a::{self, b::*}` is `a::self` and `a::b::*`. A rename's alias is
/// dropped.
fn flatten(prefix: &str, tree: &str, out: &mut Vec<String>) {
    let tree = tree.trim().trim_start_matches("::");
    if let Some(open) = tree.find('{') {
        let head = &tree[..open];
        let close = tree.rfind('}').unwrap_or(tree.len());
        let inner = &tree[open + 1..close.max(open + 1)];
        let mut depth = 0;
        let mut start = 0;
        for (i, c) in inner.char_indices() {
            match c {
                '{' => depth += 1,
                '}' => depth -= 1,
                ',' if depth == 0 => {
                    flatten(&format!("{prefix}{head}"), &inner[start..i], out);
                    start = i + 1;
                }
                _ => {}
            }
        }
        flatten(&format!("{prefix}{head}"), &inner[start..], out);
    } else if !tree.is_empty() {
        let path = tree.split(" as ").next().unwrap_or(tree).trim();
        out.push(format!("{prefix}{path}").replace(' ', ""));
    }
}

/// The paths `source` re-exports with `pub use`, flattened ([`flatten`]);
/// comments and literals are skipped ([`code_only`]), and `pub(crate) use`
/// is no re-export.
fn reexports(source: &str) -> Vec<String> {
    let code = code_only(source);
    let words: Vec<&str> = code.split_whitespace().collect();
    let text = words.join(" ");
    let mut out = Vec::new();
    let mut rest = text.as_str();
    while let Some(at) = rest.find("pub use ") {
        let before = rest[..at].chars().last();
        let tail = &rest[at + "pub use ".len()..];
        let end = tail.find(';').unwrap_or(tail.len());
        if before.is_none_or(|c| !c.is_ascii_alphanumeric() && c != '_') {
            flatten("", tail[..end].trim(), &mut out);
        }
        rest = &tail[end..];
    }
    out
}

/// `source` with comments, literals, attributes and `pub use` statements
/// removed, trimmed: empty when a crate root holds nothing else.
fn beyond_reexports(source: &str) -> String {
    let code = code_only(source);
    let b = code.as_bytes();
    let mut kept = String::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'#' {
            let open = code[i..].find('[').map(|o| i + o);
            if let Some(open) = open
                && code[i + 1..open].trim_matches('!').trim().is_empty()
            {
                let mut depth = 0;
                let mut j = open;
                while j < b.len() {
                    match b[j] {
                        b'[' => depth += 1,
                        b']' => {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                        }
                        _ => {}
                    }
                    j += 1;
                }
                i = j + 1;
                continue;
            }
        }
        kept.push(b[i] as char);
        i += 1;
    }
    let words: Vec<&str> = kept.split_whitespace().collect();
    let mut text = words.join(" ");
    while let Some(at) = text.find("pub use ") {
        let end = text[at..].find(';').map_or(text.len(), |e| at + e + 1);
        text.replace_range(at..end, "");
    }
    text.trim().to_owned()
}

/// One member's sources, for the umbrella check.
struct Sources {
    /// The member's package name.
    name: String,
    /// Each `.rs` under `src/`, by path, with its text.
    files: Vec<(String, String)>,
    /// Its library root's text, if it has one.
    lib: Option<String>,
}

/// The umbrella check's failures. `libs` maps a workspace crate's library
/// name (`fb_core`) to its package name.
fn check_umbrella(crates: &[Sources], libs: &BTreeMap<String, String>) -> Vec<String> {
    let mut failures = Vec::new();
    for c in crates {
        let mut from: BTreeSet<&str> = BTreeSet::new();
        for (file, text) in &c.files {
            for path in reexports(text) {
                let root = path.split("::").next().unwrap_or(&path);
                let Some(target) = libs.get(root) else {
                    continue;
                };
                if target == &c.name {
                    continue;
                }
                from.insert(target.as_str());
                let rest = &path[root.len()..];
                if rest.is_empty() || rest == "::self" || rest == "::*" {
                    failures.push(format!(
                        "{}: {file} re-exports the whole of {target} (`pub use {path}`); \
                         depend on {target} where it is used instead",
                        c.name
                    ));
                }
            }
        }
        if from.len() >= 2 {
            failures.push(format!(
                "{}: re-exports items of {} workspace crates ({}), a prelude; \
                 each user depends on what it uses",
                c.name,
                from.len(),
                from.iter().copied().collect::<Vec<_>>().join(", ")
            ));
        }
        if let Some(lib) = &c.lib
            && !from.is_empty()
            && beyond_reexports(lib).is_empty()
        {
            failures.push(format!(
                "{}: src/lib.rs holds nothing but re-exports of {}; a crate of re-exports is \
                 an umbrella",
                c.name,
                from.iter().copied().collect::<Vec<_>>().join(", ")
            ));
        }
    }
    failures
}

/// A path rule of `devtools/test.py`'s `affected_crates`: the files it
/// covers, and the crate it gives them to.
#[derive(Debug, PartialEq)]
struct Rule {
    /// A repo-relative file (`f == "..."`) or a regex constant's name
    /// (`NAME.match(f)`).
    source: String,
    /// The pattern, for a regex constant; empty for a file.
    pattern: String,
    /// A member's directory relative to the repo root (`rust/doc_check/`),
    /// or `None` for the kernels rule ([`KERNELS_ACTION`]): each module's
    /// `-sys` crate, `rust/<module>/sys/`.
    target: Option<String>,
}

/// The function that holds the path rules.
const RULES_FN: &str = "def affected_crates(";

/// The kernels rule's action: a file under `rust/<module>/kernels/` is
/// given to `rust/<module>/sys/`.
const KERNELS_ACTION: &str = "f = kernels_sys_dir(f)";

/// The lines of `affected_crates` that give a file to a crate
/// (`f = "..."` or [`KERNELS_ACTION`]), so a rule [`parse_rules`] does
/// not understand is a failure rather than a rule silently unchecked.
fn rule_actions(test_py: &str) -> usize {
    let body = test_py.split_once(RULES_FN).map_or("", |(_, b)| b);
    let body = body.split("\ndef ").next().unwrap_or(body);
    body.lines()
        .map(str::trim)
        .filter(|l| l.starts_with("f = \"") || *l == KERNELS_ACTION)
        .count()
}

/// The path rules `test_py` holds: in `affected_crates`, each
/// `if f == "<file>":` or `if NAME.match(f):` (or `elif`) followed by
/// `f = "<member dir>"` or [`KERNELS_ACTION`], with each `NAME`'s
/// `re.compile(r"...")` from the module's top level.
fn parse_rules(test_py: &str) -> Vec<Rule> {
    let Some(body) = test_py.split_once(RULES_FN).map(|(_, b)| b) else {
        return Vec::new();
    };
    let body = body.split("\ndef ").next().unwrap_or(body);
    let lines: Vec<&str> = body
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let mut rules = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let cond = line
            .strip_prefix("elif ")
            .or_else(|| line.strip_prefix("if "))
            .and_then(|c| c.strip_suffix(':'));
        let Some(cond) = cond else { continue };
        let (source, pattern) = if let Some(file) = cond.strip_prefix("f == \"") {
            (file.trim_end_matches('"').to_owned(), String::new())
        } else if let Some(name) = cond.strip_suffix(".match(f)") {
            let decl = format!("\n{name} = re.compile(r\"");
            let Some(pattern) = format!("\n{test_py}")
                .split_once(&decl)
                .and_then(|(_, rest)| rest.split_once("\")"))
                .map(|(p, _)| p.to_owned())
            else {
                continue;
            };
            (name.to_owned(), pattern)
        } else {
            continue;
        };
        let next = lines.get(i + 1).copied().unwrap_or("");
        let target = if let Some(dir) = next.strip_prefix("f = \"") {
            Some(dir.trim_end_matches('"').to_owned())
        } else if next == KERNELS_ACTION {
            None
        } else {
            continue;
        };
        rules.push(Rule {
            source,
            pattern,
            target,
        });
    }
    rules
}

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
/// exists; `kernels` is every `kernels/` directory under `rust/`,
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
        .map(|(name, (dir, _))| (format!("rust/{dir}/"), name.as_str()))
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
                let sys = format!("{}sys/", dir.trim_end_matches("kernels/"));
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
/// `CMakeLists.txt` of `rust/<module>/kernels/`: outside comments, a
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
                    "rust/{module}/kernels/CMakeLists.txt: names {word}: a kernel library \
                     that links another breaks devtools/test.py's kernels rule"
                ));
            }
        }
        if code.contains("../") && code.contains("/kernels") {
            failures.push(format!(
                "rust/{module}/kernels/CMakeLists.txt: `{}` reaches another module's \
                 kernels, which devtools/test.py's kernels rule does not follow",
                code.trim()
            ));
        }
    }
    failures
}

/// The workspace root, `rust/`.
fn rust_root() -> PathBuf {
    let root = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/.."));
    root.canonicalize().unwrap_or(root)
}

/// The workspace's package graph, read with `guppy`, under `--locked` as
/// every cargo call of the gates is, so the test never rewrites
/// `Cargo.lock`.
fn read_graph(root: &Path) -> Graph {
    let graph = guppy::MetadataCommand::new()
        .manifest_path(root.join("Cargo.toml"))
        .other_options(["--locked"])
        .build_graph()
        .expect("cargo metadata over rust/Cargo.toml");
    let mut members = BTreeMap::new();
    for p in graph.workspace().iter() {
        let dir = p.manifest_path().parent().expect("a manifest's directory");
        let dir = dir
            .as_std_path()
            .strip_prefix(root)
            .unwrap_or(dir.as_std_path());
        members.insert(
            p.name().to_owned(),
            (dir.to_string_lossy().into_owned(), p.links().is_some()),
        );
    }
    let mut deps: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut normal: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut linking = BTreeSet::new();
    for p in graph.packages() {
        if p.links().is_some() && p.source().is_local() {
            linking.insert(p.name().to_owned());
        }
        let entry = deps.entry(p.name().to_owned()).or_default();
        let own = normal.entry(p.name().to_owned()).or_default();
        for link in p.direct_links() {
            entry.insert(link.to().name().to_owned());
            if link.normal().is_present() || link.build().is_present() {
                own.insert(link.to().name().to_owned());
            }
        }
    }
    Graph {
        members,
        deps,
        normal,
        linking,
    }
}

#[test]
fn no_member_passes_the_reverse_dependents_bar() {
    let failures = check_bar(&read_graph(&rust_root()));
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Every member's sources under `src/`.
fn read_sources(root: &Path, g: &Graph) -> Vec<Sources> {
    g.members
        .iter()
        .map(|(name, (dir, _))| {
            let mut paths = Vec::new();
            rust_files(&root.join(dir).join("src"), &mut paths);
            let files = paths
                .iter()
                .map(|p| {
                    let rel = p.strip_prefix(root).unwrap_or(p);
                    (
                        rel.to_string_lossy().into_owned(),
                        std::fs::read_to_string(p).unwrap(),
                    )
                })
                .collect();
            let lib = std::fs::read_to_string(root.join(dir).join("src/lib.rs")).ok();
            Sources {
                name: name.clone(),
                files,
                lib,
            }
        })
        .collect()
}

#[test]
fn a_crate_that_only_logs_reaches_no_handle_crate() {
    let root = rust_root();
    let g = read_graph(&root);
    let facades = logging_facades(&read_sources(&root, &g));
    let failures = check_log_only(&g, &facades);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn no_member_is_an_umbrella() {
    let root = rust_root();
    let g = read_graph(&root);
    let libs: BTreeMap<String, String> = g
        .members
        .keys()
        .map(|n| (n.replace('-', "_"), n.clone()))
        .collect();
    let failures = check_umbrella(&read_sources(&root, &g), &libs);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn the_path_rules_match_the_layout() {
    let root = rust_root();
    let repo = root.parent().expect("the repository root").to_owned();
    let test_py = std::fs::read_to_string(repo.join("devtools/test.py")).expect("devtools/test.py");
    let rules = parse_rules(&test_py);
    assert_eq!(
        rules.len(),
        rule_actions(&test_py),
        "devtools/test.py: {RULES_FN} gives files to crates in a form this test does not read: {rules:?}"
    );
    let mut kernels = Vec::new();
    kernels_dirs(&root, &repo, &mut kernels);
    let mut failures = check_rules(
        &rules,
        &read_graph(&root),
        &|p| repo.join(p).exists(),
        &kernels,
    );
    for dir in &kernels {
        let module = dir
            .strip_prefix("rust/")
            .and_then(|d| d.strip_suffix("/kernels/"))
            .unwrap_or(dir);
        let cmake =
            std::fs::read_to_string(repo.join(dir).join("CMakeLists.txt")).unwrap_or_default();
        failures.extend(cross_links(module, &cmake));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Every `.rs` under `dir`.
fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = entries.map(|e| e.unwrap().path()).collect();
    entries.sort();
    for e in entries {
        if e.is_dir() {
            rust_files(&e, out);
        } else if e.extension().is_some_and(|x| x == "rs") {
            out.push(e);
        }
    }
}

/// A graph from `(package, its dependencies)` pairs, every package a member
/// in `rust/<package>/` unless it is in `external`, each edge a normal one,
/// and a package declaring `links` when its name ends in `-sys`.
fn graph(edges: &[(&str, &[&str])], external: &[&str]) -> Graph {
    let mut g = Graph {
        members: BTreeMap::new(),
        deps: BTreeMap::new(),
        normal: BTreeMap::new(),
        linking: BTreeSet::new(),
    };
    for (p, ds) in edges {
        if !external.contains(p) {
            g.members
                .insert((*p).to_owned(), ((*p).to_owned(), p.ends_with("-sys")));
        }
        if p.ends_with("-sys") {
            g.linking.insert((*p).to_owned());
        }
        g.deps.insert(
            (*p).to_owned(),
            ds.iter().map(|d| (*d).to_owned()).collect(),
        );
    }
    g.normal = g.deps.clone();
    g
}

/// Catches a flattening: a new crate that every other member depends on
/// passes the bar, while the global crate does not count against it.
#[test]
fn a_crate_everything_depends_on_fails_the_bar() {
    let mut edges: Vec<(String, Vec<&str>)> = vec![
        ("fb-core".into(), vec![]),
        ("fb-prelude".into(), vec!["fb-core"]),
    ];
    for i in 0..6 {
        edges.push((format!("fb-m{i}"), vec!["fb-prelude", "fb-core"]));
    }
    let edges: Vec<(&str, &[&str])> = edges
        .iter()
        .map(|(p, d)| (p.as_str(), d.as_slice()))
        .collect();
    let failures = check_bar(&graph(&edges, &[]));
    assert_eq!(failures.len(), 1, "{failures:?}");
    assert!(
        failures[0].starts_with("fb-prelude: 6 of the 7"),
        "{}",
        failures[0]
    );
    assert!(
        failures[0].contains("fb-m0 -> fb-prelude"),
        "{}",
        failures[0]
    );
}

/// Catches the split collapsing: the logger reaching the handle types
/// through another crate is named with the whole chain.
#[test]
fn a_logger_reaching_the_handles_fails_with_the_chain() {
    let g = graph(
        &[
            ("fb-core", &["fb-mid"]),
            ("fb-mid", &["fb-core-gpu"]),
            ("fb-core-gpu", &["wwr-sys"]),
            ("wwr-sys", &[]),
        ],
        &["wwr-sys"],
    );
    let failures = check_log_only(&g, &BTreeMap::new());
    assert_eq!(failures.len(), 2, "{failures:?}");
    assert!(
        failures.contains(
            &"fb-core: only logs, but depends on the handle crate fb-core-gpu: \
          fb-core -> fb-mid -> fb-core-gpu"
                .to_owned()
        )
    );
}

/// Catches a logging facade over the handles: a crate that re-exports the
/// logging macros while depending on `fb-core-gpu`. A crate that depends
/// on it without offering them, or whose re-export is commented out, passes,
/// and so does one that offers them and reaches no handle crate.
#[test]
fn a_logging_facade_reaching_the_handles_fails() {
    let src = |name: &str, lib: &str| Sources {
        name: name.to_owned(),
        files: vec![("src/lib.rs".to_owned(), lib.to_owned())],
        lib: Some(lib.to_owned()),
    };
    let crates = [
        src(
            "fb-facade",
            "pub use ::log::{debug, error, info, trace, warn};\n\
             pub use fb_core::critical;\npub fn check() {}\n",
        ),
        src("fb-gpu", "pub fn check() {}\n"),
        src("fb-quiet", "// pub use log::info;\npub fn f() {}\n"),
        src("fb-logs", "pub use fb_core::critical;\n"),
    ];
    let facades = logging_facades(&crates);
    assert_eq!(
        facades.keys().map(String::as_str).collect::<Vec<_>>(),
        ["fb-facade", "fb-logs"]
    );
    assert_eq!(facades["fb-facade"], "log::debug");
    let g = graph(
        &[
            ("fb-core", &["log"]),
            ("fb-core-gpu", &["fb-core", "wwr-sys"]),
            ("wwr-sys", &[]),
            ("log", &[]),
            ("fb-facade", &["fb-core", "fb-core-gpu", "log"]),
            ("fb-gpu", &["fb-core-gpu"]),
            ("fb-quiet", &["fb-core-gpu"]),
            ("fb-logs", &["fb-core"]),
        ],
        &["wwr-sys", "log"],
    );
    let failures = check_log_only(&g, &facades);
    assert_eq!(failures.len(), 2, "{failures:#?}");
    assert!(
        failures[0].starts_with(
            "fb-facade: offers the logging macros (`pub use log::debug`), so a \
             crate that only logs may depend on it, but it depends on the handle crate \
             fb-core-gpu: fb-facade -> fb-core-gpu;"
        ),
        "{}",
        failures[0]
    );
    assert!(
        failures[1].contains("wwr-sys: fb-facade -> fb-core-gpu -> wwr-sys"),
        "{}",
        failures[1]
    );
}

/// Catches each umbrella shape, and leaves a crate that re-exports its own
/// modules and one foreign item alone.
#[test]
fn umbrellas_fail_and_ordinary_reexports_pass() {
    let libs: BTreeMap<String, String> = ["fb_a", "fb_b", "fb_c", "fb_d", "fb_e", "fb_f"]
        .iter()
        .map(|l| ((*l).to_owned(), l.replace('_', "-")))
        .collect();
    let src = |name: &str, lib: &str| Sources {
        name: name.to_owned(),
        files: vec![("src/lib.rs".to_owned(), lib.to_owned())],
        lib: Some(lib.to_owned()),
    };
    let crates = [
        src("fb-a", "pub use fb_b::*;\n"),
        src(
            "fb-b",
            "//! one item\n#![forbid(unsafe_code)]\npub use ::fb_c::Thing;\n",
        ),
        src("fb-c", "pub use {fb_d::X, fb_e::{self as e}};\nfn f() {}\n"),
        src(
            "fb-d",
            "mod m;\npub use m::{Y, Z};\npub use fb_e::critical;\n/* pub use fb_f::*; */\npub fn g() {}\n",
        ),
        src("fb-e", "pub(crate) use fb_f::*;\npub fn h() {}\n"),
    ];
    let failures = check_umbrella(&crates, &libs);
    let names: Vec<&str> = failures
        .iter()
        .map(|f| f.split(':').next().unwrap())
        .collect();
    assert_eq!(
        names,
        ["fb-a", "fb-a", "fb-b", "fb-c", "fb-c"],
        "{failures:#?}"
    );
}

/// Catches a path rule that drifted from the layout: a rule naming a crate
/// that is not a member, a source that is gone, and a kernels directory
/// with no `-sys` crate.
#[test]
fn path_rules_parse_and_fail_on_drift() {
    let test_py = "\
KERNELS_PATH = re.compile(r\"^rust/[^/]+/kernels/\")
DOC_PATHS = re.compile(r\"^rust/docs/|^rust/README\\.md$\")


def affected_crates(files):
    for f in files:
        if KERNELS_PATH.match(f):
            f = kernels_sys_dir(f)
        elif f == \"devtools/gone.py\":
            f = \"rust/doc_check/\"
        elif DOC_PATHS.match(f):
            f = \"rust/doc_chek/\"


def other():
    if f == \"x\":
        f = \"y\"
";
    let rules = parse_rules(test_py);
    assert_eq!(rules.len(), 3, "{rules:?}");
    assert_eq!(rule_actions(test_py), 3);
    assert_eq!(rules[2].pattern, "^rust/docs/|^rust/README\\.md$");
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
    let exists = |p: &str| ["rust/", "rust/docs/", "rust/README.md"].contains(&p);
    let kernels = [
        "rust/recipes/kernels/".to_owned(),
        "rust/fft/kernels/".to_owned(),
    ];
    let failures = check_rules(&rules, &g, &exists, &kernels);
    assert_eq!(failures.len(), 3, "{failures:#?}");
    assert!(failures[0].contains("rust/fft/kernels/ has no -sys crate at rust/fft/sys/"));
    assert!(failures[1].contains("devtools/gone.py does not exist"));
    assert!(failures[2].contains("DOC_PATHS -> rust/doc_chek/: rust/doc_chek/ is no member"));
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
    assert!(
        cross_links(
            "integrals",
            "add_library(fb_integrals_kernels SHARED abi.cu)\n"
        )
        .is_empty()
    );
}

/// The direct dependencies a member may declare without naming them in its
/// sources, as `(member, dependency, reason)`. Each is a package name; the
/// reason is what the edge does that no `use` shows (a `links` crate kept so
/// its link line reaches the binary, a feature switched on in another
/// crate). An entry whose edge is gone, or whose dependency is now named,
/// fails, so the list only holds what it must.
const UNNAMED: &[(&str, &str, &str)] = &[];

/// Where a member's sources name things, each `code_only`: comments and
/// literals blanked, so a crate named in a doc comment or a string is not
/// used.
struct Named {
    /// Every `.rs` under `src/`: the library, the binaries and their unit
    /// tests.
    src: String,
    /// `build.rs`.
    build: String,
    /// Every `.rs` under `tests/`, `benches/` and `examples/`.
    tests: String,
}

/// One direct dependency edge of a member.
struct Dep {
    /// The dependency's package name (`fb-core-gpu`).
    package: String,
    /// The name the member's code calls it by (`fb_core_gpu`): the library
    /// name with any rename applied.
    name: String,
    /// Declared under `[dependencies]`.
    normal: bool,
    /// Declared under `[build-dependencies]`.
    build: bool,
    /// Declared under `[dev-dependencies]`.
    dev: bool,
}

/// Whether `code` holds `name` as a whole identifier.
fn names(code: &str, name: &str) -> bool {
    let b = code.as_bytes();
    code.match_indices(name).any(|(at, _)| {
        let before = at.checked_sub(1).map(|i| b[i]);
        let after = b.get(at + name.len()).copied();
        !before.is_some_and(is_ident) && !after.is_some_and(is_ident)
    })
}

/// The unused-dependency check's failures for one member. A dependency is
/// used where its kind can reach: a normal one in `src/` (named only in the
/// tests, it is a dev-dependency that every reverse dependent inherits), a
/// build one in `build.rs`, and a dev-only one in `src/`, `tests/`,
/// `benches/` or `examples/`. A dev entry beside a normal one adds features
/// to it and needs no use of its own.
fn check_unused(member: &str, deps: &[Dep], code: &Named) -> Vec<String> {
    let mut failures = Vec::new();
    for d in deps {
        if UNNAMED
            .iter()
            .any(|(m, p, _)| *m == member && *p == d.package)
        {
            continue;
        }
        let in_src = names(&code.src, &d.name);
        let in_tests = names(&code.tests, &d.name);
        if d.normal && !in_src {
            failures.push(if in_tests {
                format!(
                    "{member}: depends on {} under [dependencies], but only its tests name \
                     `{}`; move it to [dev-dependencies], so its reverse dependents do not \
                     inherit the edge",
                    d.package, d.name
                )
            } else {
                format!(
                    "{member}: depends on {} under [dependencies], but no source in src/ \
                     names `{}`; remove the edge, or add it to UNNAMED with the reason",
                    d.package, d.name
                )
            });
        }
        if d.build && !names(&code.build, &d.name) {
            failures.push(format!(
                "{member}: depends on {} under [build-dependencies], but build.rs does not \
                 name `{}`; remove the edge, or add it to UNNAMED with the reason",
                d.package, d.name
            ));
        }
        if d.dev && !d.normal && !in_src && !in_tests {
            failures.push(format!(
                "{member}: depends on {} under [dev-dependencies], but no source in src/, \
                 tests/, benches/ or examples/ names `{}`; remove the edge, or add it to \
                 UNNAMED with the reason",
                d.package, d.name
            ));
        }
    }
    failures
}

/// Every member's directory relative to `rust/` and its direct
/// dependencies, by member, read with `guppy` as [`read_graph`] reads them.
fn read_deps(root: &Path) -> BTreeMap<String, (String, Vec<Dep>)> {
    let graph = guppy::MetadataCommand::new()
        .manifest_path(root.join("Cargo.toml"))
        .other_options(["--locked"])
        .build_graph()
        .expect("cargo metadata over rust/Cargo.toml");
    let mut out = BTreeMap::new();
    for p in graph.workspace().iter() {
        let dir = p.manifest_path().parent().expect("a manifest's directory");
        let dir = dir
            .as_std_path()
            .strip_prefix(root)
            .unwrap_or(dir.as_std_path());
        let deps = p
            .direct_links()
            .map(|l| Dep {
                package: l.to().name().to_owned(),
                name: l.resolved_name().to_owned(),
                normal: l.normal().is_present(),
                build: l.build().is_present(),
                dev: l.dev().is_present(),
            })
            .collect();
        out.insert(
            p.name().to_owned(),
            (dir.to_string_lossy().into_owned(), deps),
        );
    }
    out
}

/// The intra-doc link targets in `source`'s doc comments, one per line:
/// the path in `` [`a::b`] ``, `[a::b]`, `[text](a::b)` or
/// ``[text](`a::b`)``. rustdoc resolves each against the crate's
/// dependencies, so a crate a doc comment links to is used, and as a normal
/// dependency, since `cargo doc` builds a library without its
/// dev-dependencies.
fn doc_links(source: &str) -> String {
    let mut out = Vec::new();
    for line in source.lines() {
        let t = line.trim_start();
        if !(t.starts_with("///") || t.starts_with("//!")) {
            continue;
        }
        for (at, open) in t.match_indices(['[', '(']) {
            if open == "(" && !t[..at].ends_with(']') {
                continue;
            }
            let rest = t[at + 1..].trim_start_matches('`');
            let end = rest
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == ':'))
                .unwrap_or(rest.len());
            if rest[..end].contains("::") {
                out.push(&rest[..end]);
            }
        }
    }
    out.join("\n")
}

/// What the check reads of one source: its code ([`code_only`]), then its
/// [`doc_links`].
fn named_in(source: &str) -> String {
    format!("{}\n{}", code_only(source), doc_links(source))
}

/// [`named_in`] of every `.rs` under each of `dirs`, or of `dirs`
/// themselves when they are files.
fn code_under(dirs: &[PathBuf]) -> String {
    let mut paths = Vec::new();
    for d in dirs {
        if d.is_file() {
            paths.push(d.clone());
        } else {
            rust_files(d, &mut paths);
        }
    }
    paths
        .iter()
        .map(|p| named_in(&std::fs::read_to_string(p).unwrap()))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn every_direct_dependency_is_named_in_its_crates_sources() {
    let root = rust_root();
    let members = read_deps(&root);
    let mut failures = Vec::new();
    for (member, dep, _) in UNNAMED {
        let Some((dir, deps)) = members.get(*member) else {
            failures.push(format!("UNNAMED: {member} is no member"));
            continue;
        };
        let Some(d) = deps.iter().find(|d| d.package == *dep) else {
            failures.push(format!("UNNAMED: {member} does not depend on {dep}"));
            continue;
        };
        let dir = root.join(dir);
        let all =
            code_under(&["src", "tests", "benches", "examples", "build.rs"].map(|s| dir.join(s)));
        if names(&all, &d.name) {
            failures.push(format!(
                "UNNAMED: {member} names `{}` now; drop its entry",
                d.name
            ));
        }
    }
    for (member, (dir, deps)) in &members {
        let dir = root.join(dir);
        let code = Named {
            src: code_under(&[dir.join("src")]),
            build: code_under(&[dir.join("build.rs")]),
            tests: code_under(&["tests", "benches", "examples"].map(|s| dir.join(s))),
        };
        failures.extend(check_unused(member, deps, &code));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Catches each kind of unused edge, a crate named only in a comment, a
/// string, a longer identifier or a doc comment's code span among them,
/// and leaves alone a use in a nested path, an intra-doc link, a dev entry
/// that only adds features, and a dev-dependency a unit test names.
#[test]
fn unused_dependencies_fail_and_used_ones_pass() {
    let dep = |name: &str, normal, build, dev| Dep {
        package: name.replace('_', "-"),
        name: name.to_owned(),
        normal,
        build,
        dev,
    };
    let deps = [
        dep("fb_used", true, false, true),
        dep("fb_only_tested", true, false, false),
        dep("fb_unused", true, false, false),
        dep("fb_prefix", true, false, false),
        dep("fb_build", false, true, false),
        dep("fb_unit", false, false, true),
        dep("fb_dev_unused", false, false, true),
        dep("fb_linked", true, false, false),
        dep("fb_linked_too", true, false, false),
        dep("fb_in_parens", true, false, false),
    ];
    let code = Named {
        src: named_in(
            "//! Runs after [`fb_linked::add`], or [it](fb_linked_too::Thing).\n\
             //! Not a link: (`fb_in_parens::x`).\n\
             use std::{io, fb_used::x};\n// fb_unused\nconst S: &str = \"fb_unused\";\n\
             fn f() { fb_prefix_more::g(); }\n#[cfg(test)] mod t { use fb_unit::*; }\n",
        ),
        build: named_in("fn main() { fb_used::h(); }\n"),
        tests: named_in("use fb_only_tested as t;\n"),
    };
    let failures = check_unused("fb-m", &deps, &code);
    let named: Vec<&str> = failures
        .iter()
        .map(|f| f.split_whitespace().nth(3).unwrap())
        .collect();
    assert_eq!(
        named,
        [
            "fb-only-tested",
            "fb-unused",
            "fb-prefix",
            "fb-build",
            "fb-dev-unused",
            "fb-in-parens"
        ],
        "{failures:#?}"
    );
    assert!(
        failures[0].contains("move it to [dev-dependencies]"),
        "{}",
        failures[0]
    );
}

/// The crates that bring a thread pool or an executor of their own, as
/// `(package, why it is on the list)`. A run's threads are rustflow's
/// executor's, the host integrals' rayon pool's and `fan_out`'s, each
/// reached through its one listed crate (`docs/programming_model.md`, "CPU
/// workers"); clippy's spawn list cannot see a thread a dependency opens,
/// so the graph holds it.
const POOL_CRATES: &[(&str, &str)] = &[
    (
        "rayon",
        "a work-stealing scheduler, the host integrals' alone",
    ),
    ("rayon-core", "rayon's pool itself"),
    (
        "tokio",
        "an async runtime whose file I/O is a blocking thread pool underneath",
    ),
    (
        "async-std",
        "an async runtime with executor threads of its own",
    ),
    ("smol", "an async runtime with executor threads of its own"),
    ("blocking", "smol's thread pool for blocking work"),
    (
        "async-executor",
        "an executor a crate runs on threads of its own",
    ),
    (
        "futures-executor",
        "carries `ThreadPool`, a pool of its own threads",
    ),
    (
        "threadpool",
        "a pool whose `'static` job bound forces every edge buffer behind an `Arc`",
    ),
    (
        "scoped_threadpool",
        "a pool of its own threads, outside the plan's worker count",
    ),
    (
        "crossbeam",
        "carries the work-stealing deques and scoped spawns",
    ),
    (
        "crossbeam-deque",
        "the work-stealing deque a stealing scheduler is built on",
    ),
    (
        "rustflow",
        "an executor with work-stealing threads of its own: the v0.0.4 layer's",
    ),
];

/// The member that may name rayon: the host integrals' crate, whose `pool`
/// module starts the host integrals' threads and whose integral modules
/// only submit tasks to them, called from inside one step
/// (`docs/programming_model.md`, "CPU workers": "The host integrals run on
/// rayon, and nothing else does"). A crate above it reaches rayon only
/// through it.
const RAYON_MEMBER: &str = "fb-integrals-host";

/// The member that may name rustflow: the core that links, whose `flow`
/// module is the v0.0.4 layer's step DAG, whose executor runs the outer
/// graph (`docs/programming_model.md`, "CPU workers": "The v0.0.4 layer's
/// executor"). `flow` re-exports `Executor`, so a crate above it reaches
/// rustflow, and the crossbeam deque below it, only through it.
const RUSTFLOW_MEMBER: &str = "fb-core-gpu";

/// Each member that reaches a [`POOL_CRATES`] package through any edge,
/// with the chain. [`RAYON_MEMBER`]'s own edge to rayon is left
/// out, and so is [`RUSTFLOW_MEMBER`]'s own edge to rustflow, so rayon,
/// rustflow and what lies below them pass through those and fail by any
/// other route: a member naming rayon or rustflow itself, or another crate
/// bringing it.
fn check_pools(g: &Graph) -> Vec<String> {
    let allowed = |a: &str, b: &str| {
        (b == "rayon" && a == RAYON_MEMBER) || (b == "rustflow" && a == RUSTFLOW_MEMBER)
    };
    let mut failures = Vec::new();
    for member in g.members.keys() {
        for (pool, why) in POOL_CRATES {
            if let Some(chain) = g.path_without(member, pool, &allowed) {
                failures.push(format!(
                    "{member}: depends on the pool crate {pool} ({why}): {}; a run's \
                     threads are the executor's and the listed pools' alone (docs/programming_model.md, \
                     \"CPU workers\")",
                    chain.join(" -> ")
                ));
            }
        }
    }
    failures
}

#[test]
fn no_member_depends_on_a_thread_pool_crate() {
    let failures = check_pools(&read_graph(&rust_root()));
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// rayon, and the pool crates below it, pass through [`RAYON_MEMBER`]'s
/// own edge, from it or a member above it; another member naming rayon
/// fails, and so does a pool fb-integrals-host reaches another way.
#[test]
fn rayon_passes_only_through_fb_integrals_host() {
    let g = graph(
        &[
            ("fb-integrals-host", &["rayon", "some-io"]),
            ("fb-step", &["fb-integrals-host"]),
            ("fb-other", &["rayon"]),
            ("some-io", &["tokio"]),
            ("rayon", &["rayon-core"]),
            ("rayon-core", &["crossbeam-deque"]),
            ("crossbeam-deque", &[]),
            ("tokio", &[]),
        ],
        &["rayon", "rayon-core", "crossbeam-deque", "some-io", "tokio"],
    );
    let failures = check_pools(&g);
    assert_eq!(failures.len(), 5, "{failures:#?}");
    assert!(
        failures[0].contains("fb-integrals-host -> some-io -> tokio"),
        "{failures:#?}"
    );
    for (f, pool) in failures[1..4]
        .iter()
        .zip(["rayon", "rayon-core", "crossbeam-deque"])
    {
        assert!(
            f.starts_with(&format!("fb-other: depends on the pool crate {pool} (")),
            "{failures:#?}"
        );
    }
    assert!(
        failures[4].contains("fb-step -> fb-integrals-host -> some-io -> tokio"),
        "{failures:#?}"
    );
}

/// rustflow, and the deque below it, pass through [`RUSTFLOW_MEMBER`]'s own
/// edge, from it or a member above it; another member naming rustflow
/// fails, and so does a pool fb-core-gpu reaches another way.
#[test]
fn rustflow_passes_only_through_fb_core_gpu() {
    let g = graph(
        &[
            ("fb-core-gpu", &["rustflow", "some-io"]),
            ("fb-steps", &["fb-core-gpu"]),
            ("fb-other", &["rustflow"]),
            ("some-io", &["tokio"]),
            ("rustflow", &["crossbeam-deque"]),
            ("crossbeam-deque", &[]),
            ("tokio", &[]),
        ],
        &["rustflow", "crossbeam-deque", "some-io", "tokio"],
    );
    let failures = check_pools(&g);
    assert_eq!(failures.len(), 4, "{failures:#?}");
    assert!(
        failures[0].contains("fb-core-gpu -> some-io -> tokio"),
        "{failures:#?}"
    );
    for (f, pool) in failures[1..3].iter().zip(["crossbeam-deque", "rustflow"]) {
        assert!(
            f.starts_with(&format!("fb-other: depends on the pool crate {pool} (")),
            "{failures:#?}"
        );
    }
    assert!(
        failures[3].contains("fb-steps -> fb-core-gpu -> some-io -> tokio"),
        "{failures:#?}"
    );
}

/// A pool reached directly, or through an external crate, fails with the
/// chain; a member reaching none passes.
#[test]
fn a_pool_crate_anywhere_below_a_member_fails() {
    let g = graph(
        &[
            ("fb-a", &["rayon"]),
            ("fb-b", &["some-io"]),
            ("fb-c", &["fb-core"]),
            ("fb-core", &[]),
            ("some-io", &["tokio"]),
            ("rayon", &["rayon-core"]),
            ("rayon-core", &[]),
            ("tokio", &[]),
        ],
        &["rayon", "rayon-core", "some-io", "tokio"],
    );
    let failures = check_pools(&g);
    assert_eq!(failures.len(), 3, "{failures:#?}");
    assert!(
        failures[0].starts_with("fb-a: depends on the pool crate rayon ("),
        "{failures:#?}"
    );
    assert!(
        failures[1].contains("fb-a -> rayon -> rayon-core"),
        "{failures:#?}"
    );
    assert!(
        failures[2].contains("fb-b -> some-io -> tokio"),
        "{failures:#?}"
    );
}

/// Why a member is a crate of its own rather than a module of a neighbour
/// (`docs/testing.md`, "Selection: the workspace graph is the selection
/// graph"), as [`REASONS`] gives it; [`check_reasons`] holds each claim
/// against the graph or the sources. A neighbour is a member with a direct
/// edge to or from it, of any kind.
#[derive(Clone, Copy, Debug)]
enum Reason {
    /// Its link footprint: it declares `links`, or reaches a package that
    /// does ([`Graph::linking`]), and a neighbour's footprint differs.
    Links,
    /// Its `unsafe` status: it, or a top-level module of it, is on the list
    /// of `docs/programming_model.md` ("Capabilities are enforced by
    /// lints"), its sources hold `unsafe`, and a neighbour is not listed.
    Unsafe,
    /// Its dependents, over every edge as the gate selects: they differ
    /// from those of each neighbour with its link footprint, the pair left
    /// out of both sets. The sentence says how.
    Dependents(&'static str),
    /// [`Reason::Dependents`] over normal and build edges alone, neighbours
    /// included, for a pair the gate selects together whose builds differ:
    /// one side's dependents take the other as a test fixture only.
    NormalDependents(&'static str),
    /// It has no dependents and depends on no member, and a path rule of
    /// `devtools/test.py` gives it files that lie in no crate: a test-only
    /// member selected by paths of its own. Allowed for no other member.
    Paths(&'static str),
}

/// Every member's [`Reason`]. A member with no entry, an entry for no
/// member and a claim the graph or the sources do not bear out all fail.
const REASONS: &[(&str, Reason)] = &[
    (
        "fb-core",
        Reason::Dependents(
            "the logger and the error value, which every member but the two test crates \
             reaches, where each link-free neighbour has its own domain's few readers",
        ),
    ),
    ("fb-core-gpu", Reason::Links),
    (
        "fb-molecule",
        Reason::Dependents(
            "the atoms and the molecule, which `fb-io-xyz` reads without the shells \
             `fb-basis`'s readers need, and `fb-core`'s other readers without either",
        ),
    ),
    (
        "fb-basis",
        Reason::NormalDependents(
            "its normal dependents, the integrals and the atomic SCF, need the type \
             without the compiled-in sets of `fb-io-basis`, which they take only as a \
             test fixture",
        ),
    ),
    (
        "fb-io-basis",
        Reason::NormalDependents(
            "the compiled-in BSE sets, which only the two binaries build in; every other \
             reader of a basis takes them as a test fixture",
        ),
    ),
    (
        "fb-kernel-abi",
        Reason::Dependents(
            "the launch statuses, read by the crates over a kernel library alone, not by \
             `fb-core`'s many readers",
        ),
    ),
    ("fb-recipes-sys", Reason::Links),
    ("fb-integrals-sys", Reason::Links),
    ("fb-localization-sys", Reason::Links),
    (
        "fb-io-xyz",
        Reason::Dependents(
            "the XYZ reader, read by the integrals and the binary, not by the SAD crates \
             that read a molecule",
        ),
    ),
    (
        "fb-io-npy",
        Reason::Dependents(
            "the `.npy` reader and writer, read by the SAD stamps and the integrals, not \
             by the molecule and basis crates",
        ),
    ),
    (
        "fb-io-sad",
        Reason::Dependents(
            "the compiled-in SAD stamps, which only the binary reads; the stamp generator \
             computes them with `fb-sad` instead",
        ),
    ),
    (
        "fb-sad",
        Reason::Dependents(
            "the atomic SCF, read by the stamp generator and the stamps' reader, not by \
             the integrals that read a basis",
        ),
    ),
    (
        "fb-tools-sad",
        Reason::Dependents(
            "the stamp generator, a binary nothing depends on, over crates the run reads \
             too",
        ),
    ),
    (
        "fb-integrals-host",
        Reason::Dependents(
            "the host integrals and their rayon pool, which only the binary reads, over \
             the molecule and basis crates that many read",
        ),
    ),
    ("fb-integrals", Reason::Links),
    ("fb-steps", Reason::Links),
    (
        "fb-device-check",
        Reason::Paths("the bindings' checks, selected by `devtools/rust-bindings.py`"),
    ),
    (
        "fb-doc-check",
        Reason::Paths("the checks of the text, selected by `rust/docs/` and the READMEs"),
    ),
];

/// A member's link footprint: whether it declares `links`, and the
/// packages declaring it that it reaches through any edge.
fn footprint(g: &Graph, name: &str) -> (bool, BTreeSet<String>) {
    let reached = g
        .linking
        .iter()
        .filter(|l| *l != name && g.path(name, l).is_some())
        .cloned()
        .collect();
    (g.linking.contains(name), reached)
}

/// The members with a direct edge of `edges` to or from `name`.
fn neighbours(
    g: &Graph,
    edges: &BTreeMap<String, BTreeSet<String>>,
    name: &str,
) -> BTreeSet<String> {
    g.members
        .keys()
        .filter(|m| {
            *m != name
                && (edges.get(name).is_some_and(|d| d.contains(*m))
                    || edges.get(*m).is_some_and(|d| d.contains(name)))
        })
        .cloned()
        .collect()
}

/// Whether `a` and `b` have the same reverse dependents over `edges`, each
/// set without the other.
fn same_dependents(
    g: &Graph,
    edges: &BTreeMap<String, BTreeSet<String>>,
    a: &str,
    b: &str,
) -> bool {
    let mut ua = g.reverse_dependents(edges, a);
    let mut ub = g.reverse_dependents(edges, b);
    ua.remove(b);
    ub.remove(a);
    ua == ub
}

/// The boundary check's failures. `listed` holds the members the `unsafe`
/// list names, whole or by a module; `holding` the members whose sources
/// hold `unsafe`; `paths` the members a path rule of `devtools/test.py`
/// gives files to. Besides each claim of `reasons`, two members of one
/// directory family (the first component of a directory with more than
/// one, as `core/host` and `core/gpu`) fail when their link footprints,
/// `unsafe` statuses and dependents over every edge and over normal edges
/// all agree, whatever their entries claim.
fn check_reasons(
    g: &Graph,
    reasons: &[(&str, Reason)],
    listed: &BTreeSet<String>,
    holding: &BTreeSet<String>,
    paths: &BTreeSet<String>,
) -> Vec<String> {
    let mut failures = Vec::new();
    let mut seen = BTreeSet::new();
    for (name, reason) in reasons {
        if !seen.insert(*name) {
            failures.push(format!("{name}: two entries in REASONS"));
        }
        if !g.members.contains_key(*name) {
            failures.push(format!("{name}: in REASONS but no member is named so"));
            continue;
        }
        let near = neighbours(g, &g.deps, name);
        let own = footprint(g, name);
        let mut dependents = |edges: &BTreeMap<String, BTreeSet<String>>, what: &str, why: &str| {
            if why.trim().is_empty() {
                failures.push(format!(
                    "{name}: claims {what}, with no sentence saying how"
                ));
            }
            let near = neighbours(g, edges, name);
            for n in near.iter().filter(|n| footprint(g, n) == own) {
                if same_dependents(g, edges, name, n) {
                    failures.push(format!(
                        "{name}: claims {what}, but its dependents and {n}'s are the same, \
                         each without the other, and so is the link footprint: the boundary \
                         buys no selection, so one is a module of the other"
                    ));
                }
            }
        };
        match reason {
            Reason::Links => {
                if !own.0 && own.1.is_empty() {
                    failures.push(format!(
                        "{name}: claims Links, but declares no `links` and reaches no \
                         package that does"
                    ));
                } else if near.iter().all(|n| footprint(g, n) == own) {
                    failures.push(format!(
                        "{name}: claims Links, but every neighbour has its link footprint"
                    ));
                }
            }
            Reason::Unsafe => {
                if !listed.contains(*name) {
                    failures.push(format!(
                        "{name}: claims Unsafe, but is not on the list of \
                         docs/programming_model.md"
                    ));
                } else if !holding.contains(*name) {
                    failures.push(format!(
                        "{name}: claims Unsafe, but its sources hold no `unsafe`"
                    ));
                } else if near.iter().all(|n| listed.contains(n)) {
                    failures.push(format!(
                        "{name}: claims Unsafe, but every neighbour is on the list too"
                    ));
                }
            }
            Reason::Dependents(why) => dependents(&g.deps, "Dependents", why),
            Reason::NormalDependents(why) => {
                dependents(&g.normal, "NormalDependents", why);
            }
            Reason::Paths(why) => {
                let users = g.reverse_dependents(&g.deps, name);
                if !users.is_empty() {
                    failures.push(format!(
                        "{name}: claims Paths, allowed only a member nothing depends on, \
                         but {} depend on it",
                        users.into_iter().collect::<Vec<_>>().join(", ")
                    ));
                }
                let uses: Vec<&str> = near
                    .iter()
                    .filter(|n| g.deps.get(*name).is_some_and(|d| d.contains(*n)))
                    .map(String::as_str)
                    .collect();
                if !uses.is_empty() {
                    failures.push(format!(
                        "{name}: claims Paths, allowed only a test-only member that depends on \
                         no member, but it depends on {}",
                        uses.join(", ")
                    ));
                }
                if !paths.contains(*name) {
                    failures.push(format!(
                        "{name}: claims Paths, but no path rule of devtools/test.py gives \
                         it files"
                    ));
                }
                if why.trim().is_empty() {
                    failures.push(format!("{name}: claims Paths, with no sentence saying how"));
                }
            }
        }
    }
    for name in g.members.keys() {
        if !seen.contains(name.as_str()) {
            failures.push(format!(
                "{name}: no entry in REASONS; give the reason its crate boundary exists, or \
                 make it a module of a neighbour"
            ));
        }
    }
    let family = |name: &str| {
        let dir = &g.members[name].0;
        dir.split_once('/').map(|(f, _)| f.to_owned())
    };
    let names: Vec<&String> = g.members.keys().collect();
    for (i, a) in names.iter().enumerate() {
        for b in &names[i + 1..] {
            if family(a).is_some()
                && family(a) == family(b)
                && footprint(g, a) == footprint(g, b)
                && listed.contains(*a) == listed.contains(*b)
                && same_dependents(g, &g.deps, a, b)
                && same_dependents(g, &g.normal, a, b)
            {
                failures.push(format!(
                    "{a} and {b}: one directory family, with the same link footprint, \
                     `unsafe` status and dependents: one is a module of the other"
                ));
            }
        }
    }
    failures
}

#[test]
fn every_member_states_the_reason_for_its_boundary() {
    let root = rust_root();
    let repo = root.parent().expect("the repository root").to_owned();
    let g = read_graph(&root);
    let doc = std::fs::read_to_string(root.join("docs/programming_model.md"))
        .expect("docs/programming_model.md");
    let listed: BTreeSet<String> = unsafe_list(&doc)
        .iter()
        .map(|e| e.split("::").next().unwrap_or(e).to_owned())
        .collect();
    let holding = read_sources(&root, &g)
        .into_iter()
        .filter(|c| c.files.iter().any(|(_, text)| holds_unsafe(text)))
        .map(|c| c.name)
        .collect();
    let test_py = std::fs::read_to_string(repo.join("devtools/test.py")).expect("devtools/test.py");
    let paths = parse_rules(&test_py)
        .iter()
        .filter_map(|r| r.target.as_deref())
        .filter_map(|dir| {
            g.members
                .iter()
                .find(|(_, (d, _))| format!("rust/{d}/") == dir)
                .map(|(n, _)| n.clone())
        })
        .collect();
    let failures = check_reasons(&g, REASONS, &listed, &holding, &paths);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A fake tree for the boundary cases, every entry of [`GOOD`] true of it:
/// `fb-core` under everything, a linking `fb-a-sys` over `wwr-sys`, two
/// members of the `io` family, and `fb-check`, which nothing depends on.
fn boundary_graph() -> Graph {
    let mut g = graph(
        &[
            ("fb-core", &[]),
            ("wwr-sys", &[]),
            ("fb-a-sys", &["fb-core", "wwr-sys"]),
            ("fb-gpu", &["fb-a-sys", "fb-core"]),
            ("fb-x", &["fb-core"]),
            ("fb-y", &["fb-x", "fb-io-b", "fb-core"]),
            ("fb-z", &["fb-x", "fb-io-b", "fb-core"]),
            ("fb-io-a", &["fb-core"]),
            ("fb-io-b", &["fb-core"]),
            ("fb-run", &["fb-gpu", "fb-y", "fb-z", "fb-io-a"]),
            ("fb-check", &[]),
        ],
        &["wwr-sys"],
    );
    for (name, dir) in [("fb-io-a", "io/a"), ("fb-io-b", "io/b")] {
        g.members.get_mut(name).unwrap().0 = dir.to_owned();
    }
    g
}

/// The entries [`boundary_graph`] passes with.
const GOOD: &[(&str, Reason)] = &[
    ("fb-core", Reason::Unsafe),
    ("fb-a-sys", Reason::Links),
    ("fb-gpu", Reason::Links),
    ("fb-x", Reason::Dependents("read by fb-y and fb-z")),
    ("fb-y", Reason::Dependents("read by the binary")),
    ("fb-z", Reason::Dependents("read by the binary")),
    ("fb-io-a", Reason::Dependents("read by the binary")),
    ("fb-io-b", Reason::Dependents("read by fb-y and fb-z")),
    ("fb-run", Reason::Links),
    ("fb-check", Reason::Paths("selected by its docs")),
];

/// The failures of `reasons` over [`boundary_graph`] edited by `edit`, with
/// `fb-core` on the `unsafe` list and holding it, and a path rule giving
/// files to `fb-check`.
fn boundary_failures(reasons: &[(&str, Reason)], edit: &dyn Fn(&mut Graph)) -> Vec<String> {
    let mut g = boundary_graph();
    edit(&mut g);
    let set = |names: &[&str]| names.iter().map(|n| (*n).to_owned()).collect();
    check_reasons(
        &g,
        reasons,
        &set(&["fb-core"]),
        &set(&["fb-core"]),
        &set(&["fb-check"]),
    )
}

/// [`GOOD`] with each of `changes`' members' entries replaced, or dropped
/// for `None`.
fn with(changes: &[(&str, Option<Reason>)]) -> Vec<(&'static str, Reason)> {
    GOOD.iter()
        .filter_map(|&(n, r)| match changes.iter().find(|(c, _)| *c == n) {
            Some((_, change)) => change.map(|c| (n, c)),
            None => Some((n, r)),
        })
        .collect()
}

/// Moves an edge of `from`, in both [`Graph::deps`] and [`Graph::normal`],
/// from `old` to `new`.
fn move_edge(g: &mut Graph, from: &str, old: &str, new: &str) {
    for edges in [&mut g.deps, &mut g.normal] {
        let e = edges.get_mut(from).unwrap();
        e.remove(old);
        e.insert(new.to_owned());
    }
}

/// Catches the first two shapes: a member with no entry, and an entry
/// naming no member. The fake tree's own entries pass.
#[test]
fn a_member_without_an_entry_or_an_entry_without_a_member_fails() {
    let good = boundary_failures(GOOD, &|_| {});
    assert!(good.is_empty(), "{good:#?}");
    let mut reasons = with(&[("fb-x", None)]);
    reasons.push(("fb-gone", Reason::Links));
    let failures = boundary_failures(&reasons, &|_| {});
    assert_eq!(failures.len(), 2, "{failures:#?}");
    assert!(
        failures[0].starts_with("fb-gone: in REASONS but no member"),
        "{failures:#?}"
    );
    assert!(
        failures[1].starts_with("fb-x: no entry in REASONS"),
        "{failures:#?}"
    );
}

/// Catches the third shape, each claim the graph or the sources do not
/// bear out: `Links` for a member that reaches no `links` package,
/// `Unsafe` for one off the list, `Dependents` against a neighbour with
/// the same dependents (the shape that made the atom crate a module of
/// `fb-molecule`: every dependent of `fb-x` is `fb-y` or one of `fb-y`'s),
/// and `Paths` for a member something depends on, one that depends on a
/// member, or one no path rule names.
#[test]
fn a_claim_the_graph_or_the_sources_do_not_bear_out_fails() {
    let chain = |g: &mut Graph| move_edge(g, "fb-z", "fb-x", "fb-y");
    /// A member, the claim it makes, the edit to the fake tree, and the
    /// start of the failure wanted.
    type Case<'a> = (&'a str, Reason, &'a dyn Fn(&mut Graph), &'a str);
    let cases: [Case; 6] = [
        (
            "fb-io-a",
            Reason::Links,
            &|_| {},
            "fb-io-a: claims Links, but declares no `links`",
        ),
        (
            "fb-x",
            Reason::Unsafe,
            &|_| {},
            "fb-x: claims Unsafe, but is not on the list",
        ),
        (
            "fb-x",
            Reason::Dependents("read by fb-y"),
            &chain,
            "fb-x: claims Dependents, but its dependents and fb-y's are the same",
        ),
        (
            "fb-x",
            Reason::Paths("x"),
            &|_| {},
            "fb-x: claims Paths, allowed only a member nothing depends on, but fb-run, fb-y, \
             fb-z depend on it",
        ),
        (
            "fb-run",
            Reason::Paths("x"),
            &|_| {},
            "fb-run: claims Paths, allowed only a test-only member that depends on no \
             member, but it depends on fb-gpu, fb-io-a, fb-y, fb-z",
        ),
        (
            "fb-run",
            Reason::Paths("x"),
            &|_| {},
            "fb-run: claims Paths, but no path rule",
        ),
    ];
    for (name, reason, edit, want) in cases {
        let failures = boundary_failures(&with(&[(name, Some(reason))]), edit);
        assert!(
            failures.iter().any(|f| f.starts_with(want)),
            "{name}: wanted `{want}` in {failures:#?}"
        );
    }
}

/// Catches the fourth shape: two members of one directory family whose
/// link footprints, `unsafe` statuses and dependents all agree fail
/// whatever they claim, and pass outside one family.
#[test]
fn two_family_members_alike_in_every_respect_fail() {
    let alike = |g: &mut Graph| {
        move_edge(g, "fb-y", "fb-io-b", "fb-core");
        move_edge(g, "fb-z", "fb-io-b", "fb-core");
        g.deps
            .get_mut("fb-run")
            .unwrap()
            .insert("fb-io-b".to_owned());
        g.normal = g.deps.clone();
    };
    let failures = boundary_failures(GOOD, &alike);
    assert_eq!(failures.len(), 1, "{failures:#?}");
    assert!(
        failures[0].starts_with("fb-io-a and fb-io-b: one directory family"),
        "{failures:#?}"
    );
    let apart = |g: &mut Graph| {
        alike(g);
        g.members.get_mut("fb-io-b").unwrap().0 = "io_b".to_owned();
    };
    let failures = boundary_failures(GOOD, &apart);
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A `NormalDependents` claim reads normal and build edges alone: when
/// `fb-x`'s other dependents take `fb-io-a` only as a test fixture, the
/// pair fails `Dependents`, which the gate's selection measures, and
/// passes `NormalDependents`.
#[test]
fn normal_dependents_read_the_normal_edges() {
    let fixture = |g: &mut Graph| {
        for edges in [&mut g.deps, &mut g.normal] {
            edges.get_mut("fb-io-a").unwrap().insert("fb-x".to_owned());
        }
        for user in ["fb-y", "fb-z"] {
            g.deps.get_mut(user).unwrap().insert("fb-io-a".to_owned());
        }
    };
    let failures = boundary_failures(GOOD, &fixture);
    assert_eq!(failures.len(), 2, "{failures:#?}");
    assert!(
        failures[0].starts_with("fb-x: claims Dependents, but its dependents and fb-io-a's"),
        "{failures:#?}"
    );
    let normal = with(&[
        (
            "fb-x",
            Some(Reason::NormalDependents("read by fb-y and fb-z")),
        ),
        (
            "fb-io-a",
            Some(Reason::NormalDependents("a fixture of fb-y and fb-z")),
        ),
    ]);
    let failures = boundary_failures(&normal, &fixture);
    assert!(failures.is_empty(), "{failures:#?}");
}
