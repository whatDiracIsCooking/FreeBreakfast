//! The workspace's package graph, as the graph checks read it.
//!
//! `cargo
//! metadata` run once per test binary ([`package_graph`]), the edges by
//! name ([`Graph`], [`read_graph`]), each member's sources ([`Sources`]),
//! and the path rules of `devtools/test.py` that give a crate the files
//! that lie in none ([`Rule`]). Read by `tests/umbrella.rs`,
//! `tests/path_rules.rs`, `tests/unused_dependencies.rs`,
//! `tests/thread_pools.rs`, `tests/workspace_graph.rs`,
//! `tests/core_self_contained.rs` and `tests/doc_lists.rs`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::OnceLock;

use guppy::graph::PackageGraph;

use crate::{files_under, workspace_root};

/// The workspace's package graph, read once per process and kept.
///
/// It is read with `guppy` through `cargo
/// metadata` over `Cargo.toml` (so the manifests' own text) under
/// `--locked`, as every cargo call of the gates is, so a check never
/// rewrites `Cargo.lock`.
///
/// # Panics
///
/// If `cargo metadata` fails: a manifest that does not parse, or a
/// `Cargo.lock` out of step with the manifests.
#[must_use]
pub fn package_graph() -> &'static PackageGraph {
    static GRAPH: OnceLock<PackageGraph> = OnceLock::new();
    GRAPH.get_or_init(|| {
        guppy::MetadataCommand::new()
            .manifest_path(workspace_root().join("Cargo.toml"))
            .other_options(["--locked"])
            .build_graph()
            .expect("cargo metadata over Cargo.toml")
    })
}

/// The graph as the checks see it, every package by name.
pub struct Graph {
    /// Each member's package name, with its directory relative to the workspace root
    /// and whether it declares `links`.
    pub members: BTreeMap<String, (String, bool)>,
    /// Every package's direct dependencies through any edge (normal, build
    /// or dev), by name, members and external crates alike. A dev edge is
    /// followed past its first hop too, as `devtools/test.py`'s selection
    /// follows `cargo metadata`'s resolve graph, so a check measures the
    /// selection the gate runs.
    pub deps: BTreeMap<String, BTreeSet<String>>,
    /// [`Graph::deps`]'s normal and build edges alone: what a package's
    /// own build needs, without the edges only its tests add.
    pub normal: BTreeMap<String, BTreeSet<String>>,
    /// The packages that declare `links` and are not from a registry: each
    /// `-sys` member and `wwr-sys`, the native libraries of this tree's
    /// (rayon-core's key guards against two rayons, and links nothing).
    pub linking: BTreeSet<String>,
}

impl Graph {
    /// A fake graph for a check's own cases, from `(package, its
    /// dependencies)` pairs: every package a member in `<package>/` unless
    /// it is in `external`, each edge a normal one, and a package declaring
    /// `links` when its name ends in `-sys`.
    #[must_use]
    pub fn fake(edges: &[(&str, &[&str])], external: &[&str]) -> Self {
        let mut g = Self {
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

    /// The members that depend on `name` through member edges of `edges`
    /// ([`Graph::deps`] or [`Graph::normal`]) alone, transitively.
    #[must_use]
    pub fn reverse_dependents(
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
    #[must_use]
    pub fn path(&self, from: &str, to: &str) -> Option<Vec<String>> {
        self.path_without(from, to, &|_, _| false)
    }

    /// [`Graph::path`] with every edge `(a, b)` for which `skip(a, b)` holds
    /// left out.
    #[must_use]
    pub fn path_without(
        &self,
        from: &str,
        to: &str,
        skip: &dyn Fn(&str, &str) -> bool,
    ) -> Option<Vec<String>> {
        let mut parent: BTreeMap<String, String> = BTreeMap::new();
        let mut todo = VecDeque::from([from.to_owned()]);
        while let Some(n) = todo.pop_front() {
            if n == to {
                let mut chain = vec![n];
                while let Some(p) = chain.last().and_then(|c| parent.get(c)) {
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

/// The workspace's [`Graph`], from [`package_graph`]; built once per
/// process and kept.
///
/// # Panics
///
/// As [`package_graph`] does.
#[must_use]
pub fn read_graph() -> &'static Graph {
    static GRAPH: OnceLock<Graph> = OnceLock::new();
    GRAPH.get_or_init(|| {
        let root = workspace_root();
        let graph = package_graph();
        let mut members = BTreeMap::new();
        for p in graph.workspace().iter() {
            let dir = p.manifest_path().parent().expect("a manifest's directory");
            let dir = dir
                .as_std_path()
                .strip_prefix(&root)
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
    })
}

/// One member's sources under `src/`.
pub struct Sources {
    /// The member's package name.
    pub name: String,
    /// Each `.rs` under `src/`, by its path from the workspace root, with its text.
    pub files: Vec<(String, String)>,
    /// Its library root's text, if it has one.
    pub lib: Option<String>,
}

/// Every member's [`Sources`], in `g`'s order.
///
/// # Panics
///
/// If a source under a member's `src/` cannot be read.
#[must_use]
pub fn read_sources(g: &Graph) -> Vec<Sources> {
    let root = workspace_root();
    g.members
        .iter()
        .map(|(name, (dir, _))| {
            let mut paths = BTreeSet::new();
            files_under(&root.join(dir).join("src"), &["rs"], &mut paths);
            let files = paths
                .iter()
                .map(|p| {
                    let rel = p.strip_prefix(&root).unwrap_or(p);
                    (
                        rel.to_string_lossy().into_owned(),
                        std::fs::read_to_string(p)
                            .unwrap_or_else(|e| panic!("{}: {e}", p.display())),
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

/// A path rule of `devtools/test.py`'s `affected_crates`: the files it
/// covers, and the crate it gives them to.
#[derive(Debug, PartialEq, Eq)]
pub struct Rule {
    /// A repo-relative file (`f == "..."`) or a regex constant's name
    /// (`NAME.match(f)`).
    pub source: String,
    /// The pattern, for a regex constant; empty for a file.
    pub pattern: String,
    /// A member's directory relative to the repo root (`doc_check/`),
    /// or `None` for the kernels rule ([`KERNELS_ACTION`]): each module's
    /// `-sys` crate, `<module>/sys/`.
    pub target: Option<String>,
}

/// The function of `devtools/test.py` that holds the path rules.
pub const RULES_FN: &str = "def affected_crates(";

/// The kernels rule's action: a file under `<module>/kernels/` is
/// given to `<module>/sys/`.
pub const KERNELS_ACTION: &str = "f = kernels_sys_dir(f)";

/// The body of [`RULES_FN`] in `test_py`, up to the next top-level `def`;
/// empty when there is none.
fn rules_body(test_py: &str) -> &str {
    let body = test_py.split_once(RULES_FN).map_or("", |(_, b)| b);
    body.split("\ndef ").next().unwrap_or(body)
}

/// The lines of `affected_crates` that give a file to a crate
/// (`f = "..."` or [`KERNELS_ACTION`]), so a rule [`parse_rules`] does
/// not understand is a failure rather than a rule silently unchecked.
#[must_use]
pub fn rule_actions(test_py: &str) -> usize {
    rules_body(test_py)
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("f = \"") || *l == KERNELS_ACTION)
        .count()
}

/// The path rules `test_py` holds in its `affected_crates`.
///
/// A rule is each
/// `if f == "<file>":` or `if NAME.match(f):` (or `elif`) followed by
/// `f = "<member dir>"` or [`KERNELS_ACTION`], with each `NAME`'s
/// `re.compile(r"...")` from the module's top level.
#[must_use]
pub fn parse_rules(test_py: &str) -> Vec<Rule> {
    let lines: Vec<&str> = rules_body(test_py)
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
