//! No member reaches a thread-pool crate but through its one listed member
//! (`docs/programming_model.md`, "Capabilities are enforced by lints", "CPU
//! workers"). It reads the package graph
//! ([`fb_doc_check::graph::read_graph`]) and fails a member that reaches a
//! [`POOL_CRATES`] package through any edge, but rayon and the pool crates
//! below it through [`RAYON_MEMBER`]'s own edge to rayon, and rustflow and
//! the pool crates below it through [`RUSTFLOW_MEMBER`]'s own edge to
//! rustflow. And it fails [`RUSTFLOW_MEMBER`]'s code naming any of
//! rustflow's inner-graph API ([`INNER_GRAPH`]): no step waits by corun
//! (`docs/step.md`, "The wrapper and the locks").
//!
//! Tier 3: it reads text and runs `cargo metadata`, and links nothing.

#![forbid(unsafe_code)]

use fb_doc_check::graph::{Graph, read_graph};
use fb_doc_check::{code_only, line_of, words, workspace_sources};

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
        "an executor with work-stealing threads of its own: the step layer's",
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
/// module is the step layer's step DAG, whose executor runs the outer
/// graph (`docs/programming_model.md`, "CPU workers": "The executor, and its
/// fan-out"). `flow` re-exports `Executor`, so a crate above it reaches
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
#[cfg_attr(
    miri,
    ignore = "miri: runs cargo as a child, a process Miri cannot spawn"
)]
fn no_member_depends_on_a_thread_pool_crate() {
    let failures = check_pools(read_graph());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// rayon, and the pool crates below it, pass through [`RAYON_MEMBER`]'s
/// own edge, from it or a member above it; another member naming rayon
/// fails, and so does a pool fb-integrals-host reaches another way.
#[test]
fn rayon_passes_only_through_fb_integrals_host() {
    let g = Graph::fake(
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
    let g = Graph::fake(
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
    let g = Graph::fake(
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

/// rustflow's API for a graph inside a task, or a wait by corun: a worker
/// that waits by corun may run another ready step on its own stack, below
/// the locks its step holds. Every step is one task of the plan's
/// `Taskflow`, and an all-GPU step's inner work is `fan_out`'s scoped
/// threads, so the step layer names none of these (`docs/step.md`, "The
/// wrapper and the locks").
const INNER_GRAPH: &[&str] = &[
    "corun",
    "corun_all",
    "corun_until",
    "try_corun",
    "scope_graph",
    "ScopeGraph",
    "Subflow",
    "TaskGroup",
    "Runtime",
    "NonpreemptiveRuntime",
];

/// Each identifier of [`INNER_GRAPH`] in the code of the sources under
/// `dir`, as `path:line: name`; comments and string literals are not code.
fn inner_graphs(sources: &[(String, String)], dir: &str) -> Vec<String> {
    let mut found = Vec::new();
    for (path, text) in sources.iter().filter(|(p, _)| p.starts_with(dir)) {
        let code = code_only(text);
        for (at, w) in words(&code) {
            if INNER_GRAPH.contains(&w) {
                found.push(format!("{path}:{}: {w}", line_of(&code, at)));
            }
        }
    }
    found
}

#[test]
fn no_step_waits_by_corun() {
    let found = inner_graphs(&workspace_sources(), "core/gpu/");
    assert!(
        found.is_empty(),
        "{RUSTFLOW_MEMBER} names rustflow's inner-graph API; every step is one task \
         and its inner work is fan_out's (docs/step.md, \"The wrapper and the locks\"):\n{}",
        found.join("\n")
    );
}

/// A planted corun and a planted subflow are found at their lines; the
/// same names in a comment or a string, a source outside the directory,
/// and a longer identifier (`GpuRuntime`) are not.
#[test]
fn a_planted_corun_is_found() {
    let sources = vec![
        (
            "core/gpu/src/flow/x.rs".to_string(),
            "// rt.corun(g)\nfn a(rt: &R) {\n    rt.corun(g);\n    let s = \"Subflow\";\n}\nfn b(f: &Subflow) -> GpuRuntime {}\n"
                .to_string(),
        ),
        (
            "steps/src/x.rs".to_string(),
            "fn c(rt: &R) { rt.corun(g); }\n".to_string(),
        ),
    ];
    assert_eq!(
        inner_graphs(&sources, "core/gpu/"),
        [
            "core/gpu/src/flow/x.rs:3: corun",
            "core/gpu/src/flow/x.rs:6: Subflow"
        ]
    );
}
