//! No member reaches a thread-pool crate but through its one listed member
//! (`docs/programming_model.md`, "Capabilities are enforced by lints", "CPU
//! workers"). It reads the package graph
//! ([`fb_doc_check::graph::read_graph`]) and fails a member that reaches a
//! [`POOL_CRATES`] package through any edge, but rayon and the pool crates
//! below it through [`RAYON_MEMBER`]'s own edge to rayon, and rustflow and
//! the pool crates below it through [`RUSTFLOW_MEMBER`]'s own edge to
//! rustflow.
//!
//! Tier 3: it reads text and runs `cargo metadata`, and links nothing.

#![forbid(unsafe_code)]

use fb_doc_check::graph::{Graph, read_graph};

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
/// graph (`docs/programming_model.md`, "CPU workers": "The step layer's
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
