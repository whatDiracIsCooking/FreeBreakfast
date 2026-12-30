//! Property tests of the packer, with its postconditions as the oracle
//! (`docs/testing.md`, "Fuzzing"): each property draws random DAGs and
//! regions and calls the function under test, and asserts nothing of its
//! own; `pack`'s and `lower_bound`'s `#[debug_ensures]` are the checks.
//! So the file is compiled in a debug build alone, where they are on.
//!
//! Each property runs from a fixed seed over a fixed case count: the
//! gate's, or `PROPTEST_RNG_SEED` and `PROPTEST_CASES` where the caller
//! sets them, as the weekly does for its large count. A failure names
//! both and the command that runs the property alone.

#![expect(
    clippy::print_stderr,
    clippy::let_underscore_must_use,
    reason = "a test binary"
)]
#![cfg(debug_assertions)]

use std::cell::RefCell;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::LazyLock;

use fb_core::pack::{Region, closure, lower_bound, ordered, pack, share_lock};
use proptest::prelude::*;

#[path = "common/property.rs"]
mod property;

use property::check;

/// The most steps a drawn DAG has.
const STEPS: usize = 40;

/// A step name per index, made once: a `Region` holds a `&'static str`.
static NAMES: LazyLock<Vec<&'static str>> = LazyLock::new(|| {
    (0..STEPS)
        .map(|i| &*Box::leak(format!("s{i:02}").into_boxed_str()))
        .collect()
});

/// A DAG of 1 to `STEPS` steps, each reading up to `fan_in` earlier ones,
/// and up to one region per step: some empty, some of a few bytes so that
/// sizes tie, and some up to a TiB.
fn dag(fan_in: usize) -> impl Strategy<Value = (Vec<Vec<usize>>, Vec<Region>)> {
    (1..=STEPS).prop_flat_map(move |n| {
        let preds = (0..n)
            .map(|i| proptest::collection::vec(0..i.max(1), 0..=i.min(fan_in)))
            .collect::<Vec<_>>();
        let bytes = prop_oneof![Just(0u64), 1u64..64, 0u64..1 << 40];
        let sizes = proptest::collection::vec(proptest::option::of(bytes), n);
        (preds, sizes).prop_map(|(preds, sizes)| {
            let preds = (preds.into_iter().enumerate())
                .map(|(i, mut of)| {
                    of.retain(|&p| p < i);
                    of.sort_unstable();
                    of.dedup();
                    of
                })
                .collect();
            let regions = (sizes.into_iter().enumerate())
                .filter_map(|(step, bytes)| {
                    let name = NAMES[step];
                    bytes.map(|bytes| Region { step, name, bytes })
                })
                .collect();
            (preds, regions)
        })
    })
}

/// `pack`'s postconditions over random DAGs: two regions share a byte only
/// if the DAG orders their steps, each ends by the peak, and the peak lies
/// between the bound and the sum.
#[test]
fn a_packing_keeps_unordered_regions_apart() {
    check(
        "a_packing_keeps_unordered_regions_apart",
        dag(3),
        |(preds, regions)| {
            let _ = pack(&closure(&preds), &regions);
            Ok(())
        },
    );
}

/// The steps a path leads to from `from` in the DAG of `preds`, by a
/// depth-first search over the successors: independent of the bitsets.
fn reached(preds: &[Vec<usize>], from: usize) -> Vec<bool> {
    let n = preds.len();
    let mut succs = vec![Vec::new(); n];
    for (i, of) in preds.iter().enumerate() {
        for &p in of {
            succs[p].push(i);
        }
    }
    let mut seen = vec![false; n];
    let mut stack = succs[from].clone();
    while let Some(s) = stack.pop() {
        if !seen[s] {
            seen[s] = true;
            stack.extend(&succs[s]);
        }
    }
    seen
}

/// Over random DAGs: the closure is reachability found by a plain search,
/// and a packing is the same packed twice; `pack`'s postconditions check
/// each packing on the way.
#[test]
fn random_packings_overlap_only_ordered_steps() {
    check(
        "random_packings_overlap_only_ordered_steps",
        dag(3),
        |(preds, regions)| {
            let reach = closure(&preds);
            for (a, of) in reach.iter().enumerate() {
                let found = reached(&preds, a);
                for (b, &to) in found.iter().enumerate() {
                    prop_assert_eq!(of.has(b), to, "{} -> {}", a, b);
                }
            }
            let packed = pack(&reach, &regions);
            prop_assert_eq!(pack(&reach, &regions), packed);
            Ok(())
        },
    );
}

/// Over random DAGs whose steps each hold one of three locks or none: the
/// relation the packer keeps apart is exactly reachability, found by a
/// plain search, or a lock held by both steps; `pack`'s and `lower_bound`'s
/// postconditions check each packing against it on the way.
#[test]
fn steps_holding_one_lock_are_ordered_and_no_others_are() {
    let drawn = dag(3).prop_flat_map(|(preds, regions)| {
        let n = preds.len();
        let locks = proptest::collection::vec(proptest::option::of(0usize..3), n);
        (Just(preds), Just(regions), locks)
    });
    check(
        "steps_holding_one_lock_are_ordered_and_no_others_are",
        drawn,
        |(preds, regions, locks)| {
            let mut reach = closure(&preds);
            for lock in 0..3 {
                let holders: Vec<usize> = (0..locks.len())
                    .filter(|&s| locks[s] == Some(lock))
                    .collect();
                share_lock(&mut reach, &holders);
            }
            let found: Vec<Vec<bool>> = (0..preds.len()).map(|a| reached(&preds, a)).collect();
            for a in 0..preds.len() {
                for b in 0..preds.len() {
                    let one_lock = a != b && locks[a].is_some() && locks[a] == locks[b];
                    prop_assert_eq!(
                        ordered(&reach, a, b),
                        found[a][b] || found[b][a] || one_lock,
                        "{} and {}",
                        a,
                        b
                    );
                }
            }
            let _ = pack(&reach, &regions);
            Ok(())
        },
    );
}

/// `lower_bound`'s postcondition over random DAGs, denser than the
/// packing's so that more pairs are ordered: the bound's regions are
/// sorted, no two of them ordered, and they weigh the bound.
#[test]
fn the_bound_is_an_antichain_weighing_the_bound() {
    check(
        "the_bound_is_an_antichain_weighing_the_bound",
        dag(8),
        |(preds, regions)| {
            let _ = lower_bound(&closure(&preds), &regions);
            Ok(())
        },
    );
}

/// The runner's own promise: one seed draws the same cases in every run,
/// so the seed a failure prints reproduces it. A hash per case, so the
/// weekly's count stays small in memory.
#[test]
fn the_seed_draws_the_same_cases_every_time() {
    let draw = || {
        let drawn = RefCell::new(Vec::new());
        check(
            "the_seed_draws_the_same_cases_every_time",
            dag(3),
            |(preds, regions)| {
                let mut hash = DefaultHasher::new();
                (preds, regions.iter().map(|r| r.bytes).collect::<Vec<_>>()).hash(&mut hash);
                drawn.borrow_mut().push(hash.finish());
                Ok(())
            },
        );
        drawn.into_inner()
    };
    assert_eq!(draw(), draw());
}

/// The runner's failure names the property, its seed and its case count,
/// as the caller set them or the gate's, and the command that runs the
/// property alone.
#[test]
fn a_failure_names_its_seed_and_the_command() {
    let name = "a_failure_names_its_seed_and_the_command";
    // A property every case breaks: the message is the runner's.
    let failed = std::panic::catch_unwind(|| {
        check(name, Just(()), |()| Err(TestCaseError::fail("broken")));
    })
    .expect_err("a broken property fails");
    let message = failed.downcast_ref::<String>().expect("a formatted panic");
    let env = |var: &str| std::env::var(var).ok();
    let seed = env("PROPTEST_RNG_SEED").unwrap_or(property::SEED.to_string());
    let cases = env("PROPTEST_CASES").unwrap_or(property::GATE_CASES.to_string());
    for said in [
        format!("{name} failed from seed {seed} over {cases} cases"),
        format!(
            "reproduce alone: PROPTEST_RNG_SEED={seed} PROPTEST_CASES={cases} cargo test \
             --locked -p fb-core --test pack_properties -- {name} --exact"
        ),
    ] {
        assert!(message.contains(&said), "{said:?} is not in {message:?}");
    }
}
