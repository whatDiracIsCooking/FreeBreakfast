//! The packer against the dummy DAG `DUMMY` of
//! `experimental/dag_transitive_closure/model.py`; its random DAGs are
//! `tests/pack_properties.rs`'s.

#![expect(clippy::let_underscore_must_use, reason = "a test module")]

use super::{Region, closure, lower_bound, pack};

const MIB: u64 = 1 << 20;

/// The dummy DAG packs at its lower bound: the chain from `metric` to
/// `nevpt2` shares the bottom 2040 MiB, S, T, V and X go above `eri`, and S
/// shares with X, which it precedes; the peak is the heaviest antichain,
/// T, V, X and `eri`, at 2049 MiB, against a plain sum of 3318.
#[test]
fn the_dummy_dag_packs_at_its_bound() {
    // (name, reads, scratch MiB), as model.py's DUMMY.
    let steps: [(&'static str, &[&str], u64); 12] = [
        ("S", &[], 1),
        ("T", &[], 1),
        ("V", &[], 2),
        ("guess", &[], 0),
        ("metric", &[], 20),
        ("X", &["S"], 6),
        ("H", &["T", "V"], 0),
        ("factor", &["metric"], 8),
        ("eri", &["factor"], 2040),
        ("scf", &["H", "X", "eri", "guess"], 40),
        ("casscf", &["scf", "eri"], 300),
        ("nevpt2", &["casscf", "eri"], 900),
    ];
    let index = |name: &str| steps.iter().position(|s| s.0 == name).unwrap();
    let preds: Vec<Vec<usize>> = steps
        .iter()
        .map(|s| s.1.iter().map(|r| index(r)).collect())
        .collect();
    let regions: Vec<Region> = steps
        .iter()
        .enumerate()
        .filter(|(_, s)| s.2 > 0)
        .map(|(step, s)| Region {
            step,
            name: s.0,
            bytes: s.2 * MIB,
        })
        .collect();
    let reach = closure(&preds);
    let packed = pack(&reach, &regions);
    let at = |name: &str| packed.offsets[regions.iter().position(|r| r.name == name).unwrap()];
    for name in ["metric", "factor", "eri", "scf", "casscf", "nevpt2"] {
        assert_eq!(at(name), 0, "{name}");
    }
    assert_eq!(at("X"), 2040 * MIB);
    assert_eq!(at("S"), 2040 * MIB);
    assert_eq!(at("V"), 2046 * MIB);
    assert_eq!(at("T"), 2048 * MIB);
    assert_eq!(packed.peak, 2049 * MIB);
    assert_eq!(packed.bound, packed.peak);
    assert_eq!(packed.sum, 3318 * MIB);
    let mut set: Vec<&str> = packed.bound_set.iter().map(|&r| regions[r].name).collect();
    set.sort_unstable();
    assert_eq!(set, ["T", "V", "X", "eri"]);
    assert_eq!(
        lower_bound(&reach, &regions),
        (packed.bound, packed.bound_set)
    );
}

/// A cycle is refused once the order is built.
#[test]
#[should_panic(expected = "the step graph has a cycle")]
fn a_cycle_panics() {
    let _ = closure(&[vec![1], vec![0]]);
}
