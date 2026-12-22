//! The uniform PC-QD-NEVPT2's properties, `fb_mcscf::nevpt2::qd::pc_effective_hamiltonian_uniform`
//! on GPU 0 (tier 4), the port of `experimental/invariant_nevpt2/test_properties.py`, against
//! `qd_nevpt2_uniform/`'s manifest `properties` (`tools/emit/qd_nevpt2_uniform_reference.py`).
//! **The bars, by analysis, one run:**
//!
//! - **Separability**: two non-interacting H₄ (STO-3G, 1 inactive / CAS(2,2) / 1 virtual each,
//!   every integral between them zero) and the model space {0_A, 1_A} ⊗ 0_B, from
//!   `separability/`'s inputs: the supersystem's H_eff eigenvalues are fragment A's uniform ones
//!   plus B's single-state PC energy within 1e-10 hartree. The generator's miss is 1.8e-15; the bar
//!   is the relative cut's, the supersystem's σ₁ scaling where it falls among the near-null
//!   modes a fragment's operators make on the other.
//! - **The ordering**: on `h8_sto3g_sa3_polished`, each root whose uniform denominators are all
//!   positive (the manifest's `qualifying`), its state-specific C_NN, the block restriction's
//!   diagonal, at or above its uniform one less 1e-12, rounding: the uniform space contains the
//!   root's own. Each also within 1e-10 of the generator's, the same arithmetic.
//! - **The metric bound's rank consequence**: per class with an active index, the union solve's
//!   kept count, n d less its dropped count, at least each root's own, d less its block solve's,
//!   each the generator's count from the spectra exactly.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::path::{Path, PathBuf};

use fb_mcscf::nevpt2::pc::ClassEnergies;
use fb_mcscf::nevpt2::sc::{Batch, Class};

use crate::nevpt2_qd_device::{Case, card, case, must, pc_uniform, uniform_eigenvalues};

/// The supersystem against the fragments, hartree.
const SEPARABLE: f64 = 1e-10;
/// The ordering's slack, hartree.
const ORDER: f64 = 1e-12;
/// A C_NN against the generator's, hartree.
const GENERATOR: f64 = 1e-10;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/qd_nevpt2_uniform")
}

/// The manifest's `properties`.
fn properties() -> serde_json::Value {
    let path = data().join("qd_nevpt2_uniform.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    let doc: serde_json::Value = serde_json::from_str(&text).unwrap();
    doc["properties"].clone()
}

fn numbers(value: &serde_json::Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// The case under `dir`'s H_eff over h = diag(`casci_energies`), the union solve's (or with
/// `block`, its restriction's) elements, and h.
fn uniform(dir: &Path, block: bool) -> (usize, Vec<ClassEnergies>, Vec<f64>) {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    let case = Case::load(&budget, &gpu, dir);
    let n = case.n;
    let e = must(dir, "casci_energies").1;
    let h: Vec<f64> = (0..n * n)
        .map(|at| if at % (n + 1) == 0 { e[at / n] } else { 0.0 })
        .collect();
    let pairs = case.pairs(|_, _| true);
    let got = pc_uniform(&budget, &gpu, &case, &pairs, (&h, block), Batch::Width(0)).unwrap();
    (n, got, h)
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_non_interacting_fragments_are_separable() {
    let want = &properties()["separability"];
    let fragment_b = want["fragment_b"].as_f64().unwrap();
    let want: Vec<f64> = numbers(&want["fragment_a"])
        .iter()
        .map(|a| a + fragment_b)
        .collect();
    let (n, got, h) = uniform(&data().join("separability"), false);
    let got = uniform_eigenvalues(&h, &got, n);
    let worst = got
        .iter()
        .zip(&want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0, f64::max);
    eprintln!("separability: the supersystem's eigenvalues within {worst:.1e} of the fragments'");
    assert!(
        got.len() == want.len() && worst < SEPARABLE,
        "the supersystem's eigenvalues {got:?} are {worst:e} off the fragments' {want:?}"
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_roots_state_specific_energy_is_at_or_above_its_uniform_one() {
    let want = &properties()["ordering"];
    let dir = case(want["case"].as_str().unwrap());
    let (n, uni, _) = uniform(&dir, false);
    let (_, own, _) = uniform(&dir, true);
    let (want_uniform, want_own) = (numbers(&want["uniform"]), numbers(&want["state_specific"]));
    let qualifying: Vec<usize> = numbers(&want["qualifying"])
        .iter()
        .map(|&j| j as usize)
        .collect();
    assert!(!qualifying.is_empty(), "no root qualifies");
    for j in 0..n {
        let (u, s) = (uni[j * (n + 1)].total, own[j * (n + 1)].total);
        assert!(
            (u - want_uniform[j]).abs() < GENERATOR && (s - want_own[j]).abs() < GENERATOR,
            "root {j}: C_NN uniform {u}, state-specific {s}, the generator's {} and {}",
            want_uniform[j],
            want_own[j]
        );
        eprintln!("root {j}: C_NN state-specific − uniform {:.3e}", s - u);
        if qualifying.contains(&j) {
            assert!(
                s - u >= -ORDER,
                "root {j}: C_NN state-specific {s} under the uniform {u} by {:e}",
                u - s
            );
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_union_metric_keeps_at_least_each_roots_modes() {
    let want = &properties()["ordering"];
    let dir = case(want["case"].as_str().unwrap());
    let (n, uni, _) = uniform(&dir, false);
    let (_, own, _) = uniform(&dir, true);
    for (k, class) in Class::ALL.iter().enumerate() {
        if *class == Class::Sijrs {
            continue;
        }
        let counts = &want["classes"][format!("{class:?}")];
        let d = counts["dim"].as_u64().unwrap() as usize;
        let union = n * d - uni[0].classes[k].dropped;
        let roots: Vec<usize> = (0..n)
            .map(|j| d - own[j * (n + 1)].classes[k].dropped)
            .collect();
        let want_roots: Vec<usize> = numbers(&counts["kept_roots"])
            .iter()
            .map(|&x| x as usize)
            .collect();
        eprintln!(
            "{class:?}: the union keeps {union} of {}, the roots {roots:?} of {d}",
            n * d
        );
        assert!(
            union as u64 == counts["kept_union"].as_u64().unwrap() && roots == want_roots,
            "{class:?}: kept {union} and {roots:?}, the generator's {} and {want_roots:?}",
            counts["kept_union"]
        );
        assert!(
            roots.iter().all(|&r| union >= r),
            "{class:?}: the union keeps {union}, under a root's {roots:?}"
        );
    }
}
