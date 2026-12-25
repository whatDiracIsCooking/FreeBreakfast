//! ROHF in the SCF step on a card (tier 4): the water cation's doublet,
//! triplet CH₂ and triplet H₂, cc-pVDZ over cc-pVDZ-JKFIT, from the SAD
//! guess through [`fb_steps::run`], against PySCF's DF-ROHF over the same
//! documents and geometries: `tests/data/df_rohf.json`, the
//! C++ tree's reference, copied, its provenance inside, written by
//! `tools/emit/df_reference.py`, and `tests/data/df_rohf_no_beta.json`, the
//! same keys, written by `tests/data/df_rohf_reference.py`, each at
//! `conv_tol = 1e-12`, `conv_tol_grad = 1e-9`. Their geometries are in bohr
//! and written out here as an XYZ file in Angstrom, at CODATA 2018's bohr,
//! the reader's, so the run's coordinates are the reference's to a few
//! ulp.
//!
//! **The bars, by analysis, one run.** The energy:
//! `|E - E_ref| <= 1e-9` hartree. The ROHF energy is stationary in the
//! rotations between occupation classes, which the residual measures, so
//! the convergence error is second order in `‖e‖ < 1e-7`; what is left is
//! the fitted integrals' agreement with PySCF's, about 1e-10 hartree here.
//! Every orbital energy: `|ε - ε_ref| <= 1e-6` hartree. An eigenvalue
//! moves at first order in F, whose error is first order in the orbitals':
//! a rotation of about `‖e‖ / 2Δ` between classes, `Δ` the smallest gap
//! across them (above 0.3 hartree in every case), through a response of F
//! of a few hartree, so a few 1e-7. The published energies are PySCF's
//! class by class (`ScfOutput`'s module doc), each class ascending.
//! Beside them, on the same run: the residual under the tolerance, one
//! J/K call per iteration (both spins' factors in one), D the spin
//! densities of the published C to `1e-12 max|D|` (two gemms of at most 24
//! terms), and the effective Fock matrix diagonal in the published
//! orbitals to the orbital energies' bar: `diag(Cᵀ F C) = ε`.
//!
//! Every run is NaN-filled, and under the allocation record every test
//! binary of the steps installs (`tests/common`), so an open-shell body
//! that reads scratch before writing it, or allocates on the plain heap,
//! fails here. One run each, well under a second on an RTX 3080.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{EriStep, ScfStep, ScfTable, run};

use common::{ENERGY_BAR, max_abs_difference};
use fb_core::primitives::max_abs;

/// The orbital energy bar, hartree.
const EPSILON_BAR: f64 = 1e-6;

/// The density's bar, relative to its largest element.
const DENSITY_BAR: f64 = 1e-12;

/// One case of a `df_rohf` reference.
struct Case {
    n_alpha: usize,
    n_beta: usize,
    energy: f64,
    mo_energies: Vec<f64>,
    /// The case as written, for [`common::reference_config`].
    json: serde_json::Value,
}

/// The case `name` of `tests/data/<file>`.
fn case(file: &str, name: &str) -> Case {
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(common::data(file)).unwrap()).unwrap();
    let case = json["df_rohf"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("{name} is in the reference"));
    let numbers = |v: &serde_json::Value| -> Vec<f64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    let int = |key: &str| case[key].as_i64().unwrap();
    Case {
        n_alpha: int("n_alpha") as usize,
        n_beta: int("n_beta") as usize,
        energy: case["energy"].as_f64().unwrap(),
        mo_energies: numbers(&case["mo_energies"]),
        json: case.clone(),
    }
}

/// The case `name` of `tests/data/<file>` run on the card and held to the
/// bars.
fn converges_to_pyscf(file: &str, name: &str) {
    let case = case(file, name);
    let config = common::reference_config(&case.json, "");
    let run = run(config, Backing::Real).expect("the chain runs");
    let dims = &run.plan.bus().shared().dims;
    assert_eq!(
        (dims.n_alpha, dims.n_beta),
        (case.n_alpha, case.n_beta),
        "{name}: the occupations"
    );
    let (n, na, nb) = (dims.n_ao, case.n_alpha, case.n_beta);
    let scf = run.plan.output(ScfStep);
    assert!(scf.converged(), "{name}: converged");
    let miss = (scf.energy() - case.energy).abs();
    let eps_miss = max_abs_difference(scf.epsilon(), &case.mo_energies);
    println!(
        "{name}: E = {:.12} against {:.12}, |ΔE| = {miss:.1e}, max |Δε| = {eps_miss:.1e}, \
         {} iterations, ‖e‖ = {:.1e}",
        scf.energy(),
        case.energy,
        scf.iterations(),
        scf.residual()
    );
    assert!(miss <= ENERGY_BAR, "{name}: |ΔE| = {miss:e}");
    assert_eq!(scf.epsilon().len(), case.mo_energies.len(), "{name}: n_ao");
    assert!(
        eps_miss <= EPSILON_BAR,
        "{name}: max |Δε| = {eps_miss:e}: {:?} against {:?}",
        scf.epsilon(),
        case.mo_energies
    );
    assert!(scf.residual() < ScfTable::default().commutator_tolerance);
    assert_eq!(
        run.plan.output(EriStep).fitted().unwrap().passes(),
        scf.iterations(),
        "{name}: one J/K call per iteration, both spins in one"
    );

    // D from the published C's columns, on the host.
    let (c, d) = (scf.c(), scf.d());
    let scale = max_abs(d);
    let mut worst = 0.0_f64;
    for nu in 0..n {
        for mu in 0..n {
            let product =
                |cols: usize| -> f64 { (0..cols).map(|i| c[i * n + mu] * c[i * n + nu]).sum() };
            worst = worst.max((d[nu * n + mu] - product(na) - product(nb)).abs());
        }
    }
    println!("{name}: max |D - Da - Db| = {worst:.1e} of max |D| = {scale:.2}");
    assert!(
        worst <= DENSITY_BAR * scale,
        "{name}: max |D - Da - Db| = {worst:e}"
    );

    // The effective Fock matrix, brought back, in the published orbitals.
    let fock = scf.fock().expect("an open shell's effective Fock matrix");
    let f = common::download(0, fock);
    let diagonal: Vec<f64> = (0..n)
        .map(|i| {
            let col = &c[i * n..(i + 1) * n];
            (0..n)
                .map(|mu| col[mu] * (0..n).map(|nu| f[nu * n + mu] * col[nu]).sum::<f64>())
                .sum()
        })
        .collect();
    let diagonal_miss = max_abs_difference(&diagonal, scf.epsilon());
    println!("{name}: max |(Cᵀ F C)_ii - ε_i| = {diagonal_miss:.1e}");
    assert!(
        diagonal_miss <= EPSILON_BAR,
        "{name}: the effective Fock matrix's diagonal: {diagonal_miss:e}"
    );
}

/// H₂O⁺, a doublet: one open orbital, so its rotation is a sign; charged,
/// so the SAD guess carries a tenth electron the first build does not
/// rescale away, and the loop converges from it all the same. The
/// representative of the open shell.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_water_cations_doublet_matches_pyscfs() {
    converges_to_pyscf("df_rohf.json", "h2o_cation_ccpvdz");
}

/// CH₂, a triplet, off every axis: two open orbitals, so the open block is
/// 2 × 2 and its eigensolve a real rotation, and `n_alpha - n_beta = 2` in
/// every factor and density.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_triplet_methylenes_energy_matches_pyscfs() {
    converges_to_pyscf("df_rohf.json", "ch2_ccpvdz");
}

/// H₂, a triplet off every axis, both electrons alpha: no doubly occupied
/// class, so after the guess's pass every pass is the alpha density's
/// alone (`Pass::Alpha`), its two sums `Fa - H = (J - K)/2` and
/// `Fb - H = J/2` of that factor's `D = 2 C Cᵀ`, and the beta density zero
/// in every energy, residual and published density.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_triplet_hydrogen_molecule_with_no_beta_electron_matches_pyscfs() {
    converges_to_pyscf("df_rohf_no_beta.json", "h2_triplet_ccpvdz");
}

/// High-spin [FeCl₆]³⁻ (⁶A₁g, d⁵), the population cases' probe point:
/// the fixture `fecl6_ccpvdz_accd`, loaded, against
/// `tests/data/fecl6_rohf.json`, written by `fecl6_rohf_reference.py`
/// over the fixture's own geometry. Its energy within 1e-8 Eh, not the
/// module's 1e-9: the convergence error is second order in the residual,
/// and what is left is the two codes' fitted integrals' agreement, about
/// 1e-10 Eh at water's 76 Eh, here scaled by |E| ≈ 4000 Eh to about 5e-9.
/// The occupations exactly the reference's.
///
/// Slow (`docs/testing.md`, "Slow cases"): the fixture over the larger
/// sets, loaded, so the nightly runs it; `runs_device.rs`'
/// `the_iron_chloride_trianion_holds` holds the tree to the fixture on
/// the gate, and `the_water_cations_doublet_matches_pyscfs` is its
/// family's representative against PySCF.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn fecl6_rohf_matches_pyscf() {
    const BAR: f64 = 1e-8;
    if fb_core::testing::fast_tests() {
        return;
    }
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(common::data("fecl6_rohf.json")).unwrap())
            .unwrap();
    let _card = common::hold_the_card();
    let run = run(common::loaded("fecl6_ccpvdz_accd", ""), Backing::Real).expect("the chain runs");
    let dims = &run.plan.bus().shared().dims;
    let count = |key: &str| reference[key].as_u64().unwrap() as usize;
    assert_eq!(
        (dims.n_alpha, dims.n_beta),
        (count("n_alpha"), count("n_beta")),
        "the occupations"
    );
    let energy = run.plan.output(ScfStep).energy();
    let expected = reference["energy"].as_f64().unwrap();
    let miss = (energy - expected).abs();
    println!("fecl6_ccpvdz_accd: E = {energy:.10} against {expected:.10}, |ΔE| = {miss:.1e}");
    assert!(miss <= BAR, "|ΔE| = {miss:e}");
}

/// The water cation on the GPUs `devices`, then replayed: each at the
/// energy bar against the one-GPU run, the replay from the carried
/// orbitals in fewer iterations, one J/K call per iteration, and
/// allocating nothing.
fn on_gpus_and_replayed(devices: &[i32]) {
    let name = "h2o_cation_ccpvdz";
    let case = case("df_rohf.json", name);
    let mut config = common::reference_config(&case.json, "");
    config.resources.devices = devices.to_vec();
    let mut run = run(config, Backing::Real).expect("the chain runs");
    let (first, n_first) = {
        let scf = run.plan.output(ScfStep);
        (scf.energy(), scf.iterations())
    };
    let allocations = run.plan.bus().ledger().allocations();
    run.replay().expect("the replay runs");
    let scf = run.plan.output(ScfStep);
    let (again, n_again) = (scf.energy(), scf.iterations());
    println!(
        "{name} on {devices:?}: E = {first:.12} in {n_first} iterations, |ΔE| = {:.1e}; replay \
         {n_again}, |E - first| = {:.1e}",
        (first - case.energy).abs(),
        (again - first).abs()
    );
    assert!(scf.converged());
    assert!((first - case.energy).abs() <= ENERGY_BAR);
    assert!((again - first).abs() <= ENERGY_BAR);
    assert!(
        n_again < n_first,
        "the replay starts from the converged orbitals"
    );
    assert_eq!(run.plan.output(EriStep).fitted().unwrap().passes(), n_again);
    assert_eq!(run.plan.bus().ledger().allocations(), allocations);
}

/// The water cation on two logical GPUs of one card (both spins' factors
/// downloaded from gpu0 and uploaded to gpu1, each density's fragments
/// reduced onto gpu0 through the host), then replayed
/// (`on_gpus_and_replayed`).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_water_cation_on_two_gpus_and_replayed_holds_its_energy() {
    on_gpus_and_replayed(&[0, 0]);
}

/// Needs two GPUs, and runs on every device visible. The water cation on
/// them: each GPU's two spin sums reduced onto gpu0 through the run's
/// clique, the collectives library's sum, whose order on three or more
/// ranks two cannot show (`on_gpus_and_replayed`).
#[test]
#[ignore = "tier 5: needs two GPUs"]
fn tier5_the_water_cation_on_every_device_and_replayed_holds_its_energy() {
    let n = fb_core_gpu::device::device_count().unwrap();
    assert!(n >= 2, "{n} devices");
    let devices: Vec<i32> = (0..n).collect();
    println!("the water cation on devices {devices:?}");
    on_gpus_and_replayed(&devices);
}
