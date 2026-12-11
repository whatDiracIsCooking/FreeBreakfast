//! `ccsd_density` on a card (tier 4, `docs/ccsd_gradient.md`, "The
//! bars"): the DF-CCSD gradient's unrelaxed densities of water in cc-pVDZ
//! over cc-pVDZ-JKFIT, with every electron and with its core frozen, and
//! of the ammonium cation, each from its committed SCF run directory
//! (`common::loaded`), converged to 1e-12 Eh and a commutator of 1e-10,
//! through `mo_store`, `ccsd` at `energy_tolerance` 1e-11 and
//! `amplitude_tolerance` 1e-9, `ccsd_lambda` at its default `tolerance`,
//! 1e-9, and `ccsd_density`.
//!
//! **The reference** is `fb-cc`'s `tests/data/ccsd_gradient.json`'s `unrelaxed`, PySCF's
//! `make_rdm1(with_mf=False)` over the same fitted integrals at those run
//! directories' geometry, at Λ stopped under 1e-10
//! (`ccsd_gradient_reference.py`): the correction `D − D_HF` in the AO
//! basis, `C (D − 2 O) Cᵀ` here.
//!
//! **The bars, by analysis, one run.**
//!
//! - **D against PySCF, 1e-8** in the largest element: D is linear in λ
//!   and t, each converged to 1e-9 in the update's largest element, the
//!   update the residual over a denominator of order 0.1 Eh, and the
//!   orbitals' first-order error under the SCF's commutator of 1e-10.
//! - **The energy identity, 1e-9 Eh**: `Σ h D + ½ Σ Γ3 · B + E_nuc` is the
//!   Lagrangian at the run's t and λ, which differs from `E_scf + E_corr`
//!   by `λ · Ω(t)`, first order in the amplitudes' convergence and in
//!   neither t's nor λ's alone a stationary point.
//! - **`F^g − F^gᵀ` on the active-occupied and virtual-virtual blocks,
//!   1e-8**: zero at the converged Λ, first order in its error, ten times
//!   Λ's tolerance.
//! - **`tr D`, the electron count within 1e-10**: exact in the equations at
//!   any t and λ, so only rounding over `n_mo` terms.
//! - **Two logical GPUs of one card against the plain run, 1e-8** in D's
//!   and ℓ³'s largest difference, each chain converged to 1e-9: each slice
//!   is one task's and the host adds in a fixed order, so only the
//!   amplitudes' and Λ's stopping points differ. No bitwise check.
//! - **The round trip, exactly**: the step's `Output` written, then loaded
//!   by a second plan, bit for bit (`docs/step_files.md`, "The round-trip
//!   tests").

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own configs and host reads, outside any step's body"
)]

use crate::common;

use fb_core_gpu::budget::Backing;
use fb_steps::{CcsdDensityStep, CcsdStep, Config, Run, ScfStep, run};
use serde_json::Value;

/// The bar on D against PySCF's and between placements, and on the
/// asymmetries.
const BAR: f64 = 1e-8;
/// The bar on the energy identity, hartree.
const IDENTITY: f64 = 1e-9;
/// The bar on `tr D` against the electron count.
const TRACE: f64 = 1e-10;

/// The case `name` of `fb-cc`'s `tests/data/ccsd_gradient.json` (a
/// steps test reads a method crate's data, never the reverse).
fn case(name: &str) -> Value {
    let text = std::fs::read_to_string(common::data(
        "../../../cc/gpu/tests/data/ccsd_gradient.json",
    ))
    .unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    (all["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no case {name}"))
        .clone()
}

/// The chain to `ccsd_density` over the run directory `dir`, its SCF
/// loaded, `frozen` orbitals frozen, at the cases' tolerances.
fn density(dir: &str, frozen: usize) -> Config {
    let mut config = common::loaded(dir, "[ccsd]\n[gradient]\n");
    let options = config.options_mut::<CcsdStep>();
    options.frozen_core = Some(frozen);
    options.energy_tolerance = 1e-11;
    options.amplitude_tolerance = 1e-9;
    config
}

/// `config` run on the card, timed, its report printed.
fn ran(config: Config) -> Run {
    let start = std::time::Instant::now();
    let run = run(config, Backing::Real).expect("the densities run");
    {
        let out = run.plan.output(CcsdDensityStep);
        let (widths, resident) = out.widths();
        println!(
            "ccsd_density in {:.1?} (the chain): widths {widths:?}, B_vv resident {resident}; \
             E_el {:.12}, identity {:.1e} Eh, asymmetry {:?}",
            start.elapsed(),
            out.energy(),
            out.identity(),
            out.asymmetry()
        );
    }
    run
}

/// `C (D − 2 O) Cᵀ`, the correction in the AO basis, row-major: C
/// column-major `n × n`, D row-major, `n_occ` occupied orbitals.
fn correction_ao(c: &[f64], d: &[f64], n: usize, n_occ: usize) -> Vec<f64> {
    let mut p = d.to_vec();
    (0..n_occ).for_each(|i| p[i * (n + 1)] -= 2.0);
    // C P, then (C P) Cᵀ.
    let mut cp = vec![0.0; n * n];
    for mu in 0..n {
        for q in 0..n {
            cp[mu * n + q] = (0..n).map(|r| c[mu + n * r] * p[r * n + q]).sum();
        }
    }
    let mut out = vec![0.0; n * n];
    for mu in 0..n {
        for nu in 0..n {
            out[mu * n + nu] = (0..n).map(|q| cp[mu * n + q] * c[nu + n * q]).sum();
        }
    }
    out
}

/// The case `name` from the run directory `dir`: D against PySCF's, the
/// identity, the asymmetries and the trace at their bars.
fn check(name: &str, dir: &str) {
    let _card = common::hold_the_card();
    let case = case(name);
    let frozen = case["frozen"].as_u64().unwrap() as usize;
    // The reference's `nocc` counts the active occupied orbitals.
    let n_occ = frozen + case["nocc"].as_u64().unwrap() as usize;
    let n = case["nao"].as_u64().unwrap() as usize;
    let run = ran(density(dir, frozen));
    let out = run.plan.output(CcsdDensityStep);
    let found = correction_ao(run.plan.output(ScfStep).c(), out.d(), n, n_occ);
    let want: Vec<f64> = (case["unrelaxed"].as_array().unwrap().iter())
        .flat_map(|row| row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect();
    let miss = common::max_abs_difference(&found, &want);
    println!("{name}: max |dD_AO| = {miss:.1e} from PySCF's");
    assert!(miss <= BAR, "{name}: D {miss:e}");
    let identity = out.identity().abs();
    assert!(identity <= IDENTITY, "{name}: the identity {identity:e}");
    let (occupied, virtual_) = out.asymmetry();
    assert!(
        occupied <= BAR && virtual_ <= BAR,
        "{name}: F^g - F^gT {occupied:e}, {virtual_:e}"
    );
    let trace: f64 = (0..n).map(|p| out.d()[p * (n + 1)]).sum();
    let electrons = 2.0 * n_occ as f64;
    println!(
        "{name}: tr D = {trace:.12}, {:.1e} from {electrons}",
        trace - electrons
    );
    assert!((trace - electrons).abs() <= TRACE, "{name}: tr D {trace}");
}

/// Water in cc-pVDZ, every electron correlated.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_with_all_electrons_matches_pyscfs_density() {
    check("h2o_ccpvdz", "h2o_ccpvdz");
}

/// Water in cc-pVDZ, oxygen's 1s frozen.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_with_its_core_frozen_matches_pyscfs_density() {
    check("h2o_ccpvdz_fc", "h2o_ccpvdz");
}

/// The ammonium cation in cc-pVDZ, every electron correlated.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_ammonium_cation_matches_pyscfs_density() {
    check("nh4_ccpvdz", "nh4_ccpvdz");
}

/// Two logical GPUs of one card against the plain run, water with its core
/// frozen: D, ℓ³ and x at [`BAR`].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_logical_gpus_give_the_plain_runs_densities() {
    let _card = common::hold_the_card();
    let at = |devices: &[i32]| {
        let mut config = density("h2o_ccpvdz", 1);
        config.resources.devices = devices.to_vec();
        let run = ran(config);
        let out = run.plan.output(CcsdDensityStep);
        [out.d().to_vec(), out.rhs().to_vec(), out.x().to_vec()]
    };
    let (plain, two) = (at(&[0]), at(&[0, 0]));
    for (what, a, b) in [
        ("D", &plain[0], &two[0]),
        ("the right-hand side", &plain[1], &two[1]),
        ("x", &plain[2], &two[2]),
    ] {
        let miss = common::max_abs_difference(a, b);
        println!("two logical GPUs: max |d{what}| = {miss:.1e} from the plain run");
        assert!(miss <= BAR, "{what}: {miss:e}");
    }
}

/// The step's files written, then loaded by a second plan
/// (`docs/step_files.md`, "The round-trip tests"): water with its core
/// frozen, every array and the record's values bit for bit; a step nothing
/// reads yet, so no downstream product.
// FULL CHAIN: the round trip runs the calculation it writes and loads.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_densities_round_trip_through_their_files() {
    let _card = common::hold_the_card();
    let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n[eri]\n\
                aux_basis = \"cc-pvdz-jkfit\"\n[ccsd]\n[gradient]\n[ccsd_density]\n";
    let (first, loaded) = common::round_trip::<CcsdDensityStep>(
        text,
        Backing::Real,
        "ccsd_density",
        &[
            "ccsd_density.json",
            "ccsd_density_d.npy",
            "ccsd_density_gamma3.npy",
            "ccsd_density_fock.npy",
            "ccsd_density_rhs.npy",
            "ccsd_density_x.npy",
        ],
    );
    let (a, b) = (
        first.plan.output(CcsdDensityStep),
        loaded.plan.output(CcsdDensityStep),
    );
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for (what, x, y) in [
        ("D", a.d(), b.d()),
        ("Γ3", a.gamma3(), b.gamma3()),
        ("F^g", a.fock(), b.fock()),
        ("ℓ³", a.rhs(), b.rhs()),
        ("x", a.x(), b.x()),
    ] {
        assert_eq!(bits(x), bits(y), "{what}");
    }
    let (sa, sb) = (
        [a.energy(), a.identity(), a.asymmetry().0, a.asymmetry().1],
        [b.energy(), b.identity(), b.asymmetry().0, b.asymmetry().1],
    );
    assert_eq!(bits(&sa), bits(&sb), "the record's values");
}
