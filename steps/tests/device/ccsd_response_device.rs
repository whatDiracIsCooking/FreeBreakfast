//! `ccsd_response` on a card (tier 4, `docs/ccsd_gradient.md`, "The
//! bars"): the DF-CCSD gradient's Z-vector, relaxed density and W of water
//! in cc-pVDZ over cc-pVDZ-JKFIT, with every electron and with its core
//! frozen, from the committed run directories `h2o_ccpvdz` and
//! `h2o_ccpvdz_fc` (`common::loaded`): the SCF converged to 1e-12 Eh and a
//! commutator of 1e-10 and the CCSD, its update stopped at 1e-10, tighter
//! than the cases' `amplitude_tolerance` 1e-9, each loaded; then
//! `mo_store`, `ccsd_lambda` and `ccsd_density` at their defaults, and
//! `ccsd_response` at its, 1e-10.
//!
//! **The reference** is `fb-scf`'s `tests/data/ccsd_response.json`
//! (`ccsd_response_reference.py`): `ccsd_gradient_dense.py`'s equations
//! at the run directory's geometry, z by a dense solve, every array in the
//! AO basis so free of the orbitals' signs: z's block `C_vir z C_occᵀ +
//! C_occ zᵀ C_virᵀ`, `D_rel − D_HF` and W.
//!
//! **The bars, by analysis, one run.**
//!
//! - **z, D_rel and W against the reference, 1e-8** in the largest
//!   element: the unrelaxed density's bar (`ccsd_density_device.rs`),
//!   since ℓ is linear in `F^g`, which is in D and Γ3, and M is the SCF's
//!   well-conditioned orbital Hessian; the solve's 1e-10 is under it.
//! - **The true residual `‖M z − ℓ‖`, 1e-9**, recomputed after the solve:
//!   ten times the tolerance, the recurrence's drift.
//! - **The SCF's densities by the same path**: D_HF, its Γ3
//!   (`Γ3_Q,ij = 2 δ_ij d_Q − 2 B_Q,ij`), `F^g = 2 F O` and a zero
//!   right-hand side loaded as `ccsd_density`'s files give z = 0 exactly,
//!   in no sweep, Γ3_rel the loaded Γ3 bit for bit, and W the SCF's
//!   energy-weighted density `2 C_occ diag(ε_occ) C_occᵀ` within 1e-10, the
//!   assembly's rounding over `n_ao` terms of order 10.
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
use fb_steps::{
    CcsdDensityStep, CcsdResponseStep, CcsdStep, Config, MoStoreStep, Run, ScfStep, run,
};
use serde_json::Value;

/// The bar on z, D_rel and W against the reference.
const BAR: f64 = 1e-8;
/// The bar on the true residual: ten times the tolerance.
const RESIDUAL: f64 = 1e-9;
/// The bar on W at the SCF's densities.
const ROUNDING: f64 = 1e-10;

/// The case `name` of `fb-scf`'s `tests/data/ccsd_response.json` (a
/// steps test reads a method crate's data, never the reverse).
fn case(name: &str) -> Value {
    let text = std::fs::read_to_string(common::data(
        "../../../scf/gpu/tests/data/ccsd_response.json",
    ))
    .unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    (all["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no case {name}"))
        .clone()
}

/// The reference's array `key`, row-major.
fn array(case: &Value, key: &str) -> Vec<f64> {
    (case[key].as_array().unwrap().iter())
        .flat_map(|row| row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect()
}

/// The chain to `ccsd_response` over the run directory `h2o_ccpvdz`, its
/// SCF loaded, `frozen` orbitals frozen.
fn chain(frozen: usize) -> Config {
    common::ccsd_gradient(
        if frozen == 0 {
            "h2o_ccpvdz"
        } else {
            "h2o_ccpvdz_fc"
        },
        frozen,
    )
}

/// `config` run on the card, timed, the response's record printed.
fn ran(config: Config) -> Run {
    let start = std::time::Instant::now();
    let run = run(config, Backing::Real).expect("the response runs");
    {
        let out = run.plan.output(CcsdResponseStep);
        println!(
            "ccsd_response in {:.1?} (the chain): {} sweeps, true residual {:.1e}",
            start.elapsed(),
            out.sweeps(),
            out.residual()
        );
    }
    run
}

/// `C X Cᵀ`, row-major, of an `n × n` matrix X either order (symmetric),
/// C column-major `n × n`.
fn to_ao(c: &[f64], x: &[f64], n: usize) -> Vec<f64> {
    let mut cx = vec![0.0; n * n];
    for mu in 0..n {
        for q in 0..n {
            cx[mu * n + q] = (0..n).map(|r| c[mu + n * r] * x[r * n + q]).sum();
        }
    }
    let mut out = vec![0.0; n * n];
    for mu in 0..n {
        for nu in 0..n {
            out[mu * n + nu] = (0..n).map(|q| cx[mu * n + q] * c[nu + n * q]).sum();
        }
    }
    out
}

/// The case `name`, `frozen` orbitals frozen: z, D_rel and W against the
/// reference, the true residual at its bar.
fn check(name: &str, frozen: usize) {
    let _card = common::hold_the_card();
    let case = case(name);
    let (n, n_occ) = (
        case["nao"].as_u64().unwrap() as usize,
        case["nocc"].as_u64().unwrap() as usize,
    );
    let run = ran(chain(frozen));
    assert!(run.loaded("ccsd"), "the CCSD is the run directory's");
    let out = run.plan.output(CcsdResponseStep);
    let scf = run.plan.output(ScfStep);
    let c = scf.c();
    let v = n - n_occ;
    // z's block and D_rel − D_HF in the MO basis, then the AO basis.
    let mut zz = vec![0.0; n * n];
    for i in 0..n_occ {
        for a in 0..v {
            zz[(n_occ + a) * n + i] = out.z()[a + v * i];
            zz[i * n + n_occ + a] = out.z()[a + v * i];
        }
    }
    let mut relaxed = out.d_mo().to_vec();
    (0..n_occ).for_each(|i| relaxed[i * (n + 1)] -= 2.0);
    let w_ao = out.w_ao().to_vec();
    let mut d_ao = out.d_ao().to_vec();
    let d_hf = to_ao(c, &diagonal(n, n_occ, |_| 2.0), n);
    (d_ao.iter_mut().zip(&d_hf)).for_each(|(d, h)| *d -= h);
    for (what, key, found) in [
        ("z", "z", to_ao(c, &zz, n)),
        ("D_rel (MO)", "relaxed", to_ao(c, &relaxed, n)),
        ("D_rel (AO)", "relaxed", d_ao),
        ("W", "energy_weighted", w_ao),
    ] {
        let miss = common::max_abs_difference(&found, &array(&case, key));
        println!("{name}: max |d{what}| = {miss:.1e} from the reference");
        assert!(miss <= BAR, "{name}: {what} {miss:e}");
    }
    assert!(
        out.residual() <= RESIDUAL,
        "{name}: residual {:e}",
        out.residual()
    );
}

/// The `n × n` matrix with `value(i)` on the first `n_occ` diagonal
/// elements.
fn diagonal(n: usize, n_occ: usize, value: impl Fn(usize) -> f64) -> Vec<f64> {
    let mut m = vec![0.0; n * n];
    (0..n_occ).for_each(|i| m[i * (n + 1)] = value(i));
    m
}

/// Water in cc-pVDZ, every electron correlated.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_with_all_electrons_matches_the_dense_relaxation() {
    check("h2o_ccpvdz", 0);
}

/// Water in cc-pVDZ, oxygen's 1s frozen: the frozen-active block's J/K
/// call in ℓ.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_with_its_core_frozen_matches_the_dense_relaxation() {
    check("h2o_ccpvdz_fc", 1);
}

/// The SCF's densities by the same path: `ccsd_density`'s files rewritten
/// to D_HF, its Γ3, `F^g = 2 F O` and a zero right-hand side, then loaded.
///
/// Slow (`docs/testing.md`, "Slow cases"): a second CCSD gradient chain;
/// `water_with_all_electrons_matches_the_dense_relaxation` is its family's
/// representative.
// FULL CHAIN: the load reads files a run of the chain wrote.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_scf_densities_give_no_relaxation_and_the_scfs_w() {
    if common::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let dir = common::fresh_output("ccsd_response_scf");
    let mut config = chain(0);
    config.options_mut::<CcsdDensityStep>().write = Some(true);
    // The second run loads its CCSD from this run's output.
    config.options_mut::<CcsdStep>().write = Some(true);
    config.output = Some(dir.clone());
    let first = ran(config);
    first.write().unwrap();
    let (scf, store) = (first.plan.output(ScfStep), first.plan.output(MoStoreStep));
    let water = case("h2o_ccpvdz");
    let n = water["nao"].as_u64().unwrap() as usize;
    let n_occ = water["nocc"].as_u64().unwrap() as usize;
    let q = first.plan.output(CcsdDensityStep).gamma3().len() / (n * n);
    let eps = scf.epsilon().to_vec();
    let c = scf.c().to_vec();
    // Γ3_HF from the store's occupied triangle.
    let n_oo = n_occ * (n_occ + 1) / 2;
    let mut g3 = vec![0.0; q * n * n];
    for (qa, slab) in g3.chunks_exact_mut(n * n).enumerate() {
        let oo = &store.oo()[n_oo * qa..n_oo * (qa + 1)];
        let b = |i: usize, j: usize| oo[i.max(j) * (i.max(j) + 1) / 2 + i.min(j)];
        let d: f64 = 2.0 * (0..n_occ).map(|i| b(i, i)).sum::<f64>();
        for i in 0..n_occ {
            for j in 0..n_occ {
                slab[i * n + j] = -2.0 * b(i, j);
            }
            slab[i * (n + 1)] += 2.0 * d;
        }
    }
    let write = |file: &str, shape: &[usize], data: &[f64], c_order: bool| {
        let path = dir.join(file);
        if c_order {
            fb_io::npy::write_npy_c(&path, shape, data).unwrap();
        } else {
            fb_io::npy::write_npy(&path, shape, data).unwrap();
        }
    };
    write(
        "ccsd_density_d.npy",
        &[n, n],
        &diagonal(n, n_occ, |_| 2.0),
        true,
    );
    write(
        "ccsd_density_fock.npy",
        &[n, n],
        &diagonal(n, n_occ, |i| 2.0 * eps[i]),
        true,
    );
    write("ccsd_density_gamma3.npy", &[q, n, n], &g3, true);
    write(
        "ccsd_density_rhs.npy",
        &[n - n_occ, n_occ],
        &vec![0.0; (n - n_occ) * n_occ],
        false,
    );

    let mut config = chain(0);
    config.options_mut::<CcsdDensityStep>().load = true;
    config.input = Some(dir.clone());
    config.output = Some(common::fresh_output("ccsd_response_scf_loaded"));
    let second = ran(config);
    let out = second.plan.output(CcsdResponseStep);
    assert!(out.z().iter().all(|z| z.to_bits() == 0), "z is zero");
    assert_eq!(out.sweeps(), 0, "no sweep");
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(out.gamma3()), bits(&g3), "Γ3_rel is the loaded Γ3");
    let want = to_ao(&c, &diagonal(n, n_occ, |i| 2.0 * eps[i]), n);
    let miss = common::max_abs_difference(out.w_ao(), &want);
    println!("the SCF's densities: max |dW| = {miss:.1e} from the SCF's");
    assert!(miss <= ROUNDING, "W {miss:e}");
}

/// The step's files written, then loaded by a second plan
/// (`docs/step_files.md`, "The round-trip tests"): water with its core
/// frozen, every array and the record's values bit for bit; a step nothing
/// reads yet, so no downstream product.
///
/// Slow (`docs/testing.md`, "Slow cases"): the CCSD gradient chain run twice,
/// to write and to load;
/// `water_with_all_electrons_matches_the_dense_relaxation` is its family's
/// representative.
// FULL CHAIN: the round trip runs the calculation it writes and loads.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_relaxation_round_trips_through_its_files() {
    if common::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n[eri]\n\
                aux_basis = \"cc-pvdz-jkfit\"\n[ccsd]\n[gradient]\n[ccsd_response]\n";
    let (first, loaded) = common::round_trip::<CcsdResponseStep>(
        text,
        Backing::Real,
        "ccsd_response",
        &[
            "ccsd_response.json",
            "ccsd_response_z.npy",
            "ccsd_response_relaxed.npy",
            "ccsd_response_relaxed_ao.npy",
            "ccsd_response_energy_weighted.npy",
            "ccsd_response_gamma3.npy",
        ],
    );
    let (a, b) = (
        first.plan.output(CcsdResponseStep),
        loaded.plan.output(CcsdResponseStep),
    );
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for (what, x, y) in [
        ("z", a.z(), b.z()),
        ("D_rel", a.d_mo(), b.d_mo()),
        ("D_rel,AO", a.d_ao(), b.d_ao()),
        ("W", a.w_ao(), b.w_ao()),
        ("Γ3_rel", a.gamma3(), b.gamma3()),
    ] {
        assert_eq!(bits(x), bits(y), "{what}");
    }
    assert_eq!(
        a.residual().to_bits(),
        b.residual().to_bits(),
        "the residual"
    );
    assert_eq!(a.sweeps(), b.sweeps(), "the sweeps");
}
