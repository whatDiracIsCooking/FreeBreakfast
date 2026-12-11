//! `hessian_response` on a card (tier 4): the response part of the DF-RHF
//! Hessian against PySCF's (`fb-scf`'s
//! `tests/data/hessian_response_reference.py`: `df.hessian.rhf`'s total
//! less `partial_hess_elec` and `hess_nuc`, its CPHF column by column to
//! 1e-12), on a skew water and a skew formaldehyde (no symmetry to hide a
//! sign) in cc-pVDZ / cc-pVDZ-JKFIT. The CPHF's solutions U^x against
//! PySCF's are `fb-scf`'s (`scf/gpu/tests/cphf_device.rs`), at the committed
//! orbitals with no chain; here U is held to them under fp32 early sweeps
//! alone, the step's own products. Each runs the chain to the SCF and the step,
//! the SCF loaded from the case's run directory under `tests/data/runs`,
//! converged to 1e-12 Eh and a commutator of 1e-10 (`common::loaded`), no
//! Schwarz screen, NaN-filled, under the allocation record
//! (`tests/common`).
//!
//! **The bars, one run, by analysis.**
//!
//! - **U within 1e-8** of PySCF's under fp32 early sweeps, element by
//!   element, each orbital's sign aligned to the reference's: both solves stop at a residual of 1e-10
//!   (`[scf.response] tolerance`, PySCF's 1e-12), and an error in U is at most
//!   its residual over M's smallest eigenvalue, about the smallest
//!   `ε_a − ε_i` (0.5 to 0.6 hartree here), so 2e-10; the SCF's commutator
//!   of 1e-10 moves B, and so U, at first order by about as much.
//! - **H_resp within 1e-7** hartree/bohr² of PySCF's: the two CPHF
//!   tolerances through B, whose elements are a few hartree/bohr, over the
//!   orbital gap; and the SCF's commutator through the derivative
//!   integrals, as the gradient's 1e-8.
//! - **H_resp's asymmetry within 1e-13 of its largest element**: it is
//!   `R + Rᵀ`, symmetric by construction.
//! - **The products are the MO store's** (`[scf.response] mo_store_product`,
//!   on by default, and `explicit_orbital_hessian = false`, whose unset
//!   default takes the triangle): the step makes no J/K pass. With the key off, on the
//!   skew water, each sweep's product is one J/K pass (on a run of one
//!   batch the passes are one for G(D_S^x), one a sweep and one for the
//!   true residuals), and H_resp is the store's within 1e-10 of max |H|:
//!   the two products are the same M and G to the rounding, which moves
//!   only the solver's path, and it stops within the tolerance, so the two
//!   differ by the tolerance through B, as forced batches do.
//! - **fp32 early sweeps**, `[eri] fp32_copy`, on the fitted passes, on
//!   the MO store's products and on the explicit orbital Hessian's
//!   (`[scf.response] explicit_orbital_hessian`), on the skew water: U and H_resp keep the PySCF bars above, and each true
//!   residual is within ten times the tolerance, the Brillouin bar below.
//!   The fp32 products' error enters only the recurrence's residual,
//!   which the solve's restart from U discards, so the solve stops on an
//!   fp64 recurrence and its true residuals are fp64 products'.
//! - **One atom a batch, three densities a pass**, `[eri] mem_per_gpu` at
//!   the least that holds a derivative J/K run of one atom, against the
//!   plain run within 1e-10 of max |H|: the batches change only the
//!   solver's path, which stops within the tolerance, so the two differ by
//!   the tolerance through B.
//! - **S^x, T^x and V^x built a batch at a time past the host cap**
//!   (`docs/hessian.md`, "The one-electron store"), forced on the skew
//!   water by `[hessian_shell] one_electron_bytes = 0`, where `hessian_shell`
//!   holds M¹ alone, against the gathered run within 1e-10 of max |H|,
//!   the forced-batches bar: S's and T's built matrices are the gathered
//!   ones' bits, V's differ by the rounding of its three parts' sum and
//!   at most V's `dropped_bound`, both far under the bar.
//!
//! - **The whole stacks `[mp2]` with `[hessian]` keeps**, on the skew water
//!   with its oxygen's 1s frozen, `[scf.response] write` on: S^x's and
//!   F^(x)'s `(p, o)` blocks against the `C_o` stacks the step writes
//!   (`overlap_derivative_mo.npy`, `fock_derivative_mo.npy`) within
//!   `n_ao ε` of the stack's largest element, the same sums carried one
//!   gemm further; G(D^x), which has no such stack (the step keeps
//!   G(D_S^x)'s), symmetric at that bar, the MO block of a symmetric AO
//!   matrix. **The first-order Brillouin condition** on every coordinate,
//!   `‖F^(x)_ai + G(D^x)_ai − ε_i S^x_ai + (ε_a − ε_i) U^x_ai‖ ≤ 1e-9`:
//!   it is minus the CPHF's true residual `B^x − M U^x`, so its norm is
//!   the column's, which the solve stops at `[scf.response] tolerance` up to the
//!   recurrence's drift; the case holds that tolerance at
//!   `common::TIGHT_CPHF`, 1e-10, so the bar is ten times it, the bound
//!   `hessian.json`'s true residual is held to. **U's frozen-active
//!   block** against the formula of `docs/mp2_hessian.md`, "The
//!   first-order response", evaluated here from the stacks, within `n_ao ε`
//!   of its largest element.
//!
//! Not gated (implied by H_resp): each column's residual under the
//! tolerance.
//!
//! The CPHF's system is `fb-scf`'s `Cphf` (`scf/gpu/src/cphf.rs`),
//! which these cases drive through `hessian_response`; its cases with no
//! `hessian_response` in the graph, one right-hand side on water and these
//! two molecules' U^x against PySCF's, are `fb-scf`'s
//! (`scf/gpu/tests/cphf_device.rs`).

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};
use fb_steps::{
    Config, CoreHamiltonianStep, EriManager, EriStep, GuessStep, HessianResponseStep,
    HessianShellStep, MainBus, MetricStep, MoStoreStep, Mp2Step, OrthogonalizerStep, OverlapStep,
    ScfStep,
};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// U against PySCF's.
const U_BAR: f64 = 1e-8;
/// H_resp against PySCF's, hartree/bohr².
const H_BAR: f64 = 1e-7;
/// H_resp's asymmetry, of its largest element.
const SYMMETRY_BAR: f64 = 1e-13;
/// One atom a batch against the plain run, of max |H|.
const BATCH_BAR: f64 = 1e-10;
/// The first-order Brillouin condition's norm a coordinate: ten times
/// `common::TIGHT_CPHF`, the tolerance the case's CPHF stops at.
const BRILLOUIN_BAR: f64 = 1e-9;

/// `<file>` of `fb-scf`'s `tests/data`, where the reference lives.
fn data(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../scf/gpu/tests/data")
        .join(file)
}

/// The case `name` of `fb-scf`'s `hessian_response.json`.
fn case(name: &str) -> Value {
    let json: Value =
        serde_json::from_str(&std::fs::read_to_string(data("hessian_response.json")).unwrap())
            .unwrap();
    json["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("{name} is in the reference"))
        .clone()
}

/// The `.npy` the case's `key` names.
fn array(case: &Value, key: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&data(case[key].as_str().unwrap()))
        .unwrap()
        .data
}

/// What a run left: H_resp, U, the orbitals, the atoms a batch, the sweeps
/// and the J/K passes.
struct Found {
    h: Vec<f64>,
    u: Vec<f64>,
    c: Vec<f64>,
    atoms: usize,
    sweeps: usize,
    passes: usize,
}

/// The chain and `hessian_response` on `case`, at `[eri] mem_per_gpu`
/// `mem` (unset for `None`) and `[scf.response] mo_store_product` as given,
/// `explicit_orbital_hessian = false`, so the sweeps' products are the MO
/// store's, not the triangle the unset key takes: a plan of its own, the chain to the SCF,
/// `hessian_shell` and the step, since `[scf]` with `[hessian]` runs the
/// gradient and the rest of the Hessian beside it.
fn response(case: &Value, mem: Option<u64>, mo_store_product: bool) -> Found {
    let name = case["name"].as_str().unwrap();
    let plan = executed(&format!("{name}_skew_ccpvdz"), |config| {
        config.options_mut::<EriStep>().mem_per_gpu = mem;
        let keys = config.options_mut::<fb_steps::HessianResponseStep>();
        (keys.mo_store_product, keys.explicit_orbital_hessian) = (mo_store_product, Some(false));
    });
    let scf = plan.output(ScfStep);
    let out = plan.output(HessianResponseStep);
    Found {
        h: out.response().to_vec(),
        u: out.u().to_vec(),
        c: scf.c().to_vec(),
        atoms: out.atoms(),
        sweeps: out.sweeps(),
        passes: out.passes(),
    }
}

/// The SCF loaded from the run directory `run`, then `hessian_shell` and
/// the step, under `[scf]` with `[hessian]`'s config with `edit` applied,
/// run once: a plan of its own, since the calculation runs the gradient
/// and the rest of the Hessian beside it. Its `[scf.response] tolerance` is
/// `common::TIGHT_CPHF`.
fn executed(run: &str, edit: impl FnOnce(&mut Config)) -> Plan<MainBus> {
    let mut config = common::loaded(run, "[hessian]\n");
    edit(&mut config);
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(MoStoreStep)
        .add(HessianShellStep)
        .add(HessianResponseStep);
    if config.written::<fb_steps::Mp2Step>() {
        // What the DF-MP2 Hessian's amplitudes and response ask of it.
        let stacks = fb_steps::ResponseRequest {
            stacks: true,
            ..Default::default()
        };
        dag.request(HessianResponseStep, stacks);
    }
    let executor = Executor::new(config.resources.host_task_threads);
    let plan = dag
        .build(MainBus::setup(config, Backing::Real).unwrap())
        .unwrap();
    plan.budget(&executor).unwrap();
    // Setup refuses an `output` that exists, and `run` makes it after
    // setup; this plan is no `run`'s.
    if let Some(dir) = &plan.bus().shared().config.output {
        std::fs::create_dir(dir).unwrap();
    }
    plan.execute(&executor)
        .expect("the Hessian's response part runs");
    assert!(plan.output(ScfStep).converged());
    plan
}

/// `case`'s H_resp against PySCF's, its symmetry, and the passes a
/// one-batch run made; the run.
fn check(name: &str) -> Found {
    let case = case(name);
    let found = response(&case, None, true);
    h_against_pyscf(name, &case, &found);
    let n_atom = case["atoms"].as_array().unwrap().len();
    assert_eq!(
        found.atoms, n_atom,
        "{name}: one batch at the default limit"
    );
    assert_eq!(found.passes, 0, "{name}: the products are the MO store's");
    found
}

/// `found`'s U against `case`'s, PySCF's, each orbital's sign aligned.
fn u_against_pyscf(name: &str, case: &Value, found: &Found) {
    let (n, o) = (
        case["nao"].as_u64().unwrap() as usize,
        case["nocc"].as_u64().unwrap() as usize,
    );
    let v = n - o;
    let n_atom = case["atoms"].as_array().unwrap().len();
    let x = 3 * n_atom;
    // Each orbital's sign, against the reference's.
    let c_ref = array(case, "c");
    let sign: Vec<f64> = (0..n)
        .map(|p| {
            let dot: f64 = (0..n).map(|m| found.c[m + n * p] * c_ref[m + n * p]).sum();
            dot.signum()
        })
        .collect();
    let u_ref = array(case, "u");
    let mut u_err = 0.0_f64;
    for col in 0..x {
        for i in 0..o {
            for a in 0..v {
                let at = a + v * i + v * o * col;
                let aligned = sign[o + a] * sign[i] * found.u[at];
                u_err = u_err.max((aligned - u_ref[at]).abs());
            }
        }
    }
    println!("{name}: |U - U_pyscf| {u_err:.1e}");
    assert!(u_err <= U_BAR, "{name}: U off by {u_err:e}");
}

/// `found`'s H_resp against `case`'s, PySCF's, and its symmetry.
fn h_against_pyscf(name: &str, case: &Value, found: &Found) {
    let x = 3 * case["atoms"].as_array().unwrap().len();
    let h_ref = array(case, "response");
    let h_err = common::max_abs_difference(&found.h, &h_ref);
    let largest = found.h.iter().fold(0.0_f64, |m, h| m.max(h.abs()));
    let asymmetry = (0..x)
        .flat_map(|r| (0..x).map(move |c| (r, c)))
        .map(|(r, c)| (found.h[r * x + c] - found.h[c * x + r]).abs())
        .fold(0.0, f64::max);
    println!(
        "{name}: {} atoms a batch, {} sweeps, {} J/K passes; |H - H_pyscf| {h_err:.1e} of \
         max {largest:.3}, asymmetry {asymmetry:.1e}",
        found.atoms, found.sweeps, found.passes
    );
    assert!(h_err <= H_BAR, "{name}: H_resp off by {h_err:e}");
    assert!(
        asymmetry <= SYMMETRY_BAR * largest,
        "{name}: asymmetry {asymmetry:e}"
    );
}

/// The skew water: against PySCF, then one atom a batch, three densities a
/// pass, against the plain run.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_response_matches_pyscf_and_one_atom_a_batch() {
    let plain = check("h2o");
    let case = case("h2o");
    // The least limit that holds a derivative J/K run of one atom.
    let config = common::reference_config(&case, "hessian_response_dims_");
    let bus = MainBus::setup(config, Backing::Dry).unwrap();
    let shared = bus.shared();
    let run = EriManager::jk_derivative_least(
        &shared.dims.eri,
        shared.aux.as_ref().unwrap(),
        shared.dims.n_beta,
        1,
    );
    let least = (run.0 as u64).max(EriStep::least_mem_per_gpu(&shared.dims, 2));
    let forced = response(&case, Some(least), true);
    let largest = plain.h.iter().fold(0.0_f64, |m, h| m.max(h.abs()));
    let off = common::max_abs_difference(&forced.h, &plain.h);
    println!(
        "h2o at mem_per_gpu = {least}: {} atom a batch, {} sweeps, {} passes; |H - H_plain| \
         {off:.1e}",
        forced.atoms, forced.sweeps, forced.passes
    );
    assert_eq!(forced.atoms, 1, "one atom a batch at the least limit");
    assert!(
        off <= BATCH_BAR * largest,
        "one atom a batch off by {off:e}"
    );
    // The fitted passes, `[scf.response] mo_store_product = false`.
    let fitted = response(&case, None, false);
    let off = common::max_abs_difference(&fitted.h, &plain.h);
    println!(
        "h2o on the fitted passes: {} sweeps, {} passes; |H - H_store| {off:.1e}",
        fitted.sweeps, fitted.passes
    );
    assert_eq!(
        fitted.passes,
        fitted.sweeps + 2,
        "one pass for G, one a sweep, one for the residuals"
    );
    assert!(
        off <= BATCH_BAR * largest,
        "the fitted passes off by {off:e}"
    );
}

/// The skew water with `[hessian_shell] one_electron_bytes = 0`: `hessian_shell`
/// holds M¹ alone of the first derivatives, the step builds each batch's
/// S^x, T^x and V^x and says so in its batch line, and H_resp is the
/// gathered run's within [`BATCH_BAR`] of max |H|.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_response_past_the_cap_builds_the_first_derivatives() {
    let run = "h2o_skew_ccpvdz";
    let gathered = executed(run, |_| {});
    let built = executed(run, |config| {
        config
            .options_mut::<fb_steps::HessianShellStep>()
            .one_electron_bytes = Some(0);
    });
    let shell = built.output(HessianShellStep);
    assert!(shell.overlap_first().is_empty() && shell.potential_first().is_empty());
    assert!(!shell.metric_first().is_empty());
    assert!(!gathered.output(HessianShellStep).overlap_first().is_empty());
    let (want, got) = (
        gathered.output(HessianResponseStep),
        built.output(HessianResponseStep),
    );
    assert!(
        got.batch()
            .contains("S^x, T^x and V^x built a batch at a time"),
        "{}",
        got.batch()
    );
    let largest = common::max_abs(want.response());
    let off = common::max_abs_difference(got.response(), want.response());
    println!(
        "h2o, S^x, T^x and V^x built against gathered: |H - H_gathered| {off:.1e} of max \
         {largest:.3}"
    );
    assert!(
        off <= BATCH_BAR * largest,
        "the built first derivatives off by {off:e}"
    );
}

/// The skew formaldehyde: two heavy atoms, twelve coordinates.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn formaldehydes_response_matches_pyscf() {
    check("h2co");
}

/// The skew water under `[mp2]` with `[hessian]`, its oxygen's 1s frozen:
/// the whole stacks' `(p, o)` blocks against the step's written `C_o`
/// stacks and G(D^x)'s symmetry, the first-order Brillouin condition on
/// every coordinate, and U's frozen-active block against its formula.
// FULL CHAIN: `executed` builds the config with common::loaded from h2o_skew_ccpvdz; the calculation is set only so that hessian_response keeps its whole stacks.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_whole_stacks_keep_the_blocks_and_the_brillouin_condition() {
    let dir = common::fresh_output("hessian_response_device_stacks");
    let plan = executed("h2o_skew_ccpvdz", |config| {
        assert_eq!(
            config.options::<fb_steps::HessianResponseStep>().tolerance,
            Some(common::TIGHT_CPHF)
        );
        // `[mp2]` beside the `[hessian]` it loaded with, at its defaults:
        // the chemical core frozen.
        config.set_table("mp2", "").unwrap();
        config.output = Some(dir.clone());
        config.options_mut::<HessianResponseStep>().write = Some(true);
    });
    let shared = plan.bus().shared();
    let dims = &shared.dims;
    let (n, o, x) = (dims.n_ao, dims.n_beta, 3 * dims.n_atom);
    let (v, n2) = (n - o, n * n);
    let nf = shared.config.options::<Mp2Step>().frozen(dims);
    assert_eq!(nf, 1, "water's chemical core");
    let eps = plan.output(ScfStep).epsilon().to_vec();
    let out = plan.output(HessianResponseStep);
    let [s, f, g] = out.stacks();
    for stack in [s, f, g] {
        assert_eq!(stack.len(), n2 * x);
    }
    let bar = |stack: &[f64]| n as f64 * f64::EPSILON * common::max_abs(stack);

    // The (p, o) blocks against the C_o stacks the step wrote.
    for (what, whole, file) in [
        ("S^x", s, "overlap_derivative_mo.npy"),
        ("F^(x)", f, "fock_derivative_mo.npy"),
    ] {
        let mut po = vec![f64::NAN; n * o * x];
        fb_io::npy::read_npy_c_into(&dir.join(file), &[x, o, n], &mut po).unwrap();
        let off = (0..x)
            .flat_map(|c| (0..n * o).map(move |e| (c, e)))
            .map(|(c, e)| (whole[c * n2 + e] - po[c * n * o + e]).abs())
            .fold(0.0, f64::max);
        println!(
            "{what}: (p, o) block off the C_o stack by {off:.1e} (bar {:.1e})",
            bar(whole)
        );
        assert!(off <= bar(whole), "{what}'s (p, o) block off by {off:e}");
    }
    let asymmetry = (0..x)
        .flat_map(|c| (0..n).flat_map(move |p| (0..n).map(move |q| (c, p, q))))
        .map(|(c, p, q)| (g[c * n2 + p + n * q] - g[c * n2 + q + n * p]).abs())
        .fold(0.0, f64::max);
    println!("G(D^x): asymmetry {asymmetry:.1e} (bar {:.1e})", bar(g));
    assert!(asymmetry <= bar(g), "G(D^x) asymmetric by {asymmetry:e}");

    // F̃^x's virtual-occupied block, F_ai + G_ai − ε_i S_ai + (ε_a − ε_i) U_ai.
    let u = out.u();
    let mut worst = 0.0_f64;
    for c in 0..x {
        let norm = (0..o)
            .flat_map(|i| (0..v).map(move |a| (i, a)))
            .map(|(i, a)| {
                let at = c * n2 + (o + a) + n * i;
                let b = f[at] + g[at] - eps[i] * s[at]
                    + (eps[o + a] - eps[i]) * u[a + v * i + v * o * c];
                b * b
            })
            .sum::<f64>()
            .sqrt();
        worst = worst.max(norm);
    }
    println!(
        "the first-order Brillouin condition: largest norm {worst:.1e} (bar {BRILLOUIN_BAR:e})"
    );
    assert!(worst <= BRILLOUIN_BAR, "Brillouin off by {worst:e}");

    // U's frozen-active block against its formula.
    let found = out.frozen_active();
    assert_eq!(found.len(), nf * (o - nf) * x);
    let mut want = vec![0.0; found.len()];
    for c in 0..x {
        for j in nf..o {
            for k in 0..nf {
                let at = c * n2 + k + n * j;
                want[k + nf * (j - nf) + nf * (o - nf) * c] =
                    (f[at] + g[at] - eps[j] * s[at]) / (eps[j] - eps[k]);
            }
        }
    }
    let off = common::max_abs_difference(found, &want);
    let largest = common::max_abs(&want);
    println!("U's frozen-active block: off by {off:.1e} of max {largest:.2e}");
    assert!(
        off <= n as f64 * f64::EPSILON * largest,
        "the frozen-active block off by {off:e}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The skew water with `[eri] fp32_copy`, on the fitted passes
/// (`[scf.response] mo_store_product = false`), on the MO store's
/// products (the default) and on the explicit orbital Hessian's
/// (`[scf.response] explicit_orbital_hessian`), at `common::TIGHT_CPHF`:
/// the CPHF's early sweeps' products are fp32, fp32 J/K passes or the
/// store's or the triangle's product in fp32, then the solve restarts from U with one fp64 product and
/// finishes in fp64 (`docs/hessian.md`, "The solver"),
/// so U and H_resp keep PySCF's bars, [`U_BAR`] and [`H_BAR`], and each
/// column's true residual, an fp64 product's, is within [`BRILLOUIN_BAR`],
/// ten times the tolerance. The check of `docs/rules/scf.md`'s row for the
/// Hessian's fp32 sweeps.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_response_with_fp32_early_sweeps_matches_pyscf() {
    let case = case("h2o");
    for (mo_store_product, explicit) in [(false, false), (true, false), (true, true)] {
        fp32_early_sweeps(&case, mo_store_product, explicit);
    }
}

/// [`waters_response_with_fp32_early_sweeps_matches_pyscf`] on one
/// product: the fitted passes, the MO store's, or with `explicit` the
/// triangle's.
fn fp32_early_sweeps(case: &Value, mo_store_product: bool, explicit: bool) {
    let plan = executed("h2o_skew_ccpvdz", |config| {
        config.options_mut::<EriStep>().fp32_copy = true;
        let hessian = config.options_mut::<fb_steps::HessianResponseStep>();
        hessian.mo_store_product = mo_store_product;
        hessian.explicit_orbital_hessian = Some(explicit);
    });
    let out = plan.output(HessianResponseStep);
    let found = Found {
        h: out.response().to_vec(),
        u: out.u().to_vec(),
        c: plan.output(ScfStep).c().to_vec(),
        atoms: out.atoms(),
        sweeps: out.sweeps(),
        passes: out.passes(),
    };
    let largest = common::max_abs(out.residuals());
    println!(
        "h2o with fp32 early sweeps, mo_store_product {mo_store_product}, explicit {explicit}: \
         {} sweeps, {} fp32, {} passes; largest true residual {largest:.1e}",
        found.sweeps,
        out.fp32_sweeps(),
        found.passes
    );
    assert!(out.fp32_sweeps() >= 1, "the first sweeps are fp32");
    assert!(largest <= BRILLOUIN_BAR, "a true residual of {largest:e}");
    u_against_pyscf("h2o with fp32 early sweeps", case, &found);
    h_against_pyscf("h2o with fp32 early sweeps", case, &found);
}
