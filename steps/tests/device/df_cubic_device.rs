//! The `df_cubic` step on a card (tier 4): the skew water in cc-pVDZ over
//! cc-pVDZ-JKFIT, the SCF loaded from the case's run directory
//! (`common::loaded`), then `hessian_shell`, `hessian_response` with the
//! first-order stacks the cubic requests, `df_gradient` and the step: its
//! one chain run, at its reference's bar, and at the least `[eri]
//! mem_per_gpu` the chain is budgeted at, the run's width the step plans
//! from the key.
//!
//! The call's own numbers are `fb-integrals`' (`EriManager::rhf_cubic_fit`,
//! `tests/device/rhf_cubic_fit_device.rs`): its fit part against the
//! Hessian's difference along one coordinate (#3818).
//!
//! Beside them, the step's placement (`docs/cubic.md`, "Steps"): the
//! manager's lock. NaN-filled, under the allocation record (`tests/common`).

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use crate::common;
use std::marker::PhantomData;

use common::max_abs;

use fb_basis::BasisSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Backing, LockId, ManagerId};
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};
use fb_steps::{
    CoreHamiltonianStep, DfCubicStep, DfGradient, EriStep, GuessStep, HessianResponseStep,
    HessianShellStep, MainBus, MetricStep, MoStoreStep, OrthogonalizerStep, OverlapStep, Scf,
    ScfStep,
};

/// The chain to the SCF, loaded, then `hessian_shell`, `hessian_response`
/// with the first-order stacks the cubic requests (asked by hand, for the
/// plan without the step), `df_gradient` and, with `cubic`, the step;
/// `edit` applied to the config.
fn executed(cubic: bool, edit: impl FnOnce(&mut fb_steps::Config)) -> Plan<MainBus> {
    let (plan, executor) = budgeted(cubic, edit, Backing::Real).unwrap();
    // A plan of the test's own makes the directory `fb_steps::run` would,
    // after setup, which refuses one that exists.
    if let Some(dir) = &plan.bus().shared().config.output {
        std::fs::create_dir_all(dir).unwrap();
    }
    let times = plan.execute(&executor).expect("the chain runs");
    assert!(plan.output(ScfStep).converged());
    if cubic {
        let step = times
            .iter()
            .find(|t| t.name == "df_cubic")
            .expect("the step ran");
        assert!(
            step.locks.contains(&LockId::Manager(ManagerId::Eri)),
            "it took {:?}",
            step.locks
        );
    }
    plan
}

/// [`executed`]'s plan, budgeted on `backing` and not run, or its
/// refusal.
fn budgeted(
    cubic: bool,
    edit: impl FnOnce(&mut fb_steps::Config),
    backing: Backing,
) -> Result<(Plan<MainBus>, Executor)> {
    let mut config = common::loaded("h2o_skew_ccpvdz", "[hessian]\n");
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
        .add(HessianResponseStep)
        .add(DfGradient::<Scf>(PhantomData))
        .request(
            HessianResponseStep,
            fb_steps::ResponseRequest {
                first_order: true,
                ..Default::default()
            },
        );
    if cubic {
        dag.add(DfCubicStep);
    }
    let executor = Executor::new(config.resources.host_task_threads);
    let plan = dag.build(MainBus::setup(config, backing)?)?;
    plan.budget(&executor)?;
    Ok((plan, executor))
}

/// The unperturbed chain with the step: the directory it wrote
/// `hessian_response`'s files into, beside the SCF's; the step's six groups, E3's, E2's then E1's, each
/// Coulomb's then exchange's; its width; the key its widest run takes;
/// and `(n_ao, n_occ, 3 n_atom)`.
struct Wide {
    dir: std::path::PathBuf,
    groups: Vec<Vec<f64>>,
    width: usize,
    widest: u64,
    shape: (usize, usize, usize),
}

fn wide() -> Wide {
    let dir = common::fresh_output("df_cubic_device_wide");
    let written = dir.clone();
    let plan = executed(true, move |c| {
        c.output = Some(written);
        c.options_mut::<HessianResponseStep>().write = Some(true);
    });
    let out = plan.output(DfCubicStep);
    let shared = plan.bus().shared();
    let dims = &shared.dims;
    let x = 3 * dims.n_atom;
    let aux = shared.aux.as_ref().unwrap();
    Wide {
        groups: [out.e3(), out.e2(), out.e1()]
            .into_iter()
            .flatten()
            .map(<[f64]>::to_vec)
            .collect(),
        width: out.width(),
        widest: DfCubicStep::mem_per_gpu(dims, aux, shared.num_gpus(), x),
        shape: (dims.n_ao, dims.n_beta, x),
        dir,
    }
}

/// The metric (P|Q), square, column-major.
fn metric(aux: &BasisSet) -> Vec<f64> {
    let packed = fb_integrals_host::df_metric::metric(aux);
    let q = aux.nao_sphe() as usize;
    let mut m = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            m[p + q * r] = v;
            m[r + q * p] = v;
        }
    }
    m
}

/// κ(L) of the metric `m`, `q × q`: `√(λ_max / λ_min)`, each by 300 power
/// iterations, `λ_min`'s through solves by a host Cholesky factor.
fn kappa_l(m: &[f64], q: usize) -> f64 {
    let mut l = m.to_vec();
    for j in 0..q {
        let s: f64 = (0..j).map(|k| l[j + q * k] * l[j + q * k]).sum();
        l[j + q * j] = (l[j + q * j] - s).sqrt();
        for i in j + 1..q {
            let s: f64 = (0..j).map(|k| l[i + q * k] * l[j + q * k]).sum();
            l[i + q * j] = (l[i + q * j] - s) / l[j + q * j];
        }
    }
    let solve = |b: &mut [f64]| {
        for i in 0..q {
            let s: f64 = (0..i).map(|k| l[i + q * k] * b[k]).sum();
            b[i] = (b[i] - s) / l[i + q * i];
        }
        for i in (0..q).rev() {
            let s: f64 = (i + 1..q).map(|k| l[k + q * i] * b[k]).sum();
            b[i] = (b[i] - s) / l[i + q * i];
        }
    };
    let power = |apply: &dyn Fn(&[f64]) -> Vec<f64>| {
        let mut v = vec![1.0; q];
        let mut lambda = 0.0;
        for _ in 0..300 {
            let w = apply(&v);
            let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            lambda = norm / v.iter().map(|x| x * x).sum::<f64>().sqrt();
            v = w.iter().map(|x| x / norm).collect();
        }
        lambda
    };
    let max = power(&|v| {
        (0..q)
            .map(|i| (0..q).map(|j| m[i + q * j] * v[j]).sum())
            .collect()
    });
    let inv = power(&|v| {
        let mut b = v.to_vec();
        solve(&mut b);
        b
    });
    (max * inv).sqrt()
}

/// E1's fit terms' first-order bar, of the largest element: the CPHF
/// residual and the SCF's commutator through the first-order quantities.
const FIRST_ORDER_BAR: f64 = 1e-8;

/// The step's E1 fit terms, Coulomb's and exchange's, against
/// `tests/pytest/test_cubic_formula.py`'s `e1_fit` evaluated by
/// `tools/emit/df_cubic_reference.py` on PySCF's converged quantities over
/// the same sets: the unperturbed chain, every coordinate's own U^x.
///
/// **The bar**, twice the sum of each side's error:
///
/// - **First order in the solves**: both sides' U^x off the exact ones by
///   their CPHF residuals over M's smallest eigenvalue (the step's at
///   `common::TIGHT_CPHF`, 1e-10), both orbitals by their SCF's stopping
///   commutator, 1e-10; at O(1) contractions, `1e-8` of the largest
///   element (#2804's acceptance). A residual of 1e-10 on every column
///   moves the reference's terms by 7e-11, measured.
/// - **Rounding through the fit**: the terms are products such as
///   `d^yᵀ M^x d^c`, each first-order fit `M⁻¹ (·)`, so each float64
///   evaluation carries `ε κ(M)` (2.4e6 here) times the products' scale
///   before they cancel. The reference records it as `rounding`, the
///   largest difference of its two evaluations, M⁻¹ by inversion and by
///   Cholesky solves; the step's solves through L are of the same
///   conditioning, so its rounding is counted as the same again.
///
/// #2804's first bar, 1e-8 of the largest element, counted the first term
/// alone: the step is about 1e-8 off the reference, the size of the
/// reference's own rounding. A dropped or
/// mis-signed term moves an element by O(1e-2).
///
/// **At the narrowest width.** The step again, `hessian_response` loaded
/// from the first run's files and `[eri] mem_per_gpu` at the least the
/// chain is budgeted at, found dry by bisection: several runs, each later
/// run's fits formed again for its pairs, against the widest's one run.
/// The key cannot give a width of one here: the Hessian's least batch
/// takes more of the buffer than the step's run of two coordinates. The
/// two differ by which coordinates share a derivative transform or a
/// pass, and by the gradient pass's batches, so only by the order of the
/// kernels' atomic adds and of the sums over the batches. Each run's
/// terms carry that rounding through the fit's `M⁻¹`, `ε κ(M)` of their
/// scale, `κ(M) = κ(L)²`, so every group, Coulomb's and exchange's, is
/// held to the widest within twice that, `2 ε κ(L)²` of its largest
/// element: 1.1e-9 here. #2826 asked for 1e-10, which is no bound: one
/// run measured 2.3e-10 of E1's Coulomb part and another 2.8e-11.
///
/// Slow (#4250, `docs/testing.md`, "Slow cases"): several runs of the
/// chain at bisected widths, 4.9 s on the gfx1200;
/// `cubic_device.rs`' `the_skew_water_matches_the_hessians_difference` is
/// its family's representative (#4103).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_waters_e1_fit_terms_match_the_reference() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let Wide {
        dir,
        groups: wide,
        width,
        widest,
        shape: (_, _, x),
    } = &wide();
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(common::data("df_cubic.json")).unwrap())
            .unwrap();
    let e1 = fb_io::npy::read_npy(&common::data(reference["e1_fit"].as_str().unwrap()))
        .unwrap()
        .data;
    let len = wide[4].len();
    assert_eq!(e1.len(), 2 * len, "Coulomb's then exchange's");
    for (k, name) in ["Coulomb's", "exchange's"].into_iter().enumerate() {
        let want = &e1[k * len..(k + 1) * len];
        let (largest, off) = (
            max_abs(want),
            common::max_abs_difference(&wide[4 + k], want),
        );
        let rounding = reference["rounding"][k].as_f64().unwrap();
        let bar = 2.0 * (FIRST_ORDER_BAR * largest + 2.0 * rounding);
        println!(
            "E1 fit, {name}: off {off:.2e} of max {largest:.6e}, bar {bar:.2e} (the \
             reference's rounding {rounding:.2e}), width {width}"
        );
        assert!(largest > 1e-2, "the reference is not empty");
        assert!(off <= bar, "{name}: {off:e} over {bar:e}");
    }
    assert_eq!(*width, *x, "the widest run is every coordinate");

    // The narrowest: the least `[eri] mem_per_gpu` the chain is budgeted
    // at, dry, by bisection from the widest run's.
    let edit = |dir: std::path::PathBuf, limit: u64| {
        move |c: &mut fb_steps::Config| {
            c.input = Some(dir);
            c.options_mut::<HessianResponseStep>().load = true;
            c.options_mut::<EriStep>().mem_per_gpu = Some(limit);
        }
    };
    let accepted = |limit| budgeted(true, edit(dir.clone(), limit), Backing::Dry).is_ok();
    let (widest, x) = (*widest, *x);
    assert!(accepted(widest), "the widest run's key is accepted");
    let (mut low, mut high) = (0, widest);
    while high - low > 1 {
        let mid = low + (high - low) / 2;
        if accepted(mid) {
            high = mid;
        } else {
            low = mid;
        }
    }
    let start = std::time::Instant::now();
    let narrow = executed(true, edit(dir.clone(), high));
    let out = narrow.output(DfCubicStep);
    println!(
        "a width of {} at [eri] mem_per_gpu = {high}: {:.1} s",
        out.width(),
        start.elapsed().as_secs_f64()
    );
    assert!(out.width() < x, "the narrowest is several runs");
    let names = [
        "E3's Coulomb",
        "E3's exchange",
        "E2's Coulomb",
        "E2's exchange",
    ]
    .into_iter()
    .chain(["E1's Coulomb", "E1's exchange"]);
    let shared = narrow.bus().shared();
    let kappa = kappa_l(&metric(shared.aux.as_ref().unwrap()), shared.dims.eri.n_aux);
    let unit = 2.0 * f64::EPSILON * kappa * kappa;
    let groups = [out.e3(), out.e2(), out.e1()].into_iter().flatten();
    for ((name, got), want) in names.zip(groups).zip(wide) {
        let (largest, off) = (max_abs(want), common::max_abs_difference(got, want));
        println!(
            "{name}: the narrowest off the widest by {off:.2e} of max {largest:.3e}, bar {:.2e}",
            unit * largest
        );
        assert!(largest > 0.0, "{name} is not empty");
        assert!(off <= unit * largest, "{name}: {off:e} of {largest:e}");
    }
}
