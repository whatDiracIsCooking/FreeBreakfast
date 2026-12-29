//! The `one_electron_gradient` step on a card (tier 4): water in cc-pVDZ
//! over cc-pVDZ-JKFIT, the DF-RHF converged to 1e-12 Eh and a commutator
//! of 1e-10 with no Schwarz screen, loaded from the case's run directory
//! under `tests/data/runs` (`common::loaded`), then the step's kinetic, potential,
//! overlap and nuclear-repulsion terms against PySCF's `df.grad.rhf` over
//! the same documents and geometry: the `df_rhf` section of
//! fb-integrals-host's `tests/data/gradient.json`, the C++ tree's reference
//! (`cpp-final:test/gtest/data/gradient/gradient.json`), its
//! provenance inside, written by `tools/emit/gradient_reference.py`. The
//! test builds its own plan, the chain to the SCF and the step after it,
//! so the step runs without the device steps `[scf]` with `[gradient]`
//! adds beside it.
//!
//! **The bar, one run.** Every component of each term within 1e-8
//! hartree/bohr of PySCF's, the bar the C++ `df_rhf` test held, set by the
//! SCF's tolerance: a term is not stationary in the orbitals, so it moves
//! at first order in their residual, a commutator of 1e-10 through
//! derivative integrals of a few hartree/bohr, and the agreement of the
//! two integral codes is about 1e-12. Beside it, the rule the step's
//! placement states (`docs/gradient.md`, "Steps"): it took no lock.
//!
//! **From the store** (`docs/hessian.md`, "The one-electron store"):
//! the same chain with `hessian_shell` planned beside it, as a Hessian's
//! plan holds it, and `df_gradient` and `gradient` after, so
//! `one_electron_gradient` and `gradient` read the store, an edge each,
//! and contract its first derivatives with D, W and the pass's W. Each
//! term against the contracted forms at the run's own D and W, the path a
//! gradient alone takes, at `fb-integrals-host`'s bar of the two sums'
//! orders (`integrals/host/tests/host/hessian_store.rs`): `2 n u G`, `n` the
//! set's functions and `G = 2 max |M| Σ |X|` over the store, V's
//! widened by `max |D|` times the pairs its map dropped. The total against
//! the six terms summed in the step's order from the direct ones, within
//! the four terms' bars and the sum's own rounding on each side, at most
//! `5 u` of the terms' magnitudes summed, `6 ε` the two together.
//!
//! NaN-filled, and under the allocation record every test binary of the
//! steps installs (`tests/common`), so a body that reads W's scratch
//! before writing it, or allocates on the plain heap, fails here. Well
//! under a second of the step on an RTX A6000.

use crate::common;

use std::marker::PhantomData;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_core_gpu::flow::{Dag, Executor};
use fb_integrals_host::df_metric_gradient::metric_gradient;
use fb_integrals_host::s_overlap_gradient::overlap_gradient;
use fb_integrals_host::t_kinetic_gradient::kinetic_gradient;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_gradient::potential_en_gradient;
use fb_steps::{
    CoreHamiltonianStep, Densities, DfGradient, EriStep, Gradient, GuessStep, HessianShellStep,
    MainBus, MetricStep, OneElectronGradient, OrthogonalizerStep, OverlapStep, Scf, ScfStep,
};
use serde_json::Value;

use common::max_abs_difference;
use fb_core::primitives::max_abs;

/// The bar on each component of a term, hartree/bohr.
const TERM_BAR: f64 = 1e-8;

/// The case `name` of fb-integrals-host's `tests/data/gradient.json`'s `df_rhf`.
fn case(name: &str) -> Value {
    let json: Value = serde_json::from_str(
        &std::fs::read_to_string(common::data(
            "../../../integrals/host/tests/data/gradient.json",
        ))
        .unwrap(),
    )
    .unwrap();
    json["df_rhf"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("{name} is in the reference"))
        .clone()
}

/// An `n_atom × 3` reference, its rows in turn.
fn rows(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect()
}

/// Water's four one-electron terms against PySCF's, each within
/// [`TERM_BAR`].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_one_electron_terms_match_pyscfs() {
    let case = case("h2o_ccpvdz");
    let config = common::loaded("h2o_ccpvdz", "[gradient]\n");

    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(Densities::<Scf>(PhantomData))
        .add(OneElectronGradient::<Scf>(PhantomData));
    let executor = Executor::new(config.resources.host_task_threads);
    let plan = dag
        .build(MainBus::setup(config, Backing::Real).unwrap())
        .unwrap();
    plan.budget(&executor).unwrap();
    let times = plan.execute(&executor).expect("the chain and the step run");

    let scf = plan.output(ScfStep);
    assert!(scf.converged());
    let de = scf.energy() - case["energy"].as_f64().unwrap();
    let step = times
        .iter()
        .find(|t| t.name == "one_electron_gradient")
        .expect("the step ran");
    assert!(step.locks.is_empty(), "it took {:?}", step.locks);

    let out = plan.output(OneElectronGradient::<Scf>(PhantomData));
    let terms = &case["terms"];
    let mut report = format!("h2o_ccpvdz: E - E_pyscf = {de:.1e}");
    let mut worst_all = 0.0_f64;
    for (key, got) in [
        ("kinetic", out.kinetic()),
        ("potential", out.potential()),
        ("overlap", out.overlap()),
        ("nuclear_repulsion", out.nuclear_repulsion()),
    ] {
        let want = rows(&terms[key]);
        assert_eq!(got.len(), want.len(), "{key}: n_atom × 3");
        let worst = max_abs_difference(got, &want);
        assert!(got.iter().all(|g| g.is_finite()), "{key}: {got:?}");
        report += &format!(", {key} {worst:.1e}");
        worst_all = worst_all.max(worst);
    }
    report += &format!("; the step {:.3} ms", step.run.as_secs_f64() * 1e3);
    println!("{report}");
    assert!(worst_all <= TERM_BAR, "{report}");
}

/// `fb-integrals-host`'s bar on a first-derivative store `x` contracted
/// with `m` against the contracted form, `n` the set's functions: `2 n u
/// G`, `G = 2 max |M| Σ |X|` (the module doc's "From the store").
fn store_bar(n: usize, m: &[f64], x: &[f64]) -> f64 {
    let sum: f64 = x.iter().map(|v| v.abs()).sum();
    2.0 * n as f64 * f64::EPSILON / 2.0 * 2.0 * max_abs(m) * sum
}

/// Water's one-electron terms and gradient from `hessian_shell`'s store,
/// where the plan holds it, against the contracted forms at the run's own
/// D and W (the module doc's "From the store").
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "every term of the one run against its contracted form, at the same D and W"
)]
fn waters_gradient_from_the_store_is_the_contracted_forms() {
    let config = common::loaded("h2o_ccpvdz", "[gradient]\n");
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(HessianShellStep)
        .add(Densities::<Scf>(PhantomData))
        .add(OneElectronGradient::<Scf>(PhantomData))
        .add(DfGradient::<Scf>(PhantomData))
        .add(Gradient::<Scf>(PhantomData));
    let executor = Executor::new(config.resources.host_task_threads);
    let plan = dag
        .build(MainBus::setup(config, Backing::Real).unwrap())
        .unwrap();
    let edges = plan.edges();
    // Each step's reads, in no order.
    let reads = |step: &str| {
        let mut reads = edges.iter().find(|(n, _)| *n == step).unwrap().1.clone();
        reads.sort_unstable();
        reads
    };
    assert_eq!(
        reads("one_electron_gradient"),
        ["densities", "hessian_shell"]
    );
    assert_eq!(
        reads("gradient"),
        [
            "df_gradient",
            "hessian_shell",
            "one_electron_gradient",
            "scf"
        ]
    );
    plan.budget(&executor).unwrap();
    plan.execute(&executor)
        .expect("the chain and the steps run");

    let shared = plan.bus().shared();
    let (basis, aux) = (&shared.basis, shared.aux.as_ref().unwrap());
    let (n, n_occ) = (shared.dims.n_ao, shared.dims.n_beta);
    let scf = plan.output(ScfStep);
    assert!(scf.converged());
    let store = plan.output(HessianShellStep);
    let (c, eps) = (scf.c(), scf.epsilon());
    let mut w = Vec::from_iter(std::iter::repeat_n(0.0, n * n));
    for q in 0..n {
        for p in 0..n {
            w[p + n * q] = 2.0
                * (0..n_occ)
                    .map(|i| eps[i] * c[p + n * i] * c[q + n * i])
                    .sum::<f64>();
        }
    }
    let d = scf.d();
    let one = plan.output(OneElectronGradient::<Scf>(PhantomData));
    let pass = plan.output(DfGradient::<Scf>(PhantomData));
    let minus_overlap: Vec<f64> = overlap_gradient(basis, &w).iter().map(|v| -v).collect();
    let dropped = max_abs(d) * store.layout().dropped_bound();
    let metric = metric_gradient(aux, pass.w());
    let terms = [
        (
            "kinetic",
            one.kinetic(),
            kinetic_gradient(basis, d),
            store_bar(n, d, store.kinetic_first()),
        ),
        (
            "potential",
            one.potential(),
            potential_en_gradient(basis, &point_charges(&shared.molecule), d),
            store_bar(n, d, store.potential_first()) + dropped,
        ),
        (
            "overlap",
            one.overlap(),
            minus_overlap,
            store_bar(n, &w, store.overlap_first()),
        ),
    ];
    let mut report = String::from("h2o_ccpvdz from the store:");
    let mut total_bar = 0.0;
    for (name, got, want, bar) in &terms {
        let off = max_abs_difference(got, want);
        report += &format!(" {name} {off:.1e} (bar {bar:.1e})");
        assert!(off <= *bar, "{report}");
        total_bar += bar;
    }
    // The metric's term, which the total alone carries: the step's sum
    // from the direct terms in its order.
    let metric_bar = store_bar(shared.dims.eri.n_aux, pass.w(), store.metric_first());
    total_bar += metric_bar;
    let direct: Vec<[f64; 6]> = (0..3 * shared.dims.n_atom)
        .map(|i| {
            [
                terms[0].2[i],
                terms[1].2[i],
                terms[2].2[i],
                pass.three_center()[i] + metric[i],
                0.0,
                one.nuclear_repulsion()[i],
            ]
        })
        .collect();
    let want: Vec<f64> = direct.iter().map(|t| t.iter().sum()).collect();
    let magnitude = direct
        .iter()
        .map(|t| t.iter().map(|v| v.abs()).sum::<f64>())
        .fold(0.0_f64, f64::max);
    total_bar += 6.0 * f64::EPSILON * magnitude;
    let off = max_abs_difference(plan.output(Gradient::<Scf>(PhantomData)).total(), &want);
    report += &format!("; total {off:.1e} (bar {total_bar:.1e}, the metric's {metric_bar:.1e})");
    println!("{report}");
    assert!(off <= total_bar, "{report}");
}
