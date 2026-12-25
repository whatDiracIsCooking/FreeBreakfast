//! The DF-CCSD Hessian's explicit part on a card (tier 4,
//! `docs/ccsd_hessian.md`, "The Hessian", "The bars"): its six pieces,
//! `one_electron_hessian`'s four and `df_hessian`'s three-center term over
//! CCSD and the metric's at `df_gradient`'s weights, against the dense
//! script's (`data/ccsd_hessian_dense.py`, `data/ccsd_hessian_terms.json`:
//! every equation of the page in NumPy over PySCF's integrals and the same
//! fit). CCSD's `df_hessian` forms no cross term: both are zero.
//!
//! The chain is planned by hand to `df_hessian`, as `[ccsd]` with
//! `[gradient]` plans it with `hessian_shell` and the two explicit steps:
//! `[ccsd]` with `[hessian]` plans no sum yet. It runs from the geometry,
//! the dense script's skew water (`experimental/ccsd/water_skew.xyz`) in
//! cc-pVDZ / cc-pVDZ-JKFIT with the Schwarz screen off, the SCF to 1e-12
//! Eh and a commutator of 1e-10, the CCSD, Λ and the Z-vector to an
//! update of 1e-10.
//!
//! **The bars, by analysis, one run.**
//!
//! - **The explicit part against the dense script's, 1e-9 of its largest
//!   element**, every electron correlated and oxygen's 1s frozen: the
//!   page's bar, the fit's solves at the JKFIT set's conditioning, as
//!   `docs/hessian.md`'s explicit terms. The terms are at the chain's
//!   relaxed densities, first order in D_rel, W and Γ3_rel: the solves'
//!   updates of 1e-10 over gaps of order one move an element of order one
//!   by about that, under the bar's 4e-10.
//! - **The SCF's densities through CCSD's path, 1e-8**: `ccsd_density`'s
//!   files rewritten to D_HF, its Γ3 and `F^g = 2 F O` give D_rel = D_HF
//!   and the SCF's W (`ccsd_gradient_device.rs`' case), and the
//!   three-center and metric terms then the DF-RHF `df_hessian`'s and its
//!   metric's at its own weights: the two passes' rounding, the store's
//!   pairs against the SCF's Coulomb pair and occupied pairs.
//! - **The narrowest batch against the plain run, 1e-10 of the largest
//!   element**: the same arithmetic but for the order of the sums, the
//!   explicit pass's aux batches at the least `[eri] mem_per_gpu` the
//!   chain takes. No bitwise check.
//!
//! NaN-filled, under the allocation record every test binary of the steps
//! installs (`tests/common`).

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own configs and host reads, outside any step's body"
)]

use crate::common;

use std::marker::PhantomData;

use fb_core::error_handling::Result;
use fb_core::primitives::max_abs;
use fb_core::primitives::{lower_index, triangle_len};
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan, Step};
use fb_integrals_host::df_metric_hessian::metric_hessian;
use fb_steps::{
    Ccsd, CcsdDensityStep, CcsdLambdaStep, CcsdResponseStep, CcsdStep, Config, CoreHamiltonianStep,
    Densities, DfGradient, DfHessian, EriStep, GuessStep, HessianShellStep, MainBus, MetricStep,
    MoStoreStep, OneElectronHessian, OrthogonalizerStep, OverlapStep, Scf, ScfStep,
};
use serde_json::Value;

/// The bar on an element against the dense script's, of its largest.
const REFERENCE_BAR: f64 = 1e-9;
/// The bar on the SCF's terms by CCSD's path, hartree/bohr².
const SCF_BAR: f64 = 1e-8;
/// The bar on the narrowest batch against the plain run, of the largest
/// element.
const PLACEMENT_BAR: f64 = 1e-10;

/// The dense script's explicit part of the case at `frozen`, row-major.
fn reference(frozen: usize) -> Vec<f64> {
    let text = std::fs::read_to_string(common::data("ccsd_hessian_terms.json")).unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    let case = (all["cases"].as_array().unwrap().iter())
        .find(|c| c["frozen"] == frozen)
        .unwrap_or_else(|| panic!("no case at {frozen} frozen"));
    (case["explicit"].as_array().unwrap().iter())
        .flat_map(|row| row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect()
}

/// The dense script's skew water from its geometry, its SCF at the
/// fixtures' tolerances, with `tables`, writing nothing.
// FULL CHAIN: the dense script's skew water takes a second to its CCSD on the card, a cost a run directory's guard would not repay.
fn skew(tables: &str) -> Config {
    let xyz = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../experimental/ccsd/water_skew.xyz");
    let text = format!(
        "[molecule]\nxyz = \"{}\"\n[basis]\nname = \"cc-pvdz\"\n[eri]\n\
         aux_basis = \"cc-pvdz-jkfit\"\nschwarz_threshold = 0.0\n[scf]\n\
         energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n{tables}",
        xyz.display()
    );
    let mut config = Config::parse(&text, &common::geometry("")).unwrap();
    config.output = None;
    config
}

/// The skew water at `frozen` orbitals frozen, the CCSD, Λ and the
/// Z-vector to an update of 1e-10, with `[gradient]` and `[hessian]`.
// FULL CHAIN: as skew's.
fn water(frozen: usize) -> Config {
    skew(&format!(
        "[ccsd]\nfrozen_core = {frozen}\nenergy_tolerance = 1e-12\n\
         amplitude_tolerance = 1e-10\n[ccsd_lambda]\ntolerance = 1e-10\n\
         [ccsd_response]\ntolerance = 1e-10\n[gradient]\n[hessian]\n"
    ))
}

/// The chain to `df_hessian` over `config`, planned by hand and budgeted
/// on `backing`.
// FULL CHAIN: [ccsd] with [hessian] plans no sum yet, so the steps to the explicit part are added by hand over the caller's config.
fn budgeted(config: Config, backing: Backing) -> Result<Plan<MainBus>> {
    let executor = Executor::new(config.resources.host_task_threads);
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(MoStoreStep)
        .add(CcsdStep)
        .add(CcsdLambdaStep)
        .add(CcsdDensityStep)
        .add(CcsdResponseStep)
        .add(Densities::<Ccsd>(PhantomData))
        .add(DfGradient::<Ccsd>(PhantomData))
        .add(HessianShellStep)
        .add(OneElectronHessian::<Ccsd>(PhantomData))
        .add(DfHessian::<Ccsd>(PhantomData));
    let plan = dag.build(MainBus::setup(config, backing)?)?;
    plan.budget(&executor)?;
    Ok(plan)
}

/// [`budgeted`] on the card, run, timed.
fn ran(config: Config) -> Plan<MainBus> {
    let start = std::time::Instant::now();
    let executor = Executor::new(config.resources.host_task_threads);
    let plan = budgeted(config, Backing::Real).expect("the chain plans and budgets");
    if let Some(output) = &plan.bus().shared().config.output {
        std::fs::create_dir_all(output).unwrap();
    }
    plan.execute(&executor).expect("the chain runs");
    println!("the chain in {:.1?}", start.elapsed());
    plan
}

/// The three-center term and the metric's `Σ W_PQ d²(P|Q)` at
/// `df_gradient`'s weights of `plan`'s method `M`.
fn two_electron<M>(plan: &Plan<MainBus>) -> [Vec<f64>; 2]
where
    DfHessian<M>: Step<MainBus, Output = fb_steps::DfHessianOutput>,
    DfGradient<M>: Step<MainBus, Output = fb_steps::DfGradientOutput>,
{
    let df = plan.output(DfHessian::<M>(PhantomData));
    let gradient = plan.output(DfGradient::<M>(PhantomData));
    let aux = plan.bus().shared().aux.as_ref().expect("[eri]'s aux basis");
    [
        df.three_center().to_vec(),
        metric_hessian(aux, gradient.w()),
    ]
}

/// The explicit part of `plan`, its pieces summed: the one-electron
/// terms, the three-center term, the metric's and the two cross terms,
/// each finite, the cross terms zero.
fn explicit(plan: &Plan<MainBus>) -> Vec<f64> {
    let one = plan.output(OneElectronHessian::<Ccsd>(PhantomData));
    let df = plan.output(DfHessian::<Ccsd>(PhantomData));
    let [three_center, metric] = two_electron::<Ccsd>(plan);
    let [cross_j, cross_k] = df.cross();
    assert!(
        cross_j.iter().chain(cross_k).all(|x| *x == 0.0),
        "CCSD's df_hessian forms no cross term"
    );
    assert_eq!(df.cross_pairs(), 0, "and screens no pair");
    let pieces: [(&str, &[f64]); 6] = [
        ("kinetic", one.kinetic()),
        ("potential", one.potential()),
        ("overlap", one.overlap()),
        ("nuclear_repulsion", one.nuclear_repulsion()),
        ("three_center", &three_center),
        ("metric", &metric),
    ];
    for (name, piece) in pieces {
        assert!(piece.iter().all(|x| x.is_finite()), "{name}: finite");
        println!("{name}: largest {:.3e}", max_abs(piece));
    }
    (0..three_center.len())
        .map(|i| pieces.iter().map(|(_, p)| p[i]).sum())
        .collect()
}

/// The explicit part, every electron correlated and oxygen's 1s frozen,
/// within [`REFERENCE_BAR`] of the dense script's largest element.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_ccsd_explicit_part_matches_the_dense_script() {
    let _card = common::hold_the_card();
    for frozen in [0, 1] {
        let got = explicit(&ran(water(frozen)));
        let want = reference(frozen);
        assert_eq!(got.len(), want.len(), "3 n_atom × 3 n_atom");
        let off = common::max_abs_difference(&got, &want);
        let largest = max_abs(&want);
        println!(
            "{frozen} frozen: the explicit part's largest {largest:.3e}, {off:.2e} off the \
             dense script's, {:.2e} of it",
            off / largest
        );
        assert!(
            off <= REFERENCE_BAR * largest,
            "{frozen} frozen: {off:e} off the reference"
        );
    }
}

/// The `n × n` matrix with `value(i)` on the first `n_occ` diagonal
/// elements, row-major.
fn diagonal(n: usize, n_occ: usize, value: impl Fn(usize) -> f64) -> Vec<f64> {
    let mut m = vec![0.0; n * n];
    (0..n_occ).for_each(|i| m[i * (n + 1)] = value(i));
    m
}

/// The SCF's terms by CCSD's path: `ccsd_density`'s files rewritten to
/// D_HF, its Γ3 (`Γ3_Q,ij = 2 δ_ij d_Q − 2 B_Q,ij`), `F^g = 2 F O` and a
/// zero right-hand side, then loaded, so `ccsd_response` gives D_HF and
/// the SCF's W; the three-center and metric terms against the DF-RHF
/// `df_hessian`'s and its metric's at the same SCF, loaded from the first
/// run's output, at [`SCF_BAR`].
///
/// Slow: `waters_ccsd_explicit_part_matches_the_dense_script` is its fast representative.
// FULL CHAIN: the load reads files a run of the chain wrote.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_scf_densities_give_the_scfs_explicit_terms() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let dir = common::fresh_output("ccsd_df_hessian_scf");
    let mut config = water(0);
    config.options_mut::<CcsdDensityStep>().write = Some(true);
    // The DF-RHF pass and the second run load the SCF, and the second the
    // CCSD, from this run's output.
    config.options_mut::<ScfStep>().write = Some(true);
    config.options_mut::<CcsdStep>().write = Some(true);
    config.output = Some(dir.clone());
    let first = ran(config);
    let scf = {
        let mut config = skew("[gradient]\n[hessian]\n");
        config.options_mut::<ScfStep>().load = true;
        config.input = Some(dir.clone());
        let executor = Executor::new(config.resources.host_task_threads);
        let mut dag = Dag::new();
        dag.add(OverlapStep)
            .add(CoreHamiltonianStep)
            .add(GuessStep)
            .add(OrthogonalizerStep)
            .add(MetricStep)
            .add(EriStep)
            .add(ScfStep)
            .add(Densities::<Scf>(PhantomData))
            .add(DfGradient::<Scf>(PhantomData))
            .add(HessianShellStep)
            .add(DfHessian::<Scf>(PhantomData));
        let plan = dag
            .build(MainBus::setup(config, Backing::Real).unwrap())
            .unwrap();
        plan.budget(&executor).unwrap();
        plan.execute(&executor)
            .expect("the DF-RHF explicit pass runs");
        two_electron::<Scf>(&plan)
    };
    let (scf_out, store) = (first.output(ScfStep), first.output(MoStoreStep));
    let shared = first.bus().shared();
    let (n, n_occ) = (shared.dims.n_ao, shared.dims.n_beta);
    let q = first.output(CcsdDensityStep).gamma3().len() / (n * n);
    let eps = scf_out.epsilon().to_vec();
    // Γ3_HF from the store's occupied triangle, in aux rows.
    let n_oo = triangle_len(n_occ);
    let mut g3 = vec![0.0; q * n * n];
    for (qa, slab) in g3.chunks_exact_mut(n * n).enumerate() {
        let oo = &store.oo()[n_oo * qa..n_oo * (qa + 1)];
        let b = |i: usize, j: usize| oo[lower_index(i.max(j), i.min(j))];
        let d: f64 = 2.0 * (0..n_occ).map(|i| b(i, i)).sum::<f64>();
        for i in 0..n_occ {
            for j in 0..n_occ {
                slab[i * n + j] = -2.0 * b(i, j);
            }
            slab[i * (n + 1)] += 2.0 * d;
        }
    }
    drop((scf_out, store));
    drop(first);
    let c_order = |file: &str, shape: &[usize], data: &[f64]| {
        fb_io::npy::write_npy_c(&dir.join(file), shape, data).unwrap();
    };
    c_order("ccsd_density_d.npy", &[n, n], &diagonal(n, n_occ, |_| 2.0));
    c_order(
        "ccsd_density_fock.npy",
        &[n, n],
        &diagonal(n, n_occ, |i| 2.0 * eps[i]),
    );
    c_order("ccsd_density_gamma3.npy", &[q, n, n], &g3);
    fb_io::npy::write_npy(
        &dir.join("ccsd_density_rhs.npy"),
        &[n - n_occ, n_occ],
        &vec![0.0; (n - n_occ) * n_occ],
    )
    .unwrap();

    let mut config = water(0);
    config.options_mut::<CcsdDensityStep>().load = true;
    config.input = Some(dir);
    config.options_mut::<ScfStep>().load = true;
    config.options_mut::<CcsdStep>().load = true;
    let second = ran(config);
    let got = two_electron::<Ccsd>(&second);
    for (name, got, want) in [
        ("three_center", &got[0], &scf[0]),
        ("metric", &got[1], &scf[1]),
    ] {
        let off = common::max_abs_difference(got, want);
        println!(
            "the SCF's densities: the {name} term {off:.1e} off the DF-RHF one, largest {:.3e}",
            max_abs(want)
        );
        assert!(off <= SCF_BAR, "the {name} term by the same path, {off:e}");
    }
}

/// The least `[eri] mem_per_gpu` the water's chain with its core frozen
/// takes, by bisection over dry budgets: the refusal below it.
fn least_eri() -> u64 {
    let takes = |limit: u64| {
        let mut config = water(1);
        config.options_mut::<EriStep>().mem_per_gpu = Some(limit);
        config.output = None;
        budgeted(config, Backing::Dry).is_ok()
    };
    let (mut lo, mut hi) = (0u64, 1u64 << 31);
    assert!(takes(hi), "2 GiB holds water");
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if takes(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

/// Water with its core frozen at the least `[eri] mem_per_gpu` the chain
/// takes, the explicit pass's aux batches at their narrowest, against the
/// plain run within [`PLACEMENT_BAR`] of its largest element.
///
/// Slow: `waters_ccsd_explicit_part_matches_the_dense_script` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_narrowest_batch_gives_the_plain_explicit_part() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let want = explicit(&ran(water(1)));
    let largest = max_abs(&want);
    let eri = least_eri();
    println!("the least [eri] mem_per_gpu = {eri}");
    let mut narrow = water(1);
    narrow.options_mut::<EriStep>().mem_per_gpu = Some(eri);
    let got = explicit(&ran(narrow));
    let off = common::max_abs_difference(&got, &want);
    println!(
        "the narrowest batch: {off:.2e} off the plain run, of {largest:.3e}, {:.2e}",
        off / largest
    );
    assert!(off <= PLACEMENT_BAR * largest, "{off:e}");
}
