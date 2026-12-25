//! `[ccsd]` with `[gradient]` on a card (tier 4, `docs/ccsd_gradient.md`,
//! "The bars"): the DF-CCSD gradient of the four cases of
//! `fb-cc`'s `tests/data/ccsd_gradient.json`, each from its committed run directory
//! (`common::loaded`, the SCF converged to 1e-12 Eh and a commutator of
//! 1e-10), through `mo_store`, `ccsd` at `energy_tolerance` 1e-11 and
//! `amplitude_tolerance` 1e-9, `ccsd_lambda`, `ccsd_density` and
//! `ccsd_response` at their defaults, CCSD's `df_gradient` and
//! `ccsd_gradient`. The water's directories, `h2o_ccpvdz` and
//! `h2o_ccpvdz_fc`, hold its CCSD too, its update stopped at 1e-10, which
//! the water's cases load in place of the iteration; the ammonium's and
//! carbon monoxide's hold the SCF alone, one case each, whose CCSD a
//! fixture's guard would iterate once again.
//!
//! **The reference** is the Richardson difference of PySCF's DF-RHF +
//! DF-CCSD energy over the same fit, h = 1e-3 and 2e-3 bohr
//! (`ccsd_gradient_reference.py`).
//!
//! **The bars, by analysis, one run.**
//!
//! - **Against the reference, 1e-7 hartree/bohr**: the difference's
//!   truncation is under 1e-10 and each energy's convergence over h about
//!   1e-8 (`docs/mp2_gradient.md`, "The bars").
//! - **The sum over atoms, 1e-8** an axis: translational invariance by the
//!   arithmetic alone.
//! - **The six terms against the total, 1e-13**: the adds' rounding.
//! - **The SCF's gradient by the same path, 1e-8**: D_HF, its Γ3 and
//!   `F^g = 2 F O` loaded as `ccsd_density`'s files give z = 0, D_rel =
//!   D_HF and the SCF's W, and the two steps then give the run's own DF-RHF
//!   `gradient` step's: the store's scale and both factors, the metric's
//!   weight and every one-electron sign.
//! - **The narrowest batches and two logical GPUs, 1e-8** against the
//!   plain run: the least `[ccsd] mem_per_gpu` and `[eri] mem_per_gpu`
//!   the plan takes, and the plain limits on two logical GPUs of one card;
//!   each solve of the chain stops at 1e-9 or under, independently, so the
//!   bar is the solves', first order in the gradient. No bitwise check.
//! - **The round trips, exactly**: each step's files written, then loaded
//!   by a second plan, bit for bit (`docs/step_files.md`, "The round-trip
//!   tests").

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own configs and host reads, outside any step's body"
)]

use crate::common;
use fb_steps::Scf;
use std::marker::PhantomData;

use fb_core::primitives::max_abs;
use fb_core::primitives::{lower_index, triangle_len};
use fb_core::testing::bits;
use fb_core_gpu::budget::Backing;
use fb_steps::{
    Ccsd, CcsdDensityStep, CcsdStep, Config, DfGradient, EriStep, Gradient, MoStoreStep, Run,
    ScfStep, run,
};
use serde_json::Value;

/// The bar on a component against the Richardson reference, hartree/bohr.
const REFERENCE_BAR: f64 = 1e-7;
/// The bar on the sum over the atoms, an axis.
const SUM_BAR: f64 = 1e-8;
/// The bar on the six terms' sum against the total.
const TERMS_BAR: f64 = 1e-13;
/// The bar on the SCF's gradient by the same path, and on a placement
/// against the plain run.
const BAR: f64 = 1e-8;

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

/// The reference's rows of three, flat.
fn flat(value: &Value) -> Vec<f64> {
    (value.as_array().unwrap().iter())
        .flat_map(|row| row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect()
}

/// The whole chain over the run directory `dir`, its SCF and its CCSD
/// loaded, `frozen` orbitals frozen, at the cases' tolerances.
fn chain(dir: &str, frozen: usize) -> Config {
    common::ccsd_gradient(dir, frozen)
}

/// `config` run on the card, timed, the gradient's record printed.
fn ran(config: Config) -> Run {
    let start = std::time::Instant::now();
    let run = run(config, Backing::Real).expect("the gradient runs");
    {
        let out = run.plan.output(Gradient::<Ccsd>(PhantomData));
        println!(
            "the chain in {:.1?}: pass two's batches of {} rows; SCF commutator {:.1e}, Λ's \
             last update {:.1e}, the Z-vector's residual {:.1e}",
            start.elapsed(),
            run.plan
                .output(DfGradient::<Ccsd>(PhantomData))
                .aux_batch_width(),
            out.residual(),
            out.lambda_update().expect("CCSD's field"),
            out.response_residual().expect("CCSD's field")
        );
    }
    run
}

/// The case `name` from the run directory `dir`, `frozen` orbitals
/// frozen: the gradient against the reference and its sum over atoms.
fn check(name: &str, dir: &str, frozen: usize) {
    let _card = common::hold_the_card();
    let case = case(name);
    let run = ran(chain(dir, frozen));
    let held = common::runs().join(dir).join("ccsd_t1.npy").is_file();
    assert_eq!(
        run.loaded("ccsd"),
        held,
        "{name}: the CCSD is the run directory's where it holds it"
    );
    let out = run.plan.output(Gradient::<Ccsd>(PhantomData));
    let g = out.total();
    let reference = flat(&case["gradient"]);
    assert_eq!(g.len(), reference.len(), "{name}: n_atom × 3");
    assert!(g.iter().all(|x| x.is_finite()), "{name}: finite");
    let off = common::max_abs_difference(g, &reference);
    let n_atom = g.len() / 3;
    let sums: Vec<f64> = (0..3)
        .map(|k| (0..n_atom).map(|a| g[3 * a + k]).sum())
        .collect();
    println!(
        "{name}: largest {:.3e}, {off:.2e} off the Richardson reference; sums over atoms \
         {sums:?}",
        max_abs(&reference)
    );
    assert!(off <= REFERENCE_BAR, "{name}: {off:e} off the reference");
    assert!(
        sums.iter().all(|s| s.abs() <= SUM_BAR),
        "{name}: the sum over atoms, {sums:?}"
    );
}

/// Water in cc-pVDZ, every electron correlated.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_gradient_matches_the_reference() {
    check("h2o_ccpvdz", "h2o_ccpvdz", 0);
}

/// Water in cc-pVDZ, oxygen's 1s frozen.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_gradient_with_its_core_frozen_matches_the_reference() {
    check("h2o_ccpvdz_fc", "h2o_ccpvdz_fc", 1);
}

/// The ammonium cation in cc-pVDZ, every electron correlated.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ammoniums_gradient_matches_the_reference() {
    check("nh4_ccpvdz", "nh4_ccpvdz", 0);
}

/// Carbon monoxide in cc-pVTZ, f shells reached, both 1s cores frozen.
///
/// Slow (`docs/testing.md`, "Slow cases"): cc-pVTZ, 2.2 s on the
/// gfx1200; `waters_gradient_matches_the_reference` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn carbon_monoxides_gradient_matches_the_reference() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check("co_ccpvtz", "co_ccpvtz", 2);
}

/// `[gradient] terms` on water with its core frozen: the six terms by
/// name sum to the total within [`TERMS_BAR`], `coulomb` is zero, and
/// the total is the reference's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_six_terms_sum_to_the_total() {
    let _card = common::hold_the_card();
    let mut config = chain("h2o_ccpvdz_fc", 1);
    config.options_mut::<Gradient<Scf>>().terms = true;
    let run = ran(config);
    let g = run.plan.output(Gradient::<Ccsd>(PhantomData));
    let names: Vec<&str> = g.terms().map(|(name, _)| name).collect();
    assert_eq!(
        names,
        [
            "kinetic",
            "potential",
            "overlap",
            "coulomb",
            "exchange",
            "nuclear_repulsion"
        ]
    );
    let mut sum = vec![0.0; g.total().len()];
    for (name, term) in g.terms() {
        if name == "coulomb" {
            assert!(term.iter().all(|x| *x == 0.0), "no Coulomb pair: {term:?}");
        }
        sum.iter_mut().zip(term).for_each(|(s, t)| *s += t);
    }
    let off = common::max_abs_difference(&sum, g.total());
    let reference = flat(&case("h2o_ccpvdz_fc")["gradient"]);
    let miss = common::max_abs_difference(g.total(), &reference);
    println!("terms: their sum {off:.1e} off the total, {miss:.1e} off the reference");
    assert!(off <= TERMS_BAR, "the terms' sum, {off:e}");
    assert!(miss <= REFERENCE_BAR, "the split total, {miss:e}");
}

/// The `n × n` matrix with `value(i)` on the first `n_occ` diagonal
/// elements, row-major.
fn diagonal(n: usize, n_occ: usize, value: impl Fn(usize) -> f64) -> Vec<f64> {
    let mut m = vec![0.0; n * n];
    (0..n_occ).for_each(|i| m[i * (n + 1)] = value(i));
    m
}

/// The SCF's gradient by the same path: `ccsd_density`'s files rewritten
/// to D_HF, its Γ3 (`Γ3_Q,ij = 2 δ_ij d_Q − 2 B_Q,ij`), `F^g = 2 F O` and
/// a zero right-hand side, then loaded, so `ccsd_response` gives D_HF and
/// the SCF's W; the two steps' gradient against the DF-RHF `gradient`
/// step's on the same run directory at [`BAR`].
// FULL CHAIN: the load reads files a run of the chain wrote.
/// Slow: `waters_gradient_matches_the_reference` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_scf_densities_give_the_scfs_gradient() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let scf_gradient = {
        let run = run(common::loaded("h2o_ccpvdz", "[gradient]\n"), Backing::Real)
            .expect("the DF-RHF gradient runs");
        run.plan
            .output(Gradient::<Scf>(PhantomData))
            .total()
            .to_vec()
    };
    let dir = common::fresh_output("ccsd_gradient_scf");
    let mut config = chain("h2o_ccpvdz", 0);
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

    let mut config = chain("h2o_ccpvdz", 0);
    config.options_mut::<CcsdDensityStep>().load = true;
    config.input = Some(dir.clone());
    config.output = Some(common::fresh_output("ccsd_gradient_scf_loaded"));
    let second = ran(config);
    let out = second.plan.output(Gradient::<Ccsd>(PhantomData));
    let g = out.total();
    let off = common::max_abs_difference(g, &scf_gradient);
    println!(
        "the SCF's densities: {off:.1e} off the DF-RHF gradient, largest {:.3e}",
        max_abs(&scf_gradient)
    );
    assert!(off <= BAR, "the SCF's gradient by the same path, {off:e}");
}

/// The least `[ccsd] mem_per_gpu`, then the least `[eri] mem_per_gpu` at
/// it, that water's chain with its core frozen takes, by bisection over
/// dry budgets: the refusal below each.
fn least() -> (u64, u64) {
    let takes = |ccsd: Option<u64>, eri: Option<u64>| {
        let mut config = chain("h2o_ccpvdz_fc", 1);
        config.options_mut::<CcsdStep>().mem_per_gpu = ccsd;
        config.options_mut::<EriStep>().mem_per_gpu = eri;
        config.output = None;
        run(config, Backing::Dry).is_ok()
    };
    let bisect = |takes: &dyn Fn(u64) -> bool| {
        let (mut lo, mut hi) = (0u64, 1u64 << 31);
        assert!(takes(hi), "2 GiB holds water");
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if takes(mid) { hi = mid } else { lo = mid }
        }
        hi
    };
    let ccsd = bisect(&|limit| takes(Some(limit), None));
    let eri = bisect(&|limit| takes(Some(ccsd), Some(limit)));
    (ccsd, eri)
}

/// Water with its core frozen at the narrowest batches, the least `[ccsd]
/// mem_per_gpu` and the least `[eri] mem_per_gpu` beside it, and at the
/// plain limits on two logical GPUs of one card, each against the plain
/// run within [`BAR`].
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `waters_gradient_with_its_core_frozen_matches_the_reference` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_narrowest_batches_and_two_gpus_give_the_plain_gradient() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let plain = ran(chain("h2o_ccpvdz_fc", 1));
    let want = plain
        .plan
        .output(Gradient::<Ccsd>(PhantomData))
        .total()
        .to_vec();
    let (ccsd, eri) = least();
    println!("the least [ccsd] mem_per_gpu = {ccsd}, [eri] mem_per_gpu = {eri}");
    let mut narrow = chain("h2o_ccpvdz_fc", 1);
    narrow.options_mut::<CcsdStep>().mem_per_gpu = Some(ccsd);
    narrow.options_mut::<EriStep>().mem_per_gpu = Some(eri);
    let mut two = chain("h2o_ccpvdz_fc", 1);
    two.resources.devices = vec![0, 0];
    for (what, config) in [("the narrowest batches", narrow), ("two GPUs", two)] {
        let run = ran(config);
        let out = run.plan.output(Gradient::<Ccsd>(PhantomData));
        let g = out.total();
        let off = common::max_abs_difference(g, &want);
        println!("{what}: {off:.1e} off the plain run");
        assert!(g.iter().all(|x| x.is_finite()), "{what}: finite");
        assert!(
            out.lambda_update().is_some_and(|u| u <= 1e-9)
                && out.response_residual().is_some_and(|r| r <= 1e-9),
            "{what}: every solve converged"
        );
        assert!(off <= BAR, "{what}: {off:e}");
    }
}

/// Water's whole chain in cc-pVDZ, every table but the round trip's
/// step's.
// FULL CHAIN: the round trips run the calculation they write and load.
const WATER: &str = "[ccsd]\n[gradient]\n[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                     [eri]\naux_basis = \"cc-pvdz-jkfit\"\n";

/// CCSD's `df_gradient`'s files written, then loaded by a second plan
/// (`docs/step_files.md`, "The round-trip tests"): its three-center term,
/// W_PQ and pass two's width bit for bit, and the gradient read from them
/// the first run's within [`BAR`], since the loading run's upstream runs
/// again.
// FULL CHAIN: the round trip runs the calculation it writes and loads.
/// Slow: `the_gradient_round_trips_through_its_files` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_two_electron_terms_round_trip_through_their_files() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let (first, loaded) = common::round_trip::<DfGradient<Ccsd>>(
        &format!("{WATER}[df_gradient]\n"),
        Backing::Real,
        "df_gradient",
        &[
            "ccsd_df_gradient.json",
            "ccsd_three_center_gradient.npy",
            "ccsd_metric_weight.npy",
        ],
    );
    let (a, b) = (
        first.plan.output(DfGradient::<Ccsd>(PhantomData)),
        loaded.plan.output(DfGradient::<Ccsd>(PhantomData)),
    );
    assert_eq!(bits(a.three_center()), bits(b.three_center()), "the term");
    assert_eq!(bits(a.w()), bits(b.w()), "W_PQ");
    assert_eq!(a.aux_batch_width(), b.aux_batch_width(), "the width");
    let off = common::max_abs_difference(
        first.plan.output(Gradient::<Ccsd>(PhantomData)).total(),
        loaded.plan.output(Gradient::<Ccsd>(PhantomData)).total(),
    );
    println!("the gradient over the loaded terms: {off:.1e} off the first run's");
    assert!(off <= BAR, "the downstream gradient, {off:e}");
}

/// CCSD's `gradient`'s files written, then loaded by a second plan: the
/// gradient and the record's three residuals bit for bit; a step nothing
/// reads, so no downstream product.
// FULL CHAIN: the round trip runs the calculation it writes and loads.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_gradient_round_trips_through_its_files() {
    let _card = common::hold_the_card();
    let (first, loaded) = common::round_trip::<Gradient<Ccsd>>(
        &format!("{}[gradient]\n", WATER.replace("[gradient]\n", "")),
        Backing::Real,
        "ccsd_gradient",
        &["gradient.json", "gradient.npy"],
    );
    let (a, b) = (
        first.plan.output(Gradient::<Ccsd>(PhantomData)),
        loaded.plan.output(Gradient::<Ccsd>(PhantomData)),
    );
    assert_eq!(bits(a.total()), bits(b.total()), "the gradient");
    for (what, x, y) in [
        ("residual", Some(a.residual()), Some(b.residual())),
        ("lambda_update", a.lambda_update(), b.lambda_update()),
        (
            "response_residual",
            a.response_residual(),
            b.response_residual(),
        ),
    ] {
        assert!(x.is_some(), "{what}");
        assert_eq!(x.map(f64::to_bits), y.map(f64::to_bits), "{what}");
    }
}
