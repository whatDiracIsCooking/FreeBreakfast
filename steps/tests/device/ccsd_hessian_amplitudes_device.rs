//! `ccsd_hessian_amplitudes` on a card (tier 4, `docs/ccsd_hessian.md`,
//! "The first-order quantities", "The Hessian", "The bars"): the
//! first-order blocks, ξ^x and the solve of every coordinate, against the
//! references' dense t^x (`data/ccsd_hessian_reference.py`,
//! `ccsd_hessian_<case>_first_order_amplitudes.npy`), and the amplitudes'
//! part `Kᵃ + Kᵃᵀ` against the dense script's (`data/ccsd_hessian_dense.py`,
//! `data/ccsd_hessian_terms.json`, `amplitudes`).
//!
//! The chain is planned by hand to the step, `[ccsd]` with `[hessian]`
//! planning no sum yet. It runs from the geometry, the dense script's
//! skew water (`experimental/ccsd/water_skew.xyz`) in cc-pVDZ /
//! cc-pVDZ-JKFIT with the Schwarz screen off, the SCF to 1e-12 Eh and a
//! commutator of 1e-10, the CCSD, Λ and the Z-vector to an update of
//! 1e-10, the CPHF at the step's request of 1e-10 and the solve at its
//! default 1e-9.
//!
//! **The bars, by analysis, one run.**
//!
//! - **t^x against the references', 1e-7 in the largest element**, every
//!   electron and oxygen's 1s frozen: the references' own bar against the
//!   amplitudes' central difference; the solve's update of 1e-9 over a
//!   denominator of order 0.1 Eh, and the CPHF's 1e-10 and the
//!   amplitudes' 1e-10 at first order through A's condition, under it.
//!   The orbitals' signs are the SCF's: each active and virtual orbital's
//!   is read off t1^x against the reference's before the comparison.
//! - **The part against the dense script's, 1e-9 of its largest element
//!   plus 3.9e-3 × t^x's residual**, every electron and oxygen's 1s
//!   frozen: the page's bar, the fit's solves at the JKFIT set's
//!   conditioning, and the page's measured coefficient of a t^x residual
//!   of norm τ on every coordinate, τ bounded by the solve's tolerance: an
//!   update of at most 1e-9 an element times a denominator of at most
//!   `2 (ε_max − ε_act,min)`, over `sqrt(o² v² + o v)` elements. Λ's
//!   and the Z-vector's updates of 1e-10 over gaps of order one move an
//!   element of order one by about that, under the bar's 3e-10; the
//!   CPHF's 1e-10 by 3.1e-3 of it. The orbitals' signs do not enter.
//! - **One atom a batch against every atom in one, 1e-8 in the largest
//!   element of t^x and of the part**: the solves stop independently,
//!   each within its update of 1e-9 times A's condition, the part first
//!   order in each, and the sigma's and the densities' phases are cut
//!   narrower.
//!
//! NaN-filled, under the allocation record every test binary of the steps
//! installs (`tests/common`).

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own configs and host reads, outside any step's body"
)]

use crate::common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Dag, Executor, Plan};
use fb_steps::{
    CcsdDensityStep, CcsdHessianAmplitudesStep, CcsdLambdaStep, CcsdResponseStep, CcsdStep, Config,
    CoreHamiltonianStep, EriStep, GuessStep, HessianResponseStep, HessianShellStep, MainBus,
    MetricStep, MoStoreStep, OrthogonalizerStep, OverlapStep, ScfStep,
};
use serde_json::Value;

/// t^x against the reference, absolute.
const REFERENCE_BAR: f64 = 1e-7;
/// One atom a batch against one batch, absolute.
const BATCH_BAR: f64 = 1e-8;
/// The part against the dense script's, of its largest element.
const PART_BAR: f64 = 1e-9;
/// The part's move an element per unit norm of t^x's residual on every
/// coordinate (`docs/ccsd_hessian.md`, "The bars").
const RESIDUAL_COEFFICIENT: f64 = 3.9e-3;

/// The dense script's skew water from its geometry at `frozen` orbitals
/// frozen, its SCF, CCSD, Λ and Z-vector at the fixtures' tolerances, with
/// `tables` in `[ccsd]`, writing nothing.
// FULL CHAIN: the dense script's skew water takes a second to its CCSD on the card, a cost a run directory's guard would not repay.
fn water(frozen: usize, tables: &str) -> Config {
    let xyz = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../experimental/ccsd/water_skew.xyz");
    let text = format!(
        "[molecule]\nxyz = \"{}\"\n[basis]\nname = \"cc-pvdz\"\n[eri]\n\
         aux_basis = \"cc-pvdz-jkfit\"\nschwarz_threshold = 0.0\n[scf]\n\
         energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n\
         [ccsd]\nfrozen_core = {frozen}\nenergy_tolerance = 1e-12\n\
         amplitude_tolerance = 1e-10\n{tables}[ccsd_lambda]\ntolerance = 1e-10\n\
         [ccsd_response]\ntolerance = 1e-10\n[hessian]\n",
        xyz.display()
    );
    let mut config = Config::parse(&text, &common::geometry("")).unwrap();
    config.output = None;
    config
}

/// The chain to `ccsd_hessian_amplitudes` over `config`, planned by hand and
/// budgeted on `backing`.
// FULL CHAIN: [ccsd] with [hessian] plans no sum yet, so the steps to the amplitudes' are added by hand over the caller's config.
fn budgeted(config: Config, backing: Backing) -> fb_core::error_handling::Result<Plan<MainBus>> {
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
        .add(HessianShellStep)
        .add(HessianResponseStep)
        .add(CcsdHessianAmplitudesStep);
    let plan = dag.build(MainBus::setup(config, backing)?)?;
    plan.budget(&executor)?;
    Ok(plan)
}

/// [`budgeted`] on the card, run, timed.
fn ran(config: Config) -> Plan<MainBus> {
    let start = std::time::Instant::now();
    let executor = Executor::new(config.resources.host_task_threads);
    let plan = budgeted(config, Backing::Real).expect("the chain plans and budgets");
    plan.execute(&executor).expect("the chain runs");
    println!("the chain in {:.1?}", start.elapsed());
    plan
}

/// The dense script's amplitudes' part of the case `name`, row-major.
fn part(name: &str) -> Vec<f64> {
    let text = std::fs::read_to_string(common::data("ccsd_hessian_terms.json")).unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    let case = (all["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no case {name}"));
    (case["amplitudes"].as_array().unwrap().iter())
        .flat_map(|row| row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect()
}

/// The bound on a coordinate's t^x residual norm in `plan` at the solve's
/// default tolerance, 1e-9: an element's update times the largest
/// denominator, `2 (ε_max − ε_act,min)`, over `sqrt(o² v² + o v)` elements.
fn residual(plan: &Plan<MainBus>, frozen: usize, (o, v): (usize, usize)) -> f64 {
    let scf = plan.output(ScfStep);
    let eps = scf.epsilon();
    let denominator = 2.0 * (eps[eps.len() - 1] - eps[frozen]);
    ((o * o * v * v + o * v) as f64).sqrt() * 1e-9 * denominator
}

/// The reference's case `name`: its active and virtual counts and t^x,
/// `[t1, t2]` a column, Fortran order.
fn reference(name: &str) -> (usize, usize, Vec<f64>) {
    let text = std::fs::read_to_string(common::data("ccsd_hessian.json")).unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    let case = (all["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no case {name}"));
    let count = |key: &str| case[key].as_u64().unwrap() as usize;
    let path = common::data(case["first_order_amplitudes"].as_str().unwrap());
    let shape = fb_io::npy::read_npy_shape(&path).unwrap();
    let mut t = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_into(&path, &shape, &mut t).unwrap();
    (count("n_act"), count("n_vir"), t)
}

/// The largest miss of the step's t^x `got` (`[t2, t1]` a column) against
/// the reference's `want` (`[t1, t2]`) over `o` active and `v` virtual
/// orbitals, each orbital's sign read off t1^x: the virtuals' against
/// the active orbital of the largest t1^x, then each active one's.
fn miss(got: &[f64], want: &[f64], (o, v): (usize, usize)) -> f64 {
    let (ov, column) = (o * v, o * v + o * o * v * v);
    let coordinates = want.len() / column;
    assert_eq!(got.len(), want.len(), "a column a coordinate");
    assert!(got.iter().all(|x| x.is_finite()), "every element written");
    let ours = |x: usize, i: usize, a: usize| got[x * column + o * o * v * v + i * v + a];
    let theirs = |x: usize, i: usize, a: usize| want[x * column + i * v + a];
    let dot = |i: usize, a: usize| {
        (0..coordinates)
            .map(|x| ours(x, i, a) * theirs(x, i, a))
            .sum::<f64>()
    };
    let weight = |i: usize| (0..v).map(|a| dot(i, a).abs()).sum::<f64>();
    let anchor = (0..o)
        .max_by(|&i, &j| weight(i).total_cmp(&weight(j)))
        .unwrap();
    let sign = |x: f64| if x < 0.0 { -1.0 } else { 1.0 };
    let virtuals: Vec<f64> = (0..v).map(|a| sign(dot(anchor, a))).collect();
    let active: Vec<f64> = (0..o)
        .map(|i| sign((0..v).map(|a| dot(i, a) * virtuals[a]).sum()))
        .collect();
    let mut most = 0.0_f64;
    for x in 0..coordinates {
        let (g, w) = (&got[x * column..][..column], &want[x * column..][..column]);
        for i in 0..o {
            for a in 0..v {
                let s = active[i] * virtuals[a];
                most = most.max((g[o * o * v * v + i * v + a] - s * w[i * v + a]).abs());
            }
        }
        for (ijab, y) in g[..o * o * v * v].iter().enumerate() {
            let (b, a, j, i) = (
                ijab % v,
                ijab / v % v,
                ijab / (v * v) % o,
                ijab / (v * v * o),
            );
            let s = active[i] * active[j] * virtuals[a] * virtuals[b];
            most = most.max((y - s * w[ov + ijab]).abs());
        }
    }
    most
}

/// t^x of every coordinate and the amplitudes' part, every electron and
/// oxygen's 1s frozen, within [`REFERENCE_BAR`] of the references' and
/// [`PART_BAR`] of the dense script's largest element plus
/// [`RESIDUAL_COEFFICIENT`] times t^x's residual ([`residual`]).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ccsd_hessian_amplitudes_t_x_and_part_match_the_dense_script() {
    let mut misses = Vec::new();
    for (frozen, name) in [(0, "h2o_ccpvdz"), (1, "h2o_ccpvdz_fc")] {
        let (o, v, want) = reference(name);
        let plan = ran(water(frozen, ""));
        let out = plan.output(CcsdHessianAmplitudesStep);
        let (iterations, update) = out.convergence();
        let found = miss(out.t_x(), &want, (o, v));
        let dense = part(name);
        let rows = out.rows();
        assert!(
            rows.iter().all(|x| x.is_finite()),
            "{name}: every row written"
        );
        let off = common::max_abs_difference(rows, &dense);
        let bar = PART_BAR * common::max_abs(&dense)
            + RESIDUAL_COEFFICIENT * residual(&plan, frozen, (o, v));
        println!(
            "{name}: t^x off the reference's by {found:.2e} (its largest {:.2e}); the part off \
             the dense script's by {off:.2e} (its largest {:.2e}, the bar {bar:.2e}); batches \
             of {} atoms, at most {iterations} iterations, max |dt| {update:.1e}",
            common::max_abs(&want),
            common::max_abs(&dense),
            out.atoms()
        );
        misses.push((name, found, off, bar));
    }
    for (name, found, off, bar) in misses {
        assert!(found <= REFERENCE_BAR, "{name}: t^x off by {found:e}");
        assert!(off <= bar, "{name}: the part off by {off:e}, past {bar:e}");
    }
}

/// One atom a batch, at the least `[ccsd] mem_per_gpu` a dry budget of
/// the chain takes, in steps of 256 KiB, within [`BATCH_BAR`] of every
/// atom in one batch in t^x and in the part.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ccsd_hessian_amplitudes_one_atom_a_batch_matches_one_batch() {
    let narrowest = |limit: u64| water(0, &format!("mem_per_gpu = {limit}\n"));
    let limit = (1..)
        .map(|k: u64| k << 18)
        .find(|&limit| budgeted(narrowest(limit), Backing::Dry).is_ok())
        .unwrap();
    let plain = ran(water(0, ""));
    let whole = plain.output(CcsdHessianAmplitudesStep);
    assert_eq!(whole.atoms(), 3, "the default grant holds every atom");
    let narrow = ran(narrowest(limit));
    let one = narrow.output(CcsdHessianAmplitudesStep);
    assert_eq!(
        one.atoms(),
        1,
        "[ccsd] mem_per_gpu = {limit} holds one atom a batch"
    );
    let found = common::max_abs_difference(one.t_x(), whole.t_x());
    let rows = common::max_abs_difference(one.rows(), whole.rows());
    println!(
        "one atom a batch at {limit} bytes off one batch by {found:.2e} in t^x and {rows:.2e} \
         in the part"
    );
    assert!(found <= BATCH_BAR, "{found:e}");
    assert!(rows <= BATCH_BAR, "the part: {rows:e}");
}

/// t^x and the step's host buffers, near 9 MB on the skew water with a
/// batch's `B^[x]` its most, past a host cap of 4 MiB the chain's other
/// steps are under: the step's `mem_budget` refuses them, `Unsupported`,
/// naming t^x and the cap, on a dry budget.
#[test]
fn ccsd_hessian_amplitudes_past_the_host_cap_are_refused() {
    let mut config = water(0, "");
    config.resources.host_cap_mib = Some(4);
    let error = budgeted(config, Backing::Dry)
        .err()
        .expect("the step's heap is refused");
    assert_eq!(
        error.kind,
        fb_core::error_handling::ErrorKind::Unsupported,
        "{error}"
    );
    for words in [
        "the ccsd_hessian_amplitudes step's t^x and host buffers take",
        &format!("past the host cap's {}", 4_u64 << 20),
    ] {
        assert!(error.message.contains(words), "{error}");
    }
}

/// `[ccsd_hessian_amplitudes]`' refusals at setup, `InvalidConfig` naming
/// the key: a tolerance that is not a positive finite number, a
/// `max_iterations` of 0, and a load, t^x being in no file.
#[test]
fn ccsd_hessian_amplitudes_table_refuses_its_out_of_range_keys() {
    for (table, key) in [
        ("tolerance = 0.0\n", "tolerance = 0"),
        ("tolerance = -1e-9\n", "tolerance = -0.000000001"),
        ("max_iterations = 0\n", "max_iterations = 0"),
        ("load = true\n", "load = true"),
    ] {
        let mut config = water(0, "");
        config.set_table("ccsd_hessian_amplitudes", table).unwrap();
        let error = budgeted(config, Backing::Dry).err().expect("refused");
        assert_eq!(
            error.kind,
            fb_core::error_handling::ErrorKind::InvalidConfig,
            "{error}"
        );
        assert!(
            error
                .message
                .contains(&format!("[ccsd_hessian_amplitudes] {key}")),
            "{table}: {error}"
        );
    }
}
