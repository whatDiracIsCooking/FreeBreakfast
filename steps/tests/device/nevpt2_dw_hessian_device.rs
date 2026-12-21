//! The dynamically weighted SC- and PC-QD-NEVPT2 Hessians' chains on a
//! card (tier 4, `docs/nevpt2_hessian.md`, "Dynamic weights", "The bars";
//! #4158, #3371), on **`h2co_skew_ccpvdz_sa3_dw`**: the skew H₂CO SA-3,
//! CAS(4,3), cc-pVDZ / cc-pVDZ-JKFIT, at `[casscf] dynamic_weights_beta =
//! 3`, `[hessian]` beside `[nevpt2] quasi_degenerate` at `contraction =
//! "sc"` or `"pc"`, the CASSCF converged from its SCF as the reference's
//! was.
//!
//! **The reference** is #3343's, committed and never recomputed:
//! `fb-mcscf`'s `tests/data/nevpt2_hessian_dw/h2co_skew_ccpvdz_sa3_dw.json`,
//! its `dw` case each SC and PC state's H·d along six seeded unit
//! directions d, its `full` case PC state 0's along every Cartesian, a
//! fourth-order central stencil of this tree's analytic dynamically
//! weighted gradient at h, h/2 and h/4, each element with the ladder's
//! error estimate; the `full` case's Hessian symmetrized, each element's
//! estimate the larger of its two.
//!
//! **The bars, by analysis, one run** (the page's):
//! - **Each element of H·d, and of PC state 0's whole Hessian, within
//!   twice its recorded estimate plus 1e-7 Eh/bohr²**, the difference's
//!   error and the solves'; the 2n+1 form is
//!   first order in the solves' residuals, at `response_tolerance` 3e-12
//!   far under it. **Under PC, plus the kept span's repeatability**
//!   ([`repeatability`], #4450): a run's metrics differ from another's by
//!   η, the GPU sums' order, which a mode kept at σ_k of its class's
//!   largest turns by η / σ_k in every part the point's multipliers feed
//!   (`docs/nevpt2_gradient.md`, "The bars": the same modes set the
//!   gradient's repeatability). PC state 1's own ket keeps Srs at 4.2e-9,
//!   so its bar takes 7.5e-5; on the RTX 3080 seven runs of it moved its
//!   Hessian by at most 1.8e-7 about their mean, and the 12-18 nightly's
//!   by 1.7e-6 (its H·d 1.2e-6 off, 2.6 of the bar without it), each move
//!   symmetric and in `hvp`, `skeleton`, the Z and the rotation terms
//!   (`hvp` by 5e-6 of its 317), none in the parts before the walks
//!   (`cp`, `root_hessian`, under 2.1e-11); at `pc_floor` 2e-8, which
//!   cuts root 1's three thin modes, three runs repeat to 1.5e-11. States
//!   0 and 2 take it through ket 1's share of them, R₁ₚ: 2.1e-8 and
//!   1.3e-7.
//! - **The asymmetry before symmetrizing under 1e-9 of max |H|, under PC
//!   plus ε / kept of it** (a thin kept span's amplification of rounding,
//!   #4028; PC state 1 keeps Sijr, Srs and Sir at 1.3e-8, 4.2e-9 and 5.7e-9
//!   of their largest, so its bar is 5.3e-8 and it measures 4e-10 to
//!   1.3e-9, at 1.8e-13 with those modes cut), **the sum over the atoms per
//!   axis under 1e-7 Eh/bohr²** (the page's rows).
//! - **The CASSCF's roots the reference's within 1e-7 hartree**: the
//!   guard that the run's stationary point is the reference's (a state
//!   average has more than one).
//! - **At W′ = W″ = 0, the fixed-weight Hessian at the converged
//!   weights within 1e-8 Eh/bohr², each part** (the page's step bar): SC's
//!   state 0 under `fb_steps::DYNAMIC_CORRECTIONS_OFF` against a chain at
//!   `[casscf] weights` the control's converged weights, no β, started
//!   from the control's CASSCF (`start = "input"`): the same point and the
//!   same arithmetic but for one solve against another, each to
//!   `response_tolerance`. Started from the SCF instead, the two CASSCFs
//!   stop at points apart within their tolerance, which moves the large
//!   parts (`hvp`, `skeleton`, `rotation_kappa`, a few hundred Eh/bohr²)
//!   by up to 1.1e-8 against each other while the total holds to 2e-11.
//! - **The two corrections and the weight slot are what the case tests**:
//!   SC's state 0 again with `fb_steps::DYNAMIC_CORRECTIONS_OFF` (W′ = W″ = 0
//!   through the chain: q, u, the Woodbury term, ẇ, H′ and H″ all zero,
//!   both corrections' parts exactly zero), and with
//!   `fb_steps::WEIGHT_SLOT_OFF` (ẇ dropped from the product's directions,
//!   the corrections kept), each missing the reference by
//!   more than ten times its bar somewhere.
//!
//! The page refuses two converged weights within the rotation tolerance
//! (`docs/nevpt2_hessian.md`, "Dynamic weights"), so the reference's
//! β = 1e-9 `zero` case, whose weights are equal to 1e-16, is refused by
//! `DfHessian<Casscf>` and is not run.
//!
//! Every case is a cc-pVDZ chain to the Hessian, slow
//! (`docs/testing.md`, "Slow cases").

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use fb_core_gpu::budget::Backing;
use fb_steps::{
    Casscf, CasscfStep, Config, DYNAMIC_CORRECTIONS_OFF, Hessian, Run, WEIGHT_SLOT_OFF, run,
};

/// The reference, under `fb-mcscf`'s test data.
const REFERENCE: &str = "../mcscf/gpu/tests/data/nevpt2_hessian_dw/h2co_skew_ccpvdz_sa3_dw.json";
/// The reference's case.
const CASE: &str = "h2co_skew_ccpvdz_sa3_dw";
/// `[casscf] dynamic_weights_beta`.
const BETA: f64 = 3.0;
/// The roots' energies against the reference's, hartree.
const ENERGY_GUARD: f64 = 1e-7;
/// The asymmetry, of max |H|, and the sum rule, Eh/bohr². Under PC the
/// asymmetry's bar adds ε / kept of max |H| ([`asymmetry_bar`]).
const ASYMMETRY: f64 = 1e-9;
const SUM_RULE: f64 = 1e-7;
/// The relative change of a metric's entries between two runs, the GPU
/// sums' order, a few u (`docs/nevpt2_gradient.md`, "The bars").
const SUMS: f64 = 1e-15;
/// A control misses by more than this many bars.
const TEN: f64 = 10.0;
/// The control against the fixed-weight chain, each part, Eh/bohr².
const FIXED_WEIGHT: f64 = 1e-8;

fn reference() -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(REFERENCE);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The reference's `dw` case.
fn dw(file: &serde_json::Value) -> &serde_json::Value {
    (file["cases"].as_array().unwrap().iter())
        .find(|c| c["variant"] == "dw")
        .expect("the dw case")
}

fn doubles(v: &serde_json::Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// The reference's chain at `state` under `contraction`, `"sc"` or
/// `"pc"`, `[casscf]` at β, or where `fixed` is given at its weights and
/// started from its directory's CASSCF (`start = "input"`), `[hessian]
/// terms` on.
fn config(
    file: &serde_json::Value,
    (state, contraction): (usize, &str),
    fixed: Option<(&[f64], &Path)>,
) -> Config {
    let atoms: Vec<serde_json::Value> = (file["atoms"].as_array().unwrap().iter())
        .map(|a| serde_json::json!({"symbol": a[0], "coord": a[1]}))
        .collect();
    let case = serde_json::json!({
        "name": CASE, "atoms": atoms, "charge": 0, "multiplicity": 1,
        "basis": file["basis"], "aux_basis": file["aux_basis"],
    });
    let mut config = common::reference_config(&case, "nevpt2_dw_hessian_");
    let set = |config: &mut Config, table: &str, keys: &str| {
        config.set_table(table, keys).unwrap();
    };
    set(
        &mut config,
        "eri",
        "aux_basis = \"cc-pvdz-jkfit\"\nschwarz_threshold = 0.0\n",
    );
    set(
        &mut config,
        "scf",
        "energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n",
    );
    let average = match fixed {
        Some((w, start)) => {
            config.input = Some(start.to_path_buf());
            format!("weights = {w:?}\nstart = \"input\"")
        }
        None => format!("dynamic_weights_beta = {BETA:?}"),
    };
    let casscf = format!(
        "ncas = {}\nnelecas = {}\nnroots = {}\n{average}\nconv_tol = 1e-13\nconv_tol_grad = 1e-11\n\
         response_tolerance = 3e-12\nmax_cycle = 200\n",
        file["ncas"], file["nelecas"], file["nroots"]
    );
    set(&mut config, "casscf", &casscf);
    set(
        &mut config,
        "nevpt2",
        &format!("quasi_degenerate = true\ncontraction = \"{contraction}\"\n"),
    );
    set(
        &mut config,
        "hessian",
        &format!("root = {state}\nterms = true\n"),
    );
    config
}

/// Sets a control while it lives, and clears it when dropped, a panic's
/// unwinding included.
struct Control(&'static AtomicBool);

impl Control {
    fn on(flag: &'static AtomicBool) -> Control {
        flag.store(true, Ordering::Relaxed);
        Control(flag)
    }
}

impl Drop for Control {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Relaxed);
    }
}

/// One chain at `state` under `contraction` (as [`config`]'s), its
/// roots guarded against the reference's.
fn chain(state: usize, contraction: &str, output: &str) -> (Run, PathBuf) {
    chain_at(state, contraction, None, output)
}

/// [`chain`], at `fixed`'s weights and start where given ([`config`]).
fn chain_at(
    state: usize,
    contraction: &str,
    fixed: Option<(&[f64], &Path)>,
    output: &str,
) -> (Run, PathBuf) {
    let file = reference();
    let mut config = config(&file, (state, contraction), fixed);
    let dir = common::fresh_output(output);
    config.output = Some(dir.clone());
    let started = std::time::Instant::now();
    let ran = run(config, Backing::Real).expect("the Hessian's run");
    let casscf = ran.plan.output(CasscfStep);
    let want = doubles(&dw(&file)["casscf_energies"]);
    println!(
        "{output}: ran in {:.1} s; E {:?}, weights {:?}",
        started.elapsed().as_secs_f64(),
        casscf.energies(),
        casscf.weights()
    );
    for (r, (e, w)) in casscf.energies().iter().zip(&want).enumerate() {
        assert!((e - w).abs() <= ENERGY_GUARD, "root {r}: E {e} against {w}");
    }
    drop(casscf);
    (ran, dir)
}

/// The largest ratio of |H·d − the reference's| to its bar, twice the
/// estimate plus 1e-7 plus `repeat` ([`repeatability`]), over `scheme`'s
/// (`"sc"` or `"pc"`) `state`'s six directions, with where.
fn worst_ratio(total: &[f64], scheme: &str, state: usize, repeat: f64) -> (f64, String) {
    let file = reference();
    let case = dw(&file);
    let quantity = (case["quantities"].as_array().unwrap().iter())
        .find(|q| q["scheme"] == scheme && q["state"].as_u64() == Some(state as u64))
        .expect("the state's quantity");
    let k = total.len().isqrt();
    let mut worst = (0.0_f64, String::new());
    for got in quantity["directions"].as_array().unwrap() {
        let at = got["direction"].as_u64().unwrap() as usize;
        let d = doubles(&case["directions"][at]);
        let (want, estimate) = (
            doubles(&got["hessian_direction"]),
            doubles(&got["error_estimate"]),
        );
        for x in 0..k {
            let hd: f64 = (0..k).map(|y| total[x * k + y] * d[y]).sum();
            let bar = 2.0 * estimate[x] + 1e-7 + repeat;
            let ratio = (hd - want[x]).abs() / bar;
            if ratio > worst.0 {
                worst = (
                    ratio,
                    format!(
                        "direction {at} row {x}: {hd:.10} against {:.10}, bar {bar:.2e}",
                        want[x]
                    ),
                );
            }
        }
    }
    worst
}

/// The asymmetry's bar, of max |H| (`docs/nevpt2_hessian.md`, "The
/// bars"): [`ASYMMETRY`], the solves' residuals through the first-order
/// form, and under PC ε / kept, `kept` the least of `hessian.json`'s
/// classes' smallest kept metric eigenvalue over its largest. A rounding of
/// ε in the metric's entries turns a kept mode at relative σ_k by ε / σ_k,
/// and H's two triangles, from different directions' products, take it
/// apart; that mode's share of H is at most max |H| (#4028's
/// amplification, here PC state 1's Srs at 4.2e-9 of its largest).
fn asymmetry_bar(record: &serde_json::Value) -> f64 {
    match least_kept(&record["kept"]) {
        Some(k) => ASYMMETRY + f64::EPSILON / k,
        None => ASYMMETRY,
    }
}

/// The least positive of a `kept` row, none without one (SC).
fn least_kept(kept: &serde_json::Value) -> Option<f64> {
    let least = (kept.as_array()?.iter())
        .filter_map(serde_json::Value::as_f64)
        .filter(|&x| x > 0.0)
        .fold(f64::INFINITY, f64::min);
    least.is_finite().then_some(least)
}

/// A PC-QD state's repeatability from run to run, Eh/bohr², per element
/// (#4450): [`SUMS`] times the largest over the kets N of
/// |R_NP| Σ_M |R_MP| / kept_N, times `largest`, the largest element of
/// the Hessian's parts; 0 under SC (no `ket_kept`). Ket N's perturbers
/// reach state P's energy only through H_eff's column N, at R_MP R_NP; a
/// change η of ket N's metric entries turns its mode kept at kept_N (its
/// least over the classes) by η / kept_N, and so each part it feeds by at
/// most that of its largest element. The eigenvectors' response takes
/// ket N's first derivatives, whose repeatability is the gradient's
/// (3e-11 Eh/bohr), not this. R_NP² is W's diagonal (`hessian.json`'s
/// `w`, W = R_P R_Pᵀ).
fn repeatability(record: &serde_json::Value, largest: f64) -> f64 {
    let Some(kets) = record["ket_kept"].as_array() else {
        return 0.0;
    };
    let (w, n) = (doubles(&record["w"]), kets.len());
    let r: Vec<f64> = (0..n).map(|m| w[m * n + m].abs().sqrt()).collect();
    let column: f64 = r.iter().sum();
    let amplification = (kets.iter().zip(&r))
        .filter_map(|(kept, r_n)| Some(r_n * column / least_kept(kept)?))
        .fold(0.0, f64::max);
    SUMS * amplification * largest
}

/// `contraction`'s state `state`'s H·d along its six directions within
/// the bars, its asymmetry and sum rule, and `hessian.json`'s dynamic
/// keys; the run, for more checks, and its [`repeatability`].
fn the_state_matches(contraction: &str, state: usize) -> (Run, f64) {
    let output = format!("nevpt2_dw_hessian_{contraction}_{state}");
    let (ran, path) = chain(state, contraction, &output);
    let out = ran.plan.output(Hessian::<Casscf>(PhantomData));
    let mut largest = 0.0_f64;
    for (name, part) in out.terms() {
        println!("{name}: max |part| {:.6e}", common::max_abs(part));
        largest = largest.max(common::max_abs(part));
    }
    let record: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path.join("hessian.json")).unwrap()).unwrap();
    let repeat = repeatability(&record, largest);
    let (ratio, at) = worst_ratio(out.total(), contraction, state, repeat);
    let top = common::max_abs(out.total());
    println!(
        "{contraction} state {state}: worst {ratio:.3} of its bar at {at} (repeatability {repeat:.2e}); \
         asymmetry {:.2e} ({:.2e} of max |H|), sum rule {:.2e}",
        out.asymmetry(),
        out.asymmetry() / top,
        out.sum_rule()
    );
    assert!(
        ratio <= 1.0,
        "{contraction} state {state}: {at}, {ratio} of its bar"
    );
    let bar = asymmetry_bar(&record);
    assert!(
        out.asymmetry() <= bar * top,
        "asymmetry {:e}, {:e} of max |H| against {bar:e}",
        out.asymmetry(),
        out.asymmetry() / top
    );
    assert!(out.sum_rule() <= SUM_RULE, "sum rule {:e}", out.sum_rule());
    assert_eq!(record["dynamic_weights_beta"].as_f64(), Some(BETA));
    let casscf = ran.plan.output(CasscfStep);
    assert_eq!(doubles(&record["weights"]), casscf.weights(), "the weights");
    let mix = doubles(&record["mix"]);
    println!("hessian.json: weights {}, mix {mix:?}", record["weights"]);
    assert_eq!(mix.len(), casscf.weights().len(), "the mix");
    assert_eq!(record["contraction"], contraction, "the contraction");
    for key in ["dynamic_first", "dynamic_second"] {
        assert!(record["terms"].get(key).is_some(), "terms holds {key}");
    }
    drop((out, casscf));
    (ran, repeat)
}

/// The largest ratio of |H_ij − the `full` case's symmetrized H_ij| to
/// twice its estimate plus 1e-7 plus `repeat` ([`repeatability`]) over PC
/// state 0's whole Hessian `total`, with where.
fn worst_full_ratio(total: &[f64], repeat: f64) -> (f64, String) {
    let file = reference();
    let case = (file["cases"].as_array().unwrap().iter())
        .find(|c| c["variant"] == "full")
        .expect("the full case");
    let (want, estimate) = (&case["checks"]["hessian"], &case["checks"]["bar"]);
    let k = total.len().isqrt();
    let mut worst = (0.0_f64, String::new());
    for i in 0..k {
        let (want, estimate) = (doubles(&want[i]), doubles(&estimate[i]));
        for j in 0..k {
            let bar = 2.0 * estimate[j] + 1e-7 + repeat;
            let ratio = (total[i * k + j] - want[j]).abs() / bar;
            if ratio > worst.0 {
                worst = (
                    ratio,
                    format!(
                        "({i}, {j}): {:.10} against {:.10}, bar {bar:.2e}",
                        total[i * k + j],
                        want[j]
                    ),
                );
            }
        }
    }
    worst
}

/// The module's doc: state 0's H·d against the reference.
///
/// Slow (#4158): one cc-pVDZ chain to the dynamically weighted Hessian;
/// `nevpt2_hessian_device.rs`'s
/// `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_dw_sc_qd_hessian_matches_the_differences_at_state_zero() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let _ = the_state_matches("sc", 0);
}

/// The module's doc: state 1's.
///
/// Slow (#4158): as state 0's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_dw_sc_qd_hessian_matches_the_differences_at_state_one() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let _ = the_state_matches("sc", 1);
}

/// The module's doc: state 2's.
///
/// Slow (#4158): as state 0's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_dw_sc_qd_hessian_matches_the_differences_at_state_two() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let _ = the_state_matches("sc", 2);
}

/// The module's doc: without the corrections (W′ = W″ = 0) state 0
/// misses by more than ten bars, both corrections' parts zero.
///
/// Slow (#4158): as state 0's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn without_the_corrections_it_misses() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let _off = Control::on(&DYNAMIC_CORRECTIONS_OFF);
    let (ran, _) = chain(0, "sc", "nevpt2_dw_hessian_corrections_off");
    let out = ran.plan.output(Hessian::<Casscf>(PhantomData));
    for (name, part) in out.terms() {
        if name.starts_with("dynamic_") {
            assert_eq!(common::max_abs(part), 0.0, "{name} is zero in the control");
        }
    }
    let (ratio, at) = worst_ratio(out.total(), "sc", 0, 0.0);
    println!("corrections off: worst {ratio:.3e} bars at {at}");
    assert!(
        ratio > TEN,
        "the corrections off miss by {ratio} bars alone"
    );
}

/// The module's doc: without the corrections (W′ = W″ = 0) state 0 is
/// the fixed-weight Hessian at the control's converged weights, started
/// from the control's CASSCF, within 1e-8, each part and the total; the
/// corrections' parts, which the fixed-weight chain does not have, zero.
///
/// Slow (#4251): two cc-pVDZ chains to the Hessian;
/// `nevpt2_hessian_device.rs`'s
/// `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn without_the_corrections_it_is_the_fixed_weight_hessian() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let (control, weights, dir) = {
        let _off = Control::on(&DYNAMIC_CORRECTIONS_OFF);
        let (ran, dir) = chain(0, "sc", "nevpt2_dw_hessian_control");
        let weights = ran.plan.output(CasscfStep).weights().to_vec();
        (ran, weights, dir)
    };
    let fixed = Some((&weights[..], dir.as_path()));
    let (fixed, _) = chain_at(0, "sc", fixed, "nevpt2_dw_hessian_fixed");
    let (control, fixed) = (
        control.plan.output(Hessian::<Casscf>(PhantomData)),
        fixed.plan.output(Hessian::<Casscf>(PhantomData)),
    );
    let parts: Vec<(&str, &[f64])> = fixed.terms().collect();
    let mut worst = (0.0_f64, "");
    for (name, part) in control.terms() {
        let difference = match parts.iter().find(|(n, _)| *n == name) {
            Some((_, want)) => {
                assert_eq!(part.len(), want.len(), "{name}: the parts' lengths");
                assert!(part.iter().all(|v| v.is_finite()), "{name}: finite");
                common::max_abs_difference(part, want)
            }
            None if name.starts_with("dynamic_") => common::max_abs(part),
            None => panic!("{name}: no part of the fixed-weight chain's"),
        };
        println!(
            "{name}: max |part| {:.3e}, max |control − fixed| {difference:.3e}",
            common::max_abs(part)
        );
        if difference > worst.0 {
            worst = (difference, name);
        }
    }
    let total = common::max_abs_difference(control.total(), fixed.total());
    println!("total: max |control − fixed| {total:.3e}; worst part {worst:?}");
    assert!(
        worst.0 <= FIXED_WEIGHT,
        "{}: the control is {:e} from the fixed-weight Hessian",
        worst.1,
        worst.0
    );
    assert!(
        total <= FIXED_WEIGHT,
        "the total: the control is {total:e} from the fixed-weight Hessian"
    );
}

/// The module's doc: with ẇ dropped from the product's directions and
/// the corrections kept, state 0 misses by more than ten bars.
///
/// Slow (#4158): as state 0's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn without_the_weight_slot_it_misses() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let _off = Control::on(&WEIGHT_SLOT_OFF);
    let (ran, _) = chain(0, "sc", "nevpt2_dw_hessian_slot_off");
    let (ratio, at) = worst_ratio(
        ran.plan.output(Hessian::<Casscf>(PhantomData)).total(),
        "sc",
        0,
        0.0,
    );
    println!("weight slot off: worst {ratio:.3e} bars at {at}");
    assert!(
        ratio > TEN,
        "the weight slot off misses by {ratio} bars alone"
    );
}

/// The module's doc: PC's state 0, its H·d along its six directions and,
/// from the same chain (the `full` case's config is the `dw` case's), its
/// whole Hessian per element against the `full` case.
///
/// Slow (#3371): one cc-pVDZ chain to the dynamically weighted PC-QD
/// Hessian; `nevpt2_hessian_device.rs`'s
/// `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_dw_pc_qd_hessian_matches_the_differences_at_state_zero() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let (ran, repeat) = the_state_matches("pc", 0);
    let (ratio, at) = worst_full_ratio(
        ran.plan.output(Hessian::<Casscf>(PhantomData)).total(),
        repeat,
    );
    println!("pc state 0's whole Hessian: worst {ratio:.3} of its bar at {at}");
    assert!(ratio <= 1.0, "the full case: {at}, {ratio} of its bar");
}

/// The module's doc: PC's state 1.
///
/// Slow (#3371): as PC's state 0's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_dw_pc_qd_hessian_matches_the_differences_at_state_one() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let _ = the_state_matches("pc", 1);
}

/// The module's doc: PC's state 2.
///
/// Slow (#3371): as PC's state 0's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_dw_pc_qd_hessian_matches_the_differences_at_state_two() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let _ = the_state_matches("pc", 2);
}
