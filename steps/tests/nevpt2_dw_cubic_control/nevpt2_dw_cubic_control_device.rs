//! The dynamically weighted SC-QD-NEVPT2 cubic at W′ = W″ = W‴ = 0 on a
//! card (tier 4, `docs/nevpt2_cubic.md`, "Dynamic weights", "The bars"),
//! `fb_steps::DYNAMIC_CORRECTIONS_OFF`: the total, and each term the
//! dynamic path forms by its own code, is the fixed-weight cubic's at the
//! control's converged weights, its chain started from the control's
//! CASSCF, within the two runs' summed `residual_estimate`; the
//! dynamic-only terms are zero. At two points, QD state 2 of three roots
//! at β = 3:
//!
//! - `nevpt2_dw_cubic_device`'s, `examples/qd_nevpt2_dw_cubic.toml`, each
//!   estimate under 1e-7 hartree/bohr³;
//! - `nevpt2_hessian_light/h3p_skew_631g_sa2.toml`'s skew H₃⁺ at CAS(2,2),
//!   its least weight 6.4e-4, each estimate under 1e-7 of the largest
//!   element. The two chains' ‖g‖ are decades apart, and what that moves
//!   the cubic by is four times the solves' share of the estimate
//!   ("The residuals"): it is the converged point's share the case holds.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use fb_core::primitives::max_abs;
use fb_core::testing::max_abs_diff;
use fb_core_gpu::budget::Backing;
use fb_steps::{CasscfStep, Config, DYNAMIC_CORRECTIONS_OFF, run};

use crate::common;
use crate::common::qd_nevpt2_cubic::json;

/// The terms the dynamic path forms by its own code and a fixed-weight
/// QD state has too.
const OWN: [&str; 7] = [
    "e_rho_2",
    "e_rho_1",
    "e_rho_0",
    "z_terms",
    "multiplier_z",
    "multiplier_zc",
    "term_eigen",
];
/// The most a chain's `residual_estimate` may be, hartree/bohr³, or of the
/// largest element: a check on its solves, not a part of the bar they set.
const SOLVES: f64 = 1e-7;
/// The configs' line that a fixed-weight chain's weights replace.
const BETA: &str = "dynamic_weights_beta";

/// A point of the identity: its config, the paths there from `at`, its
/// runs' directories' name, and the most an estimate may be at a largest
/// element.
struct Point<'a> {
    text: &'a str,
    at: &'a Path,
    name: &'a str,
    solves: fn(f64) -> f64,
}

/// `point`'s config at `average` in place of its β, or as written: the
/// converged weights and the run's files, in the directory `name`.
// FULL CHAIN: the fixed-weight run starts from the control's CASSCF.
fn chain(point: &Point<'_>, average: Option<(&[f64], &Path)>, name: &str) -> (Vec<f64>, PathBuf) {
    let text: String = (point.text.lines())
        .map(|line| match average {
            Some((weights, _)) if line.starts_with(BETA) => {
                format!("weights = {weights:?}\nstart = \"input\"\n")
            }
            _ => format!("{line}\n"),
        })
        .collect();
    let mut config = Config::parse(&text, point.at).unwrap();
    config.input = average.map(|(_, start)| start.to_path_buf());
    let dir = common::fresh_output(name);
    config.output = Some(dir.clone());
    let started = std::time::Instant::now();
    let ran = run(config, Backing::Real).expect("the cubic's run");
    println!("{name}: {:.1} s", started.elapsed().as_secs_f64());
    let weights = ran.plan.output(CasscfStep).weights().to_vec();
    (weights, dir)
}

/// A heavy case (`docs/testing.md`, "Heavy cases"): two whole QD
/// cubics, the dynamic and the fixed. `nevpt2_dw_cubic_device.rs`'s
/// `the_dynamic_qd_cubic_example_is_its_directional_total` holds the
/// dynamic cubic at this point, and `nevpt2_cubic_qd_body_device.rs`'
/// `the_dynamic_body_is_the_energies_term_i_and_at_zero_rates_the_fixed_body_sc`
/// the identity in the body.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn without_the_corrections_the_dynamic_cubic_is_the_fixed_weight_one() {
    if fb_core::testing::fast_tests() || !fb_core::testing::heavy_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples");
    let text = std::fs::read_to_string(examples.join("qd_nevpt2_dw_cubic.toml")).unwrap();
    the_identity(&Point {
        text: &text,
        at: &examples,
        name: "nevpt2_dw_cubic",
        solves: |_| SOLVES,
    });
}

/// Slow (`docs/testing.md`, "Slow cases").
// FULL CHAIN: the fixture's SCF costs less than a run directory's guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_identity_holds_between_points_converged_decades_apart() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let data = common::data("nevpt2_hessian_light");
    let text = std::fs::read_to_string(data.join("h3p_skew_631g_sa2.toml")).unwrap();
    let roots = "nroots = 2\n";
    assert_eq!(text.matches(roots).count(), 1, "the fixture's roots");
    let text = text.replace(roots, &format!("nroots = 3\n{BETA} = 3.0\n"));
    let text = format!("{text}contraction = \"sc\"\n[cubic]\nroot = 2\nterms = true\n");
    the_identity(&Point {
        text: &text,
        at: &data,
        name: "nevpt2_dw_cubic_h3p",
        solves: |largest| SOLVES * largest,
    });
}

/// The control at `point` and the fixed-weight run at its converged
/// weights, started from its CASSCF, compared ([`the_fixed_weight_cubics`]).
fn the_identity(point: &Point<'_>) {
    let name = point.name;
    let (weights, control) = {
        struct Off;
        impl Drop for Off {
            fn drop(&mut self) {
                DYNAMIC_CORRECTIONS_OFF.store(false, Ordering::Relaxed);
            }
        }
        let _off = Off;
        DYNAMIC_CORRECTIONS_OFF.store(true, Ordering::Relaxed);
        chain(point, None, &format!("{name}_control"))
    };
    let start = Some((weights.as_slice(), control.as_path()));
    let (_, fixed) = chain(point, start, &format!("{name}_fixed"));
    let least = weights.iter().copied().fold(1.0, f64::min);
    println!("the least converged weight {least:.3e}");
    the_fixed_weight_cubics(&control, &fixed, point.solves);
}

/// The control's cubic, its files in `control`, is the fixed-weight run's
/// in `fixed`: the total and each of [`OWN`] within the two runs' summed
/// `residual_estimate`, each at most `solves` of the largest element, and
/// the dynamic-only terms zero.
fn the_fixed_weight_cubics(control: &Path, fixed: &Path, solves: fn(f64) -> f64) {
    let cube = |dir: &Path, name: &str| {
        fb_io::npy::read_npy(&dir.join(format!("{name}.npy")))
            .unwrap()
            .data
    };
    let estimates = [control, fixed].map(|dir| {
        json(&dir.join("cubic.json"))["residual_estimate"]
            .as_f64()
            .expect("the solves' estimate")
    });
    let most = solves(max_abs(&cube(fixed, "cubic")));
    for s in estimates {
        assert!(
            s > 0.0 && s <= most,
            "a chain's residual estimate is {s:e}, past {most:e}"
        );
    }
    let bar: f64 = estimates.iter().sum();
    let names = std::iter::once("cubic".to_owned()).chain(OWN.map(|t| format!("cubic_{t}")));
    let mut past = Vec::new();
    for name in names {
        let (a, b) = (cube(control, &name), cube(fixed, &name));
        let off = max_abs_diff(&a, &b);
        println!("{name}: {off:.3e} of {:.3e}, bar {bar:.3e}", max_abs(&b));
        if !(max_abs(&b) > 0.0 && off <= bar) {
            past.push(format!("{name}: {off:e} past {bar:e}"));
        }
    }
    for name in ["cubic_dynamic_cross", "cubic_dynamic_third"] {
        let largest = max_abs(&cube(control, name));
        if largest != 0.0 {
            past.push(format!("{name}: {largest:e} at W′ = W″ = W‴ = 0"));
        }
    }
    assert!(past.is_empty(), "from the fixed-weight cubic: {past:#?}");
}
