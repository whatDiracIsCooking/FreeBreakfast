//! `cubic` beside `[nevpt2] quasi_degenerate` on a card (tier 4,
//! `docs/nevpt2_cubic.md`, "A QD state", "The bars"): the SC- and
//! PC-QD-NEVPT2 cubic of one state through the binary, at `fb-mcscf`'s QD harness
//! points (`tests/data/nevpt2_cubic_point/`'s `qd_unequal_*` and
//! `qd_equal_*`), the skew H₂CO in cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,3), QD
//! state 2: `examples/qd_nevpt2_cubic.toml` at (0.5, 0.3, 0.2), every pair
//! of roots rotating, and `examples/qd_nevpt2_equal_cubic.toml` at equal
//! weights, every pair with a ζ, SC's, and their PC twins
//! `examples/qd_nevpt2_pc_cubic.toml` and
//! `examples/qd_nevpt2_pc_equal_cubic.toml` at the default floor of 1e-10.
//! One chain a point and contraction serves every check, each read from
//! its files:
//!
//! - **Check (a)**: `cubic.npy` against aᵀ R(v) b, the directional
//!   difference of the analytic QD Hessian, along the point's two rows
//!   (`<point>_total`), within twice the reference's bar plus S, under PC
//!   plus ε / kept and η max_N |R_NP| Σ_M |R_MP| / kept_N of the largest
//!   element, both from the run's `ket_kept` and `w`.
//! - **The controls**, each a term left out, one row or more missing by
//!   over ten times that bar: eq. qd3's eigenvalue terms
//!   (`cubic_term_eigen.npy`), and at equal weights ζ's third share
//!   (`cubic_zeta_third.npy`) and ζ^A's term (`cubic_zeta_hessian.npy`).
//!   Under PC at the unequal weights the eigenvalue terms are 4.2e-5 and
//!   8.9e-4 along the rows, under ten of the reference's own bars, so the
//!   total cannot show them and the control is their own check alone.
//!   Along each row the eigenvalue terms are the harness's within its pair
//!   bound and the allowance past the reference's bar, and one row or more
//!   without them misses that by over ten times.
//! - **Without W‴** at `nevpt2_dw_cubic_device`'s dynamic point, whose case
//!   runs these checks: the total less the harness's W‴ term along the row
//!   that sees it misses by over ten times that bar.
//! - **`df_cubic`'s k = 3 at the QD Lagrangian's relaxed density**
//!   (`cubic_e3.npy`), at fixed weights, along the same rows against
//!   `<point>_skeleton_relaxed_sc` within twice its ladder's bar.
//! - `cubic.npy` symmetric bitwise. Under SC at the unequal weights and
//!   under PC at the equal ones its sum over the atoms is under 1e-7
//!   hartree/bohr³; at the other two it is printed
//!   (`docs/measured/nevpt2_cubic.md`, "The SC-QD cubic at equal weights,
//!   by step", "The PC-QD cubic, by step"). No total is committed: the bar
//!   SC's rounding bound gives is wider than the directional check's (there,
//!   "The SC-QD cubic at unequal weights, by step"), and PC's ε / kept is
//!   past 1e-9 of the largest element.
//! - **PC's refusals in a cubic's run**, on the Hessian's fixtures at
//!   `pc_floor = 0`: a ket kept under 1e-10 and the blocks a lift within a
//!   millibohr refuses, each naming the state, and no `cubic.json`.
//! - `cubic.json`: under PC `pc_floor`, and each ket's kept over 1e-10 and
//!   lift step over 1e-3 bohr (`ket_kept`, `ket_lift_step`), the refusals'
//!   margins; the state, ρ = diag W, the fifteen terms, the response
//!   residual under `[casscf] response_tolerance`, the asymmetry under
//!   `residual_estimate`, and max |Θ^A| or max |ζ^A| by the pairs' kind.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own host checks, outside any step's body"
)]

use std::path::Path;

use fb_core::primitives::max_abs;
use fb_core::testing::max_abs_diff;
use fb_core_gpu::budget::Backing;
use fb_steps::Config;

use crate::common;
use crate::examples::ran;
use crate::nevpt2_cubic_device::{along_cube, array, point};
use crate::nevpt2_hessian_device::{key, reference, rows};

/// `<point>_total`'s columns: eq. qd3's terms and their pair bound,
/// aᵀ R(v) b and its bar.
const EIGENVALUE: (usize, usize) = (6, 7);
const REFERENCE: (usize, usize) = (8, 9);
/// `<point>_skeleton`'s first row with v, of its five values, then
/// their five bars.
const SKELETON: (usize, usize) = (3, 5);
/// The run's terms, `cubic.json`'s keys.
pub(crate) const TERMS: [&str; 15] = [
    "e3",
    "skeleton",
    "e_rho_2",
    "e_rho_1",
    "e_rho_0",
    "z_terms",
    "koo_rows",
    "multiplier_z",
    "zeta_hessian",
    "zeta_third",
    "skeleton_second",
    "rotation",
    "product",
    "multiplier_zc",
    "term_eigen",
];

/// The JSON file `file`.
pub(crate) fn json(file: &Path) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap()
}

/// `v`'s numbers.
pub(crate) fn vector(v: &serde_json::Value) -> Vec<f64> {
    serde_json::from_value(v.clone()).expect("numbers")
}

/// A point: its example, its fixtures' prefix, the terms whose absence
/// is a control, the multiplier responses' key `cubic.json` holds and the
/// one it does not, whether round-off lets its sum over the atoms be held
/// to 1e-7, its terms, and whether its weights are dynamic.
pub(crate) struct Case {
    pub(crate) example: &'static str,
    pub(crate) contraction: &'static str,
    pub(crate) at: &'static str,
    pub(crate) controls: &'static [&'static str],
    pub(crate) response: [&'static str; 2],
    pub(crate) translates: bool,
    pub(crate) names: &'static [&'static str; 15],
    pub(crate) dynamic: bool,
}

/// Slow (`docs/testing.md`, "Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_cubic_example_is_its_directional_total() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _ = check(&Case {
        example: "qd_nevpt2_cubic",
        contraction: "sc",
        at: "qd_unequal",
        controls: &["term_eigen"],
        response: ["max_theta_response", "max_zeta_response"],
        translates: true,
        names: &TERMS,
        dynamic: false,
    });
}

/// Slow (`docs/testing.md`, "Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_equal_weight_qd_cubic_example_is_its_directional_total() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _ = check(&Case {
        example: "qd_nevpt2_equal_cubic",
        contraction: "sc",
        at: "qd_equal",
        controls: &["term_eigen", "zeta_third", "zeta_hessian"],
        response: ["max_zeta_response", "max_theta_response"],
        // The sum over the atoms measures 5.5e-7 here, over the 1e-7 it is
        // held to at the unequal weights: round-off of the seven-point
        // stencil in the state's own diagonal block, W(2, 2), at the step
        // that leaves the least of it.
        translates: false,
        names: &TERMS,
        dynamic: false,
    });
}

/// Slow (`docs/testing.md`, "Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_pc_qd_cubic_example_is_its_directional_total() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _ = check(&Case {
        example: "qd_nevpt2_pc_cubic",
        contraction: "pc",
        at: "qd_unequal",
        controls: &[],
        response: ["max_theta_response", "max_zeta_response"],
        // The sum over the atoms measured 1.8e-7 here at a step of a 64th of
        // the ratio (`docs/measured/nevpt2_cubic.md`, "The PC-QD cubic, by
        // step"), over the 1e-7 the SC twin is held to.
        translates: false,
        names: &TERMS,
        dynamic: false,
    });
}

/// Slow (`docs/testing.md`, "Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_equal_weight_pc_qd_cubic_example_is_its_directional_total() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _ = check(&Case {
        example: "qd_nevpt2_pc_equal_cubic",
        contraction: "pc",
        at: "qd_equal",
        controls: &["term_eigen", "zeta_third", "zeta_hessian"],
        response: ["max_zeta_response", "max_theta_response"],
        translates: true,
        names: &TERMS,
        dynamic: false,
    });
}

/// PC's allowance of the run `record`'s total, whose largest element is
/// `largest`: ε over the least kept, and the Hessian's
/// η max_N |R_NP| Σ_M |R_MP| / kept_N at η = 1e-15 (`docs/nevpt2_hessian.md`,
/// "The bars"), Σ_M |W_NM| that numerator; 0 under SC.
fn kept_span(record: &serde_json::Value, largest: f64) -> f64 {
    let Some(kets) = record["ket_kept"].as_array() else {
        return 0.0;
    };
    let w = vector(&record["w"]);
    let n = kets.len();
    // Sijrs, with no metric, reads 0.
    let kept: Vec<f64> = (kets.iter())
        .map(|k| {
            (vector(k).into_iter())
                .filter(|k| *k > 0.0)
                .fold(1.0, f64::min)
        })
        .collect();
    let least = kept.iter().fold(1.0_f64, |l, k| l.min(*k));
    let turned = (w.chunks(n).zip(&kept))
        .map(|(row, k)| 1e-15 * row.iter().map(|v| v.abs()).sum::<f64>() / k)
        .fold(0.0_f64, f64::max);
    println!(
        "the kept span: least kept {least:.3e}, ε / kept {:.3e}, η's term {turned:.3e}, of the \
         largest element {largest:.3e}",
        f64::EPSILON / least
    );
    (f64::EPSILON / least + turned) * largest
}

/// The module's checks at `case`; its record.
pub(crate) fn check(case: &Case) -> serde_json::Value {
    let dir = ran(
        &format!("example_{}", case.example),
        &format!("{}.toml", case.example),
    );
    let cube = |name: &str| {
        let a = fb_io::npy::read_npy(&dir.join(format!("{name}.npy"))).unwrap();
        assert_eq!(a.shape, [12, 12, 12], "{name}");
        a.data
    };
    let total = cube("cubic");
    let terms = case.names.map(|name| cube(&format!("cubic_{name}")));
    let record = json(&dir.join("cubic.json"));
    println!("cubic.json: {record}");
    let mut past = directions(case, &record, &total, &terms);
    past.extend(the_record(case, &record, &total, &terms));
    assert!(past.is_empty(), "{past:#?}");
    record
}

/// The checks along the harness's rows (the module's first three), each
/// past its bar named.
fn directions(
    case: &Case,
    record: &serde_json::Value,
    total: &[f64],
    terms: &[Vec<f64>],
) -> Vec<String> {
    let of = |name: &str| {
        let at = case.names.iter().position(|t| *t == name).expect("a term");
        &terms[at][..]
    };
    let (e3, eigen) = (of("e3"), of("term_eigen"));
    let at = case.at;
    let set = json(&point(&format!("{at}_total.json")));
    let tag = case.contraction;
    let own = &set["record"][tag];
    assert_eq!(own["state"], 2, "the harness's state");
    // `s` where the record splits it from PC's terms, `extra` under SC.
    let s =
        (own["s"].as_f64()).or(own["extra"].as_f64()).unwrap() + kept_span(record, max_abs(total));
    let dirs: Vec<Vec<f64>> = (own["directions"].as_array().unwrap().iter())
        .map(vector)
        .collect();
    let v = vector(&own["v"]);
    let (shape, rows) = array(&format!("{at}_total_{tag}.npy"));
    // At dynamic weights the harness's relaxed row holds W″ and W‴ too and is
    // no k = 3 for `df_cubic`'s ("Dynamic weights").
    let relaxed = (!case.dynamic).then(|| array(&format!("{at}_skeleton_relaxed_{tag}.npy")).1);
    let mut past = Vec::new();
    let mut check = |what: &str, value: f64, want: f64, bar: f64| {
        let miss = (value - want).abs();
        println!(
            "{what}: {value:+.10e} against {want:+.10e}, miss {miss:.3e}, {:.3} of the bar \
             {bar:.3e}",
            miss / bar
        );
        if miss > bar {
            past.push(format!("{what}: off {miss:e}, past {bar:e}"));
        }
        miss / bar
    };
    let mut without = vec![0.0_f64; case.controls.len()];
    let mut blind = 0.0_f64;
    let mut without_third = 0.0_f64;
    let pairs = set["record"]["layout"]["pairs"].as_array().unwrap();
    for (row, (pair, line)) in pairs.iter().zip(rows.chunks(shape[1])).enumerate() {
        let dir = |i: usize| &dirs[pair[i].as_u64().unwrap() as usize][..];
        let d = (dir(0), dir(1), &v[..]);
        let (want, bar) = (line[REFERENCE.0], 2.0 * line[REFERENCE.1] + s);
        let value = along_cube(total, d);
        check(&format!("row {row}: the total"), value, want, bar);
        for (worst, name) in without.iter_mut().zip(case.controls) {
            let term = along_cube(of(name), d);
            let bars = (value - term - want).abs() / bar;
            println!("row {row}: {name} {term:+.6e}, without it off {bars:.1} bars");
            *worst = worst.max(bars);
        }
        let eigen = along_cube(eigen, d);
        let (term, bound) = (line[EIGENVALUE.0], line[EIGENVALUE.1]);
        check(&format!("row {row}: term_eigen"), eigen, term, bound + s);
        let bars = 2.0 * line[REFERENCE.1] + s;
        println!(
            "row {row}: term_eigen is {:.2} of the total's bar",
            eigen.abs() / bars
        );
        blind = blind.max(term.abs() / (bound + s));
        if let Some(relaxed) = &relaxed {
            let (k3, k3_bar) = (
                relaxed[SKELETON.0 + row],
                relaxed[SKELETON.0 + SKELETON.1 + row],
            );
            let bar = 2.0 * k3_bar;
            check(&format!("row {row}: e3"), along_cube(e3, d), k3, bar);
        }
        if let Some(third) = own["rows"][row]["weight_third"].as_f64() {
            let bars = (value - third - want).abs() / bar;
            println!("row {row}: W‴'s term {third:+.6e}, without it off {bars:.1} bars");
            without_third = without_third.max(bars);
        }
    }
    println!("without term_eigen its own check misses by {blind:.1} bars");
    if blind <= 10.0 {
        past.push(format!("without term_eigen: {blind} of its own bars"));
    }
    for (name, bars) in case.controls.iter().zip(without) {
        println!("without {name} the total misses by {bars:.1} bars");
        if bars <= 10.0 {
            past.push(format!("without {name}: {bars} bars"));
        }
    }
    if case.dynamic && without_third <= 10.0 {
        past.push(format!("without W‴: {without_third} bars"));
    }
    past
}

/// `cubic.json`'s checks and the total's own (the module's last two), each
/// that fails named.
fn the_record(
    case: &Case,
    record: &serde_json::Value,
    total: &[f64],
    terms: &[Vec<f64>],
) -> Vec<String> {
    let mut past = Vec::new();
    let mut holds = |what: &str, held: bool| {
        if !held {
            past.push(what.to_owned());
        }
    };
    let at = |a: usize, b: usize, c: usize| total[(a * 12 + b) * 12 + c];
    let symmetric = (0..1728)
        .map(|i| (i / 144, (i / 12) % 12, i % 12))
        .all(|(a, b, c)| {
            [at(a, c, b), at(b, a, c), at(c, a, b)]
                .iter()
                .all(|w| w.to_bits() == at(a, b, c).to_bits())
        });
    holds("symmetric bitwise", symmetric);
    let sum_rule = (0..432)
        .map(|i| (i / 144, (i / 12) % 12, i % 12))
        .map(|(k, b, c)| (0..4).map(|atom| at(3 * atom + k, b, c)).sum::<f64>().abs())
        .fold(0.0_f64, f64::max);
    println!("the sum over the atoms {sum_rule:e}");
    holds(
        "the sum over the atoms",
        !case.translates || sum_rule <= 1e-7,
    );
    let number = |key: &str| record[key].as_f64().unwrap_or(f64::NAN);
    holds("state", record["state"] == 2 && record["root"] == 2);
    let tag = case.contraction;
    holds("contraction", record["contraction"] == tag);
    if tag == "pc" {
        holds("the floor", record["pc_floor"] == 1e-10);
        let kets = |key: &str| record[key].as_array().cloned().unwrap_or_default();
        let (kept, lifts) = (kets("ket_kept"), kets("ket_lift_step"));
        holds("a kept a ket", kept.len() == 3 && lifts.len() == 3);
        let least = (kept.iter().flat_map(vector))
            .filter(|k| *k > 0.0)
            .fold(1.0, f64::min);
        let step = (lifts.iter().flat_map(|k| k.as_array().unwrap().clone()))
            .filter_map(|t| t.as_f64())
            .fold(f64::INFINITY, f64::min);
        println!("the refusals' margins: kept {least:e} over 1e-10, t* {step:e} over 1e-3 bohr");
        holds("every ket kept over 1e-10", least > 1e-10);
        holds("every lift past a millibohr", step > 1e-3);
    }
    let (w, rho) = (vector(&record["w"]), vector(&record["rho"]));
    holds("rho = diag W", (0..3).all(|r| w[4 * r] == rho[r]));
    holds("tr W = 1", (rho.iter().sum::<f64>() - 1.0).abs() <= 1e-12);
    let residual = number("response_residual");
    holds("the residual", residual > 0.0 && residual <= 1e-10);
    let asymmetry = number("asymmetry");
    holds("the asymmetry", asymmetry <= number("residual_estimate"));
    let [held, absent] = case.response;
    let rates = [number("phi"), number("chi"), number(held)];
    holds("the rates", rates.iter().all(|r| *r > 0.0));
    holds("the other pairs' response", record.get(absent).is_none());
    let norms = case
        .names
        .iter()
        .all(|t| record["terms"][t]["norm"].is_number());
    holds("the terms' norms", norms);
    let summed: Vec<f64> = (0..1728)
        .map(|i| terms.iter().map(|t| t[i]).sum())
        .collect();
    // The symmetrization moves an element by under the asymmetry.
    let off = max_abs_diff(&summed, total);
    holds("the terms' sum", off <= asymmetry + 1e-12 * max_abs(total));
    past
}

/// The text of `config`'s refusal, `Numerical`, into `output`: no cubic
/// step ran, and nothing of the cubic's is written.
pub(crate) fn refused(mut config: Config, output: &str) -> String {
    let start = std::time::Instant::now();
    let dir = common::fresh_output(output);
    config.output = Some(dir.clone());
    let Err(error) = fb_steps::run(config, Backing::Real) else {
        panic!("{output}: the PC-QD cubic is refused");
    };
    let seconds = start.elapsed().as_secs_f64();
    println!("{output}: refused in {seconds:.1} s: {error}");
    assert_eq!(
        error.kind,
        fb_core::error_handling::ErrorKind::Numerical,
        "{error}"
    );
    // The step is in the context, past the message.
    let message = error.to_string();
    assert!(message.contains("nevpt2_hessian_response"), "{message}");
    for file in ["cubic.npy", "cubic.json"] {
        assert!(!dir.join(file).exists(), "{file} beside a refusal");
    }
    message
}

/// The kept refusal at a QD state: `h2co_c2v_sto3g` over two roots, whose
/// ket's Sr keeps under 1e-10 at `pc_floor = 0`, refused by the Hessian's
/// product before its walk and every cubic step, naming the state.
/// Slow:
/// `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`
/// is its fast representative, the product whose walks refuse it.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_pc_qd_ket_kept_under_1e_10_is_refused_in_a_cubics_run() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_kept_refusal("", "qd_nevpt2_cubic_pc_kept");
}

/// The kept refusal's check at `[casscf]`'s two roots and its lines
/// `average` past them, its run into `output`.
// FULL CHAIN: the Hessian's refusal fixture at two roots, a CASSCF no run
// directory holds.
pub(crate) fn the_kept_refusal(average: &str, output: &str) {
    let _card = common::hold_the_card();
    let dir = common::data("nevpt2_hessian");
    let text = std::fs::read_to_string(dir.join("h2co_c2v_sto3g.toml")).unwrap();
    let text = (text.replace(
        "conv_tol_grad = 1e-10\n",
        &format!("conv_tol_grad = 1e-10\nnroots = 2\n{average}"),
    ))
    .replace(
        "contraction = \"pc\"",
        "contraction = \"pc\"\nquasi_degenerate = true",
    );
    let text = format!("{text}[hessian]\npc_floor = 0\n[cubic]\n");
    let m = refused(Config::parse(&text, &dir).unwrap(), output);
    assert!(m.contains("it keeps ") && m.contains(" of state "), "{m}");
    assert!(m.contains("a pc_floor of 1e-10 or more cuts it"), "{m}");
}

/// The Schur-lift refusal at a QD state: `h2nb_sto3g_sa2` in its golden's
/// symmetry-adapted coordinates, states 0 and 1 each refused naming the
/// three blocks of (B2 1, B2 2), a diagonal one among them, as the Hessian
/// alone refuses them, the ket among each: no partner is taken.
/// Slow:
/// `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_lifted_pc_qd_blocks_of_h2nb_are_refused_in_a_cubics_run() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let name = "h2nb_sto3g_sa2";
    let golden = reference(name);
    let at = |label: &str| {
        (golden["coordinates"]["labels"].as_array().unwrap().iter())
            .position(|l| l == label)
            .expect("the golden's label")
    };
    let mut lifted = [at("B2 1"), at("B2 2")];
    lifted.sort_unstable();
    let [i, j] = lifted;
    let q = rows(&golden["coordinates"]["vectors"]);
    let text = std::fs::read_to_string(common::data("nevpt2_hessian").join(format!("{name}.toml")))
        .unwrap();
    for state in 0..2 {
        let text = format!(
            "{text}contraction = \"pc\"\n[hessian]\nroot = {state}\npc_floor = 0\n{}[cubic]\n\
             root = {state}\n",
            key(&q)
        );
        let config = common::loaded(name, common::from_casscf(&text));
        let m = refused(config, &format!("qd_nevpt2_cubic_pc_lift_state{state}"));
        for (a, b) in [(i, i), (i, j), (j, j)] {
            let block = [format!("({a}, {b})"), format!("({b}, {a})")];
            assert!(block.iter().any(|b| m.contains(b)), "({a}, {b}): {m}");
        }
        assert_eq!(m.matches("with t* ").count(), 3, "a block a pair: {m}");
        assert!(m.contains("ket 1's"), "the state: {m}");
    }
}
