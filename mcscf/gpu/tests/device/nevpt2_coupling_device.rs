//! The QD-NEVPT2 derivative coupling at fixed weights on GPU 0 (tier 4,
//! `docs/nevpt2_gradient.md`, "The coupling"), `nevpt2_reference`'s
//! [`gradient::couplings`] harness: the SA-CASSCF converged in the test
//! from `scf.json`'s rows, then every pair P < Q's three solves, three
//! derivative passes and `fb_mcscf::nevpt2::nac::coupling`, as `[nac]
//! pieces = true` sequences them, against the oracles each case of
//! `qd_nevpt2_nac/` carries (the data README's "`qd_nevpt2_nac/`"):
//! `brute_force/`'s Richardson values of the whole coupling and of d^PT2
//! alone along its three directions (and, on the ring, over all 24
//! Cartesian components), and `coupling/`'s of h_PQ and of the
//! zeroth-order coupling d^NEV + d^CAS along its three directions.
//! Converted from `fb-steps`' `qd_nevpt2_nac_device.rs` (#3754), which
//! keeps the ring's SC chain run.
//!
//! - **`h8_ring_sto3g_sa3`** (from `h8_ring_sto3g`), the one case both
//!   oracles carry: PC, every piece of every pair.
//! - **`h6_631g_sa2`** (from `h6_631g` over `[2, 3, 5]`, which reach the
//!   case's SA-CASSCF; `brute_force/` alone) and
//!   **`h2co_skew_ccpvdz_sa3_weighted`** (from `h2co_skew_ccpvdz` at
//!   0.4/0.4/0.2; `coupling/` alone): every pair's pieces, SC and PC.
//!   Slow: each returns at once under `FREE_BREAKFAST_FAST_TESTS`
//!   (`docs/testing.md`, "Slow cases").
//! - **The options** (the page's table, "The coupling"): the ring's pair
//!   (0, 1), SC, at the three non-default (`mult_ediff`, `use_etfs`):
//!   `fb_mcscf::nac::combine` over the run's numerator and CSF terms
//!   against the table over its pieces, ΔE = E_Q − E_P its H_eff gap, at
//!   1e-12, the same arithmetic in another order; at (true, false) also ΔE
//!   times `brute_force/`'s whole coupling within |ΔE| times its bar. Slow.
//!
//! **The bars, by analysis, one run** (`docs/nevpt2_gradient.md`, "The
//! bars", its row of the coupling's pieces):
//! - **Every compared value within max(1e-6, twice the reference's error
//!   bar)**: the oracle is a difference of energies or overlaps each
//!   converged to about 1e-10; its Richardson error is the reference's own
//!   bar (the ring's widest, 7.2e-6, is `d_nev`'s on pair (1, 2), which
//!   this test does not compare alone; the weighted H₂CO's PC `zeroth`,
//!   3.9e-6, is the widest compared).
//! - **Up to the sign s_P s_Q** (the README's "The phase rule"): d_PQ and
//!   h_PQ change sign with the CI phases as R carries them, and nothing
//!   fixes this tree's against the reference's. The sign is read once a
//!   pair and contraction off the whole coupling's values against
//!   `brute_force/`'s, or, with none carried, off h_PQ's and
//!   d^NEV + d^CAS's against `coupling/`'s, and every piece of that pair is
//!   held at it.
//! - **Each solve's residual at or under its tolerance**: h_PQ's its
//!   gap-scaled one, d^CAS's and d^PT2's the root gap's
//!   (`fb_mcscf::nac::tolerance`), each at most `[casscf]
//!   response_tolerance`'s default.
//! - **The CASSCF's roots the reference's at 1e-7 hartree**, the goldens'
//!   own bar: the coupling the oracle differenced is the one at its
//!   reference.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test reads its references and holds its results on the plain heap; the harness allocates and waits, not a step's body"
)]

use crate::common::water::TOLERANCE;
use crate::nevpt2_reference::gradient::{self, Coupling};
use crate::nevpt2_reference::{self, Ask, Reference, System, Variant};

/// A compared value's least bar (the module's "The bars").
const BAR: f64 = 1e-6;
/// An option's total against the table over the same run's pieces.
const OPTIONS_BAR: f64 = 1e-12;
/// The CASSCF roots against the reference's, hartree.
const ENERGY_BAR: f64 = 1e-7;
/// The case both oracles carry, and its `scf.json` row.
const RING: (&str, &str) = ("h8_ring_sto3g_sa3", "h8_ring_sto3g");

/// Whether the gates' fast mode is on: `FREE_BREAKFAST_FAST_TESTS` set,
/// non-empty and not starting with `0`, as `FBF_SKIP_IF_FAST_TESTS` reads it.
fn fast_tests() -> bool {
    std::env::var("FREE_BREAKFAST_FAST_TESTS").is_ok_and(|v| !v.is_empty() && !v.starts_with('0'))
}

/// `case`'s carried reference of `qd_nevpt2_nac/<dir>/`, if it has one.
fn reference(case: &str, dir: &str) -> Option<serde_json::Value> {
    let file = format!("qd_nevpt2_nac/{dir}/{case}.json");
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(&file);
    path.exists().then(|| nevpt2_reference::json(&file))
}

/// The doubles of a JSON array, flattened.
fn doubles(value: &serde_json::Value) -> Vec<f64> {
    match value {
        serde_json::Value::Array(items) => items.iter().flat_map(doubles).collect(),
        x => Vec::from([x.as_f64().unwrap()]),
    }
}

/// ⟨x, u⟩.
fn along(x: &[f64], u: &[f64]) -> f64 {
    x.iter().zip(u).map(|(a, b)| a * b).sum()
}

/// `got` against `want` within max([`BAR`], twice `error_bar`), `label`
/// naming it.
fn within(label: &str, got: f64, want: f64, error_bar: f64) {
    let bar = BAR.max(2.0 * error_bar);
    let miss = (got - want).abs();
    println!("{label}: {got:.10} against {want:.10}, |d| {miss:.1e} (bar {bar:.1e})");
    assert!(miss <= bar, "{label}: |d| = {miss:e} past {bar:e}");
}

/// Every pair's coupling of `case` from `scf.json`'s row `row`, over the
/// orbitals `active` where given, at `contraction`: the CASSCF's roots
/// against `want` at [`ENERGY_BAR`], each solve's residual at its
/// tolerance.
fn run(
    (case, row): (&str, &str),
    some: &serde_json::Value,
    contraction: &str,
    active: Option<&[usize]>,
) -> Vec<Coupling> {
    let size = |key: &str| some[key].as_u64().expect("a size") as usize;
    let mut system = System::scf(row, (size("ncas"), size("nelecas")));
    if let Some(active) = active {
        system = system.active(active);
    }
    let weights = doubles(&some["weights"]);
    let started = std::time::Instant::now();
    let got = gradient::couplings(Ask {
        system,
        reference: Reference::Casscf {
            roots: weights.len(),
            weights,
            beta: None,
        },
        variants: vec![Variant {
            pc: contraction == "pc",
            frozen: 0,
        }],
        qd: true,
    });
    println!(
        "{case} {contraction}: ran in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    let want = match &some["reference"]["casscf_energies"] {
        serde_json::Value::Null => doubles(&some["reference"]["casci_energies"]),
        energies => doubles(energies),
    };
    println!(
        "{case}: the CASSCF's roots {:?} against {want:?}",
        got[0].roots
    );
    for (g, w) in got[0].roots.iter().zip(&want) {
        assert!(
            (g - w).abs() <= ENERGY_BAR,
            "{case}: a CASSCF root at {g}, not {w}"
        );
    }
    for k in &got {
        println!(
            "{case} {contraction} <{}|d{}>: residuals {:?} at {:?}",
            k.states.0, k.states.1, k.residuals, k.tolerances
        );
        for ((r, t), solve) in k
            .residuals
            .iter()
            .zip(&k.tolerances)
            .zip(["h_PQ", "d^CAS", "d^PT2"])
        {
            assert!(
                r <= t && *t <= TOLERANCE,
                "{case}: {solve}'s residual {r:e} at {t:e}"
            );
        }
    }
    got
}

/// One compared value: the label's term, this run's value (before the
/// sign), the Richardson value and its error bar.
type Compared = (String, f64, f64, f64);

/// Pair `at`'s values of `k` against `brute_force/`'s, `label` naming
/// them: the whole coupling and d^PT2 along each direction and, where
/// carried, over every Cartesian component.
fn against_the_brute_force(
    (label, at): (&str, usize),
    brute: &serde_json::Value,
    contraction: &str,
    k: &Coupling,
) -> Vec<Compared> {
    let mut compared = Vec::new();
    let pt2 = &k.pieces[2];
    let full = &brute["full"][contraction];
    if !full.is_null() {
        for c in 0..k.total.len() {
            for (term, of) in [("total", &k.total[..]), ("pt2", pt2)] {
                let w = &full[term][c];
                compared.push((
                    format!("{label} {term} component {c}"),
                    of[c],
                    w["richardson"][at].as_f64().unwrap(),
                    w["error_bar"][at].as_f64().unwrap(),
                ));
            }
        }
    }
    let directional = &brute["directional"][contraction];
    for (d, u) in brute["directions"].as_array().unwrap().iter().enumerate() {
        let u = doubles(u);
        for (term, of) in [("total", &k.total[..]), ("pt2", pt2)] {
            let w = &directional[term][d];
            compared.push((
                format!("{label} {term} direction {d}"),
                along(of, &u),
                w["richardson"][at].as_f64().unwrap(),
                w["error_bar"][at].as_f64().unwrap(),
            ));
        }
    }
    compared
}

/// Pair `at`'s values of `k` against `coupling/`'s, `label` naming them:
/// h_PQ and d^NEV + d^CAS along each direction.
fn against_the_differences(
    (label, at): (&str, usize),
    zeroth: &serde_json::Value,
    contraction: &str,
    k: &Coupling,
) -> Vec<Compared> {
    let (h, cas) = (&k.pieces[0], &k.pieces[1]);
    let nev_cas: Vec<f64> = (h.iter().zip(cas)).map(|(h, c)| h / k.ediff + c).collect();
    let mut compared = Vec::new();
    for (d, u) in zeroth["directions"].as_array().unwrap().iter().enumerate() {
        let u = doubles(u);
        for (family, of) in [("h", &h[..]), ("zeroth", &nev_cas[..])] {
            let w = &zeroth["directional"][format!("{contraction}_{family}")][at];
            compared.push((
                format!("{label} {family} direction {d}"),
                along(of, &u),
                w["richardson"][d].as_f64().unwrap(),
                w["error_bar"][d].as_f64().unwrap(),
            ));
        }
    }
    compared
}

/// Every pair of `case` (from `row`, over `active`) at `contraction`
/// against the oracles it carries.
fn every_pair(case: (&str, &str), contraction: &str, active: Option<&[usize]>) {
    let (brute, zeroth) = (
        reference(case.0, "brute_force"),
        reference(case.0, "coupling"),
    );
    let some = zeroth
        .as_ref()
        .or(brute.as_ref())
        .expect("a carried oracle");
    let got = run(case, some, contraction, active);
    for (at, pair) in some["pairs"].as_array().unwrap().iter().enumerate() {
        let (p, q) = (
            pair[0].as_u64().unwrap() as usize,
            pair[1].as_u64().unwrap() as usize,
        );
        let label = format!("{} {contraction} <{p}|d{q}>", case.0);
        let k = got
            .iter()
            .find(|k| k.states == (p, q))
            .expect("the pair's coupling");
        let from_brute = brute.as_ref().map_or_else(Vec::new, |b| {
            against_the_brute_force((&label, at), b, contraction, k)
        });
        let from_zeroth = zeroth.as_ref().map_or_else(Vec::new, |z| {
            against_the_differences((&label, at), z, contraction, k)
        });
        // The sign s_P s_Q, off the whole coupling's values where the
        // brute force is carried, else off h_PQ's and d^NEV + d^CAS's.
        let fit: f64 = (if from_brute.is_empty() {
            &from_zeroth
        } else {
            &from_brute
        })
        .iter()
        .filter(|(term, ..)| !term.contains(" pt2 "))
        .map(|(_, g, w, _)| g * w)
        .sum();
        let sign = fit.signum();
        println!("{label}: s_P s_Q = {sign}");
        for (term, g, w, e) in from_brute.iter().chain(&from_zeroth) {
            within(term, sign * g, *w, *e);
        }
    }
}

/// The ring, PC: every pair against both oracles.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h8_ring_pc_coupling_is_the_brute_force_and_the_differences() {
    every_pair(RING, "pc", None);
}

/// H₆ 6-31G SA-2, SC and PC: the whole coupling and d^PT2 against
/// `brute_force/` along its three directions. Slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h6_coupling_is_the_brute_force_sc_and_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for contraction in ["sc", "pc"] {
        every_pair(("h6_631g_sa2", "h6_631g"), contraction, Some(&[2, 3, 5]));
    }
}

/// Skew H₂CO cc-pVDZ SA-3 at 0.4/0.4/0.2, SC and PC: every pair's h_PQ and
/// d^NEV + d^CAS against `coupling/` along its three directions. Slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn weighted_skew_formaldehyde_coupling_is_the_differences_sc_and_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for contraction in ["sc", "pc"] {
        every_pair(
            ("h2co_skew_ccpvdz_sa3_weighted", "h2co_skew_ccpvdz"),
            contraction,
            None,
        );
    }
}

/// The ring's pair (0, 1), SC, at each non-default (`mult_ediff`,
/// `use_etfs`): the total against the page's table over the same run's
/// pieces at 1e-12; at (true, false) also ΔE times `brute_force/`'s whole
/// coupling, every Cartesian component, within |ΔE| times its bar. Slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_options_total_is_the_tables_over_the_pieces() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let brute = reference(RING.0, "brute_force").unwrap();
    let full = &brute["full"]["sc"]["total"];
    let got = run(RING, &brute, "sc", None);
    let k = got
        .iter()
        .find(|k| k.states == (0, 1))
        .expect("the pair (0, 1)");
    let [h, cas, pt2] = &k.pieces;
    let ediff = k.ediff;
    for options in [(false, true), (true, false), (true, true)] {
        let label = format!(
            "{} sc <0|d1> at (mult_ediff, use_etfs) = {options:?}",
            RING.0
        );
        let mut total = vec![f64::NAN; k.total.len()];
        fb_mcscf::nac::combine(&mut total, (&k.numerator, &k.csf), ediff, options);
        let table = |c: usize| {
            let csf = if options.1 { k.csf[c] } else { 0.0 };
            if options.0 {
                h[c] + ediff * (cas[c] + pt2[c] - csf)
            } else {
                h[c] / ediff + cas[c] + pt2[c] - csf
            }
        };
        let off = (0..total.len()).fold(0.0_f64, |m, c| m.max((total[c] - table(c)).abs()));
        println!("{label}: the table over the pieces off by {off:.1e}");
        assert!(off <= OPTIONS_BAR, "{label}: the table off by {off:e}");

        if options == (true, false) {
            let want = |c: usize, key: &str| full[c][key][0].as_f64().unwrap();
            let fit: f64 = (0..total.len())
                .map(|c| total[c] * want(c, "richardson"))
                .sum();
            let sign = fit.signum();
            for (c, got) in total.iter().enumerate() {
                let bar = ediff.abs() * BAR.max(2.0 * want(c, "error_bar"));
                let (g, w) = (sign * got, ediff * want(c, "richardson"));
                let miss = (g - w).abs();
                println!(
                    "{label} component {c}: {g:.10} against ΔE d {w:.10}, |d| {miss:.1e} (bar {bar:.1e})"
                );
                assert!(
                    miss <= bar,
                    "{label} component {c}: |d| = {miss:e} past {bar:e}"
                );
            }
        }
    }
}
