//! The QD-NEVPT2 derivative coupling on GPU 0 (tier 4,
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
//! `fb-steps`' `qd_nevpt2_nac_device.rs` keeps the ring's SC chain run.
//!
//! - **`h8_ring_sto3g_sa3`** (from `h8_ring_sto3g`), the one case both
//!   oracles carry: PC, every piece of every pair; and SC's **`pieces =
//!   false`**, every pair's one pass over the summed functional (h_PQ's
//!   multipliers with d^CAS's and d^PT2's added at E_Q − E_P,
//!   `fb_mcscf::nevpt2::nac::sum_pieces`) against the three passes' total
//!   at 1e-8: the one pass sums the functionals the three take apart, so
//!   they differ by the arithmetic's rounding through the pass.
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
//! **At dynamic weights** (`docs/nevpt2_gradient.md`, "The coupling", its
//! dynamically weighted paragraph): `h2co_skew_ccpvdz_sa3_dw`
//! (`dw_qd_nevpt2/dw_qd_nevpt2.json`, the skew H₂CO SA3, CAS(4,3), from
//! `h2co_skew_ccpvdz`, the reference's geometry) at β = 3 and β = 10,
//! every pair P < Q, SC and PC, over the harness's dynamic arm (the
//! roots' G and Z-vectors, h_PQ's `qd_lagrangian_dynamic`, each piece
//! moved by its own u through `dynamic_response::Tenants::correct`): the
//! CASSCF's roots and weights the reference's at 1e-7; d · h_PQ and
//! d · (d^NEV + d^CAS) against its five-point values within max(1e-6,
//! twice the error estimate) (each energy and overlap converged to about
//! 1e-10 over h = 2.5e-4, the estimates at most 5.7e-7), at the sign
//! s_P s_Q read off d^NEV + d^CAS, the larger; the three mixes, h_PQ's
//! ρ^PQ + q + u and d^CAS's and d^PT2's u, each summing to 0 at 1e-12;
//! `pieces = false` the pieces' total at 1e-8, as above. No brute-force
//! d^PT2: the case's determinant space admits none. **The β → 0 limit**:
//! β = 0 is refused at setup, so it is taken at β = 1e-6, where the
//! weights are equal and W′ zero to about 1e-12: SC, every pair, every
//! piece and the total within 1e-8 of the fixed-weight couplings' at equal
//! weights, each run converging its own CASSCF, up to one sign a pair.
//!
//! **Open shells** (`docs/nevpt2_gradient.md`, "Open shells"): the
//! `qd` case (`nevpt2_gradient_open_shell/nevpt2_gradient_open_shell.json`,
//! the skew water cation's SA3, a doublet, CAS(5,4) at N_α = 3, N_β = 2,
//! STO-3G / cc-pVDZ-JKFIT) from `scf.json`'s `water_cation_skew_sto3g`,
//! every pair P < Q, SC and PC: the CASSCF's roots the reference's at 1e-7
//! hartree; d · h_PQ and d · (d^NEV + d^CAS) its five-point values within
//! max(1e-6, twice the error estimate) (at most 7.4e-7), at the sign read
//! off d^NEV + d^CAS; and (Q, P) in the same run, d^NEV, d^CAS, d^PT2 and
//! the total each the negative of (P, Q)'s within 1e-10 of the pair's
//! coupling's norm (h_PQ itself is symmetric; the two share the phases,
//! so no sign is read). The pairs (0, 1) and (0, 2) join Cs irreps A′ and
//! A″, their directional values zero to the reference's noise, so their
//! comparison holds that zero. No brute-force d^PT2: the reference carries
//! none, so d^PT2 is held by its antisymmetry alone.
//!
//! Slow (`docs/testing.md`, "Slow cases"): β = 3, β = 10, the β → 0 limit
//! and the doublet, at SC beside PC and at PC alone, each return at once
//! under `FREE_BREAKFAST_FAST_TESTS`.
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
/// `pieces = false` against the pieces' total, and the β → 0 limit
/// against the fixed weights.
const SUM_BAR: f64 = 1e-8;
/// A dynamically weighted coupling's mix's sum.
const MIX_BAR: f64 = 1e-12;
/// d_QP + d_PQ, of the pair's coupling's norm.
const ANTISYMMETRY_BAR: f64 = 1e-10;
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
/// orbitals `active` where given, at `contraction`: [`checked`] at
/// `flags`, at the reference's weights against its roots.
fn run(
    (case, row): (&str, &str),
    some: &serde_json::Value,
    contraction: &str,
    (active, flags): (Option<&[usize]>, (bool, bool)),
) -> Vec<Coupling> {
    let size = |key: &str| some[key].as_u64().expect("a size") as usize;
    let mut system = System::scf(row, (size("ncas"), size("nelecas")));
    if let Some(active) = active {
        system = system.active(active);
    }
    let weights = doubles(&some["weights"]);
    let want = match &some["reference"]["casscf_energies"] {
        serde_json::Value::Null => doubles(&some["reference"]["casci_energies"]),
        energies => doubles(energies),
    };
    let ask = qd_ask(system, (weights.len(), weights, None), contraction);
    checked(&format!("{case} {contraction}"), ask, &want, flags)
}

/// The QD coupling's ask over `system`'s state average of `roots` roots
/// at `weights` (or at `beta`'s dynamic weights), at `contraction`.
fn qd_ask(
    system: System,
    (roots, weights, beta): (usize, Vec<f64>, Option<f64>),
    contraction: &str,
) -> Ask {
    Ask {
        system,
        reference: Reference::Casscf {
            roots,
            weights,
            beta,
        },
        variants: vec![Variant {
            pc: contraction == "pc",
            frozen: 0,
        }],
        qd: true,
    }
}

/// `ask`'s couplings ([`gradient::couplings_with`] at `flags`), `label`
/// naming them: the CASSCF's roots against `want` at [`ENERGY_BAR`], each
/// solve's residual at its tolerance.
fn checked(label: &str, ask: Ask, want: &[f64], flags: (bool, bool)) -> Vec<Coupling> {
    let started = std::time::Instant::now();
    let got = gradient::couplings_with(ask, flags);
    println!("{label}: ran in {:.1} s", started.elapsed().as_secs_f64());
    println!(
        "{label}: the CASSCF's roots {:?} against {want:?}",
        got[0].roots
    );
    for (g, w) in got[0].roots.iter().zip(want) {
        assert!(
            (g - w).abs() <= ENERGY_BAR,
            "{label}: a CASSCF root at {g}, not {w}"
        );
    }
    for k in &got {
        println!(
            "{label} <{}|d{}>: residuals {:?} at {:?}",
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
                "{label}: {solve}'s residual {r:e} at {t:e}"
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
    let got = run(case, some, contraction, (active, (false, false)));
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
    let got = run(RING, &brute, "sc", (None, (false, false)));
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

/// The largest |a − b| over two arrays.
fn largest_miss(a: &[f64], b: &[f64]) -> f64 {
    (a.iter().zip(b)).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// The pair `k`'s summed pass (`[nac] pieces = false`) against its
/// pieces' total at [`SUM_BAR`], `label` naming it.
fn summed_is_the_total(label: &str, k: &Coupling) {
    let summed = k.summed.as_ref().expect("the summed pass");
    let off = largest_miss(summed, &k.total);
    let largest = k.total.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    println!("{label}: pieces = false off by {off:.2e} of {largest:.3e}");
    assert!(off <= SUM_BAR, "{label}: pieces = false off by {off:e}");
}

/// The ring, SC: every pair's `[nac] pieces = false` total, one pass over
/// the summed functional (`fb_mcscf::nevpt2::nac::sum_pieces`), the three
/// passes' at 1e-8 (the module's "pieces = false").
///
/// Slow: `h8_ring_pc_coupling_is_the_brute_force_and_the_differences` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h8_ring_sc_pieces_false_is_the_pieces_total() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let zeroth = reference(RING.0, "coupling").expect("the ring's differences");
    let label = format!("{} sc", RING.0);
    for k in run(RING, &zeroth, "sc", (None, (true, false))) {
        summed_is_the_total(&format!("{label} <{}|d{}>", k.states.0, k.states.1), &k);
    }
}

/// The dynamically weighted reference, `dw_qd_nevpt2/dw_qd_nevpt2.json`
/// (the data README's row), and its case at `beta`.
fn dw_case(beta: f64) -> (serde_json::Value, serde_json::Value) {
    let json = nevpt2_reference::json("dw_qd_nevpt2/dw_qd_nevpt2.json");
    let case = (json["cases"].as_array().unwrap().iter())
        .find(|c| c["beta"].as_f64() == Some(beta))
        .cloned()
        .expect("the reference's case at beta");
    (json, case)
}

/// The skew H₂CO's SA3 of `json` from `scf.json`'s `h2co_skew_ccpvdz`
/// (the reference's geometry), and its roots.
fn h2co(json: &serde_json::Value) -> (System, usize) {
    let size = |key: &str| json[key].as_u64().expect("a size") as usize;
    let system = System::scf("h2co_skew_ccpvdz", (size("ncas"), size("nelecas")));
    (system, size("nroots"))
}

/// A differenced reference's directional value of `family` for bra `p`
/// and ket `q` at `contraction`, and its error estimate.
fn differenced(
    case: &serde_json::Value,
    (contraction, family): (&str, &str),
    (p, q): (usize, usize),
) -> (f64, f64) {
    let at = (case[contraction][family].as_array().unwrap().iter())
        .find(|e| e["bra"].as_u64() == Some(p as u64) && e["ket"].as_u64() == Some(q as u64))
        .expect("the pair's value");
    (
        at["directional"].as_f64().unwrap(),
        at["error_estimate"].as_f64().unwrap(),
    )
}

/// The pair `k`'s h_PQ and d^NEV + d^CAS along `direction` against a
/// differenced reference's `case` at `contraction`, at the sign s_P s_Q
/// read off d^NEV + d^CAS, the larger; the sign back.
fn against_the_directional(
    label: &str,
    (case, contraction): (&serde_json::Value, &str),
    direction: &[f64],
    k: &Coupling,
) -> f64 {
    let [h, cas, _] = &k.pieces;
    let zeroth = along(direction, cas) + along(direction, h) / k.ediff;
    let (want, error) = differenced(case, (contraction, "overlap_coupling"), k.states);
    let sign = (zeroth * want).signum();
    println!("{label}: s_P s_Q = {sign}");
    within(
        &format!("{label} d^NEV + d^CAS"),
        sign * zeroth,
        want,
        error,
    );
    let (want, error) = differenced(case, (contraction, "heff_coupling"), k.states);
    within(
        &format!("{label} h_PQ"),
        sign * along(direction, h),
        want,
        error,
    );
    sign
}

/// Every pair of the dynamically weighted case at `beta`, SC then PC (the module's "At
/// dynamic weights"): the CASSCF's roots and weights, d · h_PQ and
/// d · (d^NEV + d^CAS), the three mixes summing to 0 at 1e-12 and
/// `pieces = false`'s total at 1e-8.
fn dw_pairs_reach_the_differences(beta: f64) {
    let (json, case) = dw_case(beta);
    let direction = doubles(&json["direction"]);
    let want = doubles(&case["casscf_energies"]);
    let want_weights = doubles(&case["weights"]);
    for contraction in ["sc", "pc"] {
        let label = format!("β = {beta} {contraction}");
        let (system, roots) = h2co(&json);
        let ask = qd_ask(system, (roots, Vec::new(), Some(beta)), contraction);
        let got = checked(&label, ask, &want, (true, false));
        println!(
            "{label}: the weights {:?} against {want_weights:?}",
            got[0].weights
        );
        for (g, w) in got[0].weights.iter().zip(&want_weights) {
            assert!(
                (g - w).abs() <= ENERGY_BAR,
                "{label}: a weight {g}, not {w}"
            );
        }
        for k in got {
            let label = format!("{label} <{}|d{}>", k.states.0, k.states.1);
            against_the_directional(&label, (&case, contraction), &direction, &k);
            for mix in &k.mixes {
                let sum: f64 = mix.iter().sum();
                println!("{label}: a mix {mix:?}");
                assert!(
                    sum.abs() <= MIX_BAR,
                    "{label}: a mix {mix:?} sums to {sum:e}"
                );
            }
            summed_is_the_total(&label, &k);
        }
    }
}

/// The skew formaldehyde SA3 at β = 3: every pair, SC and PC.
///
/// Slow: `fb-steps`' `qd_nevpt2_dw_nac_example` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn dynamically_weighted_pairs_at_beta_3_are_the_differences() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    dw_pairs_reach_the_differences(3.0);
}

/// The same at β = 10. Slow: β = 3's is the gate's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn dynamically_weighted_pairs_at_beta_10_are_the_differences() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    dw_pairs_reach_the_differences(10.0);
}

/// The β → 0 limit (the module's "At dynamic weights"): at β = 1e-6, SC,
/// every pair's pieces and total the fixed-weight couplings' at equal
/// weights within 1e-8, up to one sign a pair, each run converging its own
/// CASSCF. Slow: β = 3's dynamic arm and the ring's fixed weights are the
/// gate's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_beta_to_zero_every_piece_is_the_fixed_weight_couplings() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let (json, case) = dw_case(3.0);
    let want = doubles(&case["casscf_energies"]);
    let roots = json["nroots"].as_u64().expect("a size") as usize;
    let equal = vec![1.0 / roots as f64; roots];
    let [fixed, small] = [(equal, None), (Vec::new(), Some(1e-6))].map(|at| {
        let label = format!("SC at β = {:?}", at.1);
        let (system, roots) = h2co(&json);
        let ask = qd_ask(system, (roots, at.0, at.1), "sc");
        // The roots are β's own, not the reference's at β = 3: no bar on them.
        let got = checked(&label, ask, &[], (false, false));
        println!(
            "{label}: the CASSCF's roots {:?}, β = 3's {want:?}",
            got[0].roots
        );
        got
    });
    for (f, s) in fixed.iter().zip(&small) {
        assert_eq!(f.states, s.states, "the same pairs");
        let label = format!("SC <{}|d{}>", f.states.0, f.states.1);
        let sign = along(&s.total, &f.total).signum();
        let named = ["h_PQ", "d^CAS", "d^PT2"]
            .into_iter()
            .zip(f.pieces.iter().zip(&s.pieces));
        for (name, (want, got)) in named.chain([("total", (&f.total, &s.total))]) {
            let off = (got.iter().zip(want)).fold(0.0_f64, |m, (g, w)| m.max((sign * g - w).abs()));
            println!("{label} {name}: β = 1e-6 off the fixed weights' by {off:.2e}");
            assert!(off <= SUM_BAR, "{label} {name}: off by {off:e}");
        }
    }
}

/// The open-shell doublet, the skew water cation's SA3 CAS(5,4) at
/// N_α = 3, N_β = 2 from `scf.json`'s `water_cation_skew_sto3g`, SC then
/// PC (the module's "Open shells"): every pair P < Q against the
/// reference's differences, and (Q, P) its negative, every piece. Slow:
/// [`h8_ring_pc_coupling_is_the_brute_force_and_the_differences`] is the
/// gate's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn doublet_sa3_pairs_are_the_differences_and_antisymmetric() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    doublet_pairs(&["sc", "pc"]);
}

/// The same doublet's pairs at PC alone.
///
/// Slow (`docs/testing.md`, "Slow cases"): three solves and three passes a
/// pair; `h8_ring_pc_coupling_is_the_brute_force_and_the_differences` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn doublet_sa3_pairs_are_the_differences_and_antisymmetric_pc() {
    if fb_core::testing::fast_tests() {
        return;
    }
    doublet_pairs(&["pc"]);
}

/// The doublet's pairs at each of `contractions`, against the reference's
/// differences and antisymmetric (the module's "Open shells").
fn doublet_pairs(contractions: &[&str]) {
    let json = nevpt2_reference::json("nevpt2_gradient_open_shell/nevpt2_gradient_open_shell.json");
    let case = (json["cases"].as_array().unwrap().iter())
        .find(|c| c["variant"].as_str() == Some("qd"))
        .expect("the reference's QD case");
    let direction = doubles(&json["direction"]);
    let ncas = json["ncas"].as_u64().expect("a size") as usize;
    let nelecas = doubles(&json["nelecas"]).iter().sum::<f64>() as usize;
    let weights = doubles(&case["weights"]);
    let want = doubles(&case["casscf_energies"]);
    for &contraction in contractions {
        let label = format!("doublet {contraction}");
        let system = System::scf("water_cation_skew_sto3g", (ncas, nelecas));
        let ask = qd_ask(system, (weights.len(), weights.clone(), None), contraction);
        let got = checked(&label, ask, &want, (false, true));
        for forward in got.iter().filter(|k| k.states.0 < k.states.1) {
            let (p, q) = forward.states;
            let label = format!("{label} <{p}|d{q}>");
            against_the_directional(&label, (case, contraction), &direction, forward);
            let backward = got
                .iter()
                .find(|k| k.states == (q, p))
                .expect("the pair reversed");
            // d_QP = −d_PQ, every piece, at 1e-10 of the pair's coupling:
            // h_PQ is symmetric, so d^NEV = h_PQ / (E_Q − E_P) is not.
            let nev = |k: &Coupling| {
                k.pieces[0]
                    .iter()
                    .map(|x| x / k.ediff)
                    .collect::<Vec<f64>>()
            };
            let norm = along(&forward.total, &forward.total).sqrt();
            let pieces = [
                ("d^NEV", nev(forward), nev(backward)),
                (
                    "d^CAS",
                    forward.pieces[1].clone(),
                    backward.pieces[1].clone(),
                ),
                (
                    "d^PT2",
                    forward.pieces[2].clone(),
                    backward.pieces[2].clone(),
                ),
                ("total", forward.total.clone(), backward.total.clone()),
            ];
            for (name, there, back) in pieces {
                let off = (there.iter().zip(&back)).fold(0.0_f64, |m, (a, b)| m.max((a + b).abs()));
                println!("{label} {name}: d_QP + d_PQ off by {off:.1e} of {norm:.3e}");
                assert!(
                    off <= ANTISYMMETRY_BAR * norm,
                    "{label} {name}: off by {off:e}"
                );
            }
        }
    }
}
