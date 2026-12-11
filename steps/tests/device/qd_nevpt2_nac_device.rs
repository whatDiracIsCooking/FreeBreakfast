//! The QD-NEVPT2 derivative coupling on a card (tier 4,
//! `docs/nevpt2_gradient.md`, "The coupling", "Steps"): `[nac] states =
//! [P, Q]` beside `[nevpt2] quasi_degenerate` from the config, SC and PC
//! at fixed weights, every pair P < Q of three of `fb-mcscf`'s carried
//! cases (the data README's "`qd_nevpt2_nac/`"), each against the oracles
//! it carries: `brute_force/`'s Richardson values of the whole coupling
//! and of d^PT2 alone along its three directions (and, on the ring, over
//! all 24 Cartesian components), and `coupling/`'s of h_PQ and of the
//! zeroth-order coupling d^NEV + d^CAS along its three directions.
//!
//! - **`h8_ring_sto3g_sa3`**, the one case both oracles carry: every piece
//!   of every pair, `pieces = false` against the pieces' total, SC's
//!   `nac.json` read back. In the push gate.
//! - **`h6_631g_sa2`** (`brute_force/` alone) and
//!   **`h2co_skew_ccpvdz_sa3_weighted`** (`coupling/` alone, 0.4/0.4/0.2):
//!   every pair's pieces, SC and PC. Slow: each returns at once under
//!   `FREE_BREAKFAST_FAST_TESTS` (`docs/testing.md`, "Slow cases").
//! - **The options** (the page's table, "The coupling"): the ring's pair
//!   (0, 1), SC, at the three non-default (`mult_ediff`, `use_etfs`),
//!   `pieces = true`: the total against the table over the same run's
//!   pieces, ΔE = E_Q − E_P its H_eff gap and csf its CSF terms, at 1e-12,
//!   the same arithmetic in another order; at (true, false) also ΔE times
//!   `brute_force/`'s whole coupling within |ΔE| times its bar. This holds
//!   the step's record, not a crate number. Slow.
//!
//! **The bars, by analysis, one run** (`docs/nevpt2_gradient.md`, "The
//! bars", its row of the coupling's pieces):
//! - **Every compared value within max(1e-6, twice the reference's error
//!   bar)**: the oracle is a difference of energies or overlaps each
//!   converged to about 1e-10; its Richardson error is the reference's own
//!   bar (the ring's widest, 7.2e-6, is `d_nev`'s on pair (1, 2), which
//!   this test does not compare alone; `zeroth`'s, 5.2e-7 on SC, is; the
//!   weighted H₂CO's PC `zeroth`, 3.9e-6, is the widest compared).
//! - **Up to the sign s_P s_Q** (the README's "The phase rule"): d_PQ and
//!   h_PQ change sign with the CI phases as R carries them, and nothing
//!   fixes this tree's against the reference's. The sign is read once a
//!   pair and contraction off the whole coupling's values against
//!   `brute_force/`'s, or, with none carried, off h_PQ's and
//!   d^NEV + d^CAS's against `coupling/`'s, and every piece of that pair is
//!   held at it.
//! - **`pieces = false` the same total at 1e-8**: the one pass sums the
//!   three functionals the three passes take apart, so they differ by the
//!   three Z-vectors' tolerances through the pass.
//! - **Each solve's residual under `[casscf] response_tolerance`**, h_PQ's
//!   under its gap-scaled tolerance, d^CAS's and d^PT2's under the root
//!   gap's (`fb_mcscf::nac::tolerance`), both at most the tolerance.
//! - **`nac.json` round-trips**: a run that loads it holds the same
//!   doubles.
//!
//! A case's CASSCF is converged once, by its first run, held to the
//! reference's roots at 1e-7 hartree, and loaded by every other.
//!
//! **With dynamic weights** (`docs/nevpt2_gradient.md`, "The coupling",
//! its dynamically weighted paragraph): #3310's `h2co_skew_ccpvdz_sa3_dw` (`fb-mcscf`'s
//! `dw_qd_nevpt2/dw_qd_nevpt2.json`, the skew H₂CO SA3, CAS(4,3), cc-pVDZ /
//! cc-pVDZ-JKFIT) from the reference's own config at β = 3 and β = 10,
//! every pair P < Q, SC and PC, `pieces = true`: the CASSCF's roots the
//! reference's at 1e-7 hartree; d · h_PQ and d · (d^NEV + d^CAS) against
//! its five-point values within max(1e-6, twice the error estimate) (each
//! energy and overlap converged to about 1e-10 over h = 2.5e-4, the
//! estimates at most 5.7e-7), at the sign s_P s_Q read off d^NEV + d^CAS,
//! the larger; `nac.json`'s β, its weights the reference's at 1e-7 and its
//! three mixes, h_PQ's ρ^PQ + q + u and d^CAS's and d^PT2's u, each summing
//! to 0 at 1e-12; `pieces = false` the pieces' total at 1e-8, as above.
//! No brute-force d^PT2: the case's determinant space admits none. The
//! number is a sum `fb-steps`' bodies form (`nevpt2_response`'s coupling
//! and `nevpt2_nac`), so the cases are chain runs here (#3629's decision
//! 1). **The β → 0 limit**: β = 0 is refused at setup, so it is taken at
//! β = 1e-6, where the weights are equal and W′ zero to about 1e-12: SC,
//! every pair, every piece and the total within 1e-8 of the fixed-weight
//! step's at equal weights, each run converging its own CASSCF, up to
//! one sign a pair.
//!
//! **Open shells** (`docs/nevpt2_gradient.md`, "Open shells"): #3761's
//! `qd` case (`fb-mcscf`'s
//! `nevpt2_gradient_open_shell/nevpt2_gradient_open_shell.json`, the skew
//! water cation's SA3, a doublet, CAS(5,4) at N_α = 3, N_β = 2 from the
//! DF-ROHF, STO-3G / cc-pVDZ-JKFIT) from the reference's own config, every
//! pair P < Q, SC and PC, `pieces = true`: the CASSCF's roots the
//! reference's at 1e-7 hartree; d · h_PQ and d · (d^NEV + d^CAS) its
//! five-point values within max(1e-6, twice the error estimate) (at most
//! 7.4e-7), at the sign read off d^NEV + d^CAS, as with dynamic weights;
//! and (Q, P), loading the same CASSCF, d^NEV, d^CAS, d^PT2 and the total
//! each the negative of (P, Q)'s within 1e-10 of the pair's coupling's
//! norm (h_PQ itself is symmetric; the two runs share the phases, so no
//! sign is read). The pairs (0, 1) and (0, 2) join Cs irreps A′ and A″,
//! their directional values zero to the reference's noise, so their
//! comparison holds that zero; their whole couplings are not small, and
//! their antisymmetry is held as the others'. No brute-force d^PT2: the reference carries none, so d^PT2 is
//! held by its antisymmetry alone. Chain runs, as above (#3629's decision
//! 1).

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::path::{Path, PathBuf};

use fb_core::constants::BOHR_PER_ANGSTROM;
use fb_core_gpu::budget::Backing;
use fb_steps::{CasscfStep, Config, Nevpt2NacStep, run};

/// A compared value's least bar (the module's "The bars").
const BAR: f64 = 1e-6;
/// `pieces = false` against the pieces' total.
const SUM_BAR: f64 = 1e-8;
/// An option's total against the table over the same run's pieces.
const OPTIONS_BAR: f64 = 1e-12;
/// The CASSCF roots against the reference's, hartree.
const ENERGY_BAR: f64 = 1e-7;
/// The case both oracles carry.
const RING: &str = "h8_ring_sto3g_sa3";

/// `case`'s carried reference of `qd_nevpt2_nac/<dir>/`, if it has one.
fn reference(case: &str, dir: &str) -> Option<serde_json::Value> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data/qd_nevpt2_nac")
        .join(dir)
        .join(format!("{case}.json"));
    path.exists()
        .then(|| serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap())
}

/// The doubles of a JSON array, flattened.
fn doubles(value: &serde_json::Value) -> Vec<f64> {
    match value {
        serde_json::Value::Array(items) => items.iter().flat_map(doubles).collect(),
        x => Vec::from([x.as_f64().unwrap()]),
    }
}

/// `case`'s fragment with `extra` after its `[nevpt2]` table, writing
/// into `output`, and with `input` the CASSCF loaded from it; the active
/// orbitals [`active`]'s.
// FULL CHAIN: the case's geometry has no committed run directory, and the
// CASSCF it reads is the reference's, which none holds.
fn config(case: &str, extra: &str, (input, output): (Option<&Path>, &Path)) -> Config {
    let dir = common::data("nevpt2_gradient");
    let text = std::fs::read_to_string(dir.join(format!("{case}.toml"))).unwrap();
    let mut config = Config::parse(&format!("{text}{extra}"), &dir).unwrap();
    config.options_mut::<CasscfStep>().load = input.is_some();
    config.options_mut::<CasscfStep>().write = Some(true);
    config.options_mut::<CasscfStep>().active = active(case).to_vec();
    config.input = input.map(Path::to_path_buf);
    config.output = Some(output.to_path_buf());
    config
}

/// `case`'s active orbitals, empty for the fragment's frontier ones.
/// `h6_631g_sa2`'s frontier orbitals reach a second SA-CASSCF, 5.4e-3
/// hartree above the case's in root 0; `[2, 3, 5]` reach the case's, as
/// `fb-mcscf`'s `nevpt2_qd_device` H₆ case names them.
fn active(case: &str) -> &'static [usize] {
    if case == "h6_631g_sa2" {
        &[2, 3, 5]
    } else {
        &[]
    }
}

/// The `[nevpt2]` contraction and `[nac]` table of pair (`p`, `q`), with
/// `pieces` and `options`' (`mult_ediff`, `use_etfs`).
fn nac(contraction: &str, (p, q): (u64, u64), pieces: bool, options: (bool, bool)) -> String {
    let (mult_ediff, use_etfs) = options;
    format!(
        "contraction = \"{contraction}\"\n[nac]\nstates = [{p}, {q}]\npieces = {pieces}\n\
         mult_ediff = {mult_ediff}\nuse_etfs = {use_etfs}\n"
    )
}

/// One coupling's run: its CASSCF roots, H_eff's eigenvalues, the total,
/// the CSF terms, with `pieces` h_PQ, d^CAS and d^PT2, each solve's
/// residual held to `[casscf] response_tolerance`.
struct Coupling {
    roots: Vec<f64>,
    /// H_eff's eigenvalues.
    eigenvalues: Vec<f64>,
    total: Vec<f64>,
    csf: Vec<f64>,
    pieces: Option<[Vec<f64>; 3]>,
}

/// `config` run, `label` naming it in its lines.
fn coupling(label: &str, config: Config) -> Coupling {
    let tolerance = config.options::<CasscfStep>().response_tolerance;
    let started = std::time::Instant::now();
    let ran = run(config, Backing::Real).expect("the coupling's run");
    println!("{label}: ran in {:.1} s", started.elapsed().as_secs_f64());
    let roots = ran.plan.output(CasscfStep).energies().to_vec();
    let out = ran.plan.output(Nevpt2NacStep);
    println!("{label}: residuals {:?}", out.residuals());
    for (k, r) in out.residuals().iter().enumerate() {
        assert!(*r <= tolerance, "{label}: solve {k}'s residual {r:e}");
    }
    Coupling {
        roots,
        eigenvalues: out.spectrum().0.to_vec(),
        total: out.total().to_vec(),
        csf: out.csf().to_vec(),
        pieces: out.pieces().map(|p| p.map(<[f64]>::to_vec)),
    }
}

/// `got`'s CASSCF roots against `want` at [`ENERGY_BAR`].
fn roots_are(case: &str, got: &[f64], want: &[f64]) {
    println!("{case}: the CASSCF's roots {got:?} against {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= ENERGY_BAR, "a CASSCF root at {g}, not {w}");
    }
}

/// `got` against `want` within max([`BAR`], twice `error_bar`), `label`
/// naming it.
fn within(label: &str, got: f64, want: f64, error_bar: f64) {
    let bar = BAR.max(2.0 * error_bar);
    let miss = (got - want).abs();
    println!("{label}: {got:.10} against {want:.10}, |d| {miss:.1e} (bar {bar:.1e})");
    assert!(miss <= bar, "{label}: |d| = {miss:e} past {bar:e}");
}

/// ⟨x, u⟩.
fn along(x: &[f64], u: &[f64]) -> f64 {
    x.iter().zip(u).map(|(a, b)| a * b).sum()
}

/// One compared value: the label's term, this run's value (before the
/// sign), the Richardson value and its error bar.
type Compared = (String, f64, f64, f64);

/// Pair `at`'s values of `run` against `brute_force/`'s, `label` naming
/// them: the whole coupling and d^PT2 along each direction and, where
/// carried (`full`), over every Cartesian component.
fn against_the_brute_force(
    (label, at): (&str, usize),
    brute: &serde_json::Value,
    contraction: &str,
    (run, pt2): (&Coupling, &[f64]),
) -> Vec<Compared> {
    let mut compared = Vec::new();
    let full = &brute["full"][contraction];
    if !full.is_null() {
        for c in 0..run.total.len() {
            for (term, of) in [("total", &run.total[..]), ("pt2", pt2)] {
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
        for (term, of) in [("total", &run.total[..]), ("pt2", pt2)] {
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

/// Pair `at` = (`p`, `q`)'s values of `run` against `coupling/`'s, `label`
/// naming them: h_PQ and d^NEV + d^CAS along each direction.
fn against_the_differences(
    (label, at, (p, q)): (&str, usize, (usize, usize)),
    zeroth: &serde_json::Value,
    contraction: &str,
    (run, h, cas): (&Coupling, &[f64], &[f64]),
) -> Vec<Compared> {
    let gap = run.eigenvalues[q] - run.eigenvalues[p];
    let nev_cas: Vec<f64> = (h.iter().zip(cas)).map(|(h, c)| h / gap + c).collect();
    let mut compared = Vec::new();
    for (d, u) in zeroth["directions"].as_array().unwrap().iter().enumerate() {
        let u = doubles(u);
        for (family, of) in [("h", h), ("zeroth", &nev_cas[..])] {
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

/// Every pair of `case` at `contraction`, `pieces = true`, against the
/// oracles it carries; with `summed` `pieces = false` against that total,
/// and of `round_trip` the first pair's `nac.json` loaded back. The first
/// run's CASSCF roots are held to the reference's.
// FULL CHAIN: the case's geometry has no committed run directory; the
// first run converges the CASSCF and every other loads it.
fn every_pair(case: &str, contraction: &str, (summed, round_trip): (bool, bool)) {
    let (brute, zeroth) = (reference(case, "brute_force"), reference(case, "coupling"));
    let some = zeroth
        .as_ref()
        .or(brute.as_ref())
        .expect("a carried oracle");
    let want_roots = match &zeroth {
        Some(z) => doubles(&z["reference"]["casscf_energies"]),
        None => doubles(&some["reference"]["casci_energies"]),
    };
    let base = common::fresh_output(&format!("qd_nevpt2_nac_{case}_{contraction}"));
    let mut casscf: Option<PathBuf> = None;
    for (at, pair) in some["pairs"].as_array().unwrap().iter().enumerate() {
        let (p, q) = (pair[0].as_u64().unwrap(), pair[1].as_u64().unwrap());
        let label = format!("{case} {contraction} <{p}|d{q}>");
        let output = base.join(format!("{p}{q}"));
        let text = nac(contraction, (p, q), true, (false, false));
        let got = coupling(&label, config(case, &text, (casscf.as_deref(), &output)));
        if casscf.is_none() {
            roots_are(case, &got.roots, &want_roots);
            casscf = Some(output.clone());
        }
        let [h, cas, pt2] = got.pieces.clone().expect("pieces = true");

        let from_brute = brute.as_ref().map_or_else(Vec::new, |b| {
            against_the_brute_force((&label, at), b, contraction, (&got, &pt2))
        });
        let from_zeroth = zeroth.as_ref().map_or_else(Vec::new, |z| {
            let pair = (usize::try_from(p).unwrap(), usize::try_from(q).unwrap());
            against_the_differences((&label, at, pair), z, contraction, (&got, &h, &cas))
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

        if summed {
            // pieces = false: one pass over the summed functional.
            let text = nac(contraction, (p, q), false, (false, false));
            let output = base.join(format!("{p}{q}_summed"));
            let summed = coupling(
                &format!("{label} summed"),
                config(case, &text, (casscf.as_deref(), &output)),
            );
            let largest = got.total.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            let off = (summed.total.iter().zip(&got.total))
                .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
            println!("{label}: pieces = false off by {off:.2e} of {largest:.3e}");
            assert!(off <= SUM_BAR, "{label}: pieces = false off by {off:e}");
        }

        if round_trip && at == 0 {
            let text = nac(contraction, (p, q), true, (false, false));
            let output = base.join(format!("{p}{q}_load"));
            let mut again = config(case, &text, (Some(&base.join(format!("{p}{q}"))), &output));
            again.options_mut::<Nevpt2NacStep>().load = true;
            let loaded = coupling(&format!("{label} loaded"), again);
            assert_eq!(loaded.total, got.total, "{label}: nac.npy read back");
            assert_eq!(
                loaded.pieces, got.pieces,
                "{label}: nac.json's pieces read back"
            );
        }
    }
}

/// SC: every pair against both oracles, `pieces = false` at 1e-8, and
/// `nac.json` read back.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h8_ring_sc_coupling_is_the_brute_force_and_the_differences() {
    every_pair(RING, "sc", (true, true));
}

/// PC: every pair against both oracles and `pieces = false` at 1e-8.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h8_ring_pc_coupling_is_the_brute_force_and_the_differences() {
    every_pair(RING, "pc", (true, false));
}

/// H₆ 6-31G SA-2, SC and PC: the whole coupling and d^PT2 against
/// `brute_force/` along its three directions. Slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h6_coupling_is_the_brute_force_sc_and_pc() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    every_pair("h6_631g_sa2", "sc", (false, false));
    every_pair("h6_631g_sa2", "pc", (false, false));
}

/// Skew H₂CO cc-pVDZ SA-3 at 0.4/0.4/0.2, SC and PC: every pair's h_PQ and
/// d^NEV + d^CAS against `coupling/` along its three directions. Slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn weighted_skew_formaldehyde_coupling_is_the_differences_sc_and_pc() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    every_pair("h2co_skew_ccpvdz_sa3_weighted", "sc", (false, false));
    every_pair("h2co_skew_ccpvdz_sa3_weighted", "pc", (false, false));
}

/// The ring's pair (0, 1), SC, at each non-default (`mult_ediff`,
/// `use_etfs`): the total against the page's table over the same run's
/// pieces at 1e-12; at (true, false) also ΔE times `brute_force/`'s whole
/// coupling, every Cartesian component, within |ΔE| times its bar. Slow.
// FULL CHAIN: the ring has no committed run directory; the first run
// converges the CASSCF and the others load it.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_options_total_is_the_tables_over_the_pieces() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let brute = reference(RING, "brute_force").unwrap();
    let full = &brute["full"]["sc"]["total"];
    let base = common::fresh_output("qd_nevpt2_nac_options");
    let mut casscf: Option<PathBuf> = None;
    for options in [(false, true), (true, false), (true, true)] {
        let label = format!("{RING} sc <0|d1> at (mult_ediff, use_etfs) = {options:?}");
        let output = base.join(format!("{}{}", options.0, options.1));
        let text = nac("sc", (0, 1), true, options);
        let got = coupling(&label, config(RING, &text, (casscf.as_deref(), &output)));
        casscf.get_or_insert(output);
        let [h, cas, pt2] = got.pieces.clone().expect("pieces = true");
        let ediff = got.eigenvalues[1] - got.eigenvalues[0];
        let table = |c: usize| {
            let csf = if options.1 { got.csf[c] } else { 0.0 };
            if options.0 {
                h[c] + ediff * (cas[c] + pt2[c] - csf)
            } else {
                h[c] / ediff + cas[c] + pt2[c] - csf
            }
        };
        let off = (0..got.total.len()).fold(0.0_f64, |m, c| m.max((got.total[c] - table(c)).abs()));
        println!("{label}: the table over the pieces off by {off:.1e}");
        assert!(off <= OPTIONS_BAR, "{label}: the table off by {off:e}");

        if options == (true, false) {
            let want = |c: usize, key: &str| full[c][key][0].as_f64().unwrap();
            let fit: f64 = (0..got.total.len())
                .map(|c| got.total[c] * want(c, "richardson"))
                .sum();
            let sign = fit.signum();
            for c in 0..got.total.len() {
                let bar = ediff.abs() * BAR.max(2.0 * want(c, "error_bar"));
                let (g, w) = (sign * got.total[c], ediff * want(c, "richardson"));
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

/// #3310's dynamically weighted reference, `fb-mcscf`'s
/// `dw_qd_nevpt2/dw_qd_nevpt2.json` (its data README's row), and its case
/// at `beta`.
fn dw_case(beta: f64) -> (serde_json::Value, serde_json::Value) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data/dw_qd_nevpt2/dw_qd_nevpt2.json");
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = (json["cases"].as_array().unwrap().iter())
        .find(|c| c["beta"].as_f64() == Some(beta))
        .cloned()
        .expect("the reference's case at beta");
    (json, case)
}

/// The reference's SC config of `case` (which converges the CASSCF) at
/// `contraction`, its `dynamic_weights_beta` line replaced by `weights`
/// where given, then `nac`; the geometry written under `dir`, reading the
/// CASSCF from `input` and writing into `output`.
// FULL CHAIN: the case's geometry has no committed run directory, and the
// CASSCF it reads is the reference's, which none holds.
fn dw_config(
    (json, case): (&serde_json::Value, &serde_json::Value),
    (contraction, weights, nac): (&str, Option<&str>, &str),
    dir: &Path,
    (input, output): (Option<&Path>, &Path),
) -> Config {
    std::fs::create_dir_all(dir).unwrap();
    let lines: Vec<String> = (json["atoms"].as_array().unwrap().iter())
        .map(|a| {
            let r: Vec<String> = (doubles(&a[1]).into_iter())
                .map(|x| format!("{:.15}", x / BOHR_PER_ANGSTROM))
                .collect();
            format!("{} {}", a[0].as_str().unwrap(), r.join(" "))
        })
        .collect();
    let xyz = format!("{}\n\n{}\n", lines.len(), lines.join("\n"));
    std::fs::write(dir.join("molecule.xyz"), xyz).unwrap();
    let mut text = case["configs"]["sc"].as_str().unwrap().replace(
        "contraction = \"sc\"",
        &format!("contraction = \"{contraction}\""),
    );
    if let Some(weights) = weights {
        let beta = format!(
            "dynamic_weights_beta = {:?}",
            case["beta"].as_f64().unwrap()
        );
        assert!(text.contains(&beta), "the config's {beta}");
        text = text.replace(&beta, weights);
    }
    let mut config = Config::parse(&format!("{text}\n{nac}"), dir).unwrap();
    config.options_mut::<CasscfStep>().load = input.is_some();
    config.options_mut::<CasscfStep>().write = Some(true);
    config.input = input.map(Path::to_path_buf);
    config.output = Some(output.to_path_buf());
    config
}

/// `[nac]` at the pair and `pieces`.
fn dw_nac((p, q): (u64, u64), pieces: bool) -> String {
    format!("[nac]\nstates = [{p}, {q}]\npieces = {pieces}\n")
}

/// The reference's directional value of `family` for bra `p` and ket `q`
/// at `contraction`, and its error estimate.
fn dw_reference(
    case: &serde_json::Value,
    (contraction, family): (&str, &str),
    (p, q): (u64, u64),
) -> (f64, f64) {
    let at = (case[contraction][family].as_array().unwrap().iter())
        .find(|e| e["bra"].as_u64() == Some(p) && e["ket"].as_u64() == Some(q))
        .expect("the pair's value");
    (
        at["directional"].as_f64().unwrap(),
        at["error_estimate"].as_f64().unwrap(),
    )
}

/// Every pair of #3310's case at `beta`, SC then PC, from the config (the
/// module's "With dynamic weights"); the first run's output, which
/// converges the CASSCF.
// FULL CHAIN: the case's geometry has no committed run directory; the
// first run converges the CASSCF and every other loads it.
fn dw_pairs_reach_the_differences(beta: f64) {
    let (json, case) = dw_case(beta);
    let direction = doubles(&json["direction"]);
    let base = common::fresh_output(&format!("qd_nevpt2_dw_nac_{beta}"));
    let geometry = base.join("geometry");
    let mut casscf: Option<PathBuf> = None;
    for contraction in ["sc", "pc"] {
        for pair in [(0, 1), (0, 2), (1, 2)] {
            let (p, q) = pair;
            let label = format!("β = {beta} {contraction} <{p}|d{q}>");
            let output = base.join(format!("{contraction}_{p}{q}"));
            let io = (casscf.as_deref(), output.as_path());
            let config = dw_config(
                (&json, &case),
                (contraction, None, &dw_nac(pair, true)),
                &geometry,
                io,
            );
            let got = coupling(&label, config);
            if casscf.is_none() {
                let want = doubles(&case["casscf_energies"]);
                println!(
                    "β = {beta}: the CASSCF's roots {:?} against {want:?}",
                    got.roots
                );
                for (g, w) in got.roots.iter().zip(&want) {
                    assert!(
                        (g - w).abs() <= ENERGY_BAR,
                        "β = {beta}: a root at {g}, not {w}"
                    );
                }
                casscf = Some(output.clone());
            }
            let [h, cas, _] = got.pieces.clone().expect("pieces = true");
            let ediff = got.eigenvalues[q as usize] - got.eigenvalues[p as usize];
            let zeroth = along(&direction, &cas) + along(&direction, &h) / ediff;
            let (want, error) = dw_reference(&case, (contraction, "overlap_coupling"), pair);
            let sign = (zeroth * want).signum();
            println!("{label}: s_P s_Q = {sign}");
            within(
                &format!("{label} d^NEV + d^CAS"),
                sign * zeroth,
                want,
                error,
            );
            let (want, error) = dw_reference(&case, (contraction, "heff_coupling"), pair);
            within(
                &format!("{label} h_PQ"),
                sign * along(&direction, &h),
                want,
                error,
            );

            let text = std::fs::read_to_string(output.join("nac.json")).unwrap();
            let record: serde_json::Value = serde_json::from_str(&text).expect("nac.json");
            assert_eq!(
                record["dynamic_weights_beta"].as_f64(),
                Some(beta),
                "{text}"
            );
            let weights = doubles(&record["weights"]);
            for (g, w) in weights.iter().zip(doubles(&case["weights"])) {
                assert!(
                    (g - w).abs() <= ENERGY_BAR,
                    "{label}: a weight {g}, not {w}"
                );
            }
            let mixes = record["mix"].as_array().expect("nac.json's mixes");
            assert_eq!(mixes.len(), 3, "{text}");
            for mix in mixes {
                let mix = doubles(mix);
                assert_eq!(mix.len(), weights.len(), "{text}");
                let sum: f64 = mix.iter().sum();
                println!("{label}: a mix {mix:?}");
                assert!(sum.abs() <= 1e-12, "{label}: a mix {mix:?} sums to {sum:e}");
            }

            let summed = coupling(
                &format!("{label} summed"),
                dw_config(
                    (&json, &case),
                    (contraction, None, &dw_nac(pair, false)),
                    &geometry,
                    (
                        casscf.as_deref(),
                        &base.join(format!("{contraction}_{p}{q}_summed")),
                    ),
                ),
            );
            let off = (summed.total.iter().zip(&got.total))
                .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
            println!("{label}: pieces = false off by {off:.2e}");
            assert!(off <= SUM_BAR, "{label}: pieces = false off by {off:e}");
        }
    }
}

/// #3310's skew formaldehyde SA3 at β = 3: every pair, SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn dynamically_weighted_pairs_at_beta_3_are_the_differences() {
    dw_pairs_reach_the_differences(3.0);
}

/// The same at β = 10.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn dynamically_weighted_pairs_at_beta_10_are_the_differences() {
    dw_pairs_reach_the_differences(10.0);
}

/// The β → 0 limit (the module's "With dynamic weights"): at β = 1e-6,
/// SC, every pair's pieces and total the fixed-weight step's at equal
/// weights within 1e-8, up to one sign a pair.
// FULL CHAIN: each weighting converges its own CASSCF, the first pair's
// run, and every other pair loads it.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_beta_to_zero_every_piece_is_the_fixed_weight_steps() {
    let (json, case) = dw_case(3.0);
    let base = common::fresh_output("qd_nevpt2_dw_nac_limit");
    let weightings = [("fixed", ""), ("small", "dynamic_weights_beta = 1e-6")];
    let mut casscf: [Option<PathBuf>; 2] = [None, None];
    for pair in [(0, 1), (0, 2), (1, 2)] {
        let (p, q) = pair;
        let [fixed, small] = [0, 1].map(|k| {
            let (name, weights) = weightings[k];
            let output = base.join(format!("{name}_{p}{q}"));
            let label = format!("{name} SC <{p}|d{q}>");
            let config = dw_config(
                (&json, &case),
                ("sc", Some(weights), &dw_nac(pair, true)),
                &base.join("geometry"),
                (casscf[k].as_deref(), &output),
            );
            let got = coupling(&label, config);
            casscf[k].get_or_insert(output);
            got
        });
        let [fixed_pieces, small_pieces] = [&fixed, &small].map(|c| c.pieces.clone().unwrap());
        let sign = along(&small.total, &fixed.total).signum();
        let pieces = ["h_PQ", "d^CAS", "d^PT2"]
            .into_iter()
            .zip(fixed_pieces.iter().zip(&small_pieces));
        for (name, (want, got)) in pieces.chain([("total", (&fixed.total, &small.total))]) {
            let off = (got.iter().zip(want)).fold(0.0_f64, |m, (g, w)| m.max((sign * g - w).abs()));
            println!("SC <{p}|d{q}> {name}: β = 1e-6 off the fixed weights' by {off:.2e}");
            assert!(off <= SUM_BAR, "SC <{p}|d{q}> {name}: off by {off:e}");
        }
    }
}

/// #3761's open-shell doublet (the module's "Open shells"), the skew water
/// cation's SA3 CAS(5,4) at N_α = 3, N_β = 2, SC then PC: every pair P < Q
/// against the reference's differences, and (Q, P) its negative, every
/// piece.
// FULL CHAIN: the case's geometry has no committed run directory; the
// first run converges the CASSCF and every other loads it.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn doublet_sa3_pairs_are_the_differences_and_antisymmetric() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data/nevpt2_gradient_open_shell/nevpt2_gradient_open_shell.json");
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = (json["cases"].as_array().unwrap().iter())
        .find(|c| c["variant"].as_str() == Some("qd"))
        .expect("the reference's QD case");
    let direction = doubles(&json["direction"]);
    let base = common::fresh_output("qd_nevpt2_nac_open_shell");
    let geometry = base.join("geometry");
    let mut casscf: Option<PathBuf> = None;
    for contraction in ["sc", "pc"] {
        for (p, q) in [(0_u64, 1_u64), (0, 2), (1, 2)] {
            let [forward, backward] = [(p, q), (q, p)].map(|(bra, ket)| {
                let label = format!("doublet {contraction} <{bra}|d{ket}>");
                let output = base.join(format!("{contraction}_{bra}{ket}"));
                let config = dw_config(
                    (&json, case),
                    (contraction, None, &dw_nac((bra, ket), true)),
                    &geometry,
                    (casscf.as_deref(), &output),
                );
                let got = coupling(&label, config);
                if casscf.is_none() {
                    roots_are("doublet", &got.roots, &doubles(&case["casscf_energies"]));
                    casscf = Some(output);
                }
                got
            });
            let label = format!("doublet {contraction} <{p}|d{q}>");
            let gap = |c: &Coupling, (bra, ket): (u64, u64)| {
                c.eigenvalues[ket as usize] - c.eigenvalues[bra as usize]
            };
            let [h, cas, pt2] = forward.pieces.clone().expect("pieces = true");
            let ediff = gap(&forward, (p, q));
            let zeroth = along(&direction, &cas) + along(&direction, &h) / ediff;
            let (want, error) = dw_reference(case, (contraction, "overlap_coupling"), (p, q));
            let sign = (zeroth * want).signum();
            println!("{label}: s_P s_Q = {sign}");
            within(
                &format!("{label} d^NEV + d^CAS"),
                sign * zeroth,
                want,
                error,
            );
            let (want, error) = dw_reference(case, (contraction, "heff_coupling"), (p, q));
            within(
                &format!("{label} h_PQ"),
                sign * along(&direction, &h),
                want,
                error,
            );

            // d_QP = −d_PQ, every piece, at 1e-10 of the pair's coupling:
            // h_PQ is symmetric, so d^NEV = h_PQ / (E_Q − E_P) is not.
            let [h_back, cas_back, pt2_back] = backward.pieces.clone().expect("pieces = true");
            let nev = |h: &[f64], e: f64| h.iter().map(|x| x / e).collect::<Vec<f64>>();
            let norm = along(&forward.total, &forward.total).sqrt();
            let pieces = [
                (
                    "d^NEV",
                    nev(&h, ediff),
                    nev(&h_back, gap(&backward, (q, p))),
                ),
                ("d^CAS", cas, cas_back),
                ("d^PT2", pt2, pt2_back),
                ("total", forward.total.clone(), backward.total.clone()),
            ];
            for (name, there, back) in pieces {
                let off = (there.iter().zip(&back)).fold(0.0_f64, |m, (a, b)| m.max((a + b).abs()));
                println!("{label} {name}: d_QP + d_PQ off by {off:.1e} of {norm:.3e}");
                assert!(off <= 1e-10 * norm, "{label} {name}: off by {off:e}");
            }
        }
    }
}
