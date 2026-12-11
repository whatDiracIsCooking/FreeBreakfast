//! The QD-NEVPT2 derivative coupling on a card (tier 4,
//! `docs/nevpt2_gradient.md`, "The coupling", "Steps"): `[nac] states =
//! [P, Q]` beside `[nevpt2] quasi_degenerate` from the config, SC and PC
//! at fixed weights, every pair P < Q of `fb-mcscf`'s carried
//! `h8_ring_sto3g_sa3` (the data README's "`qd_nevpt2_nac/`"), the one
//! case both oracles carry: `brute_force/`'s Richardson values of the
//! whole coupling and of d^PT2 alone, along its three directions and over
//! all 24 Cartesian components, and `coupling/`'s of h_PQ and of the
//! zeroth-order coupling d^NEV + d^CAS along its three directions.
//!
//! **The bars, by analysis, one run** (`docs/nevpt2_gradient.md`, "The
//! bars", its row of the coupling's pieces):
//! - **Every compared value within max(1e-6, twice the reference's error
//!   bar)**: the oracle is a difference of energies or overlaps each
//!   converged to about 1e-10; its Richardson error is the reference's own
//!   bar (the ring's widest, 7.2e-6, is `d_nev`'s on pair (1, 2), which
//!   this test does not compare alone; `zeroth`'s, 5.2e-7 on SC, is).
//! - **Up to the sign s_P s_Q** (the README's "The phase rule"): d_PQ and
//!   h_PQ change sign with the CI phases as R carries them, and nothing
//!   fixes this tree's against the reference's. The sign is read off the
//!   whole coupling's 24 components against `brute_force/`'s, once a pair
//!   and contraction, and every piece of that pair is held at it.
//! - **`pieces = false` the same total at 1e-8**: the one pass sums the
//!   three functionals the three passes take apart, so they differ by the
//!   three Z-vectors' tolerances through the pass.
//! - **Each solve's residual under `[casscf] response_tolerance`**, h_PQ's
//!   under its gap-scaled tolerance, d^CAS's and d^PT2's under the root
//!   gap's (`fb_mcscf::nac::tolerance`), both at most the tolerance.
//! - **`nac.json` round-trips**: a run that loads it holds the same
//!   doubles.
//!
//! The CASSCF is converged once, by the first run, held to the reference's
//! roots at 1e-7 hartree, and loaded by every other.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::path::{Path, PathBuf};

use fb_core_gpu::budget::Backing;
use fb_steps::{CasscfStep, Config, Nevpt2NacStep, run};

/// A compared value's least bar (the module's "The bars").
const BAR: f64 = 1e-6;
/// `pieces = false` against the pieces' total.
const SUM_BAR: f64 = 1e-8;
/// The CASSCF roots against the reference's, hartree.
const ENERGY_BAR: f64 = 1e-7;
/// The case.
const CASE: &str = "h8_ring_sto3g_sa3";

/// A carried reference of `qd_nevpt2_nac/<dir>/`.
fn reference(dir: &str) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data/qd_nevpt2_nac")
        .join(dir)
        .join(format!("{CASE}.json"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The doubles of a JSON array, flattened.
fn doubles(value: &serde_json::Value) -> Vec<f64> {
    match value {
        serde_json::Value::Array(items) => items.iter().flat_map(doubles).collect(),
        x => Vec::from([x.as_f64().unwrap()]),
    }
}

/// The ring's fragment with `extra` after its `[nevpt2]` table, writing
/// into `output`, and with `input` the CASSCF loaded from it.
// FULL CHAIN: the case's geometry has no committed run directory, and the
// CASSCF it reads is the reference's, which none holds.
fn config(extra: &str, (input, output): (Option<&Path>, &Path)) -> Config {
    let dir = common::data("nevpt2_gradient");
    let text = std::fs::read_to_string(dir.join(format!("{CASE}.toml"))).unwrap();
    let mut config = Config::parse(&format!("{text}{extra}"), &dir).unwrap();
    config.options_mut::<CasscfStep>().load = input.is_some();
    config.options_mut::<CasscfStep>().write = Some(true);
    config.input = input.map(Path::to_path_buf);
    config.output = Some(output.to_path_buf());
    config
}

/// One coupling's run: its CASSCF roots, H_eff's eigenvalues, the total, with `pieces` h_PQ,
/// d^CAS and d^PT2, each solve's residual held to `[casscf]
/// response_tolerance`.
struct Coupling {
    roots: Vec<f64>,
    /// H_eff's eigenvalues.
    eigenvalues: Vec<f64>,
    total: Vec<f64>,
    pieces: Option<[Vec<f64>; 3]>,
}

/// `config` run, `label` naming it in its lines.
fn coupling(label: &str, config: Config) -> Coupling {
    let tolerance = config.options::<CasscfStep>().response_tolerance;
    let ran = run(config, Backing::Real).expect("the coupling's run");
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
        pieces: out.pieces().map(|p| p.map(<[f64]>::to_vec)),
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

/// Every pair of the ring at `contraction`: with `pieces` against both
/// oracles, then `pieces = false` against that total; of the first run
/// the CASSCF's roots against the reference's, and of `round_trip` the
/// run's `nac.json` loaded back.
// FULL CHAIN: the case's geometry has no committed run directory; the
// first run converges the CASSCF and every other loads it.
fn every_pair(contraction: &str, round_trip: bool) {
    let (brute, zeroth) = (reference("brute_force"), reference("coupling"));
    let directions: Vec<Vec<f64>> = (brute["directions"].as_array().unwrap().iter())
        .map(doubles)
        .collect();
    let base = common::fresh_output(&format!("qd_nevpt2_nac_{contraction}"));
    let mut casscf: Option<PathBuf> = None;
    for (at, pair) in brute["pairs"].as_array().unwrap().iter().enumerate() {
        let (p, q) = (pair[0].as_u64().unwrap(), pair[1].as_u64().unwrap());
        let label = format!("{CASE} {contraction} <{p}|d{q}>");
        let nac = |pieces: bool| {
            format!(
                "contraction = \"{contraction}\"\n[nac]\nstates = [{p}, {q}]\npieces = {pieces}\n"
            )
        };
        let output = base.join(format!("{p}{q}"));
        let got = coupling(&label, config(&nac(true), (casscf.as_deref(), &output)));
        if casscf.is_none() {
            let want = doubles(&zeroth["reference"]["casscf_energies"]);
            println!(
                "{CASE}: the CASSCF's roots {:?} against {want:?}",
                got.roots
            );
            for (g, w) in got.roots.iter().zip(&want) {
                assert!((g - w).abs() <= ENERGY_BAR, "a CASSCF root at {g}, not {w}");
            }
            casscf = Some(output.clone());
        }
        let [h, cas, pt2] = got.pieces.clone().expect("pieces = true");

        // The sign s_P s_Q, off the whole coupling's 24 components.
        let full = &brute["full"][contraction];
        let want = |term: &str, c: usize, key: &str| full[term][c][key][at].as_f64().unwrap();
        let fit: f64 = (0..got.total.len())
            .map(|c| got.total[c] * want("total", c, "richardson"))
            .sum();
        let sign = fit.signum();
        println!("{label}: s_P s_Q = {sign}");
        for c in 0..got.total.len() {
            for (term, of) in [("total", &got.total), ("pt2", &pt2)] {
                let at_c = format!("{label} {term} component {c}");
                let (r, e) = (want(term, c, "richardson"), want(term, c, "error_bar"));
                within(&at_c, sign * of[c], r, e);
            }
        }
        let directional = &brute["directional"][contraction];
        let couples = &zeroth["directional"];
        let nev_cas: Vec<f64> = (h.iter().zip(&cas))
            .map(|(h, c)| h / (got.eigenvalues[q as usize] - got.eigenvalues[p as usize]) + c)
            .collect();
        for (d, u) in directions.iter().enumerate() {
            for (term, of) in [("total", &got.total), ("pt2", &pt2)] {
                let w = &directional[term][d];
                let (r, e) = (
                    w["richardson"][at].as_f64().unwrap(),
                    w["error_bar"][at].as_f64().unwrap(),
                );
                within(
                    &format!("{label} {term} direction {d}"),
                    sign * along(of, u),
                    r,
                    e,
                );
            }
            for (family, of) in [("h", &h), ("zeroth", &nev_cas)] {
                let w = &couples[format!("{contraction}_{family}")][at];
                let (r, e) = (
                    w["richardson"][d].as_f64().unwrap(),
                    w["error_bar"][d].as_f64().unwrap(),
                );
                within(
                    &format!("{label} {family} direction {d}"),
                    sign * along(of, u),
                    r,
                    e,
                );
            }
        }

        // pieces = false: one pass over the summed functional.
        let summed = coupling(
            &format!("{label} summed"),
            config(
                &nac(false),
                (casscf.as_deref(), &base.join(format!("{p}{q}_summed"))),
            ),
        );
        let largest = got.total.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let off =
            (summed.total.iter().zip(&got.total)).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        println!("{label}: pieces = false off by {off:.2e} of {largest:.3e}");
        assert!(off <= SUM_BAR, "{label}: pieces = false off by {off:e}");

        if round_trip && at == 0 {
            let mut again = config(
                &nac(true),
                (Some(&output), &base.join(format!("{p}{q}_load"))),
            );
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
    every_pair("sc", true);
}

/// PC: every pair against both oracles and `pieces = false` at 1e-8.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h8_ring_pc_coupling_is_the_brute_force_and_the_differences() {
    every_pair("pc", false);
}
