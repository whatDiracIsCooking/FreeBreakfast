//! The QD-NEVPT2 derivative coupling on a card (tier 4,
//! `docs/nevpt2_gradient.md`, "The coupling", "Steps"): `[nac] states =
//! [P, Q]` beside `[nevpt2] quasi_degenerate` from the config, the chain
//! run of the coupling: **`h8_ring_sto3g_sa3`** (`fb-mcscf`'s carried
//! case, the data README's "`qd_nevpt2_nac/`"), SC, every pair P < Q
//! against both oracles it carries: `brute_force/`'s Richardson values of
//! the whole coupling and of d^PT2 alone along its three directions and
//! over all 24 Cartesian components, and `coupling/`'s of h_PQ and of the
//! zeroth-order coupling d^NEV + d^CAS along its three directions; and
//! `nac.json` read back; and pair (0, 1)'s `pieces = false`, one folded
//! solve, against its `pieces = true`, three apart, there and over
//! `examples/qd_nevpt2_dw_nac.toml`'s dynamically weighted water (PC,
//! β = 3), whose transposed solve carries d^CAS + d^PT2's u. Every other case, the ring's PC and its
//! `pieces = false` total, H₆, the weighted skew H₂CO, the options, the
//! dynamically weighted pairs and their β → 0 limit, and the open-shell
//! doublet, is `fb-mcscf`'s `nevpt2_coupling_device` over the same crate
//! functions.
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
//!   fixes this tree's against the reference's. The sign is read once a
//!   pair off the whole coupling's values against `brute_force/`'s, and
//!   every piece of that pair is held at it.
//! - **Each solve's residual under `[casscf] response_tolerance`**, h_PQ's
//!   under its gap-scaled tolerance, d^CAS's and d^PT2's under the root
//!   gap's (`fb_mcscf::nac::tolerance`), both at most the tolerance.
//! - **`nac.json` round-trips**: a run that loads it holds the same
//!   doubles.
//! - **The fold's total within 1e-8 relative of the pieces'** ("The bars"'
//!   `pieces = false` row): one solve at the tighter tolerance against three
//!   at theirs, each at most 1e-10 of its right-hand side; and the folded
//!   residual at or under its own tolerance.
//!
//! The CASSCF is converged once, by the first pair's run, held to the
//! reference's roots at 1e-7 hartree, and loaded by every other.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::marker::PhantomData;
use std::path::Path;

use fb_core_gpu::budget::Backing;
use fb_steps::{CasscfStep, Config, Nac, Nevpt2, Nevpt2ResponseStep, ScfStep, run};

/// A compared value's least bar (the module's "The bars").
const BAR: f64 = 1e-6;
/// The folded total against the pieces', relative (the module's "The
/// bars").
const FOLD_BAR: f64 = 1e-8;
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
/// into `output` the SCF's and the CASSCF's files beside the step's: those
/// two loaded from `case`'s run directory (`common::loaded`), or with
/// `input` both loaded from that run.
fn config(case: &str, extra: &str, (input, output): (Option<&Path>, &Path)) -> Config {
    let tables = format!(
        "{}{extra}",
        common::from_casscf(
            &std::fs::read_to_string(common::data(&format!("nevpt2_gradient/{case}.toml")))
                .unwrap()
        )
    );
    let mut config = common::loaded(case, &tables);
    if let Some(input) = input {
        config.input = Some(input.to_path_buf());
    }
    config.options_mut::<ScfStep>().write = Some(true);
    config.options_mut::<CasscfStep>().write = Some(true);
    config.output = Some(output.to_path_buf());
    config
}

/// The `[nevpt2]` contraction and `[nac]` table of pair (`p`, `q`) at
/// `pieces`.
fn nac(contraction: &str, (p, q): (u64, u64), pieces: bool) -> String {
    format!("contraction = \"{contraction}\"\n[nac]\nstates = [{p}, {q}]\npieces = {pieces}\n")
}

/// One coupling's run: its CASSCF roots, H_eff's eigenvalues, the total,
/// with `pieces` h_PQ, d^CAS and d^PT2, each solve's
/// residual held to `[casscf] response_tolerance`.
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
    let started = std::time::Instant::now();
    let ran = run(config, Backing::Real).expect("the coupling's run");
    println!("{label}: ran in {:.1} s", started.elapsed().as_secs_f64());
    let roots = ran.plan.output(CasscfStep).energies().to_vec();
    let out = ran.plan.output(Nac::<Nevpt2>(PhantomData));
    let record = out.nevpt2().expect("NEVPT2's record");
    println!("{label}: residuals {:?}", record.residuals());
    for (k, r) in record.residuals().iter().enumerate() {
        assert!(*r <= tolerance, "{label}: solve {k}'s residual {r:e}");
    }
    Coupling {
        roots,
        eigenvalues: record.spectrum().0.to_vec(),
        total: out.total().to_vec(),
        pieces: record.pieces().map(|p| p.map(<[f64]>::to_vec)),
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
/// oracles it carries, and the first pair's `nac.json` loaded back. The
/// loaded CASSCF's roots are held to the reference's.
fn every_pair(case: &str, contraction: &str) {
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
    for (at, pair) in some["pairs"].as_array().unwrap().iter().enumerate() {
        let (p, q) = (pair[0].as_u64().unwrap(), pair[1].as_u64().unwrap());
        let label = format!("{case} {contraction} <{p}|d{q}>");
        let output = base.join(format!("{p}{q}"));
        let text = nac(contraction, (p, q), true);
        let got = coupling(&label, config(case, &text, (None, &output)));
        if at == 0 {
            roots_are(case, &got.roots, &want_roots);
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

        if at == 0 {
            let text = nac(contraction, (p, q), true);
            let output = base.join(format!("{p}{q}_load"));
            let mut again = config(case, &text, (Some(&base.join(format!("{p}{q}"))), &output));
            again.options_mut::<Nac<Nevpt2>>().load = true;
            let loaded = coupling(&format!("{label} loaded"), again);
            assert_eq!(loaded.total, got.total, "{label}: nac.npy read back");
            assert_eq!(
                loaded.pieces, got.pieces,
                "{label}: nac.json's pieces read back"
            );
        }
    }
}

/// SC: every pair against both oracles, and `nac.json` read back.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"): `fb-mcscf`'s
/// `h8_ring_pc_coupling_is_the_brute_force_and_the_differences`, the same
/// ring at PC, is its representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h8_ring_sc_coupling_is_the_brute_force_and_the_differences() {
    if fb_core::testing::fast_tests() {
        return;
    }
    every_pair(RING, "sc");
}

/// Pair (0, 1)'s `pieces = false`, h_PQ's Z-vector folded with d^CAS +
/// d^PT2's, against `pieces = true`'s three solves apart within
/// [`FOLD_BAR`] relative, the folded residual at or under its tolerance
/// (`nevpt2_response.json`'s `coupling`); and that record without its
/// `tolerances`, as one written before the fold, refused on load naming
/// the file and the key.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h8_ring_sc_folded_coupling_is_the_pieces_total() {
    let base = common::fresh_output("qd_nevpt2_nac_fold");
    let [apart, folded] = [true, false].map(|pieces| {
        let output = base.join(if pieces { "apart" } else { "folded" });
        let label = format!("{RING} sc <0|d1> pieces = {pieces}");
        let mut run = config(RING, &nac("sc", (0, 1), pieces), (None, &output));
        run.options_mut::<Nevpt2ResponseStep>().write = Some(true);
        coupling(&label, run)
    });
    let norm = apart.total.iter().map(|x| x * x).sum::<f64>().sqrt();
    let miss = (apart.total.iter().zip(&folded.total))
        .map(|(a, f)| (a - f).powi(2))
        .sum::<f64>()
        .sqrt();
    println!("the folded total off the pieces' by {miss:.3e} of {norm:.3e}");
    assert!(
        miss <= FOLD_BAR * norm,
        "|Δd| = {miss:e} past {FOLD_BAR:e} of {norm:e}"
    );

    let path = base.join("folded/nevpt2_response.json");
    let mut record: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let k = &record["coupling"];
    let (residuals, tolerances) = (doubles(&k["residuals"]), doubles(&k["tolerances"]));
    println!("the folded solve: residuals {residuals:?}, tolerances {tolerances:?}");
    assert!(
        residuals[0] <= tolerances[0],
        "the folded residual {:e} past its tolerance {:e}",
        residuals[0],
        tolerances[0]
    );
    assert_eq!(
        &tolerances[1..],
        [0.0, 0.0],
        "the pieces' solves under the fold"
    );

    record["coupling"]
        .as_object_mut()
        .unwrap()
        .remove("tolerances");
    std::fs::write(&path, record.to_string()).unwrap();
    let text = nac("sc", (0, 1), false);
    let mut before = config(
        RING,
        &text,
        (Some(&base.join("folded")), &base.join("before")),
    );
    before.options_mut::<Nevpt2ResponseStep>().load = true;
    let refused = run(before, Backing::Real)
        .err()
        .expect("a record before the fold");
    println!("refused: {refused}");
    let said = refused.to_string();
    assert!(
        said.contains("nevpt2_response.json") && said.contains("tolerances"),
        "{said}"
    );
}

/// The fold at dynamic weights: `examples/qd_nevpt2_dw_nac.toml`'s pair
/// (0, 1), PC at β = 3, `pieces = false` against the example's `pieces =
/// true` within [`FOLD_BAR`] relative, the SCF and the CASSCF of the
/// latter's run loaded by the former, so both are at one CI phase.
///
/// Slow (`docs/testing.md`, "Slow cases"): dynamic weights' coupling, folded
/// and in pieces; `h8_ring_sc_folded_coupling_is_the_pieces_total` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn dw_water_pc_folded_coupling_is_the_pieces_total() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let base = common::fresh_output("qd_nevpt2_nac_fold_dw");
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples");
    let text = std::fs::read_to_string(examples.join("qd_nevpt2_dw_nac.toml")).unwrap();
    let configs = [true, false].map(|pieces| {
        let mut config = Config::parse(&text, &examples).unwrap();
        config.options_mut::<Nac<Nevpt2>>().pieces = pieces;
        config.output = Some(base.join(if pieces { "apart" } else { "folded" }));
        config
    });
    let [mut apart, mut folded] = configs;
    apart.options_mut::<ScfStep>().write = Some(true);
    apart.options_mut::<CasscfStep>().write = Some(true);
    folded.input = Some(base.join("apart"));
    folded.options_mut::<ScfStep>().load = true;
    folded.options_mut::<CasscfStep>().load = true;
    let apart = coupling("dw water <0|d1> pieces = true", apart);
    let folded = coupling("dw water <0|d1> pieces = false", folded);
    let norm = apart.total.iter().map(|x| x * x).sum::<f64>().sqrt();
    let miss = (apart.total.iter().zip(&folded.total))
        .map(|(a, f)| (a - f).powi(2))
        .sum::<f64>()
        .sqrt();
    println!("dw water: the folded total off the pieces' by {miss:.3e} of {norm:.3e}");
    assert!(
        miss <= FOLD_BAR * norm,
        "|Δd| = {miss:e} past {FOLD_BAR:e} of {norm:e}"
    );
}
