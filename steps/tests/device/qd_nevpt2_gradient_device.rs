//! A QD-NEVPT2 state's gradient on a card (tier 4,
//! `docs/nevpt2_gradient.md`, "The QD functional and its Lagrangian",
//! "Steps"): `[gradient] root = K` beside `[nevpt2] quasi_degenerate`
//! from the config, SC and PC at fixed weights, every QD state of
//! `fb-mcscf`'s carried `qd_nevpt2_gradient/` cases (the data README's
//! "`qd_nevpt2_gradient/`") `h6_631g_sa2` (two roots, equal weights),
//! `h2co_ccpvdz_sa2_weighted` (two roots at 0.7/0.3, a rotating pair),
//! `h2co_skew_ccpvdz_sa3` (three roots, equal) and `h8_ring_sto3g_sa3`
//! (three roots, equal, one core orbital), each against the case's
//! directional Richardson values. The other four carried cases are not
//! gated (the issue's acceptance): the layer's stationarity and these
//! four's coverage of equal and unequal weights hold them.
//!
//! **The bars, by analysis, one run** (`docs/nevpt2_gradient.md`, "The
//! bars"):
//! - **Every directional value within max(1e-6, twice the reference's
//!   error bar)** hartree/bohr: the oracle is a difference of energies
//!   each converged to about 1e-10, whose Richardson error is the
//!   reference's own bar, at most 1e-7.
//! - **The translational and the rotational sums under 1e-8**: the energy
//!   is invariant to a rigid motion, so each sum is the derivative pass's
//!   rounding and the Z-vector's 1e-10 through ‖∂g‖.
//! - **The Z-vector's true residual at or under `[casscf]
//!   response_tolerance`** and **the gate's six blocks under 1e-8**, as
//!   the single state's.
//! - **The state's energy H_eff's K-th eigenvalue in the case's reference
//!   at 1e-7 hartree**, `qd_nevpt2/`'s golden's own bar: the functional
//!   the Lagrangian differentiates is the one the reference differenced.
//!
//! **With a frozen core** (`docs/nevpt2_gradient.md`, "Frozen core"):
//! `h2co_skew_ccpvdz_sa3` at `frozen_core = true` (its C and O 1s), every
//! QD state, SC and PC. No carried reference differences a frozen-core QD
//! gradient, so `writes_the_difference_references` takes the five-point
//! central difference of this tree's own `[nevpt2]` QD energies along two
//! seeded directions at h = 5e-3 bohr, once, and commits it to
//! `tests/data/qd_nevpt2_gradient_device_fd.json` (`docs/testing.md`,
//! "Finite-difference references are generated, not recomputed"). The
//! check holds each state's energy to that file's undisplaced eigenvalues
//! first, the guard, at 1e-8 hartree (two converges of one SA-CASSCF along
//! one path agree to a few 1e-10), and to the carried
//! `qd_nevpt2_frozen_core.json`'s at 1e-7, its golden's bar; then each
//! directional value at 1e-6 hartree/bohr: each energy converged to about
//! 1e-10 puts (1 + 8 + 8 + 1) 1e-10 / (12 h) = 3e-8 into the difference,
//! and its truncation, h⁴ E⁽⁵⁾ / 30, is under 1e-10 at this h.
//!
//! **With dynamic weights** (`docs/nevpt2_gradient.md`, "Dynamic
//! weights"): #3310's `h2co_skew_ccpvdz_sa3_dw` (`fb-mcscf`'s
//! `dw_qd_nevpt2/dw_qd_nevpt2.json`, the skew H₂CO SA3, CAS(4,3), cc-pVDZ /
//! cc-pVDZ-JKFIT) from the reference's own config at β = 3 and β = 10,
//! every QD state, SC and PC: the CASSCF's roots and each state's energy
//! the reference's at 1e-7 hartree, d · ∇E_K against the reference's
//! five-point value within max(1e-6, twice its error estimate) (each
//! energy converged to about 1e-10 over h = 2.5e-4, its estimate at most
//! 4.1e-7), the rigid sums, the Z-vector and the gate as above. Its number
//! is a sum `fb-steps`' bodies form (`nevpt2_response`'s dynamic path and
//! `casscf_gradient`'s sum), so the cases are chain runs here (#3629's
//! decision 1). **The control**, at β = 10: each state again with q and u
//! dropped (`fb_steps::DYNAMIC_CORRECTIONS_OFF`, which sets the layer's
//! doc-hidden switch), the gate reported, not refused, since that
//! Lagrangian is not stationary; each misses the reference past its bar,
//! by construction: the fixed-weight formula at the converged weights.
//!
//! **Open shells** (`docs/nevpt2_gradient.md`, "Open shells"): #3761's
//! `h2o_skew_cation_sto3g_sa3` (`fb-mcscf`'s
//! `nevpt2_gradient_open_shell/nevpt2_gradient_open_shell.json`, the skew
//! water cation, a doublet, CAS(5,4) at N_α = 3, N_β = 2 from the DF-ROHF,
//! STO-3G / cc-pVDZ-JKFIT) from the reference's own config: its one root's
//! SC and PC gradients (`ss`, a state-specific gradient, here beside the QD
//! ones since it shares their reference and their check), and every QD
//! state of its SA3 at equal weights (`qd`), each against the five-point
//! difference of this tree's own energy as the dynamically weighted cases
//! are (each estimate at most 4.2e-7), the same bars. Its number is the
//! same sum of `fb-steps`' bodies, so these are chain runs too.
//!
//! The CASSCF of a case is converged once, by the first run, and loaded
//! from its files by every other state and contraction; **its roots'
//! energies are the reference's at 1e-7 hartree** first, since a state
//! average has more than one stationary point and the gradient is only
//! the reference's at the reference's. `h6_631g_sa2`'s fragment starts from
//! the RHF's frontier orbitals, as the case does, whose third active
//! orbital this tree's RHF orders after another virtual 0.03 hartree
//! from it: from those `[casscf]` reaches a second SA-CASSCF, 5.4e-3
//! hartree above the case's in root 0, so its test names the orbitals,
//! `active = [2, 3, 5]`, which reach the case's.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use fb_core::constants::BOHR_PER_ANGSTROM;
use fb_core_gpu::budget::Backing;
use fb_steps::{
    CasscfGradientStep, CasscfStep, Config, DYNAMIC_CORRECTIONS_OFF, Nevpt2ResponseStep,
    Nevpt2Step, run,
};

use common::fd;

/// A directional value's least bar against the Richardson references,
/// hartree/bohr (the module's "The bars").
const GRADIENT_BAR: f64 = 1e-6;
/// The translational and rotational sums' bar.
const RIGID_BAR: f64 = 1e-8;
/// The gate's bar.
const GATE: f64 = 1e-8;
/// The state's energy against the reference's H_eff eigenvalue, and the
/// CASSCF roots' against the reference's, hartree.
const ENERGY_BAR: f64 = 1e-7;

/// A carried case's JSON.
fn case(name: &str) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data/qd_nevpt2_gradient")
        .join(format!("{name}.json"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The doubles of a JSON array, flattened.
fn doubles(value: &serde_json::Value) -> Vec<f64> {
    match value {
        serde_json::Value::Array(items) => items.iter().flat_map(doubles).collect(),
        x => Vec::from([x.as_f64().unwrap()]),
    }
}

/// The case `name`'s fragment with `extra` after its `[nevpt2]` table,
/// writing into `output`, and with `input` the CASSCF loaded from it.
// FULL CHAIN: the cases' geometries have no committed run directory, and
// the CASSCF each reads is the gradient's reference, which none holds.
fn config(name: &str, extra: &str, (input, output): (Option<&Path>, &Path)) -> Config {
    let dir = common::data("nevpt2_gradient");
    let text = std::fs::read_to_string(dir.join(format!("{name}.toml"))).unwrap();
    let mut config = Config::parse(&format!("{text}{extra}"), &dir).unwrap();
    if input.is_some() {
        config.options_mut::<CasscfStep>().load = true;
    }
    config.input = input.map(Path::to_path_buf);
    config.output = Some(output.to_path_buf());
    config
}

/// The case's atoms' positions in bohr, from its fragment's geometry.
fn positions(name: &str) -> Vec<[f64; 3]> {
    let path = common::data("nevpt2_gradient").join(format!("{name}.xyz"));
    let molecule = fb_io::xyz::parse_xyz(&std::fs::read_to_string(path).unwrap(), 0, 1).unwrap();
    (molecule.positions().iter())
        .map(|p| [p.x, p.y, p.z])
        .collect()
}

/// One QD state's gradient run, `label` naming it in its lines: `config`
/// run, the Z-vector's residual held to its tolerance and the gate's
/// blocks to [`GATE`]; the run's CASSCF roots, the state's energy and its
/// gradient.
fn state_gradient(label: &str, config: Config) -> (Vec<f64>, f64, Vec<f64>) {
    let tolerance = config.options::<CasscfStep>().response_tolerance;
    let ran = run(config, Backing::Real).expect("the gradient's run");
    let response = ran.plan.output(Nevpt2ResponseStep);
    let (residual, products) = response.residual();
    println!(
        "{label}: residual {residual:.3e} in {products} products, gate {:?}, z^c {:?}",
        response.asymmetry(),
        response.inactive()
    );
    assert!(residual <= tolerance, "{label}: residual {residual:e}");
    for (b, block) in response.asymmetry().iter().enumerate() {
        assert!(*block < GATE, "{label}: gate block {b} at {block:e}");
    }
    drop(response);
    let roots = ran.plan.output(CasscfStep).energies().to_vec();
    let out = ran.plan.output(CasscfGradientStep);
    (roots, out.energy(), out.total().to_vec())
}

/// `g`'s translational sums and its torque Σ_A R_A × g_A about the origin
/// at `positions` (bohr), each held to [`RIGID_BAR`].
fn rigid(label: &str, positions: &[[f64; 3]], g: &[f64]) {
    for axis in 0..3 {
        let sum: f64 = g.iter().skip(axis).step_by(3).sum();
        assert!(
            sum.abs() <= RIGID_BAR,
            "{label}: axis {axis} sums to {sum:e}"
        );
    }
    let mut torque = [0.0_f64; 3];
    for (r, f) in positions.iter().zip(g.as_chunks::<3>().0) {
        torque[0] += r[1] * f[2] - r[2] * f[1];
        torque[1] += r[2] * f[0] - r[0] * f[2];
        torque[2] += r[0] * f[1] - r[1] * f[0];
    }
    println!("{label}: Σ R × g = {torque:?}");
    for (axis, t) in torque.iter().enumerate() {
        assert!(t.abs() <= RIGID_BAR, "{label}: torque {axis} is {t:e}");
    }
}

/// `got`, a gradient along a direction, against `want` within `bar`,
/// the worst miss so far in `worst`.
fn directional(label: &str, (got, want, bar): (f64, f64, f64), worst: &mut (f64, String)) {
    let miss = (got - want).abs();
    println!("{label}: {got:.10} against {want:.10}, |d| {miss:.1e} (bar {bar:.1e})");
    assert!(miss <= bar, "{label}: |d| = {miss:e}");
    if miss > worst.0 {
        *worst = (miss, label.to_owned());
    }
}

/// Every QD state of case `name`, at each of its contractions, with the
/// orbitals `active` where given: the run from the config
/// ([`state_gradient`]), the CASSCF's roots and the state's energy
/// against the reference's at [`ENERGY_BAR`], each directional value
/// against the case's Richardson value at max([`GRADIENT_BAR`], twice its
/// error bar), and the gradient's rigid sums ([`rigid`]).
// FULL CHAIN: the cases' geometries have no committed run directory, and
// the CASSCF each reads is the gradient's reference, which none holds; the
// first state's run converges it and every other loads it.
fn every_state_reaches_the_richardson_values(name: &str, active: Option<&[usize]>) {
    let json = case(name);
    let directions: Vec<Vec<f64>> = (json["directions"].as_array().unwrap().iter())
        .map(doubles)
        .collect();
    let roots = json["weights"].as_array().unwrap().len();
    let positions = positions(name);
    let base = common::fresh_output(&format!("qd_nevpt2_gradient_{name}"));
    let mut casscf: Option<PathBuf> = None;
    let mut worst = (0.0_f64, String::new());
    for scheme in json["schemes"].as_array().unwrap() {
        let contraction = scheme.as_str().unwrap();
        let eigenvalues = doubles(&json["reference"][format!("{contraction}_energies")]);
        for k in 0..roots {
            let label = format!("{name} {contraction} state {k}");
            let output = base.join(format!("{contraction}_{k}"));
            let extra = format!("contraction = \"{contraction}\"\n[gradient]\nroot = {k}\n");
            let mut config = config(name, &extra, (casscf.as_deref(), &output));
            config.options_mut::<CasscfStep>().write = Some(true);
            if let Some(active) = active {
                config.options_mut::<CasscfStep>().active = active.to_vec();
            }
            let (got, energy, g) = state_gradient(&label, config);
            if casscf.is_none() {
                let want = doubles(&json["reference"]["casscf_energies"]);
                println!("{name}: the CASSCF's roots {got:?} against {want:?}");
                for (g, w) in got.iter().zip(&want) {
                    assert!(
                        (g - w).abs() <= ENERGY_BAR,
                        "{name}: a CASSCF root at {g}, not {w}"
                    );
                }
                casscf = Some(output);
            }
            let miss = (energy - eigenvalues[k]).abs();
            println!(
                "{label}: E {energy:.10} against {:.10}, |d| {miss:.1e}",
                eigenvalues[k]
            );
            assert!(miss <= ENERGY_BAR, "{label}: E off by {miss:e}");
            let want = &json["directional"][contraction][k];
            for (d, u) in directions.iter().enumerate() {
                let got: f64 = g.iter().zip(u).map(|(a, b)| a * b).sum();
                let reference = want["richardson"][d].as_f64().unwrap();
                let bar = GRADIENT_BAR.max(2.0 * want["error_bar"][d].as_f64().unwrap());
                let at = format!("{label} direction {d}");
                directional(&at, (got, reference, bar), &mut worst);
            }
            rigid(&label, &positions, &g);
        }
    }
    println!("{name}: worst |d| {:.2e} at {}", worst.0, worst.1);
}

/// H₆ in 6-31G, two roots at equal weights.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h6_sa2_states_are_the_richardson_values() {
    every_state_reaches_the_richardson_values("h6_631g_sa2", Some(&[2, 3, 5]));
}

/// Formaldehyde in cc-pVDZ, two roots at 0.7/0.3: the pair rotates.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn weighted_formaldehyde_sa2_states_are_the_richardson_values() {
    every_state_reaches_the_richardson_values("h2co_ccpvdz_sa2_weighted", None);
}

/// Skewed formaldehyde in cc-pVDZ, three roots at equal weights.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn skew_formaldehyde_sa3_states_are_the_richardson_values() {
    every_state_reaches_the_richardson_values("h2co_skew_ccpvdz_sa3", None);
}

/// The H₈ ring in STO-3G, three roots at equal weights, one core orbital.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h8_ring_sa3_states_are_the_richardson_values() {
    every_state_reaches_the_richardson_values("h8_ring_sto3g_sa3", None);
}

/// This file's name, its references' `tests/data/<TEST>_fd.json`.
const TEST: &str = "qd_nevpt2_gradient_device";
/// The frozen-core case.
const FROZEN: &str = "h2co_skew_ccpvdz_sa3";
/// Its QD states.
const FROZEN_STATES: usize = 3;
/// The difference's step, bohr.
const STEP: f64 = 5e-3;
/// What the frozen-core reference is taken at: no random quantity, two
/// seeded directions.
const TAKEN: fd::Taken = fd::Taken {
    h: STEP,
    seed: 0,
    directions: [0x3330_0001, 0x3330_0002],
};
/// The guard's bar on the states' energies, hartree.
const GUARD_BAR: f64 = 1e-8;

/// The frozen-core case's fragment with its geometry moved by `by` along
/// `v` (bohr, `3 A + k`), the moved geometry written under `dir`, then
/// `frozen_core = true` and `extra`; reading the CASSCF from `input` and
/// writing into `output`.
fn frozen(by: f64, v: &[f64], extra: &str, dir: &Path, io: (Option<&Path>, &Path)) -> Config {
    let data = common::data("nevpt2_gradient");
    let xyz = std::fs::read_to_string(data.join(format!("{FROZEN}.xyz"))).unwrap();
    let mut lines: Vec<String> = xyz.lines().take(2).map(str::to_owned).collect();
    for (a, line) in xyz
        .lines()
        .skip(2)
        .filter(|l| !l.trim().is_empty())
        .enumerate()
    {
        let words: Vec<&str> = line.split_whitespace().collect();
        let moved: Vec<String> = (0..3)
            .map(|k| {
                let x: f64 = words[k + 1].parse().unwrap();
                format!("{:.15}", x + by * v[3 * a + k] / BOHR_PER_ANGSTROM)
            })
            .collect();
        lines.push(format!("{} {}", words[0], moved.join(" ")));
    }
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join(format!("{FROZEN}.xyz"));
    std::fs::write(&path, lines.join("\n") + "\n").unwrap();
    let text = std::fs::read_to_string(data.join(format!("{FROZEN}.toml"))).unwrap();
    let text = text.replace(
        &format!("xyz = \"{FROZEN}.xyz\""),
        &format!("xyz = \"{}\"", path.display()),
    );
    let mut config = Config::parse(&format!("{text}frozen_core = true\n{extra}"), &data).unwrap();
    if io.0.is_some() {
        config.options_mut::<CasscfStep>().load = true;
    }
    config.input = io.0.map(Path::to_path_buf);
    config.output = Some(io.1.to_path_buf());
    config.options_mut::<CasscfStep>().write = Some(true);
    config
}

/// The frozen-core case's QD energies at its geometry moved by `by` along
/// `v`, SC's then PC's, from the `[nevpt2]` energy step, the CASSCF
/// converged by SC's run and loaded by PC's, under `dir`.
fn qd_energies(by: f64, v: &[f64], dir: &Path) -> [Vec<f64>; 2] {
    let sc_out = dir.join("sc");
    let mut casscf: Option<&Path> = None;
    ["sc", "pc"].map(|contraction| {
        let output = dir.join(contraction);
        let extra = format!("contraction = \"{contraction}\"\n");
        let config = frozen(by, v, &extra, &dir.join("geometry"), (casscf, &output));
        let ran = run(config, Backing::Real).expect("the energy's run");
        casscf = Some(&sc_out);
        let got = ran.plan.output(Nevpt2Step).qd_energies().unwrap().to_vec();
        println!("{contraction} at {by:+e}: {got:?}");
        got
    })
}

/// The frozen-core case's references (the module's "With a frozen core"):
/// each contraction's QD energies at the undisplaced geometry, the guard's
/// value, and their five-point central difference along each of
/// [`TAKEN`]'s directions at h = [`STEP`], written to
/// `tests/data/qd_nevpt2_gradient_device_fd.json`. It runs only under
/// `FB_WRITE_FD_REFERENCES=1` (`fd::command`); otherwise it returns at
/// once.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let n = 3 * positions(FROZEN).len();
    let base = common::fresh_output("qd_nevpt2_gradient_fd");
    let still: Vec<f64> = (0..n).map(|_| 0.0).collect();
    let [sc, pc] = qd_energies(0.0, &still, &base.join("at"));
    let mut differences = [Vec::new(), Vec::new()];
    for (d, &seed) in TAKEN.directions.iter().enumerate() {
        let v = fd::direction(seed, n);
        let at = [-2.0, -1.0, 1.0, 2.0]
            .map(|o: f64| qd_energies(o * STEP, &v, &base.join(format!("{d}_{o:+}"))));
        for (c, along) in differences.iter_mut().enumerate() {
            let e = |p: usize, k: usize| at[p][c][k];
            along.push(
                (0..FROZEN_STATES)
                    .map(|k| (e(0, k) - 8.0 * e(1, k) + 8.0 * e(2, k) - e(3, k)) / (12.0 * STEP))
                    .collect::<Vec<f64>>(),
            );
        }
    }
    let [sc_d, pc_d] = differences;
    let cases = BTreeMap::from([
        (
            "sc".to_owned(),
            fd::Case {
                value: sc,
                difference: sc_d,
            },
        ),
        (
            "pc".to_owned(),
            fd::Case {
                value: pc,
                difference: pc_d,
            },
        ),
    ]);
    fd::write(TEST, &TAKEN, &cases);
}

/// Skewed formaldehyde's SA3 with its C and O 1s frozen, every QD state,
/// SC and PC: the guard, the carried frozen-core eigenvalues, each
/// directional value against the committed difference at [`GRADIENT_BAR`]
/// and the rigid sums (the module's "With a frozen core").
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the case's geometry has no committed run directory, and the
// CASSCF it reads is the reference's, which none holds; the first state's
// run converges it and every other loads it.
fn frozen_core_states_are_the_differences() {
    let carried: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../mcscf/gpu/tests/data/qd_nevpt2_gradient/qd_nevpt2_frozen_core.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let variant = (carried["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == FROZEN)
        .and_then(|c| c["variants"].as_array().unwrap().first().cloned())
        .expect("the case's frozen variant");
    assert_eq!(variant["n_frozen"], 2, "true freezes C and O 1s");
    let positions = positions(FROZEN);
    let n = 3 * positions.len();
    let still: Vec<f64> = (0..n).map(|_| 0.0).collect();
    let base = common::fresh_output("qd_nevpt2_gradient_frozen_core");
    let mut casscf: Option<PathBuf> = None;
    let mut worst = (0.0_f64, String::new());
    for contraction in ["sc", "pc"] {
        let reference = fd::read(TEST, &TAKEN, contraction);
        let golden = doubles(&variant[contraction]["eigenvalues"]);
        let mut energies = Vec::new();
        for (k, &want) in golden.iter().enumerate().take(FROZEN_STATES) {
            let label = format!("{FROZEN} frozen {contraction} state {k}");
            let output = base.join(format!("{contraction}_{k}"));
            let extra = format!("contraction = \"{contraction}\"\n[gradient]\nroot = {k}\n");
            let config = frozen(
                0.0,
                &still,
                &extra,
                &base.join("geometry"),
                (casscf.as_deref(), &output),
            );
            let (_, energy, g) = state_gradient(&label, config);
            casscf.get_or_insert(output);
            let miss = (energy - want).abs();
            println!("{label}: E {energy:.10} against the carried {want:.10}, |d| {miss:.1e}");
            assert!(miss <= ENERGY_BAR, "{label}: E off the carried by {miss:e}");
            energies.push(energy);
            for (d, &seed) in TAKEN.directions.iter().enumerate() {
                let v = fd::direction(seed, n);
                let got: f64 = g.iter().zip(&v).map(|(a, b)| a * b).sum();
                let at = format!("{label} direction {d}");
                directional(
                    &at,
                    (got, reference.difference[d][k], GRADIENT_BAR),
                    &mut worst,
                );
            }
            rigid(&label, &positions, &g);
        }
        let moved_by = fd::guard(TEST, &reference, &energies, GUARD_BAR);
        println!("{FROZEN} frozen {contraction}: the guard moved {moved_by:.1e}");
    }
    println!("{FROZEN} frozen: worst |d| {:.2e} at {}", worst.0, worst.1);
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

/// The open-shell doublet's reference (#3761), `fb-mcscf`'s
/// `nevpt2_gradient_open_shell/nevpt2_gradient_open_shell.json` (its data
/// README's row), and its case `variant`, `ss` or `qd`.
fn open_shell_case(variant: &str) -> (serde_json::Value, serde_json::Value) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data/nevpt2_gradient_open_shell/nevpt2_gradient_open_shell.json");
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = (json["cases"].as_array().unwrap().iter())
        .find(|c| c["variant"].as_str() == Some(variant))
        .cloned()
        .expect("the reference's case");
    (json, case)
}

/// A differenced reference's atoms, bohr.
fn reference_positions(json: &serde_json::Value) -> Vec<[f64; 3]> {
    (json["atoms"].as_array().unwrap().iter())
        .map(|a| {
            let r = doubles(&a[1]);
            [r[0], r[1], r[2]]
        })
        .collect()
}

/// A differenced reference's config for `case` (its SC config, which
/// converges the CASSCF), at `contraction` and with `[gradient] root = k`, its
/// geometry written under `dir`, `extra` after it; reading the CASSCF from
/// `input` and writing into `output`.
// FULL CHAIN: the case's geometry has no committed run directory, and the
// CASSCF it reads is the reference's, which none holds.
fn reference_config(
    (json, case): (&serde_json::Value, &serde_json::Value),
    (contraction, k): (&str, usize),
    dir: &Path,
    (input, output): (Option<&Path>, &Path),
) -> Config {
    std::fs::create_dir_all(dir).unwrap();
    let lines: Vec<String> = (json["atoms"].as_array().unwrap().iter())
        .zip(reference_positions(json))
        .map(|(a, r)| {
            let r = r.map(|x| format!("{:.15}", x / BOHR_PER_ANGSTROM));
            format!("{} {}", a[0].as_str().unwrap(), r.join(" "))
        })
        .collect();
    let xyz = format!("{}\n\n{}\n", lines.len(), lines.join("\n"));
    std::fs::write(dir.join("molecule.xyz"), xyz).unwrap();
    let text = case["configs"]["sc"].as_str().unwrap().replace(
        "contraction = \"sc\"",
        &format!("contraction = \"{contraction}\""),
    );
    let mut config = Config::parse(&format!("{text}\n[gradient]\nroot = {k}\n"), dir).unwrap();
    if input.is_some() {
        config.options_mut::<CasscfStep>().load = true;
    }
    config.options_mut::<CasscfStep>().write = Some(true);
    config.input = input.map(Path::to_path_buf);
    config.output = Some(output.to_path_buf());
    config
}

/// Every state of a differenced reference's `case`, `name` naming it, SC
/// then PC, from the config (the module's "With dynamic weights" and
/// "Open shells"): the run ([`state_gradient`]), the CASSCF's roots and
/// the state's energy against the reference's at [`ENERGY_BAR`], d · ∇E_K
/// against the reference's within max([`GRADIENT_BAR`], twice its error
/// estimate), and the rigid sums ([`rigid`]). The output of the first run,
/// which converges the CASSCF.
// FULL CHAIN: the case's geometry has no committed run directory, and the
// CASSCF it reads is the reference's, which none holds; the first state's
// run converges it and every other loads it.
fn states_reach_the_differences(
    name: &str,
    (json, case): (serde_json::Value, serde_json::Value),
) -> PathBuf {
    let direction = doubles(&json["direction"]);
    let positions = reference_positions(&json);
    let base = common::fresh_output(name);
    let mut casscf: Option<PathBuf> = None;
    let mut worst = (0.0_f64, String::new());
    for contraction in ["sc", "pc"] {
        let energies = doubles(&case[contraction]["energies"]);
        for (k, want) in case[contraction]["gradient"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let label = format!("{name} {contraction} state {k}");
            let output = base.join(format!("{contraction}_{k}"));
            let config = reference_config(
                (&json, &case),
                (contraction, k),
                &base.join("geometry"),
                (casscf.as_deref(), &output),
            );
            let (roots, energy, g) = state_gradient(&label, config);
            if casscf.is_none() {
                let want = doubles(&case["casscf_energies"]);
                println!("{name}: the CASSCF's roots {roots:?} against {want:?}");
                for (g, w) in roots.iter().zip(&want) {
                    assert!(
                        (g - w).abs() <= ENERGY_BAR,
                        "{name}: a root at {g}, not {w}"
                    );
                }
                casscf = Some(output);
            }
            let miss = (energy - energies[k]).abs();
            println!(
                "{label}: E {energy:.10} against {:.10}, |d| {miss:.1e}",
                energies[k]
            );
            assert!(miss <= ENERGY_BAR, "{label}: E off by {miss:e}");
            let got: f64 = g.iter().zip(&direction).map(|(a, b)| a * b).sum();
            let bar = GRADIENT_BAR.max(2.0 * want["error_estimate"].as_f64().unwrap());
            let reference = want["directional"].as_f64().unwrap();
            directional(&label, (got, reference, bar), &mut worst);
            rigid(&label, &positions, &g);
        }
    }
    println!("{name}: worst |d| {:.2e} at {}", worst.0, worst.1);
    casscf.expect("the first run's output")
}

/// Sets [`DYNAMIC_CORRECTIONS_OFF`] while it lives, and clears it when
/// dropped, a panic's unwinding among them.
struct CorrectionsOff;

impl CorrectionsOff {
    fn set() -> CorrectionsOff {
        DYNAMIC_CORRECTIONS_OFF.store(true, Ordering::Relaxed);
        CorrectionsOff
    }
}

impl Drop for CorrectionsOff {
    fn drop(&mut self) {
        DYNAMIC_CORRECTIONS_OFF.store(false, Ordering::Relaxed);
    }
}

/// #3310's skew formaldehyde SA3 at β = 3: every QD state, SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn dynamically_weighted_states_at_beta_3_are_the_differences() {
    states_reach_the_differences("qd_nevpt2_dw_gradient_3", dw_case(3.0));
}

/// At β = 10: every QD state, SC and PC; then the control, q and u
/// dropped (`fb_steps::DYNAMIC_CORRECTIONS_OFF`, the layer's switch) over
/// the CASSCF the first run converged, each state's d · ∇E_K missing the
/// reference by more than its bar (the module's "With dynamic weights").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn dynamically_weighted_states_at_beta_10_are_the_differences_and_the_control_misses() {
    let casscf = states_reach_the_differences("qd_nevpt2_dw_gradient_10", dw_case(10.0));
    let (json, case) = dw_case(10.0);
    let direction = doubles(&json["direction"]);
    let base = common::fresh_output("qd_nevpt2_dw_gradient_control");
    let _off = CorrectionsOff::set();
    for contraction in ["sc", "pc"] {
        for (k, want) in case[contraction]["gradient"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let label = format!("the control, β = 10 {contraction} state {k}");
            let output = base.join(format!("{contraction}_{k}"));
            let config = reference_config(
                (&json, &case),
                (contraction, k),
                &base.join("geometry"),
                (Some(&casscf), &output),
            );
            let ran = run(config, Backing::Real).expect("the control's run");
            let gate = ran.plan.output(Nevpt2ResponseStep).asymmetry();
            let g = ran.plan.output(CasscfGradientStep).total().to_vec();
            println!("{label}: the gate's blocks {gate:?}, past 1e-8 unrefused");
            let got: f64 = g.iter().zip(&direction).map(|(a, b)| a * b).sum();
            let bar = GRADIENT_BAR.max(2.0 * want["error_estimate"].as_f64().unwrap());
            let miss = (got - want["directional"].as_f64().unwrap()).abs();
            println!("{label}: |d| {miss:.3e} against the bar {bar:.1e}");
            assert!(
                miss > bar,
                "{label}: q and u dropped, it is within {miss:e}"
            );
        }
    }
}

/// #3761's open-shell doublet, the skew water cation's CAS(5,4) at N_α =
/// 3, N_β = 2 from its ROHF: its one root's SC and PC gradients
/// (`ss`).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn doublet_one_root_sc_and_pc_are_the_differences() {
    states_reach_the_differences("nevpt2_gradient_open_shell_ss", open_shell_case("ss"));
}

/// The same doublet's SA3 at equal weights: every QD state, SC and PC
/// (`qd`).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn doublet_sa3_states_are_the_differences() {
    states_reach_the_differences("nevpt2_gradient_open_shell_qd", open_shell_case("qd"));
}
