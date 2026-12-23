//! `[casscf] response_solve = "coupled"` beside `[nevpt2]
//! quasi_degenerate` on a card (tier 4, `docs/nevpt2_gradient.md`, "The
//! Z-vector's right-hand sides"; `docs/casscf_gradient.md`, "Config"):
//! `nevpt2_response`'s QD Lagrangians by the coupled solve, the cases of
//! `qd_nevpt2_gradient_device.rs` and `qd_nevpt2_nac_device.rs` beside
//! their block-solve runs, on `fb-mcscf`'s carried `h8_ring_sto3g_sa3`
//! (three roots, equal, one core orbital), SC, against the same
//! Richardson values at the same bars, the SCF and the CASSCF loaded from
//! its run directory (`common::loaded`).
//!
//! **The bars, by analysis, one run**, the block solve's cases' own: the
//! coupled solve holds each column's unreduced residual to the same
//! tolerance (`fb_mcscf::coupled`, step 4).
//! - **State 0's gradient**: every directional value within max(1e-6,
//!   twice the reference's error bar) hartree/bohr, the state's energy
//!   H_eff's lowest eigenvalue at 1e-7 hartree and the CASSCF's roots the
//!   reference's at 1e-7 first; the Z-vector's residual under `[casscf]
//!   response_tolerance` and the gate's six blocks under 1e-8.
//! - **Pair (0, 1)'s coupling, `pieces = false`**, h_PQ's column folded
//!   with d^CAS + d^PT2's, the carried step's setting: the whole coupling
//!   along each of `brute_force/`'s directions and over every Cartesian
//!   component within max(1e-6, twice its error bar), up to the sign
//!   s_P s_Q read off the values; each solve's residual under its
//!   tolerance.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::marker::PhantomData;
use std::path::Path;

use fb_core_gpu::budget::Backing;
use fb_steps::{
    Casscf, CasscfStep, Config, Gradient, Nac, Nevpt2, Nevpt2ResponseStep, ResponseSolve, run,
};

/// A compared value's least bar against the Richardson references,
/// hartree/bohr.
const BAR: f64 = 1e-6;
/// The gate's bar.
const GATE: f64 = 1e-8;
/// The state's energy and the CASSCF's roots against the reference's,
/// hartree.
const ENERGY_BAR: f64 = 1e-7;
/// The case both references carry.
const RING: &str = "h8_ring_sto3g_sa3";

/// `fb-mcscf`'s carried reference `dir/<RING>.json`.
fn reference(dir: &str) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data")
        .join(dir)
        .join(format!("{RING}.json"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The doubles of a JSON array, flattened.
fn doubles(value: &serde_json::Value) -> Vec<f64> {
    match value {
        serde_json::Value::Array(items) => items.iter().flat_map(doubles).collect(),
        x => Vec::from([x.as_f64().unwrap()]),
    }
}

/// The ring's fragment's tables from `[casscf]` on, SC, with `extra`
/// after its `[nevpt2]` table.
fn tables(extra: &str) -> String {
    let text =
        std::fs::read_to_string(common::data(&format!("nevpt2_gradient/{RING}.toml"))).unwrap();
    format!(
        "{}contraction = \"sc\"\n{extra}",
        common::from_casscf(&text)
    )
}

/// `config` with the coupled solve, writing nothing.
fn coupled(mut config: Config) -> Config {
    config.options_mut::<CasscfStep>().response_solve = ResponseSolve::Coupled;
    config.output = None;
    config
}

/// `got` against `want` within max([`BAR`], twice `error_bar`).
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

/// `got`'s CASSCF roots against `want` at [`ENERGY_BAR`].
fn roots_are(got: &[f64], want: &[f64]) {
    println!("{RING}: the CASSCF's roots {got:?} against {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= ENERGY_BAR, "a CASSCF root at {g}, not {w}");
    }
}

/// QD state 0's SC gradient by the coupled solve against the Richardson
/// values.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h8_ring_state_by_the_coupled_solve_is_the_richardson_values() {
    let json = reference("qd_nevpt2_gradient");
    let config = coupled(common::loaded(RING, &tables("[gradient]\nroot = 0\n")));
    let tolerance = config.options::<CasscfStep>().response_tolerance;
    let ran = run(config, Backing::Real).expect("the gradient's run");
    let response = ran.plan.output(Nevpt2ResponseStep);
    let (residual, products) = response.residual(0);
    println!(
        "{RING} sc state 0: residual {residual:.3e} in {products} coupled products, gate {:?}",
        response.asymmetry(0)
    );
    assert!(residual <= tolerance, "the residual {residual:e}");
    for (b, block) in response.asymmetry(0).iter().enumerate() {
        assert!(*block < GATE, "gate block {b} at {block:e}");
    }
    drop(response);
    roots_are(
        ran.plan.output(CasscfStep).energies(),
        &doubles(&json["reference"]["casscf_energies"]),
    );
    let out = ran.plan.output(Gradient::<Casscf>(PhantomData));
    let energy = out.casscf().expect("the CASSCF's record").energy(0);
    let eigenvalue = doubles(&json["reference"]["sc_energies"])[0];
    let miss = (energy - eigenvalue).abs();
    println!("{RING} sc state 0: E {energy:.10} against {eigenvalue:.10}, |d| {miss:.1e}");
    assert!(miss <= ENERGY_BAR, "E off by {miss:e}");
    let want = &json["directional"]["sc"][0];
    for (d, u) in json["directions"].as_array().unwrap().iter().enumerate() {
        within(
            &format!("{RING} sc state 0 direction {d}"),
            along(out.total(), &doubles(u)),
            want["richardson"][d].as_f64().unwrap(),
            want["error_bar"][d].as_f64().unwrap(),
        );
    }
}

/// Pair (0, 1)'s folded SC coupling by the coupled solve against the
/// brute force's whole coupling.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h8_ring_folded_coupling_by_the_coupled_solve_is_the_brute_force() {
    let brute = reference("qd_nevpt2_nac/brute_force");
    let tables = tables("[nac]\nstates = [0, 1]\npieces = false\n");
    let config = coupled(common::loaded(RING, &tables));
    let tolerance = config.options::<CasscfStep>().response_tolerance;
    let ran = run(config, Backing::Real).expect("the coupling's run");
    roots_are(
        ran.plan.output(CasscfStep).energies(),
        &doubles(&brute["reference"]["casci_energies"]),
    );
    let out = ran.plan.output(Nac::<Nevpt2>(PhantomData));
    let record = out.nevpt2().expect("NEVPT2's record");
    println!("{RING} sc <0|d1>: residuals {:?}", record.residuals());
    for (k, r) in record.residuals().iter().enumerate() {
        assert!(*r <= tolerance, "solve {k}'s residual {r:e}");
    }
    let total = out.total();
    let (at, full) = (0, &brute["full"]["sc"]["total"]);
    let mut compared: Vec<(String, f64, f64, f64)> = (0..total.len())
        .map(|c| {
            let w = &full[c];
            (
                format!("total component {c}"),
                total[c],
                w["richardson"][at].as_f64().unwrap(),
                w["error_bar"][at].as_f64().unwrap(),
            )
        })
        .collect();
    let directional = &brute["directional"]["sc"]["total"];
    for (d, u) in brute["directions"].as_array().unwrap().iter().enumerate() {
        let w = &directional[d];
        compared.push((
            format!("total direction {d}"),
            along(total, &doubles(u)),
            w["richardson"][at].as_f64().unwrap(),
            w["error_bar"][at].as_f64().unwrap(),
        ));
    }
    let sign = compared
        .iter()
        .map(|(_, g, w, _)| g * w)
        .sum::<f64>()
        .signum();
    println!("{RING} sc <0|d1>: s_P s_Q = {sign}");
    for (term, g, w, e) in &compared {
        within(&format!("{RING} sc <0|d1> {term}"), sign * g, *w, *e);
    }
}
