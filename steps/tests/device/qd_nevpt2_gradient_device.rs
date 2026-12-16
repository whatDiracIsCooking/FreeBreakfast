//! A QD-NEVPT2 state's gradient on a card (tier 4,
//! `docs/nevpt2_gradient.md`, "The QD functional and its Lagrangian",
//! "Steps"): `[gradient] root = K` beside `[nevpt2] quasi_degenerate`
//! from the config, SC and PC at fixed weights, every QD state of
//! `fb-mcscf`'s carried `qd_nevpt2_gradient/` case (the data README's
//! "`qd_nevpt2_gradient/`") `h8_ring_sto3g_sa3` (three roots, equal, one
//! core orbital) against its directional Richardson values: the fixed
//! weights' one chain run. `h6_631g_sa2`, `h2co_ccpvdz_sa2_weighted` and
//! `h2co_skew_ccpvdz_sa3`, and this ring's numbers, are `fb-mcscf`'s
//! (`tests/device/nevpt2_qd_device.rs`, from the crate's functions over
//! committed SCF orbitals, #3684).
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
//! **With a frozen core**, `h2co_skew_ccpvdz_sa3` at `frozen_core =
//! true` (its C and O 1s) against its generated difference is
//! `fb-mcscf`'s (`tests/device/nevpt2_qd_device.rs`, over `scf.json`'s
//! `h2co_skew_ccpvdz`, #3794).
//!
//! **With dynamic weights**, #3310's `h2co_skew_ccpvdz_sa3_dw` at β = 3
//! and β = 10 and the control that drops q and u are `fb-mcscf`'s
//! (`tests/device/nevpt2_qd_device.rs`, over `scf.json`'s
//! `h2co_skew_ccpvdz`, #3795).
//!
//! **What `nevpt2_response` keeps with dynamic weights**, every root's
//! solve and the weight terms p, a, q and u, is
//! [`dynamic_weights_keep_each_roots_solve_and_the_weight_terms`]'s, on
//! the same case at β = 3, a slow case.
//!
//! **Open shells** (`docs/nevpt2_gradient.md`, "Open shells"): #3761's
//! doublet's one root and SA3 are `fb-mcscf`'s
//! (`tests/device/nevpt2_qd_device.rs`, over `scf.json`'s
//! `water_cation_skew_sto3g`, #3796).
//!
//! The CASSCF of a case is converged once, by the first run, and loaded
//! from its files by every other state and contraction; **its roots'
//! energies are the reference's at 1e-7 hartree** first, since a state
//! average has more than one stationary point and the gradient is only
//! the reference's at the reference's.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::marker::PhantomData;
use std::path::{Path, PathBuf};

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::Backing;
use fb_steps::{Casscf, CasscfStep, Config, Gradient, Nevpt2ResponseStep, run};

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
    let out = ran.plan.output(Gradient::<Casscf>(PhantomData));
    let energy = out.casscf().expect("the CASSCF's record").energy();
    (roots, energy, out.total().to_vec())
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

/// Every QD state of case `name`, at each of its contractions: the run
/// from the config
/// ([`state_gradient`]), the CASSCF's roots and the state's energy
/// against the reference's at [`ENERGY_BAR`], each directional value
/// against the case's Richardson value at max([`GRADIENT_BAR`], twice its
/// error bar), and the gradient's rigid sums ([`rigid`]).
// FULL CHAIN: the cases' geometries have no committed run directory, and
// the CASSCF each reads is the gradient's reference, which none holds; the
// first state's run converges it and every other loads it.
fn every_state_reaches_the_richardson_values(name: &str) {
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

/// The H₈ ring in STO-3G, three roots at equal weights, one core orbital.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the fixed-weight QD gradient's one chain run (#3684); its
// numbers are `fb-mcscf`'s.
fn h8_ring_sa3_states_are_the_richardson_values() {
    every_state_reaches_the_richardson_values("h8_ring_sto3g_sa3");
}

/// Water's SA-2 CAS(4,4) over `active` [2, 3, 5, 6] at C₂ᵥ (`h2o.xyz`,
/// cc-pVDZ / cc-pVDZ-JKFIT, from the RHF), at (0.5, 0.5) and at
/// (0.7, 0.3) (#3579): the CASSCF converges to a saddle point of the
/// averaged energy (#3404), H̃ negative along a rotation that breaks the
/// mirror exchanging the H atoms, and QD state 0's SC gradient is refused
/// by the block solve's probe column, a `Divergence` naming it, before
/// any column is solved (`docs/nevpt2_gradient.md`, "The Z-vector's
/// right-hand sides").
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the refusal is the response's, after the run's own CASSCF
// reaches the saddle; no committed run directory holds one.
fn a_saddle_of_the_state_average_refuses_the_qd_gradient() {
    for weights in ["0.5, 0.5", "0.7, 0.3"] {
        let config = common::chain_with(
            "h2o.xyz",
            &format!(
                "[casscf]\nncas = 4\nnelecas = 4\nactive = [2, 3, 5, 6]\nnroots = 2\n\
                 weights = [{weights}]\nconv_tol_grad = 1e-8\n[nevpt2]\ncontraction = \"sc\"\n\
                 quasi_degenerate = true\n[gradient]\nroot = 0\n"
            ),
        );
        let Err(e) = run(config, Backing::Real) else {
            panic!("({weights}): the saddle's QD gradient ran");
        };
        println!("({weights}) refused: {}", e.message);
        assert_eq!(e.kind, ErrorKind::Divergence, "({weights}): {}", e.message);
        assert!(
            e.message.contains("probe column"),
            "({weights}): {}",
            e.message
        );
    }
}

/// The largest |x| over `terms`, the scale a sum of them is held against.
fn largest(terms: impl IntoIterator<Item = f64>) -> f64 {
    terms.into_iter().fold(0.0, |m, t| m.max(t.abs()))
}

/// What `nevpt2_response` keeps of its dynamic weights
/// (`docs/nevpt2_hessian.md`, "Steps"), one run of
/// `h2co_skew_ccpvdz_sa3` at `[casscf] dynamic_weights_beta = 3` (#3310's
/// `h2co_skew_ccpvdz_sa3_dw`), QD state 0's PC gradient, the step's files
/// written. What the step keeps comes from two places, the roots' solves
/// and the Lagrangian, and their one identity is rebuilt on the host, so
/// its bar is rounding's, not a solve's:
///
/// - a = Gᵀ Z, from the kept g_r and the Lagrangian's Z, within 1e-10 of
///   its largest term (a pair's |g_r,i Z_i|);
/// - q and u each sum to 0 within 1e-12: W′'s rows sum to 0;
/// - M = Gᵀ Y, Y_s = −z_s over the kept per-root solves, reported, not
///   gated: its asymmetry is the per-root solves' tolerance's;
/// - the four `nevpt2_roots_*.npy` files and the record's `dynamic`
///   hold what the `Output` does, bit for bit.
///
/// q = W′ᵀ p and u = W′ᵀ a are the Lagrangian's own, `fb-mcscf`'s to hold
/// (a step's test calls no crate); ẇ's sum is the Hessian's (#4158). A
/// slow case, which returns at once
/// under `FREE_BREAKFAST_FAST_TESTS` (`docs/testing.md`, "Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the case's geometry has no committed run directory, and
// what is kept is the dynamically weighted Lagrangian's, which only the
// chain's own CASSCF at β reaches.
fn dynamic_weights_keep_each_roots_solve_and_the_weight_terms() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let name = "h2co_skew_ccpvdz_sa3";
    let output = common::fresh_output("qd_nevpt2_gradient_dw_kept");
    let extra = "[gradient]\nroot = 0\n[nevpt2_response]\nwrite = true\n";
    let mut config = config(name, extra, (None, &output));
    config.options_mut::<CasscfStep>().dynamic_weights_beta = Some(3.0);
    let ran = run(config, Backing::Real).expect("the gradient's run");
    let response = ran.plan.output(Nevpt2ResponseStep);
    let [z_o, z_c, theta, g] = response.roots();
    let [p, a, q, u] = response.weight_terms();
    let n = p.len();
    let count = g.len() / n;
    assert!(count > 0 && z_o.len() == n * count && theta.len() == n * n * (n - 1) / 2);
    assert!(z_c.len() % (n * n) == 0 && [p, a, q, u].iter().all(|x| x.len() == n));
    let z = common::download(0, response.multipliers().0);
    let mut worst = 0.0_f64;
    for r in 0..n {
        let g_r = &g[r * count..(r + 1) * count];
        let terms = || g_r.iter().zip(&z).map(|(g, z)| g * z);
        worst = worst.max((terms().sum::<f64>() - a[r]).abs() / largest(terms()));
    }
    let sums = [q.iter().sum::<f64>(), u.iter().sum::<f64>()];
    let m = |r: usize, s: usize| -> f64 {
        let (g_r, z_s) = (&g[r * count..][..count], &z_o[s * count..][..count]);
        -g_r.iter().zip(z_s).map(|(g, z)| g * z).sum::<f64>()
    };
    let asymmetry = largest(
        (0..n)
            .flat_map(|r| (0..r).map(move |s| (r, s)))
            .map(|(r, s)| (m(r, s) - m(s, r)) / m(r, s).abs().max(m(s, r).abs())),
    );
    println!(
        "dw kept: p {p:?}, a {a:?}, q {q:?}, u {u:?}; a = Gᵀ Z at {worst:.2e} of its largest \
         term; Σ q, Σ u = {:.2e}, {:.2e}; M = Gᵀ Y's relative asymmetry {asymmetry:.2e} \
         (reported)",
        sums[0], sums[1]
    );
    assert!(worst <= 1e-10, "a = Gᵀ Z at {worst:e} of its largest term");
    for (sum, what) in sums.iter().zip(["q", "u"]) {
        assert!(sum.abs() <= 1e-12, "{what} sums to {sum:e}");
    }
    let names = [
        "nevpt2_roots_z_orbital.npy",
        "nevpt2_roots_z_ci.npy",
        "nevpt2_roots_z_theta.npy",
        "nevpt2_roots_gradient.npy",
    ];
    for (file, kept) in names.into_iter().zip(response.roots()) {
        let read = fb_io::npy::read_npy(&output.join(file)).unwrap();
        assert!(read.data == kept, "{file} is not the Output's");
    }
    let record: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(output.join("nevpt2_response.json")).unwrap(),
    )
    .unwrap();
    for (key, kept) in ["p", "a", "q", "u"].into_iter().zip([p, a, q, u]) {
        assert!(
            doubles(&record["dynamic"][key]) == kept,
            "the record's {key} is not the Output's"
        );
    }
}
