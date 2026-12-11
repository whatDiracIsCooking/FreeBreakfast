//! `nevpt2_response` on a card (tier 4): `[gradient]` beside `[nevpt2]`
//! from the config on `h2o_skew_ccpvdz` (`tests/data/nevpt2_gradient/`'s
//! fragment, `fb-mcscf`'s `nevpt2_gradient.json` case: skewed water,
//! cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,4) over `[2, 3, 5, 6]`), SC and PC; the
//! gradients against `nevpt2_gradient.json`'s Richardson values, and with
//! the O 1s frozen against `nevpt2_gradient_frozen_core.json`'s; and the
//! step's files' round trip (`docs/step_files.md`, "The round-trip
//! tests").
//!
//! **The bars, by analysis, one run** (`docs/nevpt2_gradient.md`, "The
//! bars"):
//! - **The Z-vector's true residual at or under `[casscf]
//!   response_tolerance`**, its default 1e-10: the solve's own stopping
//!   rule, re-measured unreduced.
//! - **The gate's six blocks under 1e-8**: the Z-vector's 1e-10 through
//!   ‖∂g‖ (the page's row).
//! - **E_corr the `[nevpt2]` energy step's at 1e-10 hartree**, over the
//!   same CASSCF, loaded from the gradient run's files: the two compute
//!   the same functional at the same orbitals, the energy step's
//!   canonicalization over the root's own Fock being the CASSCF's own at
//!   one root, with ε the Fock's diagonal against its eigenvalues, equal
//!   to the canonicalization's error, a few ε ‖F‖; and the walks' sums in
//!   another order, ~1e-13.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::path::Path;

use fb_core_gpu::budget::Backing;
use fb_steps::{CasscfGradientStep, CasscfStep, Config, Nevpt2ResponseStep, Nevpt2Step, run};

/// A gradient component's bar against the Richardson references,
/// hartree/bohr (the module's "The bars").
const GRADIENT_BAR: f64 = 1e-6;
/// A gradient's sum over the atoms, translation invariance.
const TRANSLATION_BAR: f64 = 1e-8;
/// The gate's bar.
const GATE: f64 = 1e-8;
/// E_corr against the energy step's, hartree.
const ENERGY_BAR: f64 = 1e-10;

/// The fragment `h2o_skew_ccpvdz.toml` with `extra` after its `[nevpt2]`
/// line; writing into `output`, and with `input` the CASSCF loaded from
/// it.
// FULL CHAIN: the case's geometry has no committed run directory, and the
// CASSCF it reads is the step's reference, which none holds.
fn config(extra: &str, (input, output): (Option<&Path>, &Path)) -> Config {
    let dir = common::data("nevpt2_gradient");
    let text = std::fs::read_to_string(dir.join("h2o_skew_ccpvdz.toml")).unwrap();
    let mut config = Config::parse(&format!("{text}{extra}"), &dir).unwrap();
    if input.is_some() {
        config.options_mut::<CasscfStep>().load = true;
    }
    config.input = input.map(Path::to_path_buf);
    config.output = Some(output.to_path_buf());
    config
}

/// SC and PC: the run completes, the Z-vector's residual is under the
/// tolerance, the gate under 1e-8, and E_corr the energy step's over the
/// same CASSCF.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the case's geometry has no committed run directory, and the
// CASSCF it reads is the step's reference, which none holds.
fn the_lagrangian_solves_passes_its_gate_and_its_energy_is_nevpt2s() {
    for contraction in ["sc", "pc"] {
        let base = common::fresh_output(&format!("nevpt2_gradient_{contraction}"));
        let keys = format!("contraction = \"{contraction}\"\n");
        let gradient = base.join("gradient");
        let first = config(&format!("{keys}[gradient]\n"), (None, &gradient));
        let tolerance = first.options::<CasscfStep>().response_tolerance;
        let ran = run(first, Backing::Real).expect("the gradient's run");
        let out = ran.plan.output(Nevpt2ResponseStep);
        let (residual, products) = out.residual();
        println!(
            "{contraction}: E_corr {:.12}, residual {residual:.3e} in {products} products, \
             gate {:?}, z^c {:?}",
            out.correlation_energy(),
            out.asymmetry(),
            out.inactive()
        );
        assert!(
            residual <= tolerance,
            "{contraction}: residual {residual:e}"
        );
        assert!(products > 0, "{contraction}: no product of H̃");
        for (k, block) in out.asymmetry().iter().enumerate() {
            assert!(*block < GATE, "{contraction}: gate block {k} at {block:e}");
        }
        let e_corr = out.correlation_energy();
        drop(out);
        drop(ran);
        let energy = run(
            config(&keys, (Some(&gradient), &base.join("energy"))),
            Backing::Real,
        )
        .expect("the energy's run");
        let want = energy.plan.output(Nevpt2Step).correlation_energies()[0];
        let miss = (e_corr - want).abs();
        println!("{contraction}: E_corr against [nevpt2]'s {want:.12}, |d| {miss:.1e}");
        assert!(miss <= ENERGY_BAR, "{contraction}: |d| = {miss:e}");
    }
}

/// Case `name` of `fb-mcscf`'s `nevpt2_gradient/<file>`, its fragment run
/// with `[gradient]` at `contraction` and `[nevpt2] frozen_core` at the
/// case's `frozen_core` (0 where it has none): `casscf_gradient`'s total
/// against the case's Richardson value of the contraction's energy, every
/// component at [`GRADIENT_BAR`], and its sum over atoms at
/// [`TRANSLATION_BAR`]. With a frozen core, z^c's frozen–correlated block
/// is not zero: the pairs past the frozen orbitals are divided too.
// FULL CHAIN: the cases' geometries have no committed run directory, and
// the CASSCF they read is the gradient's reference, which none holds.
fn reaches_the_richardson_values(file: &str, name: &str, contraction: &str) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data/nevpt2_gradient")
        .join(file);
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = (json["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .expect("the case");
    let frozen = case["frozen_core"].as_u64().unwrap_or(0);
    let want: Vec<f64> = (case["gradients"][contraction]["richardson"]
        .as_array()
        .unwrap())
    .iter()
    .flat_map(|row| row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
    .collect();
    let dir = common::data("nevpt2_gradient");
    let text = std::fs::read_to_string(dir.join(format!("{name}.toml"))).unwrap();
    // With a frozen core, `nevpt2_response` writes z^c for the check below.
    let write = if frozen > 0 {
        "[nevpt2_response]\nwrite = true\n"
    } else {
        ""
    };
    let text = format!(
        "{text}contraction = \"{contraction}\"\nfrozen_core = {frozen}\n[gradient]\n{write}"
    );
    let mut config = Config::parse(&text, &dir).unwrap();
    let output = (frozen > 0)
        .then(|| common::fresh_output(&format!("nevpt2_gradient_frozen_{contraction}")));
    config.output.clone_from(&output);
    let ran = run(config, Backing::Real).expect("the gradient's run");
    let got = ran.plan.output(CasscfGradientStep).total().to_vec();
    assert_eq!(got.len(), want.len(), "{name}: an atom's three components");
    let mut worst = (0.0_f64, 0);
    for (k, (g, w)) in got.iter().zip(&want).enumerate() {
        let miss = (g - w).abs();
        println!(
            "{name} {contraction} [{}][{}]: {g:.10} against {w:.10}, |d| {miss:.1e}",
            k / 3,
            k % 3
        );
        if miss > worst.0 {
            worst = (miss, k);
        }
    }
    let bar = &case["gradients"][contraction]["error_bar"];
    println!(
        "{name} {contraction}: worst |d| {:.2e} at {}, the reference's error bar {bar}",
        worst.0, worst.1
    );
    assert!(
        worst.0 <= GRADIENT_BAR,
        "{name} {contraction}: |d| = {:e} at component {}",
        worst.0,
        worst.1
    );
    for axis in 0..3 {
        let sum: f64 = got.iter().skip(axis).step_by(3).sum();
        assert!(
            sum.abs() <= TRANSLATION_BAR,
            "{name} {contraction}: axis {axis} sums to {sum:e}"
        );
    }
    if let Some(output) = output {
        let zc = fb_io::npy::read_npy(&output.join("nevpt2_inactive.npy")).unwrap();
        let (n, nf) = (zc.shape[0], usize::try_from(frozen).unwrap());
        let ncore = case["ncore"].as_u64().unwrap();
        let block = (0..nf)
            .flat_map(|i| (nf..usize::try_from(ncore).unwrap()).map(move |j| (i, j)))
            .map(|(i, j)| zc.data[i + j * n].abs())
            .fold(0.0, f64::max);
        println!("{name} {contraction}: z^c's frozen–correlated block reaches {block:.3e}");
        assert!(
            block > 0.0,
            "{name} {contraction}: z^c skips the frozen pairs"
        );
    }
}

/// Skewed water's SC and PC gradients.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_sc_and_pc_gradients_are_the_richardson_values() {
    for contraction in ["sc", "pc"] {
        reaches_the_richardson_values("nevpt2_gradient.json", "h2o_skew_ccpvdz", contraction);
    }
}

/// Formaldehyde's SC and PC gradients, CAS(6,6) at its C₂ᵥ geometry.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn formaldehyde_sc_and_pc_gradients_are_the_richardson_values() {
    for contraction in ["sc", "pc"] {
        reaches_the_richardson_values("nevpt2_gradient.json", "h2co_ccpvdz", contraction);
    }
}

/// Skewed water's SC and PC gradients with its O 1s frozen (`frozen_core
/// = 1`, what `true` resolves to), against
/// `nevpt2_gradient_frozen_core.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_sc_and_pc_gradients_with_a_frozen_core_are_the_richardson_values() {
    for contraction in ["sc", "pc"] {
        reaches_the_richardson_values(
            "nevpt2_gradient_frozen_core.json",
            "h2o_skew_ccpvdz",
            contraction,
        );
    }
}

/// `nevpt2_response`'s files through [`common::round_trip`] on water's
/// CAS(4,4), SC: the loading run's class energies and diagnostics the
/// writing run's, bitwise, read from its record.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the committed run directories hold the SCF alone, and the
// step reads the CASSCF's solution, which none holds.
fn nevpt2_response_files_round_trip() {
    let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                [eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                [casscf]\nncas = 4\nnelecas = 4\nactive = [2, 3, 5, 6]\n\
                [nevpt2]\ncontraction = \"sc\"\n[gradient]\n[nevpt2_response]\n";
    let files = [
        "nevpt2_response.json",
        "nevpt2_z_orbital.npy",
        "nevpt2_z_ci.npy",
        "nevpt2_inactive.npy",
        "nevpt2_adjoint_h.npy",
        "nevpt2_adjoint_lambda.npy",
        "nevpt2_adjoint_x.npy",
    ];
    let (ran, loaded) =
        common::round_trip::<Nevpt2ResponseStep>(text, Backing::Real, "nevpt2_response", &files);
    let (a, b) = (
        ran.plan.output(Nevpt2ResponseStep),
        loaded.plan.output(Nevpt2ResponseStep),
    );
    assert_eq!(a.class_energies(), b.class_energies());
    assert_eq!(a.correlation_energy(), b.correlation_energy());
    assert_eq!(a.asymmetry(), b.asymmetry());
    assert_eq!(a.adjoint().h_bar, b.adjoint().h_bar);
    assert_eq!(a.adjoint().lambda, b.adjoint().lambda);
}
