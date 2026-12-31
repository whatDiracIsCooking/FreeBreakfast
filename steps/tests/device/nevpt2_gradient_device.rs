//! `nevpt2_response` on a card (tier 4): `[gradient]` beside `[nevpt2]`
//! from the config on `h2o_skew_ccpvdz` (`tests/data/nevpt2_gradient/`'s
//! fragment, `fb-mrpt`'s `nevpt2_gradient.json` case: skewed water,
//! cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,4) over `[2, 3, 5, 6]`), SC and PC,
//! the SCF and the CASSCF loaded from the `h2o_skew_ccpvdz` run
//! directory; and the step's files' round trip
//! (`docs/step_files.md`, "The round-trip tests"). The gradients against
//! the Richardson values, the water's, formaldehyde's and the frozen-core
//! water's, are `fb-mrpt`'s `nevpt2_gradient_device`.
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

use std::path::Path;

use fb_core_gpu::budget::Backing;
use fb_steps::{
    Casscf, CasscfStep, Config, Gradient, Nevpt2ResponseStep, Nevpt2Step, Run, ScfStep, run,
};

use crate::common;

/// The gate's bar.
const GATE: f64 = 1e-8;
/// E_corr against the energy step's, hartree.
const ENERGY_BAR: f64 = 1e-10;

/// The fragment `h2o_skew_ccpvdz.toml` with `extra` after its `[nevpt2]`
/// line, the SCF and the CASSCF loaded from the `h2o_skew_ccpvdz` run
/// directory (`common::loaded`) and written into `output`; with `input`,
/// both loaded from that run instead.
fn config(extra: &str, (input, output): (Option<&Path>, &Path)) -> Config {
    let tables = format!(
        "{}{extra}",
        common::from_casscf(
            &std::fs::read_to_string(common::data("nevpt2_gradient/h2o_skew_ccpvdz.toml")).unwrap()
        )
    );
    let mut config = common::loaded("h2o_skew_ccpvdz", &tables);
    if let Some(input) = input {
        config.input = Some(input.to_path_buf());
    }
    config.options_mut::<ScfStep>().write = Some(true);
    config.options_mut::<CasscfStep>().write = Some(true);
    config.output = Some(output.to_path_buf());
    config
}

/// SC and PC: the run completes, the Z-vector's residual is under the
/// tolerance, the gate under 1e-8, and E_corr the energy step's over the
/// same CASSCF.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_lagrangian_solves_passes_its_gate_and_its_energy_is_nevpt2s() {
    for contraction in ["sc", "pc"] {
        let base = common::fresh_output(&format!("nevpt2_gradient_{contraction}"));
        let keys = format!("contraction = \"{contraction}\"\n");
        let gradient = base.join("gradient");
        let first = config(&format!("{keys}[gradient]\n"), (None, &gradient));
        let tolerance = first.options::<CasscfStep>().response_tolerance;
        let ran = run(first, Backing::Real).expect("the gradient's run");
        assert!(
            ran.loaded("scf") && ran.loaded("casscf"),
            "the SCF and the CASSCF loaded"
        );
        let out = ran.plan.output(Nevpt2ResponseStep);
        let (residual, products) = out.residual(0);
        println!(
            "{contraction}: E_corr {:.12}, residual {residual:.3e} in {products} products, \
             gate {:?}, z^c {:?}",
            out.correlation_energy(0),
            out.asymmetry(0),
            out.inactive(0)
        );
        assert!(
            residual <= tolerance,
            "{contraction}: residual {residual:e}"
        );
        assert!(products > 0, "{contraction}: no product of H̃");
        for (k, block) in out.asymmetry(0).iter().enumerate() {
            assert!(*block < GATE, "{contraction}: gate block {k} at {block:e}");
        }
        let e_corr = out.correlation_energy(0);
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

/// `nevpt2_response`'s files through [`common::round_trip`] on water's
/// CAS(4,4), SC, the CASSCF they were solved at loaded beside them: the
/// loading run's class energies and diagnostics the writing run's, bitwise,
/// read from its record, and its gradient within 1e-10 hartree/bohr, one
/// pass over the same bytes.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, its first run writing what the second reads.
/// Slow: `the_lagrangian_solves_passes_its_gate_and_its_energy_is_nevpt2s` is its fast representative.
fn nevpt2_response_files_round_trip() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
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
    assert_eq!(a.class_energies(0), b.class_energies(0));
    assert_eq!(a.correlation_energy(0), b.correlation_energy(0));
    assert_eq!(a.asymmetry(0), b.asymmetry(0));
    assert_eq!(a.adjoint(0).h_bar, b.adjoint(0).h_bar);
    assert_eq!(a.adjoint(0).lambda.1, b.adjoint(0).lambda.1);
    let gradient = |run: &Run| {
        let step = Gradient::<Casscf>(std::marker::PhantomData);
        run.plan.output(step).total().to_vec()
    };
    let miss = fb_core::testing::max_abs_diff(&gradient(&ran), &gradient(&loaded));
    println!("the gradient past the loaded response: |d| {miss:.1e}");
    assert!(miss <= 1e-10, "|d| = {miss:e}");
}
