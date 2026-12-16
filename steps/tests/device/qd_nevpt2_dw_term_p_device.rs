//! A QD state's term (ii), term_P, at dynamic weights against a
//! displaced-geometry difference of H_eff (tier 4, `docs/nevpt2_hessian.md`,
//! "Dynamic weights", "The bars"), on **`h2co_skew_ccpvdz_sa3_dw`**:
//! `h2co_skew_ccpvdz_sa3` at `[casscf] dynamic_weights_beta = 3` (#3310's
//! case), SC, QD state 0 (#4230).
//!
//! **What is differenced** is `qd_nevpt2_term_p_device.rs`'s f(t) =
//! λ_P(H_eff(R + t v)) − R_Pᵀ D H_eff(R + t v) D R_P at the centre's R_P,
//! with the weights following the geometry: Eq. `qd-hess` holds for any
//! smooth symmetric H_eff(R), so f''(0) = vᵀ term_P v with h_PQ the
//! dynamically weighted couplings. The direction v is that file's, the
//! fixed-weight couplings' as committed, so it rests on no run of this
//! tree; the gauge D is fixed on the host the same way, from the values.
//!
//! **The bars**, by analysis, one run:
//! - **The step**, h = 2⁻¹¹ bohr, not that file's 2⁻⁸: at dynamic weights
//!   the couplings H_eff_PQ bend on a scale of about 0.01 bohr, so f's
//!   higher derivatives are large (an exact fit of f's even part at 2⁻⁸,
//!   2⁻⁷ and 2⁻⁶ gave f⁽⁴⁾ ≈ 20 and f⁽⁶⁾ ≈ −1.5e6 for f'' ≈ −0.0136), and
//!   the five-point values at 2⁻⁸ and 2⁻⁷ were 5.6e-5 apart, at 2⁻¹⁰ and
//!   2⁻⁹ 7.9e-7; each displaced run is deterministic to 1e-16 (a CASSCF
//!   100 times tighter, and an unscreened ERI, moved nothing). Under h⁴
//!   the truncation at 2⁻¹¹ is about 3e-9. The noise is f's rounding,
//!   about 1.4e-14 a point at the eigenvalue's −114 Eh, which the stencil
//!   takes as about 23 × 1.4e-14 / 12 h², 1.1e-7, f(0) taken as its exact
//!   0. Taken on the gfx1200: the values at h and 2h 6.3e-8 apart, within
//!   half the bar as the generator asserts.
//! - **term_P along v within `BAR`**, 1e-6 Eh/bohr², the issue's: about
//!   7e-5 of vᵀ term_P v, −1.36e-2 Eh/bohr². The fixed-weight couplings'
//!   closed form is 7.3e-4 away, so the dynamically weighted path is what
//!   meets it.
//! - **The guard**: H_eff's eigenvalues at the centre within `GUARD`,
//!   1e-8 hartree, each run converged to about 1e-10.
//!
//! **The plan.** `[hessian]` at dynamic weights beside `[nevpt2]
//! quasi_degenerate` is budgeted under SC (#4158) and refused under PC,
//! naming #3371, and the case holds both on a dry budget first, in the
//! gate. The check then plans the chain to `nevpt2_eigenvector_response`
//! alone by hand ([`to_term_ii`]), its term (ii) the subject.
//!
//! The check, `dynamic_term_p_is_the_second_difference_of_the_eigenvalue_less_e_at_fixed_w`,
//! is slow (`docs/testing.md`, "Slow cases") past its dry refusal; the
//! generator, `writes_the_difference_references`, is seven energy chains.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;
use crate::qd_nevpt2_term_p_device as term_p;

use std::path::Path;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Dag, Executor, Plan};
use fb_steps::{
    CasscfStep, Config, CoreHamiltonianStep, EriStep, GuessStep, MainBus, MetricStep,
    Nevpt2EigenvectorResponseStep, OrthogonalizerStep, OverlapStep, ScfStep, run,
};

use common::{fast_tests, fd};
use term_p::{GUARD, STATE};

const TEST: &str = "qd_nevpt2_dw_term_p_device";
/// The step the reference was taken at, h = 2⁻¹¹ bohr; no random Γ and
/// no seeded direction (0s): the direction is `qd_nevpt2_term_p_device`'s.
const TAKEN: fd::Taken = fd::Taken {
    h: 0.000_488_281_25,
    seed: 0,
    directions: [0, 0],
};
/// `[casscf] dynamic_weights_beta`.
const BETA: f64 = 3.0;
/// The case.
const CASE: &str = "h2co_skew_ccpvdz_sa3_dw";

/// `qd_nevpt2_term_p_device.rs`'s config at β = [`BETA`].
fn config(extra: &str, xyz: Option<&Path>, input: Option<&Path>, output: &Path) -> Config {
    let mut config = term_p::config(extra, xyz, input, output);
    config.options_mut::<CasscfStep>().dynamic_weights_beta = Some(BETA);
    config
}

/// The chain to `nevpt2_eigenvector_response` of `config`, planned by
/// hand and run in its output directory, made as `run` makes it: the
/// SCF's, the CASSCF's and the step.
// FULL CHAIN: the case's geometry has no committed run directory, and
// the CASSCF it reads is the reference's, which none holds.
fn to_term_ii(config: Config) -> Plan<MainBus> {
    let threads = config.resources.host_task_threads + config.resources.devices.len();
    let executor = Executor::new(threads);
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(CasscfStep)
        .add(Nevpt2EigenvectorResponseStep);
    let output = config.output.clone();
    let bus = MainBus::setup(config, Backing::Real).expect("the chain's setup");
    if let Some(output) = output {
        std::fs::create_dir_all(output).expect("the chain's output directory");
    }
    let plan = dag.build(bus).expect("the chain's plan");
    plan.budget(&executor).expect("the chain's budget");
    plan.execute(&executor).expect("the chain's run");
    plan
}

/// The dynamically weighted SC-QD Hessian budgeted on a dry budget and
/// the PC-QD one refused naming #3371; then term_P of QD state [`STATE`] at β = [`BETA`] along the
/// direction against the committed five-point difference of E_P − 𝓔[W]
/// at fixed W, after the guard on H_eff's eigenvalues.
/// Slow (#4230): past the refusal, one cc-pVDZ chain to the step at
/// dynamic weights (`docs/testing.md`, "Slow cases");
/// `nevpt2_hessian_device.rs`'s
/// `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn dynamic_term_p_is_the_second_difference_of_the_eigenvalue_less_e_at_fixed_w() {
    let base = common::fresh_output(TEST);
    let extra = format!("[hessian]\nroot = {STATE}\n");
    run(config(&extra, None, None, &base), Backing::Dry)
        .expect("the dynamically weighted SC-QD Hessian is budgeted");
    let mut pc = config(&extra, None, None, &base);
    pc.options_mut::<fb_steps::Nevpt2Step>().contraction = fb_steps::Contraction::Pc;
    let Err(error) = run(pc, Backing::Dry) else {
        panic!("the dynamically weighted PC-QD Hessian is refused");
    };
    println!("{CASE}: PC's [hessian] refused: {error}");
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(error.to_string().contains("#3371"), "{error}");
    if fast_tests() {
        return;
    }
    let reference = fd::read(TEST, &TAKEN, "sc");
    // FULL CHAIN: the case's geometry has no committed run directory, and
    // the CASSCF it reads is the reference's, which none holds.
    let started = std::time::Instant::now();
    let plan = to_term_ii(config(&extra, None, None, &base));
    let out = plan.output(Nevpt2EigenvectorResponseStep);
    println!("{CASE}: ran in {:.1} s", started.elapsed().as_secs_f64());
    let moved_by = fd::guard(TEST, &reference, out.spectrum().0, GUARD);
    term_p::compare(CASE, out.term(), &reference, moved_by);
}

/// The generator (`docs/testing.md`, "Finite-difference references are
/// generated, not recomputed"): `qd_nevpt2_term_p_device.rs`'s
/// differences at β = [`BETA`], written to
/// `tests/data/qd_nevpt2_dw_term_p_device_fd.json`. It runs only under
/// `FB_WRITE_FD_REFERENCES=1` (`fd::command`); otherwise it returns at
/// once, so no gate takes a difference.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    term_p::differences((TEST, &TAKEN), config);
}
