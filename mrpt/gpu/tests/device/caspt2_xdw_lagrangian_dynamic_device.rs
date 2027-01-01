//! `fb_mrpt::caspt2::lagrangian`'s Lagrangian of XDW- and RMS-CASPT2's E\[W\]
//! at dynamic weights on GPU 0 (tier 4; `docs/caspt2_gradient.md`, "XDW and
//! RMS", "Dynamic weights", "The bars"), at `common::caspt2_point`'s SA-3 of
//! β = 3, the skew H₂CO, CAS(4,3), cc-pVDZ, the real shift of 0.2, ζ = 50 and
//! ∞.
//!
//! ```text
//! L = E[W] + Z · g_SA(w) + Σ_s 2 w_s z_s · (H − E_s) c_s
//!     + Σ_{r<s} 2 (w_r − w_s) Θ_sr ⟨c_s|H|c_r⟩
//!     + Σ_I ⟨R_I z^c_I R_Iᵀ, f(D_I)⟩        D_I = Σ_J ω_IJ γ_J̃,  w = w(E)
//! ```
//!
//! - **The gate and the solves**, at every state's W:
//!   `caspt2_xdw_lagrangian_device`'s bars, the six blocks at most 1e-8.
//! - **L is stationary**, W, the frames R_I and the multipliers held and the
//!   weights moving with the roots' energies: at most 1e-7 of the source's
//!   norm ‖(b_o, b_c, b_Θ)‖ along a random rotation of every orbital pair,
//!   each root's singlet CI direction and each pair of roots' rotation. **The
//!   control**, the orbitals' at the fixed-weight multipliers, is over 100
//!   bars.
//! - **q and u each sum to zero**, 1e-12, as W′'s columns do.
//! - **At W′ = 0 it is the fixed-weight Lagrangian**, every multiplier and
//!   the mix within 1e-10 of their norm: the doublets' SA-3 of equal weights
//!   and the Jacobian at a β of 1e-9, some 1e-19.
//!
//! **The reference holds no multiplier**:
//! `caspt2_xdw_lagrangian_stationarity_device`'s forwards, at weights that
//! move, contracted here with the run's W and multipliers as there. The guard
//! is the roots' energies and H_eff's eigenvalues at the point. The step is
//! `caspt2_lagrangian_stationarity_device`'s, for its reasons.
//!
//! **The thin root.** Along the CI direction of a state's own root, the
//! input root its W is mostly of, the bar is the larger of 1e-7 and the
//! state's d ε / σ_k ([`conditioning`]) of the source's norm, for
//! `caspt2_root_lagrangian_device`'s reasons. State 1's is 6.6e-7: two runs'
//! multipliers at the one point differ along root 1's by up to 5e-7 at every
//! step (`docs/measured/caspt2_gradient.md`, "XDW's and RMS's thin state at
//! dynamic weights"). The others' are under 1e-9, so 1e-7 holds there, as it
//! does along every other direction at any W. The control cannot tell q and
//! u from none along such a direction, at either bar: they move the mix,
//! and every root's energy is stationary in its own CI. The orbitals' is the
//! direction that sees them.

use std::collections::BTreeMap;

use common::caspt2_point::{DOUBLET, DYNAMIC, run};
use common::caspt2_stationarity::{conditioning, conjugated, generated};
use common::fd;
use common::nevpt2_cubic::qd::point::DYNAMIC as BETA;
use fb_core::testing::fast_tests;

use crate::caspt2_sigma_ta_device::norm;
use crate::caspt2_xdw_lagrangian_device::{Got, RMS, Report, Xdw, ZETA, gated, holds};
use crate::caspt2_xdw_lagrangian_stationarity_device::{FORMS, XdwForward, along, misses};
use crate::caspt2_xms_lagrangian_device::Of;
use crate::common;

const TEST: &str = "caspt2_xdw_lagrangian_dynamic_device";
/// The step, and the seeds of κ and of root 0's CI direction, root s's `s`
/// past it.
const TAKEN: fd::Taken = fd::Taken {
    h: 0.000_244_140_625,
    seed: 0,
    directions: [72_730, 72_731],
};
/// L's derivative along a unit direction, of the source's norm, but along a
/// thin root's own (the module's doc).
const STATIONARY: f64 = 1e-7;
/// The control's derivative is at least this many bars.
const CONTROL: f64 = 100.0;
/// The roots' energies and H_eff's eigenvalues against the stored ones,
/// hartree.
const GUARD: f64 = 1e-9;
/// Σ q and Σ u.
const SUM: f64 = 1e-12;
/// At W′ = 0 every multiplier against the fixed weights', of their norm.
const SAME: f64 = 1e-10;

/// The name of the CI direction of `got`'s own root, and the d ε / σ_k of the
/// rotated state its W is mostly of.
fn own_root(report: &Report, got: &Got) -> (String, f64) {
    let n = report.weights.len();
    let most = |w: &[f64]| {
        let diagonal = w.iter().step_by(n + 1).enumerate();
        let largest = diagonal.max_by(|a, b| a.1.total_cmp(b.1));
        largest.expect("a state").0
    };
    let energy = &report.forms[got.form].energy;
    let root = most(&conjugated(&energy.rotation, &got.w));
    let state = &energy.states[most(&got.w)];
    let relative = conditioning(state, report.raw.space.counts.act);
    (format!("root {root}'s CI"), relative)
}

/// Q and u of `got` each sum to zero, each of some size.
fn sums_to_zero(what: &str, got: &Got) {
    let answer = &got.responded;
    println!("{what}: q {:?}, u {:?}", answer.q, answer.u);
    for (name, x) in [("q", &answer.q), ("u", &answer.u)] {
        let sum: f64 = x.iter().sum();
        assert!(sum.abs() <= SUM, "{what}: {name} sums to {sum:e}");
        assert!(norm(x) > SUM, "{what}: {name} is nothing");
    }
}

/// `zetas`' W's of `at` at the dynamic point against the module's bars, and
/// with `control` the control's.
fn is_stationary(zetas: &'static [f64], at: &'static [Of], control: bool) {
    let started = std::time::Instant::now();
    let betas: &[Option<f64>] = if control {
        &[Some(BETA), None]
    } else {
        &[Some(BETA)]
    };
    let method = Xdw {
        betas,
        source: true,
        gradients: false,
        ..gated(zetas, at)
    };
    let (_, report) = run(&DYNAMIC, method);
    let took = started.elapsed().as_secs_f64();
    println!("{} Lagrangians in {took:.2} s", report.got.len());
    let mut missed = Vec::new();
    for got in report.got.chunks(betas.len()) {
        let form = &report.forms[got[0].form];
        let (name, _) = FORMS[usize::from(form.zeta.is_infinite())];
        let what = format!("{name} {:?}", got[0].of);
        let stored = fd::read(TEST, &TAKEN, &format!("{}_{name}", DYNAMIC.name));
        let guard = [&report.raw.energies[..], &form.energy.heff.energies].concat();
        let moved = fd::guard(TEST, &stored, &guard, GUARD);
        println!("{what}: the guard moved by {moved:.1e}");
        holds(&what, &got[0], false);
        sums_to_zero(&what, &got[0]);
        let norm = got[0].source.expect("asked for");
        let (own, relative) = own_root(&report, &got[0]);
        println!("{what}: d ε / σ_k {relative:.1e}, along {own}");
        let bar = |name: &str| match name == own {
            true => relative.max(STATIONARY) * norm,
            false => STATIONARY * norm,
        };
        missed.extend(misses(&what, &report, &got[0], &stored, bar));
        if let Some(fixed) = got.get(1) {
            let fixed = along(&report, fixed, &stored);
            let off = |(_, terms): &(String, [f64; 6])| terms.iter().sum::<f64>().abs();
            for at in fixed.iter().filter(|(name, _)| *name == own) {
                let (off, bar) = (off(at), bar(&own));
                println!(
                    "{what}: at the fixed weights' multipliers along {own} {off:.2e} (bar {bar:.2e})"
                );
            }
            let off = off(&fixed[0]);
            println!("{what}: at the fixed weights' multipliers {off:.2e}");
            assert!(
                off >= CONTROL * STATIONARY * norm,
                "{what}: without q and u, L moves along the orbitals by {off:e} alone"
            );
        }
    }
    assert!(missed.is_empty(), "L moves:\n{}", missed.join("\n"));
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn an_xdw_state_of_dynamic_weights_is_stationary() {
    is_stationary(&[ZETA], &[Of::State(0)], false);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_xdw_and_rms_state_of_dynamic_weights_is_stationary() {
    if fast_tests() {
        println!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let every = &[Of::State(0), Of::State(1), Of::State(2)];
    is_stationary(&[ZETA, RMS], every, true);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_a_zero_jacobian_xdw_and_rms_are_the_fixed_weights() {
    let method = Xdw {
        betas: &[None, Some(1e-9)],
        gradients: false,
        ..gated(&[ZETA, RMS], &[Of::State(1)])
    };
    let (_, report) = run(&DOUBLET, method);
    assert_eq!(report.got.len(), 4, "a W at both, a form");
    let all = |of: &Got| {
        let mut all = of.multipliers.concat();
        all.extend(&of.responded.mix);
        all
    };
    for of in report.got.chunks(2) {
        let (name, _) = FORMS[of[0].form];
        holds(&format!("{name}, fixed"), &of[0], true);
        holds(&format!("{name}, W′ = 0"), &of[1], true);
        let (want, got) = (all(&of[0]), all(&of[1]));
        let off: Vec<f64> = got.iter().zip(&want).map(|(x, y)| x - y).collect();
        let miss = norm(&off) / norm(&want);
        println!("{name}: {miss:.1e} off the fixed weights'");
        assert!(
            miss <= SAME,
            "{name}: W′ = 0 is {miss:e} off the fixed weights'"
        );
    }
}

/// The generator: each form's parts of L at −2h, −h, h and 2h along each
/// direction, their five-point differences, and the guard's values.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let case = |(name, zeta): (&str, f64)| {
        let case = generated(&DYNAMIC, XdwForward(zeta), TAKEN);
        (format!("{}_{name}", DYNAMIC.name), case)
    };
    fd::write(TEST, &TAKEN, &BTreeMap::from(FORMS.map(case)));
}
