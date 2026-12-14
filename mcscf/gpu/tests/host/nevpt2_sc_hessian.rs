//! `fb_mcscf::nevpt2::hessian`'s host rules (`docs/nevpt2_hessian.md`,
//! "SC"): the mixing refusal on a model response and the partnered pairs'
//! selection on a model's populations, host arithmetic, no device.
//!
//! The model response is over five orbitals, two core, one active and two
//! virtual, along two coordinates: the first rotates the core pair (0, 1)
//! by κ_oo = 600, so t_mix = 1 / 1200 bohr, under the 1e-3 bohr bound; the
//! second rotates the virtual pair (3, 4) by κ_oo = 4, t_mix 0.125. Both
//! carry the same non-redundant κ_nr, which the rule subtracts.

#![allow(clippy::disallowed_macros, reason = "a test's own small host arrays")]

use fb_core::error_handling::ErrorKind;
use fb_mcscf::nevpt2::hessian::{MIX_STEP, breaking_pairs, mixing_step};
use fb_mcscf::nevpt2::sc_hvp::EmptyReport;

const M: usize = 5;

/// κ = κ_nr + κ_oo along the two coordinates, and κ_nr, column-major,
/// κ_pq at `p + M q`; the first coordinate's κ_oo on its core pair scaled
/// by `core`.
fn response(core: f64) -> (Vec<f64>, Vec<f64>) {
    let mut kappa = vec![0.0; 2 * M * M];
    let mut nr = vec![0.0; 2 * M * M];
    let set = |v: &mut Vec<f64>, i: usize, (p, q): (usize, usize), x: f64| {
        v[i * M * M + p + M * q] += x;
        v[i * M * M + q + M * p] -= x;
    };
    for i in 0..2 {
        for (pair, x) in [((0, 2), 0.3), ((1, 3), -0.2), ((2, 4), 0.1)] {
            set(&mut kappa, i, pair, x);
            set(&mut nr, i, pair, x);
        }
    }
    set(&mut kappa, 0, (0, 1), core);
    set(&mut kappa, 1, (3, 4), 4.0);
    (kappa, nr)
}

const EPSILON: [f64; M] = [-1.0, -0.999, 0.0, 0.5, 0.75];

/// A response that mixes the core pair within 1e-3 bohr is refused,
/// naming the coordinate, the pair, its gap and t_mix, and PC.
#[test]
fn a_response_mixing_a_near_degenerate_pair_is_refused() {
    let (kappa, nr) = response(600.0);
    let e = mixing_step(&kappa, &nr, &EPSILON, (2, 1)).expect_err("t_mix under the bound");
    assert_eq!(e.kind, ErrorKind::Numerical);
    println!("{}", e.message);
    for want in [
        "coordinate 0: orbitals (0, 1), gap 1.000e-3 Eh, t_mix 8.333e-4 bohr",
        "use PC-NEVPT2",
    ] {
        assert!(
            e.message.contains(want),
            "the refusal names `{want}`: {}",
            e.message
        );
    }
    assert!(
        !e.message.contains("coordinate 1"),
        "the second coordinate is not refused"
    );
}

/// Past the bound the smallest t_mix is returned: the core pair's 1 / 800.
#[test]
fn a_response_past_the_bound_returns_its_smallest_step() {
    let (kappa, nr) = response(400.0);
    let step = mixing_step(&kappa, &nr, &EPSILON, (2, 1)).expect("t_mix past the bound");
    assert!(
        (step - 1.0 / 800.0).abs() <= 1e-15 && step > MIX_STEP,
        "t_mix {step}"
    );
}

/// Coordinates break the symmetry against the largest scale over every
/// report: two breaking vibrations pair, a translation's round-off does
/// not, nor does one that populates nothing.
#[test]
fn the_breaking_coordinates_are_paired_against_the_largest_scale() {
    let report = |population: f64, scale: f64| EmptyReport {
        population,
        scale,
        ..EmptyReport::default()
    };
    let reports = [
        report(3.0, 2e4),
        report(2e-22, 1e-21),
        report(0.0, 2e4),
        report(5.0, 1e4),
        report(1e-5, 2e4),
    ];
    assert_eq!(breaking_pairs(&reports), vec![(0, 3), (0, 4), (3, 4)]);
    assert!(breaking_pairs(&reports[1..3]).is_empty(), "nothing breaks");
}
