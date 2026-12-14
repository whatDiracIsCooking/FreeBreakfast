//! `fb_mcscf::nevpt2::hessian_tangents::kappa_oo` (`docs/nevpt2_hessian.md`,
//! "The parameter response and the tangent"): the degenerate-pair rule and
//! the canonical refusal on a model f, host arithmetic, no device.
//!
//! The model is two core orbitals, one active and three virtual, f's
//! inactive blocks diagonal at the point with the first two virtuals
//! degenerate (ε 0.3 and 0.3), and along the coordinate f^(x) = 1e-3 on
//! that pair and on one split pair of each block.

#![allow(clippy::disallowed_macros, reason = "a test's own small host arrays")]

use fb_core::error_handling::ErrorKind;
use fb_mcscf::nevpt2::adjoint::Functional;
use fb_mcscf::nevpt2::hessian_tangents::{Degenerate, kappa_oo};
use fb_mcscf::nevpt2::integrals::Counts;

const F: Functional = Functional {
    counts: Counts {
        aux: 1,
        core: 2,
        act: 1,
        virt: 3,
    },
    frozen: 0,
    electrons: 2,
};
/// The coordinate the model is along.
const X: usize = 7;
/// The degenerate virtual pair's f^(x).
const F_PAIR: f64 = 1e-3;

/// f's blocks at the point: the core ε −1 and −0.5, the virtuals' 0.3, 0.3
/// and 0.9, each row-major.
fn value() -> (Vec<f64>, Vec<f64>) {
    let core = vec![-1.0, 0.0, 0.0, -0.5];
    let mut virt = vec![0.0; 9];
    for (a, e) in [0.3, 0.3, 0.9].into_iter().enumerate() {
        virt[a * 4] = e;
    }
    (core, virt)
}

/// f^(x): 0.2 on the core pair, `F_PAIR` on the degenerate virtual pair
/// (virtuals 1 and 0, orbitals 4 and 3), 0.05 on virtuals 2 and 0, and
/// the degenerate pair's diagonals moving by 0.01 and −0.01.
fn tangent() -> (Vec<f64>, Vec<f64>) {
    let core = vec![0.0, 0.2, 0.2, 0.0];
    let mut virt = vec![0.0; 9];
    (virt[1], virt[3]) = (F_PAIR, F_PAIR);
    (virt[2], virt[6]) = (0.05, 0.05);
    (virt[0], virt[4]) = (-0.01, 0.01);
    (core, virt)
}

/// SC refuses the degenerate pair `Numerical`, naming both orbitals and
/// the coordinate; PC records it with κ_oo 0 there and divides the rest.
#[test]
fn a_degenerate_virtual_pair_is_refused_for_sc_and_recorded_for_pc() {
    let (v, t) = (value(), tangent());
    let mut kappa = vec![0.0; 36];
    let mut pairs = Vec::new();
    let e = kappa_oo(
        &F,
        (&v.0, &v.1),
        (&t.0, &t.1),
        (X, false),
        &mut kappa,
        &mut pairs,
    )
    .unwrap_err();
    assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
    let message = e.to_string();
    assert!(
        message.contains("orbitals 4 and 3") && message.contains(&format!("coordinate {X}")),
        "{message} names the pair and the coordinate"
    );
    assert!(pairs.is_empty(), "SC records nothing");

    let mut kappa = vec![0.0; 36];
    let most = kappa_oo(
        &F,
        (&v.0, &v.1),
        (&t.0, &t.1),
        (X, true),
        &mut kappa,
        &mut pairs,
    )
    .unwrap();
    assert_eq!(
        pairs,
        [Degenerate {
            coordinate: X,
            p: 4,
            q: 3,
            gap: 0.0,
            f: F_PAIR,
            split: 0.01,
        }]
    );
    let at = |p: usize, q: usize| kappa[p + 6 * q];
    assert_eq!((at(4, 3), at(3, 4)), (0.0, 0.0), "the recorded pair's κ_oo");
    assert_eq!(at(1, 0), -0.2 / 0.5);
    assert_eq!(at(5, 3), -0.05 / (0.9 - 0.3));
    assert_eq!(at(3, 5), 0.05 / (0.9 - 0.3));
    assert_eq!(at(5, 4), 0.0);
    assert_eq!(most, 0.4);
    // Nothing off the inactive pairs is written.
    for (p, q) in [(2, 0), (3, 0), (3, 2), (2, 1), (0, 2), (2, 3)] {
        assert_eq!(at(p, q), 0.0, "κ_{p}{q}");
    }
}

/// A degenerate pair whose f^(x) is at the 1e-8 round-off is left
/// unrotated under SC, with no refusal.
#[test]
fn a_degenerate_pair_at_round_off_is_zero_under_sc() {
    let v = value();
    let (core, mut virt) = tangent();
    (virt[1], virt[3]) = (1e-8, 1e-8);
    let mut kappa = vec![0.0; 36];
    let mut pairs = Vec::new();
    kappa_oo(
        &F,
        (&v.0, &v.1),
        (&core, &virt),
        (X, false),
        &mut kappa,
        &mut pairs,
    )
    .unwrap();
    assert_eq!((kappa[4 + 6 * 3], kappa[3 + 6 * 4]), (0.0, 0.0));
    assert!(pairs.is_empty());
}

/// An off-diagonal f above 1e-8 at the point is refused `Numerical`,
/// naming the pair, under either rule.
#[test]
fn orbitals_that_are_not_canonical_are_refused() {
    let (mut v, t) = (value(), tangent());
    v.0[1] = 2e-8;
    for pc in [false, true] {
        let e = kappa_oo(
            &F,
            (&v.0, &v.1),
            (&t.0, &t.1),
            (X, pc),
            &mut [0.0; 36],
            &mut Vec::new(),
        )
        .unwrap_err();
        assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
        assert!(e.to_string().contains("f_0,1"), "{e} names the pair");
    }
}
