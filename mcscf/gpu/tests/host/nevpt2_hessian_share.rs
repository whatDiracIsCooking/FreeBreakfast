//! `fb_mcscf::nevpt2::hessian_share::mixture` (`docs/nevpt2_hessian.md`,
//! "The QD Hessian"): E_ρ's ρ must be a mixture, host arithmetic, no
//! device; and `every_pair`'s packing of the CP columns' Θ into x's
//! layout.

use fb_core::error_handling::ErrorKind;
use fb_mcscf::nevpt2::hessian_share::{every_pair, mixture};

/// A negative entry, and a sum off 1, are `InvalidConfig`, each naming
/// what is wrong; a one-hot ρ and a mixture are taken.
#[test]
fn a_rho_that_is_not_a_mixture_is_refused() {
    let e = mixture(&[1.2, -0.2]).unwrap_err();
    assert_eq!(e.kind, ErrorKind::InvalidConfig, "{e}");
    assert!(e.to_string().contains("ρ_1"), "{e} names the entry");
    let e = mixture(&[0.5, 0.4]).unwrap_err();
    assert_eq!(e.kind, ErrorKind::InvalidConfig, "{e}");
    assert!(e.to_string().contains("sums to"), "{e} names the sum");
    let e = mixture(&[f64::NAN, 1.0]).unwrap_err();
    assert_eq!(e.kind, ErrorKind::InvalidConfig, "{e}");
    for rho in [[1.0, 0.0, 0.0], [0.4, 0.4, 0.2]] {
        mixture(&rho).unwrap();
    }
}

/// At (0.5, 0.3, 0.2) every pair rotates and Θ is as it stands; at three
/// equal weights none does and every slot is 0.
#[test]
fn every_pair_keeps_the_rotating_pairs_and_zeros_the_rest() {
    let theta = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    assert_eq!(every_pair(&[0.5, 0.3, 0.2], &theta, 2), theta);
    assert_eq!(every_pair(&[1.0 / 3.0; 3], &[], 2), [0.0; 6]);
}
