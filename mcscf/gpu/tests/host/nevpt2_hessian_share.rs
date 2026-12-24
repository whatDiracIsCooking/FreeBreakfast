//! `fb_mcscf::nevpt2::hessian_share::mixture` (`docs/nevpt2_hessian.md`,
//! "The QD Hessian"): E_ρ's ρ must be a mixture, host arithmetic, no
//! device; and `every_pair`'s packing of the CP columns' Θ into x's
//! layout.

use fb_core::error_handling::ErrorKind;
use fb_mcscf::nevpt2::hessian_share::{coupling, every_pair, mixture};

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

/// A coupling's ρ off trace 0 is `InvalidConfig` naming its sum, and a
/// non-finite entry naming it, before any piece runs; at trace 0 the
/// share is Σ_s ρ_s of the pieces, the zero entries' never asked.
#[test]
fn a_couplings_rho_off_trace_zero_is_refused_naming_its_sum() {
    let refused =
        |rho: &[f64]| coupling(rho, 1, |_| panic!("a piece ran for {rho:?}")).unwrap_err();
    for rho in [[0.5, 0.3, 0.2], [0.5, -0.5, 1e-11]] {
        let e = refused(&rho);
        assert_eq!(e.kind, ErrorKind::InvalidConfig, "{e}");
        assert!(e.to_string().contains("sums to"), "{e} names the sum");
    }
    let e = refused(&[f64::NAN, 0.0]);
    assert_eq!(e.kind, ErrorKind::InvalidConfig, "{e}");
    assert!(e.to_string().contains("ρ_0"), "{e} names the entry");
    let mut asked = Vec::new();
    let got = coupling(&[0.25, 0.0, -0.25], 2, |e| {
        asked.push(e.to_vec());
        let s = e.iter().position(|w| *w == 1.0).unwrap() as f64;
        Ok(Vec::from([s, 1.0, 2.0, s * s]))
    })
    .unwrap();
    assert_eq!(asked, [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]);
    assert_eq!(got, [-0.5, 0.0, 0.0, -1.0]);
}
