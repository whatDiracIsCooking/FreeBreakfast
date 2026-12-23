//! `fb_grid::xc::lda`'s Slater, VWN5 and PW92 against libxc 7.0.0's values
//! (`tests/data/xc_lda_*.npy`, `tests/data/README.md`'s `xc` section) over
//! the golden's whole ρ ladder, and each `vrho` against a central
//! difference of its `e` at seeded random densities.

use std::path::PathBuf;

use fb_grid::xc::{Functional, Xc};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

fn data(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file)
}

/// The three LDAs and their goldens.
const CASES: [(Functional, &str); 3] = [
    (Functional::Slater, "xc_lda_x.npy"),
    (Functional::Vwn5, "xc_lda_c_vwn.npy"),
    (Functional::Pw92, "xc_lda_c_pw.npy"),
];

/// The bar against libxc: the same closed forms evaluated in another
/// order, so a few ulps of `e` and `vrho` at most. No ladder row loses
/// more to cancellation (the correlation `vrho = ε − (r_s/3) dε/dr_s` is
/// a sum of like-signed terms), so no row carries a bound of its own.
const GOLDEN_REL: f64 = 1e-12;

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs()
}

#[test]
fn each_lda_matches_libxc_over_the_ladder() {
    for (functional, file) in CASES {
        let array = fb_io::npy::read_npy(&data(file)).expect("the golden reads");
        let rows = array.shape[0];
        assert_eq!(array.shape[1], 3, "{file}");
        // First axis fastest: column c is data[c * rows..].
        let col = |c: usize| &array.data[c * rows..(c + 1) * rows];
        let (rho, e, vrho) = (col(0), col(1), col(2));
        let mut worst = (0.0f64, 0.0f64);
        for i in 0..rows {
            let got = functional.eval(rho[i], 0.0);
            let (re, rv) = (rel(got.e, e[i]), rel(got.vrho, vrho[i]));
            assert!(
                re <= GOLDEN_REL && rv <= GOLDEN_REL,
                "{file} row {i}, rho {}: e {} vs {} ({re:.1e}), vrho {} vs {} ({rv:.1e})",
                rho[i],
                got.e,
                e[i],
                got.vrho,
                vrho[i]
            );
            assert_eq!(got.vsigma, 0.0);
            worst = (worst.0.max(re), worst.1.max(rv));
        }
        println!(
            "{file}: worst e {:.1e}, vrho {:.1e} over {rows} rows",
            worst.0, worst.1
        );
    }
}

#[test]
fn lda_vwn_is_slater_plus_vwn5() {
    for rho in [1e-6, 0.3, 42.0] {
        let sum = Functional::Slater.eval(rho, 0.0) + Functional::Vwn5.eval(rho, 0.0);
        assert_eq!(Functional::SlaterVwn5.eval(rho, 0.7), sum);
    }
}

#[test]
fn a_density_at_or_below_zero_gives_zeros() {
    for functional in [
        Functional::Slater,
        Functional::Vwn5,
        Functional::Pw92,
        Functional::SlaterVwn5,
    ] {
        for rho in [0.0, -0.0, -1e-14, -3.0] {
            assert_eq!(functional.eval(rho, 1.0), Xc::default(), "{functional:?}");
        }
    }
}

/// Check (a): `vrho` against `(e(ρ + h) − e(ρ − h)) / 2h`, `h = η ρ`.
///
/// The bar. Truncation is `h² e'''/6`; for a power `e ∝ ρ^p` that is
/// `η² |(p − 1)(p − 2)|/6` relative to `e'`, `η² × 2/54` for Slater's
/// `p = 4/3`, and correlation's `ρ ε(r_s)` sits between the powers 1 and
/// 4/3 over the ladder (ε's logarithm varies slowly in `r_s`), so the same
/// order: about 4e-10 at `η = 1e-4`. Rounding is `ε_mach |e| / h` against
/// `|e'| ~ |e| / ρ`, about `ε_mach / η = 2e-12`. The bar, 1e-8, is twenty
/// times the larger.
const FD_ETA: f64 = 1e-4;
const FD_REL: f64 = 1e-8;

#[test]
fn vrho_is_the_central_difference_of_e() {
    let mut rng = XorShiftRng::seed_from_u64(5590);
    for (functional, _) in CASES {
        let mut worst = 0.0f64;
        for _ in 0..200 {
            // Log-uniform over the ladder's range, 1e-8 to 1e3.
            let rho = 10f64.powf(rng.random_range(-8.0..3.0));
            let h = FD_ETA * rho;
            let fd =
                (functional.eval(rho + h, 0.0).e - functional.eval(rho - h, 0.0).e) / (2.0 * h);
            let got = functional.eval(rho, 0.0).vrho;
            let r = rel(fd, got);
            assert!(
                r <= FD_REL,
                "{functional:?} rho {rho}: vrho {got} vs {fd} ({r:.1e})"
            );
            worst = worst.max(r);
        }
        println!("{functional:?}: worst central difference {worst:.1e}");
    }
}
