//! `fb_relativistic::spinor_jk` (#6165): the fitted J and K of a complex
//! two-component density, on water and HBr (cc-pVDZ, cc-pVDZ-JKFIT) and HI
//! (x2c-SVPall-2c, its acCD set).
//!
//! - Against PySCF's GHF `get_jk` under `density_fit` in the same fitting
//!   set, at `reference/spinor_jk.py`'s seeded random Hermitian densities
//!   of rank n: 1e-10 of each matrix's largest element. Both sides solve
//!   with the metric's Cholesky factor, so the difference is the rounding of
//!   the integrals amplified by the metric; the metric's condition is
//!   printed. The densities are complex with no symmetry past Hermiticity,
//!   so a `K` built from `Dᵀ` or `D*` fails by its own size, which is
//!   checked.
//! - At `D = 1 ⊗ D_sf / 2`, `fb_host_scf::jk`'s closed-shell pair: `J`, and
//!   `K / 2` in each spin block, 1e-13 of the largest element.
//! - `⟨D₁, K[D₂]⟩ = ⟨D₂, K[D₁]⟩` (`⟨A, B⟩ = Re tr A B`), 1e-12 of the value.
//! - Only the lower triangle is read, and both results are exactly
//!   Hermitian.

use std::sync::LazyLock;

use faer::c64;
use fb_host_scf::jk::Fit;
use fb_integrals_host::df_metric::metric;
use fb_relativistic::linalg::{eigh, unpack_lower};
use fb_relativistic::molecules::{self, BasisName, Contraction};
use fb_relativistic::spinor_jk::jk;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const CASES: [(&str, BasisName); 3] = [
    ("water", BasisName::CcPvdz),
    ("hbr", BasisName::CcPvdz),
    ("hi", BasisName::X2cSvpAll2c),
];
const REFERENCE_BAR: f64 = 1e-10;
const CLOSED_SHELL_BAR: f64 = 1e-13;
const SYMMETRY_BAR: f64 = 1e-12;
const SEED: u64 = 6165;

/// Each of [`CASES`]' stem and fit, built once for every test here.
static FITS: LazyLock<Vec<(String, Fit)>> = LazyLock::new(|| {
    CASES
        .iter()
        .map(|&(name, set)| {
            let test = molecules::load(name).unwrap();
            let basis = test.basis_in(set, Contraction::Contracted).unwrap();
            let aux = test.aux_in(set).unwrap();
            let fit = Fit::new(&basis, &aux).unwrap();
            (test.case(set, Contraction::Contracted), fit)
        })
        .collect()
});

/// `λ_max / λ_min` of the fitting set's metric.
fn metric_condition(name: &str, set: BasisName) -> f64 {
    let aux = molecules::load(name).unwrap().aux_in(set).unwrap();
    let naux = aux.nao_sphe() as usize;
    let (values, _) = eigh(&unpack_lower(naux, &metric(&aux)), naux).unwrap();
    values[naux - 1] / values[0]
}

/// `max |got − want| / max |want|`, over the complex modulus.
fn relative_error(got: &[c64], want: &[c64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0.0_f64, |m, z| m.max(z.norm()));
    let worst = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |m, (g, w)| m.max((g - w).norm()));
    worst / scale
}

/// `1 ⊗ a`, `2n × 2n`, of the real `n × n` `a`, times `factor`.
fn spin_free(a: &[f64], n: usize, factor: f64) -> Vec<c64> {
    let mut out = vec![c64::new(0.0, 0.0); 4 * n * n];
    for nu in 0..n {
        for mu in 0..n {
            let value = c64::new(factor * a[mu + n * nu], 0.0);
            out[mu + 2 * n * nu] = value;
            out[(n + mu) + 2 * n * (n + nu)] = value;
        }
    }
    out
}

/// A seeded Hermitian `2n × 2n` matrix, its entries' parts uniform in
/// [-1, 1), its diagonal real; not positive.
fn hermitian(rng: &mut ChaCha8Rng, n: usize) -> Vec<c64> {
    let m = 2 * n;
    let mut a = vec![c64::new(0.0, 0.0); m * m];
    for j in 0..m {
        a[j + m * j] = c64::new(rng.random_range(-1.0..1.0), 0.0);
        for i in j + 1..m {
            let z = c64::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0));
            a[i + m * j] = z;
            a[j + m * i] = z.conj();
        }
    }
    a
}

/// `tr A B` of two column-major Hermitian `m × m` matrices, which is real:
/// `Σ_ij A_ij conj(B_ij)`.
fn inner(a: &[c64], b: &[c64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.re * y.re + x.im * y.im)
        .sum()
}

fn is_hermitian(a: &[c64], m: usize) -> bool {
    (0..m).all(|j| (0..m).all(|i| a[i + m * j] == a[j + m * i].conj()))
}

#[test]
fn j_and_k_match_pyscfs_ghf() {
    for ((name, set), (case, fit)) in CASES.into_iter().zip(FITS.iter()) {
        let n = fit.nao();
        let read = |what: &str, m: usize| {
            let array = molecules::read_reference(&format!("spinor_jk/{case}_{what}")).unwrap();
            assert_eq!(array.shape, [m, m], "{case}_{what}");
            array.data
        };
        let complex = |what: &str| -> Vec<c64> {
            read(&format!("{what}_re"), 2 * n)
                .into_iter()
                .zip(read(&format!("{what}_im"), 2 * n))
                .map(|(re, im)| c64::new(re, im))
                .collect()
        };
        let start = std::time::Instant::now();
        let (j, k) = jk(fit, &complex("d"));
        let seconds = start.elapsed().as_secs_f64();
        let k_want = complex("k");
        let errors = [
            relative_error(&j, &spin_free(&read("j", n), n, 1.0)),
            relative_error(&k, &k_want),
        ];
        let conjugated: Vec<c64> = k_want.iter().map(|z| z.conj()).collect();
        let transposed = relative_error(&conjugated, &k_want);
        println!(
            "{case:27} n {n:3} naux {:4}  κ(P|Q) {:.1e}  J {:.1e}  K {:.1e}  \
             (K* {transposed:.1e})  {seconds:.3} s",
            fit.naux(),
            metric_condition(name, set),
            errors[0],
            errors[1],
        );
        assert!(is_hermitian(&j, 2 * n) && is_hermitian(&k, 2 * n), "{case}");
        // The reference tells K from its transpose, Kᵀ = K*.
        assert!(
            transposed > 1e-2,
            "{case}: the reference's K is all but real"
        );
        for (label, error) in ["J", "K"].into_iter().zip(errors) {
            assert!(
                error <= REFERENCE_BAR,
                "{case}: {label} is {error:e} of its largest element off"
            );
        }
    }
}

#[test]
fn a_spin_free_density_gives_the_closed_shell_pair() {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    for (case, fit) in FITS.iter() {
        let n = fit.nao();
        let mut d = vec![0.0; n * n];
        for nu in 0..n {
            for mu in nu..n {
                let x = rng.random_range(-1.0..1.0);
                d[mu + n * nu] = x;
                d[nu + n * mu] = x;
            }
        }
        let (j, k) = jk(fit, &spin_free(&d, n, 0.5));
        let (j_want, k_want) = fb_host_scf::jk::jk(fit, &d);
        let errors = [
            relative_error(&j, &spin_free(&j_want, n, 1.0)),
            relative_error(&k, &spin_free(&k_want, n, 0.5)),
        ];
        println!("{case:27} J {:.1e}  K {:.1e}", errors[0], errors[1]);
        for (label, error) in ["J", "K"].into_iter().zip(errors) {
            assert!(
                error <= CLOSED_SHELL_BAR,
                "{case}: {label} is {error:e} off"
            );
        }
    }
}

#[test]
fn the_exchange_is_symmetric_between_two_densities() {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED + 1);
    for (case, fit) in FITS.iter() {
        let n = fit.nao();
        let (d1, d2) = (hermitian(&mut rng, n), hermitian(&mut rng, n));
        let (left, right) = (inner(&d1, &jk(fit, &d2).1), inner(&d2, &jk(fit, &d1).1));
        let error = (left - right).abs() / left.abs();
        println!("{case:27} ⟨D₁, K[D₂]⟩ {left:.6e}  {error:.1e}");
        assert!(error <= SYMMETRY_BAR, "{case}: {left:e} against {right:e}");
    }
}

/// A density whose strict upper triangle and diagonal's imaginary part are
/// garbage gives the Hermitian density's J and K exactly.
#[test]
fn only_the_lower_triangle_is_read() {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED + 2);
    let (_, fit) = &FITS[0];
    let m = 2 * fit.nao();
    let d = hermitian(&mut rng, fit.nao());
    let mut lower = d.clone();
    for j in 0..m {
        lower[j + m * j].im = f64::NAN;
        for i in 0..j {
            lower[i + m * j] = c64::new(f64::NAN, f64::NAN);
        }
    }
    assert_eq!(jk(fit, &d), jk(fit, &lower));
}
