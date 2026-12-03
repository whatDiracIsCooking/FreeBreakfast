//! The second derivatives of S, T and V, on a skew water (no symmetry to
//! hide a sign) in cc-pVDZ and cc-pVTZ (f on O), each contracted with a
//! random symmetric M.
//!
//! **Against a central difference**, at h = 1e-4 bohr, of the crate's own
//! gradient at that M. The three-point difference's truncation,
//! `h² g‴ / 6`, is about 2e-9 times the gradient's third derivative, which
//! reaches 1e1 to 1e3 here (the case prints the three-point error, 3e-8 to
//! 2e-6), above the rounding bar below, so the five-point one at the same
//! h is taken,
//! `(8 (g(+h) - g(-h)) - (g(+2h) - g(-2h))) / 12h`. Its truncation is
//! `h⁴ g⁽⁵⁾ / 30`, under 1e-12 for any fifth derivative below 1e2 times the
//! third's, a tenth of the smallest bar, and what is left is rounding: each gradient's absolute
//! rounding `ε` reaches the difference as at most `18 ε / 12h`. A gradient
//! entry is a sum over the `n²` entries of M, each meeting its pair's
//! derivative, so `ε <= sqrt(n²) u G`, `u` the unit roundoff and `G` the
//! largest a gradient entry's terms reach together, and the bar is
//! `1.5 n u G / h`. For S and T, `G` is `max |g|`. V's gradient is the
//! sum of the basis centers' terms and the nuclei's, which cancel: `G` is
//! the largest entry of its terms apart, the gradient with every nucleus's
//! row taken alone, which [`v_terms_scale`] bounds by the gradient of each
//! single nucleus's attraction, summed in magnitude.
//!
//! **Symmetric** to 1e-13 of the largest element: S's and T's to the
//! bit, by construction, and V's to the rounding of the two triangles'
//! sums.

mod common;

use common::same_bits_on_one_and_eight_threads;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::types::Double3;
use fb_integrals_host::s_overlap_gradient::overlap_gradient;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::t_kinetic_gradient::kinetic_gradient;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::{PointCharge, point_charges};
use fb_integrals_host::v_potential_en_gradient::potential_en_gradient;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;

/// The step of the central difference, bohr.
const H: f64 = 1e-4;
/// The bar on the asymmetry, relative to the largest element.
const SYMMETRY_BAR: f64 = 1e-13;
/// The orbital sets.
const SETS: [&str; 2] = ["cc-pvdz", "cc-pvtz"];

/// A water with no symmetry, bohr.
fn water() -> Molecule {
    let m = fb_io::xyz::parse_xyz("3\n\nO 0 0 0\nH 0 0 1\nH 0 1 0\n", 0, 1).expect("an XYZ");
    moved(
        &m,
        &[[0.0, 0.0, 0.0], [1.43, 0.21, -1.07], [-1.38, 0.35, -1.12]],
    )
}

/// `m` with its atoms at `at`, bohr.
fn moved(m: &Molecule, at: &[[f64; 3]]) -> Molecule {
    let atoms = m
        .atoms()
        .iter()
        .zip(at)
        .map(|(atom, p)| {
            let mut atom = *atom;
            atom.position = Double3 {
                x: p[0],
                y: p[1],
                z: p[2],
            };
            atom
        })
        .collect();
    Molecule::new(atoms, m.charge(), m.multiplicity())
}

/// The orbital set `name` on `m`, primitive-normalized as the pipeline does.
fn orbital(name: &str, m: &Molecule) -> BasisSet {
    fb_io::basis::resolve_basis(name)
        .expect("a carried basis")
        .primitive_normalized()
        .place(m)
        .expect("the basis covers the molecule")
}

/// A symmetric `n × n` matrix of uniform entries in [-1, 1), from a fixed
/// seed (splitmix64).
fn random_symmetric(n: usize) -> Vec<f64> {
    let mut state: u64 = 0x2144;
    let mut next = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        2.0 * (z >> 11) as f64 / (1_u64 << 53) as f64 - 1.0
    };
    let mut w = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..=j {
            let v = next();
            w[i + n * j] = v;
            w[j + n * i] = v;
        }
    }
    w
}

/// The largest magnitude of `v`.
fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// A bound on V's gradient's terms apart: each nucleus's attraction alone,
/// its gradient's entries in magnitude, summed over the nuclei.
fn v_terms_scale(basis: &BasisSet, charges: &[PointCharge], m: &[f64]) -> f64 {
    let mut sum = vec![0.0; 3 * charges.len()];
    for c in 0..charges.len() {
        let mut one = charges.to_vec();
        for (i, q) in one.iter_mut().enumerate() {
            if i != c {
                q.charge = 0.0;
            }
        }
        for (s, g) in sum.iter_mut().zip(potential_en_gradient(basis, &one, m)) {
            *s += g.abs();
        }
    }
    max_abs(&sum)
}

/// `got`, `3 n_atom × 3 n_atom`, against the five-point difference of
/// `gradient` at `m`'s atoms within `1.5 n u scale / h`, and symmetric
/// within [`SYMMETRY_BAR`] of its largest element; each printed.
fn check(
    what: &str,
    m: &Molecule,
    n: usize,
    scale: f64,
    got: &[f64],
    gradient: impl Fn(&Molecule) -> Vec<f64>,
) {
    let at: Vec<[f64; 3]> = m
        .atoms()
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect();
    let n3 = 3 * at.len();
    assert_eq!(got.len(), n3 * n3, "{what}: the length");
    let gradient_at = |c: usize, step: f64| {
        let mut p = at.clone();
        p[c / 3][c % 3] += step;
        gradient(&moved(m, &p))
    };
    let bar = 1.5 * n as f64 * f64::EPSILON / 2.0 * scale / H;
    let (mut worst, mut three_point) = (0.0_f64, 0.0_f64);
    for c in 0..n3 {
        let (plus, minus) = (gradient_at(c, H), gradient_at(c, -H));
        let (plus2, minus2) = (gradient_at(c, 2.0 * H), gradient_at(c, -2.0 * H));
        for r in 0..n3 {
            let five = (8.0 * (plus[r] - minus[r]) - (plus2[r] - minus2[r])) / (12.0 * H);
            let three = (plus[r] - minus[r]) / (2.0 * H);
            // Column c is the derivative by coordinate c.
            let analytic = got[r * n3 + c];
            worst = worst.max((analytic - five).abs());
            three_point = three_point.max((analytic - three).abs());
        }
    }
    let largest = max_abs(got);
    let asymmetry = (0..n3)
        .flat_map(|r| (0..n3).map(move |c| (r, c)))
        .fold(0.0_f64, |w, (r, c)| {
            w.max((got[r * n3 + c] - got[c * n3 + r]).abs())
        });
    println!(
        "{what}: n {n}, max |H| {largest:.3e}, max |analytic - five-point| = {worst:.2e}, \
         bar {bar:.2e}; the three-point difference's {three_point:.2e}; \
         asymmetry / max |H| = {:.2e}",
        asymmetry / largest
    );
    assert!(worst <= bar, "{what}: {worst:e} > {bar:e}");
    assert!(
        asymmetry <= SYMMETRY_BAR * largest,
        "{what}: asymmetric by {asymmetry:e}"
    );
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): S's Hessian against its gradient's central difference"
)]
fn the_overlap_hessian_is_the_gradients_central_difference() {
    let m = water();
    for name in SETS {
        let basis = orbital(name, &m);
        let n = basis.nao_sphe() as usize;
        let w = random_symmetric(n);
        let scale = max_abs(&overlap_gradient(&basis, &w));
        let got = overlap_hessian(&basis, &w);
        let gradient = |x: &Molecule| overlap_gradient(&orbital(name, x), &w);
        check(&format!("{name} d²S"), &m, n, scale, &got, gradient);
    }
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): T's Hessian against its gradient's central difference"
)]
fn the_kinetic_hessian_is_the_gradients_central_difference() {
    let m = water();
    for name in SETS {
        let basis = orbital(name, &m);
        let n = basis.nao_sphe() as usize;
        let w = random_symmetric(n);
        let scale = max_abs(&kinetic_gradient(&basis, &w));
        let got = kinetic_hessian(&basis, &w);
        let gradient = |x: &Molecule| kinetic_gradient(&orbital(name, x), &w);
        check(&format!("{name} d²T"), &m, n, scale, &got, gradient);
    }
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): V's Hessian against its gradient's central difference"
)]
fn the_potential_hessian_is_the_gradients_central_difference() {
    check_potential(SETS[0]);
}

/// V's in cc-pVTZ, f on O: the five-point difference's 36 gradients in
/// the larger set are most of its time, past the gate's bar in a debug
/// build, so it is a slow case and the cc-pVDZ one its family's
/// representative (`docs/testing.md`, "Slow cases").
#[test]
fn the_potential_hessian_is_the_gradients_central_difference_in_cc_pvtz() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check_potential(SETS[1]);
}

/// Whether the gates' fast mode is on: `FREE_BREAKFAST_FAST_TESTS` set,
/// non-empty and not starting with `0` (`docs/testing.md`, "Slow cases").
fn fast_tests() -> bool {
    std::env::var("FREE_BREAKFAST_FAST_TESTS").is_ok_and(|v| !v.is_empty() && !v.starts_with('0'))
}

/// V's Hessian in the orbital set `name` against the central difference of
/// its gradient, the nuclei moving with the atoms.
fn check_potential(name: &str) {
    let m = water();
    let basis = orbital(name, &m);
    let n = basis.nao_sphe() as usize;
    let w = random_symmetric(n);
    let charges = point_charges(&m);
    let scale = v_terms_scale(&basis, &charges, &w);
    let got = potential_en_hessian(&basis, &charges, &w);
    let gradient = |x: &Molecule| potential_en_gradient(&orbital(name, x), &point_charges(x), &w);
    check(&format!("{name} d²V"), &m, n, scale, &got, gradient);
}

/// Each Hessian carries the same bits on one thread as on eight: each
/// task folds its own atom's pairs, and the tasks' accumulators are folded
/// in the atoms' order.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): each Hessian on one thread and on eight"
)]
fn the_thread_count_does_not_change_a_bit() {
    let m = water();
    let basis = orbital(SETS[0], &m);
    let w = random_symmetric(basis.nao_sphe() as usize);
    let charges = point_charges(&m);
    assert!(same_bits_on_one_and_eight_threads(|| {
        let mut h = overlap_hessian(&basis, &w);
        h.extend(kinetic_hessian(&basis, &w));
        h.extend(potential_en_hessian(&basis, &charges, &w));
        h
    }));
}
