//! The second derivatives of S, T and V, on a skew water (no symmetry to
//! hide a sign) in cc-pVDZ and cc-pVTZ (f on O), each contracted with a
//! random symmetric M.
//!
//! **Against a central difference**, at h = 1e-4 bohr, of the crate's own
//! gradient at that M, along two seeded random unit directions v of all
//! the atoms at once: `H v` against the difference of the gradient along
//! v. The three-point difference's truncation, `h² g‴ / 6`, is about 2e-9
//! times the gradient's third derivative, which reaches 1e1 to 1e3 here
//! (3e-8 to 2e-6 per coordinate, when it was taken so), above the
//! rounding bar below, so the five-point one at the same h is taken,
//! `(8 (g(+h v) - g(-h v)) - (g(+2h v) - g(-2h v))) / 12h`. Its truncation
//! is `h⁴ g⁽⁵⁾ / 30`, under 1e-12 for any fifth derivative below 1e2 times
//! the third's, a tenth of the smallest bar, and what is left is rounding:
//! each gradient's absolute rounding `ε` reaches the difference as at most
//! `18 ε / 12h`. A gradient entry is a sum over the `n²` entries of M,
//! each meeting its pair's derivative, so `ε <= sqrt(n²) u G`, `u` the
//! unit roundoff and `G` the largest a gradient entry's terms reach
//! together, and the bar is `1.5 n u G / h`. For S and T, `G` is
//! `max |g|`. V's gradient is the sum of the basis centers' terms and the
//! nuclei's, which cancel: `G` is the largest entry of its terms apart,
//! the gradient with every nucleus's row taken alone, which
//! [`v_terms_scale`] bounds by the gradient of each single nucleus's
//! attraction, summed in magnitude. Along a unit direction the same
//! analysis holds: the moved coordinates' third and fifth derivatives
//! along v are bounded by the per-coordinate ones it combines.
//!
//! The difference is not taken here: `writes_the_difference_references`
//! takes it once and commits it, with the gradient at the undisplaced
//! geometry beside it, to `tests/data/one_electron_hessian_fd.json`
//! (`docs/testing.md`, "Finite-difference references are generated, not
//! recomputed"). Each check holds the gradient to that copy first, the
//! guard, within its rounding `ε = n u G` above.
//!
//! **Symmetric** to 1e-13 of the largest element: S's and T's to the
//! bit, by construction, and V's to the rounding of the two triangles'
//! sums.

use crate::common;

use std::collections::BTreeMap;

use common::{displaced, fd, random_symmetric, same_bits_on_one_and_eight_threads, skew_water};
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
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
/// The seed of M.
const SEED: u64 = 0x2144;
/// The seeds of the two directions the difference is taken along.
const DIRECTIONS: [u64; 2] = [0x2506_0001, 0x2506_0002];
/// This file's reference, `tests/data/one_electron_hessian_fd.json`.
const TEST: &str = "one_electron_hessian";
/// What the reference was taken at.
const TAKEN: fd::Taken = fd::Taken {
    h: H,
    seed: SEED,
    directions: DIRECTIONS,
};

/// The three integrals, each with its key into the reference.
#[derive(Clone, Copy)]
enum Integral {
    S,
    T,
    V,
}

impl Integral {
    /// Its key in the reference for the set `name`.
    fn key(self, name: &str) -> String {
        let what = match self {
            Self::S => "d²S",
            Self::T => "d²T",
            Self::V => "d²V",
        };
        format!("{name} {what}")
    }

    /// Its gradient in the set `name` at `m`, the nuclei with the atoms.
    fn gradient(self, name: &str, m: &Molecule, w: &[f64]) -> Vec<f64> {
        let basis = orbital(name, m);
        match self {
            Self::S => overlap_gradient(&basis, w),
            Self::T => kinetic_gradient(&basis, w),
            Self::V => potential_en_gradient(&basis, &point_charges(m), w),
        }
    }

    /// Its Hessian in the set `name` at `m`.
    fn hessian(self, name: &str, m: &Molecule, w: &[f64]) -> Vec<f64> {
        let basis = orbital(name, m);
        match self {
            Self::S => overlap_hessian(&basis, w),
            Self::T => kinetic_hessian(&basis, w),
            Self::V => potential_en_hessian(&basis, &point_charges(m), w),
        }
    }

    /// `G`, the scale of its gradient's rounding (module docs).
    fn scale(self, name: &str, m: &Molecule, w: &[f64]) -> f64 {
        match self {
            Self::V => v_terms_scale(&orbital(name, m), &point_charges(m), w),
            _ => max_abs(&self.gradient(name, m, w)),
        }
    }
}

/// The orbital set `name` on `m`, primitive-normalized as the pipeline does.
fn orbital(name: &str, m: &Molecule) -> BasisSet {
    fb_io::basis::resolve_basis(name)
        .expect("a carried basis")
        .primitive_normalized()
        .place(m)
        .expect("the basis covers the molecule")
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

/// `integral`'s Hessian in the set `name`, `3 n_atom × 3 n_atom`, after
/// its guard, against the committed five-point difference of its gradient
/// along each direction within `1.5 n u G / h`, and symmetric within
/// [`SYMMETRY_BAR`] of its largest element; each printed.
fn check(integral: Integral, name: &str) {
    let what = integral.key(name);
    let reference = fd::read(TEST, &TAKEN, &what);
    let m = skew_water();
    let n = orbital(name, &m).nao_sphe() as usize;
    let w = random_symmetric(SEED, n);
    let scale = integral.scale(name, &m, &w);
    let unit = n as f64 * f64::EPSILON / 2.0 * scale;
    let moved_by = fd::guard(TEST, &reference, &integral.gradient(name, &m, &w), unit);
    let got = integral.hessian(name, &m, &w);
    let n3 = 3 * m.atoms().len();
    assert_eq!(got.len(), n3 * n3, "{what}: the length");
    let bar = 1.5 * unit / H;
    let mut worst = 0.0_f64;
    for (&seed, want) in DIRECTIONS.iter().zip(&reference.difference) {
        let v = fd::direction(seed, n3);
        for r in 0..n3 {
            // Column c is the derivative by coordinate c.
            let hv: f64 = (0..n3).map(|c| got[r * n3 + c] * v[c]).sum();
            worst = worst.max((hv - want[r]).abs());
        }
    }
    let largest = max_abs(&got);
    let asymmetry = (0..n3)
        .flat_map(|r| (0..n3).map(move |c| (r, c)))
        .fold(0.0_f64, |w, (r, c)| {
            w.max((got[r * n3 + c] - got[c * n3 + r]).abs())
        });
    println!(
        "{what}: n {n}, seed {SEED:#x}, directions {DIRECTIONS:#x?}, guard moved \
         {moved_by:.2e} of {unit:.2e}, max |H| {largest:.3e}, max |H v - five-point| = \
         {worst:.2e}, bar {bar:.2e}; asymmetry / max |H| = {:.2e}",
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
    for name in SETS {
        check(Integral::S, name);
    }
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): T's Hessian against its gradient's central difference"
)]
fn the_kinetic_hessian_is_the_gradients_central_difference() {
    for name in SETS {
        check(Integral::T, name);
    }
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): V's Hessian against its gradient's central difference"
)]
fn the_potential_hessian_is_the_gradients_central_difference() {
    check(Integral::V, SETS[0]);
}

/// V's in cc-pVTZ, f on O.
///
/// Slow (`docs/testing.md`, "Slow cases"): every coordinate over the larger
/// set; `the_potential_hessian_is_the_gradients_central_difference` is its
/// family's representative.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): V's cc-pVTZ Hessian against its gradient's central difference"
)]
fn the_potential_hessian_is_the_gradients_central_difference_in_cc_pvtz() {
    if fast_tests() {
        return;
    }
    check(Integral::V, SETS[1]);
}

/// Whether the gates' fast mode is on: `FREE_BREAKFAST_FAST_TESTS` set,
/// non-empty and not starting with `0` (`docs/testing.md`, "Slow cases").
pub(crate) fn fast_tests() -> bool {
    std::env::var("FREE_BREAKFAST_FAST_TESTS").is_ok_and(|v| !v.is_empty() && !v.starts_with('0'))
}

/// The generator (`docs/testing.md`, "Finite-difference references are
/// generated, not recomputed"): for each integral and set, the gradient at
/// the skew water, the guard's value, and its five-point central
/// difference along each direction,
/// `(8 (g(+h v) - g(-h v)) - (g(+2h v) - g(-2h v))) / 12h`, written to
/// `tests/data/one_electron_hessian_fd.json`. It runs only under
/// `FB_WRITE_FD_REFERENCES=1` (`fd::command`); otherwise it returns at
/// once, so no gate takes a difference.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: writes its references only under FB_WRITE_FD_REFERENCES=1, never interpreted"
)]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let m = skew_water();
    let mut cases = BTreeMap::new();
    for name in SETS {
        let w = random_symmetric(SEED, orbital(name, &m).nao_sphe() as usize);
        for integral in [Integral::S, Integral::T, Integral::V] {
            let g = |by: f64, v: &[f64]| integral.gradient(name, &displaced(&m, by, v), &w);
            let difference = DIRECTIONS
                .iter()
                .map(|&seed| {
                    let v = fd::direction(seed, 3 * m.atoms().len());
                    let (plus, minus) = (g(H, &v), g(-H, &v));
                    let (plus2, minus2) = (g(2.0 * H, &v), g(-2.0 * H, &v));
                    (0..plus.len())
                        .map(|r| (8.0 * (plus[r] - minus[r]) - (plus2[r] - minus2[r])) / (12.0 * H))
                        .collect()
                })
                .collect();
            cases.insert(
                integral.key(name),
                fd::Case {
                    value: integral.gradient(name, &m, &w),
                    difference,
                },
            );
        }
    }
    fd::write(TEST, &TAKEN, &cases);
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
    let m = skew_water();
    let basis = orbital(SETS[0], &m);
    let w = random_symmetric(SEED, basis.nao_sphe() as usize);
    let charges = point_charges(&m);
    assert!(same_bits_on_one_and_eight_threads(|| {
        let mut h = overlap_hessian(&basis, &w);
        h.extend(kinetic_hessian(&basis, &w));
        h.extend(potential_en_hessian(&basis, &charges, &w));
        h
    }));
}
