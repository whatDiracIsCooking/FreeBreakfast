//! The third derivatives of S, T, V and V_nn: S's, T's and V's on a skew
//! water (no symmetry to hide a sign) in cc-pVTZ, p, d and f on O and p
//! and d on each H, each contracted with a random symmetric M.
//!
//! **Against a central difference**, at h = 1e-4 bohr, of the second
//! derivative at that M (`overlap_hessian`, `kinetic_hessian`,
//! `potential_en_hessian`, `nuclear_repulsion_hessian`), along two seeded random unit directions
//! v of all the atoms at once: the tensor contracted with v on its first
//! index, `Σ_x C[x, y, z] v_x`, against the difference of the Hessian
//! along v, the five-point one,
//! `(8 (H(+h v) - H(-h v)) - (H(+2h v) - H(-2h v))) / 12h`, whose
//! truncation is `h⁴ H⁽⁵⁾ / 30`, about `3e-18` times the Hessian's fifth
//! derivative along v. That derivative is the integral's seventh. A
//! primitive pair's overlap depends on `A - B` through `exp(-μ R²)`
//! times a polynomial, `μ = ab / (a + b)` below the smaller exponent, so
//! each derivative multiplies it by at most about `2 sqrt(μ)` past the
//! polynomial's own; the H's largest cc-pVTZ exponent, 33.87, bounds `μ`
//! of every pair on two atoms, so `H⁽⁵⁾` is below `12⁵ ≈ 2.5e5` times the
//! largest the Hessian's terms reach, and the truncation under `1e-12` of
//! it, a hundredth of the rounding bar below. V's terms are the same
//! Gaussian factor of `A - B` times the Coulomb table `R_tuv` at `p` over
//! `P - C`: a derivative moving `P` against `C` multiplies a term by about
//! `sqrt(2p)` times how far `P` moves, `b / p` of a ket's step and `a / p`
//! of a bra's, so at most `sqrt(2 min(a, b))` when the two centers differ,
//! H's 33.87 again; when they share an atom and the nucleus is that atom
//! too, the term does not move at all, and when it is another atom, at
//! 1.8 bohr or more, the table is `1 / |P - C|`'s derivatives, `n! / r^(n+1)`-sized.
//! So `H⁽⁵⁾` is again below `12⁵` times the largest the Hessian's terms
//! reach, and the truncation under a hundredth of the bar. Measured: the
//! whole residual falls as `1 / h` from `h = 2.5e-5` to `4e-4` (3.5e-8,
//! 4.1e-9, 6e-10), rounding's signature, and at `8e-4` it is 8e-10, which
//! bounds the truncation there and so, at `h⁴`, under 2e-13 at `h = 1e-4`.
//! V_nn's fifth derivative of
//! its Hessian is `7! Z_A Z_B / r⁸`-sized, under `1e4` at the shortest
//! O-H here (1.8 bohr), and its truncation under `1e-13`.
//!
//! What is left is rounding: each Hessian's absolute rounding `ε` reaches
//! the difference as at most `18 ε / 12h`, so the bar is `1.5 ε / h`. An
//! S or T Hessian entry is a sum over the `n²` entries of M, each meeting
//! its pair's derivative, so `ε <= sqrt(n²) u G = n u G`, `u` the unit
//! roundoff and `G` the Hessian's largest entry: the analysis of
//! `one_electron_hessian.rs` one order up. V's Hessian is the sum of the
//! basis centers' terms and the nuclei's, which cancel, so its `G` is the
//! largest entry of its terms apart, which `v_terms_scale` bounds by the
//! Hessian of each single nucleus's attraction, summed in magnitude. A V_nn Hessian entry is a sum
//! over the other atoms of blocks each at most `2 Z_A Z_B / r³`, each
//! rounded about eight times, so `ε = (8 + n_atom) u S`, `S` the largest
//! such sum over an atom's partners, as `fb-basis`' Hessian test.
//!
//! The difference is not taken here: `writes_the_difference_references`
//! takes it once and commits it, with the Hessian at the undisplaced
//! geometry beside it, to `tests/data/one_electron_cubic_fd.json`
//! (`docs/testing.md`, "Finite-difference references are generated, not
//! recomputed"). Each check holds the Hessian to that copy first, the
//! guard, within its rounding `ε` above.
//!
//! **Symmetric under every permutation of the three indices, and summing
//! to zero over the atoms on each index**, each within 1e-12 of the
//! tensor's largest element: the first is exact by construction, every
//! order of the indices written from one value, and the second the
//! rounding of a sum of `n_atom` blocks equal but for sign by
//! construction, a few units of `u` of the largest.
//!
//! Not gated (implied: the uncontracted third derivatives, by the
//! contraction at a random M).

use crate::common;
use crate::one_electron_hessian::fast_tests;

use std::collections::BTreeMap;

use common::{displaced, fd, random_symmetric, same_bits_on_one_and_eight_threads, skew_water};
use fb_basis::BasisSet;
use fb_basis::molecule::{
    Molecule, nuclear_charge, nuclear_repulsion_cubic, nuclear_repulsion_hessian,
};
use fb_integrals_host::s_overlap_cubic::overlap_cubic;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::t_kinetic_cubic::kinetic_cubic;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::{PointCharge, point_charges};
use fb_integrals_host::v_potential_en_cubic::potential_en_cubic;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;

/// The step of the central difference, bohr.
const H: f64 = 1e-4;
/// The bar on the asymmetry and on the sums over the atoms, relative to the
/// tensor's largest element.
const INVARIANCE_BAR: f64 = 1e-12;
/// The orbital set: f on O, d on H.
const SET: &str = "cc-pvtz";
/// The seed of M.
const SEED: u64 = 0x2792;
/// The seeds of the two directions the difference is taken along.
const DIRECTIONS: [u64; 2] = [0x2792_0001, 0x2792_0002];
/// This file's reference, `tests/data/one_electron_cubic_fd.json`.
const TEST: &str = "one_electron_cubic";
/// What the reference was taken at.
const TAKEN: fd::Taken = fd::Taken {
    h: H,
    seed: SEED,
    directions: DIRECTIONS,
};

/// The four third derivatives, each with its key into the reference.
#[derive(Clone, Copy)]
enum Integral {
    S,
    T,
    V,
    Vnn,
}

impl Integral {
    /// Its key in the reference.
    fn key(self) -> String {
        match self {
            Self::S => format!("{SET} d³S"),
            Self::T => format!("{SET} d³T"),
            Self::V => format!("{SET} d³V"),
            Self::Vnn => "d³V_nn".to_owned(),
        }
    }

    /// Its Hessian at `m`, contracted with `w` where it has a basis.
    fn hessian(self, m: &Molecule, w: &[f64]) -> Vec<f64> {
        match self {
            Self::S => overlap_hessian(&orbital(m), w),
            Self::T => kinetic_hessian(&orbital(m), w),
            Self::V => potential_en_hessian(&orbital(m), &point_charges(m), w),
            Self::Vnn => nuclear_repulsion_hessian(m),
        }
    }

    /// Its third derivative at `m`.
    fn cubic(self, m: &Molecule, w: &[f64]) -> Vec<f64> {
        match self {
            Self::S => overlap_cubic(&orbital(m), w),
            Self::T => kinetic_cubic(&orbital(m), w),
            Self::V => potential_en_cubic(&orbital(m), &point_charges(m), w),
            Self::Vnn => nuclear_repulsion_cubic(m),
        }
    }

    /// `ε`, its Hessian's absolute rounding (module docs).
    fn rounding(self, m: &Molecule, w: &[f64]) -> f64 {
        let u = f64::EPSILON / 2.0;
        match self {
            Self::Vnn => {
                let atoms = m.atoms();
                let s = atoms
                    .iter()
                    .map(|a| {
                        atoms
                            .iter()
                            .filter(|b| b.position != a.position)
                            .map(|b| {
                                let r = fb_basis::molecule::distance(a.position, b.position);
                                2.0 * f64::from(nuclear_charge(a) * nuclear_charge(b)) / r.powi(3)
                            })
                            .sum::<f64>()
                    })
                    .fold(0.0_f64, f64::max);
                (8.0 + atoms.len() as f64) * u * s
            }
            Self::V => {
                let scale = v_terms_scale(&orbital(m), &point_charges(m), w);
                w.len().isqrt() as f64 * u * scale
            }
            _ => w.len().isqrt() as f64 * u * max_abs(&self.hessian(m, w)),
        }
    }
}

/// The orbital set on `m`, primitive-normalized as the pipeline does.
fn orbital(m: &Molecule) -> BasisSet {
    fb_io::basis::resolve_basis(SET)
        .expect("a carried basis")
        .primitive_normalized()
        .place(m)
        .expect("the basis covers the molecule")
}

/// A bound on V's Hessian's terms apart: each nucleus's attraction alone,
/// its Hessian's entries in magnitude, summed over the nuclei.
fn v_terms_scale(basis: &BasisSet, charges: &[PointCharge], w: &[f64]) -> f64 {
    let n3 = 3 * charges.len();
    let mut sum = vec![0.0; n3 * n3];
    for c in 0..charges.len() {
        let mut one = charges.to_vec();
        for (i, q) in one.iter_mut().enumerate() {
            if i != c {
                q.charge = 0.0;
            }
        }
        for (s, h) in sum.iter_mut().zip(potential_en_hessian(basis, &one, w)) {
            *s += h.abs();
        }
    }
    max_abs(&sum)
}

/// The largest magnitude of `v`.
fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// The random symmetric M of the skew water.
fn weight() -> Vec<f64> {
    random_symmetric(SEED, orbital(&skew_water()).nao_sphe() as usize)
}

/// `integral`'s third derivative, `(3 n_atom)³`, after its guard, against
/// the committed five-point difference of its Hessian along each direction
/// within `1.5 ε / h`; each printed.
fn check(integral: Integral) {
    let what = integral.key();
    let reference = fd::read(TEST, &TAKEN, &what);
    let m = skew_water();
    let w = weight();
    let unit = integral.rounding(&m, &w);
    let moved_by = fd::guard(TEST, &reference, &integral.hessian(&m, &w), unit);
    let got = integral.cubic(&m, &w);
    let n3 = 3 * m.atoms().len();
    assert_eq!(got.len(), n3 * n3 * n3, "{what}: the length");
    let bar = 1.5 * unit / H;
    let mut worst = 0.0_f64;
    for (&seed, want) in DIRECTIONS.iter().zip(&reference.difference) {
        let v = fd::direction(seed, n3);
        for yz in 0..n3 * n3 {
            let cv: f64 = (0..n3).map(|x| got[x * n3 * n3 + yz] * v[x]).sum();
            worst = worst.max((cv - want[yz]).abs());
        }
    }
    println!(
        "{what}: seed {SEED:#x}, directions {DIRECTIONS:#x?}, guard moved {moved_by:.2e} of \
         {unit:.2e}, max |C| {:.3e}, max |C v - five-point| = {worst:.2e}, bar {bar:.2e}",
        max_abs(&got)
    );
    assert!(worst <= bar, "{what}: {worst:e} > {bar:e}");
}

/// `integral`'s third derivative symmetric under every permutation of its
/// indices and summing to zero over the atoms on each, within
/// [`INVARIANCE_BAR`] of its largest element; each printed.
fn invariances(integral: Integral) {
    let what = integral.key();
    let m = skew_water();
    let got = integral.cubic(&m, &weight());
    let natom = m.atoms().len();
    let n3 = 3 * natom;
    let at = |i: [usize; 3]| (i[0] * n3 + i[1]) * n3 + i[2];
    let (mut asymmetry, mut drift) = (0.0_f64, 0.0_f64);
    for x in 0..n3 {
        for y in 0..n3 {
            for z in 0..n3 {
                let v = got[at([x, y, z])];
                for p in [[x, z, y], [y, x, z], [y, z, x], [z, x, y], [z, y, x]] {
                    asymmetry = asymmetry.max((v - got[at(p)]).abs());
                }
                // The sum over the atoms on the first index, axis x % 3;
                // with the symmetry it covers the other two.
                if x < 3 {
                    let sum: f64 = (0..natom).map(|a| got[at([3 * a + x, y, z])]).sum();
                    drift = drift.max(sum.abs());
                }
            }
        }
    }
    let largest = max_abs(&got);
    println!(
        "{what}: max |C| {largest:.3e}, asymmetry / max |C| = {:.2e}, \
         max |Σ_A C| / max |C| = {:.2e}, bar {INVARIANCE_BAR:e}",
        asymmetry / largest,
        drift / largest
    );
    assert!(
        asymmetry <= INVARIANCE_BAR * largest,
        "{what}: asymmetric by {asymmetry:e}"
    );
    assert!(
        drift <= INVARIANCE_BAR * largest,
        "{what}: sums over the atoms to {drift:e}"
    );
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted: S's third derivative against its Hessian's central difference"
)]
fn the_overlap_cubic_is_the_hessians_central_difference() {
    check(Integral::S);
}

/// Slow (`docs/testing.md`, "Slow cases"): the debug build's integrals; `the_overlap_cubic_is_the_hessians_central_difference` is its
/// family's representative.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted: T's third derivative against its Hessian's central difference"
)]
fn the_kinetic_cubic_is_the_hessians_central_difference() {
    if fast_tests() {
        return;
    }
    check(Integral::T);
}

/// Slow (`docs/testing.md`, "Slow cases"): the debug build's integrals; `the_overlap_cubic_is_the_hessians_central_difference` is its
/// family's representative.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted: V's third derivative against its Hessian's central difference"
)]
fn the_attraction_cubic_is_the_hessians_central_difference() {
    if fast_tests() {
        return;
    }
    check(Integral::V);
}

#[test]
fn the_repulsion_cubic_is_the_hessians_central_difference() {
    check(Integral::Vnn);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted: the third derivatives' symmetry and translational sums"
)]
fn each_cubic_is_symmetric_and_translationally_invariant() {
    for integral in [Integral::S, Integral::T, Integral::V, Integral::Vnn] {
        invariances(integral);
    }
}

/// The generator (`docs/testing.md`, "Finite-difference references are
/// generated, not recomputed"): for each of the three, the Hessian at the
/// skew water, the guard's value, and its five-point central difference
/// along each direction,
/// `(8 (H(+h v) - H(-h v)) - (H(+2h v) - H(-2h v))) / 12h`, written to
/// `tests/data/one_electron_cubic_fd.json`. It runs only under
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
    let w = weight();
    let mut cases = BTreeMap::new();
    for integral in [Integral::S, Integral::T, Integral::V, Integral::Vnn] {
        let h = |by: f64, v: &[f64]| integral.hessian(&displaced(&m, by, v), &w);
        let difference = DIRECTIONS
            .iter()
            .map(|&seed| {
                let v = fd::direction(seed, 3 * m.atoms().len());
                let (plus, minus) = (h(H, &v), h(-H, &v));
                let (plus2, minus2) = (h(2.0 * H, &v), h(-2.0 * H, &v));
                (0..plus.len())
                    .map(|r| (8.0 * (plus[r] - minus[r]) - (plus2[r] - minus2[r])) / (12.0 * H))
                    .collect()
            })
            .collect();
        cases.insert(
            integral.key(),
            fd::Case {
                value: integral.hessian(&m, &w),
                difference,
            },
        );
    }
    fd::write(TEST, &TAKEN, &cases);
}

/// Each third derivative of S, T and V carries the same bits on one thread as
/// on eight: each task folds its own atom's pairs, and the tasks'
/// accumulators are folded in the atoms' order.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted: each third derivative on one thread and on eight"
)]
fn the_thread_count_does_not_change_a_bit() {
    let m = skew_water();
    let basis = orbital(&m);
    let w = weight();
    assert!(same_bits_on_one_and_eight_threads(|| {
        let mut c = overlap_cubic(&basis, &w);
        c.extend(kinetic_cubic(&basis, &w));
        c.extend(potential_en_cubic(&basis, &point_charges(&m), &w));
        c
    }));
}
