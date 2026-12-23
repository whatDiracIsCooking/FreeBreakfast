//! S^x, T^x and V^x as matrices, on a skew water (no symmetry to hide a
//! sign) in cc-pVDZ and cc-pVTZ, at a run of each one atom and of every
//! atom.
//!
//! **Against the gradients.** Each matrix contracted with a random
//! symmetric M, `Σ_μν M_μν X_μν`, is the crate's gradient at that M for
//! its coordinate: the same primitives, carried to the solid harmonics
//! before the contraction instead of after it, so the two differ by the
//! rounding of sums in another order, within 1e-12 of the gradient's
//! largest entry.
//!
//! **Symmetric.** The rows above a shell's are the mirror of its columns,
//! bitwise; a shell's block with itself is formed whole, each value from
//! its own primitive sums, so within 1e-12 of the matrix's largest entry.

use crate::common;
use crate::one_electron_hessian::fast_tests;

use std::ops::Range;

use common::same_bits_on_one_and_eight_threads;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::types::Double3;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::s_overlap_gradient::overlap_gradient;
use fb_integrals_host::t_kinetic_gradient::kinetic_gradient;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_gradient::potential_en_gradient;

/// The bar against the gradient, relative to its largest entry, and on
/// each matrix's asymmetry, relative to its largest entry.
const BAR: f64 = 1e-12;
/// The orbital sets.
const SETS: [&str; 2] = ["cc-pvdz", "cc-pvtz"];

/// A water with no symmetry, bohr.
fn water() -> Molecule {
    let m = fb_io::xyz::parse_xyz("3\n\nO 0 0 0\nH 0 0 1\nH 0 1 0\n", 0, 1).expect("an XYZ");
    let at = [[0.0, 0.0, 0.0], [1.43, 0.21, -1.07], [-1.38, 0.35, -1.12]];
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

/// The set `name` on `m`, primitive-normalized as the pipeline does.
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
    let mut state: u64 = 0x2146;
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

/// The runs each case takes: each atom alone, then every atom.
fn runs(natom: usize) -> Vec<Range<usize>> {
    let mut runs: Vec<Range<usize>> = (0..natom).map(|a| a..a + 1).collect();
    runs.push(0..natom);
    runs
}

/// `stack(basis, run, out)` at every run of every set: each matrix
/// contracted with M against `gradient(basis, M)` at its coordinate, and
/// its asymmetry, each within [`BAR`], printed.
fn check(
    what: &str,
    stack: impl Fn(&BasisSet, Range<usize>, &mut [f64]),
    gradient: impl Fn(&BasisSet, &[f64]) -> Vec<f64>,
) {
    let m = water();
    for name in SETS {
        let basis = orbital(name, &m);
        let n = basis.nao_sphe() as usize;
        let w = random_symmetric(n);
        let want = gradient(&basis, &w);
        let scale = max_abs(&want);
        for run in runs(m.atoms().len()) {
            let mut out = vec![0.0; 3 * run.len() * n * n];
            stack(&basis, run.clone(), &mut out);
            let (mut worst, mut asymmetry) = (0.0_f64, 0.0_f64);
            for (c, x) in out.chunks_exact(n * n).enumerate() {
                let contracted: f64 = x.iter().zip(&w).map(|(x, w)| x * w).sum();
                worst = worst.max((contracted - want[3 * run.start + c]).abs());
                let mut skew = 0.0_f64;
                for q in 0..n {
                    for p in 0..q {
                        skew = skew.max((x[p + n * q] - x[q + n * p]).abs());
                    }
                }
                asymmetry = asymmetry.max(skew / max_abs(x));
            }
            println!(
                "{what} {name} atoms {run:?}: n {n}, max |g| {scale:.3e}, \
                 max |X·M - g| / max |g| = {:.2e}, max |X - Xᵀ| / max |X| = {asymmetry:.2e}",
                worst / scale
            );
            assert!(worst <= BAR * scale, "{what} {name} {run:?}: {worst:e}");
            assert!(asymmetry <= BAR, "{what} {name} {run:?}: {asymmetry:e}");
        }
    }
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): S's derivative contracted against its gradient"
)]
fn the_overlap_derivative_contracted_is_its_gradient() {
    check("S^x", overlap_derivative_into, overlap_gradient);
}

/// Slow (`docs/testing.md`, "Slow cases"): the debug build's integrals; `the_overlap_derivative_contracted_is_its_gradient` is its
/// family's representative.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): T's derivative contracted against its gradient"
)]
fn the_kinetic_derivative_contracted_is_its_gradient() {
    if fast_tests() {
        return;
    }
    check("T^x", kinetic_derivative_into, kinetic_gradient);
}

/// Slow (`docs/testing.md`, "Slow cases"): the debug build's integrals; `the_overlap_derivative_contracted_is_its_gradient` is its
/// family's representative.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): V's derivative contracted against its gradient"
)]
fn the_potential_derivative_contracted_is_its_gradient() {
    if fast_tests() {
        return;
    }
    let charges = point_charges(&water());
    check(
        "V^x",
        |basis, run, out| potential_en_derivative_into(basis, &charges, run, out),
        |basis, w| potential_en_gradient(basis, &charges, w),
    );
}

/// The three carry the same bits on one thread as on eight: each value is
/// written once, by the task of its column's shell.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): each derivative on one thread and on eight"
)]
fn the_thread_count_does_not_change_a_bit() {
    let m = water();
    let basis = orbital(SETS[0], &m);
    let charges = point_charges(&m);
    let n = basis.nao_sphe() as usize;
    assert!(same_bits_on_one_and_eight_threads(|| {
        let mut out = vec![0.0; 3 * 9 * n * n];
        let (s, rest) = out.split_at_mut(9 * n * n);
        let (t, v) = rest.split_at_mut(9 * n * n);
        overlap_derivative_into(&basis, 0..3, s);
        kinetic_derivative_into(&basis, 0..3, t);
        potential_en_derivative_into(&basis, &charges, 0..3, v);
        out
    }));
}
