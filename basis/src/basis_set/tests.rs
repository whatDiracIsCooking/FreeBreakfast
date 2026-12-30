#![expect(clippy::cast_sign_loss, reason = "test sizes are literals")]

use super::*;
use crate::moments_tests::{monomial_gram, row_of};
use crate::{Primitive, ShellStamp, cartesian_powers};
use fb_core::types::Double3;
use std::f64::consts::PI;

/// U of `basis`, into a `Vec` of its size.
fn transform(basis: &BasisSet) -> Vec<f64> {
    let mut u = vec![0.0; basis.nao_cart() as usize * basis.nao_sphe() as usize];
    spherical_transform_matrix(basis, &mut u);
    u
}

const ORIGIN: Double3 = Double3 {
    x: 0.0,
    y: 0.0,
    z: 0.0,
};

/// A one-primitive shell of momentum `l` at the origin.
fn shell(l: i32, exponent: f64, coefficient: f64) -> Shell {
    Shell::new(
        l,
        vec![Primitive {
            exponent,
            coefficient,
        }],
        ORIGIN,
    )
}

/// `BasisSet.EmptyBasisHasNoFunctions`.
#[test]
fn empty_basis_has_no_functions() {
    let basis = BasisSet::default();
    assert_eq!(basis.nshells(), 0);
    assert_eq!(basis.nao_cart(), 0);
    assert_eq!(basis.nao_sphe(), 0);
    assert!(transform(&basis).is_empty());
    // An empty shell list is the same basis.
    let built = BasisSet::new(Vec::new());
    assert_eq!(built.nao_cart(), 0);
    assert_eq!(built.nao_sphe(), 0);
}

/// `BasisSet.NameIsWhatTheConstructorWasGiven`.
#[test]
fn name_is_what_the_constructor_was_given() {
    assert!(BasisSet::new(vec![shell(0, 1.0, 1.0)]).name().is_empty());
    assert!(
        BasisSet::with_atoms(vec![shell(0, 1.0, 1.0)], vec![0, 1], "")
            .name()
            .is_empty()
    );
    let named = BasisSet::with_atoms(vec![shell(0, 1.0, 1.0)], vec![0, 1], "sto-3g");
    assert_eq!(named.name(), "sto-3g");
    assert_eq!(named.natoms(), 1);
}

/// The acceptance check: for a basis with every momentum through f, the
/// counts, offsets and transform shape are the C++ values exactly, as a
/// program over `basis.h`'s own `function_count_cart` /
/// `function_count_sphe` printed them (cart 1, 3, 6, 10 at 0, 1, 4, 10;
/// spherical 1, 3, 5, 7 at 0, 1, 4, 9; 20 and 16 in all).
#[test]
fn layouts_through_f_are_the_cpp_integers() {
    let basis = BasisSet::new((0..=3).map(|l| shell(l, 1.0, 1.0)).collect());
    let counts: Vec<[u32; 2]> = basis
        .shells()
        .iter()
        .map(|s| [s.function_count_cart(), s.function_count_sphe()])
        .collect();
    assert_eq!(counts, [[1, 1], [3, 3], [6, 5], [10, 7]]);
    let offsets: Vec<[u32; 2]> = (0..basis.nshells())
        .map(|s| [basis.ao_offset_cart(s), basis.ao_offset_sphe(s)])
        .collect();
    assert_eq!(offsets, [[0, 0], [1, 1], [4, 4], [10, 9]]);
    assert_eq!(basis.nao_cart(), 20);
    assert_eq!(basis.nao_sphe(), 16);
    assert_eq!(transform(&basis).len(), 20 * 16);
}

/// `BasisSet.SphericalTransformMatrixIsIdentityBelowD`.
#[test]
fn spherical_transform_matrix_is_identity_below_d() {
    // s and p are the same functions in either convention.
    let basis = BasisSet::new(vec![
        shell(0, 1.0, 1.0),
        shell(1, 1.0, 1.0),
        shell(0, 0.5, 1.0),
    ]);
    let n = basis.nao_cart() as usize;
    assert_eq!(basis.nao_sphe() as usize, n);
    let u = transform(&basis);
    assert_eq!(u.len(), n * n);
    for i in 0..n {
        for j in 0..n {
            assert_eq!(u[i + j * n], if i == j { 1.0 } else { 0.0 }, "{i},{j}");
        }
    }
}

/// `BasisSet.SphericalShellOverlapTransformsToIdentity`, at its 1e-12:
/// for one normalized primitive at one center the Cartesian overlap is
/// `S_pq = c² (π/2α)^{3/2} G(p, q) / (4α)^l` in closed form, and `Uᵀ S U`
/// must be the identity on the spherical block.
#[test]
fn spherical_shell_overlap_transforms_to_identity() {
    for l in 2..=4 {
        let alpha = 1.3;
        let stamp = ShellStamp::new(
            l,
            vec![Primitive {
                exponent: alpha,
                coefficient: 1.0,
            }],
        );
        let basis = BasisSet::new(vec![stamp.primitive_normalized().place(ORIGIN)]);
        let c = basis.shells()[0].primitives()[0].coefficient;
        let powers = cartesian_powers(l);
        let ncart = basis.nao_cart() as usize;
        let nsph = basis.nao_sphe() as usize;
        assert_eq!(nsph, 2 * l as usize + 1);

        let u = transform(&basis);
        for m1 in 0..nsph {
            for m2 in 0..nsph {
                let mut s = 0.0;
                for p in 0..ncart {
                    for q in 0..ncart {
                        let s_pq = c
                            * c
                            * (PI / (2.0 * alpha)).powf(1.5)
                            * monomial_gram(powers[p], powers[q])
                            / (4.0 * alpha).powi(l);
                        s += u[p + m1 * ncart] * s_pq * u[q + m2 * ncart];
                    }
                }
                let expected = if m1 == m2 { 1.0 } else { 0.0 };
                assert!(
                    (s - expected).abs() <= 1e-12,
                    "l = {l} m1 = {m1} m2 = {m2}: {s}"
                );
            }
        }
    }
}

/// `BasisSet.SphericalTransformMatrixPlacesBlocksAtOffsets`, at its
/// 1e-15: s then d, a 7 × 6 block-diagonal `U`.
#[test]
fn spherical_transform_matrix_places_blocks_at_offsets() {
    let basis = BasisSet::new(vec![shell(0, 1.0, 1.0), shell(2, 1.0, 1.0)]);
    let ncol = basis.nao_sphe() as usize;
    assert_eq!(basis.nao_cart(), 7);
    assert_eq!(ncol, 6);
    let u = transform(&basis);
    let d = solid_harmonic_block(2);
    assert_eq!(u[0], 1.0);
    for j in 1..ncol {
        assert_eq!(u[j * 7], 0.0); // s row, d columns
    }
    for i in 1..7 {
        assert_eq!(u[i], 0.0); // d rows, s column
        for j in 0..5 {
            let expected = 3.0_f64.sqrt() * d[(i - 1) + j * 6];
            assert!((u[i + (1 + j) * 7] - expected).abs() <= 1e-15, "{i},{j}");
        }
    }
}

/// `BasisSet.SphericalTransformMatrixIsNotOrthonormal`: the d_xy column
/// (`m = -2`) is `sqrt(3)` in the xy row and zero elsewhere, so its
/// `Uᵀ U` diagonal is 3.
#[test]
fn spherical_transform_matrix_is_not_orthonormal() {
    let basis = BasisSet::new(vec![shell(2, 1.0, 1.0)]);
    let ncart = basis.nao_cart() as usize;
    let nsph = basis.nao_sphe() as usize;
    let u = transform(&basis);
    assert_eq!(u.len(), ncart * nsph);

    let mut utu = vec![0.0; nsph * nsph];
    for a in 0..nsph {
        for b in 0..nsph {
            for i in 0..ncart {
                utu[a + b * nsph] += u[i + a * ncart] * u[i + b * ncart];
            }
        }
    }
    assert!((u[row_of(2, [1, 1, 0])] - 3.0_f64.sqrt()).abs() <= 1e-15);
    assert!((utu[0] - 3.0).abs() <= 1e-14);
    let mut off_identity = 0.0_f64;
    for a in 0..nsph {
        for b in 0..nsph {
            let id = if a == b { 1.0 } else { 0.0 };
            off_identity = off_identity.max((utu[a + b * nsph] - id).abs());
        }
    }
    assert!(off_identity > 1.0, "{off_identity}");
}
