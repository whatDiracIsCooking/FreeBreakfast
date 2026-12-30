//! The overlap's third nuclear derivative contracted with a matrix,
//! `Σ_μν M_μν ∂³S_μν/∂R_Ak ∂R_Bl ∂R_Cm`, computed on the host: plain
//! Rust on rayon's threads, no device and no kernel library.
//!
//! **The integral** is [`overlap_hessian`]'s, one order up: a Cartesian
//! primitive pair's overlap factors over the axes, `S = s_x s_y s_z`, and
//! the derivative by the bra's center touches its own axis alone,
//! `∂s_ij/∂A_x = 2a s_(i+1)j - i s_(i-1)j`. Applied three times it reads
//! the bra's overlaps three powers up, and the ten third derivatives by
//! the bra's center, xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz, are
//! the products of each axis's value and its first three derivatives
//! (`bra_cubed`).
//!
//! **Translational invariance.** `S` depends on `A - B` alone, so each
//! derivative moved from the bra's center to the ket's changes the sign:
//! the bra's ten values `X_AB` of a pair of atoms fill all eight of the
//! pair's `3 × 3 × 3` blocks, `(-1)^q X_AB` for the `q` indices on `B`,
//! and a shell pair on one atom adds nothing. Only the bra's ten are
//! summed (`invariant_cubic`).
//!
//! **The matrix and the threads.** As [`overlap_hessian`]'s: `n × n`
//! column-major over the solid harmonics, only `(M + Mᵀ) / 2` reaching the
//! result, each shell pair carrying its own block to its Cartesian
//! functions, one rayon task per atom gathering its own atom's `X_AB`,
//! folded into the tensor in the atoms' order: bitwise the same on any
//! thread count.
//!
//! [`overlap_hessian`]: crate::s_overlap_hessian::overlap_hessian

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::{eq, lt};

use crate::gradients::{GradientShell, by_center, cartesian_block, gradient_shells, per_atom};
use crate::shells::obara_saika;

/// Returns the third derivative of the overlap by every three of the atoms'
/// coordinates, contracted with the symmetric part of `m`.
///
/// It is `Σ_μν M_μν ∂³S_μν/∂R_Ak ∂R_Bl ∂R_Cm` over `basis`, `(3 n_atom)³` at
/// `((3 A + k) 3 n_atom + 3 B + l) 3 n_atom + 3 C + m`, for the spherical
/// `m`, `nao_sphe × nao_sphe` column-major, contracted with `(M + Mᵀ) / 2`.
/// The result is symmetric under every permutation of its three indices,
/// exactly, and sums to zero over the atoms on each index, to rounding. The
/// coefficients are used as `basis` holds them; place it
/// `primitive_normalized()`, as [`overlap`](crate::s_overlap::overlap)'s.
///
/// ```
/// use fb_integrals_host::s_overlap_cubic::overlap_cubic;
///
/// let h2 = fb_io::xyz::parse_xyz("2\n\nH 0 0 0\nH 0 0 1.4\n", 0, 1).unwrap();
/// let basis = fb_io::basis::resolve_basis("sto-3g")
///     .unwrap()
///     .primitive_normalized()
///     .place(&h2)
///     .unwrap();
/// let c = overlap_cubic(&basis, &[1.0; 4]);
/// assert_eq!(c.len(), 216);
/// // Along the bond: zzz of the first atom, and its sign flips with each
/// // index moved to the second.
/// let at = |a: usize, b: usize, c: usize| ((3 * a + 2) * 6 + 3 * b + 2) * 6 + 3 * c + 2;
/// assert!(c[at(0, 0, 0)] != 0.0);
/// assert_eq!(c[at(0, 0, 1)], -c[at(0, 0, 0)]);
/// assert_eq!(c[at(1, 0, 1)], c[at(0, 0, 0)]);
/// assert_eq!(c[at(1, 1, 1)], -c[at(0, 0, 0)]);
/// ```
#[debug_requires(lt!(0, basis.natoms()), "the basis is placed on a molecule")]
#[debug_requires(
    eq!(Some(m.len()), (basis.nao_sphe() as usize).checked_mul(basis.nao_sphe() as usize)),
    "m is nao_sphe × nao_sphe"
)]
#[must_use]
pub fn overlap_cubic(basis: &BasisSet, m: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; (3 * basis.natoms() as usize).pow(3)];
    overlap_cubic_into(basis, m, &mut c);
    c
}

/// [`overlap_cubic`] written into `out`, every value of it, the
/// `(3 n_atom)³` tensor in the same order: bitwise the same tensor, which
/// [`overlap_cubic`] makes by calling this.
///
/// ```
/// use fb_integrals_host::s_overlap_cubic::{overlap_cubic, overlap_cubic_into};
///
/// let h2 = fb_io::xyz::parse_xyz("2\n\nH 0 0 0\nH 0 0 1.4\n", 0, 1).unwrap();
/// let basis = fb_io::basis::resolve_basis("sto-3g")
///     .unwrap()
///     .primitive_normalized()
///     .place(&h2)
///     .unwrap();
/// let m = [0.5, -0.25, 0.75, 1.0];
/// let mut out = vec![f64::NAN; 216];
/// overlap_cubic_into(&basis, &m, &mut out);
/// let c = overlap_cubic(&basis, &m);
/// assert!(c.iter().zip(&out).all(|(a, b)| a.to_bits() == b.to_bits()));
/// ```
#[debug_requires(lt!(0, basis.natoms()), "the basis is placed on a molecule")]
#[debug_requires(
    eq!(Some(m.len()), (basis.nao_sphe() as usize).checked_mul(basis.nao_sphe() as usize)),
    "m is nao_sphe × nao_sphe"
)]
#[debug_requires(
    eq!(Some(out.len()), (3 * basis.natoms() as usize).checked_pow(3)),
    "out is (3 n_atom)³"
)]
pub fn overlap_cubic_into(basis: &BasisSet, m: &[f64], out: &mut [f64]) {
    let n = basis.nao_sphe() as usize;
    let views = SolidHarmonics::through(basis);
    let (shells, atoms) = gradient_shells(basis);
    let ncart = views[views.len() - 1].ncart();
    invariant_cubic(
        &shells,
        &atoms,
        out,
        || vec![0.0; ncart * ncart],
        |block, x, a, b| {
            let (va, vb) = (&views[a.l], &views[b.l]);
            cartesian_block(m, n, (a, va), (b, vb), block);
            let ncb = vb.ncart();
            let d = b.l + 1;
            let mut sum = [0.0; 10];
            for &(ea, ca) in &a.primitives {
                for &(eb, cb) in &b.primitives {
                    // The bra three powers up, for its third derivative.
                    let s: [Vec<f64>; 3] = std::array::from_fn(|k| {
                        obara_saika(a.l + 3, b.l, ea, eb, a.center[k], b.center[k])
                    });
                    let at = |k: usize, i: usize, j: usize| s[k][i * d + j];
                    // Both orders of the pair: its two atoms differ.
                    let c = 2.0 * ca * cb;
                    for (ia, pa) in va.powers().iter().enumerate() {
                        for (ib, pb) in vb.powers().iter().enumerate() {
                            let mv = block[ia * ncb + ib];
                            if mv == 0.0 {
                                continue;
                            }
                            let f = [0, 1, 2].map(|k| four(ea, pa[k], |i| at(k, i, pb[k])));
                            for (o, t) in sum.iter_mut().zip(bra_cubed(f)) {
                                *o += c * mv * t;
                            }
                        }
                    }
                }
            }
            for (o, v) in x.iter_mut().zip(sum) {
                *o += v;
            }
        },
    )
}

/// An axis factor `f(i)` and its first three derivatives by its own
/// center, exponent `a`: `f` is read to `i + 3`.
pub(crate) fn four(a: f64, i: usize, f: impl Fn(usize) -> f64) -> [f64; 4] {
    let d1 = |i: usize| by_center(a, i, &f);
    let d2 = |i: usize| by_center(a, i, d1);
    [f(i), d1(i), d2(i), by_center(a, i, d2)]
}

/// The place of the axes `k <= l <= m` among the ten third derivatives by
/// one center, xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz, at every
/// order of the three.
const CUBED: [[[usize; 3]; 3]; 3] = {
    let mut table = [[[0; 3]; 3]; 3];
    let mut next = 0;
    let mut k = 0;
    while k < 3 {
        let mut l = k;
        while l < 3 {
            let mut m = l;
            while m < 3 {
                table[k][l][m] = next;
                table[k][m][l] = next;
                table[l][k][m] = next;
                table[l][m][k] = next;
                table[m][k][l] = next;
                table[m][l][k] = next;
                next += 1;
                m += 1;
            }
            l += 1;
        }
        k += 1;
    }
    table
};

/// The ten third derivatives by the bra's center, in [`CUBED`]'s order, of
/// a product of three axis factors, from `f[k][o]`, axis `k`'s factor
/// differentiated `o` times by that center.
pub(crate) fn bra_cubed(f: [[f64; 4]; 3]) -> [f64; 10] {
    let mut out = [0.0; 10];
    for k in 0..3 {
        for l in k..3 {
            for m in l..3 {
                let mut o = [0; 3];
                o[k] += 1;
                o[l] += 1;
                o[m] += 1;
                out[CUBED[k][l][m]] = f[0][o[0]] * f[1][o[1]] * f[2][o[2]];
            }
        }
    }
    out
}

/// `Σ` over the shell pairs of `shells` on two atoms of a translationally
/// invariant integral's third derivative, the `(3 n_atom)³` tensor at
/// `((3 A + k) 3 n_atom + 3 B + l) 3 n_atom + 3 C + m`, written into `c`,
/// every value of it. `pair` adds a
/// pair's ten bra derivatives, [`CUBED`]'s order, both orders of the pair
/// included, into the slice it is handed; the integral depends on `A - B`
/// alone, so that `X_AB` fills each of the pair's eight blocks with the
/// sign `(-1)^q`, `q` the indices on `B`, and a pair on one atom adds
/// nothing. Each task of [`per_atom`] gathers its atom's `X_AB` for every
/// `B < A`, `10 n_atom` doubles, and the fold writes the six blocks that
/// mix the two atoms and adds into `(A, A, A)` and `(B, B, B)`, in the
/// atoms' order.
pub(crate) fn invariant_cubic<S: Send>(
    shells: &[GradientShell],
    atoms: &[Range<usize>],
    c: &mut [f64],
    init: impl Fn() -> S + Sync + Send,
    pair: impl Fn(&mut S, &mut [f64], &GradientShell, &GradientShell) + Sync + Send,
) {
    let n3 = 3 * atoms.len();
    c.fill(0.0);
    per_atom(
        shells,
        atoms,
        false,
        10 * atoms.len(),
        init,
        |scratch, x, a, b| pair(scratch, &mut x[10 * b.atom..10 * b.atom + 10], a, b),
        |a, x| {
            for (b, x) in x.as_chunks::<10>().0.iter().enumerate().take(a) {
                let pair = [a, b];
                // Bit q of `sides` puts index q on B.
                for sides in 0..8_usize {
                    let at = [0, 1, 2].map(|q| 3 * pair[(sides >> q) & 1]);
                    let odd = sides.count_ones() % 2 == 1;
                    let one_atom = sides == 0 || sides == 7;
                    for (k, plane) in CUBED.iter().enumerate() {
                        for (l, row) in plane.iter().enumerate() {
                            for (m, &t) in row.iter().enumerate() {
                                let v = if odd { -x[t] } else { x[t] };
                                let o = &mut c[((at[0] + k) * n3 + at[1] + l) * n3 + at[2] + m];
                                if one_atom {
                                    *o += v;
                                } else {
                                    *o = v;
                                }
                            }
                        }
                    }
                }
            }
        },
    );
}
