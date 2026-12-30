//! Computes the third derivative of the density-fitting Coulomb metric
//! contracted with a matrix.
//!
//! It is `Σ_PQ W_PQ ∂³(P|Q)/∂R_Ak ∂R_Bl ∂R_Cm`, computed on the host: plain
//! Rust on rayon's threads, no device and no kernel library.
//!
//! **The integral** is [`metric_hessian`]'s, one order up: McMurchie-
//! Davidson with one function per electron, directly in the solid
//! harmonics, a Hermite Gaussian's derivative by its center the next one
//! up. So a contracted shell pair sums its primitives' `R_tuv` once, to
//! order `la + lb + 3`, and each of the ten third derivatives by the bra's
//! center, xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz, reads that sum
//! three orders higher along its axes: the exponents stay in a scalar.
//!
//! **Translational invariance and the threads.** As
//! [`overlap_cubic`]'s: `(P|Q)` depends on `A - B` alone, so only the
//! bra's ten third derivatives of a pair of atoms are summed, they fill
//! the pair's eight `3 × 3 × 3` blocks by sign, and a shell pair on one
//! atom adds nothing; one rayon task per atom, folded in the atoms' order,
//! bitwise the same on any thread count.
//!
//! The Boys tables reach order 20 and the third derivative reads three
//! orders past the integral's, so shells through `l = 8`: the fitting
//! sets' highest, the triple-zeta acCD sets' on Sc–Zn.
//!
//! [`metric_hessian`]: crate::df_metric_hessian::metric_hessian
//! [`overlap_cubic`]: crate::s_overlap_cubic::overlap_cubic

use contracts::debug_requires;
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::{eq, le, lt};

use crate::boys::MAX_ORDER;
use crate::df_metric_gradient::primitive_sum;
use crate::gradients::{cartesian_block, gradient_shells};
use crate::hermite::HermiteCoulomb;
use crate::s_overlap_cubic::invariant_cubic;
use crate::shells::l_max;

/// Returns the third derivative of the Coulomb metric of `aux` by every
/// three of the atoms' coordinates, contracted with the symmetric part of
/// `w`.
///
/// It is `Σ_PQ W_PQ ∂³(P|Q)/∂R_Ak ∂R_Bl ∂R_Cm` over the placed aux basis
/// `aux`, `(3 n_atom)³` at `((3 A + k) 3 n_atom + 3 B + l) 3 n_atom + 3 C +
/// m`, for the spherical `w`, `naux_sphe × naux_sphe` column-major,
/// contracted with `(W + Wᵀ) / 2`. Each shell pair reads its own two blocks
/// of `w`, so no symmetrized copy is made. The result is symmetric under
/// every permutation of its three indices, exactly, and sums to zero over
/// the atoms on each index, to rounding. The coefficients are used as `aux`
/// holds them; place it `primitive_normalized()`, as
/// [`metric`](crate::df_metric::metric)'s.
///
/// ```
/// use fb_integrals_host::df_metric_cubic::metric_cubic;
///
/// let h2 = fb_io::xyz::parse_xyz("2\n\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
/// let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
///     .unwrap()
///     .primitive_normalized()
///     .place(&h2)
///     .unwrap();
/// let n = aux.nao_sphe() as usize;
/// let c = metric_cubic(&aux, &vec![1.0; n * n]);
/// assert_eq!(c.len(), 216);
/// // Along the bond: zzz of the first atom, and its sign flips with each
/// // index moved to the second.
/// let at = |a: usize, b: usize, c: usize| ((3 * a + 2) * 6 + 3 * b + 2) * 6 + 3 * c + 2;
/// assert!(c[at(0, 0, 0)] != 0.0);
/// assert_eq!(c[at(0, 0, 1)], -c[at(0, 0, 0)]);
/// assert_eq!(c[at(1, 0, 1)], c[at(0, 0, 0)]);
/// assert_eq!(c[at(1, 1, 1)], -c[at(0, 0, 0)]);
/// ```
#[debug_requires(lt!(0, aux.natoms()), "the aux basis is placed on a molecule")]
#[debug_requires(
    le!(2 * l_max(aux) + 3, MAX_ORDER),
    "no shell is past the Boys tables' l, three orders up"
)]
#[debug_requires(
    eq!(Some(w.len()), (aux.nao_sphe() as usize).checked_mul(aux.nao_sphe() as usize)),
    "w is naux_sphe × naux_sphe"
)]
#[must_use]
pub fn metric_cubic(aux: &BasisSet, w: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; (3 * aux.natoms() as usize).pow(3)];
    metric_cubic_into(aux, w, &mut c);
    c
}

/// [`metric_cubic`] written into `out`, every value of it, the
/// `(3 n_atom)³` tensor in the same order: bitwise the same tensor, which
/// [`metric_cubic`] makes by calling this.
///
/// ```
/// use fb_integrals_host::df_metric_cubic::{metric_cubic, metric_cubic_into};
///
/// let h2 = fb_io::xyz::parse_xyz("2\n\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
/// let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
///     .unwrap()
///     .primitive_normalized()
///     .place(&h2)
///     .unwrap();
/// let n = aux.nao_sphe() as usize;
/// let w: Vec<f64> = (0..n * n).map(|i| (i % 7) as f64 - 3.0).collect();
/// let mut out = vec![f64::NAN; 216];
/// metric_cubic_into(&aux, &w, &mut out);
/// let c = metric_cubic(&aux, &w);
/// assert!(c.iter().zip(&out).all(|(a, b)| a.to_bits() == b.to_bits()));
/// ```
#[debug_requires(lt!(0, aux.natoms()), "the aux basis is placed on a molecule")]
#[debug_requires(
    le!(2 * l_max(aux) + 3, MAX_ORDER),
    "no shell is past the Boys tables' l, three orders up"
)]
#[debug_requires(
    eq!(Some(w.len()), (aux.nao_sphe() as usize).checked_mul(aux.nao_sphe() as usize)),
    "w is naux_sphe × naux_sphe"
)]
#[debug_requires(
    eq!(Some(out.len()), (3 * aux.natoms() as usize).checked_pow(3)),
    "out is (3 n_atom)³"
)]
pub fn metric_cubic_into(aux: &BasisSet, w: &[f64], out: &mut [f64]) {
    let n = aux.nao_sphe() as usize;
    let views = SolidHarmonics::through(aux);
    let (shells, atoms) = gradient_shells(aux);
    let l = views.len() - 1;
    let (ncart, side) = (views[l].ncart(), 2 * l + 4);
    invariant_cubic(
        &shells,
        &atoms,
        out,
        || {
            let block = vec![0.0; ncart * ncart];
            let sum = vec![0.0; side * side * side];
            (block, sum, HermiteCoulomb::new(2 * l + 3))
        },
        |(block, sum, table), x, a, b| {
            let (va, vb) = (&views[a.l], &views[b.l]);
            cartesian_block(w, n, (a, va), (b, vb), block);
            let ncb = vb.ncart();
            let d = a.l + b.l + 4;
            primitive_sum(a, b, 3, table, sum);
            // Three orders up, xxx to zzz: the axes k <= l <= m in turn.
            let stride = [d * d, d, 1];
            let mut up = [0; 10];
            let mut t = 0;
            for k in 0..3 {
                for l in k..3 {
                    for m in l..3 {
                        up[t] = stride[k] + stride[l] + stride[m];
                        t += 1;
                    }
                }
            }
            let mut f = [0.0; 10];
            for (ma, pa) in va.powers().iter().enumerate() {
                for (mb, pb) in vb.powers().iter().enumerate() {
                    let mv = block[ma * ncb + mb];
                    if mv == 0.0 {
                        continue;
                    }
                    let at = ((pa[0] + pb[0]) * d + pa[1] + pb[1]) * d + pa[2] + pb[2];
                    for (o, step) in f.iter_mut().zip(up) {
                        *o = mv.mul_add(sum[at + step], *o);
                    }
                }
            }
            // The ket's Hermite sign, and both orders of the pair: its two
            // atoms differ.
            let sign: f64 = if b.l.is_multiple_of(2) { 2.0 } else { -2.0 };
            for (to, fk) in x.iter_mut().zip(f) {
                *to = sign.mul_add(fk, *to);
            }
        },
    );
}
