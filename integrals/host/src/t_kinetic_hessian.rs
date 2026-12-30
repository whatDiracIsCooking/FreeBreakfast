//! The kinetic energy's second nuclear derivative contracted with a
//! matrix, `Σ_μν M_μν ∂²T_μν/∂R_Ak ∂R_Bl`, computed on the host: plain
//! Rust on rayon's threads, no device and no kernel library.
//!
//! **The integral** is [`kinetic_gradient`]'s, one order up: a Cartesian
//! primitive pair's kinetic energy is
//! `T = t_x s_y s_z + s_x t_y s_z + s_x s_y t_z`, the one-axis kinetic
//! integrals read off the overlaps with the ket two powers up. Each of the
//! three products is differentiated twice by the bra's center, each axis
//! factor by `∂f_ij/∂A_x = 2a f_(i+1)j - i f_(i-1)j` for `f` either `s` or
//! `t`, so the bra's tables are taken two powers up.
//!
//! **Translational invariance and the threads.** As
//! [`overlap_hessian`]'s: `T` depends on `A - B` alone, so only the
//! bra-bra block of a pair of atoms is summed and one-atom pairs are
//! skipped; one rayon task per atom, bitwise the same on any thread count.
//!
//! [`kinetic_gradient`]: crate::t_kinetic_gradient::kinetic_gradient
//! [`overlap_hessian`]: crate::s_overlap_hessian::overlap_hessian

use contracts::debug_requires;
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::{eq, lt};

use crate::gradients::{
    GradientShell, bra_bra, by_center, cartesian_block, gradient_shells, invariant_hessian,
};
use crate::shells::obara_saika;
use crate::t_kinetic::kinetic_axis;
use crate::v_potential_en_hessian::to_spherical_blocks;

/// Returns the second derivative of the kinetic energy by every pair of
/// atoms' positions, contracted with the symmetric part of `m`.
///
/// It is `Σ_μν M_μν ∂²T_μν/∂R_Ak ∂R_Bl` over `basis`, `3 n_atom × 3 n_atom`
/// at `(3 A + k) 3 n_atom + 3 B + l`, for the spherical `m`, `nao_sphe ×
/// nao_sphe` column-major, contracted with `(M + Mᵀ) / 2`. The result is
/// symmetric, exactly, and each row sums to zero, to rounding. The
/// coefficients are used as `basis` holds them; place it
/// `primitive_normalized()`, as [`kinetic`](crate::t_kinetic::kinetic)'s.
///
/// ```
/// use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
///
/// let h2 = fb_io::xyz::parse_xyz("2\n\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
/// let basis = fb_io::basis::resolve_basis("sto-3g")
///     .unwrap()
///     .primitive_normalized()
///     .place(&h2)
///     .unwrap();
/// let h = kinetic_hessian(&basis, &[1.0; 4]);
/// // Each atom's zz is the other's, and the off-diagonal block its negative.
/// assert_eq!(h.len(), 36);
/// assert!(h[2 * 6 + 2] != 0.0);
/// assert_eq!(h[2 * 6 + 2], h[5 * 6 + 5]);
/// assert_eq!(h[2 * 6 + 5], -h[2 * 6 + 2]);
/// ```
#[debug_requires(lt!(0, basis.natoms()), "the basis is placed on a molecule")]
#[debug_requires(
    eq!(Some(m.len()), (basis.nao_sphe() as usize).checked_mul(basis.nao_sphe() as usize)),
    "m is nao_sphe × nao_sphe"
)]
#[must_use]
pub fn kinetic_hessian(basis: &BasisSet, m: &[f64]) -> Vec<f64> {
    let n = basis.nao_sphe() as usize;
    let views = SolidHarmonics::through(basis);
    let (shells, atoms) = gradient_shells(basis);
    let ncart = views[views.len() - 1].ncart();
    invariant_hessian(
        &shells,
        &atoms,
        || vec![0.0; ncart * ncart],
        |block, x, a, b| {
            let (va, vb) = (&views[a.l], &views[b.l]);
            cartesian_block(m, n, (a, va), (b, vb), block);
            let ncb = vb.ncart();
            // The overlaps reach the ket two powers up, T's own.
            let (ds, d) = (b.l + 3, b.l + 1);
            let mut sum = [0.0; 6];
            for &(ea, ca) in &a.primitives {
                for &(eb, cb) in &b.primitives {
                    // The bra two powers up, for its second derivative.
                    let s: [Vec<f64>; 3] = std::array::from_fn(|k| {
                        obara_saika(a.l + 2, b.l + 2, ea, eb, a.center[k], b.center[k])
                    });
                    let t: [Vec<f64>; 3] =
                        std::array::from_fn(|k| kinetic_axis(a.l + 2, b.l, eb, &s[k]));
                    let s_at = |k: usize, i: usize, j: usize| s[k][i * ds + j];
                    let t_at = |k: usize, i: usize, j: usize| t[k][i * d + j];
                    // An axis factor, its first and its second derivative
                    // by the bra's center.
                    let three = |f: &dyn Fn(usize, usize, usize) -> f64, k, i, j| {
                        let d1 = |i: usize| by_center(ea, i, |i| f(k, i, j));
                        [f(k, i, j), d1(i), by_center(ea, i, d1)]
                    };
                    // Both orders of the pair: its two atoms differ.
                    let c = 2.0 * ca * cb;
                    for (ia, pa) in va.powers().iter().enumerate() {
                        for (ib, pb) in vb.powers().iter().enumerate() {
                            let mv = block[ia * ncb + ib];
                            if mv == 0.0 {
                                continue;
                            }
                            let sv = [0, 1, 2].map(|k| three(&s_at, k, pa[k], pb[k]));
                            let tv = [0, 1, 2].map(|k| three(&t_at, k, pa[k], pb[k]));
                            // `r` is the axis that carries t.
                            for r in 0..3 {
                                let pick = |o: usize| {
                                    [0, 1, 2].map(|k| if k == r { tv[k][o] } else { sv[k][o] })
                                };
                                for (o, v) in sum.iter_mut().zip(bra_bra(pick(0), pick(1), pick(2)))
                                {
                                    *o += c * mv * v;
                                }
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

/// The shell pair `a`, `b`'s six second derivatives of the kinetic energy
/// by the bra's center, uncontracted, laid out as
/// [`overlap_pair`](crate::s_overlap_hessian::overlap_pair)'s. `cart`
/// holds `6 ncart_a ncart_b`.
pub(crate) fn kinetic_pair(
    (a, va): (&GradientShell, &SolidHarmonics),
    (b, vb): (&GradientShell, &SolidHarmonics),
    cart: &mut [f64],
    out: &mut [f64],
) {
    let ncb = vb.ncart();
    let size = va.ncart() * ncb;
    let cart = &mut cart[..6 * size];
    cart.fill(0.0);
    let (ds, d) = (b.l + 3, b.l + 1);
    for &(ea, ca) in &a.primitives {
        for &(eb, cb) in &b.primitives {
            let s: [Vec<f64>; 3] = std::array::from_fn(|k| {
                obara_saika(a.l + 2, b.l + 2, ea, eb, a.center[k], b.center[k])
            });
            let t: [Vec<f64>; 3] = std::array::from_fn(|k| kinetic_axis(a.l + 2, b.l, eb, &s[k]));
            let s_at = |k: usize, i: usize, j: usize| s[k][i * ds + j];
            let t_at = |k: usize, i: usize, j: usize| t[k][i * d + j];
            let three = |f: &dyn Fn(usize, usize, usize) -> f64, k, i, j| {
                let d1 = |i: usize| by_center(ea, i, |i| f(k, i, j));
                [f(k, i, j), d1(i), by_center(ea, i, d1)]
            };
            let c = ca * cb;
            for (ia, pa) in va.powers().iter().enumerate() {
                for (ib, pb) in vb.powers().iter().enumerate() {
                    let sv = [0, 1, 2].map(|k| three(&s_at, k, pa[k], pb[k]));
                    let tv = [0, 1, 2].map(|k| three(&t_at, k, pa[k], pb[k]));
                    for r in 0..3 {
                        let pick =
                            |o: usize| [0, 1, 2].map(|k| if k == r { tv[k][o] } else { sv[k][o] });
                        for (term, v) in bra_bra(pick(0), pick(1), pick(2)).into_iter().enumerate()
                        {
                            let o = &mut cart[term * size + ia * ncb + ib];
                            *o = c.mul_add(v, *o);
                        }
                    }
                }
            }
        }
    }
    to_spherical_blocks(cart, (va, vb), out);
}
