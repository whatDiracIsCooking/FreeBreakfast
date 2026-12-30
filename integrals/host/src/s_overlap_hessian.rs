//! The overlap's second nuclear derivative contracted with a matrix,
//! `Σ_μν M_μν ∂²S_μν/∂R_Ak ∂R_Bl`, computed on the host: plain Rust on
//! rayon's threads, no device and no kernel library.
//!
//! **The integral** is [`overlap_gradient`]'s, one order up: a Cartesian
//! primitive pair's overlap factors over the axes, `S = s_x s_y s_z`, and
//! the derivative by the bra's center touches its own axis alone,
//! `∂s_ij/∂A_x = 2a s_(i+1)j - i s_(i-1)j`. Applied twice it reads the
//! bra's overlaps two powers up, and the six second derivatives by the
//! bra's center are the products of each axis's value, first and second
//! derivative.
//!
//! **Translational invariance.** `S` depends on `A - B` alone, so the
//! bra-bra block of a shell pair is also its ket-ket block and minus both
//! mixed ones, and a shell pair on one atom adds nothing
//! (`docs/hessian.md`, "What the gradient's rules become"): only the
//! bra-bra block is summed, six values a pair of atoms.
//!
//! **The matrix and the threads.** As [`overlap_gradient`]'s: `n × n`
//! column-major over the solid harmonics, only `(M + Mᵀ) / 2` reaching the
//! result, each shell pair carrying its own block to its Cartesian
//! functions, one rayon task per atom, each gathering its own atom's
//! blocks, the diagonal ones summed in the atoms' order: bitwise the same
//! on any thread count.
//!
//! [`overlap_gradient`]: crate::s_overlap_gradient::overlap_gradient

use contracts::debug_requires;
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::{eq, lt};

use crate::gradients::{
    GradientShell, bra_bra, by_center, cartesian_block, gradient_shells, invariant_hessian,
};
use crate::shells::obara_saika;
use crate::v_potential_en_hessian::to_spherical_blocks;

/// Returns the second derivative of the overlap by every pair of atoms'
/// positions, contracted with the symmetric part of `m`.
///
/// It is `Σ_μν M_μν ∂²S_μν/∂R_Ak ∂R_Bl` over `basis`, `3 n_atom × 3 n_atom`
/// at `(3 A + k) 3 n_atom + 3 B + l`, for the spherical `m`, `nao_sphe ×
/// nao_sphe` column-major, contracted with `(M + Mᵀ) / 2`. The result is
/// symmetric, exactly, and each row sums to zero, to rounding. The
/// coefficients are used as `basis` holds them; place it
/// `primitive_normalized()`, as [`overlap`](crate::s_overlap::overlap)'s.
///
/// ```
/// use fb_integrals_host::s_overlap_hessian::overlap_hessian;
///
/// let water = fb_io::xyz::parse_xyz("3\n\nO 0 0 0\nH 0 0.76 0.59\nH 0 -0.76 0.59\n", 0, 1)
///     .unwrap();
/// let basis = fb_io::basis::resolve_basis("sto-3g")
///     .unwrap()
///     .primitive_normalized()
///     .place(&water)
///     .unwrap();
/// let n = basis.nao_sphe() as usize;
/// let h = overlap_hessian(&basis, &vec![1.0; n * n]);
/// // Translationally invariant: each row sums to zero, and symmetric.
/// assert_eq!(h.len(), 81);
/// for r in 0..9 {
///     assert!(h[9 * r..9 * r + 9].iter().sum::<f64>().abs() <= 1e-14);
///     for c in 0..9 {
///         assert_eq!(h[9 * r + c], h[9 * c + r]);
///     }
/// }
/// ```
#[debug_requires(lt!(0, basis.natoms()), "the basis is placed on a molecule")]
#[debug_requires(
    eq!(Some(m.len()), (basis.nao_sphe() as usize).checked_mul(basis.nao_sphe() as usize)),
    "m is nao_sphe × nao_sphe"
)]
#[must_use]
pub fn overlap_hessian(basis: &BasisSet, m: &[f64]) -> Vec<f64> {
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
            let d = b.l + 1;
            let mut sum = [0.0; 6];
            for &(ea, ca) in &a.primitives {
                for &(eb, cb) in &b.primitives {
                    // The bra two powers up, for its second derivative.
                    let s: [Vec<f64>; 3] = std::array::from_fn(|k| {
                        obara_saika(a.l + 2, b.l, ea, eb, a.center[k], b.center[k])
                    });
                    let at = |k: usize, i: usize, j: usize| s[k][i * d + j];
                    let d1 = |k: usize, i: usize, j: usize| by_center(ea, i, |i| at(k, i, j));
                    // Both orders of the pair: its two atoms differ.
                    let c = 2.0 * ca * cb;
                    for (ia, pa) in va.powers().iter().enumerate() {
                        for (ib, pb) in vb.powers().iter().enumerate() {
                            let mv = block[ia * ncb + ib];
                            if mv == 0.0 {
                                continue;
                            }
                            let v = [0, 1, 2].map(|k| at(k, pa[k], pb[k]));
                            let dv = [0, 1, 2].map(|k| d1(k, pa[k], pb[k]));
                            let dd = [0, 1, 2].map(|k| by_center(ea, pa[k], |i| d1(k, i, pb[k])));
                            for (o, t) in sum.iter_mut().zip(bra_bra(v, dv, dd)) {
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

/// The shell pair `a`, `b`'s six second derivatives of the overlap by the
/// bra's center, xx, xy, xz, yy, yz, zz, uncontracted, into `out`, each a
/// spherical `nsph_a × nsph_b` block at `(term nsph_a + μ) nsph_b + ν`;
/// the ket-ket block is the same and both mixed ones its negative. `cart`
/// holds `6 ncart_a ncart_b`.
pub(crate) fn overlap_pair(
    (a, va): (&GradientShell, &SolidHarmonics),
    (b, vb): (&GradientShell, &SolidHarmonics),
    cart: &mut [f64],
    out: &mut [f64],
) {
    let ncb = vb.ncart();
    let size = va.ncart() * ncb;
    let cart = &mut cart[..6 * size];
    cart.fill(0.0);
    let d = b.l + 1;
    for &(ea, ca) in &a.primitives {
        for &(eb, cb) in &b.primitives {
            let s: [Vec<f64>; 3] = std::array::from_fn(|k| {
                obara_saika(a.l + 2, b.l, ea, eb, a.center[k], b.center[k])
            });
            let at = |k: usize, i: usize, j: usize| s[k][i * d + j];
            let d1 = |k: usize, i: usize, j: usize| by_center(ea, i, |i| at(k, i, j));
            let c = ca * cb;
            for (ia, pa) in va.powers().iter().enumerate() {
                for (ib, pb) in vb.powers().iter().enumerate() {
                    let v = [0, 1, 2].map(|k| at(k, pa[k], pb[k]));
                    let dv = [0, 1, 2].map(|k| d1(k, pa[k], pb[k]));
                    let dd = [0, 1, 2].map(|k| by_center(ea, pa[k], |i| d1(k, i, pb[k])));
                    for (term, t) in bra_bra(v, dv, dd).into_iter().enumerate() {
                        let o = &mut cart[term * size + ia * ncb + ib];
                        *o = c.mul_add(t, *o);
                    }
                }
            }
        }
    }
    to_spherical_blocks(cart, (va, vb), out);
}
