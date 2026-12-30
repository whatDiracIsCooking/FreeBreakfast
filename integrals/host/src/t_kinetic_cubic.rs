//! The kinetic energy's third nuclear derivative contracted with a
//! matrix, `Σ_μν M_μν ∂³T_μν/∂R_Ak ∂R_Bl ∂R_Cm`, computed on the host:
//! plain Rust on rayon's threads, no device and no kernel library.
//!
//! **The integral** is [`kinetic_hessian`]'s, one order up: a Cartesian
//! primitive pair's kinetic energy is
//! `T = t_x s_y s_z + s_x t_y s_z + s_x s_y t_z`, the one-axis kinetic
//! integrals read off the overlaps with the ket two powers up. Each of the
//! three products is differentiated three times by the bra's center, each
//! axis factor by `∂f_ij/∂A_x = 2a f_(i+1)j - i f_(i-1)j` for `f` either
//! `s` or `t`, so the bra's tables are taken three powers up.
//!
//! **Translational invariance and the threads.** As
//! [`overlap_cubic`]'s: `T` depends on `A - B` alone, so only the bra's
//! ten third derivatives of a pair of atoms are summed, they fill the
//! pair's eight blocks by sign, and one-atom pairs are skipped; one rayon
//! task per atom, bitwise the same on any thread count.
//!
//! [`kinetic_hessian`]: crate::t_kinetic_hessian::kinetic_hessian
//! [`overlap_cubic`]: crate::s_overlap_cubic::overlap_cubic

use contracts::debug_requires;
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::{eq, lt};

use crate::gradients::{cartesian_block, gradient_shells};
use crate::s_overlap_cubic::{bra_cubed, four, invariant_cubic};
use crate::shells::obara_saika;
use crate::t_kinetic::kinetic_axis;

/// Returns the third derivative of the kinetic energy by every three of the
/// atoms' coordinates, contracted with the symmetric part of `m`.
///
/// It is `Σ_μν M_μν ∂³T_μν/∂R_Ak ∂R_Bl ∂R_Cm` over `basis`, `(3 n_atom)³` at
/// `((3 A + k) 3 n_atom + 3 B + l) 3 n_atom + 3 C + m`, for the spherical
/// `m`, `nao_sphe × nao_sphe` column-major, contracted with `(M + Mᵀ) / 2`.
/// The result is symmetric under every permutation of its three indices,
/// exactly, and sums to zero over the atoms on each index, to rounding. The
/// coefficients are used as `basis` holds them; place it
/// `primitive_normalized()`, as [`kinetic`](crate::t_kinetic::kinetic)'s.
///
/// ```
/// use fb_integrals_host::t_kinetic_cubic::kinetic_cubic;
///
/// let h2 = fb_io::xyz::parse_xyz("2\n\nH 0 0 0\nH 0 0 1.4\n", 0, 1).unwrap();
/// let basis = fb_io::basis::resolve_basis("sto-3g")
///     .unwrap()
///     .primitive_normalized()
///     .place(&h2)
///     .unwrap();
/// let c = kinetic_cubic(&basis, &[1.0; 4]);
/// // Any order of the three indices is the same number.
/// let at = |k: usize, l: usize, m: usize| (k * 6 + l) * 6 + m;
/// assert!(c[at(2, 0, 3)] != 0.0);
/// assert_eq!(c[at(2, 0, 3)], c[at(3, 2, 0)]);
/// assert_eq!(c[at(2, 0, 3)], c[at(0, 3, 2)]);
/// ```
#[debug_requires(lt!(0, basis.natoms()), "the basis is placed on a molecule")]
#[debug_requires(
    eq!(Some(m.len()), (basis.nao_sphe() as usize).checked_mul(basis.nao_sphe() as usize)),
    "m is nao_sphe × nao_sphe"
)]
#[must_use]
pub fn kinetic_cubic(basis: &BasisSet, m: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; (3 * basis.natoms() as usize).pow(3)];
    kinetic_cubic_into(basis, m, &mut c);
    c
}

/// [`kinetic_cubic`] written into `out`, every value of it, the
/// `(3 n_atom)³` tensor in the same order: bitwise the same tensor, which
/// [`kinetic_cubic`] makes by calling this.
///
/// ```
/// use fb_integrals_host::t_kinetic_cubic::{kinetic_cubic, kinetic_cubic_into};
///
/// let h2 = fb_io::xyz::parse_xyz("2\n\nH 0 0 0\nH 0 0 1.4\n", 0, 1).unwrap();
/// let basis = fb_io::basis::resolve_basis("sto-3g")
///     .unwrap()
///     .primitive_normalized()
///     .place(&h2)
///     .unwrap();
/// let m = [0.5, -0.25, 0.75, 1.0];
/// let mut out = vec![f64::NAN; 216];
/// kinetic_cubic_into(&basis, &m, &mut out);
/// let c = kinetic_cubic(&basis, &m);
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
pub fn kinetic_cubic_into(basis: &BasisSet, m: &[f64], out: &mut [f64]) {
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
            // The overlaps reach the ket two powers up, T's own.
            let (ds, d) = (b.l + 3, b.l + 1);
            let mut sum = [0.0; 10];
            for &(ea, ca) in &a.primitives {
                for &(eb, cb) in &b.primitives {
                    // The bra three powers up, for its third derivative.
                    let s: [Vec<f64>; 3] = std::array::from_fn(|k| {
                        obara_saika(a.l + 3, b.l + 2, ea, eb, a.center[k], b.center[k])
                    });
                    let t: [Vec<f64>; 3] =
                        std::array::from_fn(|k| kinetic_axis(a.l + 3, b.l, eb, &s[k]));
                    // Both orders of the pair: its two atoms differ.
                    let c = 2.0 * ca * cb;
                    for (ia, pa) in va.powers().iter().enumerate() {
                        for (ib, pb) in vb.powers().iter().enumerate() {
                            let mv = block[ia * ncb + ib];
                            if mv == 0.0 {
                                continue;
                            }
                            let sv = [0, 1, 2].map(|k| four(ea, pa[k], |i| s[k][i * ds + pb[k]]));
                            let tv = [0, 1, 2].map(|k| four(ea, pa[k], |i| t[k][i * d + pb[k]]));
                            // `r` is the axis that carries t.
                            for r in 0..3 {
                                let f = [0, 1, 2].map(|k| if k == r { tv[k] } else { sv[k] });
                                for (o, v) in sum.iter_mut().zip(bra_cubed(f)) {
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
    );
}
