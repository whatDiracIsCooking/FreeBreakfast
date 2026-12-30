//! The kinetic energy's nuclear derivative contracted with a matrix,
//! `Σ_μν M_μν ∂T_μν/∂R_Ak`, computed on the host: plain Rust on rayon's
//! threads, no device and no kernel library.
//!
//! **The integral.** A Cartesian primitive pair's kinetic energy is
//! `T = t_x s_y s_z + s_x t_y s_z + s_x s_y t_z`, the one-axis overlaps
//! `s_ij` by Obara-Saika and the one-axis kinetic integrals read off them,
//! the ket differentiated twice,
//!
//! ```text
//! t_ij = b (2j + 1) s_ij - 2 b² s_i(j+2) - j (j - 1) s_i(j-2) / 2
//! ```
//!
//! (as [`kinetic_via_cartesian`] builds it). The derivative by the bra's
//! center along `k` touches its own axis alone, on both factors,
//! `∂f_ij/∂A_x = 2a f_(i+1)j - i f_(i-1)j` for `f` either `s` or `t`, so
//! the bra's overlaps are taken one power up and the ket's two:
//!
//! ```text
//! ∂T/∂A_x = ∂t_x s_y s_z + ∂s_x (t_y s_z + s_y t_z)
//! ```
//!
//! `T` depends on `A - B` alone, so the ket's derivative is the bra's
//! negated, and a shell pair on one atom adds nothing: it is skipped.
//!
//! **The matrix.** As [`overlap_gradient`]'s: `n × n` column-major over
//! the solid harmonics, only `(M + Mᵀ) / 2` reaching the result, each shell
//! pair carrying its own block to its Cartesian functions, one rayon task
//! per atom, bitwise the same on any thread count.
//!
//! [`kinetic_via_cartesian`]: crate::t_kinetic::kinetic_via_cartesian
//! [`overlap_gradient`]: crate::s_overlap_gradient::overlap_gradient

use contracts::debug_requires;
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::{eq, lt};

use crate::gradients::{by_center, cartesian_block, gradient_shells, per_atom};
use crate::shells::obara_saika;
use crate::t_kinetic::kinetic_axis;

/// Returns the derivative of the kinetic energy by every atom's position,
/// contracted with the symmetric part of `m`.
///
/// It is `Σ_μν M_μν ∂T_μν/∂R_Ak` over `basis`, `n_atom × 3` at `3 A + k`,
/// for the spherical `m`, `nao_sphe × nao_sphe` column-major, contracted
/// with `(M + Mᵀ) / 2`. The coefficients are used as `basis` holds them;
/// place it `primitive_normalized()`, as
/// [`kinetic`](crate::t_kinetic::kinetic)'s.
///
/// ```
/// use fb_integrals_host::t_kinetic_gradient::kinetic_gradient;
///
/// let h2 = fb_io::xyz::parse_xyz("2\n\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
/// let basis = fb_io::basis::resolve_basis("sto-3g")
///     .unwrap()
///     .primitive_normalized()
///     .place(&h2)
///     .unwrap();
/// // Along the bond alone, and opposite on the two atoms.
/// let g = kinetic_gradient(&basis, &[1.0; 4]);
/// assert!(g[0].abs() <= 1e-15 && g[1].abs() <= 1e-15 && g[2] != 0.0);
/// assert!((g[2] + g[5]).abs() <= 1e-15);
/// ```
#[debug_requires(lt!(0, basis.natoms()), "the basis is placed on a molecule")]
#[debug_requires(
    eq!(Some(m.len()), (basis.nao_sphe() as usize).checked_mul(basis.nao_sphe() as usize)),
    "m is nao_sphe × nao_sphe"
)]
#[must_use]
pub fn kinetic_gradient(basis: &BasisSet, m: &[f64]) -> Vec<f64> {
    kinetic_gradients(basis, &[m]).swap_remove(0)
}

/// [`kinetic_gradient`] at each of `ms` in one sweep of the shell pairs: a
/// primitive pair's overlaps and kinetic integrals are built once and met
/// by every matrix's block, each matrix's sum taken in the order its own
/// sweep takes it.
pub(crate) fn kinetic_gradients(basis: &BasisSet, ms: &[&[f64]]) -> Vec<Vec<f64>> {
    let n = basis.nao_sphe() as usize;
    let views = SolidHarmonics::through(basis);
    let (shells, atoms) = gradient_shells(basis);
    let ncart = views[views.len() - 1].ncart();
    let len = 3 * atoms.len();
    let mut out = vec![vec![0.0; len]; ms.len()];
    per_atom(
        &shells,
        &atoms,
        false,
        len * ms.len(),
        || {
            (
                vec![0.0; ncart * ncart * ms.len()],
                vec![[0.0; 3]; ms.len()],
            )
        },
        |(blocks, dts), g, a, b| {
            let (va, vb) = (&views[a.l], &views[b.l]);
            for (m, block) in ms.iter().zip(blocks.chunks_exact_mut(ncart * ncart)) {
                cartesian_block(m, n, (a, va), (b, vb), block);
            }
            let ncb = vb.ncart();
            // The overlaps reach the ket two powers up, T's own.
            let (ds, d) = (b.l + 3, b.l + 1);
            dts.fill([0.0; 3]);
            for &(ea, ca) in &a.primitives {
                for &(eb, cb) in &b.primitives {
                    // The bra one power up, for its derivative.
                    let s: [Vec<f64>; 3] = std::array::from_fn(|k| {
                        obara_saika(a.l + 1, b.l + 2, ea, eb, a.center[k], b.center[k])
                    });
                    let t: [Vec<f64>; 3] =
                        std::array::from_fn(|k| kinetic_axis(a.l + 1, b.l, eb, &s[k]));
                    let s_at = |k: usize, i: usize, j: usize| s[k][i * ds + j];
                    let t_at = |k: usize, i: usize, j: usize| t[k][i * d + j];
                    // Both orders of the pair: its two atoms differ.
                    let c = 2.0 * ca * cb;
                    for (block, dt) in blocks.chunks_exact(ncart * ncart).zip(dts.iter_mut()) {
                        for (ia, pa) in va.powers().iter().enumerate() {
                            for (ib, pb) in vb.powers().iter().enumerate() {
                                let mv = block[ia * ncb + ib];
                                if mv == 0.0 {
                                    continue;
                                }
                                let sv = [0, 1, 2].map(|k| s_at(k, pa[k], pb[k]));
                                let tv = [0, 1, 2].map(|k| t_at(k, pa[k], pb[k]));
                                for (k, dtk) in dt.iter_mut().enumerate() {
                                    let (k1, k2) = ((k + 1) % 3, (k + 2) % 3);
                                    let d_s = by_center(ea, pa[k], |i| s_at(k, i, pb[k]));
                                    let d_t = by_center(ea, pa[k], |i| t_at(k, i, pb[k]));
                                    *dtk += c
                                        * mv
                                        * (d_t * sv[k1] * sv[k2]
                                            + d_s * (tv[k1] * sv[k2] + sv[k1] * tv[k2]));
                                }
                            }
                        }
                    }
                }
            }
            for (dt, g) in dts.iter().zip(g.chunks_exact_mut(len)) {
                for (k, dtk) in dt.iter().enumerate() {
                    g[3 * a.atom + k] += dtk;
                    g[3 * b.atom + k] -= dtk;
                }
            }
        },
        |_, g| {
            for (out, g) in out.iter_mut().zip(g.chunks_exact(len)) {
                for (to, from) in out.iter_mut().zip(g) {
                    *to += from;
                }
            }
        },
    );
    out
}
