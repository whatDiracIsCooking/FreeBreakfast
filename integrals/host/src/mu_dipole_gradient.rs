//! The dipole integrals' nuclear derivative contracted with a matrix,
//! `Σ_μν M_μν ∂μ^c_μν/∂R_Ak`, `μ^c = <μ| (r − O)_c |ν>` about a fixed
//! origin O, computed on the host: the IR intensities' explicit part, at
//! M the SCF's density (`docs/hessian.md`, "Intensities"). A port of
//! `experimental/one_electron_gradients`' `dipole_gradient`, onto the
//! crate's shells and drivers.
//!
//! **Both centers.** The operator stays at O while the atoms move, so the
//! integral is not translationally invariant: moving every atom by t is
//! moving O by −t, which adds `t_c S` to `μ^c`. So both the bra's and the
//! ket's derivatives are taken, each by the Gaussian rule on the one-axis
//! moments one power up and down on its own side, and a
//! pair on one atom counts. The atoms' sum is the check:
//! `Σ_A G[A, k, c] = δ_kc Σ M S`.
//!
//! **The matrix and the threads.** `M` is over the solid harmonics, and
//! only `(M + Mᵀ) / 2` reaches the result, each shell pair carrying its own
//! block to its Cartesian functions. One rayon task per atom into its own
//! accumulator, folded in the atoms' order, so the gradient is bitwise the
//! same on any thread count.

use contracts::debug_requires;
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::{eq, lt};

use crate::gradients::{by_center, cartesian_block, gradient_shells, per_atom};
use crate::mu_dipole::moment;
use crate::shells::obara_saika;

/// `Σ_μν M_μν ∂μ^c_μν/∂R_Ak` over `basis`, `μ^c = <μ| (r − O)_c |ν>`
/// about `origin` (bohr), for the spherical `m`, `nao_sphe × nao_sphe`
/// column-major: `3 n_atom × 3`, derivative coordinate `3 A + k` by
/// dipole component c at `(3 A + k) 3 + c`. The coefficients are used as
/// `basis` holds them; place it `primitive_normalized()`, as
/// [`dipole_into`](crate::mu_dipole::dipole_into)'s.
///
/// ```
/// use fb_integrals_host::mu_dipole_gradient::dipole_gradient;
///
/// let h = fb_io::xyz::parse_xyz("1\n\nH 0 0 0.5\n", 0, 2).unwrap();
/// let basis = fb_io::basis::resolve_basis("sto-3g")
///     .unwrap()
///     .primitive_normalized()
///     .place(&h)
///     .unwrap();
/// // One s function moves its dipole by its norm, about 1, along its own
/// // axis: the gradient is about the identity.
/// let g = dipole_gradient(&basis, [0.0; 3], &[1.0]);
/// for k in 0..3 {
///     for c in 0..3 {
///         let want = if k == c { 1.0 } else { 0.0 };
///         assert!((g[3 * k + c] - want).abs() < 1e-8);
///     }
/// }
/// ```
#[debug_requires(lt!(0, basis.natoms()), "the basis is placed on a molecule")]
#[debug_requires(
    eq!(Some(m.len()), (basis.nao_sphe() as usize).checked_mul(basis.nao_sphe() as usize)),
    "m is nao_sphe × nao_sphe"
)]
#[must_use]
pub fn dipole_gradient(basis: &BasisSet, origin: [f64; 3], m: &[f64]) -> Vec<f64> {
    let n = basis.nao_sphe() as usize;
    let views = SolidHarmonics::through(basis);
    let (shells, atoms) = gradient_shells(basis);
    let ncart = views[views.len() - 1].ncart();
    let mut out = vec![0.0; 9 * atoms.len()];
    per_atom(
        &shells,
        &atoms,
        true,
        out.len(),
        || vec![0.0; ncart * ncart],
        |block, g, a, b| {
            let (va, vb) = (&views[a.l], &views[b.l]);
            cartesian_block(m, n, (a, va), (b, vb), block);
            let ncb = vb.ncart();
            // Each side one power up for its derivative, the ket one more
            // for the moment.
            let d = b.l + 3;
            let bo = [0, 1, 2].map(|k| b.center[k] - origin[k]);
            // Both orders of the pair, unless it is one shell.
            let weight = if a.row0 == b.row0 { 1.0 } else { 2.0 };
            // [side][k][c]: by the bra's center, then by the ket's.
            let mut dg = [[[0.0; 3]; 3]; 2];
            for &(ea, ca) in &a.primitives {
                for &(eb, cb) in &b.primitives {
                    let s: [Vec<f64>; 3] = std::array::from_fn(|k| {
                        obara_saika(a.l + 1, b.l + 2, ea, eb, a.center[k], b.center[k])
                    });
                    let mom =
                        |k: usize, e: usize, i: usize, j: usize| moment(&s[k], d, bo[k], e, i, j);
                    let c = weight * ca * cb;
                    for (ia, pa) in va.powers().iter().enumerate() {
                        for (ib, pb) in vb.powers().iter().enumerate() {
                            let mv = block[ia * ncb + ib];
                            if mv == 0.0 {
                                continue;
                            }
                            let w = c * mv;
                            // Each axis's plain factor at e = 0 and 1, and
                            // its derivative by either center.
                            let plain = [0, 1].map(|e| [0, 1, 2].map(|q| mom(q, e, pa[q], pb[q])));
                            let bra = [0, 1].map(|e| {
                                [0, 1, 2].map(|q| by_center(ea, pa[q], |i| mom(q, e, i, pb[q])))
                            });
                            let ket = [0, 1].map(|e| {
                                [0, 1, 2].map(|q| by_center(eb, pb[q], |j| mom(q, e, pa[q], j)))
                            });
                            for (by, side) in [bra, ket].iter().zip(&mut dg) {
                                for (k, row) in side.iter_mut().enumerate() {
                                    for (comp, sum) in row.iter_mut().enumerate() {
                                        let e = |q: usize| usize::from(q == comp);
                                        let value: f64 =
                                            (0..3)
                                                .map(|q| {
                                                    if q == k {
                                                        by[e(q)][q]
                                                    } else {
                                                        plain[e(q)][q]
                                                    }
                                                })
                                                .product();
                                        *sum += w * value;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            for (side, atom) in dg.iter().zip([a.atom, b.atom]) {
                let flat = side.iter().flatten();
                for (to, from) in g[9 * atom..9 * (atom + 1)].iter_mut().zip(flat) {
                    *to += from;
                }
            }
        },
        |_, g| {
            for (to, from) in out.iter_mut().zip(g) {
                *to += from;
            }
        },
    );
    out
}
