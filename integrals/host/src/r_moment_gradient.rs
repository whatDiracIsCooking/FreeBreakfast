//! Computes the nuclear derivative of the moment integrals contracted with a
//! matrix, on the host.
//!
//! It is `Σ_μν M_μν ∂M^e_μν/∂R_Ak`, `M^e = <μ| (r − O)^e |ν>` about a fixed
//! origin O for every Cartesian power `e` of one order, the dipole's,
//! quadrupole's or octupole's ([`r_moment`](crate::r_moment)). At order 1
//! and M the SCF's density it is the IR intensities' explicit part
//! (`docs/hessian.md`, "Intensities"). A port of
//! `experimental/one_electron_gradients`' `moments_gradient`, onto the
//! crate's shells and drivers and [`r_moment`](crate::r_moment)'s one-axis
//! moments.
//!
//! **Both centers.** The operator stays at O while the atoms move, so the
//! integral is not translationally invariant: moving every atom by t is
//! moving O by −t, `(r − O + t)^e`. So both the bra's and the ket's
//! derivatives are taken, each by the Gaussian rule on the one-axis
//! moments one power up and down on its own side, and a pair on one atom
//! counts. The atoms' sum is the check, `Σ_A G[3 A + k, c(e)] = e_k Σ M
//! M^(e − 1_k)`, the overlap where `e − 1_k` is zero.
//!
//! **The matrix and the threads.** `M` is over the solid harmonics, and
//! only `(M + Mᵀ) / 2` reaches the result, each shell pair carrying its own
//! block to its Cartesian functions. One rayon task per atom into its own
//! accumulator, folded in the atoms' order, so the gradient is bitwise the
//! same on any thread count.

use contracts::debug_requires;
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::{eq, le, lt};

use crate::gradients::{by_center, cartesian_block, gradient_shells, per_atom};
use crate::r_moment::{MAX_ORDER, components, moment};
use crate::shells::obara_saika;

/// The most components an order has, the octupole's ten.
const MAX_COMPONENTS: usize = (MAX_ORDER + 1) * (MAX_ORDER + 2) / 2;

/// Returns the derivative of the moment integrals of `order` about `origin`
/// (bohr) by every atom's position, contracted with `m`.
///
/// It is `Σ_μν M_μν ∂M^e_μν/∂R_Ak` over `basis`, `M^e = <μ| (r − O)^e |ν>`
/// about `origin` (bohr) for each power `e` of [`components`]`(order)`, for
/// the spherical `m`, `nao_sphe × nao_sphe` column-major: `3 n_atom × n_c`,
/// derivative coordinate `3 A + k` by component c at `(3 A + k) n_c + c`.
/// The coefficients are used as `basis` holds them; place it
/// `primitive_normalized()`, as
/// [`moment_into`](crate::r_moment::moment_into)'s.
///
/// ```
/// use fb_integrals_host::r_moment_gradient::moment_gradient;
///
/// let h = fb_io::xyz::parse_xyz("1\n\nH 0 0 0.5\n", 0, 2).unwrap();
/// let basis = fb_io::basis::resolve_basis("sto-3g")
///     .unwrap()
///     .primitive_normalized()
///     .place(&h)
///     .unwrap();
/// // One s function moves its dipole by its norm, about 1, along its own
/// // axis: the gradient is about the identity.
/// let g = moment_gradient(&basis, [0.0; 3], 1, &[1.0]);
/// for k in 0..3 {
///     for c in 0..3 {
///         let want = if k == c { 1.0 } else { 0.0 };
///         assert!((g[3 * k + c] - want).abs() < 1e-8);
///     }
/// }
/// // Its zz second moment about the origin moves by 2 z along z.
/// let z = 0.5 * fb_core::constants::BOHR_PER_ANGSTROM;
/// let q = moment_gradient(&basis, [0.0; 3], 2, &[1.0]);
/// assert!((q[2 * 6 + 5] - 2.0 * z).abs() < 1e-8);
/// ```
#[debug_requires(lt!(0, basis.natoms()), "the basis is placed on a molecule")]
#[debug_requires(le!(1, order) && le!(order, MAX_ORDER), "order is 1 to MAX_ORDER")]
#[debug_requires(
    eq!(Some(m.len()), (basis.nao_sphe() as usize).checked_mul(basis.nao_sphe() as usize)),
    "m is nao_sphe × nao_sphe"
)]
#[must_use]
pub fn moment_gradient(basis: &BasisSet, origin: [f64; 3], order: usize, m: &[f64]) -> Vec<f64> {
    let n = basis.nao_sphe() as usize;
    let powers = components(order);
    let nc = powers.len();
    let views = SolidHarmonics::through(basis);
    let (shells, atoms) = gradient_shells(basis);
    let ncart = views[views.len() - 1].ncart();
    let mut out = vec![0.0; 3 * nc * atoms.len()];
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
            // Each side one power up for its derivative, the ket `order`
            // more for the moment.
            let d = b.l + order + 2;
            let bo = [0, 1, 2].map(|k| b.center[k] - origin[k]);
            // Both orders of the pair, unless it is one shell.
            let weight = if a.row0 == b.row0 { 1.0 } else { 2.0 };
            // [side][k][c]: by the bra's center, then by the ket's.
            let mut dg = [[[0.0; MAX_COMPONENTS]; 3]; 2];
            for &(ea, ca) in &a.primitives {
                for &(eb, cb) in &b.primitives {
                    let s: [Vec<f64>; 3] = std::array::from_fn(|k| {
                        obara_saika(a.l + 1, b.l + order + 1, ea, eb, a.center[k], b.center[k])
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
                            // Each axis's plain factor at every power
                            // through the order, and its derivative by
                            // either center: [e][axis].
                            let mut plain = [[0.0; 3]; MAX_ORDER + 1];
                            let mut by = [[[0.0; 3]; MAX_ORDER + 1]; 2];
                            for e in 0..=order {
                                for q in 0..3 {
                                    plain[e][q] = mom(q, e, pa[q], pb[q]);
                                    by[0][e][q] = by_center(ea, pa[q], |i| mom(q, e, i, pb[q]));
                                    by[1][e][q] = by_center(eb, pb[q], |j| mom(q, e, pa[q], j));
                                }
                            }
                            for (by, side) in by.iter().zip(&mut dg) {
                                for (k, row) in side.iter_mut().enumerate() {
                                    for (sum, p) in row.iter_mut().zip(&powers) {
                                        let value: f64 =
                                            (0..3)
                                                .map(|q| {
                                                    if q == k {
                                                        by[p[q]][q]
                                                    } else {
                                                        plain[p[q]][q]
                                                    }
                                                })
                                                .product();
                                        *sum = w.mul_add(value, *sum);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            for (side, atom) in dg.iter().zip([a.atom, b.atom]) {
                let flat = side.iter().flat_map(|row| &row[..nc]);
                for (to, from) in g[3 * nc * atom..3 * nc * (atom + 1)].iter_mut().zip(flat) {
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
