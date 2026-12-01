//! The overlap's nuclear derivative contracted with a matrix,
//! `Σ_μν M_μν ∂S_μν/∂R_Ak`, computed on the host: plain Rust on rayon's
//! threads, no device and no kernel library.
//!
//! **The integral.** A Cartesian primitive pair's overlap factors over the
//! axes, `S = s_x s_y s_z`, each `s_ij` the one-axis Obara-Saika overlap of
//! `x_A^i x_B^j exp(-a x_A² - b x_B²)` (as [`overlap_via_cartesian`]
//! builds it). The derivative by the bra's center along `k` touches its
//! own axis alone,
//!
//! ```text
//! ∂s_ij/∂A_x = 2a s_(i+1)j - i s_(i-1)j
//! ```
//!
//! so the bra's overlaps are taken one power up. `S` depends on `A - B`
//! alone, so the ket's derivative is the bra's negated, and a shell pair on
//! one atom adds nothing: it is skipped.
//!
//! **The matrix.** `M` is over the solid harmonics of the basis, `n × n`
//! column-major for `n = nao_sphe`. Only `(M + Mᵀ) / 2` reaches the
//! result, since `S` is symmetric, so `M` need not be. Each shell pair
//! carries its block of it to its Cartesian functions and sums its
//! primitives against that; no basis-wide transform is formed. The rayon
//! tasks are one per atom, and the result is bitwise the same on any
//! thread count (the pool it is called in sets the count: a step's
//! [`HostPool`](crate::pool::HostPool), or rayon's global one).
//!
//! [`overlap_via_cartesian`]: crate::s_overlap::overlap_via_cartesian

use contracts::debug_requires;
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::{eq, lt};

use crate::gradients::{by_center, cartesian_block, gradient_shells, per_atom};
use crate::shells::obara_saika;

/// `Σ_μν M_μν ∂S_μν/∂R_Ak` over `basis`, `n_atom × 3` at `3 A + k`, for
/// the spherical `m`, `nao_sphe × nao_sphe` column-major: the overlap's
/// derivative by every atom's position, contracted with `(M + Mᵀ) / 2`.
/// The coefficients are used as `basis` holds them; place it
/// `primitive_normalized()`, as [`overlap`](crate::s_overlap::overlap)'s.
///
/// ```
/// use fb_integrals_host::s_overlap_gradient::overlap_gradient;
///
/// let water = fb_io::xyz::parse_xyz("3\n\nO 0 0 0\nH 0 0.76 0.59\nH 0 -0.76 0.59\n", 0, 1)
///     .unwrap();
/// let basis = fb_io::basis::resolve_basis("sto-3g")
///     .unwrap()
///     .primitive_normalized()
///     .place(&water)
///     .unwrap();
/// let n = basis.nao_sphe() as usize;
/// let g = overlap_gradient(&basis, &vec![1.0; n * n]);
/// // S is translationally invariant: the atoms' rows sum to zero.
/// assert_eq!(g.len(), 9);
/// for k in 0..3 {
///     assert!((g[k] + g[3 + k] + g[6 + k]).abs() <= 1e-14);
/// }
/// ```
#[debug_requires(lt!(0, basis.natoms()), "the basis is placed on a molecule")]
#[debug_requires(
    eq!(Some(m.len()), (basis.nao_sphe() as usize).checked_mul(basis.nao_sphe() as usize)),
    "m is nao_sphe × nao_sphe"
)]
#[must_use]
pub fn overlap_gradient(basis: &BasisSet, m: &[f64]) -> Vec<f64> {
    let n = basis.nao_sphe() as usize;
    let views = SolidHarmonics::through(basis);
    let (shells, atoms) = gradient_shells(basis);
    let ncart = views[views.len() - 1].ncart();
    let mut out = vec![0.0; 3 * atoms.len()];
    per_atom(
        &shells,
        &atoms,
        false,
        out.len(),
        || vec![0.0; ncart * ncart],
        |block, g, a, b| {
            let (va, vb) = (&views[a.l], &views[b.l]);
            cartesian_block(m, n, (a, va), (b, vb), block);
            let ncb = vb.ncart();
            let d = b.l + 1;
            let mut ds = [0.0; 3];
            for &(ea, ca) in &a.primitives {
                for &(eb, cb) in &b.primitives {
                    // The bra one power up, for its derivative.
                    let s: [Vec<f64>; 3] = std::array::from_fn(|k| {
                        obara_saika(a.l + 1, b.l, ea, eb, a.center[k], b.center[k])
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
                            let sv = [0, 1, 2].map(|k| at(k, pa[k], pb[k]));
                            for (k, dsk) in ds.iter_mut().enumerate() {
                                let dk = by_center(ea, pa[k], |i| at(k, i, pb[k]));
                                *dsk += c * mv * dk * sv[(k + 1) % 3] * sv[(k + 2) % 3];
                            }
                        }
                    }
                }
            }
            for (k, dsk) in ds.iter().enumerate() {
                g[3 * a.atom + k] += dsk;
                g[3 * b.atom + k] -= dsk;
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
