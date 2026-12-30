//! Computes the nuclear derivative of the density-fitting Coulomb metric
//! contracted with a matrix.
//!
//! It is `Σ_PQ M_PQ ∂(P|Q)/∂R_Ak` over an aux basis, computed on the host:
//! plain Rust on rayon's threads, no device and no kernel library.
//!
//! **The integral.** McMurchie-Davidson with one function per electron
//! (Helgaker, "Molecular Electronic-Structure Theory", 9.9), directly in
//! the solid harmonics as [`metric`] builds it. A column of a shell's
//! harmonic block is a harmonic polynomial `H` of degree `l`, and Hobson's
//! theorem gives `H(r_A) exp(-a r_A²) = H(∇_A) exp(-a r_A²) / (2a)^l`: the
//! Hermite Gaussians of the top order alone, with no expansion. So a
//! primitive pair is
//!
//! ```text
//! (a|b) = 2 pi^(5/2) / (a b sqrt(a + b)) / ((2a)^la (2b)^lb)
//!         * (-1)^lb * Σ H_a[tuv] H_b[t'u'v'] R_(t+t',u+u',v+v')
//! ```
//!
//! with `R_tuv` at `a b / (a + b)` over `A - B`. A Hermite Gaussian's
//! derivative by its center is the next one up, so the bra's derivative
//! along `k` reads `R` one order higher in `k`. The exponents stay in a
//! scalar: a contracted shell pair sums its primitives' `R` to order
//! `la + lb + 1` once, and the pair's block of the matrix, carried to its
//! Cartesian functions, meets that sum. The metric depends on `A - B`
//! alone, so the ket's derivative is the bra's negated, and a shell pair on
//! one atom adds nothing: it is skipped.
//!
//! **The matrix.** `M` is over the aux basis's solid harmonics,
//! `naux × naux` column-major, and as [`overlap_gradient`]'s: only
//! `(M + Mᵀ) / 2` reaches the result, each shell pair reads its own two
//! blocks of `M`, so no symmetrized copy of a matrix this size is made, one
//! rayon task per atom, bitwise the same on any thread count. No pair is
//! screened.
//!
//! The Boys tables reach order 20 and the derivative reads one order past
//! the integral's, so shells through `l = 9`; the carried sets reach i.
//!
//! [`metric`]: crate::df_metric::metric
//! [`overlap_gradient`]: crate::s_overlap_gradient::overlap_gradient

use std::f64::consts::PI;

use contracts::debug_requires;
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::{eq, le, lt};

use crate::boys::MAX_ORDER;
use crate::gradients::{GradientShell, cartesian_block, gradient_shells, per_atom};
use crate::hermite::HermiteCoulomb;
use crate::shells::{l_max, small, sub};

/// Returns the derivative of the Coulomb metric of `aux` by every atom's
/// position, contracted with the symmetric part of `m`.
///
/// It is `Σ_PQ M_PQ ∂(P|Q)/∂R_Ak` over the placed aux basis `aux`, `n_atom ×
/// 3` at `3 A + k`, for the spherical `m`, `naux_sphe × naux_sphe`
/// column-major, contracted with `(M + Mᵀ) / 2`. The coefficients are used
/// as `aux` holds them; place it `primitive_normalized()`, as
/// [`metric`](crate::df_metric::metric)'s.
///
/// ```
/// use fb_integrals_host::df_metric_gradient::metric_gradient;
///
/// let h2 = fb_io::xyz::parse_xyz("2\n\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
/// let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
///     .unwrap()
///     .primitive_normalized()
///     .place(&h2)
///     .unwrap();
/// let n = aux.nao_sphe() as usize;
/// let g = metric_gradient(&aux, &vec![1.0; n * n]);
/// // The metric is translationally invariant: opposite on the two atoms.
/// assert_eq!(g.len(), 6);
/// for k in 0..3 {
///     assert!((g[k] + g[3 + k]).abs() <= 1e-12);
/// }
/// ```
#[debug_requires(lt!(0, aux.natoms()), "the aux basis is placed on a molecule")]
#[debug_requires(
    le!(2 * l_max(aux) + 1, MAX_ORDER),
    "no shell is past the Boys tables' l, one order up"
)]
#[debug_requires(
    eq!(Some(m.len()), (aux.nao_sphe() as usize).checked_mul(aux.nao_sphe() as usize)),
    "m is naux_sphe × naux_sphe"
)]
#[must_use]
pub fn metric_gradient(aux: &BasisSet, m: &[f64]) -> Vec<f64> {
    let n = aux.nao_sphe() as usize;
    let views = SolidHarmonics::through(aux);
    let (shells, atoms) = gradient_shells(aux);
    let l = views.len() - 1;
    let side = 2 * l + 2;
    let mut out = vec![0.0; 3 * atoms.len()];
    per_atom(
        &shells,
        &atoms,
        false,
        out.len(),
        || {
            let ncart = views[l].ncart();
            let block = vec![0.0; ncart * ncart];
            let sum = vec![0.0; side * side * side];
            (block, sum, HermiteCoulomb::new(2 * l + 1))
        },
        |(block, sum, table), g, a, b| {
            let (va, vb) = (&views[a.l], &views[b.l]);
            cartesian_block(m, n, (a, va), (b, vb), block);
            let ncb = vb.ncart();
            let d = a.l + b.l + 2;
            let sum = &mut sum[..d * d * d];
            primitive_sum(a, b, 1, table, sum);
            // The ket's Hermite sign, and both orders of the pair: its two
            // atoms differ.
            let sign = if b.l.is_multiple_of(2) { 2.0 } else { -2.0 };
            let mut f = [0.0; 3];
            for (ma, pa) in va.powers().iter().enumerate() {
                for (mb, pb) in vb.powers().iter().enumerate() {
                    let mv = block[ma * ncb + mb];
                    if mv == 0.0 {
                        continue;
                    }
                    let at = ((pa[0] + pb[0]) * d + pa[1] + pb[1]) * d + pa[2] + pb[2];
                    f[0] = mv.mul_add(sum[at + d * d], f[0]);
                    f[1] = mv.mul_add(sum[at + d], f[1]);
                    f[2] = mv.mul_add(sum[at + 1], f[2]);
                }
            }
            for (k, fk) in f.iter().enumerate() {
                g[3 * a.atom + k] += sign * fk;
                g[3 * b.atom + k] -= sign * fk;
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

/// The pair's primitives' `R_tuv`, each at `a b / (a + b)` over `A - B`
/// and times its weight, summed through order `la + lb + up` into `sum`,
/// a cube of side `d = la + lb + up + 1` at `(t d + u) d + v`: what a
/// derivative `up` orders past the integral reads. Past that order `sum`
/// holds zeros.
pub(crate) fn primitive_sum(
    a: &GradientShell,
    b: &GradientShell,
    up: usize,
    table: &mut HermiteCoulomb,
    sum: &mut [f64],
) {
    let lr = a.l + b.l + up;
    let d = lr + 1;
    let sum = &mut sum[..d * d * d];
    sum.fill(0.0);
    let ab = sub(a.center, b.center);
    let (la, lb) = (small(a.l), small(b.l));
    for &(ea, ca) in &a.primitives {
        for &(eb, cb) in &b.primitives {
            table.fill(lr, ea * eb / (ea + eb), ab);
            let w = 2.0 * PI.powf(2.5) / (ea * eb * (ea + eb).sqrt()) * ca * cb
                / ((2.0 * ea).powi(la) * (2.0 * eb).powi(lb));
            // Order lr and below: past it the table is another fill's.
            for t in 0..=lr {
                for u in 0..=lr - t {
                    for v in 0..=lr - t - u {
                        let at = (t * d + u) * d + v;
                        sum[at] = w.mul_add(table.get(t, u, v), sum[at]);
                    }
                }
            }
        }
    }
}
