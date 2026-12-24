//! The derivative along v of the Hylleraas functional's partials (#6095;
//! `../README.md`, "The Hessian", "The reverse tangents"):
//! `fb_dlpno_mp2_gradient::residual::partials` at moving amplitudes and
//! coefficients, in the same [`Partials`] layout.
//!
//! Every partial is a polynomial in (T, S, F), so [`partials_tangent`] is
//! the product rule once a term. Nothing here relies on the amplitudes
//! solving their equations.
//!
//! `notes/partials.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::pno::contravariant;
use fb_dlpno_mp2::residual::{Equations, Partner};
use fb_dlpno_mp2_gradient::residual::{PairPartials, Partials};
use rayon::prelude::*;

use crate::amplitudes::{EquationsTangent, consistent};
use crate::pno::{add, dot, symmetrized};

/// The derivative of `partials(equations, t)` along v, `t` being `[T, T^v]`
/// in the layout of `residual::Solution::amplitudes`:
///
/// - `K̄^v = 2 T̃^v` and `f̄^v = D[T]^v`, symmetric to the bit;
/// - per partner, `S̄^v` of `S̄ = −F (T̃ᵀ S X + T̃ S Xᵀ)`, laid out as its
///   overlap, X the partner's amplitudes as its term reads them;
/// - `F̄^v` of `F̄_pq = −⟨S, T̃ᵀ S X⟩`, half to each order, and of
///   `F̄_ii = F̄_jj = −⟨T̃, T⟩`: symmetric.
///
/// The partials do not see K or f, so neither does this see `K^v` or `f^v`.
/// A coupling the equations skip by `f_cut` is skipped here. One rayon task
/// per pair.
#[debug_requires(consistent(equations, tangent), "tangent is laid out as the equations")]
#[debug_requires(
    t.iter().all(|t| eq!(t.len(), equations.pairs.len())),
    "T and T^v hold one block per pair"
)]
#[debug_requires(
    t.iter().all(|t| t.iter().zip(&equations.pairs).all(|(t, p)| t.len() == p.len() * p.len())),
    "each block is its pair's n × n"
)]
#[must_use]
pub fn partials_tangent(
    equations: &Equations,
    t: [&[Vec<f64>]; 2],
    tangent: &EquationsTangent,
) -> Partials {
    let (pairs, couplings): (Vec<PairPartials>, Vec<Vec<Coupling>>) = (0..equations.pairs.len())
        .into_par_iter()
        .map(|p| pair_tangent(equations, t, tangent, p))
        .unzip();
    let n = equations.n_occupied;
    let mut fock = vec![0.0; n * n];
    for Coupling { p, q, value_v } in couplings.into_iter().flatten() {
        fock[p + q * n] += 0.5 * value_v;
        fock[q + p * n] += 0.5 * value_v;
    }
    Partials { pairs, fock }
}

/// A contribution to `F̄_pq^v`.
struct Coupling {
    p: usize,
    q: usize,
    value_v: f64,
}

/// Pair `p`'s part of [`partials_tangent`].
fn pair_tangent(
    equations: &Equations,
    [t, t_v]: [&[Vec<f64>]; 2],
    tangent: &EquationsTangent,
    p: usize,
) -> (PairPartials, Vec<Coupling>) {
    let (pair, along) = (&equations.pairs[p], &tangent.pairs[p]);
    let (i, j, n) = (pair.i, pair.j, pair.len());
    let nn = (n, n);
    let tilde = contravariant(&t[p], n, i == j);
    let tilde_v = contravariant(&t_v[p], n, i == j);

    // ⟨T̃, T⟩ is a symmetric form in T.
    let norm_v = 2.0 * dot(&tilde, &t_v[p]);
    let mut couplings: Vec<Coupling> = [i, j]
        .iter()
        .map(|&o| Coupling {
            p: o,
            q: o,
            value_v: -norm_v,
        })
        .collect();

    let mut partner_bar_v = |partner: &Partner, s_v: &[f64], (p, q): (usize, usize), first| {
        let at = p + q * equations.n_occupied;
        let (f, f_v) = (equations.fock[at], tangent.fock[at]);
        let other = &equations.pairs[partner.pair];
        let (m, s) = (other.len(), &partner.overlap[..]);
        if f.abs() < equations.f_cut {
            return vec![0.0; n * m];
        }
        let (nm, mm) = ((n, m), (m, m));
        let (x, x_v) = (&t[partner.pair], &t_v[partner.pair]);
        // op(T̃) S op'(X) and its derivative: transposed T̃ with X, then T̃
        // with Xᵀ.
        let term = |of_tilde: bool, of_x: bool| {
            let sx = matmul(s, nm, false, x, mm, of_x);
            let mut sx_v = matmul(s_v, nm, false, x, mm, of_x);
            add(&mut sx_v, 1.0, &matmul(s, nm, false, x_v, mm, of_x));
            let bar = matmul(&tilde, nn, of_tilde, &sx, nm, false);
            let mut bar_v = matmul(&tilde_v, nn, of_tilde, &sx, nm, false);
            add(
                &mut bar_v,
                1.0,
                &matmul(&tilde, nn, of_tilde, &sx_v, nm, false),
            );
            (bar, bar_v)
        };
        let transposed = other.i != first;
        let (mut bar, mut bar_v) = term(true, transposed);
        couplings.push(Coupling {
            p,
            q,
            value_v: -(dot(s_v, &bar) + dot(s, &bar_v)),
        });
        let (second, second_v) = term(false, !transposed);
        add(&mut bar, 1.0, &second);
        add(&mut bar_v, 1.0, &second_v);
        bar_v
            .iter()
            .zip(&bar)
            .map(|(bar_v, bar)| -(f * bar_v + f_v * bar))
            .collect()
    };
    let kj = pair
        .kj
        .iter()
        .zip(&along.kj)
        .map(|(partner, s_v)| partner_bar_v(partner, s_v, (i, partner.k), partner.k))
        .collect();
    let ik = pair
        .ik
        .iter()
        .zip(&along.ik)
        .map(|(partner, s_v)| partner_bar_v(partner, s_v, (partner.k, j), i))
        .collect();

    // D^v = M + Mᵀ, M = T̃ᵀ T^v + T̃ T^vᵀ: T̃^v's terms are the transpose.
    let mut half = matmul(&tilde, nn, true, &t_v[p], nn, false);
    add(
        &mut half,
        1.0,
        &matmul(&tilde, nn, false, &t_v[p], nn, true),
    );
    let mut density_v = symmetrized(&half, n);
    density_v.iter_mut().for_each(|x| *x *= 2.0);

    let partials = PairPartials {
        exchange: tilde_v.iter().map(|x| 2.0 * x).collect(),
        virtual_fock: density_v,
        kj,
        ik,
    };
    (partials, couplings)
}
