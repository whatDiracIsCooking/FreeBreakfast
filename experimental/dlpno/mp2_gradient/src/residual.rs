//! The Hylleraas functional's partial derivatives at fixed amplitudes
//! (#5753; `../README.md`, "The gradient", "The amplitudes").
//!
//! `E_H(T) = Σ_{i≤j} ⟨T̃^ij, K^ij + R^ij(T)⟩`, R being
//! [`fb_dlpno_mp2::residual::residual`] and `T̃` its
//! [`contravariant`]. [`partials`] is `∂E_H` with respect to everything
//! [`Equations`] holds, at any T. At `R(T) = 0`, where `∂E_H/∂T = 0` and
//! `E_H` is the iterated energy, they are that energy's total derivatives.
//!
//! `notes/residual.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::pno::{contravariant, pair_density};
use fb_dlpno_mp2::residual::{Equations, Partner};
use rayon::prelude::*;

/// `∂E_H` with respect to one pair's own inputs.
#[derive(Clone, Debug)]
pub struct PairPartials {
    /// `K̄^ij = 2 T̃^ij`, laid out as `Pair::exchange`.
    pub exchange: Vec<f64>,
    /// `f̄^ij = D[T^ij]`, column-major `n_ij × n_ij`, symmetric: the adjoint
    /// of the virtual Fock block in the pair's PNOs, of which `Pair` holds
    /// the diagonal alone.
    pub virtual_fock: Vec<f64>,
    /// `S̄` of each partner of `Pair::kj`, in its order, laid out as
    /// `Partner::overlap`; zero for a coupling below `f_cut`.
    pub kj: Vec<Vec<f64>>,
    /// `S̄` of each partner of `Pair::ik`, likewise.
    pub ik: Vec<Vec<f64>>,
}

impl PairPartials {
    /// `ē_a`, the adjoint of `Pair::energies`: the diagonal of
    /// [`PairPartials::virtual_fock`].
    #[must_use]
    pub fn energies(&self) -> Vec<f64> {
        let n = self.virtual_fock.len().isqrt();
        (0..n).map(|a| self.virtual_fock[a + a * n]).collect()
    }
}

/// `∂E_H` with respect to every input of the residual equations.
#[derive(Clone, Debug)]
pub struct Partials {
    /// One per pair of `Equations::pairs`, in its order.
    pub pairs: Vec<PairPartials>,
    /// `F̄` of the occupied Fock, laid out as `Equations::fock`, symmetric.
    pub fock: Vec<f64>,
}

/// The partial derivatives of the Hylleraas functional at the amplitudes
/// `t`, one block per pair in the order of `Equations::pairs`. One rayon
/// task per pair.
#[debug_requires(eq!(t.len(), equations.pairs.len()), "t holds one block per pair")]
#[debug_requires(
    t.iter().zip(&equations.pairs).all(|(t, p)| t.len() == p.len() * p.len()),
    "each block is its pair's n × n"
)]
#[must_use]
pub fn partials(equations: &Equations, t: &[Vec<f64>]) -> Partials {
    let (pairs, couplings): (Vec<PairPartials>, Vec<Vec<Coupling>>) = (0..equations.pairs.len())
        .into_par_iter()
        .map(|p| pair_partials(equations, t, p))
        .unzip();
    let n = equations.n_occupied;
    let mut fock = vec![0.0; n * n];
    // Half to each order, so F̄ is symmetric; a diagonal element's halves
    // meet.
    for Coupling { p, q, value } in couplings.into_iter().flatten() {
        fock[p + q * n] += 0.5 * value;
        fock[q + p * n] += 0.5 * value;
    }
    Partials { pairs, fock }
}

/// A contribution to `F̄_pq`.
struct Coupling {
    p: usize,
    q: usize,
    value: f64,
}

/// The partials of pair `p`'s term `⟨T̃^ij, K^ij + R^ij⟩`, and its
/// contributions to the occupied Fock's.
fn pair_partials(equations: &Equations, t: &[Vec<f64>], p: usize) -> (PairPartials, Vec<Coupling>) {
    let pair = &equations.pairs[p];
    let (i, j, n) = (pair.i, pair.j, pair.len());
    let tilde = contravariant(&t[p], n, i == j);
    let norm = dot(&tilde, &t[p]);
    let mut couplings: Vec<Coupling> = [i, j]
        .iter()
        .map(|&o| Coupling {
            p: o,
            q: o,
            value: -norm,
        })
        .collect();

    // The term −F_pq ⟨T̃, S X Sᵀ⟩, X the partner's T as (first, second).
    let mut partner_bar = |partner: &Partner, (p, q): (usize, usize), first: usize| -> Vec<f64> {
        let f = equations.fock[p + q * equations.n_occupied];
        let other = &equations.pairs[partner.pair];
        let m = other.len();
        let s = &partner.overlap;
        if f.abs() < equations.f_cut {
            return vec![0.0; n * m];
        }
        let transposed = other.i != first;
        let x = &t[partner.pair];
        let sx = matmul(s, (n, m), false, x, (m, m), transposed);
        let sxt = matmul(s, (n, m), false, x, (m, m), !transposed);
        // T̃ᵀ S X, whose product with S is ⟨T̃, S X Sᵀ⟩.
        let mut bar = matmul(&tilde, (n, n), true, &sx, (n, m), false);
        couplings.push(Coupling {
            p,
            q,
            value: -dot(s, &bar),
        });
        let second = matmul(&tilde, (n, n), false, &sxt, (n, m), false);
        bar.iter_mut()
            .zip(&second)
            .for_each(|(a, b)| *a = -f * (*a + b));
        bar
    };
    let kj = pair
        .kj
        .iter()
        .map(|partner| partner_bar(partner, (i, partner.k), partner.k))
        .collect();
    let ik = pair
        .ik
        .iter()
        .map(|partner| partner_bar(partner, (partner.k, j), i))
        .collect();

    let partials = PairPartials {
        exchange: tilde.iter().map(|x| 2.0 * x).collect(),
        virtual_fock: pair_density(&t[p], n, i == j),
        kj,
        ik,
    };
    (partials, couplings)
}

/// `⟨A, B⟩ = Σ_ab A_ab B_ab`.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
