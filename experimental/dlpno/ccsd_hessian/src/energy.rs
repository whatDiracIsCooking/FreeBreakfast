//! The tangents of the strong pairs' energy partials and of the weak pairs'
//! amplitudes and multipliers (#6587; `../README.md`, "The CCSD Hessian",
//! "The amplitudes to first order" and "The multipliers to first order"):
//!
//! - [`pair_energy_adjoint_tangent`], of
//!   `ccsd_gradient::energy::pair_energy_adjoint`, and
//!   [`energy_adjoint_tangent`], of `lambda::energy_adjoint`: the first part of
//!   the first-order multipliers' right-hand side;
//! - [`WeakPoint`], a weak pair's one equation moving along v:
//!   [`WeakPoint::amplitudes_tangent`] is `t_w^v`, and
//!   [`WeakPoint::adjoint_tangent`] the derivative of `weak_adjoint`, `λ_w^v`
//!   and what it makes.
//!
//! `E_weak`, in the whole PAO domain, is `pno::pao_energy_tangent`'s.
//! `notes/energy.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_dlpno_ccsd::energy::{Amplitudes, Equations};
use fb_dlpno_ccsd::linalg::{add, matmul, spin_summed, transposed};
use fb_dlpno_ccsd::pno_integrals::PairBlocks;
use fb_dlpno_ccsd_gradient::adjoint::{AmplitudesAdjoint, BlocksAdjoint, SpacesAdjoint};
use fb_dlpno_ccsd_gradient::energy::WeakAdjoint;
use fb_dlpno_ccsd_gradient::fock::exchange_adjoint;
use fb_dlpno_ccsd_gradient::spaces::singles_in_pair_adjoint;

/// The derivative along v of `pair_energy_adjoint` for pair `p`: with
/// `K = B_iᵀ B_j`, `L[x] = 2 x − xᵀ`, `t_i` the singles carried into the pair
/// and w = 2 − δ_ij,
///
/// `t̄_p^v = w L[K^v]`, `K̄^v = w L[(t_p + t_i t_jᵀ)^v]`,
/// `ȳ_i^v = w (L[K] t_j)^v`, `ȳ_j^v = w (L[K]ᵀ t_i)^v`,
///
/// the last two back through the carries. `blocks_v` is of the pair's
/// **undressed** blocks, of which `ov` is read, and `spaces_v` of the
/// overlaps; `t` is `[t, t^v]`. What moves is added to `t_bar_v` and to
/// `out_v`, if there is one. Nothing for a weak pair.
#[debug_requires(eq!(blocks_v.ov.len(), equations.pairs[p].0.ov.len()), "blocks_v is the pair's")]
#[debug_requires(t.iter().all(|t| eq!(t.t2.len(), equations.pairs.len())), "each pair has its doubles")]
#[debug_requires(eq!(t_bar_v.t2.len(), t[0].t2.len()), "t_bar_v is t's shape")]
pub fn pair_energy_adjoint_tangent(
    equations: &Equations,
    p: usize,
    (blocks_v, spaces_v): (&BlocksAdjoint, &SpacesAdjoint),
    t: [&Amplitudes; 2],
    t_bar_v: &mut AmplitudesAdjoint,
    out_v: Option<(&mut BlocksAdjoint, &mut SpacesAdjoint)>,
) {
    if !equations.strong[p] {
        return;
    }
    let (bases, blocks) = (&equations.bases, &equations.pairs[p].0);
    let (n, naux) = (blocks.n, blocks.naux());
    let (square, column) = ((n, n), (n, 1));
    let ends @ [i, j] = blocks.ends;
    let weight = if i == j { 1.0 } else { 2.0 };

    // K^v, and both singles in the pair.
    let b_v = |k: usize| &blocks_v.ov[naux * n * k..][..naux * n];
    let of = (naux, n);
    let mut k_v = matmul(b_v(i), of, true, blocks.ov_of(j), of, false);
    let second = matmul(blocks.ov_of(i), of, true, b_v(j), of, false);
    add(&mut k_v, 1.0, &second);
    let (l, l_v) = (spin_summed(&equations.exchange[p], n), spin_summed(&k_v, n));
    let carried = t.map(|t| bases.singles_in_pair(p, &t.t1));
    let single = |e: usize| {
        let (at, k) = (ends[e], bases.occ[p][ends[e]]);
        let [x, mut x_v] = carried.each_ref().map(|y| y[n * at..][..n].to_vec());
        let (s_v, m) = (&spaces_v.single_pair[&(k, p)], t[0].t1[k].len());
        let along = matmul(s_v, (m, n), true, &t[0].t1[k], (m, 1), false);
        add(&mut x_v, 1.0, &along);
        [x, x_v]
    };
    let [[t_i, t_i_v], [t_j, t_j_v]] = [single(0), single(1)];

    add(&mut t_bar_v.t2[p], weight, &l_v);
    let mut y = vec![0.0; carried[0].len()];
    let mut y_v = y.clone();
    for (at, with, with_v, transpose) in [(i, &t_j, &t_j_v, false), (j, &t_i, &t_i_v, true)] {
        let of = |l: &[f64], x: &[f64]| matmul(l, square, transpose, x, column, false);
        add(&mut y[n * at..][..n], weight, &of(&l, with));
        add(&mut y_v[n * at..][..n], weight, &of(&l_v, with));
        add(&mut y_v[n * at..][..n], weight, &of(&l, with_v));
    }

    // t̄_k^v = (S ȳ_k)^v and S̄^v = (t_k ȳ_kᵀ)^v: the adjoint at ȳ^v, at t^v
    // for the overlaps alone, and at S^v for the singles alone.
    let (blocks_bar, mut spaces_bar) = out_v.unzip();
    let to = spaces_bar.as_deref_mut();
    singles_in_pair_adjoint(bases, p, &t[0].t1, &y_v, &mut t_bar_v.t1, to);
    if spaces_bar.is_some() {
        let mut unread: Vec<Vec<f64>> = t[0].t1.iter().map(|t| vec![0.0; t.len()]).collect();
        singles_in_pair_adjoint(bases, p, &t[1].t1, &y, &mut unread, spaces_bar);
    }
    for &at in &ends[..if i == j { 1 } else { 2 }] {
        let k = bases.occ[p][at];
        let (s_v, m) = (&spaces_v.single_pair[&(k, p)], t[0].t1[k].len());
        let back = matmul(s_v, (m, n), false, &y[n * at..][..n], column, false);
        add(&mut t_bar_v.t1[k], 1.0, &back);
    }

    // K̄, linear in τ, and B̄ = B K̄ by the product rule.
    if let Some(blocks_bar) = blocks_bar {
        let outer = |a: &[f64], b: &[f64]| matmul(a, column, false, b, column, true);
        let bar = |tau: &[f64]| {
            let mut k_bar = spin_summed(tau, n);
            k_bar.iter_mut().for_each(|x| *x *= weight);
            k_bar
        };
        let (mut tau, mut tau_v) = (outer(&t_i, &t_j), outer(&t_i_v, &t_j));
        add(&mut tau, 1.0, &t[0].t2[p]);
        add(&mut tau_v, 1.0, &outer(&t_i, &t_j_v));
        add(&mut tau_v, 1.0, &t[1].t2[p]);
        let (k_bar, k_bar_v) = (bar(&tau), bar(&tau_v));
        exchange_adjoint(blocks, &k_bar_v, blocks_bar);
        let moved = PairBlocks {
            ov: blocks_v.ov.clone(),
            ..blocks.clone()
        };
        exchange_adjoint(&moved, &k_bar, blocks_bar);
    }
}

/// The derivative along v of `lambda::energy_adjoint`, `(∂E_CCSD/∂t)^v`:
/// [`pair_energy_adjoint_tangent`] over every pair, `blocks_v` one a pair.
#[debug_requires(eq!(blocks_v.len(), equations.pairs.len()), "each pair has its blocks' derivative")]
#[must_use]
pub fn energy_adjoint_tangent(
    equations: &Equations,
    (blocks_v, spaces_v): (&[BlocksAdjoint], &SpacesAdjoint),
    t: [&Amplitudes; 2],
) -> AmplitudesAdjoint {
    let mut out = AmplitudesAdjoint::zeros(&equations.bases);
    for (p, blocks_v) in blocks_v.iter().enumerate() {
        pair_energy_adjoint_tangent(equations, p, (blocks_v, spaces_v), t, &mut out, None);
    }
    out
}

/// A weak pair's equation `s + f x + x f − (F_ii + F_jj) x = 0` in its PNOs,
/// and how its coefficients move. Its solution is the pair's amplitudes for
/// `s = k`, and their multiplier for `s = t̄`.
#[derive(Clone, Copy, Debug)]
pub struct WeakPoint<'a> {
    /// The PNOs' energies, the diagonal of f.
    pub energies: &'a [f64],
    /// `F_ii + F_jj`.
    pub shift: f64,
    /// `f^v` of the whole Fock block, `n × n`, symmetric.
    pub fock_v: &'a [f64],
    /// `F_ii^v + F_jj^v`.
    pub shift_v: f64,
}

impl WeakPoint<'_> {
    /// `t_w^v` of the amplitudes `t`, `k^v` being `exchange_v`:
    ///
    /// `t^v = −[k^v + f^v t + t f^v − (F_ii^v + F_jj^v) t] / Δ`,
    /// `Δ_ab = f_aa + f_bb − F_ii − F_jj`.
    #[debug_requires(eq!(t.len(), self.energies.len().pow(2)), "t is n × n")]
    #[debug_requires(eq!(exchange_v.len(), t.len()), "exchange_v is n × n")]
    #[debug_requires(eq!(self.fock_v.len(), t.len()), "f^v is n × n")]
    #[debug_requires(
        self.energies.iter().all(|&e| e + e > self.shift),
        "every denominator is positive"
    )]
    #[must_use]
    pub fn amplitudes_tangent(&self, t: &[f64], exchange_v: &[f64]) -> Vec<f64> {
        let (n, e) = (self.energies.len(), self.energies);
        let square = (n, n);
        let mut out = exchange_v.to_vec();
        let first = matmul(self.fock_v, square, false, t, square, false);
        let second = matmul(t, square, false, self.fock_v, square, false);
        add(&mut out, 1.0, &first);
        add(&mut out, 1.0, &second);
        add(&mut out, -self.shift_v, t);
        for (at, x) in out.iter_mut().enumerate() {
            *x /= self.shift - e[at % n] - e[at / n];
        }
        out
    }

    /// The derivative along v of `weak_adjoint`, which returned `weak` at the
    /// amplitudes `[t, t^v]` and a `t̄` moving by `t_bar_v`:
    ///
    /// `λ^v = −[t̄^v + f^v λ + λ f^v − (F_ii^v + F_jj^v) λ] / Δ`,
    /// `f̄^v = sym(λ tᵀ + λᵀ t)^v`, and `−⟨λ, t⟩^v`.
    #[debug_requires(t.iter().all(|t| eq!(t.len(), weak.exchange.len())), "t and t^v are n × n")]
    #[debug_requires(eq!(t_bar_v.len(), weak.exchange.len()), "t_bar_v is n × n")]
    #[must_use]
    pub fn adjoint_tangent(
        &self,
        t: [&[f64]; 2],
        weak: &WeakAdjoint,
        t_bar_v: &[f64],
    ) -> WeakAdjoint {
        let n = self.energies.len();
        let square = (n, n);
        let lambda = &weak.exchange;
        // λ is the same equation's solution, t̄ in k's place.
        let lambda_v = self.amplitudes_tangent(lambda, t_bar_v);
        let mut half = vec![0.0; n * n];
        let mut element = 0.0;
        for (l, t) in [(&lambda_v, t[0]), (lambda, t[1])] {
            for transpose in [false, true] {
                let term = matmul(l, square, transpose, t, square, !transpose);
                add(&mut half, 0.5, &term);
            }
            element -= l.iter().zip(t).map(|(l, t)| l * t).sum::<f64>();
        }
        let mut fock = transposed(&half, square);
        add(&mut fock, 1.0, &half);
        WeakAdjoint {
            exchange: lambda_v,
            fock,
            element,
        }
    }
}
