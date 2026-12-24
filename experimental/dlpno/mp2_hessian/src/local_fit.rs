//! A pair's exchange block to first order, and its adjoint's tangent
//! (#6101; `../README.md`, "The Hessian", "The forward tangents" and "The
//! reverse tangents"): the derivatives along v of
//! `fb_dlpno_mp2::local_fit::exchange_block`, `K = B^i V⁻¹ B^jᵀ` over the
//! pair's fitting domain, and of `fb_dlpno_mp2_gradient::local_fit`'s
//! `exchange_block_adjoint`.
//!
//! - [`PairFit`]: what neither depends on v for, the metric block's Cholesky
//!   factor and `X_i = V⁻¹ B^iᵀ`; one a pair, for every direction the caller
//!   keeps it for;
//! - [`PairFit::exchange_block_tangent`]:
//!   `K^v = B^{i,v} X_j + X_iᵀ (B^{j,v}ᵀ − V^v X_j)`;
//! - [`PairFit::exchange_block_adjoint_tangent`]: `B̄^i = K̄ X_jᵀ`,
//!   `B̄^j = K̄ᵀ X_iᵀ` and `V̄ = −sym(X_i K̄ X_jᵀ)` differentiated through
//!   `X_i^v = V⁻¹ (B^{i,v}ᵀ − V^v X_i)`.
//!
//! `notes/local_fit.md` is the account.

use contracts::requires;
use faer::linalg::solvers::{Llt, SolveCore};
use faer::{Conj, MatMut, MatRef, Side};
use fb_core::error_handling::{Error, Result};
use fb_core::primitives::lower_index;
use fb_core::{eq, lt};
use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::local_fit::{Slab, contains, metric_block, positions};
use fb_dlpno_mp2_gradient::local_fit::FitAdjoint;

use crate::pno::add;

/// A pair's local fit at the reference: its metric block's Cholesky factor,
/// its two sides solved, and where its lists sit in the slabs.
#[derive(Clone, Debug)]
pub struct PairFit {
    pair: [usize; 2],
    /// The number of PAOs of the pair's list, `np`.
    n_paos: usize,
    /// The pair's fitting domain, `nk` aux functions.
    aux: Vec<usize>,
    /// Per side: its slab's rows and columns of the pair's lists, and that
    /// slab's number of PAOs.
    at: [Gather; 2],
    /// `V_(ij) = L Lᵀ`.
    factor: Llt<f64>,
    /// `X_i`, and `X_j` unless i = j: `nk × np` each, one after the other.
    x: Vec<f64>,
}

/// Where a pair's lists sit in one slab.
#[derive(Clone, Debug)]
struct Gather {
    rows: Vec<usize>,
    cols: Vec<usize>,
    /// The slab's PAOs, its leading dimension, and its length.
    ld: usize,
    len: usize,
}

impl Gather {
    /// The pair's part of a slab laid out as this one's, aux × PAO.
    fn gather(&self, values: &[f64]) -> Vec<f64> {
        self.rows
            .iter()
            .flat_map(|&r| self.cols.iter().map(move |&c| values[r + c * self.ld]))
            .collect()
    }

    /// Adds the aux × PAO `part` to the pair's part of `values`.
    fn scatter(&self, part: &[f64], values: &mut [f64]) {
        let mut part = part.iter();
        for &r in &self.rows {
            for (&c, x) in self.cols.iter().zip(&mut part) {
                values[r + c * self.ld] += x;
            }
        }
    }
}

impl PairFit {
    /// The fit of `exchange_block(pair, &slabs[i], &slabs[j], paos, aux,
    /// metric)`, `pair` being `[i, j]` and `slabs` every LMO's.
    ///
    /// # Errors
    ///
    /// [`Error::numerical`], its context naming the pair, when `V_(ij)` is
    /// not positive definite.
    #[requires(pair.iter().all(|&i| lt!(i, slabs.len())), "the pair's LMOs have slabs")]
    #[requires(
        pair.iter().all(|&i| eq!(slabs[i].values.len(), slabs[i].paos.len() * slabs[i].aux.len())),
        "each slab is its lists' size"
    )]
    #[requires(
        pair.iter().all(|&i| contains(slabs[i].paos, paos)),
        "the pair's PAOs are in its slabs"
    )]
    #[requires(
        pair.iter().all(|&i| contains(slabs[i].aux, aux)),
        "the pair's aux functions are in its slabs"
    )]
    #[requires(
        aux.iter().all(|&k| lower_index(k, k) < metric.len()),
        "every aux function is within the metric"
    )]
    pub fn new(
        pair: [usize; 2],
        slabs: &[Slab<'_>],
        paos: &[usize],
        aux: &[usize],
        metric: &[f64],
    ) -> Result<PairFit> {
        let nk = aux.len();
        let v = metric_block(metric, aux);
        let factor = MatRef::from_column_major_slice(&v, nk, nk)
            .llt(Side::Lower)
            .map_err(|e| {
                Error::numerical(format!("the matrix is not positive definite: {e:?}"))
                    .with_context(format!("pair ({}, {})", pair[0], pair[1]))
            })?;
        let at = pair.map(|i| Gather {
            rows: positions(slabs[i].paos, paos),
            cols: positions(slabs[i].aux, aux),
            ld: slabs[i].paos.len(),
            len: slabs[i].values.len(),
        });
        let sides = if pair[0] == pair[1] { 1 } else { 2 };
        let mut x = Vec::with_capacity(sides * nk * paos.len());
        for (&i, side) in pair.iter().zip(&at).take(sides) {
            x.extend(side.gather(slabs[i].values));
        }
        let mut fit = PairFit {
            pair,
            n_paos: paos.len(),
            aux: aux.to_vec(),
            at,
            factor,
            x: Vec::new(),
        };
        fit.solve(&mut x);
        fit.x = x;
        Ok(fit)
    }

    /// `K^v`, laid out as `exchange_block`'s result, along `slabs_v`, every
    /// LMO's `B^v` in `Slab::values`' layout over its own lists, and
    /// `metric_v`, the packed `V^v`, each element differentiated.
    #[requires(self.takes(slabs_v), "slabs_v is laid out as the fit's slabs")]
    #[requires(self.within(metric_v), "every aux function is within metric_v")]
    #[must_use]
    pub fn exchange_block_tangent(&self, slabs_v: &[Vec<f64>], metric_v: &[f64]) -> Vec<f64> {
        let (np, nk) = (self.n_paos, self.aux.len());
        let xp = (nk, np);
        let [x_i, x_j] = self.solved();
        let [b_i, mut b_j] = self.gathered(slabs_v);
        let v_x = matmul(
            &metric_block(metric_v, &self.aux),
            (nk, nk),
            false,
            x_j,
            xp,
            false,
        );
        add(&mut b_j, -1.0, &v_x);
        let mut k_v = matmul(&b_i, xp, true, x_j, xp, false);
        add(&mut k_v, 1.0, &matmul(x_i, xp, true, &b_j, xp, false));
        k_v
    }

    /// Adds to `out_v` the derivative of what `exchange_block_adjoint` adds
    /// for `K̄`, `k_bar` being `[K̄, K̄^v]` and the direction as
    /// [`PairFit::exchange_block_tangent`]'s. A diagonal pair's one slab
    /// takes both sides, and the packed metric the sum of both orders.
    #[requires(self.takes(slabs_v), "slabs_v is laid out as the fit's slabs")]
    #[requires(self.within(metric_v), "every aux function is within metric_v")]
    #[requires(
        k_bar.iter().all(|k| eq!(k.len(), self.n_paos * self.n_paos)),
        "K̄ and K̄^v are the pair's block"
    )]
    #[requires(self.takes(&out_v.slabs), "out_v is for the fit's slabs")]
    #[requires(self.within(&out_v.metric), "every aux function is within out_v's metric")]
    pub fn exchange_block_adjoint_tangent(
        &self,
        slabs_v: &[Vec<f64>],
        metric_v: &[f64],
        k_bar: [&[f64]; 2],
        out_v: &mut FitAdjoint,
    ) {
        let (np, nk) = (self.n_paos, self.aux.len());
        let (pp, xp) = ((np, np), (nk, np));
        let [x_i, x_j] = self.solved();
        let [bar, bar_v] = k_bar;

        // [X_i^v, X_j^v] = V⁻¹ ([B^{i,v}ᵀ, B^{j,v}ᵀ] − V^v [X_i, X_j]).
        let sides = self.x.len() / (nk * np).max(1);
        let mut x_v = self.gathered(slabs_v)[..sides].concat();
        let all = (nk, sides * np);
        let v = metric_block(metric_v, &self.aux);
        add(
            &mut x_v,
            -1.0,
            &matmul(&v, (nk, nk), false, &self.x, all, false),
        );
        self.solve(&mut x_v);
        let (x_i_v, x_j_v) = (&x_v[..nk * np], &x_v[(sides - 1) * nk * np..]);

        // (X_j K̄ᵀ)^v and (X_i K̄)^v, aux × PAO as the gather is.
        let mut of_i = matmul(x_j_v, xp, false, bar, pp, true);
        add(&mut of_i, 1.0, &matmul(x_j, xp, false, bar_v, pp, true));
        let mut of_j = matmul(x_i_v, xp, false, bar, pp, false);
        add(&mut of_j, 1.0, &matmul(x_i, xp, false, bar_v, pp, false));
        for ((&i, side), part) in self.pair.iter().zip(&self.at).zip([&of_i, &of_j]) {
            side.scatter(part, &mut out_v.slabs[i]);
        }

        // −(X_i K̄ X_jᵀ)^v, both orders of an off-diagonal pair into its one
        // element.
        let still = matmul(x_i, xp, false, bar, pp, false);
        let mut v_bar = matmul(&of_j, xp, false, x_j, xp, true);
        add(&mut v_bar, 1.0, &matmul(&still, xp, false, x_j_v, xp, true));
        for (b, &l) in self.aux.iter().enumerate() {
            for (a, &k) in self.aux.iter().enumerate() {
                out_v.metric[lower_index(k.max(l), k.min(l))] -= v_bar[a + b * nk];
            }
        }
    }

    /// `X_i` and `X_j`, `nk × np`; one array twice for i = j.
    fn solved(&self) -> [&[f64]; 2] {
        let one = self.aux.len() * self.n_paos;
        [&self.x[..one], &self.x[self.x.len() - one..]]
    }

    /// The pair's parts of `B^i` and `B^j` in `slabs`, aux × PAO.
    fn gathered(&self, slabs: &[Vec<f64>]) -> [Vec<f64>; 2] {
        [0, 1].map(|s| self.at[s].gather(&slabs[self.pair[s]]))
    }

    /// `b ← V⁻¹ b`, `nk` rows.
    fn solve(&self, b: &mut [f64]) {
        let nk = self.aux.len();
        if let Some(columns) = b.len().checked_div(nk) {
            self.factor.solve_in_place_with_conj(
                Conj::No,
                MatMut::from_column_major_slice_mut(b, nk, columns),
            );
        }
    }

    /// `slabs` holds one array of the right length for each of the pair's
    /// LMOs.
    fn takes(&self, slabs: &[Vec<f64>]) -> bool {
        self.pair
            .iter()
            .zip(&self.at)
            .all(|(&i, side)| i < slabs.len() && slabs[i].len() == side.len)
    }

    /// The packed `metric` reaches every aux function of the pair.
    fn within(&self, metric: &[f64]) -> bool {
        self.aux.iter().all(|&k| lower_index(k, k) < metric.len())
    }
}
