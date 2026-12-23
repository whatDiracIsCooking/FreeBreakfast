//! The adjoint of a pair's exchange block (#5757): `fb_dlpno_mp2::local_fit`
//! in reverse. With `X_i = V_(ij)⁻¹ (B^i)ᵀ` (aux × PAO), from `K̄^ij` to
//!
//! `B̄^i = K̄ X_jᵀ`, `B̄^j = K̄ᵀ X_iᵀ`, `V̄_(ij) = −sym(X_i K̄ X_jᵀ)`,
//!
//! each scattered back to where the forward gathered it from: the slabs,
//! and the packed lower triangle of the metric. One Cholesky factorization
//! per pair, as the forward's. `notes/local_fit.md` is the account.

use contracts::requires;
use fb_core::error_handling::Result;
use fb_core::primitives::lower_index;
use fb_core::{eq, lt};
use fb_dlpno_mp2::linalg::{cholesky_solve, matmul};
use fb_dlpno_mp2::local_fit::{Slab, contains, metric_block, positions};

/// The adjoints of what [`exchange_block`] reads, in the forward's own
/// layouts, for the pair loop to accumulate into.
///
/// [`exchange_block`]: fb_dlpno_mp2::local_fit::exchange_block
#[derive(Clone, Debug)]
pub struct FitAdjoint {
    /// Per LMO, its slab's: `Slab::values`' layout over that slab's lists.
    pub slabs: Vec<Vec<f64>>,
    /// The metric's packed lower triangle: an off-diagonal element holds
    /// the sum of both orders, so `dE = Σ metric[KL] d(K|L)` over the
    /// triangle stored.
    pub metric: Vec<f64>,
}

impl FitAdjoint {
    /// Zeros for `slabs` and a packed metric of `metric_len` elements.
    #[must_use]
    pub fn zeros(slabs: &[Slab<'_>], metric_len: usize) -> FitAdjoint {
        FitAdjoint {
            slabs: slabs.iter().map(|s| vec![0.0; s.values.len()]).collect(),
            metric: vec![0.0; metric_len],
        }
    }
}

/// The adjoint of `exchange_block([i, j], &slabs[i], &slabs[j], paos, aux,
/// metric)`, `pair` being `[i, j]`: `k_bar` is `K̄^ij` in its result's
/// layout, and the slabs' and the metric's adjoints accumulate into `out`.
/// A diagonal pair's one slab takes both sides.
///
/// # Errors
///
/// As the forward's, `out` untouched: `V_(ij)` is not positive definite,
/// the context naming the pair.
#[requires(pair.iter().all(|&i| lt!(i, slabs.len())), "the pair's LMOs have slabs")]
#[requires(eq!(k_bar.len(), paos.len() * paos.len()), "k_bar is the pair's block")]
#[requires(eq!(out.metric.len(), metric.len()), "out is for the metric")]
#[requires(eq!(out.slabs.len(), slabs.len()), "out is for the slabs")]
#[requires(
    pair.iter().all(|&i| eq!(slabs[i].values.len(), slabs[i].paos.len() * slabs[i].aux.len())),
    "each slab is its lists' size"
)]
#[requires(
    pair.iter().all(|&i| eq!(out.slabs[i].len(), slabs[i].values.len())),
    "each slab's adjoint is its size"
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
pub fn exchange_block_adjoint(
    pair: [usize; 2],
    slabs: &[Slab<'_>],
    paos: &[usize],
    aux: &[usize],
    metric: &[f64],
    k_bar: &[f64],
    out: &mut FitAdjoint,
) -> Result<()> {
    let [i, j] = pair;
    let (np, nk) = (paos.len(), aux.len());
    // [X_i, X_j] = V⁻¹ [B^iᵀ, B^jᵀ], a diagonal pair's one of them once.
    let at = pair.map(|i| (positions(slabs[i].paos, paos), positions(slabs[i].aux, aux)));
    let sides = if i == j { 1 } else { 2 };
    let mut b_t = Vec::with_capacity(sides * nk * np);
    for (&i, (rows, cols)) in pair.iter().zip(&at).take(sides) {
        let ld = slabs[i].paos.len();
        for &r in rows {
            b_t.extend(cols.iter().map(|&c| slabs[i].values[r + c * ld]));
        }
    }
    let v = metric_block(metric, aux);
    let x = cholesky_solve(&v, nk, &b_t, sides * np)
        .map_err(|e| e.with_context(format!("pair ({i}, {j})")))?;
    let x_i = &x[..nk * np];
    let x_j = &x[(sides - 1) * nk * np..];

    // B̄^iᵀ = X_j K̄ᵀ and B̄^jᵀ = X_i K̄, aux × PAO as the gather was.
    let of_i = matmul(x_j, (nk, np), false, k_bar, (np, np), true);
    let of_j = matmul(x_i, (nk, np), false, k_bar, (np, np), false);
    for ((&i, (rows, cols)), b_bar) in pair.iter().zip(&at).zip([&of_i, &of_j]) {
        let ld = slabs[i].paos.len();
        let slab = &mut out.slabs[i];
        for (p, &r) in rows.iter().enumerate() {
            for (k, &c) in cols.iter().enumerate() {
                slab[r + c * ld] += b_bar[k + p * nk];
            }
        }
    }

    // −X_i K̄ X_jᵀ, both orders of an off-diagonal pair into its one
    // element.
    let v_bar = matmul(&of_j, (nk, np), false, x_j, (nk, np), true);
    for (b, &l) in aux.iter().enumerate() {
        for (a, &k) in aux.iter().enumerate() {
            out.metric[lower_index(k.max(l), k.min(l))] -= v_bar[a + b * nk];
        }
    }
    Ok(())
}
