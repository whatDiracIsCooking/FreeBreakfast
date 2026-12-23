//! The local density fit of a pair's exchange block (#5533; paper I,
//! Eqs. 15–16; `../README.md`, "The modules"):
//!
//! `K^ij_μ̃ν̃ = (i μ̃|j ν̃) ≈ Σ_{K,L ∈ {ij}} (i μ̃|K) [V_(ij)⁻¹]_KL (L|j ν̃)`
//!
//! with `{ij} = L(i→K) ∪ L(j→K)` the pair's fitting domain, `V_(ij)` the
//! block of the Coulomb metric `(K|L)` over it, and μ̃, ν̃ over the pair's
//! PAO domain. `V_(ij)` is never inverted: [`exchange_block`] factors it
//! by Cholesky and solves (`linalg::cholesky_solve`).
//!
//! - [`Slab`]: one orbital's `(i μ̃|K)`, dense over its own PAO and aux
//!   lists, in any order (the layout `transform` stores);
//! - [`metric_block`]: `V_(ij)`, gathered from the packed global metric;
//! - [`exchange_block`]: `K^ij` from two slabs and the pair's lists.
//!
//! `notes/local_fit.md` is the account.

use contracts::requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_core::primitives::lower_index;

use crate::linalg::{cholesky_solve, matmul};

/// One orbital's three-index slab `(i μ̃|K)`: column-major
/// `paos.len() × aux.len()`, `values[p + k * paos.len()]` the value at PAO
/// `paos[p]` and aux function `aux[k]`. Neither list need be sorted; each
/// is duplicate-free.
#[derive(Clone, Copy, Debug)]
pub struct Slab<'a> {
    /// The values, PAO index fastest.
    pub values: &'a [f64],
    /// The PAOs of the rows, global indices.
    pub paos: &'a [usize],
    /// The aux functions of the columns, global indices.
    pub aux: &'a [usize],
}

/// The block `V_(ij)` of the global Coulomb metric over `aux`, column-major
/// `aux.len() × aux.len()`, in `aux`'s order. `metric` is the packed lower
/// triangle `fb_integrals_host::df_metric::metric` returns, `(K|L)`,
/// `L <= K`, at `lower_index(K, L)`.
#[requires(
    aux.iter().all(|&k| lower_index(k, k) < metric.len()),
    "every aux function is within the metric"
)]
#[must_use]
pub fn metric_block(metric: &[f64], aux: &[usize]) -> Vec<f64> {
    let n = aux.len();
    let mut block = vec![0.0; n * n];
    for (b, &l) in aux.iter().enumerate() {
        for (a, &k) in aux.iter().enumerate() {
            block[a + b * n] = metric[lower_index(k.max(l), k.min(l))];
        }
    }
    block
}

/// The pair's exchange block `K^ij`, column-major `paos.len() ×
/// paos.len()`: `K[p + q * paos.len()] ≈ (i paos[p]|j paos[q])`, fitted
/// over the pair's fitting domain `aux` by `B^i V_(ij)⁻¹ (B^j)ᵀ`, `B^i`
/// the rows `paos` and columns `aux` of `i`'s slab. `paos` and `aux` are
/// the pair's `SparseMap` rows (`Domains::pair_pao`, `Domains::pair_aux`);
/// `metric` is the packed global metric of [`metric_block`]; `pair` is
/// `[i, j]`, for the error alone.
///
/// # Errors
///
/// [`fb_core::error_handling::Error::numerical`], its context naming the
/// pair, when `V_(ij)` is not positive definite.
#[requires(eq!(i.values.len(), i.paos.len() * i.aux.len()), "i's slab is its lists' size")]
#[requires(eq!(j.values.len(), j.paos.len() * j.aux.len()), "j's slab is its lists' size")]
#[requires(contains(i.paos, paos), "the pair's PAOs are in i's slab")]
#[requires(contains(j.paos, paos), "the pair's PAOs are in j's slab")]
#[requires(contains(i.aux, aux), "the pair's aux functions are in i's slab")]
#[requires(contains(j.aux, aux), "the pair's aux functions are in j's slab")]
#[requires(
    aux.iter().all(|&k| lower_index(k, k) < metric.len()),
    "every aux function is within the metric"
)]
pub fn exchange_block(
    pair: [usize; 2],
    i: &Slab<'_>,
    j: &Slab<'_>,
    paos: &[usize],
    aux: &[usize],
    metric: &[f64],
) -> Result<Vec<f64>> {
    let (np, nk) = (paos.len(), aux.len());
    let bi = gather(i, paos, aux, false);
    let bj_t = gather(j, paos, aux, true);
    let v = metric_block(metric, aux);
    // X = V⁻¹ (B^j)ᵀ, nk × np, then K = B^i X.
    let x = cholesky_solve(&v, nk, &bj_t, np)
        .map_err(|e| e.with_context(format!("pair ({}, {})", pair[0], pair[1])))?;
    Ok(matmul(&bi, (np, nk), false, &x, (nk, np), false))
}

/// The rows `paos` and columns `aux` of `slab`, column-major `paos.len() ×
/// aux.len()`, or its transpose when `transpose`.
fn gather(slab: &Slab<'_>, paos: &[usize], aux: &[usize], transpose: bool) -> Vec<f64> {
    let rows = positions(slab.paos, paos);
    let cols = positions(slab.aux, aux);
    let ld = slab.paos.len();
    let mut out = Vec::with_capacity(rows.len() * cols.len());
    if transpose {
        for &r in &rows {
            out.extend(cols.iter().map(|&c| slab.values[r + c * ld]));
        }
    } else {
        for &c in &cols {
            out.extend(rows.iter().map(|&r| slab.values[r + c * ld]));
        }
    }
    out
}

/// Each of `wanted`'s positions in `list`, `list` in any order; a missing
/// member's is `list.len()`. `list` is duplicate-free.
#[must_use]
pub fn positions(list: &[usize], wanted: &[usize]) -> Vec<usize> {
    let mut sorted: Vec<(usize, usize)> = list.iter().copied().zip(0..).collect();
    sorted.sort_unstable();
    wanted
        .iter()
        .map(|&w| {
            sorted
                .binary_search_by_key(&w, |&(index, _)| index)
                .map_or(list.len(), |at| sorted[at].1)
        })
        .collect()
}

/// Whether every member of `wanted` is in `list`.
#[must_use]
pub fn contains(list: &[usize], wanted: &[usize]) -> bool {
    positions(list, wanted).iter().all(|&p| p < list.len())
}
