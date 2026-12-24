//! A pair's fitted blocks backwards (#6202; `../README.md`, "The CCSD
//! gradient", "The fitted blocks"): from the adjoints of `B = L⁻¹ (K|pq)` and
//! of `j = L⁻¹ 2X` to the three integral sets, the metric and the space's
//! orbitals.
//!
//! - [`blocks_adjoint`], of `Source::blocks`;
//! - [`slab_adjoint`], of `Source::slab`, and so of `singles_slabs`, whose
//!   values are not fitted;
//! - [`SourceAdjoint`], what both add into.
//!
//! No derivative of a Cholesky factor is taken: whatever reads B and j
//! contracts K with K, so `M = Σ B̄ Bᵀ + j̄ jᵀ` is symmetric and only it meets
//! the metric. [`blocks_adjoint`] returns how far from symmetric it is.
//! `notes/blocks.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::primitives::lower_index;
use fb_dlpno_ccsd::dress::fitted_coulomb;
use fb_dlpno_ccsd::linalg::{add, matmul, solve_lower, transposed};
use fb_dlpno_ccsd::pno_integrals::{PairBlocks, Source, Space};
use fb_dlpno_ccsd::transform_vv::{LikePairs, PairIntegrals};
use fb_dlpno_mp2_gradient::local_fit::FitAdjoint;

use crate::adjoint::BlocksAdjoint;

/// The adjoint of a [`Source`].
#[derive(Clone, Debug)]
pub struct SourceAdjoint {
    /// Of the slabs `(i μ̃|K)` and of the packed metric: what
    /// `mp2_gradient`'s exchange blocks add into too.
    pub fit: FitAdjoint,
    /// Of `(μ̃ ν̃|K)` and `(i j|K)`, packed as the sets: an off-diagonal
    /// element is the sum of both orders.
    pub like: PairIntegrals,
}

impl SourceAdjoint {
    /// Zeros for `source`.
    #[must_use]
    pub fn zeros(source: &Source<'_>) -> SourceAdjoint {
        let slabs = source.slabs.iter().map(|s| vec![0.0; s.values.len()]);
        SourceAdjoint {
            fit: FitAdjoint {
                slabs: slabs.collect(),
                metric: vec![0.0; source.metric.len()],
            },
            like: PairIntegrals {
                pao: source.like.pao.zeroed(),
                lmo: source.like.lmo.zeroed(),
            },
        }
    }
}

/// The adjoint of `source.slab(i, space)`, `(i c|K) = Σ_μ̃ Q_μ̃c (i μ̃|K)`: from
/// `values_bar`, at `c + n K` over the slab's aux functions, to the slab's
/// in `slab_bar` and the space's in `q_bar`. A PAO outside the slab takes
/// nothing.
#[debug_requires(i < source.slabs.len(), "i is an LMO")]
#[debug_requires(eq!(values_bar.len(), space.len() * source.slabs[i].aux.len()), "values_bar is the values'")]
#[debug_requires(eq!(slab_bar.len(), source.slabs[i].values.len()), "slab_bar is the slab's")]
#[debug_requires(eq!(q_bar.len(), space.q.len()), "q_bar is the space's")]
pub fn slab_adjoint(
    source: &Source<'_>,
    i: usize,
    space: &Space,
    values_bar: &[f64],
    slab_bar: &mut [f64],
    q_bar: &mut [f64],
) {
    let slab = &source.slabs[i];
    let (np, n) = (space.paos.len(), space.len());
    let (rows, columns) = (slab.paos.len(), slab.aux.len());
    let at: Vec<Option<usize>> = positions(&slab.paos, &space.paos);
    let d = (n, columns);
    // Q v̄ᵀ over the space's PAOs, and the slab's rows as the forward gathers
    // them.
    let back = matmul(&space.q, (np, n), false, values_bar, d, false);
    let mut gathered = vec![0.0; np * columns];
    for k in 0..columns {
        for (p, r) in at.iter().enumerate() {
            if let &Some(r) = r {
                slab_bar[r + rows * k] += back[p + np * k];
                gathered[p + np * k] = slab.values[r + rows * k];
            }
        }
    }
    let back = matmul(&gathered, (np, columns), false, values_bar, d, true);
    add(q_bar, 1.0, &back);
}

/// The adjoint of `source.blocks(..)`, whose result is `blocks`, undressed,
/// and of the metric in `fitted_coulomb(blocks, x)`: from `b_bar` to the
/// integral sets and the metric in `out`, and to the space's orbitals in
/// `q_bar`. X's own adjoint is `dress::fitted_coulomb_adjoint`'s.
///
/// Returned: `‖M − Mᵀ‖ / 2 ‖M‖`, 0 for a zero M. It is rounding for any
/// function of `Bᵀ B` and `Bᵀ j`; one of the size of 1 means a block's adjoint
/// was left out.
#[debug_requires(eq!(space.len(), blocks.n), "the space is the blocks'")]
#[debug_requires(blocks.eo == blocks.oo, "the blocks are undressed")]
#[debug_requires(eq!(b_bar.ov.len(), blocks.ov.len()), "b_bar is over the pair's lists")]
#[debug_requires(eq!(b_bar.vv.len(), blocks.vv.len()), "b_bar is over the pair's space")]
#[debug_requires(eq!(q_bar.len(), space.q.len()), "q_bar is the space's")]
#[debug_requires(eq!(out.fit.metric.len(), source.metric.len()), "out is the source's")]
#[must_use]
pub fn blocks_adjoint(
    source: &Source<'_>,
    space: &Space,
    blocks: &PairBlocks,
    x: &[f64],
    b_bar: &BlocksAdjoint,
    out: &mut SourceAdjoint,
    q_bar: &mut [f64],
) -> f64 {
    let (nk, n, no) = (blocks.naux(), blocks.n, blocks.occ.len());
    let np = space.paos.len();

    // `eo` and `vo` are copies of `oo` and of `ov`'s ends.
    let (mut ov, mut oo, mut vv) = (b_bar.ov.clone(), b_bar.oo.clone(), b_bar.vv.clone());
    add(&mut oo, 1.0, &b_bar.eo);
    for (e, &k) in blocks.ends.iter().enumerate() {
        let size = nk * n;
        add(
            &mut ov[size * k..][..size],
            1.0,
            &b_bar.vo[size * e..][..size],
        );
    }

    let mut m = vec![0.0; nk * nk];
    let j = fitted_coulomb(blocks, x);
    for (bar, b) in [
        (&ov, &blocks.ov),
        (&oo, &blocks.oo),
        (&vv, &blocks.vv),
        (&b_bar.coulomb, &j),
    ] {
        let d = (nk, b.len() / nk.max(1));
        add(&mut m, 1.0, &matmul(bar, d, false, b, d, true));
    }
    let asymmetry = asymmetry(&m, nk);

    // V̄ = −½ L⁻ᵀ M L⁻¹, both orders into the element stored.
    let unfit = |x: &mut [f64]| solve_lower(&blocks.metric, nk, true, x);
    unfit(&mut m);
    let mut v_bar = transposed(&m, (nk, nk));
    unfit(&mut v_bar);
    for (b, &l) in blocks.aux.iter().enumerate() {
        for (a, &k) in blocks.aux.iter().enumerate() {
            out.fit.metric[lower_index(k.max(l), k.min(l))] -= 0.5 * v_bar[a + nk * b];
        }
    }

    // Ī = L⁻ᵀ B̄, then each set's.
    for bar in [&mut ov, &mut oo, &mut vv] {
        unfit(bar);
    }
    for (at, &k) in blocks.occ.iter().enumerate() {
        let slab = &source.slabs[k];
        let mut values_bar = vec![0.0; n * slab.aux.len()];
        for (x, place) in positions(&slab.aux, &blocks.aux).iter().enumerate() {
            let Some(place) = place else { continue };
            for c in 0..n {
                values_bar[c + n * place] = ov[x + nk * (c + n * at)];
            }
        }
        slab_adjoint(source, k, space, &values_bar, &mut out.fit.slabs[k], q_bar);
    }

    let mut lmos = vec![0.0; no * no * nk];
    for (e, &end) in blocks.ends.iter().enumerate() {
        for k in 0..no {
            for x in 0..nk {
                lmos[k + no * (end + no * x)] += oo[x + nk * (k + no * e)];
            }
        }
    }
    add_like(&mut out.like.lmo, &blocks.occ, &blocks.aux, &lmos);

    // vv at [(a, c), K], symmetrized, and J^K over the space's PAOs.
    let vv = transposed(&vv, (nk, n * n));
    let j = source.like.pao.block(&space.paos, &blocks.aux);
    let mut paos = Vec::with_capacity(np * np * nk);
    for (vv, j) in vv
        .chunks_exact((n * n).max(1))
        .zip(j.chunks_exact((np * np).max(1)))
    {
        let mut symmetric = transposed(vv, (n, n));
        add(&mut symmetric, 1.0, vv);
        symmetric.iter_mut().for_each(|x| *x *= 0.5);
        let half = matmul(&space.q, (np, n), false, &symmetric, (n, n), false);
        let back = matmul(j, (np, np), false, &half, (np, n), false);
        add(q_bar, 2.0, &back);
        paos.extend(matmul(&half, (np, n), false, &space.q, (np, n), true));
    }
    if n > 0 {
        add_like(&mut out.like.pao, &space.paos, &blocks.aux, &paos);
    }
    asymmetry
}

/// The adjoint of [`LikePairs::block`]`(members, aux)`: `x`, in its result's
/// layout, onto the packed elements it read, both orders into one. An
/// element outside `K`'s list takes nothing.
#[debug_requires(eq!(x.len(), members.len().pow(2) * aux.len()), "x is a block")]
fn add_like(out: &mut LikePairs, members: &[usize], aux: &[usize], x: &[f64]) {
    let n = members.len();
    for (x, &k) in x.chunks_exact((n * n).max(1)).zip(aux) {
        let shell = &mut out.shells[out.shell_of[k]];
        let at = positions(&shell.members, members);
        let size = lower_index(shell.members.len(), 0);
        let values = &mut shell.values[size * (k - shell.k0)..][..size];
        for (column, q) in x.chunks_exact(n).zip(&at) {
            for (x, p) in column.iter().zip(&at) {
                if let (&Some(p), &Some(q)) = (p, q) {
                    values[lower_index(p.max(q), p.min(q))] += x;
                }
            }
        }
    }
}

/// Each of `wanted`'s positions in the sorted `list`, if it is there.
fn positions(list: &[usize], wanted: &[usize]) -> Vec<Option<usize>> {
    wanted.iter().map(|x| list.binary_search(x).ok()).collect()
}

/// `‖m − mᵀ‖ / 2 ‖m‖` of the `n × n` `m`, 0 for a zero one.
fn asymmetry(m: &[f64], n: usize) -> f64 {
    let mut skew = transposed(m, (n, n));
    add(&mut skew, -1.0, m);
    let norm = |x: &[f64]| x.iter().map(|x| x * x).sum::<f64>().sqrt();
    match norm(m) {
        0.0 => 0.0,
        size => 0.5 * norm(&skew) / size,
    }
}
