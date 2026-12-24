//! A pair's fitted blocks and an LMO's slab to first order, and their
//! adjoint's tangent (#6578; `../README.md`, "The CCSD Hessian", "The fitted
//! blocks in the symmetric K frame").
//!
//! - [`blocks_tangent`], of `Source::blocks`, and
//!   [`fitted_coulomb_tangent`], of the vector fitted beside them;
//! - [`slab_tangent`], of `Source::slab`;
//! - [`blocks_adjoint_tangent`] and [`slab_adjoint_tangent`], of
//!   `fb_dlpno_ccsd_gradient::blocks`' two.
//!
//! No derivative of a Cholesky factor is taken: a set's K index turns along
//! v so that `L^v = ½ V^v L⁻ᵀ`, and only a product with K summed over is the
//! derivative of one.
//!
//! A derivative has its argument's own container: a [`Source`] of
//! `(i μ̃|K)^v`, `(μ̃ ν̃|K)^v`, `(i j|K)^v` and `V^v` over the source's lists, a
//! [`PairBlocks`] of `B^v` with `L^v` for its `metric`.
//!
//! `notes/blocks.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::primitives::lower_index;
use fb_dlpno_ccsd::dress::fitted_coulomb;
use fb_dlpno_ccsd::linalg::{add, matmul, solve_lower, transposed};
use fb_dlpno_ccsd::pno_integrals::{PairBlocks, Source, Space};
use fb_dlpno_ccsd::transform_vv::LikePairs;
use fb_dlpno_ccsd_gradient::adjoint::BlocksAdjoint;
use fb_dlpno_ccsd_gradient::blocks::{SourceAdjoint, slab_adjoint};
use fb_dlpno_mp2::local_fit::metric_block;

use crate::spaces::with_orbitals;

/// The derivative of `source.slab(i, space)`'s values, over the slab's own
/// aux functions:
///
/// `(i c|K)^v = Σ_μ̃ [Q_μ̃c (i μ̃|K)^v + Q_μ̃c^v (i μ̃|K)]`,
///
/// `source_v` being the source's derivative and `q_v` the space's `Q^v`.
#[debug_requires(eq!(source_v.slabs[i].aux, source.slabs[i].aux), "source_v has the source's lists")]
#[debug_requires(eq!(q_v.len(), space.q.len()), "q_v is the space's")]
#[must_use]
pub fn slab_tangent(
    source: &Source<'_>,
    source_v: &Source<'_>,
    i: usize,
    space: &Space,
    q_v: &[f64],
) -> Vec<f64> {
    let (_, mut out) = source_v.slab(i, space);
    let (_, of_q) = source.slab(i, &with_orbitals(space, q_v));
    add(&mut out, 1.0, &of_q);
    out
}

/// The derivative along v of `source.blocks(..)`, whose result is `blocks`,
/// undressed, in the symmetric K frame:
///
/// `B^v = L⁻¹ (I^v − L^v B)`, `L^v = ½ V^v L⁻ᵀ`,
///
/// `L^v` the result's `metric`, a full matrix. `source_v` is the source's
/// derivative and `q_v` the space's `Q^v`.
#[debug_requires(eq!(space.len(), blocks.n), "the space is the blocks'")]
#[debug_requires(blocks.eo == blocks.oo, "the blocks are undressed")]
#[debug_requires(eq!(q_v.len(), space.q.len()), "q_v is the space's")]
#[debug_requires(eq!(source_v.metric.len(), source.metric.len()), "source_v is the source's")]
#[must_use]
pub fn blocks_tangent(
    source: &Source<'_>,
    source_v: &Source<'_>,
    space: &Space,
    q_v: &[f64],
    blocks: &PairBlocks,
) -> PairBlocks {
    let (nk, n, no) = (blocks.naux(), blocks.n, blocks.occ.len());
    let np = space.paos.len();
    let (square, wide) = ((np, np), (np, n));

    let mut metric = metric_block(source_v.metric, &blocks.aux);
    solve_lower(&blocks.metric, nk, false, &mut metric);
    let mut metric = transposed(&metric, (nk, nk));
    metric.iter_mut().for_each(|x| *x *= 0.5);
    // L⁻¹ (I^v − L^v B).
    let fitted = |mut i_v: Vec<f64>, b: &[f64]| {
        let d = (nk, b.len() / nk.max(1));
        let turned = matmul(&metric, (nk, nk), false, b, d, false);
        add(&mut i_v, -1.0, &turned);
        solve_lower(&blocks.metric, nk, false, &mut i_v);
        i_v
    };

    let of = |source: &Source<'_>| source.like.pao.block(&space.paos, &blocks.aux);
    let (paos, paos_v) = (of(source), of(source_v));
    let mut vv = Vec::with_capacity(n * n * nk);
    let size = (np * np).max(1);
    for (j, j_v) in paos.chunks_exact(size).zip(paos_v.chunks_exact(size)) {
        let half = matmul(j_v, square, false, &space.q, wide, false);
        let mut i_v = matmul(&space.q, wide, true, &half, wide, false);
        // Q^vᵀ J Q, and its transpose.
        let half = matmul(j, square, false, &space.q, wide, false);
        let of_q = matmul(q_v, wide, true, &half, wide, false);
        add(&mut i_v, 1.0, &of_q);
        add(&mut i_v, 1.0, &transposed(&of_q, (n, n)));
        vv.extend(i_v);
    }
    let vv = fitted(transposed(&vv, (n * n, nk)), &blocks.vv);

    let mut ov = Vec::with_capacity(nk * n * no);
    for &k in &blocks.occ {
        let values = slab_tangent(source, source_v, k, space, q_v);
        let at = positions(&source.slabs[k].aux, &blocks.aux);
        for c in 0..n {
            ov.extend(at.iter().map(|x| x.map_or(0.0, |x| values[c + n * x])));
        }
    }
    let ov = fitted(ov, &blocks.ov);

    let lmos = source_v.like.lmo.block(&blocks.occ, &blocks.aux);
    let mut oo = Vec::with_capacity(nk * no * 2);
    for e in blocks.ends {
        for k in 0..no {
            oo.extend((0..nk).map(|x| lmos[(k + no * e) + no * no * x]));
        }
    }
    let oo = fitted(oo, &blocks.oo);

    let ends = blocks.ends.iter();
    let vo = ends.flat_map(|&e| &ov[nk * n * e..][..nk * n]);
    PairBlocks {
        pair: blocks.pair,
        ends: blocks.ends,
        occ: blocks.occ.clone(),
        aux: blocks.aux.clone(),
        n,
        vo: vo.copied().collect(),
        metric,
        ov,
        eo: oo.clone(),
        oo,
        vv,
    }
}

/// The derivative of `fitted_coulomb(blocks, x)` in the K frame of
/// `blocks_v`, [`blocks_tangent`]'s: `j^v = L⁻¹ (2 X^v − L^v j)`. A dressed set
/// has its undressed one's `L`, so either will do.
#[debug_requires(eq!(x_v.len(), x.len()), "x_v is X's")]
#[debug_requires(eq!(blocks_v.metric.len(), blocks.metric.len()), "blocks_v is the blocks'")]
#[must_use]
pub fn fitted_coulomb_tangent(
    blocks: &PairBlocks,
    blocks_v: &PairBlocks,
    x: &[f64],
    x_v: &[f64],
) -> Vec<f64> {
    let nk = blocks.naux();
    let j = fitted_coulomb(blocks, x);
    let mut turned = matmul(&blocks_v.metric, (nk, nk), false, &j, (nk, 1), false);
    solve_lower(&blocks.metric, nk, false, &mut turned);
    let mut out = fitted_coulomb(blocks, x_v);
    add(&mut out, -1.0, &turned);
    out
}

/// The derivative of what `slab_adjoint(source, i, space, v̄, ..)` adds,
/// `values_bar` being `[v̄, v̄^v]` and `source_v` and `q_v` as
/// [`slab_tangent`]'s: `(Q v̄)^v` into `slab_bar_v` and `((i μ̃|K) v̄ᵀ)^v` into
/// `q_bar_v`.
#[expect(
    clippy::too_many_arguments,
    reason = "the original's and its derivatives"
)]
#[debug_requires(eq!(source_v.slabs[i].aux, source.slabs[i].aux), "source_v has the source's lists")]
#[debug_requires(eq!(q_v.len(), space.q.len()), "q_v is the space's")]
pub fn slab_adjoint_tangent(
    source: &Source<'_>,
    source_v: &Source<'_>,
    i: usize,
    space: &Space,
    q_v: &[f64],
    values_bar: [&[f64]; 2],
    slab_bar_v: &mut [f64],
    q_bar_v: &mut [f64],
) {
    let [bar, bar_v] = values_bar;
    slab_adjoint(source, i, space, bar_v, slab_bar_v, q_bar_v);
    // Each output is linear in one of the other two: the rest is dropped.
    let mut scratch = vec![0.0; q_bar_v.len()];
    let moved = with_orbitals(space, q_v);
    slab_adjoint(source, i, &moved, bar, slab_bar_v, &mut scratch);
    let mut scratch = vec![0.0; slab_bar_v.len()];
    slab_adjoint(source_v, i, space, bar, &mut scratch, q_bar_v);
}

/// One fitted set as `fb_dlpno_ccsd_gradient::blocks::blocks_adjoint` reads
/// it, or its derivative along v, each field in the same layout.
#[derive(Clone, Copy, Debug)]
pub struct FittedSet<'a> {
    /// The integrals and the metric, or their derivatives.
    pub source: Source<'a>,
    /// The space's orbitals Q, or `Q^v`.
    pub q: &'a [f64],
    /// The undressed blocks, or [`blocks_tangent`]'s.
    pub blocks: &'a PairBlocks,
    /// The singles' Coulomb vector X over every fitting function, or `X^v`.
    pub x: &'a [f64],
}

/// The derivative of what `blocks_adjoint` adds for the set `at` of `space`,
/// `at_v` its derivative and `b_bar` being `[B̄, B̄^v]`, the latter in
/// `at_v.blocks`' K frame. With `Ī = L⁻ᵀ B̄` over the blocks and j,
///
/// `Ī^v = L⁻ᵀ (B̄^v − L^vᵀ Ī)`, `V̄^v = −½ (L⁻ᵀ M L⁻¹)^v`, `M = Σ B̄ Bᵀ + j̄ jᵀ`,
///
/// and `Ī^v` goes on to the integral sets in `out_v` and, with their own
/// derivatives and `Q^v`, to `Q̄^v` in `q_bar_v`.
///
/// Returned: `‖M^v − M^vᵀ‖ / 2`, over the largest of the norms of `M^v`'s two
/// halves and of M. It is rounding for any function of `Bᵀ B` and `Bᵀ j`; a
/// block's adjoint left out breaks it. M is there for a v the energy does
/// not see, whose `M^v` is rounding and has no size of its own.
#[debug_requires(eq!(space.len(), at.blocks.n), "the space is the blocks'")]
#[debug_requires(at.blocks.eo == at.blocks.oo, "the blocks are undressed")]
#[debug_requires(eq!(at_v.blocks.vv.len(), at.blocks.vv.len()), "at_v is at's")]
#[debug_requires(b_bar.iter().all(|b| eq!(b.ov.len(), at.blocks.ov.len())), "b_bar is over the pair's lists")]
#[debug_requires(b_bar.iter().all(|b| eq!(b.vv.len(), at.blocks.vv.len())), "b_bar is over the pair's space")]
#[debug_requires(eq!(q_bar_v.len(), at.q.len()), "q_bar_v is the space's")]
#[debug_requires(eq!(out_v.fit.metric.len(), at.source.metric.len()), "out_v is the source's")]
#[must_use]
pub fn blocks_adjoint_tangent(
    space: &Space,
    at: &FittedSet<'_>,
    at_v: &FittedSet<'_>,
    b_bar: [&BlocksAdjoint; 2],
    out_v: &mut SourceAdjoint,
    q_bar_v: &mut [f64],
) -> f64 {
    let (blocks, blocks_v) = (at.blocks, at_v.blocks);
    let (nk, n, no) = (blocks.naux(), blocks.n, blocks.occ.len());
    let np = space.paos.len();
    let k2 = (nk, nk);

    // `eo` and `vo` are copies of `oo` and of `ov`'s ends.
    let [mut bars, mut bars_v] = b_bar.map(|bar| {
        let (mut ov, mut oo) = (bar.ov.clone(), bar.oo.clone());
        add(&mut oo, 1.0, &bar.eo);
        for (e, &k) in blocks.ends.iter().enumerate() {
            let size = nk * n;
            let of_vo = &bar.vo[size * e..][..size];
            add(&mut ov[size * k..][..size], 1.0, of_vo);
        }
        [ov, oo, bar.vv.clone(), bar.coulomb.clone()]
    });

    let j = fitted_coulomb(blocks, at.x);
    let j_v = fitted_coulomb_tangent(blocks, blocks_v, at.x, at_v.x);
    let sets = [&blocks.ov, &blocks.oo, &blocks.vv, &j];
    let sets_v = [&blocks_v.ov, &blocks_v.oo, &blocks_v.vv, &j_v];
    let sum = |bars: &[Vec<f64>; 4], sets: [&Vec<f64>; 4]| {
        let mut m = vec![0.0; nk * nk];
        for (bar, b) in bars.iter().zip(sets) {
            let d = (nk, b.len() / nk.max(1));
            add(&mut m, 1.0, &matmul(bar, d, false, b, d, true));
        }
        m
    };
    let mut m = sum(&bars, sets);
    let mut m_v = sum(&bars_v, sets);
    let of_b = sum(&bars, sets_v);
    let scale = [&m, &m_v, &of_b]
        .map(|m| norm(m))
        .into_iter()
        .fold(0.0, f64::max);
    add(&mut m_v, 1.0, &of_b);
    let mut skew = transposed(&m_v, k2);
    add(&mut skew, -1.0, &m_v);
    let asymmetry = match norm(&skew) {
        0.0 => 0.0,
        skew => 0.5 * skew / scale,
    };

    // W = L⁻ᵀ M L⁻¹ and W^v = L⁻ᵀ M^v L⁻¹ − H W − (H W)ᵀ, H = L⁻ᵀ L^vᵀ; both
    // orders into the element stored.
    let unfit = |x: &mut [f64]| solve_lower(&blocks.metric, nk, true, x);
    let mut turn = transposed(&blocks_v.metric, k2);
    unfit(&mut turn);
    let both = |m: &mut Vec<f64>| {
        unfit(m);
        *m = transposed(m, k2);
        unfit(m);
    };
    both(&mut m);
    both(&mut m_v);
    let hw = matmul(&turn, k2, false, &m, k2, false);
    add(&mut m_v, -1.0, &hw);
    add(&mut m_v, -1.0, &transposed(&hw, k2));
    for (b, &l) in blocks.aux.iter().enumerate() {
        for (a, &k) in blocks.aux.iter().enumerate() {
            out_v.fit.metric[lower_index(k.max(l), k.min(l))] -= 0.5 * m_v[a + nk * b];
        }
    }

    // Ī and Ī^v = L⁻ᵀ B̄^v − H Ī.
    for (bar, bar_v) in bars.iter_mut().zip(&mut bars_v).take(3) {
        unfit(bar);
        unfit(bar_v);
        let d = (nk, bar.len() / nk.max(1));
        add(bar_v, -1.0, &matmul(&turn, k2, false, bar, d, false));
    }
    let ([ov, _, vv, _], [ov_v, oo_v, vv_v, _]) = (&bars, &bars_v);

    for (place, &k) in blocks.occ.iter().enumerate() {
        let slab = &at.source.slabs[k];
        let to = positions(&slab.aux, &blocks.aux);
        let values_bar = [ov, ov_v].map(|ov| {
            let mut out = vec![0.0; n * slab.aux.len()];
            for (x, to) in to.iter().enumerate() {
                let Some(to) = to else { continue };
                for c in 0..n {
                    out[c + n * to] = ov[x + nk * (c + n * place)];
                }
            }
            out
        });
        slab_adjoint_tangent(
            &at.source,
            &at_v.source,
            k,
            space,
            at_v.q,
            [&values_bar[0], &values_bar[1]],
            &mut out_v.fit.slabs[k],
            q_bar_v,
        );
    }

    let mut lmos = vec![0.0; no * no * nk];
    for (e, &end) in blocks.ends.iter().enumerate() {
        for k in 0..no {
            for x in 0..nk {
                lmos[k + no * (end + no * x)] += oo_v[x + nk * (k + no * e)];
            }
        }
    }
    add_like(&mut out_v.like.lmo, &blocks.occ, &blocks.aux, &lmos);

    if n == 0 {
        return asymmetry;
    }
    // vv at [(a, c), K], symmetrized, and J^K over the space's PAOs:
    // Q̄ = 2 J Q s and J̄ = Q s Qᵀ, moving.
    let (q, q_v, wide, square) = (at.q, at_v.q, (np, n), (np, np));
    let [vv, vv_v] = [vv, vv_v].map(|vv| transposed(vv, (nk, n * n)));
    let of = |source: &Source<'_>| source.like.pao.block(&space.paos, &blocks.aux);
    let (j, j_v) = (of(&at.source), of(&at_v.source));
    let mut paos = Vec::with_capacity(np * np * nk);
    for k in 0..nk {
        let [s, s_v] = [&vv, &vv_v].map(|vv| {
            let of_k = &vv[n * n * k..][..n * n];
            let mut out = transposed(of_k, (n, n));
            add(&mut out, 1.0, of_k);
            out.iter_mut().for_each(|x| *x *= 0.5);
            out
        });
        let [j, j_v] = [&j, &j_v].map(|j| &j[np * np * k..][..np * np]);
        let half = matmul(q, wide, false, &s, (n, n), false);
        let mut half_v = matmul(q, wide, false, &s_v, (n, n), false);
        add(
            &mut half_v,
            1.0,
            &matmul(q_v, wide, false, &s, (n, n), false),
        );
        add(
            q_bar_v,
            2.0,
            &matmul(j, square, false, &half_v, wide, false),
        );
        add(
            q_bar_v,
            2.0,
            &matmul(j_v, square, false, &half, wide, false),
        );
        let mut back = matmul(&half_v, wide, false, q, wide, true);
        add(&mut back, 1.0, &matmul(&half, wide, false, q_v, wide, true));
        paos.extend(back);
    }
    add_like(&mut out_v.like.pao, &space.paos, &blocks.aux, &paos);
    asymmetry
}

/// `fb_dlpno_ccsd_gradient::blocks`' adjoint of `LikePairs::block`: `x`, in
/// its result's layout, onto the packed elements it read, both orders into
/// one. An element outside `K`'s list takes nothing.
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

/// The Frobenius norm.
fn norm(x: &[f64]) -> f64 {
    x.iter().map(|x| x * x).sum::<f64>().sqrt()
}
