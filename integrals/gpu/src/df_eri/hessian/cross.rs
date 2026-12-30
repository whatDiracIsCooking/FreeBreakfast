//! The cross terms over the fit: the cut of the ERI buffer into batches of
//! store columns, and each GPU's walk over the aux atoms at its batches.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::DeviceBuf;
use fb_core_gpu::device::{
    DeviceSlice, ForkStream, GpuResources, LEFT, LOWER, NON_UNIT, OP_N, OP_T, Part, Ring,
    blas_extent, part, part_mut,
};
use fb_core_gpu::flow::fan_out;
use fb_integrals_sys::transpose_squares;

#[cfg(doc)]
use super::Localized;
use super::cross_layout::{CrossLayout, copies, cross_batches, cross_layout};
use super::gather::{Gathered, Rotated, Run, Scratch, gather};
use super::resident::OnGpu;
use super::{CrossSide, MAX_PAIRS};
#[cfg(doc)]
use crate::df_eri::EriManager;
use crate::df_eri::fragments::{Fragment, broadcast, reduce};
use crate::df_eri::jk_derivative::{
    CELL_FIELDS, Sizing, atom_blocks, block_sizes, bra_work, derivative_block, kept_pairs,
};
use crate::df_eri::layout::share;
use crate::df_eri::manager::GpuState;
use crate::df_eri::{EriDims, GPU0};
use crate::stride;

/// The cross terms ([`EriManager::hessian`]'s step 3), into `[coulomb,
/// exchange]` on the host, summed over `pairs`: one pair is one side when
/// the partner is the store (the same slab and factors), else two; two
/// pairs are four sides, each pair's products added into the one Gram
/// matrix of each term. The batches cut from gpu0's ERI
/// buffer, on several GPUs the factors and M¹ to the others through the
/// host, every GPU over its run of the batches ([`cross_columns`]), then
/// the Gram matrix and both t summed onto gpu0, Coulomb's Gram matrix
/// there, and both down. Localized, `(U, τ)` ([`Localized`]); it returns
/// the pairs exchange was built over and the store columns a batch.
#[expect(clippy::too_many_lines, reason = "the cross terms, step for step")]
pub(super) fn cross_terms(
    d: &EriDims,
    (basis, aux): (&BasisSet, &BasisSet),
    (gpus, state, ls): (&mut [&mut GpuResources], &mut [GpuState], &[DeviceBuf<f64>]),
    ons: &mut [OnGpu<'_>],
    (pairs_of, m1): (&[[CrossSide<'_>; 2]], Part<'_, f64>),
    localized: Option<(&[f64], f64)>,
    [coulomb, exchange]: [&mut [f64]; 2],
) -> Result<(usize, usize)> {
    let (n, q, n_atom) = (d.n_ao, d.n_aux, basis.natoms() as usize);
    let (n3, n_gpus) = (3 * n_atom, gpus.len());
    let n_pairs = pairs_of.len();
    let [a, b] = pairs_of[0];
    // Every pair's sides in order, a pair's partner after its store; a
    // pair of one side's partner is never read but by its Coulomb vector.
    let sides: [CrossSide<'_>; 2 * MAX_PAIRS] =
        std::array::from_fn(|s| pairs_of[(s / 2).min(n_pairs - 1)][s % 2]);
    let one_side = n_pairs == 1
        && std::ptr::eq(a.slab, b.slab)
        && a.left.as_ptr() == b.left.as_ptr()
        && a.right.as_ptr() == b.right.as_ptr();
    let n_sides = if one_side { 1 } else { 2 * n_pairs };
    let (o, k) = (a.left.len() / n, a.right.len() / n);
    let kept = kept_pairs(d, basis, &ons[GPU0].bra);
    let bra_recs = bra_work(&kept);
    let sizes = block_sizes(aux, &Sizing::Kept(&kept, &bra_recs));
    let room = (state[GPU0].buf.len(), state[GPU0].pinned.len());
    let Some((columns, held)) =
        cross_batches(d, (o, k, n_atom, sizes), room, (n_sides, n_pairs, n_gpus))
    else {
        return Err(Error::unsupported(
            "[eri] mem_per_gpu: no batch of one store column of the Hessian's cross terms \
             fits the ERI buffer; raise it, and make the manager with EriManager::hessian_least",
        ));
    };
    let l = cross_layout(
        d,
        (o, n_atom, columns, sizes.0),
        (sizes.1, sizes.2),
        (n_sides, n_pairs, held),
    );
    if n_gpus > 1 {
        for (gpu, st) in gpus.iter().zip(state.iter()) {
            st.ring[0].fork_from(gpu.stream())?;
        }
        for (s, side) in sides[..n_sides].iter().enumerate() {
            let (lo, ro) = (n * o, n * k);
            let (lc, rc) = copies(&l, s);
            broadcast(state, &side.left, &l.r.span(lc, lo), &l.p.span(l.h_x, lo))?;
            broadcast(state, &side.right, &l.r.span(rc, ro), &l.p.span(l.h_x, ro))?;
        }
        let m = 3 * q * q;
        broadcast(state, &m1, &l.r.span(l.m1, m), &l.p.span(l.h_x, m))?;
    }
    let batches: Vec<Range<usize>> = (0..k)
        .step_by(columns)
        .map(|j0| j0..k.min(j0 + columns))
        .collect();
    let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
        .zip(ls.iter())
        .zip(ons.iter_mut())
        .collect();
    let plan = CrossPlan {
        l: &l,
        shape: (o, k),
        n_sides,
        n_pairs,
        columns,
        held,
        sizes,
        kept: &kept,
        bra_recs: &bra_recs,
        localized,
    };
    let pairs = fan_out(work, |(((gpu, st), l_fac), on)| {
        let mine = &batches[share(batches.len(), gpu.gpu(), n_gpus)];
        cross_columns(
            d,
            (basis, aux),
            (gpu, st, l_fac),
            on,
            &sides[..2 * n_pairs],
            m1,
            &plan,
            mine,
        )
    })?
    .into_iter()
    .sum();

    // Exchange's Gram matrix and both t summed onto gpu0's scratch, behind
    // every GPU's walks; Coulomb's Gram matrix beside it.
    let stage = fb_core_gpu::scope!(trace, "sums");
    for (gpu, st) in gpus.iter().zip(state.iter()) {
        st.ring[0].fork_from(gpu.stream())?;
    }
    let (hl, tl) = (n3 * n3, n3 * q);
    let (n3i, qi) = (blas_extent("n3", n3)?, blas_extent("q", q)?);
    let OnGpu {
        gram, t, h_gram, ..
    } = &mut ons[GPU0];
    // ½ (t_Sᵀ t_T + t_Tᵀ t_S) of the second pair first, from gpu0's own
    // t: gpu0's first batch alone builds t, so its sum over the GPUs is
    // gpu0's. The first pair's then adds onto it after the sums.
    let first_beta = if let Some(second) = &l.second {
        let t2 = state[GPU0].buf.tenant(&l.r.span::<f64>(second.t, 2 * tl));
        for (first, other, beta) in [(0, tl, 0.0), (tl, 0, 1.0)] {
            gpus[GPU0].gemm(
                OP_T,
                OP_N,
                n3i,
                n3i,
                qi,
                0.5,
                &part(&t2, first, tl),
                qi,
                &part(&t2, other, tl),
                qi,
                beta,
                &mut part_mut(&mut *gram, hl, hl),
                n3i,
            )?;
        }
        1.0
    } else {
        0.0
    };
    {
        let (mut exchange_sum, mut t_sum) =
            (part_mut(&mut *gram, 0, hl), part_mut(&mut *t, 0, 2 * tl));
        let mut fragments = [
            Fragment::new(
                l.r.span(l.gram, hl),
                l.p.span(l.h_gram, hl),
                &mut exchange_sum,
            ),
            Fragment::new(l.r.span(l.t, 2 * tl), l.p.span(l.h_t, 2 * tl), &mut t_sum),
        ];
        reduce(gpus, state, &mut fragments)?;
    }
    // ½ (t_Sᵀ t_T + t_Tᵀ t_S).
    let gpu0 = &mut *gpus[GPU0];
    for (first, second, beta) in [(0, tl, first_beta), (tl, 0, 1.0)] {
        gpu0.gemm(
            OP_T,
            OP_N,
            n3i,
            n3i,
            qi,
            0.5,
            &part(&*t, first, tl),
            qi,
            &part(&*t, second, tl),
            qi,
            beta,
            &mut part_mut(&mut *gram, hl, hl),
            n3i,
        )?;
    }
    let ring: &ForkStream = &state[GPU0].ring[0];
    ring.fork_from(gpu0.stream())?;
    let home = h_gram.take().expect("the Gram matrices' host end is home");
    let down = ring.stream().download(home, &part(&*gram, 0, 2 * hl))?;
    let home = ring_wait!(down)?;
    ring.record_join()?;
    ring.join_into(gpu0.stream())?;
    // Element (x, y) of each, column-major, at x 3 n_atom + y.
    for y in 0..n3 {
        for x in 0..n3 {
            exchange[x * n3 + y] = home[x + n3 * y];
            coulomb[x * n3 + y] = home[hl + x + n3 * y];
        }
    }
    *h_gram = Some(home);
    stage.end([gpu0.stream()])?;
    Ok((pairs, columns))
}

/// What every GPU's share of the cross terms reads of their cut: the
/// layout, the store's `(n_occ, k)`, its sides and pairs, the store columns a
/// batch, whether U is held over the walks, [`block_sizes`], the kept
/// pairs and each class's bra records over them ([`bra_work`]), and a
/// localized run's `(U, τ)`.
struct CrossPlan<'p> {
    l: &'p CrossLayout,
    shape: (usize, usize),
    n_sides: usize,
    n_pairs: usize,
    columns: usize,
    held: bool,
    sizes: (usize, usize, usize),
    kept: &'p [Vec<[i32; 4]>],
    bra_recs: &'p [usize],
    localized: Option<(&'p [f64], f64)>,
}

/// One GPU's batches `mine`, each a run of store columns p, its factors
/// and M¹ gpu0's or its copies: its Gram matrix and t zeroed and the twos
/// up, then for each batch each side's columns up, a walk over the aux
/// atoms building `T^x` for every coordinate at the batch's columns of
/// each side, `− M^x S`, the trsm, and the batch's products added into the
/// Gram matrix. gpu0's first batch also builds both sides' t: its walk
/// contracts X with each pair's density, then `− M^x d` and the trsm.
/// Localized, each batch's columns are rotated and its rows gathered first
/// ([`gather`]), and everything after the walk's X and `X C` runs over
/// them. It returns the pairs `(a, b)` its batches kept.
#[expect(clippy::too_many_arguments, reason = "the cross terms' inputs")]
#[expect(clippy::too_many_lines, reason = "the walk, step for step")]
fn cross_columns(
    d: &EriDims,
    (basis, aux): (&BasisSet, &BasisSet),
    (gpu, st, l_fac): (&GpuResources, &mut GpuState, &DeviceBuf<f64>),
    on: &mut OnGpu<'_>,
    sides: &[CrossSide<'_>],
    m1: Part<'_, f64>,
    plan: &CrossPlan<'_>,
    mine: &[Range<usize>],
) -> Result<usize> {
    let (n, q) = (d.n_ao, d.n_aux);
    let (n2, n_atom) = (n * n, basis.natoms() as usize);
    let n3 = 3 * n_atom;
    let CrossPlan {
        l,
        shape: (o, k),
        n_sides,
        n_pairs,
        columns,
        held,
        sizes,
        kept,
        bra_recs,
        localized,
    } = *plan;
    let ring: &ForkStream = &st.ring[0];
    let (buf, pinned) = (&mut st.buf, &mut st.pinned);
    // Each side's copies of its factors, the first pair's two regions
    // always laid out.
    let copies_of = |s: usize| (s < n_sides.max(2)).then(|| copies(l, s));
    let lcs: [_; 2 * MAX_PAIRS] = std::array::from_fn(|s| {
        copies_of(s).map(|(lc, _)| buf.tenant(&l.r.span::<f64>(lc, n * o)))
    });
    let rcs: [_; 2 * MAX_PAIRS] = std::array::from_fn(|s| {
        copies_of(s).map(|(_, rc)| buf.tenant(&l.r.span::<f64>(rc, n * k)))
    });
    let m1c = buf.tenant(&l.r.span::<f64>(l.m1, 3 * q * q));
    let on0 = gpu.gpu() == GPU0;
    // On one side (as every localized run is) the partner's copy region
    // is free, and holds the left factor's columns gathered a batch.
    let [lc0, lc1, lc2, lc3] = lcs;
    let (lc1, mut gathered) = if n_sides >= 2 {
        (lc1, None)
    } else {
        (None, lc1)
    };
    let lcs = [lc0, lc1, lc2, lc3];
    let factors: [(Part<'_, f64>, Part<'_, f64>); 2 * MAX_PAIRS] = std::array::from_fn(|s| {
        match (on0, &lcs[s], &rcs[s]) {
            (false, Some(lc), Some(rc)) if s < n_sides => (part(lc, 0, n * o), part(rc, 0, n * k)),
            // gpu0's, or a side that is never read.
            _ => sides
                .get(s)
                .map_or((sides[0].left, sides[0].right), |side| {
                    (side.left, side.right)
                }),
        }
    });
    let m1 = if on0 { m1 } else { part(&m1c, 0, 3 * q * q) };
    let mut twos = buf.tenant(&l.r.span::<f64>(l.twos, n));
    let mut cf = buf.tenant(&l.r.span::<f64>(l.cf, n_sides * q * o * columns));
    let mut x = buf.tenant(&l.r.span::<f64>(l.x, 3 * n2 * sizes.0));
    let mut w = buf.tenant(&l.r.span::<f64>(l.w, n * sizes.0 * columns));
    let u_len = if held {
        n_sides * 3 * n * q
    } else {
        n * sizes.0
    } * o;
    let mut u = buf.tenant(&l.r.span::<f64>(l.u, u_len));
    let mut v = buf.tenant(&l.r.span::<f64>(l.v, n_sides * n3 * sizes.0 * o * columns));
    let mut cells_dev = buf.tenant(&l.r.span::<i32>(l.cells, CELL_FIELDS * sizes.1));
    let mut r = buf.tenant(&l.r.span::<f64>(l.blocks, n_sides * n3 * q * o * columns));
    // Each pair's two Coulomb vectors t and fitted vectors, the second's
    // in its own regions.
    let mut ts: [_; MAX_PAIRS] = std::array::from_fn(|p| match (p, &l.second) {
        (0, _) => Some(buf.tenant(&l.r.span::<f64>(l.t, 2 * n3 * q))),
        (_, Some(second)) => Some(buf.tenant(&l.r.span::<f64>(second.t, 2 * n3 * q))),
        _ => None,
    });
    let mut dds: [_; MAX_PAIRS] = std::array::from_fn(|p| match (p, &l.second) {
        (0, _) => Some(buf.tenant(&l.r.span::<f64>(l.dd, 2 * q))),
        (_, Some(second)) => Some(buf.tenant(&l.r.span::<f64>(second.dd, 2 * q))),
        _ => None,
    });
    let mut gram = buf.tenant(&l.r.span::<f64>(l.gram, n3 * n3));
    let mut rot = buf.tenant(&l.r.span::<f64>(l.rot, o * o));
    let (left, lower, non_unit) = (LEFT, LOWER, NON_UNIT);
    let (ni, qi, n3i) = (
        blas_extent("n", n)?,
        blas_extent("q", q)?,
        blas_extent("n3", n3)?,
    );
    for t in ts.iter_mut().flatten() {
        gpu.stream().zero(t)?;
    }
    gpu.stream().zero(&mut gram)?;

    // The twos up on the ring stream, behind the GPU's work so far.
    ring.fork_from(gpu.stream())?;
    let mut h_twos = pinned.tenant(&l.p.span::<f64>(l.h_twos, n));
    h_twos.fill(2.0);
    drop(ring_wait!(ring.stream().upload(&mut twos, h_twos)?)?);
    if let Some((u_host, _)) = localized {
        let mut h_rot = pinned.tenant(&l.p.span::<f64>(l.h_x, o * o));
        h_rot.copy_from_slice(u_host);
        drop(ring_wait!(ring.stream().upload(&mut rot, h_rot)?)?);
    }
    ring.record_join()?;
    ring.join_into(gpu.stream())?;
    let mut pairs = 0;

    let blocks = atom_blocks(aux);
    let orbital: Vec<Range<usize>> = atom_blocks(basis).into_iter().map(|(_, f)| f).collect();
    for (at, js) in mine.iter().enumerate() {
        // gpu0's first batch is the first of all: its walk builds t.
        let coulomb = on0 && at == 0;
        let batch = fb_core_gpu::scope!("batch");
        let stage = fb_core_gpu::scope!(trace, "columns up");
        let (j0, jb) = (js.start, js.len());
        let jbi = blas_extent("jb", jb)?;
        // Each side's columns up, a column at a time, behind the GPU's
        // work so far (the last batch's reads of them), and on the first
        // batch the pairs' fitted vectors; localized, the rotated columns
        // over the batch's gathered rows in their place.
        ring.fork_from(gpu.stream())?;
        if localized.is_none() {
            let qoj = q * o * jb;
            let mut h_col = pinned.tenant(&l.p.span::<f64>(l.h_pairs, q * o));
            for (s, side) in sides[..n_sides].iter().enumerate() {
                let (from, to) = (&side.slab[q * o * j0..][..qoj], s * qoj);
                let to = &mut part_mut(&mut cf, to, qoj);
                h_col = Ring::upload_chunked(gpu.stream(), ring, h_col, from, to, false)?.home()?;
            }
        }
        if coulomb {
            let mut h_d = pinned.tenant(&l.p.span::<f64>(l.h_dd, q));
            for (s, side) in sides.iter().enumerate() {
                h_d.copy_from_slice(side.coulomb.0);
                let dd = dds[s / 2]
                    .as_mut()
                    .expect("a pair's fitted vectors' region");
                let d_up = (ring.stream()).upload(&mut part_mut(dd, (s % 2) * q, q), h_d)?;
                h_d = ring_wait!(d_up)?;
            }
        }
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        // The batch's rows, runs (g, a, len) of rows a..a + len at gathered
        // rows g..g + len, and their count ob; localized, the factor's
        // columns gathered by the same runs into the free side's region.
        #[expect(
            clippy::disallowed_macros,
            reason = "small scratch: a batch's runs of rows, at most n_occ triples"
        )]
        let (runs, ob) = match localized {
            Some((_, tau)) => {
                let from = Rotated {
                    store: sides[0].slab,
                    tau,
                    rot: &rot,
                    l_fac,
                    q,
                    o,
                    columns,
                };
                let mut scratch = Scratch {
                    pinned: &mut *pinned,
                    lp: &l.p,
                    h_pairs: l.h_pairs,
                    h_x: l.h_x,
                    cf: &mut cf,
                    r: &mut r,
                    x: &mut x,
                };
                let Gathered { runs, count } = gather(gpu, ring, &from, &mut scratch, js)?;
                let into = gathered.as_mut().expect("a localized run is over one side");
                for run in &runs {
                    gpu.stream().copy_device(
                        &mut part_mut(into, n * run.at, n * run.len),
                        &part(&factors[0].0, n * run.row, n * run.len),
                    )?;
                }
                (runs, count)
            }
            None => (
                vec![Run {
                    at: 0,
                    row: 0,
                    len: o,
                }],
                o,
            ),
        };
        pairs += ob * jb;
        // A coordinate's block of a side: n_aux × ob jb, column (i, j0 +
        // jl) at g + ob jl, the batch's gathered row g of i.
        let (obi, qoj) = (blas_extent("ob", ob)?, q * ob * jb);
        gpu.stream()
            .zero(&mut part_mut(&mut r, 0, n_sides * n3 * qoj))?;
        stage.end([gpu.stream()])?;

        // T^x over the walk, and on the first batch g^x.
        for (block_atom, (shells, funcs)) in blocks.iter().enumerate() {
            let nb = funcs.len();
            if nb == 0 {
                continue;
            }
            let (p0, nbi) = (funcs.start, blas_extent("nb", nb)?);
            let nb_64 = stride("nb", nb)?;
            let stage = fb_core_gpu::scope!(trace, "X");
            derivative_block(
                gpu,
                ring,
                (d, aux, kept, bra_recs),
                (&on.bra, &on.aux_dev, &on.aux_rec, &on.aux_sph),
                (shells, funcs, 0..d.n_ao, false),
                (pinned, &l.p, l.h_cells),
                &mut cells_dev,
                &mut x,
            )?;
            stage.end([gpu.stream(), ring.stream()])?;
            // Each coordinate's X with its contracted index outermost,
            // X[n][m][P] at P + nb (m + n_ao n), so that `X C` is one gemm.
            let stage = fb_core_gpu::scope!(trace, "X^T");
            transpose_squares(
                gpu.stream(),
                (3, n, nb),
                &mut part_mut(&mut x, 0, 3 * n2 * nb),
            )?;
            stage.end([gpu.stream()])?;
            let nni = blas_extent("nb * n", nb * n)?;
            gpu.stream()
                .zero(&mut part_mut(&mut v, 0, n_sides * n3 * nb * ob * jb))?;
            for kx in 0..3 {
                let xk = part(&x, kx * n2 * nb, n2 * nb);
                if coulomb {
                    let stage = fb_core_gpu::scope!(trace, "g^x");
                    for (s, side) in sides.iter().enumerate() {
                        // E(P, m) = Σ_n X[m][n][P] D_nm into W, at P + nb m.
                        gpu.gemm_strided_batched(
                            OP_N,
                            OP_N,
                            nbi,
                            1,
                            ni,
                            1.0,
                            &xk,
                            nni,
                            nb_64,
                            &side.coulomb.1,
                            ni,
                            stride("n", n)?,
                            0.0,
                            &mut w,
                            nbi,
                            nb_64,
                            ni,
                        )?;
                        let t = ts[s / 2]
                            .as_mut()
                            .expect("a pair's Coulomb vectors' region");
                        for (a, ma) in orbital.iter().enumerate() {
                            let at = (s % 2) * n3 * q + (3 * a + kx) * q + p0;
                            let mut out = part_mut(t, at, nb);
                            // g^x = −2 Σ_{m on A} E(P, m) + [P on A] 2 Σ_m E(P, m).
                            if !ma.is_empty() {
                                gpu.gemv(
                                    OP_N,
                                    nbi,
                                    blas_extent("ma.len()", ma.len())?,
                                    -1.0,
                                    &part(&w, nb * ma.start, nb * ma.len()),
                                    nbi,
                                    &part(&twos, 0, ma.len()),
                                    1.0,
                                    &mut out,
                                )?;
                            }
                            if a == block_atom {
                                gpu.gemv(
                                    OP_N,
                                    nbi,
                                    ni,
                                    1.0,
                                    &part(&w, 0, nb * n),
                                    nbi,
                                    &part(&twos, 0, n),
                                    1.0,
                                    &mut out,
                                )?;
                            }
                        }
                    }
                    stage.end([gpu.stream()])?;
                }
                for (s, &(lf, rf)) in factors[..n_sides].iter().enumerate() {
                    // The left factor over the batch's rows.
                    let lr = match (localized, &gathered) {
                        (Some(_), Some(g)) => part(g, 0, n * ob),
                        _ => lf,
                    };
                    let stage = fb_core_gpu::scope!(trace, "X C");
                    let cj = part(&rf, n * j0, n * (k - j0));
                    // W[m](P, jl) = Σ_n X[m][n][P] R_n,j0+jl, at P + nb (m + n_ao jl).
                    gpu.gemm(
                        OP_N, OP_N, nni, jbi, ni, 1.0, &xk, nni, &cj, ni, 0.0, &mut w, nni,
                    )?;
                    stage.end([gpu.stream()])?;
                    // U[m](P, i) = Σ_n X[m][n][P] L_ni at P + nb (i + uo m):
                    // a block's own over the batch's gathered rows (uo =
                    // ob) or, held, its slot of every block's over every
                    // row (uo = n_occ), formed on the GPU's first batch
                    // and read a run of the rows at a time.
                    let uo = if held { o } else { ob };
                    let u0 = if held {
                        (s * q + p0) * 3 * n * o + kx * n * nb * o
                    } else {
                        0
                    };
                    if !held || at == 0 {
                        let stage = fb_core_gpu::scope!(trace, "X L");
                        let (lu, cols) = if held { (lf, o) } else { (lr, ob) };
                        let cols_i = blas_extent("cols", cols)?;
                        gpu.gemm_strided_batched(
                            OP_N,
                            OP_N,
                            nbi,
                            cols_i,
                            ni,
                            1.0,
                            &xk,
                            nni,
                            nb_64,
                            &part(&lu, 0, n * cols),
                            ni,
                            0,
                            0.0,
                            &mut part_mut(&mut u, u0, n * nb * cols),
                            nbi,
                            stride("nb * cols", nb * cols)?,
                            ni,
                        )?;
                        stage.end([gpu.stream()])?;
                    }
                    let ub = part(&u, u0, n * nb * uo);
                    let stage = fb_core_gpu::scope!(trace, "Y and Z");
                    // T^x on B's rows at A into V, column (s, A, k, i, p)
                    // at P + nb (i + ob (p + jb (3 (n_atom s + A) + k))):
                    // −Y and the swapped half on A's m. The atoms' m cover
                    // every m, so B's own, [P on A]'s Z and swapped half
                    // on every m less B's m, is the others' negated sum,
                    // formed after the coordinates.
                    for (a, ma) in orbital.iter().enumerate() {
                        if a == block_atom || ma.is_empty() {
                            continue;
                        }
                        let (m0, wa) = (ma.start, ma.len());
                        let va = nb * ob * jb * (s * n3 + 3 * a + kx);
                        // −Y_ip: −Σ_m L_mi W[m](P, p), a batch over p.
                        let wa_i = blas_extent("wa", wa)?;
                        gpu.gemm_strided_batched(
                            OP_N,
                            OP_N,
                            nbi,
                            obi,
                            wa_i,
                            -1.0,
                            &part(&w, nb * m0, nb * (n * jb - m0)),
                            nbi,
                            i64::from(nni),
                            &part(&lr, m0, n * ob - m0),
                            ni,
                            0,
                            0.0,
                            &mut part_mut(&mut v, va, nb * ob * jb),
                            nbi,
                            stride("nb * ob", nb * ob)?,
                            jbi,
                        )?;
                        // The swapped half: −Σ_m U[m](P, i) R_mp, a run of
                        // rows at a time when U is held, else at once.
                        let whole = [Run {
                            at: 0,
                            row: 0,
                            len: ob,
                        }];
                        let reads: &[Run] = if held { &runs } else { &whole };
                        for &Run { at: g, row, len } in reads {
                            let us = nb * (uo * m0 + row);
                            let vg = va + nb * g;
                            gpu.gemm(
                                OP_N,
                                OP_N,
                                blas_extent("nb * len", nb * len)?,
                                jbi,
                                wa_i,
                                -1.0,
                                &part(&ub, us, nb * uo * n - us),
                                blas_extent("nb * uo", nb * uo)?,
                                &part(&cj, m0, n * jb - m0),
                                ni,
                                1.0,
                                &mut part_mut(&mut v, vg, nb * ob * jb - nb * g),
                                blas_extent("nb * ob", nb * ob)?,
                            )?;
                        }
                    }
                    stage.end([gpu.stream()])?;
                }
            }
            // V into r's blocks on B's rows, every side's coordinates in
            // one copy, then B's own: −Σ_A of every atom's block (B's own
            // zero in V), a batch over its columns of each coordinate.
            let stage = fb_core_gpu::scope!(trace, "Y and Z");
            let cols = n_sides * n3 * ob * jb;
            gpu.stream().copy_2d(
                &mut part_mut(&mut r, p0, n_sides * n3 * qoj - p0),
                qi,
                &part(&v, 0, nb * cols),
                nbi,
                nbi,
                blas_extent("cols", cols)?,
            )?;
            for s in 0..n_sides {
                let own = s * n3 * qoj + 3 * block_atom * qoj + p0;
                let n_atom_i = blas_extent("n_atom", n_atom)?;
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    nbi,
                    1,
                    n_atom_i,
                    -0.5,
                    &part(&v, nb * ob * jb * s * n3, nb * ob * jb * n3),
                    blas_extent("3 * nb * ob * jb", 3 * nb * ob * jb)?,
                    nb_64,
                    &part(&twos, 0, n_atom),
                    n_atom_i,
                    0,
                    0.0,
                    &mut part_mut(&mut r, own, n_sides * n3 * qoj - own),
                    qi,
                    stride("q", q)?,
                    blas_extent("3 * ob * jb", 3 * ob * jb)?,
                )?;
            }
            stage.end([gpu.stream()])?;
        }
        // − M^x S and on the first batch − M^x d: M¹[k]'s rows on A against
        // the columns, and their transpose against the columns' rows on A.
        let stage = fb_core_gpu::scope!(trace, "M^x");
        let (qoji, owide) = (blas_extent("qoj", qoj)?, blas_extent("ob * jb", ob * jb)?);
        for (a, (_, pa)) in blocks.iter().enumerate() {
            if pa.is_empty() {
                continue;
            }
            let qai = blas_extent("pa.len()", pa.len())?;
            for kx in 0..3 {
                let m1k = part(&m1, kx * q * q + pa.start, q * q - pa.start);
                for s in 0..n_sides {
                    let (cs, slab) = (part(&cf, s * qoj, qoj), s * n3 * qoj + (3 * a + kx) * qoj);
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        qai,
                        owide,
                        qi,
                        -1.0,
                        &m1k,
                        qi,
                        &cs,
                        qi,
                        1.0,
                        &mut part_mut(&mut r, slab + pa.start, qoj - pa.start),
                        qi,
                    )?;
                    gpu.gemm(
                        OP_T,
                        OP_N,
                        qi,
                        owide,
                        qai,
                        -1.0,
                        &m1k,
                        qi,
                        &part(&cs, pa.start, qoj - pa.start),
                        qi,
                        1.0,
                        &mut part_mut(&mut r, slab, qoj),
                        qi,
                    )?;
                }
                if coulomb {
                    for s in 0..2 * n_pairs {
                        let (t, dd) = (
                            ts[s / 2]
                                .as_mut()
                                .expect("a pair's Coulomb vectors' region"),
                            dds[s / 2]
                                .as_ref()
                                .expect("a pair's fitted vectors' region"),
                        );
                        let slab = (s % 2) * n3 * q + (3 * a + kx) * q;
                        let ds = part(dd, (s % 2) * q, q);
                        gpu.gemm(
                            OP_N,
                            OP_N,
                            qai,
                            1,
                            qi,
                            -1.0,
                            &m1k,
                            qi,
                            &ds,
                            qi,
                            1.0,
                            &mut part_mut(t, slab + pa.start, q - pa.start),
                            qi,
                        )?;
                        gpu.gemm(
                            OP_T,
                            OP_N,
                            qi,
                            1,
                            qai,
                            -1.0,
                            &m1k,
                            qi,
                            &part(&ds, pa.start, q - pa.start),
                            qi,
                            1.0,
                            &mut part_mut(t, slab, q),
                            qi,
                        )?;
                    }
                }
            }
        }
        stage.end([gpu.stream()])?;
        let stage = fb_core_gpu::scope!(trace, "trsm");
        fb_recipes::trsm(
            gpu,
            left,
            lower,
            OP_N,
            non_unit,
            qi,
            blas_extent("n_sides * n3 * ob * jb", n_sides * n3 * ob * jb)?,
            1.0,
            l_fac,
            qi,
            &mut part_mut(&mut r, 0, n_sides * n3 * qoj),
            qi,
        )?;
        if coulomb {
            for t in ts.iter_mut().flatten() {
                fb_recipes::trsm(
                    gpu,
                    left,
                    lower,
                    OP_N,
                    non_unit,
                    qi,
                    blas_extent("2 * n3", 2 * n3)?,
                    1.0,
                    l_fac,
                    qi,
                    t,
                    qi,
                )?;
            }
        }
        stage.end([gpu.stream()])?;
        let stage = fb_core_gpu::scope!(trace, "Gram");
        // Exchange's Gram matrix += −(r_Sᵀ r_T + r_Tᵀ r_S) a pair, −2 r_Sᵀ
        // r_S on one side.
        let products: &[(usize, usize, f64)] = match n_sides {
            1 => &[(0, 0, -2.0)],
            2 => &[(0, 1, -1.0), (1, 0, -1.0)],
            _ => &[(0, 1, -1.0), (1, 0, -1.0), (2, 3, -1.0), (3, 2, -1.0)],
        };
        for &(first, second, alpha) in products {
            gpu.gemm(
                OP_T,
                OP_N,
                n3i,
                n3i,
                qoji,
                alpha,
                &part(&r, first * n3 * qoj, n3 * qoj),
                qoji,
                &part(&r, second * n3 * qoj, n3 * qoj),
                qoji,
                1.0,
                &mut gram,
                n3i,
            )?;
        }
        stage.end([gpu.stream()])?;
        batch.end([gpu.stream()])?;
    }
    Ok(pairs)
}
