//! Fits a block of a derivative J/K's factors across the GPUs: the pass over
//! a GPU's share of B's rows, the sum of every GPU's piece onto gpu0, and the
//! block's fitted pairs.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core::primitives::chunk_ranges;
use fb_core_gpu::budget::{DeviceBuf, DeviceTenant, PinnedBuf, PinnedTenant};
use fb_core_gpu::device::{
    ForkStream, GpuResources, LEFT, LOWER, NON_UNIT, OP_N, OP_T, Part, blas_extent, part, part_mut,
};
use fb_core_gpu::flow::fan_out;
use fb_integrals_sys::{gather_tables, packed_gather};

use super::plan::{DerivativeLayout, crossing};
use crate::df_eri::fragments::broadcast;
use crate::df_eri::layout::Regions;
use crate::df_eri::manager::GpuState;
use crate::df_eri::pass::pair_columns;
use crate::df_eri::{EriDims, GPU0};

/// One pass over a GPU's `share` of B's rows, `rows` a batch: each batch's
/// squares `B_Q`, its rows among the share's first `on_card` (the GPU's
/// resident ones) gathered where they lie in `resident` and the rest
/// uploaded from `b`, the host copy, first, on `ring`'s stream through the
/// J/K call's gather; then `f(gpu, first row, rows, squares)` on the GPU's
/// stream, the ring stream joined into it behind the gather and forked
/// from it behind `f`. The pass stages in regions of the caller's layout,
/// `r` of the ERI buffer and `p` of its pinned staging: the gather weights
/// (the J/K call's first region, written by the build), the gather tables,
/// a batch's packed rows and its squares; the tables' and the packed rows'
/// host ends.
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
pub(in crate::df_eri) fn walk_b(
    (d, basis, b, rows): (&EriDims, &BasisSet, &[f64], usize),
    (share, on_card): (Range<usize>, usize),
    gpu: &GpuResources,
    ring: &ForkStream,
    (buf, pinned, resident): (&mut DeviceBuf<u8>, &mut PinnedBuf<u8>, &DeviceBuf<f64>),
    (r, [weights, tables, staging, squares]): (&Regions, [usize; 4]),
    (p, [h_tables, h_packed]): (&Regions, [usize; 2]),
    mut f: impl FnMut(&GpuResources, usize, usize, Part<'_, f64>) -> Status,
) -> Status {
    let (n, n_col) = (d.n_ao, d.n_col);
    let n2 = n * n;
    let up = ring.stream();
    let weights = buf.tenant(&r.span::<f64>(weights, n_col));
    let mut staging = buf.tenant(&r.span::<f64>(staging, rows * n_col));
    let mut squares = buf.tenant(&r.span::<f64>(squares, rows * n2));
    let t_dev = buf.tenant(&r.span::<i32>(tables, 2 * n_col));
    // The gather tables, checked and uploaded on the ring stream behind
    // the GPU's work so far.
    ring.fork_from(gpu.stream())?;
    let mut h_t = pinned.tenant(&p.span::<i32>(h_tables, 2 * n_col));
    pair_columns(d, basis, |col, m, nn, _| {
        h_t[col] = m;
        h_t[n_col + col] = nn;
    });
    let (gather, tables_up) = gather_tables(up, (n, n_col), h_t, t_dev)?;
    drop(ring_wait!(tables_up)?);
    let mut h_packed = Some(pinned.tenant(&p.span::<f64>(h_packed, rows * n_col)));
    for cut in chunk_ranges(share.clone(), rows) {
        let (p0, r) = (cut.start, cut.len());
        let here = (share.start + on_card).saturating_sub(p0).min(r);
        if here > 0 {
            packed_gather(
                &gather,
                here,
                &weights,
                &part(resident, n_col * (p0 - share.start), n_col * here),
                &mut part_mut(&mut squares, 0, here * n2),
            )?;
        }
        let (from, len) = (p0 + here, (r - here) * n_col);
        let packed_up = if len > 0 {
            let mut packed = h_packed.take().expect("the packed rows' host end is home");
            packed[..len].copy_from_slice(&b[n_col * from..][..len]);
            let packed_up = up.upload(&mut part_mut(&mut staging, 0, len), packed)?;
            packed_gather(
                &gather,
                r - here,
                &weights,
                &part(&staging, 0, len),
                &mut part_mut(&mut squares, here * n2, (r - here) * n2),
            )?;
            Some(packed_up)
        } else {
            None
        };
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        f(gpu, p0, r, part(&squares, 0, r * n2))?;
        // The next batch's upload and gather behind the compute.
        ring.fork_from(gpu.stream())?;
        if let Some(packed_up) = packed_up {
            h_packed = Some(ring_wait!(packed_up)?);
        }
    }
    drop(gather);
    ring.record_join()?;
    ring.join_into(gpu.stream())
}

/// `len` elements at `at` of region `region` of every GPU's ERI buffer
/// summed onto gpu0's, on the host in GPU order: each GPU's piece down on
/// its first ring stream, forked from its stream behind the work that
/// wrote it, into its host end of what crosses, region `h_x` of `p`; each
/// added into gpu0's, and the sum up into gpu0's piece, every copy waited
/// for. `gpu0s` is gpu0's tenant of the region, which the caller holds;
/// every other GPU's is carved here, at region `region` of `r`.
pub(in crate::df_eri) fn sum_onto_gpu0(
    gpus: &[&mut GpuResources],
    state: &mut [GpuState],
    (r, p, h_x): (&Regions, &Regions, usize),
    (region, at, len): (usize, usize, usize),
    gpu0s: &mut DeviceTenant<f64>,
) -> Status {
    let mut sum: Option<PinnedTenant<f64>> = None;
    for (gpu, st) in gpus.iter().zip(state.iter_mut()) {
        let ring = &st.ring[0];
        ring.fork_from(gpu.stream())?;
        let theirs = (gpu.gpu() != GPU0).then(|| st.buf.tenant(&r.span::<f64>(region, at + len)));
        let piece = part(theirs.as_ref().unwrap_or(gpu0s), at, len);
        let h = st.pinned.tenant(&p.span::<f64>(h_x, len));
        let h = ring_wait!(ring.stream().download(h, &piece)?)?;
        match &mut sum {
            None => sum = Some(h),
            Some(sum) => sum.iter_mut().zip(h.iter()).for_each(|(s, x)| *s += x),
        }
    }
    let sum = sum.expect("at least one GPU");
    drop(ring_wait!(
        state[GPU0].ring[0]
            .stream()
            .upload(&mut part_mut(gpu0s, at, len), sum)?
    )?);
    Ok(())
}

/// What every pass of a call over B's rows reads.
pub(super) struct Pass<'a> {
    /// The call's layout, whose regions the pass stages in.
    pub(super) l: &'a DerivativeLayout,
    pub(super) d: &'a EriDims,
    pub(super) basis: &'a BasisSet,
    /// B's host copy.
    pub(super) b: &'a [f64],
    /// The rows of B a batch.
    pub(super) rows: usize,
    /// Every GPU's share of B's rows, and its resident rows of it.
    pub(super) shares: &'a [(Range<usize>, usize)],
    /// The metric's factor on gpu0.
    pub(super) l_fac: &'a DeviceBuf<f64>,
    /// The call's run, which sizes the host end of what crosses.
    pub(super) per_run: usize,
}

impl Pass<'_> {
    /// [`walk_b`] over one GPU's `share` of B's rows, in the layout's
    /// regions of `st`'s ERI buffer and staging.
    pub(super) fn over_rows(
        &self,
        share: &(Range<usize>, usize),
        gpu: &GpuResources,
        st: &mut GpuState,
        f: impl FnMut(&GpuResources, usize, usize, Part<'_, f64>) -> Status,
    ) -> Status {
        let l = self.l;
        walk_b(
            (self.d, self.basis, self.b, self.rows),
            share.clone(),
            gpu,
            &st.ring[0],
            (&mut st.buf, &mut st.pinned, &st.resident),
            (&l.r, [l.weights, l.tables, l.staging, l.squares]),
            (&l.p, [l.h_tables, l.h_packed]),
            f,
        )
    }
}

/// One block of the factors' columns on gpu0, `kb` columns each: `L`, and
/// `R` where it is not `L`.
pub(super) struct BlockFactors<'a> {
    pub(super) left: Part<'a, f64>,
    pub(super) right: Option<Part<'a, f64>>,
    pub(super) kb: usize,
}

/// What a block's fit writes: gpu0's tenants of D (read), d and c of
/// density `i` of its group, whose regions every other GPU carves its own
/// at, and whether d is fitted too.
pub(super) struct Fitted<'a> {
    pub(super) dm: &'a mut DeviceTenant<f64>,
    pub(super) dv: &'a mut DeviceTenant<f64>,
    pub(super) cf: &'a mut DeviceTenant<f64>,
    pub(super) i: usize,
    /// Whether `γ_Q = B_Q · D` and `d = L⁻ᵀ γ` are formed with c.
    pub(super) gamma: bool,
}

/// A block's extents, as counts and as BLAS extents: `no` a factor's
/// elements and `nc` the columns of c in all.
struct Extents {
    n: usize,
    q: usize,
    no: usize,
    n2: usize,
    nc: usize,
    two: bool,
    ni: i32,
    qi: i32,
    oi: i32,
    noi: i32,
    n2i: i32,
}

/// The call's fit of one block of the factors' columns.
///
/// On several GPUs the block's factors to the others through the host, R
/// alone or R then L side by side, gathered first into gpu0's own region
/// of the copies; then every GPU's pass over its share of B's rows, `Rᵀ
/// B_Q` and with two factors `Lᵀ B_Q` transposed into its rows of c, and
/// with `fitted.gamma` `γ_Q = B_Q · D` into its rows of d, the rest zero;
/// summed onto gpu0 on the host in GPU order, c a run of whole columns at
/// a time; then on gpu0 `c = L⁻ᵀ c` and with `fitted.gamma` `d = L⁻ᵀ γ`
/// (L here the metric's factor).
pub(super) fn fit_block(
    gpus: &mut [&mut GpuResources],
    state: &mut [GpuState],
    pass: &Pass<'_>,
    factors: &BlockFactors<'_>,
    mut fitted: Fitted<'_>,
) -> Status {
    let (n, q, kb) = (pass.d.n_ao, pass.d.n_aux, factors.kb);
    let two = factors.right.is_some();
    let (no, n2) = (n * kb, n * n);
    let e = Extents {
        n,
        q,
        no,
        n2,
        nc: if two { 2 * no } else { no },
        two,
        ni: blas_extent("n", n)?,
        qi: blas_extent("q", q)?,
        oi: blas_extent("kb", kb)?,
        noi: blas_extent("no", no)?,
        n2i: blas_extent("n2", n2)?,
    };
    let several = gpus.len() > 1;
    // Every ring stream forked behind its GPU's work so far, which may
    // still read the last block's copies.
    for (gpu, st) in gpus.iter().zip(state.iter()) {
        st.ring[0].fork_from(gpu.stream())?;
    }
    if several {
        spread_factors(gpus, state, pass.l, factors, &e)?;
    }
    pass_over_rows(gpus, state, pass, factors, &e, &mut fitted)?;
    if several {
        sum_pieces(gpus, state, pass, &e, &mut fitted)?;
    }
    solve_fit(gpus[GPU0], pass.l_fac, &e, &mut fitted)
}

/// The block's factors from gpu0 to every other GPU through the host: R
/// alone, or R then L side by side, gathered first into gpu0's own region
/// of the copies.
fn spread_factors(
    gpus: &[&mut GpuResources],
    state: &mut [GpuState],
    l: &DerivativeLayout,
    factors: &BlockFactors<'_>,
    e: &Extents,
) -> Status {
    let (no, nc) = (e.no, e.nc);
    let to_c = l.r.span(l.cc, nc);
    if e.two {
        let rf = factors.right.unwrap_or(factors.left);
        let mut both = state[GPU0].buf.tenant(&l.r.span::<f64>(l.cc, nc));
        let up = gpus[GPU0].stream();
        up.copy_device(&mut part_mut(&mut both, 0, no), &rf)?;
        up.copy_device(&mut part_mut(&mut both, no, no), &factors.left)?;
        state[GPU0].ring[0].fork_from(up)?;
        broadcast(state, &part(&both, 0, nc), &to_c, &l.p.span(l.h_x, nc))
    } else {
        broadcast(state, &factors.left, &to_c, &l.p.span(l.h_x, no))
    }
}

/// One GPU's tenants of a block's fit, and the factors whose pairs it
/// fits.
struct OnGpu<'a> {
    dm: &'a DeviceTenant<f64>,
    dv: &'a mut DeviceTenant<f64>,
    cf: &'a mut DeviceTenant<f64>,
    /// A batch's half-transformed rows.
    half: DeviceTenant<f64>,
    gamma: bool,
    /// Each factor whose pairs are fitted, and where its pairs lie in c:
    /// R's at the head, L's past them.
    both: [(Part<'a, f64>, usize); 2],
    two: bool,
}

impl OnGpu<'_> {
    /// One batch of B's squares `sq`, rows `p0..p0 + r`: with `gamma`
    /// `γ_Q = B_Q · D` into d's rows, and `Fᵀ B_Q` for each fitted factor
    /// F, `o × n` at `(i + o s) + n o Q`, then into its c's rows at
    /// `P + n_aux (i + o s)`.
    fn batch(
        &mut self,
        gpu: &GpuResources,
        e: &Extents,
        p0: usize,
        r: usize,
        sq: &Part<'_, f64>,
    ) -> Status {
        let (ni, qi, oi, noi, n2i) = (e.ni, e.qi, e.oi, e.noi, e.n2i);
        let ri = blas_extent("r", r)?;
        if self.gamma {
            gpu.gemv(
                OP_T,
                n2i,
                ri,
                1.0,
                sq,
                n2i,
                self.dm,
                0.0,
                &mut part_mut(&mut *self.dv, p0, r),
            )?;
        }
        for &(f, at) in &self.both[..if self.two { 2 } else { 1 }] {
            gpu.gemm_strided_batched(
                OP_T,
                OP_N,
                oi,
                ni,
                ni,
                1.0,
                &f,
                ni,
                0,
                sq,
                ni,
                i64::from(n2i),
                0.0,
                &mut part_mut(&mut self.half, 0, r * e.no),
                oi,
                i64::from(noi),
                ri,
            )?;
            let hb = part(&self.half, 0, r * e.no);
            gpu.geam(
                OP_T,
                OP_T,
                ri,
                noi,
                1.0,
                &hb,
                noi,
                0.0,
                &hb,
                noi,
                &mut part_mut(&mut *self.cf, at + p0, e.q * e.no - p0),
                qi,
            )?;
        }
        Ok(())
    }
}

/// Every GPU's pass over its share of B's rows: its rows of c, and with
/// `fitted.gamma` of d, the rest zero.
fn pass_over_rows(
    gpus: &mut [&mut GpuResources],
    state: &mut [GpuState],
    pass: &Pass<'_>,
    factors: &BlockFactors<'_>,
    e: &Extents,
    fitted: &mut Fitted<'_>,
) -> Status {
    let l = pass.l;
    let (i, gamma, left) = (fitted.i, fitted.gamma, factors.left);
    let (q, no, nc, two) = (e.q, e.no, e.nc, e.two);
    let rf = factors.right.unwrap_or(left);
    let mut theirs: Vec<[DeviceTenant<f64>; 3]> = (state.iter_mut().skip(1))
        .map(|st| {
            let mut tenant = |at: usize, len: usize| st.buf.tenant(&l.r.span::<f64>(at, len));
            [
                tenant(l.dm[i], e.n2),
                tenant(l.dv[i], q),
                tenant(l.cf[i], q * nc),
            ]
        })
        .collect();
    let ins = std::iter::once([&mut *fitted.dm, &mut *fitted.dv, &mut *fitted.cf])
        .chain(theirs.iter_mut().map(|[a, b, c]| [a, b, c]));
    let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
        .zip(pass.shares)
        .zip(ins)
        .collect();
    fan_out(work, |(((gpu, st), share), [dm, dv, cf])| {
        let buf = &mut st.buf;
        let mut tenant = |at: usize, len: usize| buf.tenant(&l.r.span::<f64>(at, len));
        let (half, cc) = (tenant(l.half, pass.rows * no), tenant(l.cc, nc));
        // Each factor whose pairs are fitted, and where its pairs lie
        // in c: R's at the head, L's past them.
        let (r_f, l_f) = if gpu.gpu() == GPU0 {
            (rf, left)
        } else {
            (part(&cc, 0, no), part(&cc, if two { no } else { 0 }, no))
        };
        if gamma {
            gpu.stream().zero(dv)?;
        }
        gpu.stream().zero(cf)?;
        let mut on = OnGpu {
            dm,
            dv,
            cf,
            half,
            gamma,
            both: [(r_f, 0), (l_f, q * no)],
            two,
        };
        pass.over_rows(share, gpu, st, |gpu, p0, r, sq| {
            on.batch(gpu, e, p0, r, &sq)
        })
    })?;
    drop(theirs);
    Ok(())
}

/// Every GPU's rows of c, and with `fitted.gamma` of d, summed onto gpu0
/// on the host in GPU order, c a run of whole columns at a time.
fn sum_pieces(
    gpus: &[&mut GpuResources],
    state: &mut [GpuState],
    pass: &Pass<'_>,
    e: &Extents,
    fitted: &mut Fitted<'_>,
) -> Status {
    let (l, i) = (pass.l, fitted.i);
    let (q, nc) = (e.q, e.nc);
    if fitted.gamma {
        sum_onto_gpu0(gpus, state, (&l.r, &l.p, l.h_x), (l.dv[i], 0, q), fitted.dv)?;
    }
    let step = crossing(pass.d, pass.per_run, nc / e.n, 1) / q;
    for c0 in (0..nc).step_by(step) {
        let len = q * step.min(nc - c0);
        sum_onto_gpu0(
            gpus,
            state,
            (&l.r, &l.p, l.h_x),
            (l.cf[i], q * c0, len),
            fitted.cf,
        )?;
    }
    Ok(())
}

/// On gpu0 `c = L⁻ᵀ c`, and first with `fitted.gamma` `d = L⁻ᵀ γ`, by
/// the metric's factor `l_fac`.
fn solve_fit(
    gpu: &GpuResources,
    l_fac: &DeviceBuf<f64>,
    e: &Extents,
    fitted: &mut Fitted<'_>,
) -> Status {
    let (side, lower, non_unit) = (LEFT, LOWER, NON_UNIT);
    let qi = e.qi;
    if fitted.gamma {
        fb_recipes::trsm(
            gpu, side, lower, OP_T, non_unit, qi, 1, 1.0, l_fac, qi, fitted.dv, qi,
        )?;
    }
    fb_recipes::trsm(
        gpu,
        side,
        lower,
        OP_T,
        non_unit,
        qi,
        blas_extent("nc", e.nc)?,
        1.0,
        l_fac,
        qi,
        fitted.cf,
        qi,
    )
}
