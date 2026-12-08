//! One GPU's part of B's build: its records, its screen, its factor and
//! its pair batches through the build's ring.
//!
//! `gpu_build` reads as those steps: `Records::form` the aux records on
//! the first stream, then the shell table, each class's records and the
//! screen there (`crate::records`); the metric's factor on the GPU's stream; `ring` the batches,
//! each round its buffer in `EriManager::build`'s four moves (`launch` the
//! cells and kernels, `fit` the fit, then the download, landed when the
//! buffer comes round); then the gather weights, the factor's flag and
//! its pivots. `gpu_load` is a load's part, the factor, the weights, the
//! flag and the pivots alone, through the same functions.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{
    DeviceBuf, DeviceScratch, DeviceTenant, Lease, PinnedBuf, PinnedScratch, PinnedTenant, Span,
};
use fb_core_gpu::device::{
    DeviceSlice, ForkStream, GpuResources, Pending, Stream, part, part_mut, wwr_blas_diag_type,
    wwr_blas_fill_mode, wwr_blas_operation, wwr_blas_side_mode,
};
use fb_core_gpu::flow::GpuStreams;
use fb_integrals_sys::{FB_THREE_CENTER_PACKED_CELL_TARGET, three_center_spherical_class};

use super::layout::{
    Batch, Regions, build_slot, jk_layout, ring_layout, scratch_layout, stack_rank, staging_layout,
};
use super::manager::{GpuState, sized};
use super::pass::pair_columns;
use super::rotation::rotate;
use super::split::Split;
use super::{CELL_FIELDS, EriDims};

/// The sub-cells one `ssperi3` launch is cut toward, the launcher's.
const TARGET: usize = FB_THREE_CENTER_PACKED_CELL_TARGET as usize;
use crate::records::{BraRecords, RecordsLayout};

/// What a GPU's batches read once the records are formed: the aux
/// records and their shells, each class's pair prefixes and records, and
/// the shell pairs the screen keeps.
struct Records<'a> {
    d: &'a EriDims,
    /// The aux records on the device, and each aux shell's record range,
    /// first function, and the shells of each momentum.
    aux: DeviceScratch<'a, f64>,
    aux_rec: Vec<i32>,
    aux_sph: Vec<i32>,
    aux_of_l: Vec<Vec<usize>>,
    /// The bra records: each class's pair prefixes and records, the
    /// cells' fields, and the shell pairs the screen keeps.
    bra: BraRecords<'a>,
}

/// One GPU's part of the build: its records, its screen, its factor, its
/// pair batches through the ring into its columns of B, and of B's fp32
/// copy when `rows` has its rows, the rows `placed` of each (the GPU's
/// resident rows) placed among them on the device and the rest on the
/// host, and the gather weights a J/K pass reads. Returns the shell pairs the
/// screen dropped, of all of them, and their bound
/// (`BraRecords::dropped_bound`), and the factor's pivots
/// ([`weights_and_flag`]).
#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "a step's inner task, spelled out"
)]
pub(crate) fn gpu_build(
    d: &EriDims,
    (basis, aux): (&BasisSet, &BasisSet),
    threshold: f64,
    metric: &DeviceBuf<f64>,
    gpu: &mut GpuResources,
    streams: &GpuStreams,
    st: &mut GpuState,
    l: &mut DeviceBuf<f64>,
    scratch: &Lease<'_>,
    (width, depth): (usize, usize),
    mine: &[Batch],
    rows: (
        Vec<&mut [f64]>,
        Option<Vec<&mut [f32]>>,
        usize,
        Range<usize>,
    ),
) -> Result<((usize, f64), (f64, f64))> {
    let g = streams.gpu();
    let mut sl = scratch_layout(d);
    // The build's staging, after the rest of the scratch, as
    // `EriManager::new` declared it.
    let staging = staging_layout(&mut sl, d, (width, depth), rows.1.is_some());
    let streams = &streams.streams()[..depth];
    let s0 = streams[0].stream();
    fork_streams(gpu, st, depth);

    // The records the batches read, and the screen's verdict on each
    // shell pair, formed on the first stream.
    let records = Records::form(
        d,
        (basis, aux),
        threshold,
        s0,
        scratch,
        g,
        ((sl.aux, sl.h_aux), sl.records),
    )?;
    let dropped = (
        records.bra.kept.iter().filter(|&&k| !k).count(),
        records.bra.dropped_bound,
    );
    for s in &streams[1..] {
        // A ring buffer's stream reads the records the first one formed.
        s.fork_from(s0)?;
    }

    // The metric's factor, on the GPU's stream before the loop: it
    // overlaps the first batch's kernels.
    let factored = factor(d, metric, gpu, l, scratch, g, (sl.tile, sl.flag, sl.pivots))?;

    // The pair batches, through the ring.
    let staging = staging
        .into_iter()
        .map(|(wide, cast)| {
            let cast = cast.map(|(dev, pin)| (scratch.device(g, dev), scratch.pinned(g, pin)));
            (scratch.device(g, wide), cast)
        })
        .collect();
    ring(
        &records,
        (gpu, l),
        streams,
        st,
        (width, staging),
        mine,
        rows,
    )?;
    let host = (sl.h_weights, sl.h_flag, sl.h_pivots);
    let pivots = weights_and_flag(
        d,
        basis,
        gpu,
        st,
        scratch,
        (g, depth),
        host,
        (&factored.1, &factored.2),
    )?;
    Ok((dropped, pivots))
}

/// One GPU's part of B's load (`EriManager::load`): what the build does
/// beside B, with no records, screen or batch. Its manager streams, made
/// on its first build or load; the metric's factor into `l`; the gather
/// weights a J/K pass reads; the factor's flag; its pivots
/// ([`weights_and_flag`]), returned.
#[allow(
    clippy::too_many_arguments,
    reason = "a step's inner task, spelled out"
)]
pub(crate) fn gpu_load(
    d: &EriDims,
    basis: &BasisSet,
    metric: &DeviceBuf<f64>,
    gpu: &mut GpuResources,
    streams: &GpuStreams,
    st: &mut GpuState,
    l: &mut DeviceBuf<f64>,
    scratch: &Lease<'_>,
    depth: usize,
) -> Result<(f64, f64)> {
    let (g, sl) = (streams.gpu(), scratch_layout(d));
    fork_streams(gpu, st, depth);
    let factored = factor(d, metric, gpu, l, scratch, g, (sl.tile, sl.flag, sl.pivots))?;
    let host = (sl.h_weights, sl.h_flag, sl.h_pivots);
    weights_and_flag(
        d,
        basis,
        gpu,
        st,
        scratch,
        (g, depth),
        host,
        (&factored.1, &factored.2),
    )
}

/// The manager's own streams on the GPU, `depth` of them, made on its
/// first build or load.
fn fork_streams(gpu: &GpuResources, st: &mut GpuState, depth: usize) {
    if st.ring.is_empty() {
        let physical = gpu.physical();
        st.ring = (0..depth).map(|_| ForkStream::new(physical)).collect();
    }
}

/// The metric's factor, `L L^T = metric`, into `l` on the GPU's stream,
/// in the step's scratch, `(tile, flag, pivots)` its spans, then L's
/// diagonal gathered into the pivots' span: a geam of the 1 × `n_aux`
/// matrix at leading dimension `n_aux + 1` that starts at `L[0][0]`,
/// which is L's diagonal. Returns the three, the flag and the diagonal
/// for [`weights_and_flag`] to read.
#[allow(clippy::type_complexity, reason = "the factor's three scratch tenants")]
fn factor<'l>(
    d: &EriDims,
    metric: &DeviceBuf<f64>,
    gpu: &mut GpuResources,
    l: &mut DeviceBuf<f64>,
    scratch: &'l Lease<'_>,
    g: usize,
    (tile, flag, pivots): (Span<f64>, Span<i32>, Span<f64>),
) -> Result<(
    DeviceScratch<'l, f64>,
    DeviceScratch<'l, i32>,
    DeviceScratch<'l, f64>,
)> {
    let mut tile = scratch.device(g, tile);
    let mut flag = scratch.device(g, flag);
    let mut pivots = scratch.device(g, pivots);
    gpu.stream().copy_device(l, metric)?;
    fb_recipes::cholesky(gpu, d.n_aux, l, &mut tile, &mut flag)?;
    // n_aux² fits an i32 (the factor's contract), so n_aux + 1 does.
    let (q, ld) = (d.n_aux as i32, d.n_aux as i32 + 1);
    let op_n = wwr_blas_operation::WWR_BLAS_OP_N;
    gpu.geam(op_n, op_n, 1, q, 1.0, l, ld, 0.0, l, ld, &mut pivots, 1)?;
    Ok((tile, flag, pivots))
}

/// The gather weights a J/K pass reads, written once into the ERI
/// buffer, then the factor's flag and diagonal, `(flag, pivots)`, read on
/// the host after the GPU's last enqueue, each through its pinned span of
/// `(h_weights, h_flag, h_pivots)`: a metric that is not positive
/// definite is `Numerical`, naming the GPU `g` and the leading minor.
/// Returns the least and the greatest pivot `L_ii²`
/// ([`EriManager::metric_pivots`](super::EriManager::metric_pivots)).
#[allow(
    clippy::too_many_arguments,
    reason = "a step's inner task, spelled out"
)]
fn weights_and_flag(
    d: &EriDims,
    basis: &BasisSet,
    gpu: &mut GpuResources,
    st: &mut GpuState,
    scratch: &Lease<'_>,
    (g, depth): (usize, usize),
    (h_weights, h_flag, h_pivots): (Span<f64>, Span<i32>, Span<f64>),
    (flag, pivots): (&DeviceScratch<'_, i32>, &DeviceScratch<'_, f64>),
) -> Result<(f64, f64)> {
    // The gather weights a J/K pass reads, written once: 1 on a diagonal
    // pair's column, 2 on any other.
    // The weights are the pass layout's first region, at any density
    // count and width.
    let jk = jk_layout(d, &sized(d, 1), 1, depth, false);
    let mut h_weights = scratch.pinned(g, h_weights);
    pair_columns(d, basis, |col, _, _, w| h_weights[col] = w);
    let mut weights = st.buf.tenant(&jk.r.span::<f64>(jk.weights, d.n_col));
    drop(gpu.stream().upload(&mut weights, h_weights)?);

    // The factorization's flag and its diagonal, read on the host after
    // the GPU's last enqueue under one wait: the solver-flag site
    // (docs/gpu_layer.md, "The runtime").
    let (h_flag, h_pivots) = (scratch.pinned(g, h_flag), scratch.pinned(g, h_pivots));
    let s = gpu.stream();
    let both = s
        .download(h_flag, flag)?
        .join(s.download(h_pivots, pivots)?)?;
    #[allow(
        clippy::disallowed_methods,
        reason = "a step reading a solver's flag after its last enqueue (docs/gpu_layer.md, \"The runtime\")"
    )]
    let (h_flag, h_pivots) = both.sync()?;
    if h_flag[0] != 0 {
        return Err(Error::numerical(format!(
            "eri: on gpu {g} the metric's leading minor {} is not positive",
            h_flag[0]
        )));
    }
    Ok(h_pivots.iter().fold((f64::INFINITY, 0.0), |(lo, hi), l| {
        let p = l * l;
        (lo.min(p), hi.max(p))
    }))
}

/// The aux records, `aux_dev`'s host end: each primitive's centre,
/// exponent and weight, uploaded on `s0`. Returns the device end, and
/// each aux shell's record range and first function, and the shells of
/// each momentum: O(aux shells) of setup-sized host scratch.
#[allow(
    clippy::type_complexity,
    reason = "the four fields of `Records` it fills"
)]
pub(super) fn upload_aux<'a>(
    d: &EriDims,
    aux: &BasisSet,
    s0: &Stream,
    (mut aux_dev, mut h_aux): (DeviceScratch<'a, f64>, PinnedScratch<'_, f64>),
) -> Result<(DeviceScratch<'a, f64>, Vec<i32>, Vec<i32>, Vec<Vec<usize>>)> {
    let n_aux_rec = d.n_aux_prim;
    let mut aux_rec = Vec::new();
    let mut aux_sph = Vec::new();
    let mut aux_of_l: Vec<Vec<usize>> = d.aux_shells_of_l.iter().map(|_| Vec::new()).collect();
    let mut r = 0;
    aux_rec.push(0i32);
    for (s, shell) in aux.shells().iter().enumerate() {
        let c = shell.center();
        for p in shell.primitives() {
            let weight = p.coefficient * (std::f64::consts::PI / p.exponent).powf(1.5);
            for (f, v) in [c.x, c.y, c.z, p.exponent, weight].into_iter().enumerate() {
                h_aux[f * n_aux_rec + r] = v;
            }
            r += 1;
        }
        aux_rec.push(r as i32);
        aux_sph.push(aux.ao_offset_sphe(s as u32) as i32);
        aux_of_l[shell.angular_momentum().unsigned_abs() as usize].push(s);
    }
    drop(s0.upload(&mut aux_dev, h_aux)?);
    Ok((aux_dev, aux_rec, aux_sph, aux_of_l))
}

impl<'a> Records<'a> {
    /// The aux records, built in pinned scratch and uploaded on `s0`;
    /// then the bra records and their screen, `BraRecords::form`.
    fn form(
        d: &'a EriDims,
        (basis, aux): (&BasisSet, &BasisSet),
        threshold: f64,
        s0: &Stream,
        scratch: &'a Lease<'_>,
        g: usize,
        ((aux_span, h_aux_span), sl): ((Span<f64>, Span<f64>), RecordsLayout),
    ) -> Result<Records<'a>> {
        let (aux_dev, h_aux) = (scratch.device(g, aux_span), scratch.pinned(g, h_aux_span));
        let (aux_dev, aux_rec, aux_sph, aux_of_l) = upload_aux(d, aux, s0, (aux_dev, h_aux))?;
        let bra = BraRecords::form(
            basis,
            (d.n_shell, d.n_prim),
            &d.classes,
            threshold,
            s0,
            scratch,
            g,
            sl,
        )?;
        Ok(Records {
            d,
            aux: aux_dev,
            aux_rec,
            aux_sph,
            aux_of_l,
            bra,
        })
    }
}

/// A ring buffer's staging in the build's scratch (`staging_layout`): the
/// fitted batch's streamed rows transposed, and with the fp32 copy their
/// cast and its host end.
type Staging<'l> = (
    DeviceScratch<'l, f64>,
    Option<(DeviceScratch<'l, f32>, PinnedScratch<'l, f32>)>,
);

/// The pair batches `mine` through the ring, a buffer per stream of
/// `streams`, into `rows` (each row's slice of this GPU's columns,
/// from column `first_col`): per batch its cells and kernels
/// ([`launch`]), its fit and its placing ([`fit`]), the rows `placed`
/// into their columns of the GPU's resident rows and the rest into the
/// ring buffer's `staging`, transposed, then the staging's download,
/// landed in B's rows a contiguous run per row when its buffer comes
/// round again or after the last batch. With the fp32 copy (`rows32` and
/// each staging's cast), the streamed rows' cast is downloaded behind
/// them and landed in the copy's rows, and the resident rows are cast
/// once, after the last batch.
#[allow(
    clippy::type_complexity,
    reason = "the fp32 copy's rows, spelled out beside B's"
)]
fn ring<'l>(
    records: &Records<'_>,
    (gpu, l): (&mut GpuResources, &DeviceBuf<f64>),
    streams: &[ForkStream],
    st: &mut GpuState,
    (width, staging): (usize, Vec<Staging<'l>>),
    mine: &[Batch],
    (mut rows, mut rows32, first_col, placed): (
        Vec<&mut [f64]>,
        Option<Vec<&mut [f32]>>,
        usize,
        Range<usize>,
    ),
) -> Result<()> {
    let (d, depth) = (records.d, streams.len());
    let (q, n_col) = (d.n_aux, d.n_col);
    // The ring at this width, each launch's sub-cells in runs of as many as
    // the buffers the manager was given hold (`docs/gpu_layer.md`, "Deep
    // contractions").
    let room = (st.buf.len(), st.pinned.len());
    let ring = ring_layout(d, width, depth, build_slot(d, (width, depth), TARGET, room));
    // Each ring buffer's staging on the device, and the fp32 copy's host
    // end.
    let (mut staged, mut h_casts): (Vec<_>, Vec<_>) = staging
        .into_iter()
        .map(|(wide, cast)| match cast {
            Some((dev, h)) => ((wide, Some(dev)), Some(h)),
            None => ((wide, None), None),
        })
        .unzip();
    let mut buffer_dev: Vec<_> = ring
        .buffers
        .iter()
        .map(|s| {
            let cells_len = ring.r.0[s.cells] / size_of::<i32>();
            let batch_len = ring.r.0[s.batch] / size_of::<f64>();
            (
                st.buf.tenant(&ring.r.span::<i32>(s.cells, cells_len)),
                st.buf.tenant(&ring.r.span::<f64>(s.batch, batch_len)),
            )
        })
        .collect();
    type Flight<'s, 'l> = (
        Batch,
        Option<Pending<'s, PinnedTenant<f64>, false>>,
        Option<Pending<'s, PinnedScratch<'l, f32>, false>>,
        Vec<Pending<'s, PinnedTenant<i32>>>,
    );
    type Home<'l> = (Option<PinnedTenant<f64>>, Option<PinnedScratch<'l, f32>>);
    let mut homes: Vec<Home<'l>> = ring
        .buffers
        .iter()
        .zip(h_casts.iter_mut())
        .map(|(s, h32)| {
            let len = ring.p.0[s.h_batch] / size_of::<f64>();
            (
                Some(st.pinned.tenant(&ring.p.span::<f64>(s.h_batch, len))),
                h32.take(),
            )
        })
        .collect();
    // The rows the host holds, and the fp32 copy's: those not placed,
    // before them and after.
    let streamed = q - placed.len();
    let (before, after) = (placed.start, placed.end);
    let land = |flight: Flight<'_, 'l>,
                home: &mut Home<'l>,
                rows: &mut [&mut [f64]],
                rows32: Option<&mut Vec<&mut [f32]>>|
     -> Result<()> {
        let (batch, down, down32, cells) = flight;
        // The host waits on the buffer's download and its cells' uploads,
        // joined, its stream alone; then on the fp32 copy's download,
        // enqueued after them on that stream. With every row resident
        // there is no download, and it waits on the cells alone.
        let mut cells = cells.into_iter();
        let fitted = match (down, cells.next()) {
            (Some(down), first) => {
                let (fitted, _) =
                    ring_wait!(down.join_all(first.into_iter().chain(cells).collect())?)?;
                Some(fitted)
            }
            (None, Some(first)) => {
                drop(ring_wait!(first.join_all(cells.collect())?)?);
                None
            }
            (None, None) => None,
        };
        let cols = batch.cols(d);
        let at = batch.first_col - first_col;
        // Each streamed row, row-major in the staging in B's order: one
        // contiguous run of the batch's columns into its place.
        if let Some(fitted) = fitted {
            let (head, tail) = rows.split_at_mut(after);
            let streamed = head[..before].iter_mut().chain(tail);
            for (row, from) in streamed.zip(fitted.chunks(cols)) {
                row[at..at + cols].copy_from_slice(from);
            }
            home.0 = Some(fitted);
        }
        if let Some(down32) = down32 {
            let fitted32 = ring_wait!(down32)?;
            if let Some(rows32) = rows32 {
                let (head, tail) = rows32.split_at_mut(after);
                let streamed = head[..before].iter_mut().chain(tail);
                for (row, from) in streamed.zip(fitted32.chunks(cols)) {
                    row[at..at + cols].copy_from_slice(from);
                }
            }
            home.1 = Some(fitted32);
        }
        Ok(())
    };
    // Largest kernel stack first: the batches by their class's
    // (la + lb, la), descending, and each batch's momenta from the highest,
    // so the first launch on each ring stream is the largest it makes, and
    // a smaller one after it on the same queue fits the stack that launch
    // took (`docs/memory.md`, "Caps and margins"). Each batch's columns are
    // its own, so the order moves no element of B.
    let mut order: Vec<&Batch> = mine.iter().collect();
    order.sort_by_key(|b| std::cmp::Reverse(stack_rank(&d.classes[b.class])));
    let resident = &mut st.resident;
    rotate(
        depth,
        order,
        &mut homes,
        |homes, s, batch| {
            let fork = &streams[s];
            let stream = fork.stream();
            let cols = batch.cols(d);
            let (cells, tensor) = &mut buffer_dev[s];
            let h_cells = (&ring.p, &ring.buffers[s].h_cells[..]);
            let (wide, narrow) = &mut staged[s];
            // A dependent's negative control alone (feature
            // `test-support`) drops the event before the fit and enqueues
            // the fit ahead of the batch's kernels: the fit's closing fork
            // holds them behind it on the ring buffer's stream, so it
            // reads the tensor before they write it, on every run.
            #[cfg(feature = "test-support")]
            let dropped = super::DROP_THE_FIT_EVENT.load(std::sync::atomic::Ordering::SeqCst);
            #[cfg(not(feature = "test-support"))]
            let dropped = false;
            // The resident rows span every column of B: the batch's place
            // among them is its own column.
            if dropped {
                let place = (&mut *resident, placed.clone(), batch.first_col, n_col);
                let staging = (&mut *wide, narrow.as_mut());
                fit(
                    (&mut *gpu, l),
                    fork,
                    tensor,
                    place,
                    staging,
                    (q, cols),
                    false,
                )?;
            }
            let uploads = launch(
                records,
                batch,
                stream,
                &mut st.pinned,
                h_cells,
                (cells, tensor),
            )?;
            if !dropped {
                let place = (&mut *resident, placed.clone(), batch.first_col, n_col);
                let staging = (&mut *wide, narrow.as_mut());
                fit(
                    (&mut *gpu, l),
                    fork,
                    tensor,
                    place,
                    staging,
                    (q, cols),
                    true,
                )?;
            }
            // The streamed rows' download, and the fp32 copy's behind it on
            // the same stream; none with every row resident.
            let len = streamed * cols;
            let (h_batch, h_cast) = &mut homes[s];
            let (down, down32) = if len > 0 {
                let h = h_batch
                    .take()
                    .expect("the ring buffer's pinned end is home");
                let down = stream.download(h, &part(wide, 0, len))?;
                let down32 = match (h_cast.take(), narrow.as_ref()) {
                    (Some(h), Some(narrow)) => Some(stream.download(h, &part(narrow, 0, len))?),
                    _ => None,
                };
                (Some(down), down32)
            } else {
                (None, None)
            };
            Ok((*batch, down, down32, uploads))
        },
        |homes, s, flight| land(flight, &mut homes[s], &mut rows, rows32.as_mut()),
    )?;
    drop((homes, buffer_dev, staged));
    // The fp32 copy's resident rows: one cast of B's on the GPU's stream
    // behind the last batch's placing, in launches of at most `u32::MAX`
    // elements. On several GPUs the rows' other columns are cast too, as
    // they lie, and the fill (`Slab::fill`) writes both precisions'
    // over them, after the build's last wait on the GPU's stream, on the
    // factor's flag.
    if rows32.is_some() && !placed.is_empty() {
        let len = placed.len() * n_col;
        let step = u32::MAX as usize;
        for at in (0..len).step_by(step) {
            let n = step.min(len - at);
            fb_recipes::cast(
                gpu,
                &part(&st.resident, at, n),
                &mut part_mut(&mut st.resident32, at, n),
            )?;
        }
    }
    Ok(())
}

/// One batch's cells and kernels, on its ring buffer's `stream`: the
/// batch zeroed, then the batch's pairs the screen keeps crossed with every
/// aux shell of one momentum, one launch per momentum from the highest,
/// each destination relative to the batch. A launch's cells are cut into
/// sub-cells at the kernel's target ([`Split`], `docs/gpu_layer.md`, "Deep
/// contractions") and made as kernel launches of as many as that
/// momentum's pinned region of `h_cells` (of `pinned`) and `cells` hold,
/// one after the other: each run written into an exact-length tenant of
/// the region once the run before it has gone up, uploaded into `cells`
/// and launched into `tensor`. The kernel adds into the zeroed batch, so a
/// cell's sub-cells, in any runs, sum to it. Returns each momentum's last
/// upload.
fn launch<'s>(
    records: &Records<'_>,
    batch: &Batch,
    stream: &'s Stream,
    pinned: &mut PinnedBuf<u8>,
    (regions, h_cells): (&Regions, &[usize]),
    (cells, tensor): (&mut DeviceTenant<i32>, &mut DeviceTenant<f64>),
) -> Result<Vec<Pending<'s, PinnedTenant<i32>>>> {
    let d = records.d;
    let q = d.n_aux;
    let class = &d.classes[batch.class];
    let ns = class.sph();
    let cols = batch.cols(d);
    let bra = &records.bra;
    let first = bra.first_pair[batch.class];
    let pairs = &bra.prefix[first + batch.class..first + batch.class + class.n_pair + 1];
    let diag = &bra.diagonal[first..first + class.n_pair];
    let (aux_rec, aux_sph) = (&records.aux_rec, &records.aux_sph);
    // The kernel adds, so the batch is zeroed first, on the buffer's
    // stream after its last download; a dropped pair has no cells, and its
    // block stays zero.
    stream.zero(&mut part_mut(tensor, 0, q * cols))?;
    let mine: Vec<usize> = (0..batch.n_pair)
        .filter(|&i| bra.kept[first + batch.first_pair + i])
        .collect();
    let device_room = DeviceSlice::len(cells) / CELL_FIELDS;
    let mut uploads = Vec::new();
    for (lp, shells_l) in records.aux_of_l.iter().enumerate().rev() {
        if mine.is_empty() || shells_l.is_empty() {
            continue;
        }
        let n_bra = |i: usize| {
            let p = batch.first_pair + i;
            (pairs[p + 1] - pairs[p]) as usize
        };
        let n_aux = |sh: usize| (aux_rec[sh + 1] - aux_rec[sh]) as usize;
        let work = mine.iter().map(|&i| n_bra(i)).sum::<usize>()
            * shells_l.iter().map(|&sh| n_aux(sh)).sum::<usize>();
        let split = Split::over(work, TARGET);
        let mut left: usize = (mine.iter())
            .map(|&i| {
                shells_l
                    .iter()
                    .map(|&sh| split.count(n_bra(i), n_aux(sh)))
                    .sum::<usize>()
            })
            .sum();
        // Every sub-cell's six fields, pair by pair, shell by shell.
        let mut sub = mine.iter().flat_map(|&i| {
            let p = batch.first_pair + i;
            shells_l.iter().flat_map(move |&sh| {
                let dst = (i * ns * q) as i32 + aux_sph[sh];
                (split.cut(pairs[p]..pairs[p + 1], aux_rec[sh]..aux_rec[sh + 1]))
                    .map(move |(b, a)| [b.start, b.end, a.start, a.end, dst, diag[p]])
            })
        });
        let slot = (regions.0[h_cells[lp]] / (size_of::<i32>() * CELL_FIELDS)).min(device_room);
        let mut flight: Option<Pending<'s, PinnedTenant<i32>>> = None;
        while left > 0 {
            let n_cell = left.min(slot);
            left -= n_cell;
            // The region is written once its last upload has run.
            if let Some(up) = flight.take() {
                drop(ring_wait!(up)?);
            }
            let span = regions.span::<i32>(h_cells[lp], CELL_FIELDS * n_cell);
            let mut h = pinned.tenant(&span);
            for (k, fields) in sub.by_ref().take(n_cell).enumerate() {
                for (f, v) in fields.into_iter().enumerate() {
                    h[f * n_cell + k] = v;
                }
            }
            flight = Some(three_center_spherical_class(
                stream,
                (class.la, class.lb, lp as i32),
                class.n_rec,
                &bra.rec_f[batch.class],
                d.n_aux_prim,
                &records.aux,
                n_cell,
                h,
                cells,
                (cols, q),
                tensor,
            )?);
        }
        uploads.extend(flight);
    }
    Ok(uploads)
}

/// One batch's fit, in place, on the GPU's stream: B ← L⁻¹ B over its
/// `cols` columns of `tensor`, `q` rows each, the tree's own blocked solve,
/// after its ring buffer's `fork` is joined into the GPU's stream behind
/// its kernels when `join`, as it is but under a dependent's negative
/// control (`DROP_THE_FIT_EVENT`). Then its placing, behind the fit: its
/// rows `placed` transposed into `resident`, the GPU's resident rows, row-major at
/// `n_col` a row, at the batch's column `at`; the rest, those before and
/// those after, transposed into `wide`, its ring buffer's staging,
/// row-major at `cols` a row in B's order, and cast into `narrow`, the
/// fp32 copy's staging, when given. Then the ring
/// buffer is forked from the GPU's stream behind them, so its download
/// comes after.
#[allow(
    clippy::type_complexity,
    reason = "the resident rows' place and the staging, spelled out"
)]
fn fit(
    (gpu, l): (&mut GpuResources, &DeviceBuf<f64>),
    fork: &ForkStream,
    tensor: &mut DeviceTenant<f64>,
    (resident, placed, at, n_col): (&mut DeviceBuf<f64>, Range<usize>, usize, usize),
    (wide, narrow): (
        &mut DeviceScratch<'_, f64>,
        Option<&mut DeviceScratch<'_, f32>>,
    ),
    (q, cols): (usize, usize),
    join: bool,
) -> Result<()> {
    if join {
        fork.record_join()?;
        fork.join_into(gpu.stream())?;
    }
    let mut fitted = part_mut(tensor, 0, q * cols);
    fb_recipes::trsm(
        gpu,
        wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT,
        wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER,
        wwr_blas_operation::WWR_BLAS_OP_N,
        wwr_blas_diag_type::WWR_BLAS_DIAG_NON_UNIT,
        q as i32,
        cols as i32,
        1.0,
        l,
        q as i32,
        &mut fitted,
        q as i32,
    )?;
    // The placing: rows `placed` of the fitted batch, aux fastest, into
    // the resident rows, then the rows before them and those after into
    // the staging, each a transposing geam (`B` is `A` at weight 0).
    let op_t = wwr_blas_operation::WWR_BLAS_OP_T;
    if !placed.is_empty() {
        let a = part(tensor, placed.start, q * cols - placed.start);
        let mut c = part_mut(resident, at, n_col * (placed.len() - 1) + cols);
        let (m, n, ld) = (cols as i32, placed.len() as i32, q as i32);
        gpu.geam(
            op_t,
            op_t,
            m,
            n,
            1.0,
            &a,
            ld,
            0.0,
            &a,
            ld,
            &mut c,
            n_col as i32,
        )?;
    }
    for (first, end, to) in [(0, placed.start, 0), (placed.end, q, placed.start)] {
        if first == end {
            continue;
        }
        let a = part(tensor, first, q * cols - first);
        let mut c = part_mut(wide, to * cols, (end - first) * cols);
        let (m, n, ld) = (cols as i32, (end - first) as i32, q as i32);
        gpu.geam(op_t, op_t, m, n, 1.0, &a, ld, 0.0, &a, ld, &mut c, m)?;
    }
    let streamed = q - placed.len();
    if streamed > 0 {
        // The fp32 copy's streamed rows: their cast, one correctly
        // rounded conversion an element.
        if let Some(narrow) = narrow {
            fb_recipes::cast(
                gpu,
                &part(wide, 0, streamed * cols),
                &mut part_mut(narrow, 0, streamed * cols),
            )?;
        }
    }
    // The download, on the ring buffer's stream, after the placing.
    fork.fork_from(gpu.stream())?;
    Ok(())
}
