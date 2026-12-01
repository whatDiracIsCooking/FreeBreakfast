//! One GPU's part of B's build: its records, its screen, its factor and
//! its pair batches through the build's ring.
//!
//! `gpu_build` reads as those steps: `Records::form` the aux records on
//! the first stream, then the shell table, each class's records and the
//! screen there (`crate::records`); the metric's factor on the GPU's stream; `ring` the batches,
//! each round its buffer in `EriManager::build`'s four moves (`launch` the
//! cells and kernels, `fit` the fit, then the download, landed when the
//! buffer comes round); then the gather weights and the factor's flag.

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{
    DeviceBuf, DeviceScratch, DeviceTenant, Lease, PinnedBuf, PinnedScratch, PinnedTenant, Span,
};
use fb_core_gpu::device::{
    ForkStream, GpuResources, Pending, Stream, part, part_mut, wwr_blas_diag_type,
    wwr_blas_fill_mode, wwr_blas_operation, wwr_blas_side_mode,
};
use fb_core_gpu::flow::GpuStreams;
use fb_integrals_sys::three_center_spherical_class;

use super::layout::{
    Batch, Regions, cast_layout, jk_layout, ring_layout, scratch_layout, stack_rank,
};
use super::manager::{GpuState, sized};
use super::pass::pair_columns;
use super::rotation::rotate;
use super::{CELL_FIELDS, EriDims};
use crate::records::{BraRecords, RecordsLayout};

/// Scatter a fitted batch, `n_aux × cols` aux fastest, into `rows` (each
/// row's slice of this GPU's columns, from column `first`) at the batch's
/// columns: the transpose, in 64 × 64 tiles so both ends stay in cache.
/// B's, and its fp32 copy's.
fn scatter<T: Copy>(rows: &mut [&mut [T]], first: usize, cols: usize, fitted: &[T]) {
    const TILE: usize = 64;
    let q = rows.len();
    for c0 in (0..cols).step_by(TILE) {
        let c1 = (c0 + TILE).min(cols);
        for q0 in (0..q).step_by(TILE) {
            for (qi, row) in rows
                .iter_mut()
                .enumerate()
                .take((q0 + TILE).min(q))
                .skip(q0)
            {
                for c in c0..c1 {
                    row[first + c] = fitted[qi + q * c];
                }
            }
        }
    }
}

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
/// copy when `rows` has its rows, and the gather weights a J/K pass reads. Returns the shell pairs the screen dropped,
/// of all of them.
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
    rows: (Vec<&mut [f64]>, Option<Vec<&mut [f32]>>, usize),
) -> Result<usize> {
    let g = streams.gpu();
    let mut sl = scratch_layout(d);
    // The fp32 copy's staging, after the rest of the scratch, as
    // `EriManager::new` declared it.
    let cast = (rows.1.is_some()).then(|| cast_layout(&mut sl, d, width, depth));
    let streams = &streams.streams()[..depth];
    let s0 = streams[0].stream();
    if st.ring.is_empty() {
        let physical = gpu.physical();
        st.ring = (0..depth).map(|_| ForkStream::new(physical)).collect();
    }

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
    let dropped = records.bra.kept.iter().filter(|&&k| !k).count();
    for s in &streams[1..] {
        // A ring buffer's stream reads the records the first one formed.
        s.fork_from(s0)?;
    }

    // The metric's factor, on the GPU's stream before the loop: it
    // overlaps the first batch's kernels.
    let mut tile = scratch.device(g, sl.tile);
    let mut flag = scratch.device(g, sl.flag);
    gpu.stream().copy_device(l, metric)?;
    gpu.cholesky(d.n_aux, l, &mut tile, &mut flag)?;

    // The pair batches, through the ring.
    let cast = cast.map(|spans| {
        spans
            .into_iter()
            .map(|(dev, pin)| (scratch.device(g, dev), scratch.pinned(g, pin)))
            .collect()
    });
    ring(&records, (gpu, l), streams, st, (width, cast), mine, rows)?;

    // The gather weights a J/K pass reads, written once: 1 on a diagonal
    // pair's column, 2 on any other.
    // The weights are the pass layout's first region, at any density
    // count and width.
    let jk = jk_layout(d, &sized(d, 1), 1, depth, false);
    let mut h_weights = scratch.pinned(g, sl.h_weights);
    pair_columns(d, basis, |col, _, _, w| h_weights[col] = w);
    let mut weights = st.buf.tenant(&jk.r.span::<f64>(jk.weights, d.n_col));
    drop(gpu.stream().upload(&mut weights, h_weights)?);

    // The factorization's flag, read on the host after the GPU's last
    // enqueue: the solver-flag site (docs/gpu_layer.md, "The
    // runtime").
    let h_flag = scratch.pinned(g, sl.h_flag);
    #[allow(
        clippy::disallowed_methods,
        reason = "a step reading a solver's flag after its last enqueue (docs/gpu_layer.md, \"The runtime\")"
    )]
    let h_flag = gpu.stream().download(h_flag, &flag)?.sync()?;
    if h_flag[0] != 0 {
        return Err(Error::numerical(format!(
            "eri: on gpu {g} the metric's leading minor {} is not positive",
            h_flag[0]
        )));
    }
    Ok(dropped)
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

/// The pair batches `mine` through the ring, a buffer per stream of
/// `streams`, into `rows` (each row's slice of this GPU's columns,
/// from column `first_col`): per batch its cells and kernels
/// ([`launch`]), its fit ([`fit`]) and its download, landed in B when its
/// buffer comes round again or after the last batch. With `cast`, each
/// ring buffer's fp32 staging, the fit is cast to `f32` behind it and
/// downloaded too, and landed in the fp32 copy's rows, `rows`' second.
#[allow(
    clippy::type_complexity,
    reason = "the fp32 copy's staging and rows, spelled out beside B's"
)]
fn ring<'l>(
    records: &Records<'_>,
    (gpu, l): (&mut GpuResources, &DeviceBuf<f64>),
    streams: &[ForkStream],
    st: &mut GpuState,
    (width, cast): (
        usize,
        Option<Vec<(DeviceScratch<'l, f32>, PinnedScratch<'l, f32>)>>,
    ),
    mine: &[Batch],
    (mut rows, mut rows32, first_col): (Vec<&mut [f64]>, Option<Vec<&mut [f32]>>, usize),
) -> Result<()> {
    let (d, depth) = (records.d, streams.len());
    let q = d.n_aux;
    let ring = ring_layout(d, width, depth);
    // Each ring buffer's fp32 staging, its device end and its host end.
    let (mut cast_dev, mut h_casts): (Vec<_>, Vec<_>) = match cast {
        Some(c) => c.into_iter().map(|(dv, h)| (Some(dv), Some(h))).unzip(),
        None => (0..depth).map(|_| (None, None)).unzip(),
    };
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
        Pending<'s, PinnedTenant<f64>, false>,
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
    let land = |flight: Flight<'_, 'l>,
                rows: &mut [&mut [f64]],
                rows32: Option<&mut Vec<&mut [f32]>>|
     -> Result<Home<'l>> {
        let (batch, down, down32, cells) = flight;
        // The host waits on the buffer's download and its cells' uploads,
        // joined, its stream alone; then on the fp32 copy's download,
        // enqueued after them on that stream.
        let (fitted, cells) = ring_wait!(down.join_all(cells)?)?;
        drop(cells);
        let cols = batch.cols(d);
        let at = batch.first_col - first_col;
        scatter(rows, at, cols, &fitted[..q * cols]);
        let fitted32 = match down32 {
            Some(down32) => Some(ring_wait!(down32)?),
            None => None,
        };
        if let (Some(rows32), Some(f)) = (rows32, fitted32.as_ref()) {
            scatter(rows32, at, cols, &f[..q * cols]);
        }
        Ok((Some(fitted), fitted32))
    };
    // Largest kernel stack first: the batches by their class's
    // (la + lb, la), descending, and each batch's momenta from the highest,
    // so the first launch on each ring stream is the largest it makes, and
    // a smaller one after it on the same queue fits the stack that launch
    // took (`docs/memory.md`, "Caps and margins"). Each batch's columns are
    // its own, so the order moves no element of B.
    let mut order: Vec<&Batch> = mine.iter().collect();
    order.sort_by_key(|b| std::cmp::Reverse(stack_rank(&d.classes[b.class])));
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
            let uploads = launch(
                records,
                batch,
                stream,
                &mut st.pinned,
                h_cells,
                (cells, tensor),
            )?;
            let narrow = cast_dev[s].as_mut();
            fit((&mut *gpu, l), fork, (tensor, narrow), (q, cols))?;
            let (h_batch, h_cast) = &mut homes[s];
            let h_batch = h_batch
                .take()
                .expect("the ring buffer's pinned end is home");
            let down = stream.download(h_batch, &part(tensor, 0, q * cols))?;
            // The fp32 copy's, behind B's on the same stream.
            let down32 = match (h_cast.take(), cast_dev[s].as_ref()) {
                (Some(h), Some(narrow)) => Some(stream.download(h, &part(narrow, 0, q * cols))?),
                _ => None,
            };
            Ok((*batch, down, down32, uploads))
        },
        |homes, s, flight| {
            homes[s] = land(flight, &mut rows, rows32.as_mut())?;
            Ok(())
        },
    )?;
    drop((homes, buffer_dev, cast_dev));
    Ok(())
}

/// One batch's cells and kernels, on its ring buffer's `stream`: the
/// batch's pairs the screen keeps crossed with every aux shell of one
/// momentum, each destination relative to the batch, written into an
/// exact-length tenant of that momentum's pinned region (`h_cells`, of
/// `pinned`), then uploaded into `cells` and launched into `tensor`, one
/// launch per momentum from the highest. Returns the cells' uploads.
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
    // A dropped pair has no cells, so its block is not written: the batch
    // is zeroed first, on the buffer's stream after its last download.
    let mine: Vec<usize> = (0..batch.n_pair)
        .filter(|&i| bra.kept[first + batch.first_pair + i])
        .collect();
    if mine.len() < batch.n_pair {
        stream.zero(&mut part_mut(tensor, 0, q * cols))?;
    }
    let mut uploads = Vec::new();
    for (lp, shells_l) in records.aux_of_l.iter().enumerate().rev() {
        let n_cell = mine.len() * shells_l.len();
        if n_cell == 0 {
            continue;
        }
        let span = regions.span::<i32>(h_cells[lp], CELL_FIELDS * n_cell);
        let mut h = pinned.tenant(&span);
        let mut k = 0;
        for &i in &mine {
            let p = batch.first_pair + i;
            for &sh in shells_l {
                let fields = [
                    pairs[p],
                    pairs[p + 1],
                    records.aux_rec[sh],
                    records.aux_rec[sh + 1],
                    (i * ns * q) as i32 + records.aux_sph[sh],
                    diag[p],
                ];
                for (f, v) in fields.into_iter().enumerate() {
                    h[f * n_cell + k] = v;
                }
                k += 1;
            }
        }
        uploads.push(three_center_spherical_class(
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
    Ok(uploads)
}

/// One batch's fit, in place, on the GPU's stream: B ← L⁻¹ B over its
/// `cols` columns of `tensor`, `q` rows each, the tree's own blocked solve,
/// then its cast into `narrow`, the fp32 copy's staging, when given,
/// after its ring buffer's `fork` is joined into the GPU's stream behind
/// its kernels; then the ring buffer is forked from the GPU's stream behind the
/// fit, so its download comes after it.
fn fit(
    (gpu, l): (&mut GpuResources, &DeviceBuf<f64>),
    fork: &ForkStream,
    (tensor, narrow): (&mut DeviceTenant<f64>, Option<&mut DeviceScratch<'_, f32>>),
    (q, cols): (usize, usize),
) -> Result<()> {
    fork.record_join()?;
    // A dependent's negative control alone removes the wait (feature
    // `test-support`).
    #[cfg(feature = "test-support")]
    let keep = !super::DROP_THE_FIT_EVENT.load(std::sync::atomic::Ordering::SeqCst);
    #[cfg(not(feature = "test-support"))]
    let keep = true;
    if keep {
        fork.join_into(gpu.stream())?;
    }
    let mut fitted = part_mut(tensor, 0, q * cols);
    gpu.trsm(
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
    // The fp32 copy: the fitted batch cast to `f32` on the GPU's stream
    // behind the fit, one correctly rounded conversion an element.
    if let Some(narrow) = narrow {
        gpu.cast(
            &part(tensor, 0, q * cols),
            &mut part_mut(narrow, 0, q * cols),
        )?;
    }
    // The download, on the ring buffer's stream, after the fit.
    fork.fork_from(gpu.stream())?;
    Ok(())
}
