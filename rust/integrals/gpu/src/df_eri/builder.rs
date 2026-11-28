//! One GPU's part of B's build: its records, its screen, its factor and
//! its pair batches through the build's ring.
//!
//! `gpu_build` reads as those steps: `Records::form` the shell table, the
//! aux records and each class's records on the first stream, and the
//! screen; the metric's factor on the GPU's stream; `ring` the batches,
//! each round its buffer in `EriManager::build`'s four moves (`launch` the
//! cells and kernels, `fit` the fit, then the download, landed when the
//! buffer comes round); then the gather weights and the factor's flag.

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{
    DeviceBuf, DeviceTenant, HostPart, Lease, PinnedBuf, PinnedTenant, ScratchBuf, Span,
};
use fb_core_gpu::device::{
    Event, GpuResources, Pending, Stream, part, part_mut, wwr_blas_diag_type, wwr_blas_fill_mode,
    wwr_blas_operation, wwr_blas_side_mode,
};
use fb_core_gpu::flow::GpuLane;
use fb_integrals_sys::{mmd_records, record_bound, three_center_spherical_class};

use super::layout::{
    Batch, RecordsLayout, Regions, class_of, jk_layout, ring_layout, scratch_layout, stack_rank,
};
use super::manager::GpuState;
use super::pass::pair_columns;
use super::{CELL_FIELDS, EriDims, for_each_pair};

/// Scatter a fitted batch, `n_aux × cols` aux fastest, into `rows` (each
/// row's slice of this GPU's columns, from column `first`) at the batch's
/// columns: the transpose, in 64 × 64 tiles so both ends stay in cache.
fn scatter(rows: &mut [&mut [f64]], first: usize, cols: usize, fitted: &[f64]) {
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
    aux: ScratchBuf<'a, f64>,
    aux_rec: Vec<i32>,
    aux_sph: Vec<i32>,
    aux_of_l: Vec<Vec<usize>>,
    /// Each class's first pair, and the record prefix and diagonal flag of
    /// every pair, the cells' fields.
    first_pair: Vec<usize>,
    prefix: HostPart<'a, i32>,
    diagonal: HostPart<'a, i32>,
    /// Each class's records on the device.
    rec_f: Vec<ScratchBuf<'a, f64>>,
    /// Whether the screen keeps each shell pair.
    kept: Vec<bool>,
}

/// One GPU's part of the build: its records, its screen, its factor, its
/// pair batches through the ring into its columns of B, and the gather
/// weights a J/K pass reads. Returns the shell pairs the screen dropped,
/// of all of them.
#[allow(
    clippy::too_many_arguments,
    reason = "a step's inner task, spelled out"
)]
pub(crate) fn gpu_build(
    d: &EriDims,
    (basis, aux): (&BasisSet, &BasisSet),
    threshold: f64,
    metric: &DeviceBuf<f64>,
    gpu: &mut GpuResources,
    lane: &GpuLane,
    st: &mut GpuState,
    l: &mut DeviceBuf<f64>,
    scratch: &Lease<'_>,
    (width, depth): (usize, usize),
    mine: &[Batch],
    rows: (Vec<&mut [f64]>, usize),
) -> Result<usize> {
    let g = lane.gpu();
    let sl = scratch_layout(d);
    let streams = lane.streams();
    let s0 = &streams[0];
    let physical = gpu.physical();
    if st.events.is_empty() {
        for _ in 0..2 * depth + 1 + 2 * depth + 2 {
            st.events.push(Event::new(physical));
        }
        for _ in 0..depth {
            st.streams.push(Stream::new(physical));
        }
    }

    // The records the batches read, and the screen's verdict on each
    // shell pair, formed on the first stream.
    let records = Records::form(d, (basis, aux), threshold, s0, scratch, g, sl.records)?;
    let dropped = records.kept.iter().filter(|&&k| !k).count();
    let ready = &st.events[2 * depth];
    ready.record(s0)?;
    for s in streams.iter().take(depth).skip(1) {
        // A ring buffer's stream reads the records the first one formed.
        s.wait(ready)?;
    }

    // The metric's factor, on the GPU's stream before the loop: it
    // overlaps the first batch's kernels.
    let mut tile = scratch.device(g, sl.tile);
    let mut flag = scratch.device(g, sl.flag);
    gpu.stream().copy_device(l, metric)?;
    gpu.cholesky(d.n_aux, l, &mut tile, &mut flag)?;

    // The pair batches, through the ring.
    ring(&records, (gpu, l), streams, st, (width, depth), mine, rows)?;

    // The gather weights a J/K pass reads, written once: 1 on a diagonal
    // pair's column, 2 on any other.
    // The weights are the pass layout's first region, at any density
    // count and width.
    let jk = jk_layout(d, 1, 1, depth);
    let mut h_weights = scratch.pinned(g, sl.h_weights);
    pair_columns(d, basis, |col, _, _, w| h_weights[col] = w);
    let mut weights = st.buf.tenant(&jk.r.span::<f64>(jk.weights, d.n_col));
    drop(gpu.stream().upload(&mut weights, h_weights)?);

    // The factorization's flag, read on the host after the GPU's last
    // enqueue: the solver-flag site (docs/gpu_layer.md, "The v0.0.4
    // runtime").
    let h_flag = scratch.pinned(g, sl.h_flag);
    #[allow(
        clippy::disallowed_methods,
        reason = "a step reading a solver's flag after its last enqueue (docs/gpu_layer.md, \"The v0.0.4 runtime\")"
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

/// The shell table, `shells`' host end: each primitive's exponent and
/// coefficient, then each shell's centre, uploaded on `s0` into its
/// device end, which is returned.
fn upload_shells<'a>(
    d: &EriDims,
    basis: &BasisSet,
    s0: &Stream,
    (mut shells, mut h_shells): (ScratchBuf<'a, f64>, HostPart<'_, f64>),
) -> Result<ScratchBuf<'a, f64>> {
    let (n_shell, n_prim) = (d.n_shell, d.n_prim);
    let mut prim = 0;
    for (s, shell) in basis.shells().iter().enumerate() {
        let c = shell.center();
        for p in shell.primitives() {
            h_shells[prim] = p.exponent;
            h_shells[n_prim + prim] = p.coefficient;
            prim += 1;
        }
        h_shells[2 * n_prim + s] = c.x;
        h_shells[2 * n_prim + n_shell + s] = c.y;
        h_shells[2 * n_prim + 2 * n_shell + s] = c.z;
    }
    drop(s0.upload(&mut shells, h_shells)?);
    Ok(shells)
}

/// The aux records, `aux_dev`'s host end: each primitive's centre,
/// exponent and weight, uploaded on `s0`. Returns the device end, and
/// each aux shell's record range and first function, and the shells of
/// each momentum: O(aux shells) of setup-sized host scratch.
#[allow(
    clippy::type_complexity,
    reason = "the four fields of `Records` it fills"
)]
fn upload_aux<'a>(
    d: &EriDims,
    aux: &BasisSet,
    s0: &Stream,
    (mut aux_dev, mut h_aux): (ScratchBuf<'a, f64>, HostPart<'_, f64>),
) -> Result<(ScratchBuf<'a, f64>, Vec<i32>, Vec<i32>, Vec<Vec<usize>>)> {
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

/// Each class's records tables, written in `tables`, and every pair's
/// record prefix and diagonal flag, in one walk over the pairs. Returns
/// each class's first pair.
fn pair_tables(
    d: &EriDims,
    basis: &BasisSet,
    tables: &mut [HostPart<'_, i32>],
    (prefix, diagonal): (&mut [i32], &mut [i32]),
) -> Vec<usize> {
    let n_shell = d.n_shell;
    let first_pair: Vec<usize> = d
        .classes
        .iter()
        .scan(0, |at, c| {
            let first = *at;
            *at += c.n_pair;
            Some(first)
        })
        .collect();
    let mut rank_of_l = [0i32; 8];
    for (c, t) in tables.iter_mut().enumerate() {
        let mut p = 0i32;
        t[0] = 0;
        for (s, shell) in basis.shells().iter().enumerate() {
            p += shell.nprimitives() as i32;
            t[s + 1] = p;
            t[n_shell + 1 + s] = basis.ao_offset_cart(s as u32) as i32;
            if c == 0 {
                let l = shell.angular_momentum().unsigned_abs() as usize;
                t[2 * n_shell + 1 + s] = rank_of_l[l];
                rank_of_l[l] += 1;
            }
        }
    }
    for c in 1..tables.len() {
        let (head, tail) = tables.split_at_mut(c);
        tail[0][2 * n_shell + 1..3 * n_shell + 1]
            .copy_from_slice(&head[0][2 * n_shell + 1..3 * n_shell + 1]);
    }
    let mut filled: Vec<usize> = d.classes.iter().map(|_| 0).collect();
    let mut records: Vec<i32> = d.classes.iter().map(|_| 0).collect();
    for c in 0..d.classes.len() {
        prefix[first_pair[c] + c] = 0;
    }
    for_each_pair(basis, |la, lb, bra, ket| {
        let c = class_of(d, la, lb);
        let (k, n) = (filled[c], d.classes[c].n_pair);
        let t = &mut tables[c];
        let base = 3 * n_shell + 1;
        t[base + k] = records[c];
        records[c] += (basis.shells()[bra as usize].nprimitives()
            * basis.shells()[ket as usize].nprimitives()) as i32;
        t[base + k + 1] = records[c];
        t[base + n + 1 + k] = bra as i32;
        t[base + 2 * n + 1 + k] = ket as i32;
        prefix[first_pair[c] + c + k + 1] = records[c];
        diagonal[first_pair[c] + k] = i32::from(bra == ket);
        filled[c] += 1;
    });
    first_pair
}

impl<'a> Records<'a> {
    /// The shell table and the aux records, built in pinned scratch and
    /// uploaded on `s0`; each class's records tables and pair prefixes, by
    /// one walk; each class's records, formed on the device from its
    /// tables, on `s0`; then the screen.
    fn form(
        d: &'a EriDims,
        (basis, aux): (&BasisSet, &BasisSet),
        threshold: f64,
        s0: &Stream,
        scratch: &'a Lease<'_>,
        g: usize,
        sl: RecordsLayout,
    ) -> Result<Records<'a>> {
        let shells = (scratch.device(g, sl.shells), scratch.pinned(g, sl.h_shells));
        let shells = upload_shells(d, basis, s0, shells)?;
        let (aux_dev, h_aux) = (scratch.device(g, sl.aux), scratch.pinned(g, sl.h_aux));
        let (aux_dev, aux_rec, aux_sph, aux_of_l) = upload_aux(d, aux, s0, (aux_dev, h_aux))?;
        let mut prefix = scratch.pinned(g, sl.h_prefix);
        let mut diagonal = scratch.pinned(g, sl.h_diagonal);
        let mut tables: Vec<_> = sl
            .h_tables
            .into_iter()
            .map(|span| scratch.pinned(g, span))
            .collect();
        let first_pair = pair_tables(d, basis, &mut tables, (&mut prefix, &mut diagonal));
        let mut rec_f: Vec<_> = sl.rec_f.into_iter().map(|s| scratch.device(g, s)).collect();
        let mut rec_i: Vec<_> = sl.rec_i.into_iter().map(|s| scratch.device(g, s)).collect();
        for (c, ((t, span), (f, i))) in tables
            .into_iter()
            .zip(sl.tables)
            .zip(rec_f.iter_mut().zip(rec_i.iter_mut()))
            .enumerate()
        {
            let class = &d.classes[c];
            let mut t_dev = scratch.device(g, span);
            drop(mmd_records(
                s0,
                (d.n_shell, d.n_prim),
                &shells,
                (class.n_pair, class.n_rec),
                t,
                &mut t_dev,
                f,
                i,
            )?);
        }
        let mut records = Records {
            d,
            aux: aux_dev,
            aux_rec,
            aux_sph,
            aux_of_l,
            first_pair,
            prefix,
            diagonal,
            rec_f,
            kept: Vec::new(),
        };
        records.kept = records.screen(threshold, s0, scratch, g, (sl.bounds, sl.h_bounds))?;
        Ok(records)
    }

    /// The screen: each record's bound on the first stream, after its
    /// records, read on the host and summed per shell pair, before any
    /// batch's cells are written. At 0 nothing is formed or read. Returns
    /// whether each shell pair is kept.
    fn screen(
        &self,
        threshold: f64,
        s0: &Stream,
        scratch: &Lease<'_>,
        g: usize,
        (bounds, h_bounds): (Vec<Span<f64>>, Vec<Span<f64>>),
    ) -> Result<Vec<bool>> {
        let d = self.d;
        #[allow(
            clippy::disallowed_macros,
            reason = "small scratch: one flag per shell pair, a byte each, the size of the records' tables beside it"
        )]
        let mut kept = vec![true; d.n_shell_pair];
        if threshold > 0.0 {
            let mut downs = Vec::new();
            for (c, (span, h_span)) in bounds.into_iter().zip(h_bounds).enumerate() {
                let class = &d.classes[c];
                let mut bound = scratch.device(g, span);
                record_bound(
                    s0,
                    (class.la, class.lb),
                    class.n_rec,
                    &self.rec_f[c],
                    &mut bound,
                )?;
                downs.push(s0.download(scratch.pinned(g, h_span), &bound)?);
            }
            // Every class's bounds joined: one wait.
            let mut downs = downs.into_iter();
            let bounds: Vec<_> = match downs.next() {
                Some(first) => {
                    let (first, rest) = screen_wait!(first.join_all(downs.collect())?)?;
                    std::iter::once(first).chain(rest).collect()
                }
                None => Vec::new(),
            };
            for (c, bound) in bounds.into_iter().enumerate() {
                let base = self.first_pair[c] + c;
                for k in 0..d.classes[c].n_pair {
                    let (r0, r1) = (
                        self.prefix[base + k] as usize,
                        self.prefix[base + k + 1] as usize,
                    );
                    let sum: f64 = bound[r0..r1].iter().sum();
                    // A NaN bound keeps its pair.
                    kept[self.first_pair[c] + k] = sum.is_nan() || sum >= threshold;
                }
            }
        }
        Ok(kept)
    }
}

/// The pair batches `mine` through the ring of `depth` buffers, each on
/// its own stream, into `rows` (each row's slice of this GPU's columns,
/// from column `first_col`): per batch its cells and kernels
/// ([`launch`]), its fit ([`fit`]) and its download, landed in B when its
/// buffer comes round again or after the last batch.
fn ring(
    records: &Records<'_>,
    (gpu, l): (&mut GpuResources, &DeviceBuf<f64>),
    streams: &[Stream],
    st: &mut GpuState,
    (width, depth): (usize, usize),
    mine: &[Batch],
    (mut rows, first_col): (Vec<&mut [f64]>, usize),
) -> Result<()> {
    let d = records.d;
    let q = d.n_aux;
    let ring = ring_layout(d, width, depth);
    let mut slot_dev: Vec<_> = ring
        .slots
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
    type Flight<'s> = (
        Batch,
        Pending<'s, PinnedTenant<f64>, false>,
        Vec<Pending<'s, PinnedTenant<i32>>>,
    );
    let mut in_flight: Vec<Option<Flight<'_>>> = (0..depth).map(|_| None).collect();
    let mut h_batches: Vec<Option<PinnedTenant<f64>>> = ring
        .slots
        .iter()
        .map(|s| {
            let len = ring.p.0[s.h_batch] / size_of::<f64>();
            Some(st.pinned.tenant(&ring.p.span::<f64>(s.h_batch, len)))
        })
        .collect();
    let land = |flight: Flight<'_>, rows: &mut [&mut [f64]]| -> Result<PinnedTenant<f64>> {
        let (batch, down, cells) = flight;
        // The host waits on the buffer's download and its cells' uploads,
        // joined, its stream alone.
        let (fitted, cells) = ring_wait!(down.join_all(cells)?)?;
        drop(cells);
        let cols = batch.cols(d);
        scatter(rows, batch.first_col - first_col, cols, &fitted[..q * cols]);
        Ok(fitted)
    };
    // Largest kernel stack first: the batches by their class's
    // (la + lb, la), descending, and each batch's momenta from the highest,
    // so the first launch on each ring stream is the largest it makes, and
    // a smaller one after it on the same queue fits the stack that launch
    // took (`docs/memory.md`, "Caps and margins"). Each batch's columns are
    // its own, so the order moves no element of B.
    let mut order: Vec<&Batch> = mine.iter().collect();
    order.sort_by_key(|b| std::cmp::Reverse(stack_rank(&d.classes[b.class])));
    for (turn, batch) in order.into_iter().enumerate() {
        let s = turn % depth;
        let stream = &streams[s];
        if let Some(flight) = in_flight[s].take() {
            h_batches[s] = Some(land(flight, &mut rows)?);
        }
        let cols = batch.cols(d);
        let (cells, tensor) = &mut slot_dev[s];
        let h_cells = (&ring.p, &ring.slots[s].h_cells[..]);
        let uploads = launch(
            records,
            batch,
            stream,
            &mut st.pinned,
            h_cells,
            (cells, tensor),
        )?;
        let events = (&st.events[2 * s], &st.events[2 * s + 1]);
        fit((&mut *gpu, l), stream, events, tensor, (q, cols))?;
        let h_batch = h_batches[s].take().expect("the slot's pinned end is home");
        let down = stream.download(h_batch, &part(tensor, 0, q * cols))?;
        in_flight[s] = Some((*batch, down, uploads));
    }
    for flight in in_flight.into_iter().flatten() {
        drop(land(flight, &mut rows)?);
    }
    drop((h_batches, slot_dev));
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
    let first = records.first_pair[batch.class];
    let pairs = &records.prefix[first + batch.class..first + batch.class + class.n_pair + 1];
    let diag = &records.diagonal[first..first + class.n_pair];
    // A dropped pair has no cells, so its block is not written: the batch
    // is zeroed first, on the buffer's stream after its last download.
    let mine: Vec<usize> = (0..batch.n_pair)
        .filter(|&i| records.kept[first + batch.first_pair + i])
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
            &records.rec_f[batch.class],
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
/// `cols` columns of `tensor`, `q` rows each, the tree's own blocked solve, after the
/// `kernels` event its ring buffer's `stream` records behind its kernels;
/// then that stream waits on the `done` event recorded behind the fit, so
/// its download comes after it.
fn fit(
    (gpu, l): (&mut GpuResources, &DeviceBuf<f64>),
    stream: &Stream,
    (kernels, done): (&Event, &Event),
    tensor: &mut DeviceTenant<f64>,
    (q, cols): (usize, usize),
) -> Result<()> {
    kernels.record(stream)?;
    // A dependent's negative control alone removes the wait (feature
    // `test-support`).
    #[cfg(feature = "test-support")]
    let keep = !super::DROP_THE_FIT_EVENT.load(std::sync::atomic::Ordering::SeqCst);
    #[cfg(not(feature = "test-support"))]
    let keep = true;
    if keep {
        gpu.stream().wait(kernels)?;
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
    done.record(gpu.stream())?;
    // The download, on the ring buffer's stream, after the fit.
    stream.wait(done)?;
    Ok(())
}
