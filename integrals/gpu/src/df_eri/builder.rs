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
use fb_core::primitives::chunk_ranges;
use fb_core_gpu::budget::{
    DeviceBuf, DeviceScratch, DeviceTenant, Lease, PinnedBuf, PinnedScratch, PinnedTenant, Span,
};
use fb_core_gpu::device::{
    DeviceSlice, ForkStream, GpuResources, LEFT, LOWER, NON_UNIT, OP_N, OP_T, Pending, Stream,
    blas_extent, part, part_mut,
};
use fb_core_gpu::flow::GpuStreams;
use fb_integrals_sys::{FB_THREE_CENTER_PACKED_CELL_TARGET, three_center_spherical_class};

use super::layout::{
    Batch, Regions, RingLayout, build_slot, jk_layout, ring_layout, scratch_layout, stack_rank,
    staging_layout,
};
use super::manager::{GpuState, sized};
use super::pass::pair_columns;
use super::rotation::rotate;
use super::split::Split;
use super::{CELL_FIELDS, EriDims};

/// The sub-cells one `ssperi3` launch is cut toward, the launcher's.
const TARGET: usize = FB_THREE_CENTER_PACKED_CELL_TARGET as usize;
use crate::records::{BraRecords, RecordsLayout};

/// What every GPU's part of a build reads: the dimensions, the orbital
/// and the aux basis, the screen's threshold, the pair batch width, the
/// ring's depth and the step's scratch.
pub(crate) struct Build<'a> {
    pub(crate) d: &'a EriDims,
    pub(crate) basis: &'a BasisSet,
    pub(crate) aux: &'a BasisSet,
    pub(crate) threshold: f64,
    pub(crate) width: usize,
    pub(crate) depth: usize,
    pub(crate) scratch: &'a Lease<'a>,
}

/// One GPU's side of a build or a load: the GPU, the step's streams on
/// it, its part of the manager's state, the metric there and the
/// factor's home `l`.
pub(crate) struct Card<'a> {
    pub(crate) gpu: &'a GpuResources,
    pub(crate) streams: &'a GpuStreams,
    pub(crate) st: &'a mut GpuState,
    pub(crate) metric: &'a DeviceBuf<f64>,
    pub(crate) l: &'a mut DeviceBuf<f64>,
}

/// A GPU's columns of B's rows, and of the fp32 copy's with it: each
/// row's slice from column `first_col`, and the rows `placed` on the
/// device, the GPU's resident ones.
pub(crate) struct Rows<'a> {
    pub(crate) rows: Vec<&'a mut [f64]>,
    pub(crate) rows32: Option<Vec<&'a mut [f32]>>,
    pub(crate) first_col: usize,
    pub(crate) placed: Range<usize>,
}

/// The factor's scratch on the device: the solver's tile, held while the
/// factorization is enqueued, its `flag` and L's diagonal, `pivots`.
struct Factored<'l> {
    _tile: DeviceScratch<'l, f64>,
    flag: DeviceScratch<'l, i32>,
    pivots: DeviceScratch<'l, f64>,
}

/// The pinned spans a build's last reads go through: the gather
/// weights', the factor's flag's and its pivots'.
struct HostEnds {
    weights: Span<f64>,
    flag: Span<i32>,
    pivots: Span<f64>,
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
/// copy when `rows` has its rows, the rows `placed` of each (the GPU's
/// resident rows) placed among them on the device and the rest on the
/// host, and the gather weights a J/K call reads. Returns the shell pairs the
/// screen dropped, of all of them, and their bound
/// (`BraRecords::dropped_bound`), and the factor's pivots
/// ([`weights_and_flag`]).
pub(crate) fn gpu_build(
    build: &Build<'_>,
    mut card: Card<'_>,
    mine: &[Batch],
    rows: Rows<'_>,
) -> Result<((usize, f64), (f64, f64))> {
    let &Build {
        d,
        basis,
        width,
        depth,
        scratch,
        ..
    } = build;
    let streams = card.streams;
    let g = streams.gpu();
    let mut sl = scratch_layout(d);
    // The build's staging, after the rest of the scratch, as
    // `EriManager::new` declared it.
    let staging = staging_layout(&mut sl, d, (width, depth), rows.rows32.is_some());
    let streams = &streams.streams()[..depth];
    let s0 = streams[0].stream();
    fork_streams(card.gpu, card.st, depth);

    // The records the batches read, and the screen's verdict on each
    // shell pair, formed on the first stream.
    let records = Records::form(build, s0, g, sl.aux, sl.h_aux, sl.records)?;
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
    let factored = factor(d, &mut card, scratch, sl.tile, sl.flag, sl.pivots)?;

    // The pair batches, through the ring.
    let staging = staging
        .into_iter()
        .map(|(wide, cast)| {
            let cast = cast.map(|(dev, pin)| (scratch.device(g, dev), scratch.pinned(g, pin)));
            (scratch.device(g, wide), cast)
        })
        .collect();
    ring(&records, &mut card, streams, width, staging, mine, rows)?;
    let host = HostEnds {
        weights: sl.h_weights,
        flag: sl.h_flag,
        pivots: sl.h_pivots,
    };
    let pivots = weights_and_flag(d, basis, &mut card, scratch, depth, host, &factored)?;
    Ok((dropped, pivots))
}

/// One GPU's part of B's load (`EriManager::load`): what the build does
/// beside B, with no records, screen or batch. Its manager streams, made
/// on its first build or load; the metric's factor into `l`; the gather
/// weights a J/K call reads; the factor's flag; its pivots
/// ([`weights_and_flag`]), returned.
pub(crate) fn gpu_load(
    d: &EriDims,
    basis: &BasisSet,
    mut card: Card<'_>,
    scratch: &Lease<'_>,
    depth: usize,
) -> Result<(f64, f64)> {
    let sl = scratch_layout(d);
    fork_streams(card.gpu, card.st, depth);
    let factored = factor(d, &mut card, scratch, sl.tile, sl.flag, sl.pivots)?;
    let host = HostEnds {
        weights: sl.h_weights,
        flag: sl.h_flag,
        pivots: sl.h_pivots,
    };
    weights_and_flag(d, basis, &mut card, scratch, depth, host, &factored)
}

/// The manager's own streams on the GPU, `depth` of them, made on its
/// first build or load.
fn fork_streams(gpu: &GpuResources, st: &mut GpuState, depth: usize) {
    if st.ring.is_empty() {
        let physical = gpu.physical();
        st.ring = (0..depth).map(|_| ForkStream::new(physical)).collect();
    }
}

/// The metric's factor, `L L^T = metric`, into the card's `l` on the
/// GPU's stream, in the step's scratch, `tile`, `flag` and `pivots` its
/// spans, then L's diagonal gathered into the pivots' span: a 2-D copy of
/// the 1 × `n_aux` matrix at leading dimension `n_aux + 1` that starts at
/// `L[0][0]`, which is L's diagonal. Returns the three, the flag and the
/// diagonal for [`weights_and_flag`] to read.
fn factor<'l>(
    d: &EriDims,
    card: &mut Card<'_>,
    scratch: &'l Lease<'_>,
    tile: Span<f64>,
    flag: Span<i32>,
    pivots: Span<f64>,
) -> Result<Factored<'l>> {
    let (gpu, metric, l, g) = (card.gpu, card.metric, &mut *card.l, card.streams.gpu());
    let mut tile = scratch.device(g, tile);
    let mut flag = scratch.device(g, flag);
    let mut pivots = scratch.device(g, pivots);
    gpu.stream().copy_device(l, metric)?;
    fb_recipes::cholesky(gpu, d.n_aux, l, &mut tile, &mut flag)?;
    // n_aux² fits an i32 (the factor's contract), so n_aux + 1 does.
    let (q, ld) = (
        blas_extent("d.n_aux", d.n_aux)?,
        blas_extent("d.n_aux", d.n_aux)? + 1,
    );
    gpu.stream().copy_2d(&mut pivots, 1, l, ld, 1, q)?;
    Ok(Factored {
        _tile: tile,
        flag,
        pivots,
    })
}

/// The gather weights a J/K call reads, written once into the ERI
/// buffer, then `factored`'s flag and diagonal, read on the host after
/// the GPU's last enqueue, each through its pinned span of `host`: a
/// metric that is not positive definite is `Numerical`, naming the card's
/// GPU and the leading minor. Returns the least and the greatest pivot
/// `L_ii²`
/// ([`EriManager::metric_pivots`](super::EriManager::metric_pivots)).
fn weights_and_flag(
    d: &EriDims,
    basis: &BasisSet,
    card: &mut Card<'_>,
    scratch: &Lease<'_>,
    depth: usize,
    host: HostEnds,
    factored: &Factored<'_>,
) -> Result<(f64, f64)> {
    let (gpu, st, g) = (card.gpu, &mut *card.st, card.streams.gpu());
    let (h_weights, h_flag, h_pivots) = (host.weights, host.flag, host.pivots);
    let (flag, pivots) = (&factored.flag, &factored.pivots);
    // The gather weights a J/K call reads, written once: 1 on a diagonal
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
    #[expect(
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
#[expect(
    clippy::type_complexity,
    reason = "the four fields of `Records` it fills"
)]
pub(super) fn upload_aux<'a>(
    d: &EriDims,
    aux: &BasisSet,
    s0: &Stream,
    mut aux_dev: DeviceScratch<'a, f64>,
    mut h_aux: PinnedScratch<'_, f64>,
) -> Result<(DeviceScratch<'a, f64>, Vec<i32>, Vec<i32>, Vec<Vec<usize>>)> {
    let n_aux_rec = d.n_aux_prim;
    let mut aux_rec = Vec::new();
    let mut aux_sph = Vec::new();
    let mut aux_of_l: Vec<Vec<usize>> = d.aux_shells_of_l.iter().map(|_| Vec::new()).collect();
    let mut r = 0;
    aux_rec.push(0i32);
    for (s, shell) in (0u32..).zip(aux.shells()) {
        let c = shell.center();
        for p in shell.primitives() {
            let weight = p.coefficient * (std::f64::consts::PI / p.exponent).powf(1.5);
            for (f, v) in [c.x, c.y, c.z, p.exponent, weight].into_iter().enumerate() {
                h_aux[f * n_aux_rec + r] = v;
            }
            r += 1;
        }
        aux_rec.push(blas_extent("r", r)?);
        aux_sph.push(blas_extent(
            "an aux shell's offset",
            aux.ao_offset_sphe(s) as usize,
        )?);
        aux_of_l[shell.angular_momentum().unsigned_abs() as usize].push(s as usize);
    }
    drop(s0.upload(&mut aux_dev, h_aux)?);
    Ok((aux_dev, aux_rec, aux_sph, aux_of_l))
}

impl<'a> Records<'a> {
    /// The aux records, built in pinned scratch and uploaded on `s0`;
    /// then the bra records and their screen, `BraRecords::form`.
    fn form(
        build: &Build<'a>,
        s0: &Stream,
        g: usize,
        aux_span: Span<f64>,
        h_aux_span: Span<f64>,
        sl: RecordsLayout,
    ) -> Result<Self> {
        let &Build {
            d,
            basis,
            aux,
            threshold,
            scratch,
            ..
        } = build;
        let (aux_dev, h_aux) = (scratch.device(g, aux_span), scratch.pinned(g, h_aux_span));
        let (aux_dev, aux_rec, aux_sph, aux_of_l) = upload_aux(d, aux, s0, aux_dev, h_aux)?;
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

/// A ring buffer's turn in flight: its batch, the streamed rows' download,
/// the fp32 copy's behind it, and each momentum's last upload of cells.
struct Flight<'s, 'l> {
    batch: Batch,
    down: Option<Pending<'s, PinnedTenant<f64>, false>>,
    down32: Option<Pending<'s, PinnedScratch<'l, f32>, false>>,
    cells: Vec<Pending<'s, PinnedTenant<i32>>>,
}

/// A ring buffer's pinned ends when home: the streamed rows' and the fp32
/// copy's.
struct Home<'l> {
    wide: Option<PinnedTenant<f64>>,
    cast: Option<PinnedScratch<'l, f32>>,
}

/// A ring's tenants and homes: each buffer's staging on the device, its
/// cells and tensor in the ERI buffer, and its pinned ends.
struct Ends<'l> {
    staged: Vec<(DeviceScratch<'l, f64>, Option<DeviceScratch<'l, f32>>)>,
    buffers: Vec<(DeviceTenant<i32>, DeviceTenant<f64>)>,
    homes: Vec<Home<'l>>,
}

/// The tenants and homes of the ring `ring` in `st`'s buffers, each ring
/// buffer's staging on the device and the fp32 copy's host end from
/// `staging`.
fn ring_tenants<'l>(st: &mut GpuState, ring: &RingLayout, staging: Vec<Staging<'l>>) -> Ends<'l> {
    let (staged, mut h_casts): (Vec<_>, Vec<_>) = staging
        .into_iter()
        .map(|(wide, cast)| match cast {
            Some((dev, h)) => ((wide, Some(dev)), Some(h)),
            None => ((wide, None), None),
        })
        .unzip();
    let buffers = ring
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
    let homes = ring
        .buffers
        .iter()
        .zip(h_casts.iter_mut())
        .map(|(s, h32)| {
            let len = ring.p.0[s.h_batch] / size_of::<f64>();
            Home {
                wide: Some(st.pinned.tenant(&ring.p.span::<f64>(s.h_batch, len))),
                cast: h32.take(),
            }
        })
        .collect();
    Ends {
        staged,
        buffers,
        homes,
    }
}

/// A ring buffer's flight landed in `rows`, B's rows and the fp32 copy's:
/// each streamed row, those not placed, a contiguous run of the batch's
/// columns into its place, and the buffer's pinned ends home again.
fn land<'l>(
    d: &EriDims,
    flight: Flight<'_, 'l>,
    home: &mut Home<'l>,
    rows: &mut Rows<'_>,
) -> Result<()> {
    let Flight {
        batch,
        down,
        down32,
        cells,
    } = flight;
    // The rows the host holds, and the fp32 copy's: those not placed,
    // before them and after.
    let (before, after) = (rows.placed.start, rows.placed.end);
    // The host waits on the buffer's download and its cells' uploads,
    // joined, its stream alone; then on the fp32 copy's download,
    // enqueued after them on that stream. With every row resident
    // there is no download, and it waits on the cells alone.
    let mut cells = cells.into_iter();
    let fitted = match (down, cells.next()) {
        (Some(down), first) => {
            let (fitted, _) = ring_wait!(down.join_all(first.into_iter().chain(cells).collect())?)?;
            Some(fitted)
        }
        (None, Some(first)) => {
            drop(ring_wait!(first.join_all(cells.collect())?)?);
            None
        }
        (None, None) => None,
    };
    let cols = batch.cols(d);
    let at = batch.first_col - rows.first_col;
    // Each streamed row, row-major in the staging in B's order: one
    // contiguous run of the batch's columns into its place.
    if let Some(fitted) = fitted {
        let (head, tail) = rows.rows.split_at_mut(after);
        let streamed = head[..before].iter_mut().chain(tail);
        for (row, from) in streamed.zip(fitted.chunks(cols)) {
            row[at..at + cols].copy_from_slice(from);
        }
        home.wide = Some(fitted);
    }
    if let Some(down32) = down32 {
        let fitted32 = ring_wait!(down32)?;
        if let Some(rows32) = rows.rows32.as_mut() {
            let (head, tail) = rows32.split_at_mut(after);
            let streamed = head[..before].iter_mut().chain(tail);
            for (row, from) in streamed.zip(fitted32.chunks(cols)) {
                row[at..at + cols].copy_from_slice(from);
            }
        }
        home.cast = Some(fitted32);
    }
    Ok(())
}

/// What a ring's turns share: the records, the GPU and the factor's home
/// `l`, the ring's streams and layout, each buffer's cells and tensor and
/// its staging, the manager's pinned staging and resident rows, and the
/// rows `placed` among them.
struct Turns<'a, 's, 'l> {
    records: &'a Records<'a>,
    gpu: &'a GpuResources,
    l: &'a DeviceBuf<f64>,
    streams: &'s [ForkStream],
    ring: &'a RingLayout,
    buffers: Vec<(DeviceTenant<i32>, DeviceTenant<f64>)>,
    staged: Vec<(DeviceScratch<'l, f64>, Option<DeviceScratch<'l, f32>>)>,
    pinned: &'a mut PinnedBuf<u8>,
    resident: &'a mut DeviceBuf<f64>,
    placed: Range<usize>,
}

impl<'s, 'l> Turns<'_, 's, 'l> {
    /// One batch's turn on ring buffer `s`: its cells and kernels
    /// ([`launch`]), its fit and its placing ([`fit`]), then the streamed
    /// rows' download from the staging into the buffer's `home`, and the
    /// fp32 copy's behind it.
    fn enqueue(&mut self, home: &mut Home<'l>, s: usize, batch: &Batch) -> Result<Flight<'s, 'l>> {
        let (d, streams) = (self.records.d, self.streams);
        let (q, n_col) = (d.n_aux, d.n_col);
        let fork = &streams[s];
        let stream = fork.stream();
        let cols = batch.cols(d);
        let (cells, tensor) = &mut self.buffers[s];
        let h_cells = HostCells {
            regions: &self.ring.p,
            at: &self.ring.buffers[s].h_cells[..],
        };
        let (wide, narrow) = &mut self.staged[s];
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
            let place = Place {
                resident: &mut *self.resident,
                placed: self.placed.clone(),
                at: batch.first_col,
                n_col,
            };
            let staging = Staged {
                wide: &mut *wide,
                narrow: narrow.as_mut(),
            };
            let fitted = BatchTensor {
                tensor: &mut *tensor,
                q,
                cols,
            };
            fit(self.gpu, self.l, fork, fitted, place, staging, false)?;
        }
        let uploads = launch(
            self.records,
            batch,
            stream,
            &mut *self.pinned,
            h_cells,
            cells,
            tensor,
        )?;
        if !dropped {
            let place = Place {
                resident: &mut *self.resident,
                placed: self.placed.clone(),
                at: batch.first_col,
                n_col,
            };
            let staging = Staged {
                wide: &mut *wide,
                narrow: narrow.as_mut(),
            };
            let fitted = BatchTensor {
                tensor: &mut *tensor,
                q,
                cols,
            };
            fit(self.gpu, self.l, fork, fitted, place, staging, true)?;
        }
        // The streamed rows' download, and the fp32 copy's behind it on
        // the same stream; none with every row resident.
        let len = (q - self.placed.len()) * cols;
        let (down, down32) = if len > 0 {
            let h = (home.wide.take()).expect("the ring buffer's pinned end is home");
            let down = stream.download(h, &part(wide, 0, len))?;
            let down32 = match (home.cast.take(), narrow.as_ref()) {
                (Some(h), Some(narrow)) => Some(stream.download(h, &part(narrow, 0, len))?),
                _ => None,
            };
            (Some(down), down32)
        } else {
            (None, None)
        };
        Ok(Flight {
            batch: *batch,
            down,
            down32,
            cells: uploads,
        })
    }
}

/// The fp32 copy's resident rows, `len` elements: one cast of B's on the
/// GPU's stream behind the last batch's placing, in launches of at most
/// `u32::MAX` elements. On several GPUs the rows' other columns are cast
/// too, as they lie, and the fill (`Slab::fill`) writes both precisions'
/// over them, after the build's last wait on the GPU's stream, on the
/// factor's flag.
fn cast_resident(gpu: &GpuResources, st: &mut GpuState, len: usize) -> Result<()> {
    let step = u32::MAX as usize;
    for cut in chunk_ranges(0..len, step) {
        let (at, n) = (cut.start, cut.len());
        fb_recipes::cast(
            gpu,
            &part(&st.resident, at, n),
            &mut part_mut(&mut st.resident32, at, n),
        )?;
    }
    Ok(())
}

/// The pair batches `mine` through the ring, a buffer per stream of
/// `streams`, into `rows` (each row's slice of this GPU's columns,
/// from column `first_col`): per batch its turn ([`Turns::enqueue`]), the
/// rows `placed` into their columns of the GPU's resident rows and the
/// rest into the ring buffer's `staging`, transposed, then the staging's
/// download, landed in B's rows a contiguous run per row when its buffer
/// comes round again or after the last batch ([`land`]). With the fp32
/// copy (`rows32` and each staging's cast), the streamed rows' cast is
/// downloaded behind them and landed in the copy's rows, and the resident
/// rows are cast once, after the last batch ([`cast_resident`]).
fn ring(
    records: &Records<'_>,
    card: &mut Card<'_>,
    streams: &[ForkStream],
    width: usize,
    staging: Vec<Staging<'_>>,
    mine: &[Batch],
    mut rows: Rows<'_>,
) -> Result<()> {
    let (gpu, l, st) = (card.gpu, &*card.l, &mut *card.st);
    let (d, depth) = (records.d, streams.len());
    // The ring at this width, each launch's sub-cells in runs of as many as
    // the buffers the manager was given hold (`docs/gpu_layer.md`, "Deep
    // contractions").
    let room = (st.buf.len(), st.pinned.len());
    let ring = ring_layout(d, width, depth, build_slot(d, (width, depth), TARGET, room));
    // Each ring buffer's staging on the device, and the fp32 copy's host
    // end.
    let Ends {
        staged,
        buffers,
        mut homes,
    } = ring_tenants(st, &ring, staging);
    // Largest kernel stack first: the batches by their class's
    // (la + lb, la), descending, and each batch's momenta from the highest,
    // so the first launch on each ring stream is the largest it makes, and
    // a smaller one after it on the same queue fits the stack that launch
    // took (`docs/memory.md`, "Caps and margins"). Each batch's columns are
    // its own, so the order moves no element of B.
    let mut order: Vec<&Batch> = mine.iter().collect();
    order.sort_by_key(|b| std::cmp::Reverse(stack_rank(&d.classes[b.class])));
    let mut turns = Turns {
        records,
        gpu,
        l,
        streams,
        ring: &ring,
        buffers,
        staged,
        pinned: &mut st.pinned,
        resident: &mut st.resident,
        placed: rows.placed.clone(),
    };
    rotate(
        depth,
        order,
        &mut homes,
        |homes, s, batch| turns.enqueue(&mut homes[s], s, batch),
        |homes, s, flight| land(d, flight, &mut homes[s], &mut rows),
    )?;
    drop((homes, turns));
    if rows.rows32.is_some() && !rows.placed.is_empty() {
        cast_resident(gpu, st, rows.placed.len() * d.n_col)?;
    }
    Ok(())
}

/// A ring buffer's pinned cells: the staging's regions and, per aux
/// momentum, the index `at` of its cells' region among them.
struct HostCells<'a> {
    regions: &'a Regions,
    at: &'a [usize],
}

/// A batch's tensor in its ring buffer: `q` rows of `cols` columns, aux
/// fastest.
struct BatchTensor<'a> {
    tensor: &'a mut DeviceTenant<f64>,
    q: usize,
    cols: usize,
}

/// Where a fitted batch's resident rows go: the rows `placed` into
/// `resident`, the GPU's resident rows at `n_col` a row, at the batch's
/// column `at`.
struct Place<'a> {
    resident: &'a mut DeviceBuf<f64>,
    placed: Range<usize>,
    at: usize,
    n_col: usize,
}

/// A ring buffer's staging for a fitted batch's streamed rows: `wide`,
/// and `narrow`, the fp32 copy's, when it is kept.
struct Staged<'a, 'l> {
    wide: &'a mut DeviceScratch<'l, f64>,
    narrow: Option<&'a mut DeviceScratch<'l, f32>>,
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
    h_cells: HostCells<'_>,
    cells: &mut DeviceTenant<i32>,
    tensor: &mut DeviceTenant<f64>,
) -> Result<Vec<Pending<'s, PinnedTenant<i32>>>> {
    let HostCells {
        regions,
        at: h_cells,
    } = h_cells;
    let d = records.d;
    let q = d.n_aux;
    let class = &d.classes[batch.class];
    let ns = class.sph();
    let cols = batch.cols(d);
    let bra = &records.bra;
    let first = bra.first_pair[batch.class];
    let pairs = &bra.prefix[(first + batch.class)..=(first + batch.class + class.n_pair)];
    let diag = &bra.diagonal[first..first + class.n_pair];
    let (aux_rec, aux_sph) = (&records.aux_rec, &records.aux_sph);
    // The kernel adds, so the batch is zeroed first, on the buffer's
    // stream after its last download; a dropped pair has no cells, and its
    // block stays zero.
    stream.zero(&mut part_mut(tensor, 0, q * cols))?;
    blas_extent("a batch's tensor", q * cols)?;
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
            usize::try_from(pairs[p + 1] - pairs[p]).unwrap_or(0)
        };
        let n_aux = |sh: usize| usize::try_from(aux_rec[sh + 1] - aux_rec[sh]).unwrap_or(0);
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
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_possible_wrap,
                    reason = "a pair's first element of the batch's tensor, an i32 by the check above"
                )]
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
                (class.la, class.lb, blas_extent("lp", lp)?),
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
fn fit(
    gpu: &GpuResources,
    l: &DeviceBuf<f64>,
    fork: &ForkStream,
    fitted: BatchTensor<'_>,
    place: Place<'_>,
    staging: Staged<'_, '_>,
    join: bool,
) -> Result<()> {
    let BatchTensor { tensor, q, cols } = fitted;
    let Place {
        resident,
        placed,
        at,
        n_col,
    } = place;
    let Staged { wide, narrow } = staging;
    if join {
        fork.record_join()?;
        fork.join_into(gpu.stream())?;
    }
    let mut fitted = part_mut(tensor, 0, q * cols);
    let cols_i = blas_extent("cols", cols)?;
    let q_i = blas_extent("q", q)?;
    fb_recipes::trsm(
        gpu,
        LEFT,
        LOWER,
        OP_N,
        NON_UNIT,
        q_i,
        cols_i,
        1.0,
        l,
        q_i,
        &mut fitted,
        q_i,
    )?;
    // The placing: rows `placed` of the fitted batch, aux fastest, into
    // the resident rows, then the rows before them and those after into
    // the staging, each a transposing geam (`B` is `A` at weight 0).
    if !placed.is_empty() {
        let a = part(tensor, placed.start, q * cols - placed.start);
        let mut c = part_mut(resident, at, n_col * (placed.len() - 1) + cols);
        let (m, n, ld) = (cols_i, blas_extent("placed.len()", placed.len())?, q_i);
        gpu.geam(
            OP_T,
            OP_T,
            m,
            n,
            1.0,
            &a,
            ld,
            0.0,
            &a,
            ld,
            &mut c,
            blas_extent("n_col", n_col)?,
        )?;
    }
    for (first, end, to) in [(0, placed.start, 0), (placed.end, q, placed.start)] {
        if first == end {
            continue;
        }
        let a = part(tensor, first, q * cols - first);
        let mut c = part_mut(wide, to * cols, (end - first) * cols);
        let (m, n, ld) = (cols_i, blas_extent("end - first", end - first)?, q_i);
        gpu.geam(OP_T, OP_T, m, n, 1.0, &a, ld, 0.0, &a, ld, &mut c, m)?;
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
