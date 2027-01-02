//! The three products on gpu0 by gemms over batches of aux rows, and the
//! step that holds a case there.
//!
//! On the card an aux row's square is contiguous, `(p, r)` of row Q at
//! `p + n r + n² Q`, so a batch of w rows is one `n × (n w)` matrix.

use std::sync::Arc;
use std::time::Instant;

use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::lower_index;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, DeviceScratch, Kind, Layout, Lease, Ledger, LockId,
    PinnedBuf, Span,
};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, OP_N, OP_T, Part, part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View, WriteScratch,
};
use fb_hessian_levers::checked;
use rayon::prelude::*;

use crate::case::{Case, Results, Sizes};
use crate::{host, today};

/// The identity's order, by which a batch of B^[x] is transposed.
const TILE: usize = 32;

/// The batch's width, and whether B and `Γ3_rel` stay on the card or go
/// up a batch at a time each time they are read.
#[derive(Clone, Copy, Debug)]
pub struct Mode {
    pub width: usize,
    pub resident: bool,
}

/// What one product did, a coordinate.
#[derive(Clone, Copy, Debug, Default)]
pub struct Meter {
    pub flops: f64,
    pub up: f64,
    pub down: f64,
    /// BLAS calls and device copies.
    pub launches: f64,
    /// Seconds of the host's copies, packing and small products.
    pub host: f64,
    /// Seconds waiting on transfers.
    pub transfer: f64,
    /// Seconds waiting on the card's own work.
    pub device: f64,
}

impl Meter {
    pub fn seconds(&self) -> f64 {
        self.host + self.transfer + self.device
    }
}

/// The names of the products, in the order every list here keeps.
pub const PRODUCTS: [&str; 3] = ["rotation", "densities' host part", "stacks"];

/// The doubles each mode holds through the loop, and its scratch's.
pub fn device_len(s: Sizes, mode: Mode) -> (usize, usize) {
    let held = if mode.resident { 2 * s.q * s.n2() } else { 0 };
    let scratch = Spans::lay(&mut Layout::new(), s, mode).len;
    (held, scratch)
}

/// The scratch of one batch.
struct Spans {
    /// `[D_HF, Dz, D_HF]`, U, Y and K, `n²` each.
    squares: Span<f64>,
    identity: Span<f64>,
    /// d and dz of the batch.
    traces: Span<f64>,
    /// `Uᵀ B_Q + B_Q U + B^[x]_Q`, or `B_Q U`.
    x: Span<f64>,
    /// S^(x)'s rows going up, or Γ3z's coming down.
    s: Span<f64>,
    /// The batch's rows of the store.
    packed: Span<f64>,
    /// B's and `Γ3_rel`'s rows where they are not resident.
    b: Option<Span<f64>>,
    g: Option<Span<f64>>,
    len: usize,
}

impl Spans {
    fn lay(l: &mut Layout, s: Sizes, mode: Mode) -> Self {
        let (n2, w) = (s.n2(), mode.width);
        let rows: usize = s.rows().iter().sum();
        let streamed = !mode.resident;
        Self {
            squares: l.span(6 * n2),
            identity: l.span(TILE * TILE),
            traces: l.span(2 * w),
            x: l.span(w * n2),
            s: l.span(w * n2),
            packed: l.span(w * rows),
            b: streamed.then(|| l.span(w * n2)),
            g: streamed.then(|| l.span(w * n2)),
            len: l.bytes().div_ceil(8),
        }
    }
}

/// The case on gpu0: B^[x] as the step's slab holds it, and B and `Γ3_rel`
/// in aux rows where resident.
struct Bufs {
    fixed: DeviceBuf<f64>,
    b: Option<DeviceBuf<f64>>,
    g: Option<DeviceBuf<f64>>,
}

struct Output {
    bufs: Bufs,
    end: Option<PinnedBuf<f64>>,
    spans: Option<Spans>,
    results: Option<Results>,
    meters: [Meter; 3],
}

struct Shared {
    case: Arc<Case>,
    mode: Mode,
    repeats: usize,
    pool: Arc<rayon::ThreadPool>,
}

struct Alone {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    slot: Slot<Output>,
}

impl Bus for Alone {
    type Shared = Shared;
    fn shared(&self) -> &Shared {
        &self.shared
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
}

fn int(n: usize) -> i32 {
    i32::try_from(n).expect("an extent the gemm takes")
}

/// `from` copied into `to` by the pool's threads.
fn copy(from: &[f64], to: &mut [f64]) {
    const RUN: usize = 1 << 16;
    (to.par_chunks_mut(RUN).zip(from.par_chunks(RUN))).for_each(|(t, f)| t.copy_from_slice(f));
}

/// The card's working set through one product, and its meter.
struct Work<'a, 'l> {
    gpu: &'a GpuResources,
    case: &'a Case,
    /// The host's threads, for its copies.
    pool: &'a rayon::ThreadPool,
    bufs: &'a Bufs,
    squares: DeviceScratch<'l, f64>,
    identity: DeviceScratch<'l, f64>,
    traces: DeviceScratch<'l, f64>,
    x: DeviceScratch<'l, f64>,
    s: DeviceScratch<'l, f64>,
    packed: DeviceScratch<'l, f64>,
    b: Option<DeviceScratch<'l, f64>>,
    g: Option<DeviceScratch<'l, f64>>,
    end: Option<PinnedBuf<f64>>,
    meter: Meter,
}

/// What goes up, and where.
#[derive(Clone, Copy)]
enum Up {
    /// The square `k` of the scratch's.
    Square(usize),
    Identity,
    Partner,
    Relaxed,
    S,
}

impl Work<'_, '_> {
    /// `len` doubles up, the host end filled by `fill`.
    fn up(&mut self, to: Up, len: usize, fill: impl FnOnce(&mut [f64]) + Send) -> Status {
        let start = Instant::now();
        let mut end = self.end.take().expect("the host end is home");
        let filling = &mut end[..len];
        self.pool.install(|| fill(filling));
        let filled = Instant::now();
        let (buf, at) = match to {
            Up::Square(k) => (&mut self.squares, k * self.case.sizes.n2()),
            Up::Identity => (&mut self.identity, 0),
            Up::Partner => (self.b.as_mut().expect("streamed"), 0),
            Up::Relaxed => (self.g.as_mut().expect("streamed"), 0),
            Up::S => (&mut self.s, 0),
        };
        let end = (self.gpu.stream()).upload(&mut part_mut(buf, at, len), end)?;
        self.end = Some(end.sync()?);
        self.meter.host += (filled - start).as_secs_f64();
        self.meter.transfer += filled.elapsed().as_secs_f64();
        self.meter.up += 8.0 * len as f64;
        Ok(())
    }

    /// `from` down, the host end read by `land`.
    fn down(&mut self, from: Down, len: usize, land: impl FnOnce(&[f64]) + Send) -> Status {
        let start = Instant::now();
        let end = self.end.take().expect("the host end is home");
        let n2 = self.case.sizes.n2();
        let src = match from {
            Down::Packed => part(&self.packed, 0, len),
            Down::Separable => part(&self.s, 0, len),
            Down::YandK => part(&self.squares, 4 * n2, len),
        };
        let end = self.gpu.stream().download(end, &src)?.sync()?;
        let landed = Instant::now();
        let landing = &end[..len];
        self.pool.install(|| land(landing));
        self.end = Some(end);
        self.meter.host += landed.elapsed().as_secs_f64();
        self.meter.transfer += (landed - start).as_secs_f64();
        self.meter.down += 8.0 * len as f64;
        Ok(())
    }

    /// The card's enqueued work finished, in the meter.
    fn finish(&mut self, flops: usize, launches: usize) -> Status {
        let start = Instant::now();
        self.gpu.stream().sync()?;
        self.meter.device += start.elapsed().as_secs_f64();
        self.meter.flops += flops as f64;
        self.meter.launches += launches as f64;
        Ok(())
    }

    /// B's rows `[q0, q0 + w)`, unpacked from the store where streamed.
    fn partner(&mut self, q0: usize, w: usize) -> Status {
        let (case, n2) = (self.case, self.case.sizes.n2());
        if self.b.is_none() {
            return Ok(());
        }
        self.up(Up::Partner, w * n2, |end| {
            unpack_rows(case, q0, end);
        })
    }

    fn relaxed(&mut self, q0: usize, w: usize) -> Status {
        let (case, n2) = (self.case, self.case.sizes.n2());
        if self.g.is_none() {
            return Ok(());
        }
        self.up(Up::Relaxed, w * n2, |end| {
            copy(&case.g3_rel[q0 * n2..][..w * n2], end);
        })
    }

    /// `first_order`'s batch: `X_Q = Uᵀ B_Q + B_Q U + B^[x]_Q` whole, then
    /// its triangles into the batch's rows of the store.
    fn rotate(&mut self, q0: usize, w: usize) -> Status {
        let Sizes { q, n, .. } = self.case.sizes;
        let (gpu, n2, o) = (self.gpu, n * n, self.case.sizes.n_occ());
        let (i, i2) = (int(n), int(n2));
        let u = part(&self.squares, 3 * n2, n2);
        let b = rows_of(self.bufs.b.as_ref(), self.b.as_ref(), q0, w, n2);
        let start = Instant::now();
        // Uᵀ B_Q, every row's columns at once.
        gpu.gemm(
            OP_T,
            OP_N,
            i,
            int(n * w),
            i,
            1.0,
            &u,
            i,
            &b,
            i,
            0.0,
            &mut self.x,
            i,
        )?;
        // B_Q U, a gemm an aux row.
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            i,
            i,
            i,
            1.0,
            &b,
            i,
            i64::from(i2),
            &u,
            i,
            0,
            1.0,
            &mut self.x,
            i,
            i64::from(i2),
            int(w),
        )?;
        // B^[x]_Q, (Q, pr) to (pr, Q): a transpose by an identity.
        for t in (0..w).step_by(TILE) {
            let wide = int(TILE.min(w - t));
            let from = part(&self.bufs.fixed, q0 + t, q * n2 - q0 - t);
            let to = &mut part_mut(&mut self.x, t * n2, (w - t) * n2);
            gpu.gemm(
                OP_T,
                OP_N,
                i2,
                wide,
                wide,
                1.0,
                &from,
                int(q),
                &self.identity,
                int(TILE),
                1.0,
                to,
                i2,
            )?;
        }
        // The store's rows: a run of a column's elements for every Q a copy.
        let [n_oo, n_vo, n_vv] = self.case.sizes.rows();
        let (at_vo, at_vv) = (w * n_oo, w * (n_oo + n_vo));
        let x = &self.x;
        let packed = &mut self.packed;
        let mut run = |to: usize, ld: usize, from: usize, len: usize| {
            let total = packed.len();
            gpu.stream().copy_2d(
                &mut part_mut(packed, to, total - to),
                int(ld),
                &part(x, from, w * n2 - from),
                i2,
                int(len),
                int(w),
            )
        };
        for p in 0..o {
            run(lower_index(p, 0), n_oo, n * p, p + 1)?;
            run(at_vo + (n - o) * p, n_vo, o + n * p, n - o)?;
        }
        for a in 0..n - o {
            run(at_vv + lower_index(a, 0), n_vv, o + n * (o + a), a + 1)?;
        }
        self.meter.device += start.elapsed().as_secs_f64();
        self.finish(
            4 * w * n * n2 + 2 * n2 * w * TILE,
            2 + w.div_ceil(TILE) + n + o,
        )
    }

    /// Every batch of `first_order`'s rows into `first`; with `g3`, Γ3z of
    /// each batch onto it.
    fn first_order(
        &mut self,
        width: usize,
        first: &mut [Vec<f64>; 3],
        mut g3: Option<&mut [f64]>,
    ) -> Status {
        let case = self.case;
        let (s, n2) = (case.sizes, case.sizes.n2());
        let rows = s.rows();
        self.up(Up::Square(3), n2, |end| end.copy_from_slice(&case.u))?;
        if g3.is_some() {
            self.up(Up::Square(0), 3 * n2, |end| separable_squares(case, end))?;
        }
        for q0 in (0..s.q).step_by(width) {
            let w = width.min(s.q - q0);
            self.partner(q0, w)?;
            self.rotate(q0, w)?;
            self.down(Down::Packed, w * rows.iter().sum::<usize>(), |end| {
                let mut at = 0;
                for (block, len) in first.iter_mut().zip(rows) {
                    copy(&end[at..][..w * len], &mut block[q0 * len..][..w * len]);
                    at += w * len;
                }
            })?;
            if let Some(g3) = g3.as_deref_mut() {
                self.separable(w)?;
                let to = &mut g3[q0 * n2..][..w * n2];
                self.down(Down::Separable, w * n2, |end| {
                    (to.par_chunks_mut(n2).zip(end.par_chunks(n2)))
                        .for_each(|(t, f)| t.iter_mut().zip(f).for_each(|(t, f)| *t += f));
                })?;
            }
        }
        Ok(())
    }

    /// Γ3z of the batch whose first-order rows are in X:
    /// `Dz d_Q + D_HF dz_Q − Dz X_Q O − O X_Q Dz`.
    fn separable(&mut self, w: usize) -> Status {
        let Sizes { n, .. } = self.case.sizes;
        let (gpu, n2, o) = (self.gpu, n * n, int(self.case.sizes.n_occ()));
        let (i, i2, l2) = (int(n), int(n2), int(n2).into());
        let start = Instant::now();
        let squares = &self.squares;
        // (d, dz) against (D_HF, Dz), then (Dz, D_HF) times it.
        gpu.gemm(
            OP_T,
            OP_N,
            2,
            int(w),
            i2,
            1.0,
            &part(squares, 0, 2 * n2),
            i2,
            &self.x,
            i2,
            0.0,
            &mut self.traces,
            2,
        )?;
        gpu.gemm(
            OP_N,
            OP_N,
            i2,
            int(w),
            2,
            1.0,
            &part(squares, n2, 2 * n2),
            i2,
            &self.traces,
            2,
            0.0,
            &mut self.s,
            i2,
        )?;
        let dz = part(squares, n2, n2);
        let batch = int(w);
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            i,
            o,
            i,
            -1.0,
            &dz,
            i,
            0,
            &self.x,
            i,
            l2,
            1.0,
            &mut self.s,
            i,
            l2,
            batch,
        )?;
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            o,
            i,
            i,
            -1.0,
            &self.x,
            i,
            l2,
            &dz,
            i,
            0,
            1.0,
            &mut self.s,
            i,
            l2,
            batch,
        )?;
        self.meter.device += start.elapsed().as_secs_f64();
        let occ = self.case.sizes.n_occ();
        self.finish(8 * w * n2 + 4 * w * occ * n2, 4)
    }

    /// Y^(x) and K^x.
    fn stacks(&mut self, width: usize) -> Result<(Vec<f64>, Vec<f64>)> {
        let case = self.case;
        let Sizes { q, n, .. } = case.sizes;
        let (gpu, n2, i) = (self.gpu, n * n, int(n));
        self.up(Up::Square(3), n2, |end| end.copy_from_slice(&case.u))?;
        for q0 in (0..q).step_by(width) {
            let w = width.min(q - q0);
            self.partner(q0, w)?;
            self.relaxed(q0, w)?;
            self.up(Up::S, w * n2, |end| {
                copy(&case.s_x[q0 * n2..][..w * n2], end)
            })?;
            let start = Instant::now();
            let b = rows_of(self.bufs.b.as_ref(), self.b.as_ref(), q0, w, n2);
            let g = rows_of(self.bufs.g.as_ref(), self.g.as_ref(), q0, w, n2);
            let beta = if q0 == 0 { 0.0 } else { 1.0 };
            let (head, mut yk) = split_at_mut(&mut self.squares, 4 * n2);
            let u = part(&head, 3 * n2, n2);
            let wide = int(n * w);
            gpu.gemm(
                OP_N,
                OP_T,
                i,
                i,
                wide,
                1.0,
                &self.s,
                i,
                &b,
                i,
                beta,
                &mut part_mut(&mut yk, 0, n2),
                i,
            )?;
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                i,
                i,
                i,
                1.0,
                &b,
                i,
                int(n2).into(),
                &u,
                i,
                0,
                0.0,
                &mut self.x,
                i,
                int(n2).into(),
                int(w),
            )?;
            gpu.gemm(
                OP_N,
                OP_T,
                i,
                i,
                wide,
                1.0,
                &g,
                i,
                &self.x,
                i,
                beta,
                &mut part_mut(&mut yk, n2, n2),
                i,
            )?;
            self.meter.device += start.elapsed().as_secs_f64();
            self.finish(6 * w * n * n2, 3)?;
        }
        let (mut y, mut k) = (vec![0.0; n2], vec![0.0; n2]);
        self.down(Down::YandK, 2 * n2, |end| {
            y.copy_from_slice(&end[..n2]);
            k.copy_from_slice(&end[n2..]);
            host::blas::h_d(case, &mut y);
        })?;
        Ok((y, k))
    }
}

/// What comes down.
#[derive(Clone, Copy)]
enum Down {
    Packed,
    Separable,
    YandK,
}

/// The rows `[q0, q0 + w)` of the resident array, or the streamed batch.
fn rows_of<'a>(
    resident: Option<&'a DeviceBuf<f64>>,
    streamed: Option<&'a DeviceScratch<'_, f64>>,
    q0: usize,
    w: usize,
    n2: usize,
) -> Part<'a, f64> {
    match (resident, streamed) {
        (Some(whole), _) => part(whole, q0 * n2, w * n2),
        (None, Some(batch)) => part(batch, 0, w * n2),
        (None, None) => unreachable!("one of the two is laid out"),
    }
}

/// B's aux rows from `q0` on, whole squares, into `out`.
fn unpack_rows(case: &Case, q0: usize, out: &mut [f64]) {
    let (n, n_occ) = (case.sizes.n, case.sizes.n_occ());
    (out.par_chunks_mut(n * n).enumerate())
        .for_each(|(r, row)| today::unpack(n_occ, n, case.store(), q0 + r, row));
}

/// `[D_HF, Dz, D_HF]`, symmetric squares.
fn separable_squares(case: &Case, out: &mut [f64]) {
    let Sizes { n, f, .. } = case.sizes;
    let (n2, n_occ, v) = (n * n, case.sizes.n_occ(), case.sizes.v());
    out.fill(0.0);
    for i in 0..n_occ {
        (out[i + n * i], out[2 * n2 + i + n * i]) = (2.0, 2.0);
    }
    let dz = &mut out[n2..2 * n2];
    for (at, value) in case.z.iter().enumerate() {
        let (a, i) = (n_occ + at % v, at / v);
        (dz[a + n * i], dz[i + n * a]) = (*value, *value);
    }
    for (at, value) in case.x.iter().enumerate() {
        let (c, j) = (at % f, f + at / f);
        (dz[c + n * j], dz[j + n * c]) = (*value, *value);
    }
}

#[derive(Clone, Copy)]
struct Products;

impl Step<Alone> for Products {
    const NAME: &'static str = "products";
    type Output = Output;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Alone) -> &Slot<Output> {
        &bus.slot
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Output> {
        let (s, mode) = (shared.case.sizes, shared.mode);
        let mut device = Layout::new();
        let spans = Spans::lay(&mut device, s, mode);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.locks(std::iter::once(LockId::Gpu(0)));
        let whole = s.q * s.n2();
        let dev = |what: &str| checked(what, budget.device::<f64>(0, whole), whole);
        let len = mode.width.max(6) * s.n2();
        let end = budget.pinned(0, len);
        if end.len() < len {
            return Err(Error::allocation("the host end: past the cap"));
        }
        Ok(Output {
            bufs: Bufs {
                fixed: dev("B^[x]")?,
                b: mode.resident.then(|| dev("B")).transpose()?,
                g: mode.resident.then(|| dev("Γ3_rel")).transpose()?,
            },
            end: Some(end),
            spans: Some(spans),
            results: None,
            meters: [Meter::default(); 3],
        })
    }

    fn compute(
        out: &mut Output,
        view: &View<'_, Alone, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let Shared {
            case,
            mode,
            repeats,
            pool,
        } = view.shared();
        let gpu = held.gpu(0);
        let n2 = case.sizes.n2();
        let mut end = out.end.take().expect("made once");
        // The held arrays, off the meters: once a run, and B^[x] is the
        // slab's.
        let batch = end.len() / n2;
        for q0 in (0..case.sizes.q).step_by(batch) {
            let w = batch.min(case.sizes.q - q0);
            let len = w * n2;
            let up = |buf: &mut DeviceBuf<f64>, end| {
                let to = &mut part_mut(buf, q0 * n2, len);
                gpu.stream().upload(to, end)?.sync()
            };
            end[..len].copy_from_slice(&case.fixed[q0 * n2..][..len]);
            end = up(&mut out.bufs.fixed, end)?;
            if let Some(b) = &mut out.bufs.b {
                unpack_rows(case, q0, &mut end[..len]);
                end = up(b, end)?;
            }
            if let Some(g) = &mut out.bufs.g {
                end[..len].copy_from_slice(&case.g3_rel[q0 * n2..][..len]);
                end = up(g, end)?;
            }
        }
        let spans = out.spans.take().expect("laid out once");
        let mut work = Work {
            gpu,
            case,
            pool,
            bufs: &out.bufs,
            squares: lease.device(0, spans.squares),
            identity: lease.device(0, spans.identity),
            traces: lease.device(0, spans.traces),
            x: lease.device(0, spans.x),
            s: lease.device(0, spans.s),
            packed: lease.device(0, spans.packed),
            b: spans.b.map(|b| lease.device(0, b)),
            g: spans.g.map(|g| lease.device(0, g)),
            end: Some(end),
            meter: Meter::default(),
        };
        work.up(Up::Identity, TILE * TILE, |end| {
            end.fill(0.0);
            end.iter_mut().step_by(TILE + 1).for_each(|x| *x = 1.0);
        })?;
        let width = mode.width;
        let mut found = Results::zeroed(case);
        // One coordinate untimed: the BLAS's first use.
        for turn in 0..=*repeats {
            found.g3_beta.copy_from_slice(&case.g3_beta);
            let mut meters = [Meter::default(); 3];
            work.meter = Meter::default();
            work.first_order(width, &mut found.first, None)?;
            let start = Instant::now();
            found.h_x = host::blas::h_x(case);
            work.meter.host += start.elapsed().as_secs_f64();
            meters[0] = std::mem::take(&mut work.meter);
            work.first_order(width, &mut found.first, Some(&mut found.g3_beta))?;
            meters[1] = std::mem::take(&mut work.meter);
            (found.y, found.k_x) = work.stacks(width)?;
            meters[2] = std::mem::take(&mut work.meter);
            if turn > 0 {
                for (sum, m) in out.meters.iter_mut().zip(meters) {
                    sum.add(&m, 1.0 / *repeats as f64);
                }
            }
        }
        out.results = Some(found);
        Ok(())
    }

    fn load(
        _: &mut Output,
        _: &View<'_, Alone, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("a prototype's bus loads no step")
    }

    fn write(
        _: &Output,
        _: &View<'_, Alone, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

impl Meter {
    fn add(&mut self, m: &Self, by: f64) {
        self.flops += by * m.flops;
        self.up += by * m.up;
        self.down += by * m.down;
        self.launches += by * m.launches;
        self.host += by * m.host;
        self.transfer += by * m.transfer;
        self.device += by * m.device;
    }
}

/// `case`'s three products on gpu0 in `mode`, in a ledger of their own:
/// what they leave, and each one's meter, the mean of `repeats`
/// coordinates after one untimed.
///
/// # Errors
/// The caps', the plan's budget and its execution.
pub fn measure(
    case: &Arc<Case>,
    mode: Mode,
    repeats: usize,
    pool: &Arc<rayon::ThreadPool>,
    with: impl FnOnce(&Results, &[Meter; 3]),
) -> Status {
    fb_core_gpu::check_library().map_err(Error::config)?;
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real)?;
    let bus = Arc::new(Alone {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        shared: Shared {
            case: case.clone(),
            mode,
            repeats,
            pool: pool.clone(),
        },
        slot: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(Products);
    let plan: Plan<Alone> = dag.build(bus)?;
    let executor = Executor::new(1);
    plan.budget(&executor)?;
    plan.execute(&executor)?;
    let out = plan.output(Products);
    with(out.results.as_ref().expect("computed"), &out.meters);
    Ok(())
}
