//! The cross terms of a store that is its own partner over `U = X C_o`:
//! `EriManager::hessian`'s step 3 (`integrals/gpu/src/df_eri/hessian/walk.rs`
//! at 085a813ff) on one GPU, with U formed once and read by every batch, and
//! with the occupied pairs taken once.

use std::ops::Range;
use std::time::Instant;

use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceBuf, DeviceTenant, Layout, PinnedBuf, Span};
use fb_core_gpu::device::{
    GpuResources, LEFT, LOWER, NON_UNIT, OP_N, OP_T, Part, blas_extent, part, part_mut,
};
use fb_integrals::df_eri::EriDims;
use fb_integrals_sys::transpose_squares;

use crate::block::{Atom, Records};

/// Where U is between the batches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Home {
    /// Nowhere: each batch runs the kernel and the half-transform again.
    Rebuilt,
    Card,
    /// Pinned memory the copies read where it lies.
    Pinned,
    /// The heap, through one block's pinned staging.
    Heap,
}

#[derive(Clone, Copy, Debug)]
pub struct Variant {
    pub home: Home,
    /// The occupied columns a batch.
    pub columns: usize,
    /// Only the pairs `i ≥ j0` of a batch from column `j0`, those past the
    /// batch's own columns at twice the weight.
    pub once: bool,
}

impl Variant {
    /// Each batch's columns, and its rows.
    pub fn batches(&self, o: usize) -> Vec<(Range<usize>, Range<usize>)> {
        (0..o)
            .step_by(self.columns)
            .map(|j0| {
                let first = if self.once { j0 } else { 0 };
                (j0..o.min(j0 + self.columns), first..o)
            })
            .collect()
    }
}

/// The sizes the layout is cut for.
#[derive(Clone, Copy, Debug)]
pub struct Sizes {
    pub n: usize,
    pub q: usize,
    pub o: usize,
    pub n_atom: usize,
    /// The largest atom's aux functions.
    pub nb: usize,
    /// The largest launch's cells, in `i32`s.
    pub cells: usize,
}

/// A variant's regions of the device pool, and U's blocks on the host.
pub struct Regions {
    pub device: Layout,
    cf: Span<f64>,
    x: Span<f64>,
    u: Span<f64>,
    w: Span<f64>,
    v: Span<f64>,
    r: Span<f64>,
    t: Span<f64>,
    gram: Span<f64>,
    twos: Span<f64>,
    cells: Span<i32>,
}

impl Regions {
    pub fn new(s: &Sizes, v: &Variant) -> Regions {
        let (n3, mut l) = (3 * s.n_atom, Layout::new());
        let u = 3 * s.n * s.o * if v.home == Home::Card { s.q } else { s.nb };
        Regions {
            cf: l.span(s.q * s.o * v.columns),
            x: l.span(3 * s.n * s.n * s.nb),
            u: l.span(u),
            w: l.span(s.n * s.nb),
            v: l.span(n3 * s.nb * s.o * v.columns),
            r: l.span(n3 * s.q * s.o * v.columns),
            t: l.span(n3 * s.q),
            gram: l.span(2 * n3 * n3),
            twos: l.span(s.n),
            cells: l.span(s.cells),
            device: l,
        }
    }
}

/// U's blocks in the pinned home, one span an aux atom.
pub fn host_blocks(n: usize, o: usize, atoms: &[Atom]) -> (Layout, Vec<Span<f64>>) {
    let mut l = Layout::new();
    let spans = (atoms.iter())
        .map(|a| l.span(3 * n * o * a.funcs.len()))
        .collect();
    (l, spans)
}

/// What a variant reads.
pub struct Inputs<'a> {
    pub dims: &'a EriDims,
    pub aux: &'a BasisSet,
    pub orbital: &'a [Atom],
    pub atoms: &'a [Atom],
    pub records: &'a Records<'a>,
    /// gpu0's L, M¹, C_o and D.
    pub l: Part<'a, f64>,
    pub m1: Part<'a, f64>,
    pub c: Part<'a, f64>,
    pub density: Part<'a, f64>,
    /// The fitted pairs `c_ij`, `(Q, i, j)` at `Q + q (i + o j)`.
    pub store: &'a [f64],
    /// `d = 2 Σ_i c_ii`.
    pub fitted: &'a [f64],
}

/// The host's ends: the cells, a batch's columns (or any smaller array),
/// one block of U, and U whole where it is pinned or on the heap.
pub struct Ends {
    pub cells: PinnedBuf<u8>,
    pub columns: Option<PinnedBuf<f64>>,
    pub block: PinnedBuf<f64>,
    pub pinned: PinnedBuf<u8>,
    pub heap: Vec<f64>,
}

/// A stage's closings, seconds to the device's end, flops and bytes moved
/// between the host and the card.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stage {
    pub closings: usize,
    pub seconds: f64,
    pub flops: f64,
    pub bytes: f64,
}

#[derive(Clone, Default)]
pub struct Meter {
    pub stages: Vec<(&'static str, Stage)>,
    pub kernels: usize,
}

impl Meter {
    /// Ends the stage `name` begun at `start`: waits for the card.
    fn end(
        &mut self,
        gpu: &GpuResources,
        name: &'static str,
        start: Instant,
        (flops, bytes): (usize, usize),
    ) -> Status {
        gpu.stream().sync()?;
        let at = (self.stages.iter())
            .position(|s| s.0 == name)
            .unwrap_or_else(|| {
                self.stages.push((name, Stage::default()));
                self.stages.len() - 1
            });
        let s = &mut self.stages[at].1;
        s.closings += 1;
        s.seconds += start.elapsed().as_secs_f64();
        s.flops += flops as f64;
        s.bytes += bytes as f64;
        Ok(())
    }

    pub fn total(&self, of: impl Fn(&Stage) -> f64) -> f64 {
        self.stages.iter().map(|s| of(&s.1)).sum()
    }
}

fn int(n: usize) -> Result<i32> {
    blas_extent("an extent", n)
}

fn long(n: usize) -> i64 {
    i64::try_from(n).expect("a stride is an i64")
}

struct Walk<'a> {
    gpu: &'a GpuResources,
    on: &'a Inputs<'a>,
    s: Sizes,
    variant: Variant,
    cf: DeviceTenant<f64>,
    x: DeviceTenant<f64>,
    u: DeviceTenant<f64>,
    w: DeviceTenant<f64>,
    v: DeviceTenant<f64>,
    r: DeviceTenant<f64>,
    t: DeviceTenant<f64>,
    gram: DeviceTenant<f64>,
    twos: DeviceTenant<f64>,
    cells: DeviceTenant<i32>,
    meter: Meter,
}

/// `[coulomb, exchange]`, each `(3 n_atom)²`, and what the run did.
pub fn cross_terms(
    gpu: &GpuResources,
    on: &Inputs<'_>,
    s: Sizes,
    variant: Variant,
    pool: &mut DeviceBuf<u8>,
    ends: &mut Ends,
) -> Result<([Vec<f64>; 2], Meter)> {
    let regions = Regions::new(&s, &variant);
    let mut walk = Walk {
        gpu,
        on,
        s,
        variant,
        cf: pool.tenant(&regions.cf),
        x: pool.tenant(&regions.x),
        u: pool.tenant(&regions.u),
        w: pool.tenant(&regions.w),
        v: pool.tenant(&regions.v),
        r: pool.tenant(&regions.r),
        t: pool.tenant(&regions.t),
        gram: pool.tenant(&regions.gram),
        twos: pool.tenant(&regions.twos),
        cells: pool.tenant(&regions.cells),
        meter: Meter::default(),
    };
    walk.start(ends)?;
    let (_, spans) = host_blocks(s.n, s.o, on.atoms);
    if variant.home != Home::Rebuilt {
        for (atom, span) in on.atoms.iter().zip(&spans) {
            walk.form(ends, atom, 0..s.o, true)?;
            walk.keep(ends, atom, span)?;
        }
    }
    for (at, (js, rows)) in variant.batches(s.o).into_iter().enumerate() {
        walk.columns(ends, &js, &rows)?;
        for (a, atom) in on.atoms.iter().enumerate() {
            if atom.funcs.is_empty() {
                continue;
            }
            match variant.home {
                Home::Rebuilt => walk.form(ends, atom, rows.clone(), at == 0)?,
                Home::Card => {}
                Home::Pinned | Home::Heap => walk.fetch(ends, atom, &spans[a], &rows)?,
            }
            walk.contract(a, &js, &rows)?;
        }
        walk.metric(js.len() * rows.len())?;
        walk.solve(js.len() * rows.len())?;
        walk.gram(&js, &rows)?;
    }
    walk.finish(ends)
}

impl Walk<'_> {
    /// Uploads `from` into the head of `to`, a piece at a time.
    fn up(
        gpu: &GpuResources,
        from: &[f64],
        to: &mut DeviceTenant<f64>,
        end: &mut Option<PinnedBuf<f64>>,
    ) -> Status {
        let mut host = end.take().expect("the host end is home");
        let most = host.len();
        for (k, run) in from.chunks(most).enumerate() {
            host[..run.len()].copy_from_slice(run);
            let to = &mut part_mut(to, k * most, run.len());
            host = gpu.stream().upload(to, host)?.sync()?;
        }
        *end = Some(host);
        Ok(())
    }

    /// The twos up, and t and the Gram matrices zeroed.
    fn start(&mut self, ends: &mut Ends) -> Status {
        let twos = vec![2.0; self.s.n];
        Self::up(self.gpu, &twos, &mut self.twos, &mut ends.columns)?;
        self.gpu.stream().zero(&mut self.t)?;
        self.gpu.stream().zero(&mut self.gram)
    }

    /// Where block `atom` starts in the U region.
    fn u_at(&self, atom: &Atom) -> usize {
        match self.variant.home {
            Home::Card => 3 * self.s.n * self.s.o * atom.funcs.start,
            _ => 0,
        }
    }

    /// X of `atom`, and its `U[k][m](P, i) = Σ_n X[k][m][n][P] C_ni` at `P +
    /// nb (i + |rows| (m + n k))` for the occupied orbitals `rows`; with
    /// `coulomb` g^x's rows of it too.
    fn form(&mut self, ends: &mut Ends, atom: &Atom, rows: Range<usize>, coulomb: bool) -> Status {
        let (gpu, n, nb) = (self.gpu, self.s.n, atom.funcs.len());
        if nb == 0 {
            return Ok(());
        }
        let start = Instant::now();
        let kernels = self.on.records.block(
            gpu.stream(),
            (self.on.dims, self.on.aux),
            atom,
            &mut ends.cells,
            &mut self.cells,
            &mut self.x,
        )?;
        self.meter.kernels += kernels;
        self.meter.end(gpu, "X", start, (0, 0))?;
        let start = Instant::now();
        let squares = &mut part_mut(&mut self.x, 0, 3 * n * n * nb);
        transpose_squares(gpu.stream(), (3, n, nb), squares)?;
        self.meter.end(gpu, "X^T", start, (0, 0))?;
        if coulomb {
            self.coulomb(atom)?;
        }
        let start = Instant::now();
        let (o, u0) = (rows.len(), self.u_at(atom));
        for k in 0..3 {
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                int(nb)?,
                int(o)?,
                int(n)?,
                1.0,
                &part(&self.x, k * n * n * nb, n * n * nb),
                int(nb * n)?,
                long(nb),
                &part(&self.on.c, n * rows.start, n * o),
                int(n)?,
                0,
                0.0,
                &mut part_mut(&mut self.u, u0 + k * n * nb * o, n * nb * o),
                int(nb)?,
                long(nb * o),
                int(n)?,
            )?;
        }
        self.meter.end(gpu, "X C_o", start, (6 * nb * n * n * o, 0))
    }

    /// `g^x = Σ_mn ∂(mn|P)/∂x D_mn` on `atom`'s rows into t.
    fn coulomb(&mut self, atom: &Atom) -> Status {
        let (gpu, n, q, nb) = (self.gpu, self.s.n, self.s.q, atom.funcs.len());
        let (ni, nbi) = (int(n)?, int(nb)?);
        let start = Instant::now();
        for k in 0..3 {
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                nbi,
                1,
                ni,
                1.0,
                &part(&self.x, k * n * n * nb, n * n * nb),
                int(nb * n)?,
                long(nb),
                &self.on.density,
                ni,
                long(n),
                0.0,
                &mut self.w,
                nbi,
                long(nb),
                ni,
            )?;
            for (a, m) in self.on.orbital.iter().enumerate() {
                let m = &m.funcs;
                let mut out = part_mut(&mut self.t, (3 * a + k) * q + atom.funcs.start, nb);
                let own = self.on.atoms[a].funcs == atom.funcs;
                for (rows, sign) in [(m.clone(), -1.0), (if own { 0..n } else { 0..0 }, 1.0)] {
                    if !rows.is_empty() {
                        gpu.gemv(
                            OP_N,
                            nbi,
                            int(rows.len())?,
                            sign,
                            &part(&self.w, nb * rows.start, nb * rows.len()),
                            nbi,
                            &part(&self.twos, 0, rows.len()),
                            1.0,
                            &mut out,
                        )?;
                    }
                }
            }
        }
        self.meter.end(gpu, "g^x", start, (6 * nb * n * n, 0))
    }

    /// Block `atom` of U from its slot to its home.
    fn keep(&mut self, ends: &mut Ends, atom: &Atom, span: &Span<f64>) -> Status {
        let len = 3 * self.s.n * self.s.o * atom.funcs.len();
        if self.variant.home == Home::Card || len == 0 {
            return Ok(());
        }
        let start = Instant::now();
        let from = part(&self.u, 0, len);
        if self.variant.home == Home::Pinned {
            let home = ends.pinned.tenant(span);
            drop(self.gpu.stream().download(home, &from)?.sync()?);
        } else {
            let end = ends.block.tenant(&whole(len));
            let end = self.gpu.stream().download(end, &from)?.sync()?;
            let at = 3 * self.s.n * self.s.o * atom.funcs.start;
            ends.heap[at..][..len].copy_from_slice(&end[..len]);
        }
        self.meter.end(self.gpu, "U down", start, (0, 8 * len))
    }

    /// Block `atom` of U at the rows `rows` from its home to the slot.
    fn fetch(
        &mut self,
        ends: &mut Ends,
        atom: &Atom,
        span: &Span<f64>,
        rows: &Range<usize>,
    ) -> Status {
        let (n, o, nb) = (self.s.n, self.s.o, atom.funcs.len());
        let (run, pitch) = (nb * rows.len(), nb * o);
        let start = Instant::now();
        let stream = self.gpu.stream();
        if self.variant.home == Home::Pinned {
            let from = (ends.pinned.tenant(span), nb * rows.start);
            let shape = (int(run)?, int(3 * n)?);
            drop(
                stream
                    .upload_2d(&mut self.u, int(run)?, from, int(pitch)?, shape)?
                    .sync()?,
            );
        } else {
            let mut end = ends.block.tenant(&whole(3 * n * run));
            let from = &ends.heap[3 * n * o * atom.funcs.start..][..3 * n * pitch];
            for (to, from) in end.chunks_mut(run).zip(from.chunks(pitch)) {
                to.copy_from_slice(&from[nb * rows.start..][..run]);
            }
            let to = &mut part_mut(&mut self.u, 0, 3 * n * run);
            drop(stream.upload(to, end)?.sync()?);
        }
        self.meter.end(self.gpu, "U up", start, (0, 24 * n * run))
    }

    /// The store's pairs `rows × js` up, `(Q, i, j)` packed.
    fn columns(&mut self, ends: &mut Ends, js: &Range<usize>, rows: &Range<usize>) -> Status {
        let (q, o) = (self.s.q, self.s.o);
        let start = Instant::now();
        let mut end = ends.columns.take().expect("the host end is home");
        let run = q * rows.len();
        for (to, j) in end.chunks_mut(run).zip(js.clone()) {
            to.copy_from_slice(&self.on.store[q * (rows.start + o * j)..][..run]);
        }
        let len = run * js.len();
        let to = &mut part_mut(&mut self.cf, 0, len);
        ends.columns = Some(self.gpu.stream().upload(to, end)?.sync()?);
        self.meter.end(self.gpu, "columns up", start, (0, 8 * len))
    }

    /// `T^x_ij` of every coordinate on block `b`'s rows into r, from U alone:
    /// at every other atom A `−Σ_{m on A} (U_j C_mi + U_i C_mj)`, and at the
    /// block's own the others' negated sum.
    fn contract(&mut self, b: usize, js: &Range<usize>, rows: &Range<usize>) -> Status {
        let gpu = self.gpu;
        let (n, q, o) = (self.s.n, self.s.q, self.s.o);
        let (n3, atom) = (3 * self.s.n_atom, &self.on.atoms[b]);
        let (nb, p0) = (atom.funcs.len(), atom.funcs.start);
        let (ob, jb) = (rows.len(), js.len());
        // The slot's rows: every orbital on the card, else the batch's.
        let (held, first) = match self.variant.home {
            Home::Card => (o, 0),
            _ => (ob, rows.start),
        };
        let u0 = self.u_at(atom);
        let start = Instant::now();
        let mut flops = 0;
        let v_len = nb * ob * jb * n3;
        gpu.stream().zero(&mut part_mut(&mut self.v, 0, v_len))?;
        for k in 0..3 {
            for (a, m) in self.on.orbital.iter().enumerate() {
                let m = &m.funcs;
                if a == b || m.is_empty() {
                    continue;
                }
                let (wa, ld) = (m.len(), nb * held);
                let at = u0 + ld * (m.start + n * k);
                let to = nb * ob * jb * (3 * a + k);
                let run = ld * wa;
                let (uj, ui) = (nb * (js.start - first), nb * (rows.start - first));
                let (ci, cj) = (m.start + n * rows.start, m.start + n * js.start);
                // U_j of the batch's columns against C of its rows.
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    int(nb)?,
                    int(ob)?,
                    int(wa)?,
                    -1.0,
                    &part(&self.u, at + uj, run - uj),
                    int(ld)?,
                    long(nb),
                    &part(&self.on.c, ci, n * o - ci),
                    int(n)?,
                    0,
                    0.0,
                    &mut part_mut(&mut self.v, to, nb * ob * jb),
                    int(nb)?,
                    long(nb * ob),
                    int(jb)?,
                )?;
                // U_i of its rows against C of its columns.
                gpu.gemm(
                    OP_N,
                    OP_N,
                    int(nb * ob)?,
                    int(jb)?,
                    int(wa)?,
                    -1.0,
                    &part(&self.u, at + ui, run - ui),
                    int(ld)?,
                    &part(&self.on.c, cj, n * o - cj),
                    int(n)?,
                    1.0,
                    &mut part_mut(&mut self.v, to, nb * ob * jb),
                    int(nb * ob)?,
                )?;
                flops += 4 * nb * ob * jb * wa;
            }
        }
        let (qoj, cols) = (q * ob * jb, n3 * ob * jb);
        gpu.stream().copy_2d(
            &mut part_mut(&mut self.r, p0, n3 * qoj - p0),
            int(q)?,
            &part(&self.v, 0, nb * cols),
            int(nb)?,
            int(nb)?,
            int(cols)?,
        )?;
        let own = 3 * b * qoj + p0;
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            int(nb)?,
            1,
            int(self.s.n_atom)?,
            -0.5,
            &part(&self.v, 0, nb * cols),
            int(3 * nb * ob * jb)?,
            long(nb),
            &part(&self.twos, 0, self.s.n_atom),
            int(self.s.n_atom)?,
            0,
            0.0,
            &mut part_mut(&mut self.r, own, n3 * qoj - own),
            int(q)?,
            long(q),
            int(3 * ob * jb)?,
        )?;
        flops += 2 * nb * cols;
        self.meter.end(gpu, "Y", start, (flops, 0))
    }

    /// Subtracts `M^x c` from r's `pairs` pairs of every coordinate.
    fn metric(&mut self, pairs: usize) -> Status {
        let (gpu, q) = (self.gpu, self.s.q);
        let start = Instant::now();
        metric(gpu, self.on, (&self.cf, &mut self.r), (q, pairs))?;
        self.meter.end(gpu, "M^x", start, (12 * q * q * pairs, 0))
    }

    fn solve(&mut self, pairs: usize) -> Status {
        let (gpu, q, cols) = (self.gpu, self.s.q, 3 * self.s.n_atom * pairs);
        let start = Instant::now();
        solve(gpu, &self.on.l, &mut self.r, (q, cols))?;
        self.meter.end(gpu, "trsm", start, (q * q * cols, 0))
    }

    /// Adds `−2 Σ_ij r^x_ij · r^y_ij` of the batch's pairs into exchange's
    /// Gram matrix; where a pair stands for its mirror too, at twice that.
    fn gram(&mut self, js: &Range<usize>, rows: &Range<usize>) -> Status {
        let (gpu, q, n3) = (self.gpu, self.s.q, 3 * self.s.n_atom);
        let (ob, jb) = (rows.len(), js.len());
        let qoj = q * ob * jb;
        let start = Instant::now();
        // Runs of r's rows, each with its weight: the whole batch, or a
        // column's pairs inside the batch's square and past it.
        let mut runs = vec![(0, qoj, -2.0)];
        if self.variant.once && jb < ob {
            runs.clear();
            for j in 0..jb {
                runs.push((q * ob * j, q * jb, -2.0));
                runs.push((q * (ob * j + jb), q * (ob - jb), -4.0));
            }
        }
        for (at, len, weight) in runs {
            let rows = part(&self.r, at, n3 * qoj - at);
            gpu.gemm(
                OP_T,
                OP_N,
                int(n3)?,
                int(n3)?,
                int(len)?,
                weight,
                &rows,
                int(qoj)?,
                &rows,
                int(qoj)?,
                1.0,
                &mut part_mut(&mut self.gram, 0, n3 * n3),
                int(n3)?,
            )?;
        }
        self.meter.end(gpu, "Gram", start, (2 * n3 * n3 * qoj, 0))
    }

    /// Coulomb's `t = L⁻¹ (g^x − M^x d)` and its Gram matrix, and both down.
    fn finish(mut self, ends: &mut Ends) -> Result<([Vec<f64>; 2], Meter)> {
        let (gpu, q, n3) = (self.gpu, self.s.q, 3 * self.s.n_atom);
        let start = Instant::now();
        Self::up(gpu, self.on.fitted, &mut self.cf, &mut ends.columns)?;
        metric(gpu, self.on, (&self.cf, &mut self.t), (q, 1))?;
        solve(gpu, &self.on.l, &mut self.t, (q, n3))?;
        gpu.gemm(
            OP_T,
            OP_N,
            int(n3)?,
            int(n3)?,
            int(q)?,
            1.0,
            &self.t,
            int(q)?,
            &self.t,
            int(q)?,
            0.0,
            &mut part_mut(&mut self.gram, n3 * n3, n3 * n3),
            int(n3)?,
        )?;
        let end = ends.columns.take().expect("the host end is home");
        let end = gpu.stream().download(end, &self.gram)?.sync()?;
        let (exchange, coulomb) = end[..2 * n3 * n3].split_at(n3 * n3);
        let terms = [coulomb.to_vec(), exchange.to_vec()];
        ends.columns = Some(end);
        self.meter.end(gpu, "sums", start, (0, 0))?;
        Ok((terms, self.meter))
    }
}

/// A span of the head of a buffer.
fn whole(len: usize) -> Span<f64> {
    Layout::new().span(len)
}

/// `r^x −= M^x c` over `cols` columns c of `q` rows, a coordinate's block
/// after another in `r`: `M¹[k]`'s rows on A, and their transpose.
fn metric(
    gpu: &GpuResources,
    on: &Inputs<'_>,
    (c, r): (&DeviceTenant<f64>, &mut DeviceTenant<f64>),
    (q, cols): (usize, usize),
) -> Status {
    let (qi, wide, len) = (int(q)?, int(cols)?, q * cols);
    for (a, atom) in on.atoms.iter().enumerate() {
        let p = &atom.funcs;
        if p.is_empty() {
            continue;
        }
        for k in 0..3 {
            let m = part(&on.m1, k * q * q + p.start, q * q - p.start);
            let to = (3 * a + k) * len;
            gpu.gemm(
                OP_N,
                OP_N,
                int(p.len())?,
                wide,
                qi,
                -1.0,
                &m,
                qi,
                c,
                qi,
                1.0,
                &mut part_mut(r, to + p.start, len - p.start),
                qi,
            )?;
            gpu.gemm(
                OP_T,
                OP_N,
                qi,
                wide,
                int(p.len())?,
                -1.0,
                &m,
                qi,
                &part(c, p.start, len - p.start),
                qi,
                1.0,
                &mut part_mut(r, to, len),
                qi,
            )?;
        }
    }
    Ok(())
}

fn solve(
    gpu: &GpuResources,
    l: &Part<'_, f64>,
    r: &mut DeviceTenant<f64>,
    (q, cols): (usize, usize),
) -> Status {
    fb_recipes::trsm(
        gpu,
        LEFT,
        LOWER,
        OP_N,
        NON_UNIT,
        int(q)?,
        int(cols)?,
        1.0,
        l,
        int(q)?,
        &mut part_mut(r, 0, q * cols),
        int(q)?,
    )
}
