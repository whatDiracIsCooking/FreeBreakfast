//! `fb_ci::sigma::Sigma::apply` timed by launch group on GPU 0 (#7111), and
//! what a prototype sigma beside it needs: the seeded inputs ([`Case`]),
//! the library's sigma over them ([`with_card`], [`Card::apply`]), the
//! scopes ([`Clock`]) and the card's own rates ([`Card::gemm_rate`],
//! [`Card::copy_rate`]).
//!
//! `apply` has no seam between its launches, so [`Card::split`] walks the
//! same launches from here: the kernels are `libfb_ci_kernels.so`'s own
//! `fb_ci_gather_d` and `fb_ci_sigma_from_g`, the gemm and the zero
//! `fb-core-gpu`'s, with `apply`'s arguments in its order. Two checks tie it
//! to the library: its σ is compared with `apply`'s, and its parts' sum is
//! printed over `apply`'s own synced time (`src/bin/split.rs`).

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a harness allocates its buffers on the plain heap and waits on the stream: it is not a step's body"
)]

use fb_ci::sigma::{Layout, Sigma, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::{lower_index, triangle_len};
use fb_core::testing::Seeded;
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout as Scratch};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, Stream, launch_status, part, part_mut,
    split_at_mut, write_address,
};
use fb_core_gpu::testing::{ledger, upload};
use std::time::Instant;

pub mod singlet;

/// `fb_ci::sigma`'s cap on one chunk of D (`CHUNK_BYTES`, private there).
const CHUNK_BYTES: usize = 64 << 20;

/// The constant term, `E_core`.
const E_CORE: f64 = -7.25;

/// A CAS(n,n) singlet's seeded inputs, N_α = N_β = n / 2, fixed for each
/// `(n, roots)`.
pub struct Case {
    /// Orbitals, and electrons.
    pub n: usize,
    /// Vectors in the block.
    pub roots: usize,
    /// The one string set, for both spins.
    pub set: StringSet,
    /// `roots` unit vectors in [`Layout::Symmetric`], one after another: a
    /// vector even under the α↔β swap, as a singlet's is, is any packed
    /// triangle, so each element is a free draw.
    pub x: Vec<f64>,
    /// The one-electron operator, `n × n`.
    pub h: Vec<f64>,
    /// `(tu|vw)`, `n⁴`, with the eightfold symmetry.
    pub eri: Vec<f64>,
}

impl Case {
    /// The inputs at CAS(n,n).
    ///
    /// # Panics
    /// For an odd `n`.
    pub fn new(n: usize, roots: usize) -> Case {
        assert!(
            n.is_multiple_of(2),
            "CAS(n,n) with N_α = N_β needs an even n"
        );
        let set = StringSet::new(n, n / 2).expect("a string set");
        let mut rng = Seeded::splitmix64(0x7111_0000 + n as u64);
        let h = rng.symmetric(n);
        let p = triangle_len(n);
        let pairs = rng.symmetric(p);
        let mut eri = Vec::with_capacity(n.pow(4));
        for tu in 0..n * n {
            for vw in 0..n * n {
                let row = lower_index(tu / n, tu % n);
                eri.push(pairs[row * p + lower_index(vw / n, vw % n)]);
            }
        }
        let dim = triangle_len(set.count());
        let mut x = rng.uniform(dim * roots);
        for v in x.chunks_mut(dim) {
            let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
            v.iter_mut().for_each(|a| *a /= norm);
        }
        Case {
            n,
            roots,
            set,
            x,
            h,
            eri,
        }
    }

    /// One vector's elements, `m (m + 1) / 2` of m strings.
    pub fn dim(&self) -> usize {
        triangle_len(self.set.count())
    }

    /// The orbital pairs, `P = n (n + 1) / 2`: D's columns.
    pub fn pairs(&self) -> usize {
        triangle_len(self.n)
    }

    /// The rows of one chunk of D, `Sigma::apply`'s.
    pub fn chunk(&self) -> usize {
        (CHUNK_BYTES / (8 * self.pairs())).clamp(1, self.dim())
    }

    /// The gemm's right factor as `Sigma::set_integrals` writes it (its
    /// table is private): `P × (P + 1)` column-major, `½ (tu|vw)` and last
    /// `k_vw = h_vw − ½ Σ_u (vu|uw)`.
    fn contraction(&self) -> Vec<f64> {
        let (n, p) = (self.n, self.pairs());
        let at = |t: usize, u: usize, v: usize, w: usize| self.eri[((t * n + u) * n + v) * n + w];
        let mut m = vec![0.0; p * (p + 1)];
        for v in 0..n {
            for w in 0..=v {
                let row = lower_index(v, w);
                for t in 0..n {
                    for u in 0..=t {
                        m[lower_index(t, u) * p + row] = 0.5 * at(t, u, v, w);
                    }
                }
                let sum: f64 = (0..n).map(|u| at(v, u, u, w)).sum();
                m[p * p + row] = self.h[v * n + w] - 0.5 * sum;
            }
        }
        m
    }
}

/// A launch group of the sigma.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// `G = D [½ (tu|vw) | k]`, a chunk of rows each.
    Gemm,
    /// D from c, `fb_ci_gather_d`, a chunk each.
    Gather,
    /// σ from G, `fb_ci_sigma_from_g`, one a vector. It puts G back onto
    /// the determinants, the scatter's half of the product, and is itself
    /// written as a gather: a thread owns its σ element and reads G.
    Scatter,
    /// Everything else: D zeroed, a chunk each.
    Zero,
}

/// Every [`Part`], in the table's order.
pub const PARTS: [Part; 4] = [Part::Gemm, Part::Gather, Part::Scatter, Part::Zero];

/// Synced seconds and enqueues by [`Part`], on one stream.
pub struct Clock<'s> {
    stream: &'s Stream,
    /// Seconds, in [`PARTS`]' order.
    pub seconds: [f64; 4],
    /// Enqueues, in [`PARTS`]' order.
    pub launches: [usize; 4],
}

impl<'s> Clock<'s> {
    /// A clock at zero, `stream` drained.
    ///
    /// # Errors
    /// A fault of what the stream held.
    pub fn new(stream: &'s Stream) -> Result<Clock<'s>> {
        stream.sync()?;
        Ok(Clock {
            stream,
            seconds: [0.0; 4],
            launches: [0; 4],
        })
    }

    /// `call`, one enqueue of `what`, and the drain after it. The stream is
    /// empty when the scope opens: every scope ends in a drain.
    ///
    /// # Errors
    /// `call`'s, or a fault the drain surfaces.
    pub fn time(&mut self, what: Part, call: impl FnOnce() -> Status) -> Status {
        let start = Instant::now();
        call()?;
        self.stream.sync()?;
        self.seconds[what as usize] += start.elapsed().as_secs_f64();
        self.launches[what as usize] += 1;
        Ok(())
    }
}

/// The bytes one sigma's threads load and store, all its vectors, by what
/// they touch.
pub struct Bytes {
    /// The gemm's operands, each once: D and the contraction read, G written.
    pub gemm: usize,
    /// The gather's on c and D: a load of c, and a load and a store of D,
    /// a link.
    pub gather: usize,
    /// The scatter's on G, c and σ: a load of G a link, and a row's own G,
    /// c and σ.
    pub scatter: usize,
    /// The zero's stores of D.
    pub zero: usize,
    /// The replacement lists' words the two gathers load, eight bytes a
    /// link each.
    pub lists: usize,
}

/// GPU 0 with one [`Case`] on it: the library's sigma, its integrals set.
pub struct Card<'a> {
    /// GPU 0's resources, locked: its stream and BLAS.
    pub gpu: &'a GpuResources,
    /// The budget every buffer is charged to.
    pub budget: &'a Budget<'a>,
    /// The inputs.
    pub case: &'a Case,
    /// The string set's device copy, both spins'.
    pub strings: &'a DeviceStringSet<'a>,
    /// The block of vectors, [`Case::x`].
    pub x: DeviceBuf<f64>,
    /// The doubles of scratch `Sigma::apply` takes: G whole and a chunk of D.
    pub scratch_len: usize,
    sigma: &'a Sigma<'a>,
    contraction: DeviceBuf<f64>,
}

/// Runs `f` on GPU 0 over `case`, the libraries checked first.
///
/// # Errors
/// `f`'s, or a failed copy.
///
/// # Panics
/// A library that fails its load check, or a ledger that cannot be made:
/// the harness cannot start.
pub fn with_card<R>(case: &Case, f: impl FnOnce(&Card<'_>) -> Result<R>) -> Result<R> {
    fb_ci::check_library().expect("libfb_ci_kernels");
    fb_core_gpu::check_library().expect("libfb_core_kernels");
    let mut layout = Scratch::new();
    let span = layout.span(DeviceStringSet::staging_len(&case.set));
    let spans = SigmaSpans::new(&mut layout, &case.set, &case.set)?;
    let scratch_len = spans.scratch_len(Layout::Symmetric);
    let tables = ledger(&[0])?;
    tables
        .budget("tables")
        .scratch(0, Kind::Device, layout.bytes());
    tables.finish(&["tables"], &[vec![]]).expect("the tables");
    let lease = tables.lease("tables");
    let work = ledger(&[0])?;
    let budget = work.budget("harness");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().expect("GPU 0");
    let stream = gpu.stream();
    let mut strings = DeviceStringSet::new(lease.device(0, span), &case.set);
    let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(&case.set));
    drop(strings.upload(stream, &case.set, staging)?.sync()?);
    let mut sigma = spans.carve(&lease, 0);
    let staging = budget.pinned::<f64>(0, sigma.staging_len());
    drop(
        sigma
            .set_integrals(stream, E_CORE, &case.h, &case.eri, staging)?
            .sync()?,
    );
    f(&Card {
        gpu: &gpu,
        budget: &budget,
        case,
        strings: &strings,
        x: upload(&budget, 0, stream, &case.x)?,
        scratch_len,
        sigma: &sigma,
        contraction: upload(&budget, 0, stream, &case.contraction())?,
    })
}

impl Card<'_> {
    /// `len` doubles on the device, unset.
    pub fn device(&self, len: usize) -> DeviceBuf<f64> {
        self.budget.device::<f64>(0, len)
    }

    /// `call`'s synced wall time in seconds, the stream drained before.
    ///
    /// # Errors
    /// `call`'s, or a fault a drain surfaces.
    pub fn timed(&self, call: impl FnOnce() -> Status) -> Result<f64> {
        self.gpu.stream().sync()?;
        let start = Instant::now();
        call()?;
        self.gpu.stream().sync()?;
        Ok(start.elapsed().as_secs_f64())
    }

    /// The library's sigma, `Y = H X` over the block, enqueued.
    ///
    /// # Errors
    /// `Sigma::apply`'s.
    pub fn apply(&self, y: &mut DeviceBuf<f64>, scratch: &mut DeviceBuf<f64>) -> Status {
        self.sigma.apply(
            self.gpu,
            self.strings,
            self.strings,
            Layout::Symmetric,
            &self.x,
            y,
            scratch,
        )
    }

    /// [`Card::apply`]'s launches with its arguments in its order, a scope
    /// of `clock` around each.
    ///
    /// # Errors
    /// The failure of an enqueue, a launch or the gemm.
    pub fn split(
        &self,
        y: &mut DeviceBuf<f64>,
        scratch: &mut DeviceBuf<f64>,
        clock: &mut Clock<'_>,
    ) -> Status {
        let (rows, p, chunk) = (self.case.dim(), self.case.pairs(), self.case.chunk());
        let stream = self.gpu.stream();
        let (mut g, mut d) = split_at_mut(scratch, rows * (p + 1));
        for j in 0..self.case.roots {
            let xj = part(&self.x, j * rows, rows);
            let mut yj = part_mut(y, j * rows, rows);
            for begin in (0..rows).step_by(chunk) {
                let count = chunk.min(rows - begin);
                let mut dc = part_mut(&mut d, 0, count * p);
                clock.time(Part::Zero, || stream.zero(&mut dc))?;
                clock.time(Part::Gather, || self.gather_d(begin, count, &xj, &mut dc))?;
                let mut gc = part_mut(&mut g, begin, rows * p + count);
                clock.time(Part::Gemm, || {
                    self.gpu.gemm(
                        OP_N,
                        OP_N,
                        count as i32,
                        (p + 1) as i32,
                        p as i32,
                        1.0,
                        &dc,
                        count as i32,
                        &self.contraction,
                        p as i32,
                        0.0,
                        &mut gc,
                        rows as i32,
                    )
                })?;
            }
            clock.time(Part::Scatter, || self.sigma_from_g(&xj, &g, &mut yj))?;
        }
        Ok(())
    }

    /// The set's strings and its links a string, as the kernels take them.
    fn shape(&self) -> (i32, i32) {
        let (m, words) = (
            self.strings.strings().len(),
            self.strings.replacements().len(),
        );
        (m as i32, (words / m) as i32)
    }

    /// `fb_ci::launch::sigma::gather_d` (crate-private) of the triangle's
    /// rows `[begin, begin + count)`, unscaled.
    fn gather_d(
        &self,
        begin: usize,
        count: usize,
        c: &impl DeviceSlice<f64>,
        d: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        assert!(begin + count <= self.case.dim() && c.len() >= self.case.dim());
        assert!(d.len() >= count * self.case.pairs());
        let ((m, per), links) = (self.shape(), self.strings.replacements());
        let (links, d) = (
            links.as_ptr().on(self.gpu.stream()),
            write_address(d, self.gpu.stream()),
        );
        // SAFETY: `c` holds the vector and `d` the rows' D (the asserts);
        // the links are the live device copy of the set the counts are of;
        // `d` has no other user until the work enqueued here finishes.
        launch_status("fb_ci_gather_d", || unsafe {
            fb_ci::fb_ci_gather_d(
                self.gpu.stream().raw(),
                true,
                self.case.n as i32,
                m,
                m,
                links,
                per,
                links,
                per,
                std::ptr::null(),
                begin as i32,
                count as i32,
                false,
                c.as_ptr().on(self.gpu.stream()),
                d,
            )
        })
    }

    /// `fb_ci::launch::sigma::sigma_from_g` (crate-private) of the triangle.
    fn sigma_from_g(
        &self,
        c: &impl DeviceSlice<f64>,
        g: &impl DeviceSlice<f64>,
        sigma: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let rows = self.case.dim();
        assert!(c.len() >= rows && sigma.len() >= rows);
        assert!(g.len() >= rows * (self.case.pairs() + 1));
        let ((m, per), links) = (self.shape(), self.strings.replacements());
        let (links, sigma) = (
            links.as_ptr().on(self.gpu.stream()),
            write_address(sigma, self.gpu.stream()),
        );
        // SAFETY: `c`, `g` and `sigma` hold every row (the asserts); the
        // links are as in `gather_d`; `sigma` has no other user until the
        // work enqueued here finishes.
        launch_status("fb_ci_sigma_from_g", || unsafe {
            fb_ci::fb_ci_sigma_from_g(
                self.gpu.stream().raw(),
                true,
                self.case.n as i32,
                m,
                m,
                links,
                per,
                links,
                per,
                std::ptr::null(),
                E_CORE,
                c.as_ptr().on(self.gpu.stream()),
                g.as_ptr().on(self.gpu.stream()),
                sigma,
            )
        })
    }

    /// The gemms' flops, `2 rows P (P + 1)` a vector.
    pub fn flops(&self) -> usize {
        2 * self.case.dim() * self.case.pairs() * (self.case.pairs() + 1) * self.case.roots
    }

    /// The sigma's bytes. Every link of a CAS's set is
    /// valid, so a row walks its α and its β string's whole lists.
    pub fn bytes(&self) -> Bytes {
        let vectors = self.case.roots * self.case.dim();
        let links = vectors * 2 * self.shape().1 as usize;
        let (p, chunks) = (
            self.case.pairs(),
            self.case.dim().div_ceil(self.case.chunk()),
        );
        Bytes {
            gemm: 8 * (vectors * (2 * p + 1) + self.case.roots * chunks * p * (p + 1)),
            gather: links * 24,
            scatter: links * 8 + vectors * 24,
            zero: vectors * self.case.pairs() * 8,
            lists: links * 16,
        }
    }

    /// The card's `Dgemm` of `m × k` by `k × n` in flop/s: `calls` enqueued
    /// back to back under one drain, after one untimed call, on seeded
    /// factors of its own at tight leading dimensions.
    ///
    /// # Errors
    /// A copy's or the gemm's.
    pub fn gemm_rate(&self, m: usize, n: usize, k: usize, calls: usize) -> Result<f64> {
        let mut rng = Seeded::splitmix64(0x6e33);
        let a = upload(self.budget, 0, self.gpu.stream(), &rng.uniform(m * k))?;
        let b = upload(self.budget, 0, self.gpu.stream(), &rng.uniform(k * n))?;
        let mut c = self.device(m * n);
        let (m, n, k) = (m as i32, n as i32, k as i32);
        let mut call = || {
            self.gpu
                .gemm(OP_N, OP_N, m, n, k, 1.0, &a, m, &b, k, 0.0, &mut c, m)
        };
        call()?;
        let seconds = self.timed(|| (0..calls).try_for_each(|_| call()))?;
        Ok(2.0 * f64::from(m) * f64::from(n) * f64::from(k) * calls as f64 / seconds)
    }

    /// The card's device-to-device copy in bytes/s, the bytes read and the
    /// bytes written both counted: `calls` copies of `len` doubles back to
    /// back under one drain, after one untimed copy.
    ///
    /// # Errors
    /// A copy's.
    pub fn copy_rate(&self, len: usize, calls: usize) -> Result<f64> {
        let (mut from, mut to) = (self.device(len), self.device(len));
        let stream = self.gpu.stream();
        stream.zero(&mut from)?;
        stream.copy_device(&mut to, &from)?;
        let seconds =
            self.timed(|| (0..calls).try_for_each(|_| stream.copy_device(&mut to, &from)))?;
        Ok((2 * 8 * len * calls) as f64 / seconds)
    }
}

/// The middle of `values`, sorted: a sample's timing.
pub fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}
