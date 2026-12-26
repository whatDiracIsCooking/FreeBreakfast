//! The class walks' two bus loops at the L-RSB step's tiles (#7162), each as
//! `fb_mcscf::nevpt2::integrals` has it against one whose bus runs beside
//! the kernels, in one process. `README.md` is the page.
//!
//! - **The fetch** (`Stage::fetch`): a run of B's host rows up into a device
//!   slot by `Stream::upload_2d`, and a wait for it. Ahead, the next tile's
//!   run goes up on a side stream into a free slot while this tile's product
//!   runs.
//! - **The drain** (`StreamedBars::drain`): the bar slot down into the pinned
//!   end, a wait, and the host's add onto Λ's rows. Beside, the walk goes on
//!   in a spare slot, the full one comes down on a side stream, and the host
//!   adds it at the next drain, while the products it has queued run.
//!
//! The tile loop and its gemms are `build`'s and `reverse`'s, call for call,
//! for two classes: Sijrs (both operands B_cv, a batch of 2 rows) and Srsi's
//! transposed half (B_va resident, B_vc's rows, a batch of 18).
//!
//! ```text
//! bash -c '. devtools/lib.sh && with_gpu_card cuda \
//!     experimental/step_overlap/target/release/fb-step-overlap time'
//! ```
//! `time` is the timed pass, `check` the NaN pass and its planted faults,
//! and no argument both.

#![allow(
    clippy::disallowed_methods,
    reason = "a harness waits on its streams to time each loop: it is not a step's body"
)]

use std::ops::Range;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger, PinnedBuf};
use fb_core_gpu::device::{
    DeviceSlice, ForkStream, GpuResources, OP_N, OP_T, Pending, Stream, part, part_mut,
};

// The L-RSB geometry at CAS(10,10), cc-pVDZ / cc-pVDZ-JKFIT.
const Q: usize = 2578;
const CORE: usize = 88;
const ACT: usize = 10;
const VIRT: usize = 432;
const N_MO: usize = CORE + ACT + VIRT;
/// The tile cap, `fb_mcscf::nevpt2::adjoint::TILE_BYTES`: the source's
/// slots together, and the bars'.
const TILE: usize = (1 << 28) / 8;
/// Batches a loop runs.
const BATCHES: usize = 3;
/// Host threads of the fill and the comparison; the loops' own adds are one
/// thread's, the step's.
const THREADS: usize = 8;
/// The checking pass's two NaN fills of a slot. One fill lands at once, on a
/// slot whose last reader should have been waited for. Many hold the copy
/// behind them back past a kernel, so one that did not wait for it reads NaN;
/// they also hold back the next slot's refill, so they hide the first fault.
const PROMPT: usize = 1;
const LATE: usize = 400;

/// A class's loop.
#[derive(Clone, Copy, PartialEq)]
enum Class {
    /// X and Y both B_cv: the batch's rows, then a sweep of all 88.
    Sijrs,
    /// X = B_va, resident; Y = B_vc's rows forward, B_cv's backwards.
    Srsi,
}

impl Class {
    fn name(self) -> &'static str {
        match self {
            Class::Sijrs => "Sijrs",
            Class::Srsi => "Srsi",
        }
    }
    /// The batch's rows of X, X's second extent.
    fn x(self) -> (usize, usize) {
        match self {
            Class::Sijrs => (2, VIRT),
            Class::Srsi => (18, ACT),
        }
    }
    fn batch(self, b: usize) -> Range<usize> {
        let nb = self.x().0;
        let first = if self == Class::Sijrs { 40 } else { 0 };
        first + b * nb..first + (b + 1) * nb
    }
}

/// B's streamed blocks: rows of `[x][y][Q]`, and where they lie in B.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Mo {
    Cv,
    Vc,
}

impl Mo {
    fn extents(self) -> [usize; 2] {
        match self {
            Mo::Cv => [CORE, VIRT],
            Mo::Vc => [VIRT, CORE],
        }
    }
    fn line(self) -> usize {
        self.extents()[1] * Q
    }
    /// Element `(0, x, 0)` in B, `[p][q][Q]` over every orbital.
    fn at(self, x: usize) -> usize {
        match self {
            Mo::Cv => (x * N_MO + CORE + ACT) * Q,
            Mo::Vc => (CORE + ACT + x) * N_MO * Q,
        }
    }
}

/// How the tile's memory is cut. `k` seeds share the bars' tile.
#[derive(Clone, Copy, PartialEq)]
enum Cut {
    /// Today's: two source slots of a half, 2k bar slots.
    Halves,
    /// The same bytes with one more slot each: three source slots of a
    /// third, 2k + 1 bar slots.
    Thirds,
    /// Today's slots and one more of their size, from elsewhere.
    Extra,
}

impl Cut {
    /// Doubles of a source slot and of a bar slot.
    fn slots(self, k: usize) -> [usize; 2] {
        let whole = |n: usize| TILE / n / Q * Q;
        match self {
            Cut::Halves | Cut::Extra => [whole(2), whole(2) / k],
            Cut::Thirds => [whole(3), whole(2 * k + 1)],
        }
    }
    /// The rows of `m` a run may hold: `Streamed::runs_within`'s cap.
    fn run(self, k: usize, m: Mo) -> usize {
        let [s, b] = self.slots(k);
        (s.min(b) / m.line()).max(1)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Fault {
    None,
    /// A slot refilled without waiting for the kernel that reads it.
    FetchFork,
    /// A kernel that does not wait for its operand's copy.
    FetchJoin,
    /// A slot brought down without waiting for the kernel that fills it.
    DrainFork,
    /// A slot reused without waiting for its copy down.
    DrainJoin,
}

#[derive(Clone, Copy)]
struct Way {
    cut: Cut,
    /// The bus beside the kernels.
    beside: bool,
    /// NaN fills of every slot, and of the pinned end, before its reuse.
    poison: usize,
    fault: Fault,
}

/// B's rows a run at a time: `Streamed`'s stage.
struct Source<'s> {
    b: Option<PinnedBuf<f64>>,
    flying: Option<Pending<'s, PinnedBuf<f64>>>,
    /// The slot the flying run goes to, until a kernel's stream waits for it.
    unjoined: Option<usize>,
    side: &'s ForkStream,
    slots: Vec<DeviceBuf<f64>>,
    held: [Option<(Mo, Range<usize>)>; 3],
    fetched: usize,
    fetches: usize,
}

impl<'s> Source<'s> {
    fn home(&mut self) -> Result<PinnedBuf<f64>> {
        if let Some(p) = self.flying.take() {
            self.b = Some(p.sync()?);
        }
        Ok(self.b.take().expect("B is home"))
    }

    fn up<'t>(
        slot: &mut DeviceBuf<f64>,
        on: &'t Stream,
        b: PinnedBuf<f64>,
        (m, r): (Mo, &Range<usize>),
    ) -> Result<Pending<'t, PinnedBuf<f64>>> {
        let line = m.line();
        let (w, n) = (line as i32, r.len() as i32);
        let mut to = part_mut(slot, 0, r.len() * line);
        on.upload_2d(&mut to, w, (b, m.at(r.start)), (N_MO * Q) as i32, (w, n))
    }

    /// The slot holding `run`: already, or fetched into slot `k` as
    /// `Stage::fetch` does, up on the kernels' stream and waited for.
    fn fetch(
        &mut self,
        gpu: &GpuResources,
        way: Way,
        run: (Mo, &Range<usize>),
        k: usize,
    ) -> Result<usize> {
        let want = Some((run.0, run.1.clone()));
        if let Some(j) = self.held.iter().position(|h| *h == want) {
            if self.unjoined == Some(j) {
                self.unjoined = None;
                if way.fault != Fault::FetchJoin {
                    self.side.join_into(gpu.stream())?;
                }
            }
            return Ok(j);
        }
        let b = self.home()?;
        self.b = Some(Self::up(&mut self.slots[k], gpu.stream(), b, run)?.sync()?);
        self.held[k] = want;
        self.count(run);
        Ok(k)
    }

    fn count(&mut self, (m, r): (Mo, &Range<usize>)) {
        self.fetched += r.len() * m.line() * 8;
        self.fetches += 1;
    }

    /// `run` up on the side stream into slot `k`, behind every kernel
    /// enqueued so far, the last to read the slot among them. Called before
    /// this tile's own kernels, which it runs beside.
    fn ahead(
        &mut self,
        gpu: &GpuResources,
        way: Way,
        run: (Mo, &Range<usize>),
        k: usize,
    ) -> Status {
        if way.fault != Fault::FetchFork {
            self.side.fork_from(gpu.stream())?;
        }
        let b = self.home()?; // the last run's copy, long landed
        for _ in 0..way.poison {
            self.side.stream().fill(&mut self.slots[k], 0xFF)?;
        }
        self.flying = Some(Self::up(&mut self.slots[k], self.side.stream(), b, run)?);
        self.side.record_join()?;
        self.unjoined = Some(k);
        self.held[k] = Some((run.0, run.1.clone()));
        self.count(run);
        Ok(())
    }
}

/// B_cv's bar a run of rows at a time: `StreamedBars`' slot.
struct Bars<'s> {
    slots: Vec<DeviceBuf<f64>>,
    /// The slot the walk adds onto; the other is the spare.
    on: usize,
    room: usize,
    held: Option<Range<usize>>,
    end: Option<PinnedBuf<f64>>,
    flying: Option<(Pending<'s, PinnedBuf<f64>, false>, Range<usize>)>,
    joined: bool,
    side: &'s ForkStream,
    /// Λ's core rows, `[p][q][Q]`.
    lambda: Vec<f64>,
    add: Duration,
    drained: usize,
    drains: usize,
}

/// `StreamedBars::drain`'s host add, `LambdaRows::add_rows`' loop.
fn host_add(lambda: &mut [f64], down: &[f64], rows: Range<usize>) {
    let line = Mo::Cv.line();
    for (i, p) in rows.enumerate() {
        let at = Mo::Cv.at(p);
        let (to, from) = (&mut lambda[at..at + line], &down[i * line..(i + 1) * line]);
        to.iter_mut().zip(from).for_each(|(l, b)| *l += b);
    }
}

impl Bars<'_> {
    fn added(&mut self, down: &[f64], rows: Range<usize>) {
        let t = Instant::now();
        host_add(&mut self.lambda, down, rows);
        self.add += t.elapsed();
    }

    /// The run in flight, landed and added.
    fn land(&mut self, poison: bool) -> Status {
        if let Some((copy, rows)) = self.flying.take() {
            let mut down = copy.sync()?;
            self.added(&down, rows);
            if poison {
                down.fill(f64::NAN);
            }
            self.end = Some(down);
        }
        Ok(())
    }

    fn drain(&mut self, gpu: &GpuResources, way: Way) -> Status {
        let Some(rows) = self.held.take() else {
            return Ok(());
        };
        let len = rows.len() * Mo::Cv.line();
        self.drained += len * 8;
        self.drains += 1;
        if !way.beside {
            let end = self.end.take().expect("the end");
            let down = gpu
                .stream()
                .download(end, &part(&self.slots[self.on], 0, len))?
                .sync()?;
            self.added(&down, rows);
            self.end = Some(down);
            return Ok(());
        }
        // The last drain's copy landed and added: the end is free, and the
        // spare slot once the kernels' stream has waited for what the side
        // stream did to it.
        self.land(way.poison > 0)?;
        if self.joined && way.fault != Fault::DrainJoin {
            self.side.join_into(gpu.stream())?;
        }
        if way.fault != Fault::DrainFork {
            self.side.fork_from(gpu.stream())?;
        }
        let end = self.end.take().expect("the end");
        let copy = self
            .side
            .stream()
            .download(end, &part(&self.slots[self.on], 0, len))?;
        for _ in 0..way.poison {
            self.side.stream().fill(&mut self.slots[self.on], 0xFF)?;
        }
        self.side.record_join()?;
        self.joined = true;
        self.flying = Some((copy, rows));
        self.on = 1 - self.on;
        Ok(())
    }

    /// `StreamedBars::open`: a run outside the slot's rows drains it, and
    /// takes the rows from its first one on, zeroed.
    fn open(&mut self, gpu: &GpuResources, way: Way, rows: &Range<usize>) -> Result<usize> {
        if let Some(h) = &self.held
            && h.start <= rows.start
            && rows.end <= h.end
        {
            return Ok(rows.start - h.start);
        }
        self.drain(gpu, way)?;
        let held = rows.start..(rows.start + self.room).min(CORE);
        let len = held.len() * Mo::Cv.line();
        gpu.stream()
            .zero(&mut part_mut(&mut self.slots[self.on], 0, len))?;
        self.held = Some(held);
        Ok(0)
    }
}

/// What the loops read and write on the card beside the slots.
struct Card {
    /// B_cv whole, for the drain loop alone.
    cv: DeviceBuf<f64>,
    va: DeviceBuf<f64>,
    /// C̄, the same at every batch.
    c_bar: DeviceBuf<f64>,
    /// Each batch's slab.
    c: Vec<DeviceBuf<f64>>,
    /// B_va's bar.
    va_bar: DeviceBuf<f64>,
}

#[derive(Clone, Copy, PartialEq)]
enum Loop {
    /// `build`: the fetch alone.
    Fetch,
    /// `reverse` with its operands on the card: the drain alone.
    Drain,
    /// `reverse` as the walk runs it, both.
    Both,
}

impl Loop {
    fn name(self) -> &'static str {
        match self {
            Loop::Fetch => "fetch",
            Loop::Drain => "drain",
            Loop::Both => "both",
        }
    }
}

fn tiles(n: usize, w: usize) -> Vec<Range<usize>> {
    (0..n).step_by(w).map(|a| a..(a + w).min(n)).collect()
}

/// One loop over the batches, to its last copy landed and added: seconds.
fn walk(
    gpu: &GpuResources,
    (class, k, what): (Class, usize, Loop),
    way: Way,
    source: &mut Source<'_>,
    bars: &mut Bars<'_>,
    card: &mut Card,
) -> Result<f64> {
    gpu.stream().sync()?;
    source.held = [None, None, None];
    (source.fetched, source.fetches) = (0, 0);
    (bars.add, bars.drained, bars.drains) = (Duration::ZERO, 0, 0);
    bars.room = way.cut.slots(k)[1] / Mo::Cv.line();
    let start = Instant::now();
    let (nb, ny) = class.x();
    let q = Q as i32;
    let m = match (class, what) {
        (Class::Srsi, Loop::Fetch) => Mo::Vc,
        _ => Mo::Cv,
    };
    let [nz, nw] = m.extents();
    let cols = nz * nw;
    for b in 0..BATCHES {
        let xr = class.batch(b);
        let x_slot = match (class, what) {
            (Class::Sijrs, Loop::Fetch | Loop::Both) => {
                Some(source.fetch(gpu, way, (Mo::Cv, &xr), 0)?)
            }
            _ => None,
        };
        let runs = tiles(nz, way.cut.run(k, m));
        // Y's slots: every one X is not in. Srsi has its two from today's.
        let ring = match class {
            Class::Sijrs => [1, 2],
            Class::Srsi => [0, 1],
        };
        for (t, zr) in runs.iter().enumerate() {
            let y_slot = if what == Loop::Drain {
                None
            } else {
                let k = if way.beside { ring[t % 2] } else { 1 };
                let j = source.fetch(gpu, way, (m, zr), k)?;
                if way.beside
                    && let Some(next) = runs.get(t + 1)
                {
                    let free = ring[(t + 1) % 2];
                    assert_ne!(free, j, "the free slot is not this tile's");
                    source.ahead(gpu, way, (m, next), free)?;
                }
                Some(j)
            };
            let y_len = zr.len() * m.line();
            let y = match y_slot {
                Some(j) => part(&source.slots[j], 0, y_len),
                None => part(&card.cv, zr.start * m.line(), y_len),
            };
            let x_line = ny * Q;
            let x = match (class, x_slot) {
                (Class::Srsi, _) => part(&card.va, xr.start * x_line, nb * x_line),
                (_, Some(j)) => part(&source.slots[j], 0, nb * x_line),
                (_, None) => part(&card.cv, xr.start * x_line, nb * x_line),
            };
            let (tk, tz) = ((zr.len() * nw) as i32, zr.len() as i32);
            let at = zr.start * nw;
            if what == Loop::Fetch {
                let c = &mut card.c[b];
                let len = nb * ny * cols - at;
                gpu.gemm(
                    OP_T,
                    OP_N,
                    tk,
                    (nb * ny) as i32,
                    q,
                    1.0,
                    &y,
                    q,
                    &x,
                    q,
                    0.0,
                    &mut part_mut(c, at, len),
                    cols as i32,
                )?;
                continue;
            }
            let c = part(&card.c_bar, at, nb * ny * cols - at);
            {
                // X̄ += C̄ Y, over X's rows.
                let (to, from) = match class {
                    Class::Srsi => (&mut card.va_bar, xr.start),
                    Class::Sijrs => {
                        let row = bars.open(gpu, way, &xr)?;
                        (&mut bars.slots[bars.on], row)
                    }
                };
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    q,
                    ny as i32,
                    tk,
                    1.0,
                    &y,
                    q,
                    0,
                    &c,
                    cols as i32,
                    (ny * cols) as i64,
                    1.0,
                    &mut part_mut(to, from * x_line, nb * x_line),
                    q,
                    x_line as i64,
                    nb as i32,
                )?;
            }
            // Ȳ += C̄ᵀ X, over Y's rows.
            let row = bars.open(gpu, way, zr)?;
            gpu.gemm_strided_batched(
                OP_N,
                OP_T,
                q,
                nw as i32,
                (nb * ny) as i32,
                1.0,
                &x,
                q,
                0,
                &c,
                cols as i32,
                nw as i64,
                1.0,
                &mut part_mut(&mut bars.slots[bars.on], row * m.line(), y_len),
                q,
                m.line() as i64,
                tz,
            )?;
        }
    }
    bars.drain(gpu, way)?;
    bars.land(way.poison > 0)?;
    gpu.stream().sync()?;
    source.b = Some(source.home()?);
    Ok(start.elapsed().as_secs_f64())
}

/// Uniform in [-0.5, 0.5), a stream a `Q`-long column.
fn seeded(out: &mut [f64], seed: u64) {
    let len = out.len().div_ceil(THREADS).next_multiple_of(Q);
    std::thread::scope(|s| {
        for (t, piece) in out.chunks_mut(len).enumerate() {
            s.spawn(move || {
                let mut x = seed ^ (t as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                for v in piece {
                    x = x
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    *v = (x >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
                }
            });
        }
    });
}

/// Elements that differ bitwise, and the largest difference (infinite for a
/// NaN on either side).
fn against(a: &[f64], b: &[f64]) -> (usize, f64) {
    assert_eq!(a.len(), b.len());
    let len = a.len().div_ceil(THREADS).max(1);
    std::thread::scope(|s| {
        let got: Vec<_> = a
            .chunks(len)
            .zip(b.chunks(len))
            .map(|(a, b)| {
                s.spawn(move || {
                    a.iter().zip(b).fold((0usize, 0.0f64), |(n, d), (x, y)| {
                        let gap = (x - y).abs();
                        let gap = if gap.is_nan() { f64::INFINITY } else { gap };
                        (n + usize::from(x.to_bits() != y.to_bits()), d.max(gap))
                    })
                })
            })
            .collect();
        got.into_iter()
            .map(|h| h.join().expect("a comparison"))
            .fold((0, 0.0f64), |(n, d), (m, e)| (n + m, d.max(e)))
    })
}

struct Harness<'s> {
    gpu: &'s GpuResources,
    source: Source<'s>,
    bars: Bars<'s>,
    card: Card,
    /// Λ's core rows before a loop, and a pinned end to bring results down.
    start: Vec<f64>,
    end: Option<PinnedBuf<f64>>,
}

impl Harness<'_> {
    fn down(
        &mut self,
        which: impl Fn(&Card) -> &DeviceBuf<f64>,
        len: usize,
        out: &mut Vec<f64>,
    ) -> Status {
        let s = self.gpu.stream();
        let end = self.end.take().expect("the end");
        let end = s.download(end, &part(which(&self.card), 0, len))?.sync()?;
        out.extend_from_slice(&end[..len]);
        self.end = Some(end);
        Ok(())
    }

    /// One loop from the same start; its seconds and outputs.
    fn run(&mut self, at: (Class, usize, Loop), way: Way) -> Result<(f64, Vec<f64>)> {
        self.bars.lambda.copy_from_slice(&self.start);
        self.gpu.stream().zero(&mut self.card.va_bar)?;
        let begin = SystemTime::now();
        let s = walk(
            self.gpu,
            at,
            way,
            &mut self.source,
            &mut self.bars,
            &mut self.card,
        )?;
        if way.poison == 0 {
            let ns = |t: SystemTime| t.duration_since(UNIX_EPOCH).expect("an epoch").as_nanos();
            println!(
                "span\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                at.0.name(),
                at.1,
                at.2.name(),
                cut_name(way.cut),
                if way.beside { "beside" } else { "serial" },
                ns(begin),
                ns(SystemTime::now()),
            );
        }
        let mut out = Vec::new();
        if at.2 == Loop::Fetch {
            let (nb, ny) = at.0.x();
            for b in 0..BATCHES {
                self.down(|c| &c.c[b], nb * ny * CORE * VIRT, &mut out)?;
            }
        } else {
            out.extend_from_slice(&self.bars.lambda);
            self.down(|c| &c.va_bar, VIRT * ACT * Q, &mut out)?;
        }
        Ok((s, out))
    }
}

fn cut_name(c: Cut) -> &'static str {
    match c {
        Cut::Halves => "halves",
        Cut::Thirds => "thirds",
        Cut::Extra => "extra",
    }
}

/// The bound of two orders of one element's sum, `2 γ_n Σ|a||b|` with every
/// factor under a half: `n` terms and the adds of the bars onto Λ.
fn bound(at: (Class, usize, Loop)) -> f64 {
    let (nb, ny) = at.0.x();
    let n = match at.2 {
        Loop::Fetch => Q,
        // X̄: every column of Y a batch. Ȳ: every row of X a batch.
        _ => (CORE * VIRT).max(BATCHES * nb * ny) + 2 * BATCHES * CORE,
    } as f64;
    2.0 * n * (f64::EPSILON / 2.0) * (n / 4.0 + 0.5)
}

const CASES: [(Class, usize); 4] = [
    (Class::Sijrs, 1),
    (Class::Sijrs, 2),
    (Class::Srsi, 1),
    (Class::Srsi, 2),
];
const LOOPS: [Loop; 3] = [Loop::Fetch, Loop::Drain, Loop::Both];

fn plain(cut: Cut, beside: bool) -> Way {
    Way {
        cut,
        beside,
        poison: 0,
        fault: Fault::None,
    }
}

fn load() -> String {
    std::fs::read_to_string("/proc/loadavg")
        .unwrap_or_default()
        .trim()
        .to_owned()
}

fn timed(h: &mut Harness<'_>) -> Status {
    // Warm-up: every page and every kernel of the loops once.
    for class in [Class::Sijrs, Class::Srsi] {
        h.run((class, 1, Loop::Fetch), plain(Cut::Halves, false))?;
        h.run((class, 1, Loop::Both), plain(Cut::Extra, true))?;
    }
    println!("load\t{}", load());
    println!(
        "row\tclass\tk\tloop\tcut\tway\tseconds\tadd s\tfetches\tfetched B\tdrains\tdrained B\t\
         against\tdiffer\tof\tmax diff\tbound"
    );
    for (class, k) in CASES {
        for what in LOOPS {
            let at = (class, k, what);
            let mut refs: Vec<(Cut, Vec<f64>)> = Vec::new();
            for (cut, beside) in [
                (Cut::Halves, false),
                (Cut::Extra, true),
                (Cut::Thirds, false),
                (Cut::Thirds, true),
            ] {
                let (s, out) = h.run(at, plain(cut, beside))?;
                // Bitwise against the serial loop at the same tile; the
                // thirds' serial loop against today's, within the bound.
                let base = match (cut, beside) {
                    (Cut::Halves, _) => None,
                    (Cut::Thirds, true) => refs.last(),
                    _ => refs.first(),
                };
                let (name, (differ, gap)) = match base {
                    None => ("-", (0, 0.0)),
                    Some((c, r)) => (cut_name(*c), against(r, &out)),
                };
                println!(
                    "row\t{}\t{k}\t{}\t{}\t{}\t{s:.4}\t{:.4}\t{}\t{}\t{}\t{}\t{name}\t{differ}\t{}\t{gap:.2e}\t{:.1e}",
                    class.name(),
                    what.name(),
                    cut_name(cut),
                    if beside { "beside" } else { "serial" },
                    h.bars.add.as_secs_f64(),
                    h.source.fetches,
                    h.source.fetched,
                    h.bars.drains,
                    h.bars.drained,
                    out.len(),
                    bound(at),
                );
                if beside && differ != 0 {
                    return Err(Error::config("a loop beside is not bitwise the serial one"));
                }
                if gap.is_nan() || gap > bound(at) {
                    return Err(Error::config("past the sum's rounding bound"));
                }
                if !beside {
                    refs.push((cut, out));
                }
            }
        }
    }
    println!("load\t{}", load());
    Ok(())
}

fn checked(h: &mut Harness<'_>) -> Status {
    println!("check\tclass\tk\tloop\tcut\tfills\tfault\tdiffer\tverdict");
    let mut ok = true;
    let mut one = |h: &mut Harness<'_>,
                   at: (Class, usize, Loop),
                   cut,
                   (fills, fault, name): (usize, Fault, &str),
                   base: &[f64]|
     -> Status {
        let way = Way {
            cut,
            beside: true,
            poison: fills,
            fault,
        };
        let (_, out) = h.run(at, way)?;
        let (differ, _) = against(base, &out);
        let pass = (differ == 0) == (fault == Fault::None);
        ok &= pass;
        println!(
            "check\t{}\t{}\t{}\t{}\t{fills}\t{name}\t{differ}\t{}",
            at.0.name(),
            at.1,
            at.2.name(),
            cut_name(cut),
            if pass { "as it should" } else { "WRONG" },
        );
        Ok(())
    };
    for (class, k) in CASES {
        for what in LOOPS {
            for (serial, cut) in [(Cut::Halves, Cut::Extra), (Cut::Thirds, Cut::Thirds)] {
                let at = (class, k, what);
                let (_, base) = h.run(at, plain(serial, false))?;
                for fills in [PROMPT, LATE] {
                    one(h, at, cut, (fills, Fault::None, "none"), &base)?;
                }
                if class == Class::Srsi && k == 1 && cut == Cut::Extra && what != Loop::Both {
                    let faults = match what {
                        Loop::Fetch => [
                            (PROMPT, Fault::FetchFork, "fetch, no fork"),
                            (LATE, Fault::FetchJoin, "fetch, no join"),
                        ],
                        _ => [
                            (PROMPT, Fault::DrainFork, "drain, no fork"),
                            (LATE, Fault::DrainJoin, "drain, no join"),
                        ],
                    };
                    for fault in faults {
                        one(h, at, cut, fault, &base)?;
                    }
                }
            }
        }
    }
    if ok {
        Ok(())
    } else {
        Err(Error::config("a check went wrong"))
    }
}

fn device(b: &Budget<'_>, len: usize) -> Result<DeviceBuf<f64>> {
    let buf = b.device::<f64>(0, len);
    if buf.len() < len {
        return Err(Error::config(format!("no room for {len} doubles on GPU 0")));
    }
    Ok(buf)
}

fn pinned(b: &Budget<'_>, len: usize) -> Result<PinnedBuf<f64>> {
    let buf = b.pinned::<f64>(0, len);
    if buf.len() < len {
        return Err(Error::config(format!("no room for {len} pinned doubles")));
    }
    Ok(buf)
}

fn main() -> Result<()> {
    fb_core_gpu::check_library().map_err(Error::config)?;
    let mode = std::env::args().nth(1).unwrap_or_default();
    let caps = Caps::read(&[0], &[None], None, Backing::Real)?;
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let budget = ledger.budget("harness");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().expect("GPU 0");
    let (up, down) = (ForkStream::new(0), ForkStream::new(0));

    let mut b = pinned(&budget, N_MO * N_MO * Q)?;
    seeded(&mut b, 0x7162);
    let slot = Cut::Halves.slots(1)[0];
    let slab = 2 * VIRT * CORE * VIRT;
    let mut end = pinned(&budget, slab)?;
    let mut to_card =
        |len: usize, fill: &mut dyn FnMut(usize, &mut [f64])| -> Result<DeviceBuf<f64>> {
            let mut d = device(&budget, len)?;
            for at in (0..len).step_by(slab) {
                let n = slab.min(len - at);
                fill(at, &mut end[..n]);
                let p = std::mem::replace(&mut end, budget.pinned::<f64>(0, 0));
                end = gpu
                    .stream()
                    .upload(&mut part_mut(&mut d, at, n), p)?
                    .sync()?;
            }
            Ok(d)
        };
    // B_cv packed on the card, the doubles the fetch brings.
    let line = Mo::Cv.line();
    let cv = to_card(CORE * line, &mut |at, out| {
        for (i, v) in out.iter_mut().enumerate() {
            let (x, r) = ((at + i) / line, (at + i) % line);
            *v = b[Mo::Cv.at(x) + r];
        }
    })?;
    let va = to_card(VIRT * ACT * Q, &mut |_, out| seeded(out, 0xA))?;
    let c_bar = to_card(slab, &mut |_, out| seeded(out, 0xC))?;
    let card = Card {
        cv,
        va,
        c_bar,
        c: (0..BATCHES)
            .map(|_| device(&budget, slab))
            .collect::<Result<_>>()?,
        va_bar: device(&budget, VIRT * ACT * Q)?,
    };
    let source = Source {
        b: Some(b),
        flying: None,
        unjoined: None,
        side: &up,
        slots: (0..3)
            .map(|_| device(&budget, slot))
            .collect::<Result<_>>()?,
        held: [None, None, None],
        fetched: 0,
        fetches: 0,
    };
    let mut start = vec![0.0; CORE * N_MO * Q];
    seeded(&mut start, 0x1A);
    let bars = Bars {
        slots: (0..2)
            .map(|_| device(&budget, slot))
            .collect::<Result<_>>()?,
        on: 0,
        room: 0,
        held: None,
        end: Some(pinned(&budget, slot)?),
        flying: None,
        joined: false,
        side: &down,
        lambda: start.clone(),
        add: Duration::ZERO,
        drained: 0,
        drains: 0,
    };
    for k in [1, 2] {
        for cut in [Cut::Halves, Cut::Thirds] {
            let [s, bar] = cut.slots(k);
            println!(
                "slots\tk {k}\t{}\tsource {:.1} MiB\tbar {:.1} MiB\trun of B_cv {} rows\tof B_vc {}",
                cut_name(cut),
                s as f64 / 131072.0,
                bar as f64 / 131072.0,
                cut.run(k, Mo::Cv),
                cut.run(k, Mo::Vc),
            );
        }
    }
    let mut h = Harness {
        gpu: &gpu,
        source,
        bars,
        card,
        start,
        end: Some(end),
    };
    if mode != "check" {
        timed(&mut h)?;
    }
    if mode != "time" {
        checked(&mut h)?;
    }
    Ok(())
}
