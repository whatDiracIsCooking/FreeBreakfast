//! The walks' bars drain as a device add (#5417): Srsi's and Sijrs'
//! drains at a frame's shapes, today's path against Λ's rows held on gpu0,
//! in one process.
//!
//! Today `StreamedBars::drain` (`fb_mcscf::nevpt2::integrals`) downloads a
//! bar slot, B_cv's or B_vc's run of rows, through the pinned host end
//! (the "drain less its scatter: download and waits" row of
//! `experimental/step_redundancy/walks.md`) and adds it onto Λ's host rows
//! in a host loop (the "scatter" row). Srsi's walk drains B_vc's slot
//! (its pair is `[Vc, Va]`, Va resident), Sijrs' B_cv's (`[Cv, Cv]`).
//!
//! Here Λ's rows those drains write, its core rows `p < n_core` over every
//! `r` (the cv corner and the vc corner folded onto it), are held twice,
//! on the host and on gpu0, from one seeded start, one copy a seed. Each
//! drain is played onto both from the same device slot:
//!
//! - **host**: the slot down into the pinned end and synced (timed as the
//!   drain's wait), then production's own scatter loop (timed as the
//!   scatter);
//! - **device**: one `GpuResources::gemm_strided_batched` with beta 1
//!   against an identity, onto Λ's device rows: B_cv's run as a batch over
//!   its rows of one `n_virt n_aux` column each, B_vc's as a batch over its
//!   core index of an `n_aux × run` block (B_vc's `(r, i)` lies at B_cv's
//!   `(i, r)`, so a core index's columns are the run's r, `n_aux` apart, a
//!   block that is contiguous in Λ). A product by 1 and adds of exact
//!   zeros are exact, so each element is the host's one rounded add. The
//!   enqueue and a sync after it are timed apart.
//!
//! The drains are regenerated, not captured: at each class's count of the
//! L-RSB (or decapentaene) step's walks (`walks.md`), dealt round the three
//! seeds, each seed's slot sweeping its block's first-orbital rows a slot's
//! run at a time (`StreamedBars::open`'s run: the slot's rows from a run's
//! start, every row where the slot holds the block), the bar slot
//! `streamed_scratch`'s doubles at the 256 MiB tile cap over three seeds.
//! A pool of four seeded slots per class stands in for the walk's bars.
//! Then the check: each seed's device rows down and against the host's,
//! to 1e-10 of Λ's largest element.
//!
//! ```text
//! bash -c '. devtools/lib.sh && with_gpu_card cuda \
//!     experimental/device_lambda/target/release/scatter [lrsb|decapentaene]'
//! ```

#![allow(
    clippy::disallowed_methods,
    reason = "a harness waits on the stream to time each drain: it is not a step's body"
)]

use std::time::{Duration, Instant};

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger, PinnedBuf, Plain};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut, wwr_blas_operation};

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
/// `[gradient] roots` and `[nac]`'s seeds: the step's three.
const SEEDS: usize = 3;
/// The tile cap, `fb_mcscf::nevpt2::adjoint::TILE_BYTES` (256 MiB).
const TILE_BYTES: usize = 1 << 28;
/// The slots a class's drains cycle through.
const POOL: usize = 4;
/// The bar: the device rows against the host's, of Λ's largest element.
const BAR: f64 = 1e-10;

/// A frame and its walks' drain counts (`walks.md`'s step, three seeds).
struct Frame {
    name: &'static str,
    aux: usize,
    core: usize,
    act: usize,
    virt: usize,
    srsi: usize,
    sijrs: usize,
}

const LRSB: Frame = Frame {
    name: "L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT",
    aux: 2578,
    core: 87,
    act: 12,
    virt: 431,
    srsi: 963,
    sijrs: 648,
};

const DECAPENTAENE: Frame = Frame {
    name: "decapentaene π SA(2)-CAS(10,10), cc-pVDZ / cc-pVDZ-JKFIT",
    aux: 976,
    core: 31,
    act: 10,
    virt: 159,
    srsi: 34,
    sijrs: 12,
};

impl Frame {
    fn n_mo(&self) -> usize {
        self.core + self.act + self.virt
    }

    /// `streamed_scratch`'s doubles at the tile cap, a k-th of them a
    /// seed's bar slot at the step's seeds.
    fn bar_slot(&self) -> usize {
        let (q, nc, nv) = (self.aux, self.core, self.virt);
        let rows = (TILE_BYTES / size_of::<f64>() / (2 * q)).clamp(1, (nc * nv).max(1));
        let one = (q * nc * nv).min((rows * q).max(q * nc.max(nv)));
        one / SEEDS
    }
}

/// The class whose drains are played: its block, B_vc (swapped) or B_cv.
#[derive(Clone, Copy)]
struct Class {
    name: &'static str,
    swapped: bool,
    drains: usize,
    /// `[n_x, n_y]`, the block's pair's extents.
    extents: [usize; 2],
}

/// Each drain's seed and rows of its block's first orbital.
fn drains(class: &Class, room: usize) -> Vec<(usize, std::ops::Range<usize>)> {
    let nx = class.extents[0];
    let mut at = [0; SEEDS];
    (0..class.drains)
        .map(|d| {
            let k = d % SEEDS;
            let start = at[k];
            let rows = if nx <= room {
                0..nx
            } else {
                start..(start + room).min(nx)
            };
            at[k] = if rows.end == nx { 0 } else { rows.end };
            (k, rows)
        })
        .collect()
}

/// Uniform in [-0.5, 0.5), seeded.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }
}

fn device<T: Plain>(b: &Budget<'_>, len: usize) -> Result<DeviceBuf<T>> {
    let buf = b.device::<T>(0, len);
    if buf.len() < len {
        return Err(Error::config(format!(
            "no room for {len} elements on GPU 0"
        )));
    }
    Ok(buf)
}

fn pinned<T: Plain>(b: &Budget<'_>, len: usize) -> Result<PinnedBuf<T>> {
    let buf = b.pinned::<T>(0, len);
    if buf.len() < len {
        return Err(Error::config(format!("no room for {len} pinned elements")));
    }
    Ok(buf)
}

fn i32_of(n: usize) -> i32 {
    i32::try_from(n).expect("a BLAS extent within i32")
}

/// Today's scatter, `StreamedBars::drain`'s loop, onto Λ's core rows
/// `lambda` (no frozen orbitals: every frame here has none).
fn host_scatter(
    f: &Frame,
    c: &Class,
    rows: std::ops::Range<usize>,
    end: &[f64],
    lambda: &mut [f64],
) {
    let (q, n_mo) = (f.aux, f.n_mo());
    let ny = c.extents[1];
    let ([x0, y0], swapped) = ([0, f.core + f.act], c.swapped);
    for (i, x) in rows.enumerate() {
        for y in 0..ny {
            let [p, r] = if swapped {
                [x0 + y, y0 + x]
            } else {
                [x0 + x, y0 + y]
            };
            let (to, from) = ((p * n_mo + r) * q, (i * ny + y) * q);
            for (l, b) in lambda[to..to + q].iter_mut().zip(&end[from..from + q]) {
                *l += b;
            }
        }
    }
}

/// The device add of `slot`'s run `rows` onto Λ's device core rows: one
/// gemm against the identity `eye` (`room × room`), beta 1.
#[allow(clippy::too_many_arguments, reason = "the drain's operands")]
fn device_add(
    gpu: &GpuResources,
    f: &Frame,
    c: &Class,
    rows: std::ops::Range<usize>,
    slot: &DeviceBuf<f64>,
    eye: &DeviceBuf<f64>,
    room: usize,
    lambda: &mut DeviceBuf<f64>,
) -> Result<()> {
    let (q, n_mo, y0) = (f.aux, f.n_mo(), f.core + f.act);
    let (b, ny) = (rows.len(), c.extents[1]);
    let line = (n_mo * q) as i64;
    if c.swapped {
        // B_vc: over its core index y, an n_aux × b block, slot columns
        // n_y n_aux apart, onto Λ's (y, y0 + rows) rows, contiguous.
        let at = (y0 + rows.start) * q;
        let len = lambda.len() - at;
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            i32_of(q),
            i32_of(b),
            i32_of(b),
            1.0,
            slot,
            i32_of(ny * q),
            q as i64,
            eye,
            i32_of(room),
            0,
            1.0,
            &mut part_mut(lambda, at, len),
            i32_of(q),
            line,
            i32_of(ny),
        )
    } else {
        // B_cv: over its rows x, one n_virt n_aux column onto Λ's
        // (x, y0..) row, contiguous.
        let m = ny * q;
        let at = (rows.start * n_mo + y0) * q;
        let len = lambda.len() - at;
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            i32_of(m),
            1,
            1,
            1.0,
            slot,
            i32_of(m),
            m as i64,
            eye,
            i32_of(room),
            0,
            1.0,
            &mut part_mut(lambda, at, len),
            i32_of(m),
            line,
            i32_of(b),
        )
    }
}

/// A class's seconds: today's download-and-wait and scatter, the device
/// add's enqueue and its sync.
#[derive(Default)]
struct Times {
    wait: Duration,
    scatter: Duration,
    enqueue: Duration,
    sync: Duration,
    doubles: usize,
}

fn run(f: &Frame) -> Result<()> {
    let (q, n_mo) = (f.aux, f.n_mo());
    let slot_len = f.bar_slot();
    let classes = [
        Class {
            name: "Srsi (B_vc's slot)",
            swapped: true,
            drains: f.srsi,
            extents: [f.virt, f.core],
        },
        Class {
            name: "Sijrs (B_cv's slot)",
            swapped: false,
            drains: f.sijrs,
            extents: [f.core, f.virt],
        },
    ];
    let rooms = classes.map(|c| (slot_len / (c.extents[1] * q)).min(c.extents[0]));
    let rows_len = f.core * n_mo * q;
    println!("## {}\n", f.name);
    println!(
        "Frame {} aux, {} core, {} active, {} virtual; Λ's core rows {} doubles a seed \
         ({:.2} GiB, {} seeds); a seed's bar slot {} doubles ({} columns), so a drain is {} \
         rows of B_vc ({} doubles) or {} of B_cv ({} doubles).\n",
        f.aux,
        f.core,
        f.act,
        f.virt,
        rows_len,
        (rows_len * 8) as f64 / (1u64 << 30) as f64,
        SEEDS,
        slot_len,
        slot_len / q,
        rooms[0],
        rooms[0] * f.core * q,
        rooms[1],
        rooms[1] * f.virt * q,
    );

    let caps = Caps::read(&[0], &[None], None, Backing::Real)?;
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let budget = ledger.budget("harness");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().expect("GPU 0");
    let s = gpu.stream();

    let end_len = rooms
        .iter()
        .zip(&classes)
        .map(|(&r, c)| r * c.extents[1] * q)
        .max()
        .unwrap_or(0);
    let mut end = Some(pinned::<f64>(&budget, end_len)?);
    let mut rng = Lcg(0x5417_0000);

    // Λ's core rows, a seed each: host and device from one seeded start.
    let mut host: Vec<Vec<f64>> = Vec::new();
    let mut dev: Vec<DeviceBuf<f64>> = Vec::new();
    for _ in 0..SEEDS {
        let h: Vec<f64> = (0..rows_len).map(|_| rng.next()).collect();
        let mut d = device::<f64>(&budget, rows_len)?;
        for at in (0..rows_len).step_by(end_len) {
            let n = end_len.min(rows_len - at);
            let mut e = end.take().expect("the end");
            e[..n].copy_from_slice(&h[at..at + n]);
            end = Some(s.upload(&mut part_mut(&mut d, at, n), e)?.sync()?);
        }
        host.push(h);
        dev.push(d);
    }
    // Each class's slot pool, seeded, and the identity.
    let room_max = rooms.iter().copied().max().unwrap_or(1);
    let mut eye = device::<f64>(&budget, room_max * room_max)?;
    {
        let mut e = end.take().expect("the end");
        e[..room_max * room_max].fill(0.0);
        for i in 0..room_max {
            e[i * room_max + i] = 1.0;
        }
        end = Some(s.upload(&mut eye, e)?.sync()?);
    }
    let mut pools: Vec<Vec<DeviceBuf<f64>>> = Vec::new();
    for (c, &room) in classes.iter().zip(&rooms) {
        let len = room * c.extents[1] * q;
        let mut pool = Vec::new();
        for _ in 0..POOL {
            let mut d = device::<f64>(&budget, len)?;
            let mut e = end.take().expect("the end");
            for v in &mut e[..len] {
                *v = rng.next();
            }
            end = Some(s.upload(&mut d, e)?.sync()?);
            pool.push(d);
        }
        pools.push(pool);
    }

    // Warm-ups, off Λ: a download and one add of each class.
    {
        let mut scratch = device::<f64>(&budget, rows_len)?;
        for (k, (c, &room)) in classes.iter().zip(&rooms).enumerate() {
            let len = room * c.extents[1] * q;
            let e = end.take().expect("the end");
            end = Some(s.download(e, &part(&pools[k][0], 0, len))?.sync()?);
            device_add(&gpu, f, c, 0..room, &pools[k][0], &eye, room, &mut scratch)?;
            s.sync()?;
        }
    }

    let mut times: Vec<Times> = Vec::new();
    for (k, (c, &room)) in classes.iter().zip(&rooms).enumerate() {
        let plan = drains(c, room);
        let mut t = Times::default();
        // Today's: down, then the host loop.
        for (d, (seed, rows)) in plan.iter().enumerate() {
            let len = rows.len() * c.extents[1] * q;
            t.doubles += len;
            let slot = &pools[k][d % POOL];
            let at = Instant::now();
            let e = end.take().expect("the end");
            let e = s.download(e, &part(slot, 0, len))?.sync()?;
            t.wait += at.elapsed();
            let at = Instant::now();
            host_scatter(f, c, rows.clone(), &e, &mut host[*seed]);
            t.scatter += at.elapsed();
            end = Some(e);
        }
        // The device add.
        for (d, (seed, rows)) in plan.iter().enumerate() {
            let slot = &pools[k][d % POOL];
            let at = Instant::now();
            device_add(&gpu, f, c, rows.clone(), slot, &eye, room, &mut dev[*seed])?;
            t.enqueue += at.elapsed();
            let at = Instant::now();
            s.sync()?;
            t.sync += at.elapsed();
        }
        times.push(t);
    }

    // The check: each seed's device rows against the host's.
    let (mut diff, mut largest, mut unequal) = (0.0f64, 0.0f64, 0usize);
    for (h, d) in host.iter().zip(&dev) {
        for at in (0..rows_len).step_by(end_len) {
            let n = end_len.min(rows_len - at);
            let e = end.take().expect("the end");
            let e = s.download(e, &part(d, at, n))?.sync()?;
            for (a, b) in h[at..at + n].iter().zip(&e[..n]) {
                diff = diff.max((a - b).abs());
                largest = largest.max(a.abs());
                unequal += usize::from(a.to_bits() != b.to_bits());
            }
            end = Some(e);
        }
    }

    let sec = |d: Duration| d.as_secs_f64();
    println!("Card: H100 PCIe (x86). One run, seconds summed over the class's drains.\n");
    println!(
        "| Class | Drains | GiB drained | Before: download and wait | Before: host scatter | \
         Before: sum | After: enqueue | After: sync (the add's device time) | After: sum | \
         After: download and wait |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|");
    for (c, t) in classes.iter().zip(&times) {
        println!(
            "| {} | {} | {:.2} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | 0 (none) |",
            c.name,
            c.drains,
            (t.doubles * 8) as f64 / (1u64 << 30) as f64,
            sec(t.wait),
            sec(t.scatter),
            sec(t.wait + t.scatter),
            sec(t.enqueue),
            sec(t.sync),
            sec(t.enqueue + t.sync),
        );
    }
    let ratio = diff / largest;
    println!(
        "\nThe check: max |device − host| {diff:.3e}, Λ's largest element {largest:.3e}, \
         ratio {ratio:.3e} against the bar {BAR:e}: {}; {unequal} of {} elements differ \
         bitwise.\n",
        if ratio <= BAR { "pass" } else { "FAIL" },
        SEEDS * rows_len,
    );
    if ratio > BAR {
        return Err(Error::config(format!(
            "{}: the device rows are {ratio:e} of Λ's largest element off the host's",
            f.name
        )));
    }
    Ok(())
}

fn main() -> Result<()> {
    fb_core_gpu::check_library().map_err(Error::config)?;
    let which = std::env::args().nth(1).unwrap_or_else(|| "lrsb".into());
    match which.as_str() {
        "lrsb" => run(&LRSB),
        "decapentaene" => run(&DECAPENTAENE),
        "both" => run(&DECAPENTAENE).and_then(|()| run(&LRSB)),
        other => Err(Error::config(format!(
            "scatter: {other}: lrsb, decapentaene or both"
        ))),
    }
}
