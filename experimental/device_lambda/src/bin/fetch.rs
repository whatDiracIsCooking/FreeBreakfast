//! B's MO rows resident on gpu0 (#6013): the class walks' fetches of
//! B_cv's and B_vc's runs and z^c's gathers of B's aux rows at L-RSB's
//! shapes, today's host path against a device copy from the resident rows,
//! in one process.
//!
//! Today B in the MO basis, `[p][r][Q]` over every orbital, lies in the
//! pinned host end `EriManager::transform` fills (`BHost::Owned`):
//!
//! - **the walks' fetch** (`Stage::fetch`, `fb_mcscf::nevpt2::integrals`)
//!   uploads a run of B_cv's or B_vc's first-orbital rows into a device
//!   slot in one 2D copy (`Stream::upload_2d`: rows of `n_y n_aux` doubles
//!   at B's row pitch `n_mo n_aux`) and waits on it (the "fetch less its
//!   gather: upload and waits" rows of
//!   `experimental/step_redundancy/walks.md`);
//! - **z^c's adjoint** (`fb_mcscf::nevpt2::zc`) gathers each aux batch's
//!   rows of B, `[p][r][Q0..Q0+nb]` packed to `[p][r][nb]`, into the pinned
//!   end in a host loop ("B's rows gathered, a host loop", `rhs.md`), then
//!   uploads it ("B's rows up").
//!
//! With B resident on gpu0 both are one `Stream::copy_2d` on the device:
//! the run's rows at B's pitch into the slot, or the batch's `nb`
//! doubles of each of the `n_mo²` aux columns at leading dimension
//! `n_aux`. The enqueue and a stream sync after it are timed apart; a
//! stream-ordered walk waits on neither.
//!
//! The fetches are regenerated, not captured: each class's count of the
//! L-RSB step's fetches (`walks.md`, slab and reverse together), each a
//! run of its block a bar slot holds (`Streamed::runs_within` at three
//! seeds: 24 rows of B_vc or 5 of B_cv), sweeping the block's rows from 0
//! and round again, into two slots in turn. Sijr's, Srsi's and Sir's
//! source is B_vc (their X), Sijrs' B_cv. z^c's batches are its own:
//! 59 aux rows (`adjoint::rows` at the 256 MiB tile over `2 n_mo²`),
//! 44 batches a pass, the two states' passes and h_PQ's.
//!
//! z^c's batch is also timed a third way, B left on the host: one
//! `Stream::upload_2d` from the pinned end at leading dimension `n_aux`,
//! with no gather (the walks' fetch's own route since #4457).
//!
//! Every block of each path is downloaded after its own fetch, untimed,
//! and held to the host path's bitwise.
//!
//! ```text
//! bash -c '. devtools/lib.sh && with_gpu_card cuda \
//!     experimental/device_lambda/target/release/fetch'
//! ```

#![allow(
    clippy::disallowed_methods,
    reason = "a harness waits on the stream to time each fetch: it is not a step's body"
)]

use std::time::{Duration, Instant};

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger, PinnedBuf, Plain};
use fb_core_gpu::device::{DeviceSlice, part};

/// The tile cap, `fb_mcscf::nevpt2::adjoint::TILE_BYTES` (256 MiB).
const TILE_BYTES: usize = 1 << 28;
/// `[gradient] roots` and `[nac]`'s seeds: the step's three.
const SEEDS: usize = 3;
/// L-RSB's frame (`walks.md`: 2578 aux, 87 core, 12 active, 431 virtual).
const AUX: usize = 2578;
const CORE: usize = 87;
const ACT: usize = 12;
const VIRT: usize = 431;
const N_MO: usize = CORE + ACT + VIRT;
/// z^c's passes over B: the two states' and h_PQ's (`rhs.md`, 88 + 44
/// batches).
const ZC_PASSES: usize = 3;

/// A class's fetches: its block and its count over the step, the slab's
/// and the reverse's (`walks.md`'s L-RSB `step` calls), and `walks.md`'s
/// x86 step seconds (p) for them.
struct Class {
    name: &'static str,
    /// B_vc's (`true`) or B_cv's runs.
    vc: bool,
    fetches: usize,
    walks_x86: f64,
}

const CLASSES: [Class; 4] = [
    Class {
        name: "Sijr (B_vc)",
        vc: true,
        fetches: 40 + 60,
        walks_x86: 0.079 + 0.276,
    },
    Class {
        name: "Srsi (B_vc)",
        vc: true,
        fetches: 558 + 896,
        walks_x86: 1.150 + 2.524,
    },
    Class {
        name: "Sir (B_vc)",
        vc: true,
        fetches: 36 + 60,
        walks_x86: 0.028 + 0.087,
    },
    Class {
        name: "Sijrs (B_cv)",
        vc: false,
        fetches: 370 + 338,
        walks_x86: 3.530 + 1.229,
    },
];

/// A block's first-orbital rows, the doubles a row holds, and element
/// `(0, 0, 0)`'s offset in B `[p][r][Q]`.
fn block(vc: bool) -> (usize, usize, usize) {
    if vc {
        (VIRT, CORE * AUX, (CORE + ACT) * N_MO * AUX)
    } else {
        (CORE, VIRT * AUX, (CORE + ACT) * AUX)
    }
}

/// `streamed_scratch`'s doubles at the tile cap, a k-th of them a seed's
/// bar slot, which caps a run.
fn bar_slot() -> usize {
    let rows = (TILE_BYTES / size_of::<f64>() / (2 * AUX)).clamp(1, CORE * VIRT);
    let one = (AUX * CORE * VIRT).min((rows * AUX).max(AUX * CORE.max(VIRT)));
    one / SEEDS
}

/// Each fetch's rows: runs of `room` sweeping `0..nx` and round again.
fn runs(nx: usize, room: usize, count: usize) -> Vec<std::ops::Range<usize>> {
    let mut at = 0;
    (0..count)
        .map(|_| {
            let r = at..(at + room).min(nx);
            at = if r.end == nx { 0 } else { r.end };
            r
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
    i32::try_from(n).expect("a copy's extent within i32")
}

/// Seconds of one path's fetches or gathers, and the doubles moved.
#[derive(Default)]
struct Times {
    /// Before: the host gather (z^c only).
    gather: Duration,
    /// Before: the upload and its wait.
    up: Duration,
    /// After: the device copy's enqueue.
    enqueue: Duration,
    /// After: its sync, the copy's device time.
    sync: Duration,
    /// z^c's other way, with B left on the host: the batch up from the
    /// pinned end in one 2D copy, no gather, and its wait.
    strided: Duration,
    doubles: usize,
    calls: usize,
}

/// Bitwise: elements compared and how many differ.
#[derive(Default)]
struct Check {
    compared: usize,
    unequal: usize,
}

impl Check {
    fn add(&mut self, a: &[f64], b: &[f64]) {
        self.compared += a.len();
        self.unequal += a
            .iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
    }
}

fn main() -> Result<()> {
    fb_core_gpu::check_library().map_err(Error::config)?;
    let (q, mm) = (AUX, N_MO * N_MO);
    let b_len = q * mm;
    let pitch = N_MO * AUX;
    let slot_len = bar_slot();
    let zc_width = (TILE_BYTES / size_of::<f64>() / (2 * mm)).clamp(1, q);
    let zc_len = zc_width * mm;

    let caps = Caps::read(&[0], &[None], None, Backing::Real)?;
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let budget = ledger.budget("harness");
    let gpu = fb_core_gpu::device::GpuResources::new(0, 0);
    let gpu = gpu.lock().expect("GPU 0");
    let s = gpu.stream();

    // B, seeded, in its pinned host end and resident on gpu0.
    let mut host_b = pinned::<f64>(&budget, b_len)?;
    let mut rng = Lcg(0x6013_0000);
    for v in host_b[..b_len].iter_mut() {
        *v = rng.next();
    }
    let mut dev_b = device::<f64>(&budget, b_len)?;
    let mut host_b = Some(s.upload(&mut dev_b, host_b)?.sync()?);

    let end_len = slot_len.max(zc_len);
    let mut end = Some(pinned::<f64>(&budget, end_len)?);
    let mut slots = [
        device::<f64>(&budget, end_len)?,
        device::<f64>(&budget, end_len)?,
    ];
    let mut check = Check::default();
    let mut held = vec![0.0f64; end_len];

    println!("## L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT\n");
    println!(
        "Frame {AUX} aux, {CORE} core, {ACT} active, {VIRT} virtual; B in the MO basis \
         {b_len} doubles ({:.2} GiB), in a pinned host end and resident on gpu0. A seed's bar \
         slot {slot_len} doubles ({} columns), so a fetch is a run of {} rows of B_vc or {} \
         of B_cv; z^c's batch {zc_width} aux rows ({:.1} MiB), {} a pass.\n",
        (b_len * 8) as f64 / (1u64 << 30) as f64,
        slot_len / q,
        slot_len / (CORE * q),
        slot_len / (VIRT * q),
        (zc_len * 8) as f64 / (1u64 << 20) as f64,
        q.div_ceil(zc_width),
    );

    // Warm-ups: one fetch each way, off the timing.
    {
        let (_, line, at) = block(true);
        let h = host_b.take().expect("B's host end");
        host_b = Some(
            s.upload_2d(
                &mut slots[0],
                i32_of(line),
                (h, at),
                i32_of(pitch),
                (i32_of(line), 1),
            )?
            .sync()?,
        );
        s.copy_2d(
            &mut slots[1],
            i32_of(line),
            &part(&dev_b, at, b_len - at),
            i32_of(pitch),
            i32_of(line),
            1,
        )?;
        s.sync()?;
    }

    // The walks' fetches, each path into its own slot, each block down
    // and held to the other's.
    let mut times: Vec<Times> = Vec::new();
    for c in &CLASSES {
        let (nx, line, base) = block(c.vc);
        let room = (slot_len / line).clamp(1, nx);
        let mut t = Times::default();
        for r in runs(nx, room, c.fetches) {
            let (rows, len) = (r.len(), r.len() * line);
            let at = base + r.start * pitch;
            t.doubles += len;
            t.calls += 1;
            // Before: the pinned end's rows up in one 2D copy, and its wait.
            let clock = Instant::now();
            let h = host_b.take().expect("B's host end");
            let h = s
                .upload_2d(
                    &mut slots[0],
                    i32_of(line),
                    (h, at),
                    i32_of(pitch),
                    (i32_of(line), i32_of(rows)),
                )?
                .sync()?;
            t.up += clock.elapsed();
            host_b = Some(h);
            // After: the resident rows into the slot on the device.
            let clock = Instant::now();
            s.copy_2d(
                &mut slots[1],
                i32_of(line),
                &part(&dev_b, at, b_len - at),
                i32_of(pitch),
                i32_of(line),
                i32_of(rows),
            )?;
            t.enqueue += clock.elapsed();
            let clock = Instant::now();
            s.sync()?;
            t.sync += clock.elapsed();
            // The check, untimed.
            let e = end.take().expect("the end");
            let e = s.download(e, &part(&slots[0], 0, len))?.sync()?;
            held[..len].copy_from_slice(&e[..len]);
            let e = s.download(e, &part(&slots[1], 0, len))?.sync()?;
            check.add(&held[..len], &e[..len]);
            end = Some(e);
        }
        times.push(t);
    }

    // z^c's gathers: each pass's batches of aux rows.
    let mut zc = Times::default();
    for _ in 0..ZC_PASSES {
        let mut q0 = 0;
        while q0 < q {
            let nb = zc_width.min(q - q0);
            let len = nb * mm;
            zc.doubles += len;
            zc.calls += 1;
            // Before: zc.rs's loop into the pinned end, then up.
            let clock = Instant::now();
            let mut e = end.take().expect("the end");
            {
                let b = host_b.as_ref().expect("B's host end");
                for (to, from) in e[..len]
                    .chunks_exact_mut(nb)
                    .zip(b[..b_len].chunks_exact(q))
                {
                    to.copy_from_slice(&from[q0..q0 + nb]);
                }
            }
            zc.gather += clock.elapsed();
            let clock = Instant::now();
            let e = s
                .upload(&mut fb_core_gpu::device::part_mut(&mut slots[0], 0, len), e)?
                .sync()?;
            zc.up += clock.elapsed();
            let e = s.download(e, &part(&slots[0], 0, len))?.sync()?;
            held[..len].copy_from_slice(&e[..len]);
            // B left on the host: each aux column's nb doubles up at its
            // leading dimension n_aux, in one 2D copy with no gather.
            let clock = Instant::now();
            let h = host_b.take().expect("B's host end");
            let h = s
                .upload_2d(
                    &mut slots[1],
                    i32_of(nb),
                    (h, q0),
                    i32_of(q),
                    (i32_of(nb), i32_of(mm)),
                )?
                .sync()?;
            zc.strided += clock.elapsed();
            host_b = Some(h);
            let e = s.download(e, &part(&slots[1], 0, len))?.sync()?;
            check.add(&held[..len], &e[..len]);
            // After: each aux column's nb doubles at leading dimension n_aux.
            let clock = Instant::now();
            s.copy_2d(
                &mut slots[1],
                i32_of(nb),
                &part(&dev_b, q0, b_len - q0),
                i32_of(q),
                i32_of(nb),
                i32_of(mm),
            )?;
            zc.enqueue += clock.elapsed();
            let clock = Instant::now();
            s.sync()?;
            zc.sync += clock.elapsed();
            // The check, untimed: the device batch against the gathered one.
            let e = s.download(e, &part(&slots[1], 0, len))?.sync()?;
            check.add(&held[..len], &e[..len]);
            end = Some(e);
            q0 += nb;
        }
    }

    let sec = |d: Duration| d.as_secs_f64();
    let gib = |n: usize| (n * 8) as f64 / (1u64 << 30) as f64;
    println!("Card: H100 PCIe (x86). One run, seconds summed over the class's calls.\n");
    println!(
        "| Class | Fetches | GiB fetched | `walks.md` x86 step (p) | Before: upload and wait | \
         After: enqueue | After: sync (the copy's device time) | After: sum | Saved |"
    );
    println!("|---|---|---|---|---|---|---|---|---|");
    let (mut before, mut after, mut walks) = (0.0, 0.0, 0.0);
    for (c, t) in CLASSES.iter().zip(&times) {
        let (b, a) = (sec(t.up), sec(t.enqueue + t.sync));
        before += b;
        after += a;
        walks += c.walks_x86;
        println!(
            "| {} | {} | {:.2} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} |",
            c.name,
            t.calls,
            gib(t.doubles),
            c.walks_x86,
            b,
            sec(t.enqueue),
            sec(t.sync),
            a,
            b - a,
        );
    }
    let fetched: usize = times.iter().map(|t| t.doubles).sum();
    let calls: usize = times.iter().map(|t| t.calls).sum();
    println!(
        "| **the walks** | {calls} | {:.2} | {walks:.3} | **{before:.3}** | | | **{after:.3}** \
         | **{:.3}** |\n",
        gib(fetched),
        before - after,
    );
    println!(
        "| z^c | Batches | GiB gathered | Before: host gather | Before: up and wait | Before: \
         sum | After: enqueue | After: sync (the copy's device time) | After: sum | Saved | \
         B on the host, one 2D copy up and its wait |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|");
    let (zb, za) = (sec(zc.gather + zc.up), sec(zc.enqueue + zc.sync));
    println!(
        "| {ZC_PASSES} passes | {} | {:.2} | {:.3} | {:.3} | {zb:.3} | {:.3} | {:.3} | {za:.3} \
         | {:.3} | {:.3} |\n",
        zc.calls,
        gib(zc.doubles),
        sec(zc.gather),
        sec(zc.up),
        sec(zc.enqueue),
        sec(zc.sync),
        zb - za,
        sec(zc.strided),
    );
    let pass = check.unequal == 0;
    println!(
        "The check: {} of {} elements delivered differ bitwise between the two paths: {}.",
        check.unequal,
        check.compared,
        if pass { "pass" } else { "FAIL" },
    );
    if !pass {
        return Err(Error::config(format!(
            "fetch: {} elements differ bitwise",
            check.unequal
        )));
    }
    Ok(())
}
