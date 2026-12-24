//! Λ's slab staged five ways (#6011): `EriManager::lambda`'s host loop at
//! L-RSB's shapes against a blocked loop, the blocked loop on scoped
//! threads, a device permute after the call's slab goes up whole, and the
//! permute alone over Λ on gpu0, in one process.
//!
//! `gpu_lambda` (`integrals/gpu/src/df_eri/lambda.rs`) copies each aux
//! batch's rows of the call's slab, `(Q, r, l)` at `Q + n_aux (r + n_r l)`,
//! into its pinned staging as `(r, Q, l)` at `r + n_r (Q + rows l)`, and
//! uploads them. Here one seeded host Λ (`n_aux n_mo²`, a heap buffer as a
//! step's `Output` holds it) stands in for each of the step's six orbital
//! sources (the state's four and h_PQ's two, `rhs.md`), each walked as
//! `orbital_source` walks a host Λ: calls of `rows(tile, n_aux n_mo,
//! n_mo)` columns, every orbital back-transformed (`n_r = n_mo`), each
//! call's aux rows in batches of the width the ERI buffer holds. Each way
//! leaves a batch's rows in the same device buffer, the batch's slab:
//!
//! 1. **today**: production's loop into the pinned staging, then its upload;
//! 2. **blocked**: the loop in tiles of `(r, Q)`, one thread, then the upload;
//! 3. **threaded**: the blocked loop over the batch's free orbitals dealt to
//!    2, 4 or 8 scoped threads, then the upload;
//! 4. **slab up**: the call's slab, one contiguous run of Λ, uploaded once
//!    from the heap, then each batch's rows by a device permute: a `geam`
//!    transpose a free orbital;
//! 5. **resident**: Λ already on gpu0, the batch's rows by the same permute.
//!
//! The host copy, the upload and the device permute are timed apart, each
//! upload and permute behind a stream sync. First the check, which also
//! warms every path: over one source's walk, every batch of every way
//! downloaded and held to way 1's device slab, bit for bit.
//!
//! ```text
//! bash -c '. devtools/lib.sh && with_gpu_card cuda \
//!     experimental/lambda_slab/target/release/slab [--sources N] [--block RxQ]'
//! ```

#![allow(
    clippy::disallowed_methods,
    reason = "a harness waits on the stream to time each copy: it is not a step's body"
)]

use std::time::{Duration, Instant};

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, HeapBuf, Ledger, PinnedBuf, Plain};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, part, part_mut, wwr_blas_operation,
};

const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
/// L-RSB's aux functions, cc-pVDZ-JKFIT.
const Q: usize = 2578;
/// L-RSB's orbitals (and AOs), cc-pVDZ: every one back-transformed.
const N: usize = 530;
/// The tile cap, `fb_mcscf::nevpt2::adjoint::TILE_BYTES` (256 MiB).
const TILE_BYTES: usize = 1 << 28;
/// The ERI pass's pinned staging, `fb_integrals::df_eri::PASS_STAGING_BYTES`.
const PASS_STAGING_BYTES: usize = 128 << 20;
/// The step's orbital sources over a host Λ: the state's four, h_PQ's two.
const SOURCES: usize = 6;
/// #5878's rows (`rhs.md`, L-RSB's step): the state's and h_PQ's staging
/// loop, seconds, and the bytes it moved.
const LOOP_5878: (f64, f64) = (15.704, 5.675);

/// A column of the slab: one `(r, l)`'s aux run times every `r`.
const COL: usize = Q * N;

/// The calls' widths: `adjoint::rows(tile, n_aux n_mo, n_mo)` columns each,
/// the last what is left.
fn calls() -> Vec<(usize, usize)> {
    let width = (TILE_BYTES / size_of::<f64>() / COL).clamp(1, N);
    (0..N)
        .step_by(width)
        .map(|at| (at, width.min(N - at)))
        .collect()
}

/// The batch width: the J/K pass's `jk_width`, which `PASS_STAGING_BYTES`
/// caps at `n_col` packed pairs a row (every pair of L-RSB's 530 AOs; the
/// ERI buffer holds more on an 80 GB card), and so the call's `rows_max`.
fn rows_max() -> usize {
    let n_col = N * (N + 1) / 2;
    PASS_STAGING_BYTES / (size_of::<f64>() * n_col)
}

fn batches() -> Vec<(usize, usize)> {
    let r = rows_max();
    (0..Q).step_by(r).map(|p0| (p0, r.min(Q - p0))).collect()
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
    i32::try_from(n).expect("an extent within i32")
}

/// Way 1: `gpu_lambda`'s loop, as it is.
fn stage_today(slab: &[f64], p0: usize, rows: usize, to: &mut [f64]) {
    for (of_l, to) in slab.chunks(Q * N).zip(to.chunks_mut(rows * N)) {
        for (ir, column) in of_l.chunks(Q).enumerate() {
            for (iq, x) in column[p0..p0 + rows].iter().enumerate() {
                to[ir + N * iq] = *x;
            }
        }
    }
}

/// Way 2's loop over the free orbitals from `l0` whose staged rows are
/// `to`: each `(r, Q)` tile of `br × bq`, a column's run of `bq` rows read
/// and written down a stride of `n_r`, so a tile's writes stay on `bq`
/// lines and its reads on `br` runs.
fn stage_blocked(
    slab: &[f64],
    l0: usize,
    (p0, rows): (usize, usize),
    to: &mut [f64],
    (br, bq): (usize, usize),
) {
    for (i, to) in to.chunks_mut(rows * N).enumerate() {
        let of_l = &slab[COL * (l0 + i)..][..COL];
        for q0 in (0..rows).step_by(bq) {
            let q1 = (q0 + bq).min(rows);
            for r0 in (0..N).step_by(br) {
                for r in r0..(r0 + br).min(N) {
                    let run = &of_l[Q * r + p0 + q0..Q * r + p0 + q1];
                    for (iq, x) in run.iter().enumerate() {
                        to[r + N * (q0 + iq)] = *x;
                    }
                }
            }
        }
    }
}

/// Way 3: the batch's free orbitals dealt to `threads` scoped threads in
/// contiguous runs, each staging its own run of the staging.
fn stage_threaded(
    slab: &[f64],
    w: usize,
    batch: (usize, usize),
    to: &mut [f64],
    block: (usize, usize),
    threads: usize,
) {
    let per = w.div_ceil(threads);
    std::thread::scope(|s| {
        for (k, run) in to[..batch.1 * N * w]
            .chunks_mut(batch.1 * N * per)
            .enumerate()
        {
            s.spawn(move || stage_blocked(slab, k * per, batch, run, block));
        }
    });
}

/// Ways 4 and 5: the batch's rows of a device slab of `w` free orbitals,
/// `(Q, r, l)`, into `g` as `(r, Q, l)`: one `geam` a free orbital, its
/// `rows × n_r` block at the slab's leading dimension `n_aux` transposed
/// into an `n_r × rows` run (alpha 1, beta 0: a copy).
fn permute(
    gpu: &GpuResources,
    slab: &impl DeviceSlice<f64>,
    w: usize,
    (p0, rows): (usize, usize),
    g: &mut impl DeviceSliceMut<f64>,
) -> Result<()> {
    let a_len = Q * (N - 1) + rows;
    for l in 0..w {
        let a = part(slab, COL * l + p0, a_len);
        gpu.geam(
            OP_T,
            OP_T,
            i32_of(N),
            i32_of(rows),
            1.0,
            &a,
            i32_of(Q),
            0.0,
            &a,
            i32_of(Q),
            &mut part_mut(g, N * rows * l, N * rows),
            i32_of(N),
        )?;
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq)]
enum Way {
    Today,
    Blocked,
    Threaded(usize),
    SlabUp,
    Resident,
}

impl Way {
    fn name(self) -> String {
        match self {
            Way::Today => "1. today's loop, one thread, and upload".into(),
            Way::Blocked => "2. blocked loop, one thread, and upload".into(),
            Way::Threaded(t) => format!("3. blocked loop, {t} scoped threads, and upload"),
            Way::SlabUp => "4. the call's slab up whole, a device permute".into(),
            Way::Resident => "5. Λ on gpu0, a device permute".into(),
        }
    }
}

const WAYS: [Way; 7] = [
    Way::Today,
    Way::Blocked,
    Way::Threaded(2),
    Way::Threaded(4),
    Way::Threaded(8),
    Way::SlabUp,
    Way::Resident,
];

#[derive(Default)]
struct Times {
    host: Duration,
    up: Duration,
    permute: Duration,
}

/// The buffers every way shares.
struct Bufs {
    lam: Option<HeapBuf<f64>>,
    lam_dev: DeviceBuf<f64>,
    slab_dev: DeviceBuf<f64>,
    g: DeviceBuf<f64>,
    hg: Option<PinnedBuf<f64>>,
}

/// One way over one call `(at, w)`'s batch `(p0, rows)`: the batch's rows
/// left in `g`, the host copy, the upload and the permute timed into `t`.
/// Way 4's slab is uploaded by the caller, once a call.
fn batch(
    gpu: &GpuResources,
    way: Way,
    b: &mut Bufs,
    (at, w): (usize, usize),
    (p0, rows): (usize, usize),
    block: (usize, usize),
    t: &mut Times,
) -> Result<()> {
    let s = gpu.stream();
    let len = rows * N * w;
    match way {
        Way::SlabUp | Way::Resident => {
            let clock = Instant::now();
            if way == Way::SlabUp {
                permute(gpu, &b.slab_dev, w, (p0, rows), &mut b.g)?;
            } else {
                let slab = part(&b.lam_dev, COL * at, COL * w);
                permute(gpu, &slab, w, (p0, rows), &mut b.g)?;
            }
            s.sync()?;
            t.permute += clock.elapsed();
        }
        _ => {
            let lam = b.lam.as_ref().expect("the host Λ is home");
            let slab = &lam[COL * at..COL * (at + w)];
            let mut hg = b.hg.take().expect("the staging is home");
            let clock = Instant::now();
            match way {
                Way::Today => stage_today(slab, p0, rows, &mut hg[..len]),
                Way::Blocked => stage_blocked(slab, 0, (p0, rows), &mut hg[..len], block),
                Way::Threaded(n) => stage_threaded(slab, w, (p0, rows), &mut hg[..len], block, n),
                _ => unreachable!(),
            }
            t.host += clock.elapsed();
            let clock = Instant::now();
            b.hg = Some(s.upload(&mut part_mut(&mut b.g, 0, len), hg)?.sync()?);
            t.up += clock.elapsed();
        }
    }
    Ok(())
}

/// Way 4's call: its slab, `w` columns of Λ from `at`, up whole from the
/// heap, timed into `t.up`.
fn slab_up(gpu: &GpuResources, b: &mut Bufs, (at, w): (usize, usize), t: &mut Times) -> Result<()> {
    let lam = b.lam.take().expect("the host Λ is home");
    let clock = Instant::now();
    let dst = &mut part_mut(&mut b.slab_dev, 0, COL * w);
    let pending = gpu.stream().upload_2d(
        dst,
        i32_of(COL),
        (lam, COL * at),
        i32_of(COL),
        (i32_of(COL), i32_of(w)),
    )?;
    b.lam = Some(pending.sync()?);
    t.up += clock.elapsed();
    Ok(())
}

fn parse_args() -> Result<(usize, (usize, usize))> {
    let (mut sources, mut block) = (SOURCES, (128, 8));
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let v = args
            .next()
            .ok_or_else(|| Error::config(format!("{a}: no value")))?;
        match a.as_str() {
            "--sources" => {
                sources = v
                    .parse()
                    .map_err(|_| Error::config(format!("--sources {v}")))?;
            }
            "--block" => {
                let (r, q) = v
                    .split_once('x')
                    .and_then(|(r, q)| Some((r.parse().ok()?, q.parse().ok()?)))
                    .ok_or_else(|| Error::config(format!("--block {v}: RxQ")))?;
                block = (r, q);
            }
            _ => {
                return Err(Error::config(format!(
                    "slab: {a}: --sources N or --block RxQ"
                )));
            }
        }
    }
    Ok((sources, block))
}

#[allow(clippy::too_many_lines, reason = "the harness, step for step")]
fn main() -> Result<()> {
    fb_core_gpu::check_library().map_err(Error::config)?;
    let (sources, block) = parse_args()?;
    let (calls, batches, rows_max) = (calls(), batches(), rows_max());
    let w_max = calls.iter().map(|c| c.1).max().unwrap_or(1);
    let gb = |doubles: usize| (doubles * 8) as f64 / 1e9;
    println!("## L-RSB's Λ slab: {Q} aux, {N} orbitals (n_r = {N})\n");
    println!(
        "Λ {:.2} GB a source; {} calls a source ({} of {w_max} columns, the last {}), a call's \
         slab {:.1} MiB ({:.3} GB); batches of {rows_max} aux rows, {} a call ({} batches a \
         source); {sources} sources, {:.2} GB staged a way; blocked tile {}×{} (r × Q).\n",
        gb(COL * N),
        calls.len(),
        calls.len() - 1,
        calls.last().map_or(0, |c| c.1),
        (COL * w_max * 8) as f64 / (1u64 << 20) as f64,
        gb(COL * w_max),
        batches.len(),
        calls.len() * batches.len(),
        gb(sources * COL * N),
        block.0,
        block.1,
    );

    let caps = Caps::read(&[0], &[None], None, Backing::Real)?;
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let budget = ledger.budget("harness");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().expect("GPU 0");
    let s = gpu.stream();

    let staging = rows_max * N * w_max;
    let mut lam = budget.heap::<f64>(COL * N);
    if lam.len() < COL * N {
        return Err(Error::config("no heap for Λ".to_string()));
    }
    let mut rng = Lcg(0x6011_0000);
    for x in lam.iter_mut() {
        *x = rng.next();
    }
    let mut lam_dev = device::<f64>(&budget, COL * N)?;
    let lam = s
        .upload_2d(
            &mut lam_dev,
            i32_of(COL),
            (lam, 0),
            i32_of(COL),
            (i32_of(COL), i32_of(N)),
        )?
        .sync()?;
    let mut b = Bufs {
        lam: Some(lam),
        lam_dev,
        slab_dev: device::<f64>(&budget, COL * w_max)?,
        g: device::<f64>(&budget, staging)?,
        hg: Some(pinned::<f64>(&budget, staging)?),
    };
    let mut reference = Some(pinned::<f64>(&budget, staging)?);
    let mut check = Some(pinned::<f64>(&budget, staging)?);

    // The floor: one thread's contiguous copy of each call's slab, over a
    // source's walk.
    let floor = {
        let lam = b.lam.as_ref().expect("the host Λ is home");
        let mut to = vec![0.0f64; COL * w_max];
        let clock = Instant::now();
        for &(at, w) in &calls {
            to[..COL * w].copy_from_slice(&lam[COL * at..COL * (at + w)]);
        }
        let t = clock.elapsed();
        std::hint::black_box(&to);
        t
    };
    println!(
        "One thread's contiguous copy of a source's call slabs, heap to heap: {:.3} s, {:.2} GB/s.\n",
        floor.as_secs_f64(),
        gb(COL * N) / floor.as_secs_f64()
    );

    // The check, and every path's warm-up: one source's walk, every batch
    // of every way down and against way 1's device slab.
    let mut unequal = [0usize; WAYS.len()];
    let mut checked = 0usize;
    let mut scratch = Times::default();
    for &call in &calls {
        slab_up(&gpu, &mut b, call, &mut scratch)?;
        for &bt in &batches {
            let len = bt.1 * N * call.1;
            checked += len;
            for (k, &way) in WAYS.iter().enumerate() {
                batch(&gpu, way, &mut b, call, bt, block, &mut scratch)?;
                if k == 0 {
                    let r = reference.take().expect("the reference is home");
                    reference = Some(s.download(r, &part(&b.g, 0, len))?.sync()?);
                    continue;
                }
                let c = check.take().expect("the check's end is home");
                let c = s.download(c, &part(&b.g, 0, len))?.sync()?;
                let r = reference.as_ref().expect("the reference is home");
                unequal[k] += r[..len]
                    .iter()
                    .zip(&c[..len])
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count();
                check = Some(c);
            }
        }
    }
    println!(
        "The check: over one source's walk ({checked} doubles a way, every call and batch), \
         each way's device slab against way 1's, bit for bit:\n"
    );
    for (way, n) in WAYS.iter().zip(&unequal).skip(1) {
        println!("- {}: {n} differ", way.name());
    }
    println!();
    if unequal.iter().any(|&n| n > 0) {
        return Err(Error::config(
            "a way's device slab differs from way 1's".to_string(),
        ));
    }

    // The timed walks: each way over every source's calls, in turn.
    let mut times: Vec<Times> = Vec::new();
    for &way in &WAYS {
        let mut t = Times::default();
        for _ in 0..sources {
            for &call in &calls {
                if way == Way::SlabUp {
                    slab_up(&gpu, &mut b, call, &mut t)?;
                }
                for &bt in &batches {
                    batch(&gpu, way, &mut b, call, bt, block, &mut t)?;
                }
            }
        }
        times.push(t);
    }

    let sec = |d: Duration| d.as_secs_f64();
    let staged = gb(sources * COL * N);
    println!(
        "Card: H100 PCIe 80 GB (x86). One run; seconds over {sources} sources' calls ({} calls, \
         {} batches), {staged:.2} GB staged a way.\n",
        sources * calls.len(),
        sources * calls.len() * batches.len()
    );
    println!("| Way | Host copy s | Upload s | Device permute s | Sum s | Host copy GB/s |");
    println!("|---|---|---|---|---|---|");
    for (way, t) in WAYS.iter().zip(&times) {
        let rate = if t.host.is_zero() {
            "—".to_string()
        } else {
            format!("{:.2}", staged / sec(t.host))
        };
        println!(
            "| {} | {:.3} | {:.3} | {:.3} | {:.3} | {rate} |",
            way.name(),
            sec(t.host),
            sec(t.up),
            sec(t.permute),
            sec(t.host + t.up + t.permute),
        );
    }
    println!(
        "\n#5878's loop at this step (`rhs.md`): {:.3} s (the state's {:.3}, h_PQ's {:.3}).",
        LOOP_5878.0 + LOOP_5878.1,
        LOOP_5878.0,
        LOOP_5878.1
    );
    Ok(())
}
