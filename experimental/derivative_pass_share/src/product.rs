//! The fit's product X = Ã B̃ᵀ as one gemm and cut along k (#7112): the
//! `store` binary's `product` mode.
//!
//! Ã and B̃ are `n_aux × k` at L-RSB's k = 530² = 280 900, seeded uniform
//! in [-1, 1), at a ladder of aux counts. They lie in one device buffer, the
//! arena: B̃ starts `shift` columns after Ã, all k of them where the arena
//! holds both, fewer where it does not, so that the two overlap. The gemm
//! reads the same bytes either way, column j of B̃ never near column j of Ã.
//!
//! Every width runs in turn, a round over all of them at a time, so that a
//! drift of the card's clock falls on each alike. The first round is not
//! timed. After a count's rounds, the card's own `Dgemm` at a square of the
//! same flops runs over the same arena.

use std::time::Instant;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Backing, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{GpuResources, OP_N, OP_T, part, part_mut, split_at_mut};
use fb_core_gpu::testing::download;

use crate::{device, pinned, seed};

/// L-RSB's columns, `n_mo²`.
const K: usize = 530 * 530;
/// The aux counts, L-RSB's last.
const AUX: [usize; 6] = [128, 256, 512, 1024, 1600, 2578];
/// The cuts' columns; [`K`] is the one gemm, the reference.
const WIDTHS: [usize; 10] = [
    K, 131_072, 65_536, 32_768, 16_384, 8192, 4096, 2048, 1024, 512,
];
/// The issue's bar, relative: k · ε ≈ 6e-11 for the reordered sums.
const BAR: f64 = 1e-10;
/// The doubles of one staged copy.
const STAGE: usize = 1 << 25;
/// The host threads the seeds are drawn on.
const THREADS: usize = 6;

/// `call`'s synced seconds, the stream drained before.
fn timed(gpu: &GpuResources, call: impl FnOnce() -> Status) -> Result<f64> {
    gpu.stream().sync()?;
    let start = Instant::now();
    call()?;
    gpu.stream().sync()?;
    Ok(start.elapsed().as_secs_f64())
}

/// `X = Ã B̃ᵀ` in gemms of at most `width` columns, summed in X, enqueued.
fn product(
    gpu: &GpuResources,
    arena: &DeviceBuf<f64>,
    (q, shift, width): (usize, usize, usize),
    x: &mut DeviceBuf<f64>,
) -> Status {
    let qi = q as i32;
    for c0 in (0..K).step_by(width) {
        let count = width.min(K - c0);
        gpu.gemm(
            OP_N,
            OP_T,
            qi,
            qi,
            count as i32,
            1.0,
            &part(arena, q * c0, q * count),
            qi,
            &part(arena, q * (shift + c0), q * count),
            qi,
            if c0 == 0 { 0.0 } else { 1.0 },
            x,
            qi,
        )?;
    }
    Ok(())
}

/// The card's `Dgemm` at n³, flop/s, after one untimed call; it overwrites
/// the arena's third n².
fn square(gpu: &GpuResources, arena: &mut DeviceBuf<f64>, n: usize) -> Result<f64> {
    let (ab, mut c) = split_at_mut(arena, 2 * n * n);
    let (a, b) = (part(&ab, 0, n * n), part(&ab, n * n, n * n));
    let ni = n as i32;
    let mut call = || gpu.gemm(OP_N, OP_T, ni, ni, ni, 1.0, &a, ni, &b, ni, 0.0, &mut c, ni);
    call()?;
    Ok(2.0 * (n as f64).powi(3) / timed(gpu, call)?)
}

/// The middle of `of`, sorted here.
fn median(of: &mut [f64]) -> f64 {
    of.sort_by(f64::total_cmp);
    of[of.len() / 2]
}

/// The whole run over an arena of `gb` GB.
///
/// # Errors
/// A copy's or a gemm's failure, an arena too small for a column of shift,
/// or a cut product past [`BAR`] of the one gemm's.
pub fn run(gb: f64) -> Result<()> {
    let len = (gb * 1e9 / 8.0) as usize;
    // An explicit cap: a defaulted one keeps 4 GiB of the card for the
    // kernels' stacks, which a gemm has none of.
    let cap = 8 * (len + 4 * AUX[AUX.len() - 1].pow(2)) as u64;
    let caps = Caps::read(&[0], &[Some(cap)], None, Backing::Real)?;
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let b = ledger.budget("harness");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().expect("GPU 0");
    let mut arena = device::<f64>(&b, len)?;
    let mut staging = pinned::<f64>(&b, STAGE.min(len))?;
    let mut ok = true;
    println!("k {K}, arena {gb} GB");
    for q in AUX {
        let shift = K.min((len / q).saturating_sub(K));
        if shift == 0 {
            return Err(Error::config(format!("{gb} GB holds no pair at {q} aux")));
        }
        let filled = q * (K + shift);
        for at in (0..filled).step_by(STAGE) {
            let count = STAGE.min(filled - at);
            seed(
                ((q as u64) << 40) | at as u64,
                &mut staging[..count],
                THREADS,
            );
            staging = gpu
                .stream()
                .upload(&mut part_mut(&mut arena, at, count), staging)?
                .sync()?;
        }
        let mut x = device::<f64>(&b, q * q)?;
        let flops = 2.0 * (q * q * K) as f64;
        let rounds = if q > 1024 { 3 } else { 5 };
        let mut seconds = vec![Vec::new(); WIDTHS.len()];
        let mut worst = vec![0.0_f64; WIDTHS.len()];
        let mut one = Vec::new();
        let mut top = 0.0_f64;
        for round in 0..=rounds {
            for (i, &width) in WIDTHS.iter().enumerate() {
                let s = timed(&gpu, || product(&gpu, &arena, (q, shift, width), &mut x))?;
                if round > 0 {
                    seconds[i].push(s);
                    continue;
                }
                let got = download(&b, 0, gpu.stream(), &x)?;
                if i == 0 {
                    top = got.iter().fold(0.0, |m, v| m.max(v.abs()));
                    one = got;
                } else {
                    let off = (got.iter().zip(&one)).fold(0.0_f64, |m, (g, w)| {
                        let d = (g - w).abs();
                        if d.is_nan() { f64::INFINITY } else { m.max(d) }
                    });
                    worst[i] = off / top;
                }
            }
        }
        println!(
            "n_aux {q}: operands {:.2} GB each, {:.2} GB in the arena (B̃ {shift} columns after Ã), {:.1} Gflop, {rounds} rounds",
            (q * K * 8) as f64 / 1e9,
            (filled * 8) as f64 / 1e9,
            flops / 1e9
        );
        let whole = median(&mut seconds[0]);
        for (i, &width) in WIDTHS.iter().enumerate() {
            let mid = median(&mut seconds[i]);
            let pass = worst[i] <= BAR;
            ok &= pass;
            println!(
                "  width {width:>6}  gemms {:>3}  {:>9.3} ms ({:.3} to {:.3})  {:>6.1} GFLOP/s  {:.3} of the one gemm's time  off {:.1e} {}",
                K.div_ceil(width),
                1e3 * mid,
                1e3 * seconds[i][0],
                1e3 * seconds[i][rounds - 1],
                flops / mid / 1e9,
                mid / whole,
                worst[i],
                if pass { "ok" } else { "FAIL" }
            );
        }
        drop(x);
        let n = ((flops / 2.0).cbrt() / 64.0).round() as usize * 64;
        println!(
            "  the card's Dgemm at {n}³, the same flops: {:.1} GFLOP/s",
            square(&gpu, &mut arena, n)? / 1e9
        );
    }
    println!(
        "the card's Dgemm at 4096³: {:.1} GFLOP/s",
        square(&gpu, &mut arena, 4096)? / 1e9
    );
    if !ok {
        return Err(Error::config("a cut product is past the bar"));
    }
    Ok(())
}
