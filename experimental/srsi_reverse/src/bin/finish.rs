//! `finish [CALLS]`: Srsi's finish on the device ([`fb_srsi_reverse::finish`])
//! against the host's download of y and [`host::finish`], first over
//! seeded small batches with dead modes and rows of zeros, then over
//! `CALLS` (default 4, the carried L-RSB step's) of the reverse walk's
//! sweeps of Srsi's batches at L-RSB's shapes, each batch timed both ways.
//!
//! Each batch's check: the energy within `n u Σ|terms|` of the host's, `n`
//! the terms summed (two a live mode, `2y²/D` and `y y_x/D`) and `Σ|terms|`
//! the kernel's `Σ (2y² + |y y_x|) / |D|`; the live count equal, and the
//! poles' smallest and largest `|D|` and largest `|y / D|` bit for bit.

#![allow(
    clippy::disallowed_methods,
    reason = "a harness outside the step layer: its copies and timers wait on the stream by design"
)]

use std::process::ExitCode;
use std::time::Instant;

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::part;
use fb_srsi_reverse::{BLOCKS, Batch, Card, FIELDS, Finish, finish, host, noise_floor, read_out};

/// L-RSB's core and virtual orbitals and Srsi's modes: SA(2)-CAS(12,12),
/// `d = 2n = 24`, none dropped (`02_energy/run.log`: "Srsi … (0 dropped)").
const NC: usize = 87;
const NV: usize = 431;
const M: usize = 24;

/// The reverse walk's batch width at L-RSB: 14 batches a sweep
/// (`walks.md`'s 112 slabs over 4 sweeps, 2 a batch), the smallest width
/// that makes 14 of 431.
const WIDTH: usize = 31;

/// The real run's orbital energies' ranges, hartree
/// (`.temp/nevpt2/rsb/sim/261213/02_energy/out/casscf_orbital_energies.npy`):
/// its 87 core and 431 virtual orbitals.
const CORE: (f64, f64) = (-15.745956253932055, -0.5062681689644362);
const VIRT: (f64, f64) = (0.06862656062365473, 3.3629205848359818);

/// λ's range, chosen to match the run's active orbital energies
/// `[-0.568, 0.209]`: Srsi's λ are the active space's one-particle levels.
const LAMBDA: (f64, f64) = (-0.5681395232634243, 0.20878367107626006);

/// The unit round-off, `2⁻⁵³`.
const U: f64 = f64::EPSILON / 2.0;

/// A fixed LCG: the next value in `[0, 1)`, 53 random bits.
struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn within(&mut self, (lo, hi): (f64, f64)) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    fn fill(&mut self, n: usize, range: (f64, f64)) -> Vec<f64> {
        (0..n).map(|_| self.within(range)).collect()
    }
}

/// Equal, a NaN equal to a NaN.
fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// One batch's check, printed when `say` or failed; its `|ΔE|` and bar.
fn check(what: &str, dev: (Finish, f64), want: Finish, say: bool) -> Result<(f64, f64)> {
    let (got, scale) = dev;
    let n = 2.0 * want.live as f64;
    let bar = n * U * scale;
    let diff = (got.energy - want.energy).abs();
    let ok = diff <= bar
        && got.live == want.live
        && same(got.nearest, want.nearest)
        && same(got.strongest, want.strongest)
        && same(got.largest, want.largest);
    if say || !ok {
        println!(
            "{what}: E {:.15e} host {:.15e}, |ΔE| {diff:.3e} against n u Σ|terms| {bar:.3e}; \
             live {} host {}; nearest {:e} host {:e}; strongest {:e} host {:e}; largest {:e} \
             host {:e}: {}",
            got.energy,
            want.energy,
            got.live,
            want.live,
            got.nearest,
            want.nearest,
            got.strongest,
            want.strongest,
            got.largest,
            want.largest,
            if ok { "pass" } else { "FAIL" }
        );
    }
    if ok {
        Ok((diff, bar))
    } else {
        Err(Error::numerical(format!(
            "{what}: the device's finish differs"
        )))
    }
}

/// The device's finish of `batch` over its uploaded inputs, synced, read.
fn device(
    card: &Card<'_>,
    batch: Batch,
    y: &impl fb_core_gpu::device::DeviceSlice<f64>,
    inputs: (&[f64], &[f64], &[f64]),
    dead: Option<f64>,
) -> Result<(Finish, f64)> {
    let (lambda, ec, ev) = inputs;
    let (lambda, ec, ev) = (card.upload(lambda)?, card.upload(ec)?, card.upload(ev)?);
    let mut partials = card.alloc(FIELDS * BLOCKS);
    let mut out = card.alloc(FIELDS);
    finish(
        card.gpu,
        batch,
        y,
        &lambda,
        (&ec, &ev),
        dead,
        &mut partials,
        &mut out,
    )?;
    let host = card.budget.pinned::<f64>(0, FIELDS);
    let host = card.gpu.stream().download(host, &out)?.sync()?;
    Ok(read_out(&host))
}

/// The seeded small batches: every case with and without dead modes, a
/// row of zeros (tuple 0, both rows), a direct row of zeros beside a live
/// exchange row (tuple 1), and in every third tuple one mode whose two
/// numerators sit at `1e-17` of the tuple's scale, dead in the uniform walk.
fn seeded(card: &Card<'_>) -> Result<()> {
    for (case, &(nc, nv, b0, nb, m)) in [(5, 7, 2, 3, 6), (3, 4, 0, 4, 40), (2, 9, 8, 1, 1)]
        .iter()
        .enumerate()
    {
        let batch = Batch { nc, nv, m, b0, nb };
        let mut rng = Lcg(1 + case as u64);
        let ec = rng.fill(nc, CORE);
        let ev = rng.fill(nv, VIRT);
        let lambda = rng.fill(m, LAMBDA);
        let mut y = rng.fill(batch.y_len(), (-1e-2, 1e-2));
        let rows = batch.tuples() * m;
        y[..m].fill(0.0);
        y[rows..rows + m].fill(0.0);
        if batch.tuples() > 1 {
            y[m..2 * m].fill(0.0);
        }
        for t in (2..batch.tuples()).step_by(3) {
            let k = t % m;
            y[t * m + k] = 1e-19;
            y[rows + t * m + k] = -1e-19;
        }
        let y_dev = card.upload(&y)?;
        for dead in [None, Some(noise_floor(2 * m))] {
            let want = host::finish(batch, &y, &lambda, (&ec, &ev), dead);
            let got = device(card, batch, &y_dev, (&lambda, &ec, &ev), dead)?;
            let modes = (batch.tuples() * m) as u64;
            let what = format!(
                "seeded {batch:?}, {}: {} of {modes} modes dead",
                if dead.is_some() { "uniform" } else { "own" },
                modes - want.live
            );
            check(&what, got, want, true)?;
            if dead.is_some() && want.live == modes {
                return Err(Error::numerical(format!("{what}: no mode is dead")));
            }
        }
    }
    Ok(())
}

/// `calls` sweeps of L-RSB's batches, each timed on the host path (y's
/// download into pinned memory, then [`host::finish`]) and on the device
/// path (the kernel and its six doubles down), each synced.
fn lrsb(card: &Card<'_>, calls: usize) -> Result<()> {
    let mut rng = Lcg(6012);
    let ec = rng.fill(NC, CORE);
    let ev = rng.fill(NV, VIRT);
    let lambda = rng.fill(M, LAMBDA);
    let widest = Batch {
        nc: NC,
        nv: NV,
        m: M,
        b0: 0,
        nb: WIDTH,
    };
    let start = Instant::now();
    let y = card.upload(&rng.fill(widest.y_len(), (-1e-2, 1e-2)))?;
    println!(
        "L-RSB: nc {NC}, nv {NV}, m {M}, width {WIDTH}: y {:.3} GB at the widest, seeded and up in \
         {:.1} s",
        (widest.y_len() * 8) as f64 / 1e9,
        start.elapsed().as_secs_f64()
    );
    let (lambda_d, ec_d, ev_d) = (card.upload(&lambda)?, card.upload(&ec)?, card.upload(&ev)?);
    let mut partials = card.alloc(FIELDS * BLOCKS);
    let mut out = card.alloc(FIELDS);
    let mut pinned = Some(card.budget.pinned::<f64>(0, widest.y_len()));
    let mut out_h = Some(card.budget.pinned::<f64>(0, FIELDS));
    let stream = card.gpu.stream();
    let (mut down_s, mut host_s, mut dev_s) = (0.0, 0.0, 0.0);
    let (mut e_host, mut e_dev, mut bar_all, mut batches) = (0.0, 0.0, 0.0, 0);
    let (mut live, mut worst) = (0_u64, 0.0_f64);
    for call in 0..calls {
        let mut b0 = 0;
        while b0 < NV {
            let nb = WIDTH.min(NV - b0);
            let batch = Batch {
                nc: NC,
                nv: NV,
                m: M,
                b0,
                nb,
            };
            let len = batch.y_len();
            // The host path: y down, then finish.
            stream.sync()?;
            let t = Instant::now();
            let got = stream
                .download(pinned.take().unwrap(), &part(&y, 0, len))?
                .sync()?;
            let downloaded = t.elapsed().as_secs_f64();
            let want = host::finish(batch, &got[..len], &lambda, (&ec, &ev), None);
            let hosted = t.elapsed().as_secs_f64();
            pinned = Some(got);
            // The device path: the kernel, then its six doubles down.
            stream.sync()?;
            let t = Instant::now();
            finish(
                card.gpu,
                batch,
                &y,
                &lambda_d,
                (&ec_d, &ev_d),
                None,
                &mut partials,
                &mut out,
            )?;
            let read = stream.download(out_h.take().unwrap(), &out)?.sync()?;
            let deviced = t.elapsed().as_secs_f64();
            let dev = read_out(&read);
            out_h = Some(read);
            let first = call == 0 && (b0 == 0 || b0 + nb == NV);
            let (diff, bar) = check(&format!("call {call}, batch {b0}+{nb}"), dev, want, first)?;
            worst = worst.max(diff / bar);
            down_s += downloaded;
            host_s += hosted;
            dev_s += deviced;
            e_host += want.energy;
            e_dev += dev.0.energy;
            bar_all += bar;
            live += want.live;
            batches += 1;
            b0 += nb;
        }
    }
    println!(
        "{calls} sweeps, {batches} batches: E {e_dev:.15e} host {e_host:.15e}, |ΔE| {:.3e} \
         against Σ n u Σ|terms| {bar_all:.3e}; worst batch |ΔE| / bar {worst:.3e}; {live} live \
         modes of {}, every batch's poles equal",
        (e_dev - e_host).abs(),
        calls * NV * NV * NC * M
    );
    println!(
        "host: {host_s:.3} s ({down_s:.3} s y's download, {:.3} s finish); device: {dev_s:.3} s \
         (kernel and its six doubles down); saved {:.3} s",
        host_s - down_s,
        host_s - dev_s
    );
    if (e_dev - e_host).abs() > bar_all {
        return Err(Error::numerical("the step's energy is past its bar"));
    }
    Ok(())
}

fn run() -> Result<()> {
    let calls = match std::env::args().nth(1) {
        Some(s) => s
            .parse()
            .map_err(|e| Error::config(format!("CALLS {s}: {e}")))?,
        None => 4,
    };
    fb_srsi_reverse::with_card(|card| {
        seeded(card)?;
        lrsb(card, calls)
    })
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("finish: {e}");
            ExitCode::FAILURE
        }
    }
}
