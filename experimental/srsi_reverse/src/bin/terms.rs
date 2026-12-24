//! `terms [CALLS]`: Srsi's two host passes end to end, today's against the
//! two kernels. First seeded small batches at 0, 1 and 2 bras, then `CALLS`
//! (default 4, the carried L-RSB step's) of the reverse walk's sweeps of
//! Srsi's batches at L-RSB's shapes, one bra each (SA(2)), each batch
//! timed both ways in one process.
//!
//! - **Host**, as the walk runs it today: the bras' y and y down into the
//!   host end, Δ, [`host::finish`], [`host::Terms::walk`], and the terms'
//!   four runs up (a's, ȳ's own rows', w and Δ), each copy synced.
//! - **Device**: [`finish`] and its six doubles down, then [`terms`] and
//!   its sums down, each synced; the rows stay on the card.
//!
//! Each batch's check, untimed: finish's energy within `n u Σ|terms|` and
//! its live count and poles bit for bit (`finish`'s harness's); g, w, p,
//! each bra's g and q, and Δ elementwise within `16 u κ S` of the host's,
//! `κ = (|λ_k| + |e_r| + |e_s| + |e_i|) / |D|` and `S` the element's
//! summed absolute terms (`|g|`, `2|g| + |g_x|`, `4|g| + |g_x|`, `|g_I|`,
//! `2|g_I|`; Δ's `|e_r| + |e_s| + |e_i|` at `κ = 1`); and each orbital
//! bar's and coupling's terms within `n u Σ|terms|`, `n` the products and
//! tuple sums it adds, `(m + 1)` a tuple.

#![allow(
    clippy::disallowed_methods,
    reason = "a harness outside the step layer: its copies and timers wait on the stream by design"
)]

use std::process::ExitCode;
use std::time::Instant;

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Stream, part, part_mut};
use fb_srsi_reverse::inputs::{CORE, LAMBDA, Lcg, M, NC, NV, U, VIRT, WIDTH};
use fb_srsi_reverse::{
    BLOCKS, Batch, Card, FIELDS, Finish, dots_len, finish, host, outputs, read_out, sums_len, terms,
};

/// L-RSB's bras a ket: SA(2), each ket's walk carries the other state.
const NBRA: usize = 1;

/// Equal, a NaN equal to a NaN.
fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// The batch's inputs on the host.
struct Inputs<'a> {
    lambda: &'a [f64],
    ec: &'a [f64],
    ev: &'a [f64],
}

/// The device's outputs of one batch.
struct Device {
    a: DeviceBuf<f64>,
    yt: DeviceBuf<f64>,
    w: DeviceBuf<f64>,
    delta: DeviceBuf<f64>,
    dots: DeviceBuf<f64>,
    sums: DeviceBuf<f64>,
    partials: DeviceBuf<f64>,
    out: DeviceBuf<f64>,
}

impl Device {
    fn new(card: &Card<'_>, widest: Batch, nbra: usize) -> Self {
        let rows = widest.tuples() * widest.m;
        Device {
            a: card.alloc((1 + nbra) * rows),
            yt: card.alloc((1 + nbra) * rows),
            w: card.alloc(rows),
            delta: card.alloc(widest.tuples()),
            dots: card.alloc(dots_len(widest, nbra)),
            sums: card.alloc(sums_len(nbra, widest.nc, widest.nv)),
            partials: card.alloc(FIELDS * BLOCKS),
            out: card.alloc(FIELDS),
        }
    }
}

/// The host's outputs of one batch, where the walk's host end holds them,
/// and its sums.
struct HostOut<'a> {
    g: &'a [f64],
    gb: &'a [f64],
    p: &'a [f64],
    q: &'a [f64],
    w: &'a [f64],
    delta: &'a [f64],
    core: &'a [f64],
    virt: &'a [f64],
    couplings: &'a [f64],
}

/// What the checks found over a batch: the elements not bitwise the
/// host's, the worst element's `|Δ| / bar`, and the worst sum's.
#[derive(Default, Clone, Copy)]
struct Seen {
    elements: u64,
    differ: u64,
    worst: f64,
    worst_sum: f64,
}

impl Seen {
    fn add(&mut self, other: Seen) {
        self.elements += other.elements;
        self.differ += other.differ;
        self.worst = self.worst.max(other.worst);
        self.worst_sum = self.worst_sum.max(other.worst_sum);
    }
}

/// `len` doubles of `from` down into `buf`, synced.
fn down(
    on: &Stream,
    buf: PinnedBuf<f64>,
    from: &impl DeviceSlice<f64>,
    len: usize,
) -> Result<PinnedBuf<f64>> {
    on.download(buf, &part(from, 0, len))?.sync()
}

/// The walk's `up`: the run of `src` from `from`, `len` doubles, up into
/// `dst` as one row, synced.
fn up(
    on: &Stream,
    dst: &mut impl DeviceSliceMut<f64>,
    len: usize,
    src: PinnedBuf<f64>,
    from: usize,
) -> Result<PinnedBuf<f64>> {
    if len == 0 {
        return Ok(src);
    }
    let n = i32::try_from(len).map_err(|_| Error::config("a run past i32"))?;
    on.upload_2d(&mut part_mut(dst, 0, len), n, (src, from), n, (n, 1))?
        .sync()
}

/// The device's outputs of `batch` at `nbra` bras against the host's.
fn check_terms(
    card: &Card<'_>,
    (batch, nbra): (Batch, usize),
    inputs: &Inputs<'_>,
    want: &HostOut<'_>,
    dev: &Device,
    mut buf: PinnedBuf<f64>,
) -> Result<(Seen, PinnedBuf<f64>)> {
    let Batch { nc, nv, m, b0, nb } = batch;
    let Inputs { lambda, ec, ev } = *inputs;
    let tuples = batch.tuples();
    let rows = tuples * m;
    let on = card.gpu.stream();
    let mut seen = Seen::default();
    let fail = |what: &str, at: usize, got: f64, want: f64, bar: f64| {
        Error::numerical(format!(
            "{batch:?} at {nbra} bras: {what}[{at}] {got:e} host {want:e}, |Δ| {:e} past {bar:e}",
            (got - want).abs()
        ))
    };
    // Each tuple's (κ numerator less |λ|, D) by mode: the elements' bars.
    let ctx = |t: usize| {
        let (i, s, r) = (t % nc, (t / nc) % nv, t / (nc * nv));
        (ev[b0 + r].abs() + ev[s].abs() + ec[i].abs(), want.delta[t])
    };
    // An element's check at its bar `16 u κ S`.
    let mut elem = |what: &str, at: usize, got: f64, host: f64, kappa: f64, scale: f64| {
        seen.elements += 1;
        if same(got, host) {
            return Ok(());
        }
        seen.differ += 1;
        let bar = 16.0 * U * kappa * scale;
        let diff = (got - host).abs();
        if diff.is_nan() || diff > bar {
            return Err(fail(what, at, got, host, bar));
        }
        seen.worst = seen.worst.max(diff / bar);
        Ok(())
    };
    // Δ.
    buf = down(on, buf, &dev.delta, tuples)?;
    for t in 0..tuples {
        let (e, _) = ctx(t);
        elem("Δ", t, buf[t], want.delta[t], 1.0, e)?;
    }
    // g and each g_I, then w, p and each q_I.
    buf = down(on, buf, &dev.a, (1 + nbra) * rows)?;
    for t in 0..tuples {
        let (e, delta) = ctx(t);
        for (k, &l) in lambda.iter().enumerate() {
            let den = l + delta;
            let kappa = (l.abs() + e) / den.abs();
            let at = t * m + k;
            elem("g", at, buf[at], want.g[at], kappa, want.g[at].abs())?;
            for r in 0..nbra {
                let at = r * rows + at;
                let host = want.gb[at];
                elem("g_I", at, buf[rows + at], host, kappa, host.abs())?;
            }
        }
    }
    let gx = |at: usize| want.w[at] - 2.0 * want.g[at];
    let w_scale = |at: usize| 2.0 * want.g[at].abs() + gx(at).abs();
    buf = down(on, buf, &dev.w, rows)?;
    for t in 0..tuples {
        let (e, delta) = ctx(t);
        for (k, &l) in lambda.iter().enumerate() {
            let kappa = (l.abs() + e) / (l + delta).abs();
            let at = t * m + k;
            elem("w", at, buf[at], want.w[at], kappa, w_scale(at))?;
        }
    }
    buf = down(on, buf, &dev.yt, (1 + nbra) * rows)?;
    for t in 0..tuples {
        let (e, delta) = ctx(t);
        for (k, &l) in lambda.iter().enumerate() {
            let kappa = (l.abs() + e) / (l + delta).abs();
            let at = t * m + k;
            let p_scale = 4.0 * want.g[at].abs() + gx(at).abs();
            elem("p", at, buf[at], want.p[at], kappa, p_scale)?;
            for r in 0..nbra {
                let at = r * rows + at;
                let host = want.q[at];
                elem(
                    "q_I",
                    at,
                    buf[rows + at],
                    host,
                    kappa,
                    2.0 * want.gb[at].abs(),
                )?;
            }
        }
    }
    // The sums: the core bars, the virtual, the couplings.
    let n_out = outputs(nbra, nc, nv);
    buf = down(on, buf, &dev.sums, 2 * n_out)?;
    let sets = 1 + nbra;
    for e in 0..n_out {
        let (host, count) = if e < sets * nc {
            (want.core[e], nb * nv)
        } else if e < sets * (nc + nv) {
            let v = (e - sets * nc) % nv;
            let own = if (b0..b0 + nb).contains(&v) {
                nv * nc
            } else {
                0
            };
            (want.virt[e - sets * nc], own + nb * nc)
        } else {
            (want.couplings[e - sets * (nc + nv)], tuples)
        };
        let bar = ((m + 1) * count) as f64 * U * buf[n_out + e];
        let diff = (buf[e] - host).abs();
        if diff.is_nan() || diff > bar {
            return Err(fail("sums", e, buf[e], host, bar));
        }
        if bar > 0.0 {
            seen.worst_sum = seen.worst_sum.max(diff / bar);
        }
    }
    Ok((seen, buf))
}

/// The host end's offsets, as the walk lays it: y (direct, exchange), the
/// bras' y, a's terms (g, each g_I), ȳ's (p, each q_I), w, Δ.
struct Layout {
    rows: usize,
    read: usize,
    y_at: usize,
    w_at: usize,
    delta_at: usize,
    len: usize,
}

impl Layout {
    fn of(batch: Batch, nbra: usize) -> Self {
        let rows = batch.tuples() * batch.m;
        let terms = 1 + nbra;
        let read = (2 + nbra) * rows;
        let (y_at, w_at) = (read + terms * rows, read + 2 * terms * rows);
        let delta_at = w_at + rows;
        Layout {
            rows,
            read,
            y_at,
            w_at,
            delta_at,
            len: delta_at + batch.tuples(),
        }
    }
}

/// One batch's host terms over its host end `end`, with fresh sums:
/// `(core, virt, couplings)`.
fn host_terms(
    (batch, nbra): (Batch, usize),
    inputs: &Inputs<'_>,
    end: &mut [f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let l = Layout::of(batch, nbra);
    let rows = l.rows;
    let mut core = vec![0.0; (1 + nbra) * batch.nc];
    let mut virt = vec![0.0; (1 + nbra) * batch.nv];
    let mut couplings = vec![0.0; nbra];
    let (yh, rest) = end.split_at_mut(2 * rows);
    let (ysh, rest) = rest.split_at_mut(nbra * rows);
    let (g, rest) = rest.split_at_mut(rows);
    let (gb, rest) = rest.split_at_mut(nbra * rows);
    let (p, rest) = rest.split_at_mut(rows);
    let (q, rest) = rest.split_at_mut(nbra * rows);
    let (w, _) = rest.split_at_mut(rows);
    host::Terms {
        g,
        gb,
        p,
        q,
        w,
        ys: ysh,
        couplings: &mut couplings,
        core_bar: &mut core,
        virt_bar: &mut virt,
    }
    .walk(batch, yh, inputs.lambda, (inputs.ec, inputs.ev));
    (core, virt, couplings)
}

/// The host end's outputs and the sums, for the check.
fn host_out<'a>(
    (batch, nbra): (Batch, usize),
    end: &'a [f64],
    sums: &'a (Vec<f64>, Vec<f64>, Vec<f64>),
) -> HostOut<'a> {
    let l = Layout::of(batch, nbra);
    let rows = l.rows;
    HostOut {
        g: &end[l.read..l.read + rows],
        gb: &end[l.read + rows..l.y_at],
        p: &end[l.y_at..l.y_at + rows],
        q: &end[l.y_at + rows..l.w_at],
        w: &end[l.w_at..l.delta_at],
        delta: &end[l.delta_at..l.len],
        core: &sums.0,
        virt: &sums.1,
        couplings: &sums.2,
    }
}

/// finish's read, the two passes' seconds, and the two host buffers back.
type DeviceRun = ((Finish, f64), f64, f64, PinnedBuf<f64>, PinnedBuf<f64>);

/// The device's two passes over `batch`: finish and its six doubles down,
/// then the terms and their sums down; finish's read, and the seconds of
/// each.
#[allow(
    clippy::too_many_arguments,
    reason = "the batch, its inputs on the device and its outputs"
)]
fn device(
    card: &Card<'_>,
    (batch, nbra): (Batch, usize),
    (y, ys): (&DeviceBuf<f64>, &DeviceBuf<f64>),
    (lambda, ec, ev): (&DeviceBuf<f64>, &DeviceBuf<f64>, &DeviceBuf<f64>),
    dev: &mut Device,
    out_h: PinnedBuf<f64>,
    sums_h: PinnedBuf<f64>,
) -> Result<DeviceRun> {
    let on = card.gpu.stream();
    let rows = batch.tuples() * batch.m;
    on.sync()?;
    let t = Instant::now();
    finish(
        card.gpu,
        batch,
        y,
        lambda,
        (ec, ev),
        None,
        &mut dev.partials,
        &mut dev.out,
    )?;
    let out_h = on.download(out_h, &dev.out)?.sync()?;
    let finished = t.elapsed().as_secs_f64();
    let read = read_out(&out_h);
    let t = Instant::now();
    terms(
        card.gpu,
        (batch, nbra),
        (y, &part(ys, 0, (nbra * rows).max(1))),
        lambda,
        (ec, ev),
        (&mut dev.a, &mut dev.yt),
        (&mut dev.w, &mut dev.delta),
        &mut dev.dots,
        &mut dev.sums,
    )?;
    let n = sums_len(nbra, batch.nc, batch.nv);
    let sums_h = down(on, sums_h, &dev.sums, n)?;
    let termed = t.elapsed().as_secs_f64();
    Ok((read, finished, termed, out_h, sums_h))
}

/// finish's check, as `finish`'s harness makes it: its `|ΔE| / bar`.
fn check_finish(what: &str, (got, scale): (Finish, f64), want: Finish) -> Result<f64> {
    let bar = 2.0 * want.live as f64 * U * scale;
    let diff = (got.energy - want.energy).abs();
    let ok = diff <= bar
        && got.live == want.live
        && same(got.nearest, want.nearest)
        && same(got.strongest, want.strongest)
        && same(got.largest, want.largest);
    if !ok {
        return Err(Error::numerical(format!(
            "{what}: the device's finish differs: E {:e} host {:e}, bar {bar:e}, live {} host {}",
            got.energy, want.energy, got.live, want.live
        )));
    }
    Ok(if bar > 0.0 { diff / bar } else { 0.0 })
}

/// The seeded small batches at 1, 2 and 0 bras: tuple 0's rows (direct,
/// exchange and every bra's) zero, tuple 1's direct row zero beside its
/// live exchange row.
fn seeded(card: &Card<'_>) -> Result<()> {
    let cases = [(5, 7, 2, 3, 6, 1), (3, 4, 0, 4, 40, 2), (2, 9, 8, 1, 1, 0)];
    for (case, &(nc, nv, b0, nb, m, nbra)) in cases.iter().enumerate() {
        let batch = Batch { nc, nv, m, b0, nb };
        let mut rng = Lcg(15 + case as u64);
        let ec = rng.fill(nc, CORE);
        let ev = rng.fill(nv, VIRT);
        let lambda = rng.fill(m, LAMBDA);
        let l = Layout::of(batch, nbra);
        let rows = l.rows;
        let mut y = rng.fill((2 + nbra) * rows, (-1e-2, 1e-2));
        for x in 0..2 + nbra {
            y[x * rows..x * rows + m].fill(0.0);
        }
        if batch.tuples() > 1 {
            y[m..2 * m].fill(0.0);
        }
        let inputs = Inputs {
            lambda: &lambda,
            ec: &ec,
            ev: &ev,
        };
        let y_d = card.upload(&y[..2 * rows])?;
        let ys_d = card.upload(&y[2 * rows..])?;
        let (lambda_d, ec_d, ev_d) = (card.upload(&lambda)?, card.upload(&ec)?, card.upload(&ev)?);
        let mut dev = Device::new(card, batch, nbra);
        let mut end = vec![0.0; l.len];
        end[..y.len()].copy_from_slice(&y);
        host::deltas(batch, (&ec, &ev), &mut end[l.delta_at..l.len]);
        let fin = host::finish(batch, &end[..2 * rows], &lambda, (&ec, &ev), None);
        let sums = host_terms((batch, nbra), &inputs, &mut end);
        let out_h = card.budget.pinned::<f64>(0, FIELDS);
        let sums_h = card.budget.pinned::<f64>(0, sums_len(nbra, nc, nv));
        let (read, ..) = device(
            card,
            (batch, nbra),
            (&y_d, &ys_d),
            (&lambda_d, &ec_d, &ev_d),
            &mut dev,
            out_h,
            sums_h,
        )?;
        let what = format!("seeded {batch:?} at {nbra} bras");
        let f = check_finish(&what, read, fin)?;
        let buf = card
            .budget
            .pinned::<f64>(0, (1 + nbra) * rows + 2 * outputs(nbra, nc, nv));
        let want = host_out((batch, nbra), &end, &sums);
        let (seen, _) = check_terms(card, (batch, nbra), &inputs, &want, &dev, buf)?;
        println!(
            "{what}: pass; finish |ΔE| / bar {f:.3e}; {} elements, {} not bitwise (worst |Δ| / \
             bar {:.3e}); sums' worst |Δ| / bar {:.3e}",
            seen.elements, seen.differ, seen.worst, seen.worst_sum
        );
    }
    Ok(())
}

/// The seconds of a step's batches, each path's parts.
#[derive(Default)]
struct Seconds {
    down: f64,
    finish: f64,
    terms: f64,
    up: f64,
    dev_finish: f64,
    dev_terms: f64,
}

/// `calls` sweeps of L-RSB's batches at one bra, each timed both ways.
fn lrsb(card: &Card<'_>, calls: usize) -> Result<()> {
    let mut rng = Lcg(6015);
    let ec = rng.fill(NC, CORE);
    let ev = rng.fill(NV, VIRT);
    let lambda = rng.fill(M, LAMBDA);
    let inputs = Inputs {
        lambda: &lambda,
        ec: &ec,
        ev: &ev,
    };
    let widest = Batch {
        nc: NC,
        nv: NV,
        m: M,
        b0: 0,
        nb: WIDTH,
    };
    let wl = Layout::of(widest, NBRA);
    let start = Instant::now();
    let y = card.upload(&rng.fill(widest.y_len(), (-1e-2, 1e-2)))?;
    let ys = card.upload(&rng.fill(NBRA * wl.rows, (-1e-2, 1e-2)))?;
    println!(
        "L-RSB: nc {NC}, nv {NV}, m {M}, width {WIDTH}, {NBRA} bra: y and the bra's {:.3} GB, the \
         host end {:.3} GB at the widest, seeded and up in {:.1} s",
        ((2 + NBRA) * wl.rows * 8) as f64 / 1e9,
        (wl.len * 8) as f64 / 1e9,
        start.elapsed().as_secs_f64()
    );
    let (lambda_d, ec_d, ev_d) = (card.upload(&lambda)?, card.upload(&ec)?, card.upload(&ev)?);
    let mut dev = Device::new(card, widest, NBRA);
    let mut end = Some(card.budget.pinned::<f64>(0, wl.len));
    let mut buf = Some(card.budget.pinned::<f64>(0, (1 + NBRA) * wl.rows));
    let mut out_h = Some(card.budget.pinned::<f64>(0, FIELDS));
    let mut sums_h = Some(card.budget.pinned::<f64>(0, sums_len(NBRA, NC, NV)));
    let on = card.gpu.stream();
    let mut secs = Seconds::default();
    let mut seen = Seen::default();
    let (mut worst_e, mut batches) = (0.0_f64, 0);
    let (mut e_host, mut e_dev) = (0.0, 0.0);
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
            let l = Layout::of(batch, NBRA);
            let rows = l.rows;
            // The host path, as the walk runs it: the bras' y down, aside,
            // then y down; Δ, finish, the terms; their four runs up.
            on.sync()?;
            let t = Instant::now();
            let mut h = end.take().unwrap();
            h = down(on, h, &ys, NBRA * rows)?;
            h.copy_within(..NBRA * rows, 2 * rows);
            h = down(on, h, &y, 2 * rows)?;
            let t_down = t.elapsed().as_secs_f64();
            host::deltas(batch, (&ec, &ev), &mut h[l.delta_at..l.len]);
            let fin = host::finish(batch, &h[..2 * rows], &lambda, (&ec, &ev), None);
            let t_finish = t.elapsed().as_secs_f64();
            let sums = host_terms((batch, NBRA), &inputs, &mut h[..l.len]);
            let t_terms = t.elapsed().as_secs_f64();
            h = up(on, &mut dev.a, (1 + NBRA) * rows, h, l.read)?;
            h = up(on, &mut dev.yt, (1 + NBRA) * rows, h, l.y_at)?;
            h = up(on, &mut dev.w, rows, h, l.w_at)?;
            h = up(on, &mut dev.delta, batch.tuples(), h, l.delta_at)?;
            let t_up = t.elapsed().as_secs_f64();
            secs.down += t_down;
            secs.finish += t_finish - t_down;
            secs.terms += t_terms - t_finish;
            secs.up += t_up - t_terms;
            // The device path; it overwrites what the host path put up.
            let (read, f_s, t_s, o, s) = device(
                card,
                (batch, NBRA),
                (&y, &ys),
                (&lambda_d, &ec_d, &ev_d),
                &mut dev,
                out_h.take().unwrap(),
                sums_h.take().unwrap(),
            )?;
            (out_h, sums_h) = (Some(o), Some(s));
            secs.dev_finish += f_s;
            secs.dev_terms += t_s;
            // The checks, untimed.
            let what = format!("call {call}, batch {b0}+{nb}");
            worst_e = worst_e.max(check_finish(&what, read, fin)?);
            e_host += fin.energy;
            e_dev += read.0.energy;
            let want = host_out((batch, NBRA), &h, &sums);
            let (got, b) = check_terms(
                card,
                (batch, NBRA),
                &inputs,
                &want,
                &dev,
                buf.take().unwrap(),
            )?;
            buf = Some(b);
            end = Some(h);
            if call == 0 && (b0 == 0 || b0 + nb == NV) {
                println!(
                    "{what}: pass; finish |ΔE| / bar {:.3e}; {} elements, {} not bitwise; sums' \
                     worst |Δ| / bar {:.3e}",
                    check_finish(&what, read, fin)?,
                    got.elements,
                    got.differ,
                    got.worst_sum
                );
            }
            seen.add(got);
            batches += 1;
            b0 += nb;
        }
    }
    let host_s = secs.down + secs.finish + secs.terms + secs.up;
    let dev_s = secs.dev_finish + secs.dev_terms;
    println!(
        "{calls} sweeps, {batches} batches: every batch passes. E {e_dev:.15e} host {e_host:.15e}; \
         finish's worst |ΔE| / bar {worst_e:.3e}; {} elements, {} not bitwise (worst |Δ| / bar \
         {:.3e}); the sums' worst |Δ| / bar {:.3e}",
        seen.elements, seen.differ, seen.worst, seen.worst_sum
    );
    println!(
        "host: {host_s:.3} s ({:.3} s the bras' y and y down, {:.3} s Δ and finish, {:.3} s the \
         terms, {:.3} s their four runs up)",
        secs.down, secs.finish, secs.terms, secs.up
    );
    println!(
        "device: {dev_s:.3} s ({:.3} s finish and its six doubles down, {:.3} s the terms and \
         their sums down); saved {:.3} s",
        secs.dev_finish,
        secs.dev_terms,
        host_s - dev_s
    );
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
            eprintln!("terms: {e}");
            ExitCode::FAILURE
        }
    }
}
