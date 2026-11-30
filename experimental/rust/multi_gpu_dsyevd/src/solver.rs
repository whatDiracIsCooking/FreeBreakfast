//! `dsyevd` over two GPUs by one spectrum split.
//!
//! The vendor's `dsyevd` spends most of its time in the tridiagonalization,
//! a memory-bound level-2 reduction that runs far below the cards' level-3
//! rate and has no step two cards can share cheaply. A spectrum split trades
//! it for level-3 work:
//!
//! 1. `S = sign(A - sigma I)` by the dynamically weighted Halley iteration
//!    (QDWH) in its Cholesky form, `sigma` near the median eigenvalue. `X`
//!    lives half its columns on each card; an iteration is a `syrk` and two
//!    triangular solves on each card's half, and one Cholesky factorization
//!    on device 0, with the lower triangles of the partial `X X^T` and of
//!    the factor crossing between the cards.
//! 2. Each card takes one of the two projectors `(I -+ S) / 2` and builds an
//!    orthonormal basis `V` of its range from the projector's own columns:
//!    Cholesky-QR, one more application of the projector, Cholesky-QR again.
//! 3. Each card forms `V^T A V`, of about half the order, runs the vendor's
//!    `dsyevd` on it, and multiplies the eigenvectors back by `V`.
//!
//! Device 0 holds the eigenvalues below `sigma` and device 1 those above, so
//! the two results concatenated are `dsyevd`'s output: eigenvalues ascending,
//! orthonormal eigenvectors in the matching columns.

use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread;
use std::time::Instant;

use crate::device::{Buffer, DevicePtr, Error, Gpu, Op, Result, Side, View, device_count};
use crate::host;

/// Below this order [`syevd`] runs the vendor's solver on one device: the
/// split's level-3 work only overtakes the tridiagonalization it replaces
/// from about here on two A100s.
pub const SPLIT_MIN_ORDER: usize = 14_000;

/// Steps of the power iteration that bounds `||A - sigma I||`.
const POWER_STEPS: usize = 16;

/// The sign iteration has converged when `|n - ||X||_F^2|` is below this at
/// two checks in a row: every eigenvalue of `X` is then within about `1e-15`
/// of +-1, by the iteration's cubic convergence.
const SIGN_TOLERANCE: f64 = 1e-5;

/// More sign iterations than this means an eigenvalue sits on the shift.
const SIGN_MAX_ITERATIONS: usize = 40;

/// The selected columns of a projector make its basis when the smallest
/// pivot of their Gram matrix's Cholesky factor is at least this fraction of
/// the largest: the factor's condition number is then about `1e6` at worst,
/// and the first pass leaves the basis orthonormal to `1e-4`, which the
/// second pass takes to rounding.
const BASIS_PIVOT_RATIO: f64 = 1e-6;

/// Whether `FB_DSYEVD_TRACE` asks for the iteration's progress on stderr.
fn trace() -> bool {
    std::env::var_os("FB_DSYEVD_TRACE").is_some()
}

/// Seconds spent in each part of a split solve, as device 0 saw them, and
/// how the spectrum fell.
#[derive(Debug, Clone, Default)]
pub struct Timings {
    /// Handles, the upload of each card's half and the shift estimate.
    pub setup: f64,
    /// The power iteration and the scaling.
    pub norm: f64,
    /// The sign iteration.
    pub sign: f64,
    pub sign_iterations: usize,
    /// The exchange of the halves of `S` and the projector.
    pub exchange: f64,
    /// The orthonormal basis of the projector's range.
    pub basis: f64,
    /// `V^T A V`, with `A` gathered from the two cards or read from the host.
    pub project: f64,
    /// The vendor's `dsyevd` on the projected matrix.
    pub leaf: f64,
    /// `V` times the eigenvectors, and the download.
    pub back: f64,
    /// Wall-clock of the whole call, the host's symmetrization included.
    pub total: f64,
    /// The orders of the two projected problems.
    pub split: (usize, usize),
    /// Whether a card fell back from selected columns to a random sketch
    /// for its basis.
    pub sketched: bool,
}

/// The caller's matrix, shared by the two device threads: both read it until
/// each has said it is done, then each writes its own columns.
#[derive(Clone, Copy)]
struct HostColumns {
    ptr: *mut f64,
    rows: usize,
}

// SAFETY: the threads read concurrently and write disjoint columns, in that
// order, the order kept by the acknowledgements in `worker`.
unsafe impl Send for HostColumns {}

impl HostColumns {
    /// # Safety
    /// No thread writes these columns while the slice lives.
    unsafe fn read(&self, first: usize, count: usize) -> &[f64] {
        unsafe { std::slice::from_raw_parts(self.ptr.add(first * self.rows), count * self.rows) }
    }

    /// # Safety
    /// No other thread reads or writes these columns while the slice lives.
    #[allow(clippy::mut_from_ref)]
    unsafe fn write(&self, first: usize, count: usize) -> &mut [f64] {
        unsafe {
            std::slice::from_raw_parts_mut(self.ptr.add(first * self.rows), count * self.rows)
        }
    }
}

enum Message {
    Pointer(DevicePtr),
    Value(f64),
    Values(Vec<f64>),
    Done,
}

/// One device thread's end of the pair of channels between the two.
struct Link {
    tx: Sender<Message>,
    rx: Receiver<Message>,
}

impl Link {
    fn send(&self, message: Message) -> Result<()> {
        self.tx
            .send(message)
            .map_err(|_| Error("the other device's thread failed".into()))
    }

    fn receive(&self) -> Result<Message> {
        self.rx
            .recv()
            .map_err(|_| Error("the other device's thread failed".into()))
    }

    fn pointer(&self) -> Result<DevicePtr> {
        match self.receive()? {
            Message::Pointer(p) => Ok(p),
            _ => Err(Error("protocol: expected a pointer".into())),
        }
    }

    fn value(&self) -> Result<f64> {
        match self.receive()? {
            Message::Value(v) => Ok(v),
            _ => Err(Error("protocol: expected a value".into())),
        }
    }

    fn values(&self) -> Result<Vec<f64>> {
        match self.receive()? {
            Message::Values(v) => Ok(v),
            _ => Err(Error("protocol: expected values".into())),
        }
    }

    fn done(&self) -> Result<()> {
        match self.receive()? {
            Message::Done => Ok(()),
            _ => Err(Error("protocol: expected an acknowledgement".into())),
        }
    }
}

/// The weights `(a, b, c)` of one dynamically weighted Halley step
/// `x (a + b x^2) / (1 + c x^2)`, the best for a spectrum in `[l, 1]`. At
/// `l = 1` they are Halley's own, `(3, 1, 3)`.
pub fn halley_weights(l: f64) -> (f64, f64, f64) {
    let l2 = l * l;
    let d = (4.0 * (1.0 - l2) / (l2 * l2)).cbrt();
    let root = (1.0 + d).sqrt();
    let a = root + 0.5 * (8.0 - 4.0 * d + 8.0 * (2.0 - l2) / (l2 * root)).sqrt();
    let b = (a - 1.0) * (a - 1.0) / 4.0;
    (a, b, a + b - 1.0)
}

/// Where a step with weights `(a, b, c)` takes `x` in `[0, 1]`.
pub fn halley_step(x: f64, a: f64, b: f64, c: f64) -> f64 {
    (x * (a + b * x * x) / (1.0 + c * x * x)).min(1.0)
}

/// What a caller may trade.
#[derive(Debug, Clone, Copy, Default)]
pub struct Options {
    /// The sign iteration's weights never assume a spectrum bound below
    /// this. `0` (the default) takes the fastest weights, whose first step
    /// factors a matrix of condition number about `1e7` at the orders this
    /// is for, and the residual comes out near `1e-13 ||A||`. A floor of
    /// `1e-3` keeps every factorization below about `1e5`: one or two more
    /// iterations, and a residual within a few times the vendor's.
    pub weight_floor: f64,
}

/// A shift near the median eigenvalue: the eigenvalues of a principal
/// submatrix of `a` (every `n / k`-th row and column) stand in for the
/// spectrum, and the shift is the middle of the widest gap among the central
/// tenth of them, so it falls between clusters where there are any.
fn estimate_shift(gpu: &Gpu, a: &[f64], n: usize) -> Result<f64> {
    let k = n.min(2048);
    let index = |p: usize| p * n / k;
    let mut sub = vec![0.0f64; k * k];
    for q in 0..k {
        for p in 0..k {
            sub[q * k + p] = a[index(q) * n + index(p)];
        }
    }
    let dev = gpu.upload(&sub)?;
    let w = gpu.alloc(k)?;
    gpu.syevd_values_lower(dev.square(k), w.view(0, k, 1, k))?;
    let mut values = vec![0.0f64; k];
    gpu.read(w.view(0, k, 1, k), &mut values)?;
    let (lo, hi) = ((k * 45 / 100).min(k - 2), (k * 55 / 100).clamp(1, k - 1));
    let widest = (lo..hi.max(lo + 1))
        .max_by(|&i, &j| (values[i + 1] - values[i]).total_cmp(&(values[j + 1] - values[j])))
        .unwrap();
    Ok(0.5 * (values[widest] + values[widest + 1]))
}

/// A lower triangle of order `n` packed for the trip between the cards: the
/// columns in bands `[c0, c1)`, each band stored from row `c0` down as an
/// `(n - c0) x (c1 - c0)` matrix at `offset`, so 53% of the square crosses.
/// A cross-device copy is contiguous, so the sender packs and the receiver
/// reads the bands where they land.
#[derive(Clone, Copy)]
struct Band {
    c0: usize,
    c1: usize,
    offset: usize,
}

fn lower_bands(n: usize) -> Vec<Band> {
    let count = 16.min(n.max(1));
    let mut offset = 0;
    (0..count)
        .map(|b| {
            let band = Band {
                c0: b * n / count,
                c1: (b + 1) * n / count,
                offset,
            };
            offset += (n - band.c0) * (band.c1 - band.c0);
            band
        })
        .collect()
}

fn packed_len(n: usize) -> usize {
    lower_bands(n)
        .last()
        .map_or(0, |b| b.offset + (n - b.c0) * (b.c1 - b.c0))
}

/// The band's block of a full `n x n` matrix, and of a packed buffer.
fn band_views(n: usize, band: Band, full: View, packed: &Buffer<'_>) -> (View, View) {
    let (rows, cols) = (n - band.c0, band.c1 - band.c0);
    (
        full.block(band.c0, band.c0, rows, cols),
        packed.view(band.offset, rows, cols, rows),
    )
}

/// `Y <- Y R^-1`, `R^T R = Y^T Y`: one Cholesky-QR pass, `g` an `m x m`
/// scratch.
fn cholesky_qr(gpu: &Gpu, y: View, g: View) -> Result<()> {
    gpu.syrk_lower(1.0, Op::T, y, 0.0, g)?;
    gpu.potrf_lower(g)?;
    gpu.trsm_lower(Side::Right, Op::T, g, y)
}

/// One device's share of the split solve. `role` is the device index: 0
/// holds the left half of `X`'s columns, factors, makes the decisions and
/// ends with the eigenvalues below the shift; 1 follows and ends with those
/// above.
fn worker(
    role: usize,
    n: usize,
    a: HostColumns,
    w: HostColumns,
    link: Link,
    options: Options,
) -> Result<Timings> {
    let mut t = Timings::default();
    let mut clock = Instant::now();
    let mut lap = |slot: &mut f64, gpu: &Gpu| -> Result<()> {
        gpu.sync()?;
        *slot += clock.elapsed().as_secs_f64();
        clock = Instant::now();
        Ok(())
    };
    let gpu = Gpu::new(role)?;
    let half = n / 2;
    let (first, cols) = if role == 0 {
        (0, half)
    } else {
        (half, n - half)
    };

    // This card's columns of A, and the shift.
    let x = gpu.alloc(n * cols)?;
    let xv = x.view(0, n, cols, n);
    // SAFETY: nothing writes the host matrix before both threads say so.
    gpu.write(xv, unsafe { a.read(first, cols) })?;
    // A is needed again for the projection. Where both cards have room for
    // the 2.75 n^2 doubles the solve then peaks at (while the basis is
    // built), each keeps its columns and the other half crosses between the
    // cards; otherwise the peak is 2.25 n^2 and A is read from the host a
    // second time.
    let room = 11 * n * n * size_of::<f64>() / 4 + (2 << 30) <= gpu.memory()?.0 + n * cols * 8;
    link.send(Message::Value(if room { 1.0 } else { 0.0 }))?;
    let kept = if link.value()? != 0.0 && room {
        let kept = gpu.alloc(n * cols)?;
        gpu.copy(kept.view(0, n, cols, n), xv)?;
        Some(kept)
    } else {
        None
    };
    let ones = gpu.upload(&vec![1.0f64; n])?;
    let ones_v = ones.view(0, n, 1, n);
    let sigma = if role == 0 {
        // SAFETY: as above.
        let sigma = estimate_shift(&gpu, unsafe { a.read(0, n) }, n)?;
        link.send(Message::Value(sigma))?;
        sigma
    } else {
        link.value()?
    };
    // This block's diagonal starts `first` rows down its first column.
    let diagonal = xv.block(first, 0, cols, cols);
    gpu.add_to_diagonal(-sigma, diagonal, ones_v)?;
    lap(&mut t.setup, &gpu)?;

    // ||A - sigma I||_2 by power iteration, each card multiplying its columns.
    let xs = gpu.alloc(cols)?;
    let ys = gpu.alloc(n)?;
    let (xs_v, ys_v) = (xs.view(0, cols, 1, cols), ys.view(0, n, 1, n));
    let mut v = if role == 0 {
        let v = host::unit_vector(n, 7);
        link.send(Message::Values(v.clone()))?;
        v
    } else {
        link.values()?
    };
    let mut y = vec![0.0f64; n];
    let mut estimate = 0.0;
    for _ in 0..POWER_STEPS {
        gpu.write(xs_v, &v[first..first + cols])?;
        gpu.gemv(1.0, Op::N, xv, xs_v, 0.0, ys_v)?;
        gpu.read(ys_v, &mut y)?;
        if role == 0 {
            let other = link.values()?;
            y.iter_mut().zip(&other).for_each(|(p, q)| *p += q);
            estimate = y.iter().map(|p| p * p).sum::<f64>().sqrt();
            if estimate == 0.0 {
                return Err(Error("A is a multiple of the identity".into()));
            }
            v = y.iter().map(|p| p / estimate).collect();
            link.send(Message::Values(v.clone()))?;
        } else {
            link.send(Message::Values(std::mem::take(&mut y)))?;
            y = vec![0.0f64; n];
            v = link.values()?;
        }
    }
    // The iteration approaches the norm from below: leave a margin.
    let scale = if role == 0 {
        let scale = 1.1 * estimate;
        link.send(Message::Value(scale))?;
        scale
    } else {
        link.value()?
    };
    gpu.geam(1.0 / scale, Op::N, xv, 0.0, Op::N, xv, xv)?;
    drop((xs, ys));
    lap(&mut t.norm, &gpu)?;

    // The sign iteration. z is the n x n of X X^T, then of its factor;
    // scratch holds the solves, and on device 0 the other card's partial sum.
    let wide = n - half;
    {
        let z = gpu.alloc(n * n)?;
        let zv = z.square(n);
        let bands = lower_bands(n);
        let packed = packed_len(n);
        let scratch = gpu.alloc(packed.max(n * cols))?;
        let sv = scratch.view(0, n, cols, n);
        let whole = scratch.view(0, packed, 1, packed);
        // The smallest |eigenvalue| of X is unknown; a tenth of the mean
        // spacing is a guess the stopping test does not depend on.
        let mut bound = 0.1 / n as f64;
        let mut was_small = false;
        loop {
            let norm = gpu.norm(xv)?;
            let (a_k, b_k, c_k) = if role == 0 {
                let deficit = (n as f64 - norm * norm - link.value()?).abs();
                if trace() {
                    eprintln!(
                        "    sign iteration {}: deficit {deficit:.3e}, bound {bound:.3e}",
                        t.sign_iterations
                    );
                }
                let small = deficit < SIGN_TOLERANCE;
                let stop = small && was_small;
                was_small = small;
                if !stop && t.sign_iterations == SIGN_MAX_ITERATIONS {
                    return Err(Error("the sign iteration did not converge".into()));
                }
                let (a_k, b_k, c_k) =
                    halley_weights(bound.max(options.weight_floor.clamp(0.0, 1.0)));
                bound = halley_step(bound, a_k, b_k, c_k);
                let flag = if stop { 1.0 } else { 0.0 };
                link.send(Message::Values(vec![a_k, b_k, c_k, flag]))?;
                if stop {
                    break;
                }
                (a_k, b_k, c_k)
            } else {
                link.send(Message::Value(norm * norm))?;
                let p = link.values()?;
                if p[3] != 0.0 {
                    break;
                }
                (p[0], p[1], p[2])
            };
            t.sign_iterations += 1;

            // Z = I + c X X^T, summed on device 0 and factored there.
            gpu.syrk_lower(c_k, Op::N, xv, 0.0, zv)?;
            if role == 0 {
                // The other card's partial sum arrives packed and is added
                // band by band from where it landed.
                gpu.pull(whole, link.pointer()?, 0)?;
                link.send(Message::Done)?;
                for &band in &bands {
                    let (target, part) = band_views(n, band, zv, &scratch);
                    gpu.geam(1.0, Op::N, target, 1.0, Op::N, part, target)?;
                }
                gpu.add_to_diagonal(1.0, zv, ones_v)?;
                gpu.potrf_lower(zv)?;
                // The factor leaves packed too; the scratch is this card's
                // right-hand side next, so wait until it has been read.
                for &band in &bands {
                    let (source, part) = band_views(n, band, zv, &scratch);
                    gpu.copy(part, source)?;
                }
                gpu.sync()?;
                link.send(Message::Pointer(scratch.peer()))?;
                link.done()?;
            } else {
                for &band in &bands {
                    let (source, part) = band_views(n, band, zv, &scratch);
                    gpu.copy(part, source)?;
                }
                gpu.sync()?;
                link.send(Message::Pointer(scratch.peer()))?;
                link.done()?;
                gpu.pull(whole, link.pointer()?, 0)?;
                link.send(Message::Done)?;
                for &band in &bands {
                    let (target, part) = band_views(n, band, zv, &scratch);
                    gpu.copy(target, part)?;
                }
            }

            // X <- (b/c) X + (a - b/c) Z^-1 X, on this card's columns.
            gpu.copy(sv, xv)?;
            gpu.trsm_lower(Side::Left, Op::N, zv, sv)?;
            gpu.trsm_lower(Side::Left, Op::T, zv, sv)?;
            gpu.geam(b_k / c_k, Op::N, xv, a_k - b_k / c_k, Op::N, sv, xv)?;
            gpu.sync()?;
        }
    }
    lap(&mut t.sign, &gpu)?;

    // How the spectrum fell: trace(S) = (count above) - (count below).
    let own_trace = gpu.trace(diagonal, ones_v)?;
    let below = if role == 0 {
        let trace = own_trace + link.value()?;
        let above = (n as f64 + trace) / 2.0;
        if (above - above.round()).abs() > 1e-3 {
            return Err(Error(format!(
                "trace(sign) = {trace} is not an integer of n's parity"
            )));
        }
        let below = n - above.round() as usize;
        link.send(Message::Value(below as f64))?;
        below
    } else {
        link.send(Message::Value(own_trace))?;
        link.value()? as usize
    };
    let m = if role == 0 { below } else { n - below };
    t.split = (below, n - below);
    if m == 0 || m == n {
        return Err(Error(
            "the shift left the whole spectrum on one side".into(),
        ));
    }
    if !gpu.syevd_takes(m) {
        return Err(Error(format!(
            "a projected problem of order {m} is past the vendor's dsyevd"
        )));
    }

    // This card's projector, (I - S) / 2 below the shift and (I + S) / 2
    // above: its own columns of S and the other card's.
    let p = gpu.alloc(n * n)?;
    let pv = p.square(n);
    gpu.copy(pv.columns(first, cols), xv)?;
    gpu.sync()?;
    link.send(Message::Pointer(x.peer()))?;
    let (other_first, other_cols) = if role == 0 { (half, wide) } else { (0, half) };
    gpu.pull(pv.columns(other_first, other_cols), link.pointer()?, 0)?;
    link.send(Message::Done)?;
    link.done()?;
    drop(x);
    let sign = if role == 0 { -0.5 } else { 0.5 };
    gpu.geam(sign, Op::N, pv, 0.0, Op::N, pv, pv)?;
    gpu.add_to_diagonal(0.5, pv, ones_v)?;
    lap(&mut t.exchange, &gpu)?;

    // An orthonormal basis V of the projector's range, from m of its
    // columns: P = V V^T, so P[:, s] R^-1 is orthonormal for R^T R = P[s, s],
    // and the columns with the largest diagonal entries of P (the rows V
    // weighs most) keep R well conditioned where A is near diagonal. The
    // small singular directions of P[:, s] still carry rounding error from
    // outside the range, amplified by R^-1; projecting once more removes it,
    // and the second Cholesky-QR sees a nearly orthonormal matrix.
    let basis = gpu.alloc(n * m)?;
    let other = gpu.alloc(n * m)?;
    let gram = gpu.alloc(m * m)?;
    let (basis_v, other_v, gram_v) = (
        basis.view(0, n, m, n),
        other.view(0, n, m, n),
        gram.square(m),
    );
    let weights = gpu.diagonal(pv)?;
    let mut selected: Vec<usize> = (0..n).collect();
    selected.sort_by(|&i, &j| weights[j].total_cmp(&weights[i]));
    selected.truncate(m);
    selected.sort_unstable();
    for (k, &j) in selected.iter().enumerate() {
        gpu.copy_column(basis_v.columns(k, 1), pv.columns(j, 1))?;
    }
    gpu.syrk_lower(1.0, Op::T, basis_v, 0.0, gram_v)?;
    let conditioned = gpu.potrf_lower(gram_v).is_ok() && {
        let pivots = gpu.diagonal(gram_v)?;
        let (lo, hi) = pivots
            .iter()
            .fold((f64::MAX, 0.0f64), |(lo, hi), &x| (lo.min(x), hi.max(x)));
        if trace() {
            eprintln!(
                "    device {role}: selected columns, pivot ratio {:.2e}",
                lo / hi
            );
        }
        lo > BASIS_PIVOT_RATIO * hi
    };
    if conditioned {
        gpu.trsm_lower(Side::Right, Op::T, gram_v, basis_v)?;
    } else {
        // The selected columns are close to dependent: a random sketch
        // P Omega instead, at the cost of one more product.
        t.sketched = true;
        gpu.write(other_v, &host::uniform(n * m, 11 + role as u64))?;
        gpu.gemm(1.0, Op::N, pv, Op::N, other_v, 0.0, basis_v)?;
        cholesky_qr(&gpu, basis_v, gram_v)?;
    }
    gpu.gemm(1.0, Op::N, pv, Op::N, basis_v, 0.0, other_v)?;
    cholesky_qr(&gpu, other_v, gram_v)?;
    let (v_v, scratch_v) = (other_v, basis_v);
    drop(p);
    lap(&mut t.basis, &gpu)?;

    // V^T A V. A comes from the two cards' kept halves, or from the host.
    {
        let full = gpu.alloc(n * n)?;
        let full_v = full.square(n);
        match &kept {
            Some(own) => {
                gpu.copy(full_v.columns(first, cols), own.view(0, n, cols, n))?;
                gpu.sync()?;
                link.send(Message::Pointer(own.peer()))?;
                gpu.pull(full_v.columns(other_first, other_cols), link.pointer()?, 0)?;
            }
            // SAFETY: as above; the acknowledgements below end the reads.
            None => gpu.write(full_v, unsafe { a.read(0, n) })?,
        }
        // Each side says its copy of A is whole: the other may then drop
        // its half, and write the host matrix.
        link.send(Message::Done)?;
        link.done()?;
        drop(kept);
        gpu.gemm(1.0, Op::N, full_v, Op::N, v_v, 0.0, scratch_v)?;
        gpu.sync()?;
    }
    gpu.syrkx_lower_t(1.0, v_v, scratch_v, 0.0, gram_v)?;
    lap(&mut t.project, &gpu)?;

    let values = gpu.alloc(m)?;
    let values_v = values.view(0, m, 1, m);
    gpu.syevd_lower(gram_v, values_v)?;
    lap(&mut t.leaf, &gpu)?;

    // The eigenvectors of A, into this card's columns of the host matrix.
    gpu.gemm(1.0, Op::N, v_v, Op::N, gram_v, 0.0, scratch_v)?;
    let out_first = if role == 0 { 0 } else { below };
    // SAFETY: both threads have finished reading, and the two column ranges
    // are disjoint.
    unsafe {
        gpu.read(scratch_v, a.write(out_first, m))?;
        gpu.read(values_v, w.write(out_first, m))?;
    }
    lap(&mut t.back, &gpu)?;
    Ok(t)
}

/// The vendor's `dsyevd` on device 0, host to host: `a`'s lower triangle in,
/// eigenvectors in `a` and ascending eigenvalues in `w` out.
pub fn syevd_single(n: usize, a: &mut [f64], w: &mut [f64]) -> Result<()> {
    assert!(a.len() == n * n && w.len() == n, "syevd_single: lengths");
    let gpu = Gpu::new(0)?;
    if !gpu.syevd_takes(n) {
        return Err(Error(format!(
            "order {n} is past the vendor's dsyevd (a 32-bit workspace)"
        )));
    }
    let dev = gpu.upload(a)?;
    let values = gpu.alloc(n)?;
    gpu.syevd_lower(dev.square(n), values.view(0, n, 1, n))?;
    gpu.read(dev.square(n), a)?;
    gpu.read(values.view(0, n, 1, n), w)
}

/// The split solve over devices 0 and 1, whatever the order. `a`'s lower
/// triangle is read; on success its columns are the orthonormal eigenvectors
/// and `w` the eigenvalues, ascending. The results are written last: a
/// failure before that (the sign iteration not converging, a projected
/// problem past the vendor's solver, memory) leaves `a` the symmetrized
/// input.
pub fn syevd_split(n: usize, a: &mut [f64], w: &mut [f64], options: Options) -> Result<Timings> {
    assert!(a.len() == n * n && w.len() == n, "syevd_split: lengths");
    if n < 4 {
        return Err(Error("syevd_split: the order is too small to split".into()));
    }
    if device_count()? < 2 {
        return Err(Error("syevd_split: needs two devices".into()));
    }
    let start = Instant::now();
    host::fill_upper(n, a);
    let columns = HostColumns {
        ptr: a.as_mut_ptr(),
        rows: n,
    };
    let values = HostColumns {
        ptr: w.as_mut_ptr(),
        rows: 1,
    };
    let (tx0, rx1) = channel();
    let (tx1, rx0) = channel();
    let (r0, r1) = thread::scope(|s| {
        let (l0, l1) = (Link { tx: tx0, rx: rx0 }, Link { tx: tx1, rx: rx1 });
        let h0 = s.spawn(move || worker(0, n, columns, values, l0, options));
        let h1 = s.spawn(move || worker(1, n, columns, values, l1, options));
        (h0.join().unwrap(), h1.join().unwrap())
    });
    // Report the failure that happened, not the hang-up it caused.
    let (mut t, other) = match (r0, r1) {
        (Ok(t0), Ok(t1)) => (t0, t1),
        (Err(e0), Err(e1)) => {
            return Err(if e0.0.contains("the other device") {
                e1
            } else {
                e0
            });
        }
        (Err(e), _) | (_, Err(e)) => return Err(e),
    };
    t.leaf = t.leaf.max(other.leaf);
    t.sketched |= other.sketched;
    t.total = start.elapsed().as_secs_f64();
    Ok(t)
}

/// `dsyevd` with vectors, host to host: the split over two devices from
/// [`SPLIT_MIN_ORDER`] up, the vendor's solver on device 0 below it, with
/// one device, or if the split fails. Returns the split's timings when it
/// was the path taken, and the split's error when neither path could run.
pub fn syevd(n: usize, a: &mut [f64], w: &mut [f64], options: Options) -> Result<Option<Timings>> {
    let split = if n >= SPLIT_MIN_ORDER && device_count()? >= 2 {
        match syevd_split(n, a, w, options) {
            Ok(t) => return Ok(Some(t)),
            Err(e) => Some(e),
        }
    } else {
        None
    };
    syevd_single(n, a, w)
        .map(|()| None)
        .map_err(|e| split.unwrap_or(e))
}

#[cfg(test)]
mod tests {
    use super::{lower_bands, packed_len};

    #[test]
    fn bands_tile_the_lower_triangle() {
        for n in [1usize, 2, 15, 16, 17, 1000, 1501] {
            let bands = lower_bands(n);
            assert_eq!(bands[0].c0, 0);
            assert_eq!(bands.last().unwrap().c1, n);
            for pair in bands.windows(2) {
                assert_eq!(pair[0].c1, pair[1].c0);
            }
            let mut offset = 0;
            for band in &bands {
                assert_eq!(band.offset, offset);
                offset += (n - band.c0) * (band.c1 - band.c0);
            }
            assert_eq!(packed_len(n), offset);
            // Packed, the triangle is never more than the square, and from
            // sixteen bands on it is little over half of it.
            assert!(offset <= n * n);
            assert!(n < 1000 || offset * 100 < n * n * 54);
        }
    }
}
