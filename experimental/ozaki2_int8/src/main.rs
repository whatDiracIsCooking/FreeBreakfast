//! `ozaki2-int8 [REPS [SPREAD [SQUARE...]]]`: Ozaki scheme II on the int8
//! matrix units, `C = Xᵀ Y` in fp64 from one int8 × int8 → int32 GEMM per
//! modulus (ozaki.cu), against native `Dgemm` and `Dsyrk`, at the DF K pass's
//! shapes and at the square sizes given.
//!
//! The moduli are the pairwise-coprime integers taken greedily down from 256
//! (256, 255, 253, 251, 247, ...), the first `n` of them. With P their
//! product, each column of X and Y keeps `bits` bits below its largest entry,
//! the most for which the CRT window `P > 2 K (2^bits - 1)²` holds, so fewer
//! moduli keep fewer bits: the scheme's accuracy dial.
//!
//! Each case checks itself twice. 64 sampled entries are compared bit for bit
//! with the same truncated integers multiplied exactly on the host (i128) and
//! rounded once, which shows the integer pipeline is exact. The error column is
//! max |C − C_dgemm| / max |C_dgemm| over the whole output.
//!
//! The inputs are `u · 2^-s`, u uniform in [-1, 1) and s a uniform integer in
//! [0, SPREAD) (default 20), as in `mixed_precision_gemm`'s emulated-dgemm, so
//! the two probes' errors compare.

use std::ffi::c_void;
use std::process::ExitCode;
use std::ptr;
use std::time::Instant;

use wwr_sys::{
    wwr_blas_fill_mode, wwr_blas_handle, wwr_blas_operation, wwr_blas_pointer_mode,
    wwr_blas_status, wwr_memcpy_kind, wwr_status, wwr_stream,
};

type Result<T> = std::result::Result<T, String>;

const MAX_MODULI: usize = 16;

/// ozaki.cu's `moduli_t`, field for field.
#[repr(C)]
#[derive(Clone, Copy)]
struct Moduli {
    n: i32,
    m: [u32; MAX_MODULI],
    recip: [u32; MAX_MODULI],
    pow32: [u32; MAX_MODULI],
    inv: [[u32; MAX_MODULI]; MAX_MODULI],
    p_lo: u64,
    p_hi: u64,
}

unsafe extern "C" {
    fn fb_oz_scale(
        stream: wwr_stream,
        x: *const f64,
        k: i64,
        cols: i32,
        bits: i32,
        shift: *mut i32,
    ) -> i32;
    fn fb_oz_reduce(
        stream: wwr_stream,
        x: *const f64,
        k: i64,
        len: i64,
        shift: *const i32,
        moduli: *const Moduli,
        planes: *mut i8,
        plane_stride: i64,
    ) -> i32;
    fn fb_oz_reconstruct(
        stream: wwr_stream,
        w: *const i32,
        w_stride: i64,
        rows: i32,
        ldw: i32,
        len: i64,
        shift_x: *const i32,
        shift_y: *const i32,
        moduli: *const Moduli,
        c: *mut f64,
    ) -> i32;
    fn fb_oz_blas_create(stream: wwr_stream, handle: *mut *mut c_void) -> i32;
    fn fb_oz_blas_destroy(handle: *mut c_void);
    fn fb_oz_gemm_i8(
        handle: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        x: *const i8,
        x_stride: i64,
        y: *const i8,
        y_stride: i64,
        w: *mut i32,
        w_stride: i64,
        batch: i32,
    ) -> i32;
}

fn rt(call: &str, status: wwr_status) -> Result<()> {
    match status {
        wwr_status::WWR_STATUS_SUCCESS => Ok(()),
        other => Err(format!("{call}: {other:?}")),
    }
}

fn blas(call: &str, status: wwr_blas_status) -> Result<()> {
    match status {
        wwr_blas_status::WWR_BLAS_STATUS_SUCCESS => Ok(()),
        other => Err(format!("{call}: {other:?}")),
    }
}

fn vendor(call: &str, status: i32) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(format!("{call}: vendor status {status}"))
    }
}

/// `moduli[i]^-1 mod m`, by brute force (m <= 256).
fn inverse(a: u32, m: u32) -> u32 {
    (1..m)
        .find(|&x| (a % m) * x % m == 1)
        .expect("moduli are coprime")
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

impl Moduli {
    /// The first `n` pairwise-coprime integers taken greedily down from 256.
    fn greedy(n: usize) -> Self {
        assert!((1..=MAX_MODULI).contains(&n));
        let mut ms = Vec::new();
        let mut c = 256u32;
        while ms.len() < n {
            if ms.iter().all(|&m| gcd(m, c) == 1) {
                ms.push(c);
            }
            c -= 1;
        }
        let mut out = Moduli {
            n: n as i32,
            m: [1; MAX_MODULI],
            recip: [0; MAX_MODULI],
            pow32: [0; MAX_MODULI],
            inv: [[0; MAX_MODULI]; MAX_MODULI],
            p_lo: 0,
            p_hi: 0,
        };
        for (i, &m) in ms.iter().enumerate() {
            out.m[i] = m;
            out.recip[i] = ((1u64 << 32) / u64::from(m)) as u32;
            out.pow32[i] = ((1u64 << 32) % u64::from(m)) as u32;
            for (inv, &mj) in out.inv[i].iter_mut().zip(&ms[..i]) {
                *inv = inverse(mj, m);
            }
        }
        let p = out.product();
        out.p_lo = p as u64;
        out.p_hi = (p >> 64) as u64;
        out
    }

    fn moduli(&self) -> &[u32] {
        &self.m[..self.n as usize]
    }

    fn product(&self) -> u128 {
        self.moduli()
            .iter()
            .try_fold(1u128, |p, &m| p.checked_mul(u128::from(m)))
            .expect("the product fits in 128 bits")
    }

    /// The most bits per entry the CRT window allows at inner dimension k:
    /// the largest b with 2 k (2^b - 1)² < P, at most 62 (int64 truncation).
    fn bits(&self, k: usize) -> Option<i32> {
        let p = self.product();
        (1..=62).rev().find(|&b: &i32| {
            let e = (1u128 << b) - 1;
            e.checked_mul(e)
                .and_then(|v| v.checked_mul(2 * k as u128))
                .is_some_and(|w| w < p)
        })
    }
}

/// A stream on device 0, a wwr BLAS handle bound to it (native fp64), and a
/// vendor handle bound to it (the int8 GEMM).
struct Gpu {
    stream: wwr_stream,
    handle: wwr_blas_handle,
    oz: *mut c_void,
}

impl Gpu {
    fn new() -> Result<Self> {
        // SAFETY: a plain runtime call.
        rt("wwr_set_device", unsafe { wwr_sys::wwr_set_device(0) })?;
        let mut stream = ptr::null_mut();
        // SAFETY: a valid out-pointer.
        rt("wwr_stream_create", unsafe {
            wwr_sys::wwr_stream_create(&mut stream)
        })?;
        let mut handle = ptr::null_mut();
        // SAFETY: a valid out-pointer.
        blas("wwr_blas_create", unsafe {
            wwr_sys::wwr_blas_create(&mut handle)
        })?;
        let mut oz = ptr::null_mut();
        // SAFETY: a live stream and a valid out-pointer.
        vendor("fb_oz_blas_create", unsafe {
            fb_oz_blas_create(stream, &mut oz)
        })?;
        let gpu = Gpu { stream, handle, oz };
        // SAFETY: both are live and owned by `gpu`.
        blas("wwr_blas_set_stream", unsafe {
            wwr_sys::wwr_blas_set_stream(handle, stream)
        })?;
        // SAFETY: the handle is live.
        blas("wwr_blas_set_pointer_mode", unsafe {
            wwr_sys::wwr_blas_set_pointer_mode(
                handle,
                wwr_blas_pointer_mode::WWR_BLAS_POINTER_MODE_HOST,
            )
        })?;
        Ok(gpu)
    }

    fn sync(&self) -> Result<()> {
        // SAFETY: the stream is live for as long as `self` is.
        rt("wwr_stream_synchronize", unsafe {
            wwr_sys::wwr_stream_synchronize(self.stream)
        })
    }

    fn upload<T: Copy>(&self, host: &[T]) -> Result<Buffer<'_, T>> {
        let buf = self.alloc::<T>(host.len())?;
        // SAFETY: `buf` holds host.len() elements of T on the device.
        rt("wwr_memcpy_async", unsafe {
            wwr_sys::wwr_memcpy_async(
                buf.ptr.cast(),
                host.as_ptr().cast(),
                size_of_val(host),
                wwr_memcpy_kind::WWR_MEMCPY_HOST_TO_DEVICE,
                self.stream,
            )
        })?;
        self.sync()?;
        Ok(buf)
    }

    fn alloc<T>(&self, len: usize) -> Result<Buffer<'_, T>> {
        let bytes = len
            .checked_mul(size_of::<T>())
            .ok_or_else(|| format!("{len} elements overflow usize bytes"))?;
        let mut raw: *mut c_void = ptr::null_mut();
        // SAFETY: a valid out-pointer; the stream is live.
        rt("wwr_malloc_async", unsafe {
            wwr_sys::wwr_malloc_async(&mut raw, bytes.max(1), self.stream)
        })?;
        Ok(Buffer {
            gpu: self,
            ptr: raw.cast(),
            len,
        })
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: all three are live and no Buffer borrows them any more; a
        // teardown error has nowhere to go.
        unsafe { wwr_sys::wwr_stream_synchronize(self.stream) };
        // SAFETY: as above.
        unsafe { fb_oz_blas_destroy(self.oz) };
        // SAFETY: as above.
        unsafe { wwr_sys::wwr_blas_destroy(self.handle) };
        // SAFETY: as above.
        unsafe { wwr_sys::wwr_stream_destroy(self.stream) };
    }
}

struct Buffer<'g, T> {
    gpu: &'g Gpu,
    ptr: *mut T,
    len: usize,
}

impl<T: Copy + Default> Buffer<'_, T> {
    fn to_vec(&self) -> Result<Vec<T>> {
        let mut host = vec![T::default(); self.len];
        // SAFETY: `host` and the buffer each hold `len` elements of T.
        rt("wwr_memcpy_async", unsafe {
            wwr_sys::wwr_memcpy_async(
                host.as_mut_ptr().cast(),
                self.ptr.cast(),
                size_of_val(host.as_slice()),
                wwr_memcpy_kind::WWR_MEMCPY_DEVICE_TO_HOST,
                self.gpu.stream,
            )
        })?;
        self.gpu.sync()?;
        Ok(host)
    }
}

impl<T> Buffer<'_, T> {
    /// Every byte zero, queued.
    fn zero(&mut self) -> Result<()> {
        // SAFETY: the buffer holds `len` elements of T on this stream.
        rt("wwr_memset_async", unsafe {
            wwr_sys::wwr_memset_async(
                self.ptr.cast(),
                0,
                self.len * size_of::<T>(),
                self.gpu.stream,
            )
        })
    }
}

impl<T> Drop for Buffer<'_, T> {
    fn drop(&mut self) {
        // SAFETY: allocated on this stream, which outlives the buffer by the
        // borrow; the free is ordered after the work queued on it.
        unsafe { wwr_sys::wwr_free_async(self.ptr.cast(), self.gpu.stream) };
    }
}

fn dim(n: usize, what: &str) -> Result<i32> {
    i32::try_from(n).map_err(|_| format!("{what} = {n} overflows i32"))
}

/// One case: `C = Xᵀ Y`, X `k × m`, Y `k × n`; Y is X when `sym`.
struct Shape {
    name: String,
    m: usize,
    n: usize,
    k: usize,
    sym: bool,
}

/// The device side of one emulated product: the operands, and the planes,
/// shifts and int32 outputs sized for the most moduli it will run with.
struct Emulation<'g> {
    x: Buffer<'g, f64>,
    y: Option<Buffer<'g, f64>>,
    shift_x: Buffer<'g, i32>,
    shift_y: Option<Buffer<'g, i32>>,
    planes_x: Buffer<'g, i8>,
    planes_y: Option<Buffer<'g, i8>>,
    w: Buffer<'g, i32>,
    c: Buffer<'g, f64>,
    stride_x: usize,
    stride_y: usize,
    /// m and n rounded up to multiples of 4, as the int8 GEMM needs; the
    /// planes' padding columns stay zero.
    mp: usize,
    np: usize,
}

/// Phase times of one call, each closed by a sync.
#[derive(Default, Clone, Copy)]
struct Phases {
    prep: f64,
    gemm: f64,
    rec: f64,
}

/// Round up to a multiple of 256 elements (bytes, for int8 planes).
fn padded(len: usize) -> usize {
    len.div_ceil(256) * 256
}

impl<'g> Emulation<'g> {
    fn new(gpu: &'g Gpu, s: &Shape, x: &[f64], y: Option<&[f64]>) -> Result<Self> {
        if !s.k.is_multiple_of(4) {
            return Err(format!("k = {} is not a multiple of 4", s.k));
        }
        let (mp, np) = (s.m.next_multiple_of(4), s.n.next_multiple_of(4));
        let stride_x = padded(s.k * mp);
        let stride_y = padded(s.k * np);
        let mut em = Emulation {
            x: gpu.upload(x)?,
            y: y.map(|y| gpu.upload(y)).transpose()?,
            shift_x: gpu.alloc(s.m)?,
            shift_y: if s.sym { None } else { Some(gpu.alloc(s.n)?) },
            planes_x: gpu.alloc(MAX_MODULI * stride_x)?,
            planes_y: if s.sym {
                None
            } else {
                Some(gpu.alloc(MAX_MODULI * stride_y)?)
            },
            w: gpu.alloc(MAX_MODULI * mp * np)?,
            c: gpu.alloc(s.m * s.n)?,
            stride_x,
            stride_y,
            mp,
            np,
        };
        em.planes_x.zero()?;
        if let Some(py) = em.planes_y.as_mut() {
            py.zero()?;
        }
        Ok(em)
    }

    /// One emulated product into `self.c`. With `phases`, each phase is
    /// closed by a sync and timed.
    fn run(
        &mut self,
        gpu: &Gpu,
        s: &Shape,
        md: &Moduli,
        bits: i32,
        mut phases: Option<&mut Phases>,
    ) -> Result<()> {
        let mut t = Instant::now();
        let mut lap = |gpu: &Gpu, slot: fn(&mut Phases) -> &mut f64| -> Result<()> {
            if let Some(p) = phases.as_deref_mut() {
                gpu.sync()?;
                *slot(p) += t.elapsed().as_secs_f64();
                t = Instant::now();
            }
            Ok(())
        };
        let kk = s.k as i64;
        // SAFETY: X holds k m doubles, shift_x m ints and planes_x n_moduli
        // planes of stride_x >= k m bytes; all on this stream.
        vendor("fb_oz_scale", unsafe {
            fb_oz_scale(
                gpu.stream,
                self.x.ptr,
                kk,
                dim(s.m, "m")?,
                bits,
                self.shift_x.ptr,
            )
        })?;
        // SAFETY: as above.
        vendor("fb_oz_reduce", unsafe {
            fb_oz_reduce(
                gpu.stream,
                self.x.ptr,
                kk,
                (s.k * s.m) as i64,
                self.shift_x.ptr,
                md,
                self.planes_x.ptr,
                self.stride_x as i64,
            )
        })?;
        if let (Some(y), Some(sy), Some(py)) = (&self.y, &self.shift_y, &self.planes_y) {
            // SAFETY: Y holds k n doubles, its shifts n ints and its planes
            // n_moduli planes of stride_y >= k n bytes.
            vendor("fb_oz_scale", unsafe {
                fb_oz_scale(gpu.stream, y.ptr, kk, dim(s.n, "n")?, bits, sy.ptr)
            })?;
            // SAFETY: as above.
            vendor("fb_oz_reduce", unsafe {
                fb_oz_reduce(
                    gpu.stream,
                    y.ptr,
                    kk,
                    (s.k * s.n) as i64,
                    sy.ptr,
                    md,
                    py.ptr,
                    self.stride_y as i64,
                )
            })?;
        }
        lap(gpu, |p| &mut p.prep)?;
        let (py, stride_y) = match &self.planes_y {
            Some(py) => (py.ptr as *const i8, self.stride_y),
            None => (self.planes_x.ptr as *const i8, self.stride_x),
        };
        // SAFETY: n_moduli planes on each side of the strides given, k × mp and
        // k × np with leading dimension k; W holds n_moduli mp × np int32s.
        vendor("fb_oz_gemm_i8", unsafe {
            fb_oz_gemm_i8(
                gpu.oz,
                dim(self.mp, "m")?,
                dim(self.np, "n")?,
                dim(s.k, "k")?,
                self.planes_x.ptr,
                self.stride_x as i64,
                py,
                stride_y as i64,
                self.w.ptr,
                (self.mp * self.np) as i64,
                md.n,
            )
        })?;
        lap(gpu, |p| &mut p.gemm)?;
        let sy = self.shift_y.as_ref().unwrap_or(&self.shift_x).ptr;
        // SAFETY: W as above (leading dimension mp), the shifts m and n ints,
        // C m n doubles.
        vendor("fb_oz_reconstruct", unsafe {
            fb_oz_reconstruct(
                gpu.stream,
                self.w.ptr,
                (self.mp * self.np) as i64,
                dim(s.m, "m")?,
                dim(self.mp, "ldw")?,
                (s.m * s.n) as i64,
                self.shift_x.ptr,
                sy,
                md,
                self.c.ptr,
            )
        })?;
        lap(gpu, |p| &mut p.rec)?;
        Ok(())
    }
}

/// `C = Xᵀ Y` by native `Dgemm` (TN), queued.
fn dgemm(gpu: &Gpu, s: &Shape, x: *const f64, y: *const f64, c: *mut f64) -> Result<()> {
    let (one, zero) = (1.0f64, 0.0f64);
    // SAFETY: X and Y hold k m and k n doubles (leading dimension k), C m n.
    blas("wwr_blas_dgemm", unsafe {
        wwr_sys::wwr_blas_dgemm(
            gpu.handle,
            wwr_blas_operation::WWR_BLAS_OP_T,
            wwr_blas_operation::WWR_BLAS_OP_N,
            dim(s.m, "m")?,
            dim(s.n, "n")?,
            dim(s.k, "k")?,
            &one,
            x,
            dim(s.k, "lda")?,
            y,
            dim(s.k, "ldb")?,
            &zero,
            c,
            dim(s.m, "ldc")?,
        )
    })
}

/// The lower triangle of `C = Xᵀ X` by native `Dsyrk`, queued.
fn dsyrk(gpu: &Gpu, s: &Shape, x: *const f64, c: *mut f64) -> Result<()> {
    let (one, zero) = (1.0f64, 0.0f64);
    // SAFETY: X holds k m doubles (leading dimension k), C m m.
    blas("wwr_blas_dsyrk", unsafe {
        wwr_sys::wwr_blas_dsyrk(
            gpu.handle,
            wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER,
            wwr_blas_operation::WWR_BLAS_OP_T,
            dim(s.m, "n")?,
            dim(s.k, "k")?,
            &one,
            x,
            dim(s.k, "lda")?,
            &zero,
            c,
            dim(s.m, "ldc")?,
        )
    })
}

/// Mean seconds per call of `f` over `reps` calls, after one untimed call.
fn time(gpu: &Gpu, reps: usize, mut f: impl FnMut() -> Result<()>) -> Result<f64> {
    f()?;
    gpu.sync()?;
    let t = Instant::now();
    for _ in 0..reps {
        f()?;
    }
    gpu.sync()?;
    Ok(t.elapsed().as_secs_f64() / reps.max(1) as f64)
}

/// `len` values `u · 2^-s` from a fixed LCG.
fn fill(len: usize, seed: u64, spread: u32) -> Vec<f64> {
    let mut st = seed;
    let mut next = || {
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        st >> 11
    };
    (0..len)
        .map(|_| {
            let u = (next() as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0;
            let s = (next() % u64::from(spread.max(1))) as i32;
            u * 2f64.powi(-s)
        })
        .collect()
}

/// The device's shift for one column: big = f 2^ex, f in [0.5, 1).
fn host_shift(col: &[f64], bits: i32) -> i32 {
    let big = col.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
    if big == 0.0 {
        return 0;
    }
    let ex = ((big.to_bits() >> 52) & 0x7ff) as i32 - 1022;
    bits - ex
}

/// 64 sampled entries of C against the truncated integers multiplied exactly
/// on the host and rounded once: how many match bit for bit, or None when
/// the exact sum could overflow i128.
fn exact_check(s: &Shape, x: &[f64], y: &[f64], bits: i32, c: &[f64]) -> Option<(usize, usize)> {
    if 2 * bits + (s.k as f64).log2().ceil() as i32 + 1 >= 127 {
        return None;
    }
    let ints = |v: &[f64], col: usize| -> (i32, Vec<i128>) {
        let c = &v[col * s.k..(col + 1) * s.k];
        let sh = host_shift(c, bits);
        let f = 2f64.powi(sh);
        (sh, c.iter().map(|&e| (e * f).trunc() as i128).collect())
    };
    let samples = 64.min(s.m * s.n);
    let mut hits = 0;
    for t in 0..samples {
        let idx = t * (s.m * s.n) / samples;
        let (i, j) = (idx % s.m, idx / s.m);
        let (sx, xi) = ints(x, i);
        let (sy, yj) = ints(y, j);
        let sum: i128 = xi.iter().zip(&yj).map(|(a, b)| a * b).sum();
        let want = (sum as f64) * 2f64.powi(-sx) * 2f64.powi(-sy);
        hits += usize::from(want.to_bits() == c[idx].to_bits());
    }
    Some((hits, samples))
}

fn max_rel(c: &[f64], r: &[f64]) -> f64 {
    let big = r.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
    let err = c
        .iter()
        .zip(r)
        .fold(0.0f64, |a, (&p, &q)| a.max((p - q).abs()));
    if big > 0.0 { err / big } else { err }
}

fn case(gpu: &Gpu, s: &Shape, reps: usize, spread: u32, counts: &[usize]) -> Result<()> {
    let x = fill(s.k * s.m, 1, spread);
    let y = if s.sym {
        None
    } else {
        Some(fill(s.k * s.n, 2, spread))
    };
    let mut em = Emulation::new(gpu, s, &x, y.as_deref())?;
    let c_ref = gpu.alloc::<f64>(s.m * s.n)?;
    let xp = em.x.ptr as *const f64;
    let yp = em.y.as_ref().map_or(xp, |y| y.ptr as *const f64);

    let t_gemm = time(gpu, reps, || dgemm(gpu, s, xp, yp, c_ref.ptr))?;
    let r = c_ref.to_vec()?;
    let t_syrk = if s.sym {
        let scratch = gpu.alloc::<f64>(s.m * s.n)?;
        Some(time(gpu, reps, || dsyrk(gpu, s, xp, scratch.ptr))?)
    } else {
        None
    };
    let flops = 2.0 * (s.m * s.n * s.k) as f64;
    println!(
        "\n{}: m n k = {} {} {}{}",
        s.name,
        s.m,
        s.n,
        s.k,
        if s.sym { ", Y = X" } else { "" }
    );
    println!(
        "  native Dgemm {:8.2} ms ({:.0} GFLOP/s){}",
        t_gemm * 1e3,
        flops / t_gemm / 1e9,
        t_syrk.map_or(String::new(), |t| format!(", Dsyrk {:.2} ms", t * 1e3))
    );
    println!(
        "  {:>7} {:>4} {:>9} {:>8} {:>8} {:>8} {:>8} {:>9} {:>10}",
        "moduli", "bits", "ms/call", "vs Dgemm", "prep", "gemm", "rec", "error", "bitwise"
    );
    let yh = y.as_deref().unwrap_or(&x);
    for &n in counts {
        let md = Moduli::greedy(n);
        let Some(bits) = md.bits(s.k) else {
            println!("  {n:>7}: no bits fit the CRT window at k = {}", s.k);
            continue;
        };
        if 128 * 128 * s.k as u64 > i32::MAX as u64 {
            return Err(format!(
                "k = {} overflows the int32 accumulator (128² k)",
                s.k
            ));
        }
        em.run(gpu, s, &md, bits, None)?;
        let c = em.c.to_vec()?;
        let err = max_rel(&c, &r);
        let exact =
            exact_check(s, &x, yh, bits, &c).map_or("n/a".to_owned(), |(h, t)| format!("{h}/{t}"));
        let t = time(gpu, reps, || em.run(gpu, s, &md, bits, None))?;
        let mut ph = Phases::default();
        for _ in 0..reps {
            em.run(gpu, s, &md, bits, Some(&mut ph))?;
        }
        let per = |v: f64| v / reps.max(1) as f64 * 1e3;
        println!(
            "  {n:>7} {bits:>4} {:>9.2} {:>7.2}x {:>8.2} {:>8.2} {:>8.2} {err:>9.1e} {exact:>10}",
            t * 1e3,
            t_gemm / t,
            per(ph.prep),
            per(ph.gemm),
            per(ph.rec),
        );
    }
    Ok(())
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let num = |i: usize, d: usize| -> Result<usize> {
        args.get(i)
            .map_or(Ok(d), |s| s.parse().map_err(|e| format!("{s}: {e}")))
    };
    let reps = num(0, 5)?;
    let spread = num(1, 20)? as u32;
    let squares: Vec<usize> = args
        .iter()
        .skip(2)
        .map(|s| s.parse().map_err(|e| format!("{s}: {e}")))
        .collect::<Result<_>>()?;

    let mut shapes = vec![
        Shape {
            name: "gly5 K, 256 rows".into(),
            m: 379,
            n: 379,
            k: 20_480,
            sym: true,
        },
        Shape {
            name: "gly10 K, 64 rows".into(),
            m: 734,
            n: 734,
            k: 9_920,
            sym: true,
        },
        Shape {
            name: "gly10 K, 200 rows".into(),
            m: 734,
            n: 734,
            k: 31_000,
            sym: true,
        },
    ];
    for &n in &squares {
        shapes.push(Shape {
            name: format!("square {n}"),
            m: n,
            n,
            k: n,
            sym: false,
        });
    }
    let counts = [16, 14, 12, 10, 8];
    println!(
        "moduli (greedy from 256): {:?}; reps {reps}, spread 2^-[0, {spread})",
        Moduli::greedy(MAX_MODULI).moduli()
    );
    let gpu = Gpu::new()?;
    for s in &shapes {
        case(&gpu, s, reps, spread, &counts)?;
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ozaki2-int8: {e}");
            ExitCode::FAILURE
        }
    }
}
