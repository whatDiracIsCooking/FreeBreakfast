//! `emulated-dgemm [REPS]`: a feasibility probe for cuBLAS's fp64 fixed-point
//! emulation (`CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT`, CUDA 13.0) at the
//! shapes of the DF K build's fp64 pass (`integrals/gpu/src/df_eri/pass.rs`).
//! CUDA only: it calls cuBLAS directly, because WarpWraps wraps neither the
//! emulated compute type nor the emulation setters.
//!
//! For each shape it times native fp64 (the reference), native fp32 on the
//! same values rounded to fp32, and the emulated GEMM at several mantissa
//! budgets, and for the K shapes also `Dsyrk` and `Dgemm` under the
//! `CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH` math mode. Every emulated call is
//! run once with the introspection pointer set, which reports the mantissa
//! bits cuBLAS used, or -1 when it declined and ran native fp64. The error is
//! max |C - C_fp64| / max |C_fp64| over the whole output.
//!
//! The inputs are `u · 2^-s`, u uniform in [-1, 1) and s uniform in [0, 20):
//! like B, a spread of magnitudes inside each row, which is what a row-scaled
//! fixed-point split truncates against.

use std::ffi::c_void;
use std::process::ExitCode;
use std::ptr;
use std::time::Instant;

use wwr_sys::{wwr_memcpy_kind, wwr_status, wwr_stream};

type Result<T> = std::result::Result<T, String>;
type Handle = *mut c_void;

// cublas_api.h / library_types.h, CUDA 13.0.
const OP_N: i32 = 0;
const OP_T: i32 = 1;
const FILL_LOWER: i32 = 0;
const R_64F: i32 = 1;
const COMPUTE_64F: i32 = 70;
const COMPUTE_64F_EMULATED_FIXEDPOINT: i32 = 79;
const GEMM_DEFAULT: i32 = -1;
const DEFAULT_MATH: i32 = 0;
const FP64_EMULATED_FIXEDPOINT_MATH: i32 = 8;
const EMULATION_STRATEGY_EAGER: i32 = 2;
const MANTISSA_CONTROL_FIXED: i32 = 1;

#[link(name = "cublas")]
unsafe extern "C" {
    fn cublasCreate_v2(handle: *mut Handle) -> i32;
    fn cublasDestroy_v2(handle: Handle) -> i32;
    fn cublasSetStream_v2(handle: Handle, stream: wwr_stream) -> i32;
    fn cublasSetMathMode(handle: Handle, mode: i32) -> i32;
    fn cublasSetEmulationStrategy(handle: Handle, strategy: i32) -> i32;
    fn cublasSetFixedPointEmulationMantissaControl(handle: Handle, control: i32) -> i32;
    fn cublasSetFixedPointEmulationMaxMantissaBitCount(handle: Handle, bits: i32) -> i32;
    fn cublasSetFixedPointEmulationMantissaBitCountPointer(handle: Handle, bits: *mut i32) -> i32;
    fn cublasDgemm_v2(
        h: Handle,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const f64,
        a: *const f64,
        lda: i32,
        b: *const f64,
        ldb: i32,
        beta: *const f64,
        c: *mut f64,
        ldc: i32,
    ) -> i32;
    fn cublasSgemm_v2(
        h: Handle,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: *const f32,
        c: *mut f32,
        ldc: i32,
    ) -> i32;
    fn cublasDsyrk_v2(
        h: Handle,
        uplo: i32,
        trans: i32,
        n: i32,
        k: i32,
        alpha: *const f64,
        a: *const f64,
        lda: i32,
        beta: *const f64,
        c: *mut f64,
        ldc: i32,
    ) -> i32;
    fn cublasGemmEx(
        h: Handle,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const c_void,
        a: *const c_void,
        at: i32,
        lda: i32,
        b: *const c_void,
        bt: i32,
        ldb: i32,
        beta: *const c_void,
        c: *mut c_void,
        ct: i32,
        ldc: i32,
        compute: i32,
        algo: i32,
    ) -> i32;
    fn cublasGemmStridedBatchedEx(
        h: Handle,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const c_void,
        a: *const c_void,
        at: i32,
        lda: i32,
        sa: i64,
        b: *const c_void,
        bt: i32,
        ldb: i32,
        sb: i64,
        beta: *const c_void,
        c: *mut c_void,
        ct: i32,
        ldc: i32,
        sc: i64,
        batch: i32,
        compute: i32,
        algo: i32,
    ) -> i32;
    fn cublasSgemmStridedBatched(
        h: Handle,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const f32,
        a: *const f32,
        lda: i32,
        sa: i64,
        b: *const f32,
        ldb: i32,
        sb: i64,
        beta: *const f32,
        c: *mut f32,
        ldc: i32,
        sc: i64,
        batch: i32,
    ) -> i32;
}

fn rt(call: &str, status: wwr_status) -> Result<()> {
    match status {
        wwr_status::WWR_STATUS_SUCCESS => Ok(()),
        other => Err(format!("{call}: {other:?}")),
    }
}

fn cb(call: &str, status: i32) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(format!("{call}: cublasStatus_t {status}"))
    }
}

/// A stream on device 0, a cuBLAS handle bound to it, and one device int
/// for the introspection pointer.
struct Gpu {
    stream: wwr_stream,
    h: Handle,
    bits: *mut i32,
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
        let mut h = ptr::null_mut();
        // SAFETY: a valid out-pointer.
        cb("cublasCreate", unsafe { cublasCreate_v2(&mut h) })?;
        let mut raw: *mut c_void = ptr::null_mut();
        // SAFETY: a valid out-pointer; the stream is live.
        rt("wwr_malloc_async", unsafe {
            wwr_sys::wwr_malloc_async(&mut raw, 4, stream)
        })?;
        let gpu = Gpu {
            stream,
            h,
            bits: raw.cast(),
        };
        // SAFETY: both live.
        cb("cublasSetStream", unsafe { cublasSetStream_v2(h, stream) })?;
        // SAFETY: the handle is live.
        cb("cublasSetEmulationStrategy", unsafe {
            cublasSetEmulationStrategy(h, EMULATION_STRATEGY_EAGER)
        })?;
        // SAFETY: as above.
        cb("cublasSetFixedPointEmulationMantissaControl", unsafe {
            cublasSetFixedPointEmulationMantissaControl(h, MANTISSA_CONTROL_FIXED)
        })?;
        Ok(gpu)
    }

    fn sync(&self) -> Result<()> {
        // SAFETY: the stream is live.
        rt("wwr_stream_synchronize", unsafe {
            wwr_sys::wwr_stream_synchronize(self.stream)
        })
    }

    fn upload<T: Copy>(&self, host: &[T]) -> Result<Buf<'_, T>> {
        let b = self.alloc::<T>(host.len())?;
        // SAFETY: `b` holds host.len() elements of T.
        rt("wwr_memcpy_async", unsafe {
            wwr_sys::wwr_memcpy_async(
                b.ptr.cast(),
                host.as_ptr().cast(),
                size_of_val(host),
                wwr_memcpy_kind::WWR_MEMCPY_HOST_TO_DEVICE,
                self.stream,
            )
        })?;
        self.sync()?;
        Ok(b)
    }

    fn alloc<T>(&self, len: usize) -> Result<Buf<'_, T>> {
        let mut raw: *mut c_void = ptr::null_mut();
        // SAFETY: a valid out-pointer; the stream is live.
        rt("wwr_malloc_async", unsafe {
            wwr_sys::wwr_malloc_async(&mut raw, (len * size_of::<T>()).max(1), self.stream)
        })?;
        Ok(Buf {
            gpu: self,
            ptr: raw.cast(),
            len,
        })
    }

    /// Emulation at most `bits` mantissa bits, under `math`.
    fn mode(&self, math: i32, bits: i32) -> Result<()> {
        // SAFETY: the handle is live.
        cb("cublasSetMathMode", unsafe {
            cublasSetMathMode(self.h, math)
        })?;
        // SAFETY: as above.
        cb("cublasSetFixedPointEmulationMaxMantissaBitCount", unsafe {
            cublasSetFixedPointEmulationMaxMantissaBitCount(self.h, bits)
        })
    }

    /// Run `f` once with the introspection pointer set; the bits it used.
    fn probe(&self, f: &dyn Fn() -> Result<()>) -> Result<i32> {
        let sentinel = [-7i32];
        // SAFETY: `bits` is one device int.
        rt("wwr_memcpy_async", unsafe {
            wwr_sys::wwr_memcpy_async(
                self.bits.cast(),
                sentinel.as_ptr().cast(),
                4,
                wwr_memcpy_kind::WWR_MEMCPY_HOST_TO_DEVICE,
                self.stream,
            )
        })?;
        // SAFETY: the handle is live; `bits` is a device int that outlives it.
        cb("set bit-count pointer", unsafe {
            cublasSetFixedPointEmulationMantissaBitCountPointer(self.h, self.bits)
        })?;
        let ran = f();
        // SAFETY: as above; clears the pointer.
        cb("clear bit-count pointer", unsafe {
            cublasSetFixedPointEmulationMantissaBitCountPointer(self.h, ptr::null_mut())
        })?;
        ran?;
        let mut out = [0i32];
        // SAFETY: one int each side.
        rt("wwr_memcpy_async", unsafe {
            wwr_sys::wwr_memcpy_async(
                out.as_mut_ptr().cast(),
                self.bits.cast(),
                4,
                wwr_memcpy_kind::WWR_MEMCPY_DEVICE_TO_HOST,
                self.stream,
            )
        })?;
        self.sync()?;
        Ok(out[0])
    }

    /// Mean seconds per call of `f` over `reps`, after one warm-up.
    fn time(&self, reps: usize, f: &dyn Fn() -> Result<()>) -> Result<f64> {
        f()?;
        self.sync()?;
        let t = Instant::now();
        for _ in 0..reps {
            f()?;
        }
        self.sync()?;
        Ok(t.elapsed().as_secs_f64() / reps.max(1) as f64)
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: all live, nothing borrows them; teardown errors are dropped.
        unsafe { wwr_sys::wwr_stream_synchronize(self.stream) };
        // SAFETY: as above.
        unsafe { wwr_sys::wwr_free_async(self.bits.cast(), self.stream) };
        // SAFETY: as above.
        unsafe { cublasDestroy_v2(self.h) };
        // SAFETY: as above.
        unsafe { wwr_sys::wwr_stream_destroy(self.stream) };
    }
}

struct Buf<'g, T> {
    gpu: &'g Gpu,
    ptr: *mut T,
    len: usize,
}

impl<T: Copy + Default> Buf<'_, T> {
    fn to_vec(&self) -> Result<Vec<T>> {
        let mut host = vec![T::default(); self.len];
        // SAFETY: both hold `len` elements of T.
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

impl<T> Drop for Buf<'_, T> {
    fn drop(&mut self) {
        // SAFETY: allocated on this stream, freed in stream order.
        unsafe { wwr_sys::wwr_free_async(self.ptr.cast(), self.gpu.stream) };
    }
}

/// `u · 2^-s`, u in [-1, 1), s in [0, 20), from a fixed LCG.
fn fill(len: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64) / ((1u64 << 53) as f64)
    };
    (0..len)
        .map(|_| (2.0 * next() - 1.0) * (-20.0 * next()).exp2())
        .collect()
}

fn rel_err(got: &[f64], want: &[f64]) -> f64 {
    let max_ref = want.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let max_err = got
        .iter()
        .zip(want)
        .fold(0.0f64, |m, (g, w)| m.max((g - w).abs()));
    max_err / max_ref
}

/// Lower triangle (column-major n × n) only, for comparing a syrk.
fn lower(c: &[f64], n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|idx| if idx % n >= idx / n { c[idx] } else { 0.0 })
        .collect()
}

fn line(what: &str, secs: f64, base: f64, bits: Option<i32>, err: f64) {
    let bits = match bits {
        None => "      ".to_string(),
        Some(-1) => "DECLINED".to_string(),
        Some(b) => format!("bits={b:<2}"),
    };
    println!(
        "  {what:<32} {:>9.3} ms  {:>5.2}x fp64  {bits:<8}  err {err:.1e}",
        secs * 1e3,
        base / secs
    );
}

const BUDGETS: [i32; 4] = [53, 40, 32, 24];

/// K's occupied product, C (n × n) = A A^T with A n × kr: the pass's syrk,
/// or its gemm form.
fn k_case(gpu: &Gpu, label: &str, n: usize, kr: usize, reps: usize) -> Result<()> {
    println!("{label}: K = A A^T, n = {n}, inner = {kr}");
    let a_h = fill(n * kr, 1);
    let a32_h: Vec<f32> = a_h.iter().map(|&x| x as f32).collect();
    let a = gpu.upload(&a_h)?;
    let a32 = gpu.upload(&a32_h)?;
    let c = gpu.alloc::<f64>(n * n)?;
    let c32 = gpu.alloc::<f32>(n * n)?;
    let (ni, ki) = (n as i32, kr as i32);
    let (one, zero) = (1.0f64, 0.0f64);
    let (one32, zero32) = (1.0f32, 0.0f32);

    gpu.mode(DEFAULT_MATH, 53)?;
    let dgemm = || {
        // SAFETY: A is n × kr, C n × n, column-major, leading dimension n.
        cb("cublasDgemm", unsafe {
            cublasDgemm_v2(
                gpu.h, OP_N, OP_T, ni, ni, ki, &one, a.ptr, ni, a.ptr, ni, &zero, c.ptr, ni,
            )
        })
    };
    let dsyrk = || {
        // SAFETY: as above, lower triangle of C.
        cb("cublasDsyrk", unsafe {
            cublasDsyrk_v2(
                gpu.h, FILL_LOWER, OP_N, ni, ki, &one, a.ptr, ni, &zero, c.ptr, ni,
            )
        })
    };
    let base = gpu.time(reps, &dgemm)?;
    dgemm()?;
    let want = c.to_vec()?;
    line("Dgemm (native fp64)", base, base, None, 0.0);
    let t = gpu.time(reps, &dsyrk)?;
    line(
        "Dsyrk (native fp64)",
        t,
        base,
        None,
        rel_err(&lower(&c.to_vec()?, n), &lower(&want, n)),
    );

    let sgemm = || {
        // SAFETY: as Dgemm, in fp32.
        cb("cublasSgemm", unsafe {
            cublasSgemm_v2(
                gpu.h, OP_N, OP_T, ni, ni, ki, &one32, a32.ptr, ni, a32.ptr, ni, &zero32, c32.ptr,
                ni,
            )
        })
    };
    let t = gpu.time(reps, &sgemm)?;
    let got: Vec<f64> = c32.to_vec()?.iter().map(|&x| f64::from(x)).collect();
    line("Sgemm (native fp32)", t, base, None, rel_err(&got, &want));

    for bits in BUDGETS {
        gpu.mode(DEFAULT_MATH, bits)?;
        let ex = || {
            // SAFETY: as Dgemm; alpha and beta are host f64s.
            cb("cublasGemmEx", unsafe {
                cublasGemmEx(
                    gpu.h,
                    OP_N,
                    OP_T,
                    ni,
                    ni,
                    ki,
                    (&raw const one).cast(),
                    a.ptr.cast(),
                    R_64F,
                    ni,
                    a.ptr.cast(),
                    R_64F,
                    ni,
                    (&raw const zero).cast(),
                    c.ptr.cast(),
                    R_64F,
                    ni,
                    COMPUTE_64F_EMULATED_FIXEDPOINT,
                    GEMM_DEFAULT,
                )
            })
        };
        let used = gpu.probe(&ex)?;
        let err = rel_err(&c.to_vec()?, &want);
        let t = gpu.time(reps, &ex)?;
        line(
            &format!("GemmEx emulated, max {bits} bits"),
            t,
            base,
            Some(used),
            err,
        );
    }

    // Does the math mode reach the plain routines? 53 and 32 bits.
    for bits in [53, 32] {
        gpu.mode(FP64_EMULATED_FIXEDPOINT_MATH, bits)?;
        let used = gpu.probe(&dgemm)?;
        let err = rel_err(&c.to_vec()?, &want);
        let t = gpu.time(reps, &dgemm)?;
        line(
            &format!("Dgemm, emulated math, {bits} bits"),
            t,
            base,
            Some(used),
            err,
        );
        let used = gpu.probe(&dsyrk)?;
        let err = rel_err(&lower(&c.to_vec()?, n), &lower(&want, n));
        let t = gpu.time(reps, &dsyrk)?;
        line(
            &format!("Dsyrk, emulated math, {bits} bits"),
            t,
            base,
            Some(used),
            err,
        );
    }
    gpu.mode(DEFAULT_MATH, 53)?;
    Ok(())
}

/// The half-transform: X_Q = B_Q M for every row Q of the batch, B_Q n × n
/// (stride n²), M n × k shared (stride 0), X_Q n × k.
fn half_case(gpu: &Gpu, label: &str, n: usize, k: usize, r: usize, reps: usize) -> Result<()> {
    println!("{label}: half-transform, {r} × (n × n)(n × k), n = {n}, k = {k}");
    let b_h = fill(n * n * r, 3);
    let m_h = fill(n * k, 4);
    let b32_h: Vec<f32> = b_h.iter().map(|&x| x as f32).collect();
    let m32_h: Vec<f32> = m_h.iter().map(|&x| x as f32).collect();
    let (b, m) = (gpu.upload(&b_h)?, gpu.upload(&m_h)?);
    let (b32, m32) = (gpu.upload(&b32_h)?, gpu.upload(&m32_h)?);
    let x = gpu.alloc::<f64>(n * k * r)?;
    let x32 = gpu.alloc::<f32>(n * k * r)?;
    let (ni, kk, ri) = (n as i32, k as i32, r as i32);
    let (sb, sx) = ((n * n) as i64, (n * k) as i64);
    let (one, zero) = (1.0f64, 0.0f64);
    let (one32, zero32) = (1.0f32, 0.0f32);
    let batched = |compute: i32| {
        // SAFETY: B holds r blocks of n², M n k, X r blocks of n k.
        cb("cublasGemmStridedBatchedEx", unsafe {
            cublasGemmStridedBatchedEx(
                gpu.h,
                OP_N,
                OP_N,
                ni,
                kk,
                ni,
                (&raw const one).cast(),
                b.ptr.cast(),
                R_64F,
                ni,
                sb,
                m.ptr.cast(),
                R_64F,
                ni,
                0,
                (&raw const zero).cast(),
                x.ptr.cast(),
                R_64F,
                ni,
                sx,
                ri,
                compute,
                GEMM_DEFAULT,
            )
        })
    };
    gpu.mode(DEFAULT_MATH, 53)?;
    let native = || batched(COMPUTE_64F);
    let base = gpu.time(reps, &native)?;
    native()?;
    let want = x.to_vec()?;
    line("batched, native fp64", base, base, None, 0.0);
    let s = || {
        // SAFETY: as above, fp32.
        cb("cublasSgemmStridedBatched", unsafe {
            cublasSgemmStridedBatched(
                gpu.h, OP_N, OP_N, ni, kk, ni, &one32, b32.ptr, ni, sb, m32.ptr, ni, 0, &zero32,
                x32.ptr, ni, sx, ri,
            )
        })
    };
    let t = gpu.time(reps, &s)?;
    let got: Vec<f64> = x32.to_vec()?.iter().map(|&v| f64::from(v)).collect();
    line("batched, native fp32", t, base, None, rel_err(&got, &want));
    for bits in BUDGETS {
        gpu.mode(DEFAULT_MATH, bits)?;
        let ex = || batched(COMPUTE_64F_EMULATED_FIXEDPOINT);
        let used = gpu.probe(&ex)?;
        let err = rel_err(&x.to_vec()?, &want);
        let t = gpu.time(reps, &ex)?;
        line(
            &format!("batched emulated, max {bits} bits"),
            t,
            base,
            Some(used),
            err,
        );
    }
    gpu.mode(DEFAULT_MATH, 53)?;
    Ok(())
}

fn run() -> Result<()> {
    let reps: usize = match std::env::args().nth(1) {
        Some(s) => s.parse().map_err(|e| format!("{s}: {e}"))?,
        None => 5,
    };
    let gpu = Gpu::new()?;
    // gly5 / gly10 in cc-pVDZ over cc-pVDZ-JKFIT: n_ao 379 / 734, n_occ
    // 80 / 155. A 2 GiB batch holds a few hundred aux rows at gly10.
    k_case(&gpu, "gly5 K, 256 rows", 379, 80 * 256, reps)?;
    k_case(&gpu, "gly10 K, 64 rows", 734, 155 * 64, reps)?;
    k_case(&gpu, "gly10 K, 200 rows", 734, 155 * 200, reps)?;
    half_case(&gpu, "gly10 half, 64 rows", 734, 155, 64, reps)?;
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("emulated-dgemm: {e}");
            ExitCode::FAILURE
        }
    }
}
