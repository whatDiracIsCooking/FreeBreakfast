//! `mixed-precision-gemm [M [N [K [REPS]]]]`: `C = A B`, A and B fp16, C fp32,
//! accumulated in fp32, through WarpWraps' `wwr_blas_gemm_ex` (cuBLAS's
//! `cublasGemmEx` or hipBLAS's `hipblasGemmEx`, whichever the linked
//! `libwwr_capi_blas.so` was built for).
//!
//! A and B are filled on the host, rounded to fp16 with `wwr_float2half`, and
//! uploaded. One call is checked at a sample of entries against a host fp32 sum
//! over the same fp16 values, then `REPS` calls are timed between two syncs.

use std::ffi::c_void;
use std::process::ExitCode;
use std::ptr;
use std::time::Instant;

use wwr_sys::{
    wwr_blas_compute_type, wwr_blas_data_type, wwr_blas_gemm_algo, wwr_blas_handle,
    wwr_blas_operation, wwr_blas_pointer_mode, wwr_blas_status, wwr_half, wwr_memcpy_kind,
    wwr_status, wwr_stream,
};

type Result<T> = std::result::Result<T, String>;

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

/// A stream on device 0 and a BLAS handle bound to it, host pointer mode.
struct Gpu {
    stream: wwr_stream,
    handle: wwr_blas_handle,
}

impl Gpu {
    fn new() -> Result<Self> {
        // SAFETY: a plain runtime call.
        rt("wwr_set_device", unsafe { wwr_sys::wwr_set_device(0) })?;
        let mut stream = ptr::null_mut();
        // SAFETY: `stream` is a valid out-pointer.
        rt("wwr_stream_create", unsafe {
            wwr_sys::wwr_stream_create(&mut stream)
        })?;
        let mut handle = ptr::null_mut();
        // SAFETY: `handle` is a valid out-pointer.
        if let Err(e) = blas("wwr_blas_create", unsafe {
            wwr_sys::wwr_blas_create(&mut handle)
        }) {
            // SAFETY: created above, not yet owned by a Gpu.
            unsafe { wwr_sys::wwr_stream_destroy(stream) };
            return Err(e);
        }
        let gpu = Gpu { stream, handle };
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

    /// A device copy of `host`, waited for.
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

    /// `len` uninitialised elements of T on the device, in stream order.
    fn alloc<T>(&self, len: usize) -> Result<Buffer<'_, T>> {
        let bytes = len
            .checked_mul(size_of::<T>())
            .ok_or_else(|| format!("{len} elements overflow usize bytes"))?;
        let mut raw: *mut c_void = ptr::null_mut();
        // SAFETY: `raw` is a valid out-pointer; the stream is live.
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
        // SAFETY: both are live and no Buffer still borrows them; a teardown
        // error has nowhere to go.
        unsafe { wwr_sys::wwr_stream_synchronize(self.stream) };
        // SAFETY: as above.
        unsafe { wwr_sys::wwr_blas_destroy(self.handle) };
        // SAFETY: as above.
        unsafe { wwr_sys::wwr_stream_destroy(self.stream) };
    }
}

/// `len` elements of T on the device, freed in stream order on drop.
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

/// `C = A B`: A `m x k` and B `k x n` fp16, C `m x n` fp32, all column-major
/// with leading dimension their row count, accumulated in fp32. Queued on the
/// stream; sync or read C to wait for it.
fn gemm_f16_f32(
    gpu: &Gpu,
    (m, n, k): (usize, usize, usize),
    a: &Buffer<'_, wwr_half>,
    b: &Buffer<'_, wwr_half>,
    c: &mut Buffer<'_, f32>,
) -> Result<()> {
    if a.len != m * k || b.len != k * n || c.len != m * n {
        return Err(format!(
            "buffers of {}, {}, {} for m, n, k = {m}, {n}, {k}",
            a.len, b.len, c.len
        ));
    }
    let (alpha, beta) = (1.0f32, 0.0f32);
    // SAFETY: the handle is `gpu`'s; A, B and C hold m k, k n and m n
    // elements of the types named, leading dimension their rows (checked
    // above); alpha and beta are host f32s, as host pointer mode and an fp32
    // compute type require.
    blas("wwr_blas_gemm_ex", unsafe {
        wwr_sys::wwr_blas_gemm_ex(
            gpu.handle,
            wwr_blas_operation::WWR_BLAS_OP_N,
            wwr_blas_operation::WWR_BLAS_OP_N,
            dim(m, "m")?,
            dim(n, "n")?,
            dim(k, "k")?,
            (&raw const alpha).cast(),
            a.ptr.cast(),
            wwr_blas_data_type::WWR_BLAS_R_16F,
            dim(m.max(1), "lda")?,
            b.ptr.cast(),
            wwr_blas_data_type::WWR_BLAS_R_16F,
            dim(k.max(1), "ldb")?,
            (&raw const beta).cast(),
            c.ptr.cast(),
            wwr_blas_data_type::WWR_BLAS_R_32F,
            dim(m.max(1), "ldc")?,
            wwr_blas_compute_type::WWR_BLAS_COMPUTE_32F,
            wwr_blas_gemm_algo::WWR_BLAS_GEMM_DEFAULT,
        )
    })
}

/// `len` values in [-1, 1) from a fixed LCG, rounded to fp16.
fn fill_half(len: usize, seed: u64) -> Vec<wwr_half> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let x = ((s >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0;
            // SAFETY: a pure host conversion.
            unsafe { wwr_sys::wwr_float2half(x) }
        })
        .collect()
}

fn to_f32(h: &[wwr_half]) -> Vec<f32> {
    // SAFETY: a pure host conversion.
    h.iter()
        .map(|&x| unsafe { wwr_sys::wwr_half2float(x) })
        .collect()
}

fn arg(args: &[String], i: usize, default: usize) -> Result<usize> {
    args.get(i)
        .map_or(Ok(default), |s| s.parse().map_err(|e| format!("{s}: {e}")))
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let m = arg(&args, 0, 4096)?;
    let n = arg(&args, 1, m)?;
    let k = arg(&args, 2, n)?;
    let reps = arg(&args, 3, 20)?;

    let a_h = fill_half(m * k, 1);
    let b_h = fill_half(k * n, 2);
    let gpu = Gpu::new()?;
    let a = gpu.upload(&a_h)?;
    let b = gpu.upload(&b_h)?;
    let mut c = gpu.alloc::<f32>(m * n)?;

    gemm_f16_f32(&gpu, (m, n, k), &a, &b, &mut c)?;
    let c_h = c.to_vec()?;

    // Check a sample of entries against a host fp32 sum over the same fp16
    // values. The device sums in another order, so the bar is relative to
    // the largest |C| sampled, at about K fp32 roundings.
    let (a32, b32) = (to_f32(&a_h), to_f32(&b_h));
    let samples = 64.min(m * n);
    let (mut max_err, mut max_ref) = (0.0f32, 0.0f32);
    for s in 0..samples {
        let idx = s * (m * n) / samples.max(1);
        let (i, j) = (idx % m, idx / m);
        let want: f32 = (0..k).map(|l| a32[i + l * m] * b32[l + j * k]).sum();
        max_err = max_err.max((c_h[idx] - want).abs());
        max_ref = max_ref.max(want.abs());
    }
    let rel = if max_ref > 0.0 {
        max_err / max_ref
    } else {
        max_err
    };
    let bar = (k.max(1) as f32) * f32::EPSILON;
    println!(
        "m n k = {m} {n} {k}: {samples} entries, max |err| / max |C| = {rel:.2e} (bar {bar:.2e})"
    );
    if rel > bar {
        return Err(format!("check failed: {rel:.2e} > {bar:.2e}"));
    }

    gpu.sync()?;
    let t = Instant::now();
    for _ in 0..reps {
        gemm_f16_f32(&gpu, (m, n, k), &a, &b, &mut c)?;
    }
    gpu.sync()?;
    let secs = t.elapsed().as_secs_f64() / reps.max(1) as f64;
    let tflops = 2.0 * (m * n * k) as f64 / secs / 1e12;
    println!(
        "{reps} calls: {:.3} ms each, {tflops:.1} TFLOP/s",
        secs * 1e3
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("mixed-precision-gemm: {e}");
            ExitCode::FAILURE
        }
    }
}
