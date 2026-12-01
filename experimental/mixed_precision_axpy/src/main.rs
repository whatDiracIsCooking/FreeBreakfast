//! `mixed-precision-axpy [M [N [REPS]]]`: `y <- alpha x + y` over M·N
//! elements, alpha and y fp64, x fp32, by one fused multiply-add per element
//! on the device (axpy.cu, through WarpWraps' `parallel_for`).
//!
//! x and y are filled on the host and uploaded. One call is checked against
//! the host's `f64::mul_add` over every element, bit for bit, and the count of
//! elements where the unfused `alpha * x + y` differs is printed, which shows
//! the device fused. Then `REPS` calls are timed between two syncs.

use std::ffi::c_void;
use std::process::ExitCode;
use std::ptr;
use std::time::Instant;

use wwr_sys::{wwr_memcpy_kind, wwr_status, wwr_stream};

type Result<T> = std::result::Result<T, String>;

unsafe extern "C" {
    /// axpy.cu: queue `y[i] = fma(alpha, (double)x[i], y[i])` for i below n
    /// on `stream`; the vendor's launch status, 0 on success.
    fn fb_mp_axpy(stream: wwr_stream, n: u64, alpha: f64, x: *const f32, y: *mut f64) -> i32;
}

fn rt(call: &str, status: wwr_status) -> Result<()> {
    match status {
        wwr_status::WWR_STATUS_SUCCESS => Ok(()),
        other => Err(format!("{call}: {other:?}")),
    }
}

/// A stream on device 0.
struct Gpu {
    stream: wwr_stream,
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
        Ok(Gpu { stream })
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
        // SAFETY: the stream is live and no Buffer still borrows it; a teardown
        // error has nowhere to go.
        unsafe { wwr_sys::wwr_stream_synchronize(self.stream) };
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

/// `y <- alpha x + y`, queued on the stream; sync or read y to wait for it.
fn axpy(gpu: &Gpu, alpha: f64, x: &Buffer<'_, f32>, y: &mut Buffer<'_, f64>) -> Result<()> {
    if x.len != y.len {
        return Err(format!("x has {} elements and y {}", x.len, y.len));
    }
    // SAFETY: the stream is `gpu`'s; x and y each hold `len` elements of the
    // types named (checked above), and y is borrowed mutably, so nothing else
    // aliases it.
    let status = unsafe { fb_mp_axpy(gpu.stream, x.len as u64, alpha, x.ptr, y.ptr) };
    match status {
        0 => Ok(()),
        code => Err(format!("fb_mp_axpy: launch status {code}")),
    }
}

/// The next value in [-1, 1) of a fixed LCG, 53 random bits.
fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
}

fn arg(args: &[String], i: usize, default: usize) -> Result<usize> {
    args.get(i)
        .map_or(Ok(default), |s| s.parse().map_err(|e| format!("{s}: {e}")))
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let m = arg(&args, 0, 4096)?;
    let n_cols = arg(&args, 1, m)?;
    let reps = arg(&args, 2, 20)?;
    let n = m
        .checked_mul(n_cols)
        .ok_or_else(|| format!("{m} x {n_cols} overflows usize"))?;
    // Not exactly representable, so alpha x[i] is rarely exact and the fused
    // and unfused results differ on many elements.
    let alpha = std::f64::consts::FRAC_1_SQRT_2;

    let mut s = 1;
    let x_h: Vec<f32> = (0..n).map(|_| lcg(&mut s) as f32).collect();
    let mut y_h: Vec<f64> = (0..n).map(|_| lcg(&mut s)).collect();
    let gpu = Gpu::new()?;
    let x = gpu.upload(&x_h)?;
    let mut y = gpu.upload(&y_h)?;

    axpy(&gpu, alpha, &x, &mut y)?;
    let got = y.to_vec()?;

    // Every element against the host's fused result, bit for bit; count where
    // the unfused one differs, which a device that did not fuse would match.
    let (mut wrong, mut unfused_differs) = (0usize, 0usize);
    let mut first_wrong = None;
    for (i, ((&xi, yi), &g)) in x_h.iter().zip(y_h.iter_mut()).zip(&got).enumerate() {
        let want = alpha.mul_add(f64::from(xi), *yi);
        if (alpha * f64::from(xi) + *yi).to_bits() != want.to_bits() {
            unfused_differs += 1;
        }
        if g.to_bits() != want.to_bits() {
            wrong += 1;
            first_wrong.get_or_insert((i, g, want));
        }
        *yi = want;
    }
    println!(
        "n = {m} x {n_cols} = {n}: {wrong} of {n} differ from the host fma; \
         the unfused alpha x + y differs from it on {unfused_differs}"
    );
    if let Some((i, g, want)) = first_wrong {
        return Err(format!("check failed: y[{i}] = {g:e}, host fma {want:e}"));
    }
    drop(got);
    drop(y_h);

    gpu.sync()?;
    let t = Instant::now();
    for _ in 0..reps {
        axpy(&gpu, alpha, &x, &mut y)?;
    }
    gpu.sync()?;
    let secs = t.elapsed().as_secs_f64() / reps.max(1) as f64;
    // x read (4 bytes), y read and written (8 + 8).
    let gbs = 20.0 * n as f64 / secs / 1e9;
    println!("{reps} calls: {:.3} ms each, {gbs:.0} GB/s", secs * 1e3);
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("mixed-precision-axpy: {e}");
            ExitCode::FAILURE
        }
    }
}
