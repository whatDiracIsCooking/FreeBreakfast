//! `emulation-probe key=value ...`: one cuBLAS fp64 call, native or under
//! fixed-point emulation, timed under the conditions a free-breakfast run
//! puts it in (issue #2225). One configuration per process, so nothing a
//! previous configuration left in the memory pool is reused.
//!
//! Keys (defaults in brackets):
//! - `shape`: `k9920`, `k31000` (K's product, n = 734, inner n_occ · rows),
//!   `h64`, `h200` (the half-transform, rows × (734²)(734 × 155)) [`k31000`]
//! - `mode`: `emu` (the handle as `wwr_blas_set_fp64_emulation` leaves it:
//!   EAGER, FIXED mantissa control, 53 bits, the emulated math mode) or
//!   `native` [`emu`]
//! - `op`: for a K shape, `gemm` (`Dgemm(N, T)`, what an emulated run calls)
//!   or `syrk` (`Dsyrk`, what a native run calls) [`gemm`]
//! - `ws`: the workspace bound with `cublasSetWorkspace`, in MiB, or `none`
//!   for cuBLAS's own [`none`]
//! - `free`: fill the card with `wwr_malloc` ballast until this many MiB are
//!   free just before the first call, or `none` [`none`]
//! - `sync`: `each` (a stream sync after every call) or `end` (one after the
//!   timed loop, as the earlier probe did) [`end`]
//! - `beta`: 0, or 1 into a nonzero C [0]
//! - `threshold`: the current memory pool's release threshold, `max` or
//!   `default` (0: freed pool memory goes back to the driver at a sync)
//!   [`default`]
//! - `reps`: timed calls after the first [10]
//!
//! It prints one `key=value` line: the configuration; the first call's time
//! (synced) and the mean of the timed calls; the bits each call reports
//! through the bit-count pointer (53, or -1 for a native fallback; -7 is the
//! sentinel, so the call never looked at emulation); the card's free memory
//! before the first call, right after it returns (unsynced), after a sync,
//! and after the timed loop; the pool's reserved memory and its high-water
//! mark; and the first call's error against a native `Dgemm`.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::process::ExitCode;
use std::ptr;
use std::time::Instant;

use wwr_sys::{wwr_mem_pool, wwr_mem_pool_attr, wwr_memcpy_kind, wwr_status, wwr_stream};

type Result<T> = std::result::Result<T, String>;
type Handle = *mut c_void;

// cublas_api.h, CUDA 13.0.
const OP_N: i32 = 0;
const OP_T: i32 = 1;
const FILL_LOWER: i32 = 0;
const DEFAULT_MATH: i32 = 0;
const FP64_EMULATED_FIXEDPOINT_MATH: i32 = 8;
const EMULATION_STRATEGY_EAGER: i32 = 2;
const MANTISSA_CONTROL_FIXED: i32 = 1;
const SENTINEL: i32 = -7;
const MIB: usize = 1 << 20;

#[link(name = "cublas")]
unsafe extern "C" {
    fn cublasCreate_v2(handle: *mut Handle) -> i32;
    fn cublasDestroy_v2(handle: Handle) -> i32;
    fn cublasSetStream_v2(handle: Handle, stream: wwr_stream) -> i32;
    fn cublasSetWorkspace_v2(handle: Handle, ws: *mut c_void, bytes: usize) -> i32;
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
    fn cublasDgemv_v2(
        h: Handle,
        ta: i32,
        m: i32,
        n: i32,
        alpha: *const f64,
        a: *const f64,
        lda: i32,
        x: *const f64,
        incx: i32,
        beta: *const f64,
        y: *mut f64,
        incy: i32,
    ) -> i32;
    fn cublasDgemmStridedBatched(
        h: Handle,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const f64,
        a: *const f64,
        lda: i32,
        sa: i64,
        b: *const f64,
        ldb: i32,
        sb: i64,
        beta: *const f64,
        c: *mut f64,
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

/// The card's free bytes, unsynced: what is reserved right now.
fn free_now() -> Result<usize> {
    let (mut free, mut total) = (0usize, 0usize);
    // SAFETY: valid out-pointers.
    rt("wwr_mem_get_info", unsafe {
        wwr_sys::wwr_mem_get_info(&mut free, &mut total)
    })?;
    Ok(free)
}

fn mib(bytes: usize) -> f64 {
    bytes as f64 / MIB as f64
}

/// Device memory from `wwr_malloc`, as the budget allocates it.
struct Dev<T> {
    ptr: *mut T,
    len: usize,
}

impl<T> Dev<T> {
    fn new(len: usize) -> Result<Self> {
        let mut raw: *mut c_void = ptr::null_mut();
        // SAFETY: a valid out-pointer.
        rt("wwr_malloc", unsafe {
            wwr_sys::wwr_malloc(&mut raw, (len * size_of::<T>()).max(1))
        })?;
        Ok(Dev {
            ptr: raw.cast(),
            len,
        })
    }
}

impl<T: Copy + Default> Dev<T> {
    fn from_host(host: &[T]) -> Result<Self> {
        let d: Dev<T> = Dev::new(host.len())?;
        // SAFETY: both hold host.len() elements; the default stream, synchronous.
        rt("wwr_memcpy_async", unsafe {
            wwr_sys::wwr_memcpy_async(
                d.ptr.cast(),
                host.as_ptr().cast(),
                size_of_val(host),
                wwr_memcpy_kind::WWR_MEMCPY_HOST_TO_DEVICE,
                ptr::null_mut(),
            )
        })?;
        // SAFETY: a plain runtime call.
        rt("wwr_device_synchronize", unsafe {
            wwr_sys::wwr_device_synchronize()
        })?;
        Ok(d)
    }

    fn to_host(&self) -> Result<Vec<T>> {
        let mut host = vec![T::default(); self.len];
        // SAFETY: a plain runtime call, so every stream's work is done.
        rt("wwr_device_synchronize", unsafe {
            wwr_sys::wwr_device_synchronize()
        })?;
        // SAFETY: both hold `len` elements.
        rt("wwr_memcpy_async", unsafe {
            wwr_sys::wwr_memcpy_async(
                host.as_mut_ptr().cast(),
                self.ptr.cast(),
                size_of_val(host.as_slice()),
                wwr_memcpy_kind::WWR_MEMCPY_DEVICE_TO_HOST,
                ptr::null_mut(),
            )
        })?;
        // SAFETY: as above.
        rt("wwr_device_synchronize", unsafe {
            wwr_sys::wwr_device_synchronize()
        })?;
        Ok(host)
    }

    /// Overwrite with `host` (same length).
    fn set(&self, host: &[T]) -> Result<()> {
        // SAFETY: both hold `len` elements; synced below.
        rt("wwr_memcpy_async", unsafe {
            wwr_sys::wwr_memcpy_async(
                self.ptr.cast(),
                host.as_ptr().cast(),
                size_of_val(host),
                wwr_memcpy_kind::WWR_MEMCPY_HOST_TO_DEVICE,
                ptr::null_mut(),
            )
        })?;
        // SAFETY: a plain runtime call.
        rt("wwr_device_synchronize", unsafe {
            wwr_sys::wwr_device_synchronize()
        })
    }
}

impl<T> Drop for Dev<T> {
    fn drop(&mut self) {
        // SAFETY: allocated by wwr_malloc, freed once; wwr_free syncs.
        unsafe { wwr_sys::wwr_free(self.ptr.cast()) };
    }
}

/// `u · 2^-s`, u in [-1, 1), s in [0, 20), from a fixed LCG: the earlier
/// probe's inputs.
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

#[derive(Clone, Copy, PartialEq)]
enum Op {
    Gemm,
    Syrk,
    Batched,
    /// J's `s += γ_Q B_Q`: `Dgemv(N)` of an n² × rows matrix.
    GemvN,
    /// γ's `γ_Q = 2 M_Q · C`: `Dgemv(T)` of an (n · 155) × rows matrix.
    GemvT,
}

struct Config {
    shape: String,
    emu: bool,
    op: Op,
    ws_mib: Option<usize>,
    free_mib: Option<usize>,
    sync_each: bool,
    beta: f64,
    threshold_max: bool,
    reps: usize,
}

fn parse() -> Result<Config> {
    let mut kv = BTreeMap::new();
    for arg in std::env::args().skip(1) {
        let (k, v) = arg
            .split_once('=')
            .ok_or_else(|| format!("{arg}: expected key=value"))?;
        kv.insert(k.to_string(), v.to_string());
    }
    let get = |k: &str, d: &str| kv.get(k).cloned().unwrap_or_else(|| d.to_string());
    let num = |s: String| -> Result<Option<usize>> {
        match s.as_str() {
            "none" => Ok(None),
            _ => s.parse().map(Some).map_err(|e| format!("{s}: {e}")),
        }
    };
    let shape = get("shape", "k31000");
    let op = match (shape.starts_with('k'), get("op", "gemm").as_str()) {
        _ if shape == "jn62" => Op::GemvN,
        _ if shape == "jt62" => Op::GemvT,
        (false, _) => Op::Batched,
        (true, "gemm") => Op::Gemm,
        (true, "syrk") => Op::Syrk,
        (_, o) => return Err(format!("op={o}")),
    };
    Ok(Config {
        emu: match get("mode", "emu").as_str() {
            "emu" => true,
            "native" => false,
            m => return Err(format!("mode={m}")),
        },
        op,
        ws_mib: num(get("ws", "none"))?,
        free_mib: num(get("free", "none"))?,
        sync_each: match get("sync", "end").as_str() {
            "each" => true,
            "end" => false,
            s => return Err(format!("sync={s}")),
        },
        beta: get("beta", "0").parse().map_err(|e| format!("beta: {e}"))?,
        threshold_max: match get("threshold", "default").as_str() {
            "max" => true,
            "default" => false,
            t => return Err(format!("threshold={t}")),
        },
        reps: get("reps", "10")
            .parse()
            .map_err(|e| format!("reps: {e}"))?,
        shape,
    })
}

/// The operands of one shape and the call that uses them.
struct Problem {
    n: usize,
    /// K: inner dimension; half-transform: columns of M.
    k: usize,
    /// Half-transform: blocks in the batch.
    rows: usize,
    a: Dev<f64>,
    m: Option<Dev<f64>>,
    c: Dev<f64>,
    c0: Vec<f64>,
}

impl Problem {
    fn new(cfg: &Config) -> Result<Self> {
        let n = 734;
        let (k, rows) = match cfg.shape.as_str() {
            "k9920" => (155 * 64, 0),
            "k31000" => (155 * 200, 0),
            "h64" => (155, 64),
            "h200" => (155, 200),
            // The run's batches are 62 rows at gly10 on the 3080.
            "jn62" => (n * n, 62),
            "jt62" => (n * 155, 62),
            s => return Err(format!("shape={s}")),
        };
        let (a, m, clen) = if matches!(cfg.op, Op::GemvN | Op::GemvT) {
            let (xlen, ylen) = if cfg.op == Op::GemvN {
                (rows, k)
            } else {
                (k, rows)
            };
            (
                Dev::from_host(&fill(k * rows, 6))?,
                Some(Dev::from_host(&fill(xlen, 7))?),
                ylen,
            )
        } else if rows == 0 {
            (Dev::from_host(&fill(n * k, 1))?, None, n * n)
        } else {
            (
                Dev::from_host(&fill(n * n * rows, 3))?,
                Some(Dev::from_host(&fill(n * k, 4))?),
                n * k * rows,
            )
        };
        let c0 = if cfg.beta == 0.0 {
            vec![0.0; clen]
        } else {
            fill(clen, 5)
        };
        let c = Dev::from_host(&c0)?;
        Ok(Problem {
            n,
            k,
            rows,
            a,
            m,
            c,
            c0,
        })
    }

    /// One call of `op` on handle `h`, C = alpha op(...) + beta C.
    fn call(&self, h: Handle, op: Op, beta: f64, c: *mut f64) -> Result<()> {
        let (ni, ki) = (self.n as i32, self.k as i32);
        let one = 1.0f64;
        match op {
            // SAFETY: A is n × k, C n × n, column-major, leading dimension n.
            Op::Gemm => cb("cublasDgemm", unsafe {
                cublasDgemm_v2(
                    h, OP_N, OP_T, ni, ni, ki, &one, self.a.ptr, ni, self.a.ptr, ni, &beta, c, ni,
                )
            }),
            // SAFETY: as above, the lower triangle of C.
            Op::Syrk => cb("cublasDsyrk", unsafe {
                cublasDsyrk_v2(
                    h, FILL_LOWER, OP_N, ni, ki, &one, self.a.ptr, ni, &beta, c, ni,
                )
            }),
            Op::GemvN | Op::GemvT => {
                let x = self.m.as_ref().expect("a gemv has x");
                let ta = if op == Op::GemvN { OP_N } else { OP_T };
                // SAFETY: A is k × rows (leading dimension k); x and y are
                // sized for `ta` in Problem::new.
                cb("cublasDgemv", unsafe {
                    cublasDgemv_v2(
                        h,
                        ta,
                        self.k as i32,
                        self.rows as i32,
                        &one,
                        self.a.ptr,
                        self.k as i32,
                        x.ptr,
                        1,
                        &beta,
                        c,
                        1,
                    )
                })
            }
            Op::Batched => {
                let m = self.m.as_ref().expect("a half-transform has M");
                let (sb, sx) = ((self.n * self.n) as i64, (self.n * self.k) as i64);
                // SAFETY: A holds rows blocks of n², M n × k, C rows blocks of n × k.
                cb("cublasDgemmStridedBatched", unsafe {
                    cublasDgemmStridedBatched(
                        h,
                        OP_N,
                        OP_N,
                        ni,
                        ki,
                        ni,
                        &one,
                        self.a.ptr,
                        ni,
                        sb,
                        m.ptr,
                        ni,
                        0,
                        &beta,
                        c,
                        ni,
                        sx,
                        self.rows as i32,
                    )
                })
            }
        }
    }
}

fn pool_attr(pool: wwr_mem_pool, attr: wwr_mem_pool_attr) -> Result<u64> {
    let mut v = 0u64;
    // SAFETY: these attributes are u64s.
    rt("wwr_mem_pool_get_attribute", unsafe {
        wwr_sys::wwr_mem_pool_get_attribute(pool, attr, (&raw mut v).cast())
    })?;
    Ok(v)
}

fn run() -> Result<()> {
    let cfg = parse()?;
    // SAFETY: a plain runtime call.
    rt("wwr_set_device", unsafe { wwr_sys::wwr_set_device(0) })?;
    let mut stream = ptr::null_mut();
    // SAFETY: a valid out-pointer.
    rt("wwr_stream_create", unsafe {
        wwr_sys::wwr_stream_create(&mut stream)
    })?;
    let sync = || {
        // SAFETY: the stream is live.
        rt("wwr_stream_synchronize", unsafe {
            wwr_sys::wwr_stream_synchronize(stream)
        })
    };
    let mut pool: wwr_mem_pool = ptr::null_mut();
    // SAFETY: a valid out-pointer.
    rt("wwr_device_get_mem_pool", unsafe {
        wwr_sys::wwr_device_get_mem_pool(&mut pool, 0)
    })?;
    if cfg.threshold_max {
        let mut v = u64::MAX;
        // SAFETY: the release threshold is a u64.
        rt("wwr_mem_pool_set_attribute", unsafe {
            wwr_sys::wwr_mem_pool_set_attribute(
                pool,
                wwr_mem_pool_attr::WWR_MEM_POOL_ATTR_RELEASE_THRESHOLD,
                (&raw mut v).cast(),
            )
        })?;
    }

    let mut h = ptr::null_mut();
    // SAFETY: a valid out-pointer.
    cb("cublasCreate", unsafe { cublasCreate_v2(&mut h) })?;
    // SAFETY: both live.
    cb("cublasSetStream", unsafe { cublasSetStream_v2(h, stream) })?;
    let ws = match cfg.ws_mib {
        Some(w) => {
            let d = Dev::<u8>::new(w * MIB)?;
            // SAFETY: d holds w MiB and outlives every call on the handle.
            cb("cublasSetWorkspace", unsafe {
                cublasSetWorkspace_v2(h, d.ptr.cast(), w * MIB)
            })?;
            Some(d)
        }
        None => None,
    };

    let p = Problem::new(&cfg)?;
    // The reference: native Dgemm (or the batched one) from C0, on its own C.
    let want = {
        let r = Dev::from_host(&p.c0)?;
        let op = if cfg.op == Op::Syrk { Op::Gemm } else { cfg.op };
        p.call(h, op, cfg.beta, r.ptr)?;
        sync()?;
        r.to_host()?
    };

    // SAFETY: the handle is live; nothing in flight.
    cb("cublasSetEmulationStrategy", unsafe {
        cublasSetEmulationStrategy(h, EMULATION_STRATEGY_EAGER)
    })?;
    // SAFETY: as above.
    cb("cublasSetFixedPointEmulationMantissaControl", unsafe {
        cublasSetFixedPointEmulationMantissaControl(h, MANTISSA_CONTROL_FIXED)
    })?;
    // SAFETY: as above.
    cb("cublasSetFixedPointEmulationMaxMantissaBitCount", unsafe {
        cublasSetFixedPointEmulationMaxMantissaBitCount(h, 53)
    })?;
    let math = if cfg.emu {
        FP64_EMULATED_FIXEDPOINT_MATH
    } else {
        DEFAULT_MATH
    };
    // SAFETY: as above.
    cb("cublasSetMathMode", unsafe { cublasSetMathMode(h, math) })?;

    // One bit-count slot per call, so a fallback anywhere in the loop shows.
    let bits = Dev::from_host(&vec![SENTINEL; cfg.reps + 1])?;
    let point = |i: usize| {
        // SAFETY: slot i is within `bits`, which outlives the handle's use.
        cb("set bit-count pointer", unsafe {
            cublasSetFixedPointEmulationMantissaBitCountPointer(h, bits.ptr.add(i))
        })
    };

    // The ballast: wwr_malloc in 256 MiB pieces, then one to the target.
    let mut ballast = Vec::new();
    if let Some(target) = cfg.free_mib {
        let target = target * MIB;
        loop {
            let free = free_now()?;
            if free <= target + MIB {
                break;
            }
            let take = (free - target).min(256 * MIB);
            ballast.push(Dev::<u8>::new(take)?);
        }
    }
    // SAFETY: a plain runtime call.
    rt("wwr_device_synchronize", unsafe {
        wwr_sys::wwr_device_synchronize()
    })?;

    let reserved = wwr_mem_pool_attr::WWR_MEM_POOL_ATTR_RESERVED_MEM_CURRENT;
    let reserved_high = wwr_mem_pool_attr::WWR_MEM_POOL_ATTR_RESERVED_MEM_HIGH;
    let pool0 = pool_attr(pool, reserved)?;
    let free0 = free_now()?;
    point(0)?;
    let t = Instant::now();
    p.call(h, cfg.op, cfg.beta, p.c.ptr)?;
    let free1 = free_now()?;
    sync()?;
    let first = t.elapsed().as_secs_f64();
    let free2 = free_now()?;
    let pool2 = pool_attr(pool, reserved)?;
    let got = p.c.to_host()?;
    let err = if cfg.op == Op::Syrk {
        rel_err(&lower(&got, p.n), &lower(&want, p.n))
    } else {
        rel_err(&got, &want)
    };
    p.c.set(&p.c0)?;

    let t = Instant::now();
    for i in 1..=cfg.reps {
        point(i)?;
        p.call(h, cfg.op, cfg.beta, p.c.ptr)?;
        if cfg.sync_each {
            sync()?;
        }
    }
    sync()?;
    let mean = t.elapsed().as_secs_f64() / cfg.reps.max(1) as f64;
    let free3 = free_now()?;
    let pool3 = pool_attr(pool, reserved)?;
    let pool_high = pool_attr(pool, reserved_high)?;
    // SAFETY: the handle is live; clears the pointer before `bits` drops.
    cb("clear bit-count pointer", unsafe {
        cublasSetFixedPointEmulationMantissaBitCountPointer(h, ptr::null_mut())
    })?;
    let used = bits.to_host()?;
    let mut counts = BTreeMap::new();
    for b in &used[1..] {
        *counts.entry(*b).or_insert(0usize) += 1;
    }
    let loop_bits: Vec<String> = counts.iter().map(|(b, c)| format!("{b}x{c}")).collect();

    println!(
        "shape={} mode={} op={} ws={} free={} sync={} beta={} threshold={} \
         first_ms={:.3} mean_ms={:.3} bits_first={} bits_loop={} \
         free0_mib={:.0} d_free_call_mib={:.1} d_free_sync_mib={:.1} d_free_loop_mib={:.1} \
         pool0_mib={:.1} pool_after_first_mib={:.1} pool_after_loop_mib={:.1} pool_high_mib={:.1} \
         err={:.1e} ballast_mib={:.0}",
        cfg.shape,
        if cfg.emu { "emu" } else { "native" },
        match cfg.op {
            Op::Gemm => "gemm",
            Op::Syrk => "syrk",
            Op::Batched => "batched",
            Op::GemvN => "gemv_n",
            Op::GemvT => "gemv_t",
        },
        cfg.ws_mib.map_or("none".into(), |w| w.to_string()),
        cfg.free_mib.map_or("none".into(), |w| w.to_string()),
        if cfg.sync_each { "each" } else { "end" },
        cfg.beta,
        if cfg.threshold_max { "max" } else { "default" },
        first * 1e3,
        mean * 1e3,
        used[0],
        loop_bits.join(","),
        mib(free0),
        mib(free0) - mib(free1),
        mib(free0) - mib(free2),
        mib(free0) - mib(free3),
        pool0 as f64 / MIB as f64,
        pool2 as f64 / MIB as f64,
        pool3 as f64 / MIB as f64,
        pool_high as f64 / MIB as f64,
        err,
        ballast.iter().map(|b| mib(b.len)).sum::<f64>(),
    );

    drop(ballast);
    drop(p);
    // SAFETY: nothing in flight after the syncs above.
    unsafe { cublasDestroy_v2(h) };
    drop(ws);
    // SAFETY: the stream is idle.
    unsafe { wwr_sys::wwr_stream_destroy(stream) };
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("emulation-probe: {e}");
            ExitCode::FAILURE
        }
    }
}
