//! One device, one stream, one BLAS handle, and dense row-major tensors
//! on it, with the two operations the CCSD equations are written in:
//!
//! - [`Gpu::einsum`]: `out = alpha · Σ_K a·b + beta · out` for a pairwise
//!   contraction spelled as numpy spells it (`"kcld,ilcd->ki"`): each
//!   index in exactly two of the three terms, none in all three. Each
//!   operand is laid out by `ccsd.cu`'s permute (free indices then
//!   contracted for `a`, contracted then free for `b`), multiplied by one
//!   dgemm, and the product added into `out` in `out`'s order, by the
//!   dgemm itself when that order is already the product's.
//! - [`Gpu::add_permuted`]: `out = alpha · permute(a) + beta · out`
//!   (`"iajb->ijab"`), the transposes the equations add.
//!
//! Every buffer is allocated and freed in stream order; the scratch of
//! one einsum lives for that call.

use std::collections::HashMap;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::ptr;

use wwr_sys::{
    wwr_blas_handle, wwr_blas_operation, wwr_blas_pointer_mode, wwr_blas_status, wwr_memcpy_kind,
    wwr_status, wwr_stream,
};

pub type Result<T> = std::result::Result<T, String>;

unsafe extern "C" {
    /// ccsd.cu: `out = alpha permute(in) + beta out`, rank ≤ 4, into the
    /// whole of `out` or a block of it.
    fn fb_ccsd_permute(
        stream: wwr_stream,
        rank: i32,
        dims: *const u64,
        strides: *const u64,
        out_strides: *const u64,
        alpha: f64,
        input: *const f64,
        beta: f64,
        out: *mut f64,
    ) -> i32;
    /// ccsd.cu: `t1[i,a] /= ε_i − ε_a`.
    fn fb_ccsd_divide_t1(
        stream: wwr_stream,
        nocc: u64,
        nvir: u64,
        eps: *const f64,
        t1: *mut f64,
    ) -> i32;
    /// ccsd.cu: `t2[i,j,a,b] /= ε_i + ε_j − ε_a − ε_b`.
    fn fb_ccsd_divide_t2(
        stream: wwr_stream,
        nocc: u64,
        nvir: u64,
        eps: *const f64,
        t2: *mut f64,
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

fn launch(call: &str, status: i32) -> Result<()> {
    match status {
        0 => Ok(()),
        code => Err(format!("{call}: launch status {code}")),
    }
}

fn i32_of(n: usize, what: &str) -> Result<i32> {
    i32::try_from(n).map_err(|_| format!("{what} = {n} does not fit a BLAS int"))
}

/// A stream and a BLAS handle on one device, host pointer mode.
pub struct Gpu {
    stream: wwr_stream,
    handle: wwr_blas_handle,
}

impl Gpu {
    /// A stream and BLAS handle on device `device`.
    pub fn new(device: i32) -> Result<Self> {
        // SAFETY: a plain runtime call.
        rt("wwr_set_device", unsafe { wwr_sys::wwr_set_device(device) })?;
        let mut stream = ptr::null_mut();
        // SAFETY: `stream` is a valid out-pointer.
        rt("wwr_stream_create", unsafe {
            wwr_sys::wwr_stream_create(&mut stream)
        })?;
        let mut handle = ptr::null_mut();
        // SAFETY: `handle` is a valid out-pointer.
        let made = blas("wwr_blas_create", unsafe {
            wwr_sys::wwr_blas_create(&mut handle)
        });
        if let Err(e) = made {
            // SAFETY: the stream was made above and nothing uses it.
            unsafe { wwr_sys::wwr_stream_destroy(stream) };
            return Err(e);
        }
        let gpu = Gpu { stream, handle };
        // SAFETY: both are live.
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

    /// Block until everything queued has finished.
    pub fn sync(&self) -> Result<()> {
        // SAFETY: the stream is live for as long as `self` is.
        rt("wwr_stream_synchronize", unsafe {
            wwr_sys::wwr_stream_synchronize(self.stream)
        })
    }

    fn alloc(&self, len: usize) -> Result<DevBuf<'_>> {
        let mut raw: *mut c_void = ptr::null_mut();
        let bytes = len
            .checked_mul(size_of::<f64>())
            .ok_or_else(|| format!("{len} doubles overflow usize bytes"))?;
        // SAFETY: `raw` is a valid out-pointer; the stream is live.
        rt("wwr_malloc_async", unsafe {
            wwr_sys::wwr_malloc_async(&mut raw, bytes.max(8), self.stream)
        })?;
        Ok(DevBuf {
            gpu: self,
            ptr: raw.cast(),
            len,
            _not_send: PhantomData,
        })
    }

    /// A tensor of `dims`, uninitialised.
    pub fn empty(&self, dims: &[usize]) -> Result<Tensor<'_>> {
        let len = dims.iter().product();
        Ok(Tensor {
            dims: dims.to_vec(),
            buf: self.alloc(len)?,
        })
    }

    /// A tensor of `dims`, zero.
    pub fn zeros(&self, dims: &[usize]) -> Result<Tensor<'_>> {
        let t = self.empty(dims)?;
        // SAFETY: the buffer holds `len` doubles (at least 8 bytes).
        rt("wwr_memset_async", unsafe {
            wwr_sys::wwr_memset_async(
                t.buf.ptr.cast(),
                0,
                t.buf.len * size_of::<f64>(),
                self.stream,
            )
        })?;
        Ok(t)
    }

    /// A device copy of `host`, row-major `dims`; waited for, so `host`
    /// may be dropped.
    pub fn upload(&self, dims: &[usize], host: &[f64]) -> Result<Tensor<'_>> {
        let len: usize = dims.iter().product();
        if len != host.len() {
            return Err(format!(
                "{dims:?} holds {len} elements, the host slice {}",
                host.len()
            ));
        }
        let t = self.empty(dims)?;
        // SAFETY: both sides hold `len` doubles.
        rt("wwr_memcpy_async", unsafe {
            wwr_sys::wwr_memcpy_async(
                t.buf.ptr.cast(),
                host.as_ptr().cast(),
                size_of_val(host),
                wwr_memcpy_kind::WWR_MEMCPY_HOST_TO_DEVICE,
                self.stream,
            )
        })?;
        self.sync()?;
        Ok(t)
    }

    /// `t`'s elements on the host, waited for.
    pub fn download(&self, t: &Tensor<'_>) -> Result<Vec<f64>> {
        let mut host = vec![0.0; t.buf.len];
        // SAFETY: both sides hold `len` doubles.
        rt("wwr_memcpy_async", unsafe {
            wwr_sys::wwr_memcpy_async(
                host.as_mut_ptr().cast(),
                t.buf.ptr.cast(),
                size_of_val(host.as_slice()),
                wwr_memcpy_kind::WWR_MEMCPY_DEVICE_TO_HOST,
                self.stream,
            )
        })?;
        self.sync()?;
        Ok(host)
    }

    /// A device copy of `t`.
    pub fn copy(&self, t: &Tensor<'_>) -> Result<Tensor<'_>> {
        let out = self.empty(&t.dims)?;
        // SAFETY: both hold `len` doubles on this device.
        rt("wwr_memcpy_async", unsafe {
            wwr_sys::wwr_memcpy_async(
                out.buf.ptr.cast(),
                t.buf.ptr.cast(),
                t.buf.len * size_of::<f64>(),
                wwr_memcpy_kind::WWR_MEMCPY_DEVICE_TO_DEVICE,
                self.stream,
            )
        })?;
        Ok(out)
    }

    /// `out = alpha · permute(a) + beta · out`, spelled `"iajb->ijab"`:
    /// the left names `a`'s axes, the right `out`'s, the same letters.
    pub fn add_permuted(
        &self,
        alpha: f64,
        spec: &str,
        a: &Tensor<'_>,
        beta: f64,
        out: &mut Tensor<'_>,
    ) -> Result<()> {
        let (from, to) = spec
            .split_once("->")
            .ok_or_else(|| format!("{spec}: no ->"))?;
        let (from, to): (Vec<char>, Vec<char>) = (from.chars().collect(), to.chars().collect());
        check_axes(spec, &from, &a.dims)?;
        check_axes(spec, &to, &out.dims)?;
        let mut sorted = (from.clone(), to.clone());
        sorted.0.sort_unstable();
        sorted.1.sort_unstable();
        if sorted.0 != sorted.1 {
            return Err(format!("{spec}: not a permutation"));
        }
        for (k, c) in to.iter().enumerate() {
            let src = from.iter().position(|x| x == c).unwrap();
            if a.dims[src] != out.dims[k] {
                return Err(format!(
                    "{spec}: {c} is {} and {}",
                    a.dims[src], out.dims[k]
                ));
            }
        }
        self.permute_raw(alpha, &a.dims, &from, a.buf.ptr, beta, &to, out.buf.ptr)
    }

    /// `out(to) = alpha · in(from) + beta · out(to)` over raw buffers; the
    /// callers have checked that `from` and `to` are one permutation of
    /// the axes of `in_dims`.
    #[allow(clippy::too_many_arguments)]
    fn permute_raw(
        &self,
        alpha: f64,
        in_dims: &[usize],
        from: &[char],
        input: *const f64,
        beta: f64,
        to: &[char],
        out: *mut f64,
    ) -> Result<()> {
        let out_dims: Vec<usize> = to
            .iter()
            .map(|c| in_dims[from.iter().position(|x| x == c).unwrap()])
            .collect();
        self.strided(
            alpha,
            in_dims,
            from,
            input,
            (beta, to, out),
            &row_major(&out_dims),
        )
    }

    /// [`Self::permute_raw`] into a block of a larger tensor: `out_strides`
    /// are that tensor's strides along `to`'s axes, and `out` points at the
    /// block's first element.
    fn strided(
        &self,
        alpha: f64,
        in_dims: &[usize],
        from: &[char],
        input: *const f64,
        (beta, to, out): (f64, &[char], *mut f64),
        out_strides: &[usize],
    ) -> Result<()> {
        let rank = from.len();
        if rank > 4 {
            return Err(format!("rank {rank}: the permute takes at most 4"));
        }
        let in_strides = row_major(in_dims);
        let mut dims = [0u64; 4];
        let mut strides = [0u64; 4];
        let mut o_strides = [0u64; 4];
        for (k, c) in to.iter().enumerate() {
            let src = from.iter().position(|x| x == c).unwrap();
            dims[k] = in_dims[src] as u64;
            strides[k] = in_strides[src] as u64;
            o_strides[k] = out_strides[k] as u64;
        }
        // SAFETY: `input` holds prod(in_dims) doubles and `out` reaches
        // every element of the block at `out_strides` (the callers'
        // checks); the arrays are 4 long.
        launch("fb_ccsd_permute", unsafe {
            fb_ccsd_permute(
                self.stream,
                rank as i32,
                dims.as_ptr(),
                strides.as_ptr(),
                o_strides.as_ptr(),
                alpha,
                input,
                beta,
                out,
            )
        })
    }

    /// `out[at..] = alpha · permute(a) + beta · out[at..]`, spelled as
    /// [`Self::add_permuted`]: the block of `out` that starts at `at`, one
    /// offset an axis, and spans the permuted `a`.
    pub fn add_block(
        &self,
        alpha: f64,
        spec: &str,
        a: &Tensor<'_>,
        beta: f64,
        out: &mut Tensor<'_>,
        at: &[usize],
    ) -> Result<()> {
        let (from, to) = spec
            .split_once("->")
            .ok_or_else(|| format!("{spec}: no ->"))?;
        let (from, to): (Vec<char>, Vec<char>) = (from.chars().collect(), to.chars().collect());
        check_axes(spec, &from, &a.dims)?;
        check_axes(spec, &to, &out.dims)?;
        if at.len() != to.len() {
            return Err(format!(
                "{spec}: {} offsets for rank {}",
                at.len(),
                to.len()
            ));
        }
        let mut sorted = (from.clone(), to.clone());
        sorted.0.sort_unstable();
        sorted.1.sort_unstable();
        if sorted.0 != sorted.1 {
            return Err(format!("{spec}: not a permutation"));
        }
        for (k, c) in to.iter().enumerate() {
            let src = from.iter().position(|x| x == c).unwrap();
            if at[k] + a.dims[src] > out.dims[k] {
                return Err(format!(
                    "{spec}: {c} spans {}..{} of {}",
                    at[k],
                    at[k] + a.dims[src],
                    out.dims[k]
                ));
            }
        }
        let strides = row_major(&out.dims);
        let offset: usize = at.iter().zip(&strides).map(|(x, s)| x * s).sum();
        // SAFETY: the block lies inside `out` (checked above), so its
        // first element is in the buffer.
        let first = unsafe { out.buf.ptr.add(offset) };
        self.strided(
            alpha,
            &a.dims,
            &from,
            a.buf.ptr,
            (beta, &to, first),
            &strides,
        )
    }

    /// A copy of the block of `a` that starts at `at`, one offset an axis,
    /// and spans `dims`: the inverse of [`Self::add_block`].
    pub fn block<'g>(&'g self, a: &Tensor<'_>, at: &[usize], dims: &[usize]) -> Result<Tensor<'g>> {
        let rank = a.dims.len();
        if at.len() != rank || dims.len() != rank || rank > 4 {
            return Err(format!("a block of rank {rank} at {at:?} of {dims:?}"));
        }
        for k in 0..rank {
            if at[k] + dims[k] > a.dims[k] {
                return Err(format!(
                    "axis {k} spans {}..{} of {}",
                    at[k],
                    at[k] + dims[k],
                    a.dims[k]
                ));
            }
        }
        let out = self.empty(dims)?;
        let in_strides = row_major(&a.dims);
        let out_strides = row_major(dims);
        let offset: usize = at.iter().zip(&in_strides).map(|(x, s)| x * s).sum();
        let (mut d, mut s, mut o) = ([0u64; 4], [0u64; 4], [0u64; 4]);
        for k in 0..rank {
            d[k] = dims[k] as u64;
            s[k] = in_strides[k] as u64;
            o[k] = out_strides[k] as u64;
        }
        // SAFETY: the block lies inside `a` (checked above), so its first
        // element is in the buffer.
        let first = unsafe { a.buf.ptr.add(offset) };
        // SAFETY: `first` reaches every element of the block at `a`'s
        // strides and `out` holds prod(dims) doubles; the arrays are 4 long.
        launch("fb_ccsd_permute", unsafe {
            fb_ccsd_permute(
                self.stream,
                rank as i32,
                d.as_ptr(),
                s.as_ptr(),
                o.as_ptr(),
                1.0,
                first,
                0.0,
                out.buf.ptr,
            )
        })?;
        Ok(out)
    }

    /// `out = alpha · Σ a·b + beta · out`, a pairwise contraction spelled
    /// as numpy's einsum spells it, `"kcld,ilcd->ki"`. Each index is in
    /// exactly two of the three terms: in `a` and `out`, in `b` and `out`,
    /// or contracted over `a` and `b`. An empty output is a scalar.
    pub fn einsum(
        &self,
        alpha: f64,
        spec: &str,
        a: &Tensor<'_>,
        b: &Tensor<'_>,
        beta: f64,
        out: &mut Tensor<'_>,
    ) -> Result<()> {
        let (ins, to) = spec
            .split_once("->")
            .ok_or_else(|| format!("{spec}: no ->"))?;
        let (sa, sb) = ins
            .split_once(',')
            .ok_or_else(|| format!("{spec}: two operands"))?;
        let (sa, sb, so): (Vec<char>, Vec<char>, Vec<char>) = (
            sa.chars().collect(),
            sb.chars().collect(),
            to.chars().collect(),
        );
        check_axes(spec, &sa, &a.dims)?;
        check_axes(spec, &sb, &b.dims)?;
        check_axes(spec, &so, &out.dims)?;
        let mut size: HashMap<char, usize> = HashMap::new();
        for (s, d) in [(&sa, &a.dims), (&sb, &b.dims), (&so, &out.dims)] {
            for (c, &n) in s.iter().zip(d.iter()) {
                if *size.entry(*c).or_insert(n) != n {
                    return Err(format!("{spec}: {c} has two extents"));
                }
            }
        }
        for c in size.keys() {
            let count = [&sa, &sb, &so].iter().filter(|s| s.contains(c)).count();
            if count != 2 {
                return Err(format!("{spec}: {c} is in {count} terms, not 2"));
            }
        }
        // a → [M, K], b → [K, N], the product → [M, N].
        let m_idx: Vec<char> = sa.iter().copied().filter(|c| so.contains(c)).collect();
        let k_idx: Vec<char> = sa.iter().copied().filter(|c| sb.contains(c)).collect();
        let n_idx: Vec<char> = sb.iter().copied().filter(|c| so.contains(c)).collect();
        let extent = |idx: &[char]| idx.iter().map(|c| size[c]).product::<usize>();
        let (m, k, n) = (extent(&m_idx), extent(&k_idx), extent(&n_idx));

        let a_order: Vec<char> = m_idx.iter().chain(&k_idx).copied().collect();
        let b_order: Vec<char> = k_idx.iter().chain(&n_idx).copied().collect();
        let c_order: Vec<char> = m_idx.iter().chain(&n_idx).copied().collect();
        let a_scratch;
        let a_ptr = if a_order == sa {
            a.buf.ptr.cast_const()
        } else {
            a_scratch = self.alloc(a.buf.len)?;
            self.permute_raw(1.0, &a.dims, &sa, a.buf.ptr, 0.0, &a_order, a_scratch.ptr)?;
            a_scratch.ptr.cast_const()
        };
        let b_scratch;
        let b_ptr = if b_order == sb {
            b.buf.ptr.cast_const()
        } else {
            b_scratch = self.alloc(b.buf.len)?;
            self.permute_raw(1.0, &b.dims, &sb, b.buf.ptr, 0.0, &b_order, b_scratch.ptr)?;
            b_scratch.ptr.cast_const()
        };
        // The product straight into `out` when its order is the product's.
        let direct = c_order == so;
        let c_scratch;
        let (c_ptr, g_alpha, g_beta) = if direct {
            (out.buf.ptr, alpha, beta)
        } else {
            c_scratch = self.alloc(m * n)?;
            (c_scratch.ptr, 1.0, 0.0)
        };
        if m * n > 0 {
            if k == 0 {
                return Err(format!("{spec}: an empty contraction"));
            }
            // Row-major C (m × n) = A (m × k) B (k × n) is column-major
            // Cᵀ (n × m) = Bᵀ (n × k) Aᵀ (k × m).
            // SAFETY: the handle is live; b_ptr holds k·n doubles (ld n),
            // a_ptr m·k (ld k) and c_ptr m·n (ld n); alpha and beta are
            // host scalars.
            blas("wwr_blas_dgemm", unsafe {
                wwr_sys::wwr_blas_dgemm(
                    self.handle,
                    wwr_blas_operation::WWR_BLAS_OP_N,
                    wwr_blas_operation::WWR_BLAS_OP_N,
                    i32_of(n, "n")?,
                    i32_of(m, "m")?,
                    i32_of(k, "k")?,
                    &g_alpha,
                    b_ptr,
                    i32_of(n.max(1), "ldb")?,
                    a_ptr,
                    i32_of(k.max(1), "lda")?,
                    &g_beta,
                    c_ptr,
                    i32_of(n.max(1), "ldc")?,
                )
            })?;
        }
        if !direct {
            let c_dims: Vec<usize> = c_order.iter().map(|c| size[c]).collect();
            self.permute_raw(alpha, &c_dims, &c_order, c_ptr, beta, &so, out.buf.ptr)?;
        }
        Ok(())
    }

    /// The Jacobi step's division of new amplitudes by their denominators.
    pub fn divide_by_denominators(
        &self,
        eps: &Tensor<'_>,
        t1: &mut Tensor<'_>,
        t2: &mut Tensor<'_>,
    ) -> Result<()> {
        let (o, v) = (t1.dims[0], t1.dims[1]);
        if eps.dims != [o + v] || t2.dims != [o, o, v, v] {
            return Err(format!(
                "ε {:?}, t1 {:?}, t2 {:?} do not agree",
                eps.dims, t1.dims, t2.dims
            ));
        }
        // SAFETY: shapes checked above; ε holds o + v doubles.
        launch("fb_ccsd_divide_t1", unsafe {
            fb_ccsd_divide_t1(self.stream, o as u64, v as u64, eps.buf.ptr, t1.buf.ptr)
        })?;
        // SAFETY: as above.
        launch("fb_ccsd_divide_t2", unsafe {
            fb_ccsd_divide_t2(self.stream, o as u64, v as u64, eps.buf.ptr, t2.buf.ptr)
        })
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: both are live and no buffer borrows them any more; a
        // teardown error has nowhere to go.
        unsafe { wwr_sys::wwr_stream_synchronize(self.stream) };
        // SAFETY: as above.
        unsafe { wwr_sys::wwr_blas_destroy(self.handle) };
        // SAFETY: as above.
        unsafe { wwr_sys::wwr_stream_destroy(self.stream) };
    }
}

/// Row-major strides of `dims`.
fn row_major(dims: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; dims.len()];
    for k in (0..dims.len().saturating_sub(1)).rev() {
        strides[k] = strides[k + 1] * dims[k + 1];
    }
    strides
}

fn check_axes(spec: &str, s: &[char], dims: &[usize]) -> Result<()> {
    if s.len() != dims.len() {
        return Err(format!(
            "{spec}: {} letters for a rank-{} tensor",
            s.len(),
            dims.len()
        ));
    }
    for (k, c) in s.iter().enumerate() {
        if s[k + 1..].contains(c) {
            return Err(format!("{spec}: {c} twice in one term"));
        }
    }
    Ok(())
}

/// Doubles on the device, freed in stream order on drop.
struct DevBuf<'g> {
    gpu: &'g Gpu,
    ptr: *mut f64,
    len: usize,
    _not_send: PhantomData<*mut f64>,
}

impl Drop for DevBuf<'_> {
    fn drop(&mut self) {
        // SAFETY: allocated on this stream, which outlives the buffer by
        // the borrow; the free is ordered after the work queued on it.
        unsafe { wwr_sys::wwr_free_async(self.ptr.cast(), self.gpu.stream) };
    }
}

/// A dense row-major tensor on the device.
pub struct Tensor<'g> {
    pub dims: Vec<usize>,
    buf: DevBuf<'g>,
}
