//! One GPU: a stream, a BLAS handle and a dense-solver handle bound to it,
//! device buffers of doubles, and the handful of BLAS and solver calls the
//! eigensolver is built from. Everything goes through WarpWraps' C ABI
//! (`wwr-sys`), so nothing here names CUDA or HIP.
//!
//! A [`Gpu`] holds raw handles and is neither `Send` nor `Sync`: each device
//! is driven by the thread that made it. What crosses threads is a
//! [`DevicePtr`], a device address and the device it lives on, which a peer
//! copy on another device's thread may read.

use std::ffi::c_void;
use std::fmt;
use std::marker::PhantomData;
use std::ptr;

use wwr_sys::{
    wwr_blas_diag_type, wwr_blas_fill_mode, wwr_blas_handle, wwr_blas_operation,
    wwr_blas_pointer_mode, wwr_blas_side_mode, wwr_blas_status, wwr_memcpy_kind,
    wwr_solver_eig_mode, wwr_solver_fill_mode, wwr_solver_handle, wwr_solver_operation,
    wwr_solver_side_mode, wwr_solver_status, wwr_status, wwr_stream,
};

/// Why a call failed: the call's name and what it returned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn rt(call: &str, status: wwr_status) -> Result<()> {
    match status {
        wwr_status::WWR_STATUS_SUCCESS => Ok(()),
        other => Err(Error(format!("{call}: {other:?}"))),
    }
}

fn blas(call: &str, status: wwr_blas_status) -> Result<()> {
    match status {
        wwr_blas_status::WWR_BLAS_STATUS_SUCCESS => Ok(()),
        other => Err(Error(format!("{call}: {other:?}"))),
    }
}

fn solver(call: &str, status: wwr_solver_status) -> Result<()> {
    match status {
        wwr_solver_status::WWR_SOLVER_STATUS_SUCCESS => Ok(()),
        other => Err(Error(format!("{call}: {other:?}"))),
    }
}

fn dim(n: usize) -> Result<i32> {
    i32::try_from(n).map_err(|_| Error(format!("dimension {n} does not fit the 32-bit BLAS")))
}

/// The number of devices the runtime sees.
pub fn device_count() -> Result<usize> {
    let mut n = 0i32;
    // SAFETY: a valid out-pointer.
    rt("wwr_get_device_count", unsafe {
        wwr_sys::wwr_get_device_count(&mut n)
    })?;
    Ok(n as usize)
}

/// `op(A)` in a BLAS call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    N,
    T,
}

impl Op {
    fn blas(self) -> wwr_blas_operation {
        match self {
            Op::N => wwr_blas_operation::WWR_BLAS_OP_N,
            Op::T => wwr_blas_operation::WWR_BLAS_OP_T,
        }
    }
}

/// Which side of `B` a triangular solve works on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

/// A device address and the device that owns it: what one device's thread
/// hands another for a peer copy. It does not own the memory.
#[derive(Debug, Clone, Copy)]
pub struct DevicePtr {
    pub device: i32,
    ptr: *mut f64,
    len: usize,
}

// SAFETY: an address is only dereferenced by the device, through a peer copy
// the reading thread orders after the owner said the data is complete.
unsafe impl Send for DevicePtr {}
unsafe impl Sync for DevicePtr {}

/// A column-major `rows x cols` matrix inside a device buffer, with leading
/// dimension `ld`. A view is bounds-checked against its buffer when made and
/// does not borrow it: two views of one buffer may overlap, and keeping the
/// operands of one call disjoint is the caller's job.
#[derive(Debug, Clone, Copy)]
pub struct View {
    ptr: *mut f64,
    pub rows: usize,
    pub cols: usize,
    pub ld: usize,
}

impl View {
    /// Columns `first .. first + count` of this view.
    pub fn columns(self, first: usize, count: usize) -> View {
        assert!(first + count <= self.cols, "columns out of range");
        View {
            // SAFETY: inside the view, which is inside its buffer.
            ptr: unsafe { self.ptr.add(first * self.ld) },
            rows: self.rows,
            cols: count,
            ld: self.ld,
        }
    }

    /// The block of `rows x cols` starting at `(row, col)`.
    pub fn block(self, row: usize, col: usize, rows: usize, cols: usize) -> View {
        assert!(
            row + rows <= self.rows && col + cols <= self.cols,
            "block out of range"
        );
        View {
            // SAFETY: inside the view, which is inside its buffer.
            ptr: unsafe { self.ptr.add(col * self.ld + row) },
            rows,
            cols,
            ld: self.ld,
        }
    }
}

/// A stream on one device with its BLAS and solver handles. Dropping it
/// waits for the stream and frees all three.
pub struct Gpu {
    device: i32,
    stream: wwr_stream,
    blas: wwr_blas_handle,
    solver: wwr_solver_handle,
}

impl Gpu {
    /// A stream and handles on device `device`, which becomes the calling
    /// thread's current device.
    pub fn new(device: usize) -> Result<Self> {
        let device = dim(device)?;
        // SAFETY: plain runtime calls with valid out-pointers.
        unsafe {
            rt("wwr_set_device", wwr_sys::wwr_set_device(device))?;
            let mut stream = ptr::null_mut();
            rt("wwr_stream_create", wwr_sys::wwr_stream_create(&mut stream))?;
            let mut handle = ptr::null_mut();
            blas("wwr_blas_create", wwr_sys::wwr_blas_create(&mut handle))?;
            blas(
                "wwr_blas_set_stream",
                wwr_sys::wwr_blas_set_stream(handle, stream),
            )?;
            blas(
                "wwr_blas_set_pointer_mode",
                wwr_sys::wwr_blas_set_pointer_mode(
                    handle,
                    wwr_blas_pointer_mode::WWR_BLAS_POINTER_MODE_HOST,
                ),
            )?;
            let mut dn = ptr::null_mut();
            solver(
                "wwr_solver_dn_create",
                wwr_sys::wwr_solver_dn_create(&mut dn),
            )?;
            solver(
                "wwr_solver_dn_set_stream",
                wwr_sys::wwr_solver_dn_set_stream(dn, stream),
            )?;
            Ok(Gpu {
                device,
                stream,
                blas: handle,
                solver: dn,
            })
        }
    }

    pub fn device(&self) -> i32 {
        self.device
    }

    /// Block until everything queued on the stream has finished.
    pub fn sync(&self) -> Result<()> {
        // SAFETY: the stream is live.
        rt("wwr_stream_synchronize", unsafe {
            wwr_sys::wwr_stream_synchronize(self.stream)
        })
    }

    /// Free and total bytes on this device.
    pub fn memory(&self) -> Result<(usize, usize)> {
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: valid out-pointers; the device is this thread's current one.
        rt("wwr_mem_get_info", unsafe {
            wwr_sys::wwr_mem_get_info(&mut free, &mut total)
        })?;
        Ok((free, total))
    }

    /// `len` uninitialised doubles on this device.
    pub fn alloc(&self, len: usize) -> Result<Buffer<'_>> {
        let mut raw: *mut c_void = ptr::null_mut();
        if len != 0 {
            // SAFETY: a valid out-pointer and a live stream.
            rt("wwr_malloc_async", unsafe {
                wwr_sys::wwr_malloc_async(&mut raw, len * size_of::<f64>(), self.stream)
            })?;
        }
        Ok(Buffer {
            gpu: self,
            ptr: raw.cast(),
            len,
            _not_send: PhantomData,
        })
    }

    /// A device copy of `host`.
    pub fn upload(&self, host: &[f64]) -> Result<Buffer<'_>> {
        let buf = self.alloc(host.len())?;
        self.write(buf.view(0, host.len(), 1, host.len().max(1)), host)?;
        Ok(buf)
    }

    /// Copy `host` into `dst`, a view whose columns are contiguous
    /// (`ld == rows`, or one column), and wait.
    pub fn write(&self, dst: View, host: &[f64]) -> Result<()> {
        assert!(dst.ld == dst.rows || dst.cols <= 1, "write: strided view");
        assert_eq!(host.len(), dst.rows * dst.cols, "write: length");
        // SAFETY: both sides hold host.len() doubles.
        rt("wwr_memcpy_async", unsafe {
            wwr_sys::wwr_memcpy_async(
                dst.ptr.cast(),
                host.as_ptr().cast(),
                size_of_val(host),
                wwr_memcpy_kind::WWR_MEMCPY_HOST_TO_DEVICE,
                self.stream,
            )
        })?;
        self.sync()
    }

    /// Copy `src`, a view whose columns are contiguous, into `host`, and wait.
    pub fn read(&self, src: View, host: &mut [f64]) -> Result<()> {
        assert!(src.ld == src.rows || src.cols <= 1, "read: strided view");
        assert_eq!(host.len(), src.rows * src.cols, "read: length");
        // SAFETY: both sides hold host.len() doubles.
        rt("wwr_memcpy_async", unsafe {
            wwr_sys::wwr_memcpy_async(
                host.as_mut_ptr().cast(),
                src.ptr.cast(),
                size_of_val(host),
                wwr_memcpy_kind::WWR_MEMCPY_DEVICE_TO_HOST,
                self.stream,
            )
        })?;
        self.sync()
    }

    /// Copy `len` doubles from another device's `src` (from `offset`) into
    /// `dst`, a contiguous view on this device, and wait.
    pub fn pull(&self, dst: View, src: DevicePtr, offset: usize) -> Result<()> {
        assert!(dst.ld == dst.rows || dst.cols <= 1, "pull: strided view");
        let len = dst.rows * dst.cols;
        assert!(offset + len <= src.len, "pull: source range");
        // SAFETY: both ranges were bounds-checked against their buffers.
        rt("wwr_memcpy_peer_async", unsafe {
            wwr_sys::wwr_memcpy_peer_async(
                dst.ptr.cast(),
                self.device,
                src.ptr.add(offset).cast(),
                src.device,
                len * size_of::<f64>(),
                self.stream,
            )
        })?;
        self.sync()
    }

    /// Copy the single column `src` onto the single column `dst`.
    pub fn copy_column(&self, dst: View, src: View) -> Result<()> {
        assert!(
            dst.cols == 1 && src.cols == 1 && dst.rows == src.rows,
            "copy_column: shape"
        );
        // SAFETY: as geam.
        blas("wwr_blas_dcopy", unsafe {
            wwr_sys::wwr_blas_dcopy(self.blas, dim(src.rows)?, src.ptr, 1, dst.ptr, 1)
        })
    }

    /// The main diagonal of `a`, read to the host.
    pub fn diagonal(&self, a: View) -> Result<Vec<f64>> {
        let k = a.rows.min(a.cols);
        let dev = self.alloc(k)?;
        // SAFETY: the strided range ends at the view's last diagonal entry.
        blas("wwr_blas_dcopy", unsafe {
            wwr_sys::wwr_blas_dcopy(self.blas, dim(k)?, a.ptr, dim(a.ld + 1)?, dev.ptr, 1)
        })?;
        let mut host = vec![0.0f64; k];
        self.read(dev.view(0, k, 1, k), &mut host)?;
        Ok(host)
    }

    /// Copy `src` into `dst` on this device, column by column when either is
    /// strided.
    pub fn copy(&self, dst: View, src: View) -> Result<()> {
        assert!(dst.rows == src.rows && dst.cols == src.cols, "copy: shape");
        // B = 1 * A + 0 * B is a copy of any leading dimension.
        self.geam(1.0, Op::N, src, 0.0, Op::N, src, dst)
    }

    /// `C = alpha op(A) + beta op(B)`; `C` may be `A` or `B` only untransposed.
    #[allow(clippy::too_many_arguments)]
    pub fn geam(
        &self,
        alpha: f64,
        ta: Op,
        a: View,
        beta: f64,
        tb: Op,
        b: View,
        c: View,
    ) -> Result<()> {
        // SAFETY: views are bounds-checked; the handle and stream are live.
        blas("wwr_blas_dgeam", unsafe {
            wwr_sys::wwr_blas_dgeam(
                self.blas,
                ta.blas(),
                tb.blas(),
                dim(c.rows)?,
                dim(c.cols)?,
                &alpha,
                a.ptr,
                dim(a.ld)?,
                &beta,
                b.ptr,
                dim(b.ld)?,
                c.ptr,
                dim(c.ld)?,
            )
        })
    }

    /// `C = alpha op(A) op(B) + beta C`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(
        &self,
        alpha: f64,
        ta: Op,
        a: View,
        tb: Op,
        b: View,
        beta: f64,
        c: View,
    ) -> Result<()> {
        let k = if ta == Op::N { a.cols } else { a.rows };
        // SAFETY: as geam.
        blas("wwr_blas_dgemm", unsafe {
            wwr_sys::wwr_blas_dgemm(
                self.blas,
                ta.blas(),
                tb.blas(),
                dim(c.rows)?,
                dim(c.cols)?,
                dim(k)?,
                &alpha,
                a.ptr,
                dim(a.ld)?,
                b.ptr,
                dim(b.ld)?,
                &beta,
                c.ptr,
                dim(c.ld)?,
            )
        })
    }

    /// `y = alpha op(A) x + beta y`, `x` and `y` single columns.
    pub fn gemv(&self, alpha: f64, trans: Op, a: View, x: View, beta: f64, y: View) -> Result<()> {
        // SAFETY: as geam.
        blas("wwr_blas_dgemv", unsafe {
            wwr_sys::wwr_blas_dgemv(
                self.blas,
                trans.blas(),
                dim(a.rows)?,
                dim(a.cols)?,
                &alpha,
                a.ptr,
                dim(a.ld)?,
                x.ptr,
                1,
                &beta,
                y.ptr,
                1,
            )
        })
    }

    /// `y = alpha A x + beta y` over `A`'s lower triangle.
    pub fn symv_lower(&self, alpha: f64, a: View, x: View, beta: f64, y: View) -> Result<()> {
        // SAFETY: as geam.
        blas("wwr_blas_dsymv", unsafe {
            wwr_sys::wwr_blas_dsymv(
                self.blas,
                wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER,
                dim(a.rows)?,
                &alpha,
                a.ptr,
                dim(a.ld)?,
                x.ptr,
                1,
                &beta,
                y.ptr,
                1,
            )
        })
    }

    /// The lower triangle of `C = alpha A^T A + beta C` (`trans == T`) or of
    /// `alpha A A^T + beta C` (`trans == N`).
    pub fn syrk_lower(&self, alpha: f64, trans: Op, a: View, beta: f64, c: View) -> Result<()> {
        let k = if trans == Op::N { a.cols } else { a.rows };
        // SAFETY: as geam.
        blas("wwr_blas_dsyrk", unsafe {
            wwr_sys::wwr_blas_dsyrk(
                self.blas,
                wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER,
                trans.blas(),
                dim(c.rows)?,
                dim(k)?,
                &alpha,
                a.ptr,
                dim(a.ld)?,
                &beta,
                c.ptr,
                dim(c.ld)?,
            )
        })
    }

    /// The lower triangle of `C = alpha A^T B + beta C`, for a product known
    /// to be symmetric.
    pub fn syrkx_lower_t(&self, alpha: f64, a: View, b: View, beta: f64, c: View) -> Result<()> {
        // SAFETY: as geam.
        blas("wwr_blas_dsyrkx", unsafe {
            wwr_sys::wwr_blas_dsyrkx(
                self.blas,
                wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER,
                wwr_blas_operation::WWR_BLAS_OP_T,
                dim(c.rows)?,
                dim(a.rows)?,
                &alpha,
                a.ptr,
                dim(a.ld)?,
                b.ptr,
                dim(b.ld)?,
                &beta,
                c.ptr,
                dim(c.ld)?,
            )
        })
    }

    /// Add `alpha` to each entry of `a`'s main diagonal; `ones` holds at
    /// least that many ones.
    pub fn add_to_diagonal(&self, alpha: f64, a: View, ones: View) -> Result<()> {
        let k = a.rows.min(a.cols);
        assert!(ones.rows >= k, "add_to_diagonal: ones too short");
        // SAFETY: the strided range ends at the view's last diagonal entry.
        blas("wwr_blas_daxpy", unsafe {
            wwr_sys::wwr_blas_daxpy(
                self.blas,
                dim(k)?,
                &alpha,
                ones.ptr,
                1,
                a.ptr,
                dim(a.ld + 1)?,
            )
        })
    }

    /// The sum of `a`'s main diagonal, waited for.
    pub fn trace(&self, a: View, ones: View) -> Result<f64> {
        let k = a.rows.min(a.cols);
        assert!(ones.rows >= k, "trace: ones too short");
        let mut sum = 0.0;
        // SAFETY: as add_to_diagonal; host pointer mode, so the call blocks.
        blas("wwr_blas_ddot", unsafe {
            wwr_sys::wwr_blas_ddot(
                self.blas,
                dim(k)?,
                ones.ptr,
                1,
                a.ptr,
                dim(a.ld + 1)?,
                &mut sum,
            )
        })?;
        Ok(sum)
    }

    /// The Frobenius norm of `a`, a view whose columns are contiguous, waited
    /// for.
    pub fn norm(&self, a: View) -> Result<f64> {
        assert!(a.ld == a.rows || a.cols <= 1, "norm: strided view");
        let mut norm = 0.0;
        // SAFETY: as geam; host pointer mode, so the call blocks.
        blas("wwr_blas_dnrm2", unsafe {
            wwr_sys::wwr_blas_dnrm2(self.blas, dim(a.rows * a.cols)?, a.ptr, 1, &mut norm)
        })?;
        Ok(norm)
    }

    /// `B = op(L)^-1 B` (`Side::Left`) or `B = B op(L)^-1` (`Side::Right`),
    /// `L` lower triangular with a non-unit diagonal.
    pub fn trsm_lower(&self, side: Side, trans: Op, l: View, b: View) -> Result<()> {
        // SAFETY: as geam.
        blas("wwr_blas_dtrsm", unsafe {
            wwr_sys::wwr_blas_dtrsm(
                self.blas,
                match side {
                    Side::Left => wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT,
                    Side::Right => wwr_blas_side_mode::WWR_BLAS_SIDE_RIGHT,
                },
                wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER,
                trans.blas(),
                wwr_blas_diag_type::WWR_BLAS_DIAG_NON_UNIT,
                dim(b.rows)?,
                dim(b.cols)?,
                &1.0,
                l.ptr,
                dim(l.ld)?,
                b.ptr,
                dim(b.ld)?,
            )
        })
    }

    fn info(&self, call: &str, info: &Buffer<'_>) -> Result<()> {
        let mut host = [0.0f64];
        // The solver writes a 32-bit int into the first half of a double.
        self.read(info.view(0, 1, 1, 1), &mut host)?;
        let code = i32::from_ne_bytes(host[0].to_ne_bytes()[..4].try_into().unwrap());
        if code == 0 {
            Ok(())
        } else {
            Err(Error(format!("{call}: info = {code}")))
        }
    }

    /// The Cholesky factor of `A`'s lower triangle, in place.
    pub fn potrf_lower(&self, a: View) -> Result<()> {
        let uplo = wwr_solver_fill_mode::WWR_SOLVER_FILL_MODE_LOWER;
        let (n, ld) = (dim(a.rows)?, dim(a.ld)?);
        let mut lwork = 0i32;
        // SAFETY: as geam; work and info are device buffers of the sizes asked.
        unsafe {
            solver(
                "wwr_solver_dn_dpotrf_buffer_size",
                wwr_sys::wwr_solver_dn_dpotrf_buffer_size(
                    self.solver,
                    uplo,
                    n,
                    a.ptr,
                    ld,
                    &mut lwork,
                ),
            )?;
            let work = self.alloc(lwork as usize)?;
            let info = self.alloc(1)?;
            solver(
                "wwr_solver_dn_dpotrf",
                wwr_sys::wwr_solver_dn_dpotrf(
                    self.solver,
                    uplo,
                    n,
                    a.ptr,
                    ld,
                    work.ptr,
                    lwork,
                    info.ptr.cast(),
                ),
            )?;
            self.info("dpotrf", &info)
        }
    }

    /// The vendor's `dsyevd` with vectors over `A`'s lower triangle:
    /// eigenvectors overwrite `A`, eigenvalues go to `w` ascending.
    pub fn syevd_lower(&self, a: View, w: View) -> Result<()> {
        self.syevd_mode(a, w, wwr_solver_eig_mode::WWR_SOLVER_EIG_MODE_VECTOR)
    }

    /// The vendor's `dsyevd` without vectors: `w` alone, `A` destroyed.
    pub fn syevd_values_lower(&self, a: View, w: View) -> Result<()> {
        self.syevd_mode(a, w, wwr_solver_eig_mode::WWR_SOLVER_EIG_MODE_NOVECTOR)
    }

    /// Whether the vendor's `dsyevd` with vectors takes order `n`: its
    /// workspace length is a 32-bit `int`, and the query fails past it.
    pub fn syevd_takes(&self, n: usize) -> bool {
        let Ok(order) = dim(n) else { return false };
        let mut lwork = 0i32;
        // SAFETY: the query reads the sizes alone; the pointers are not
        // dereferenced.
        let status = unsafe {
            wwr_sys::wwr_solver_dn_dsyevd_buffer_size(
                self.solver,
                wwr_solver_eig_mode::WWR_SOLVER_EIG_MODE_VECTOR,
                wwr_solver_fill_mode::WWR_SOLVER_FILL_MODE_LOWER,
                order,
                ptr::null(),
                order.max(1),
                ptr::null(),
                &mut lwork,
            )
        };
        status == wwr_solver_status::WWR_SOLVER_STATUS_SUCCESS && lwork > 0
    }

    fn syevd_mode(&self, a: View, w: View, jobz: wwr_solver_eig_mode) -> Result<()> {
        let uplo = wwr_solver_fill_mode::WWR_SOLVER_FILL_MODE_LOWER;
        let (n, ld) = (dim(a.rows)?, dim(a.ld)?);
        assert!(w.rows * w.cols >= a.rows, "syevd: w too short");
        if n == 0 {
            return Ok(());
        }
        let mut lwork = 0i32;
        // SAFETY: as potrf_lower.
        unsafe {
            solver(
                "wwr_solver_dn_dsyevd_buffer_size",
                wwr_sys::wwr_solver_dn_dsyevd_buffer_size(
                    self.solver,
                    jobz,
                    uplo,
                    n,
                    a.ptr,
                    ld,
                    w.ptr,
                    &mut lwork,
                ),
            )?;
            let work = self.alloc(lwork as usize)?;
            let info = self.alloc(1)?;
            solver(
                "wwr_solver_dn_dsyevd",
                wwr_sys::wwr_solver_dn_dsyevd(
                    self.solver,
                    jobz,
                    uplo,
                    n,
                    a.ptr,
                    ld,
                    w.ptr,
                    work.ptr,
                    lwork,
                    info.ptr.cast(),
                ),
            )?;
            self.info("dsyevd", &info)
        }
    }

    /// The vendor's `dsytrd` over `A`'s lower triangle: `A = Q T Q^T`, the
    /// reflectors left in `A` and `tau`, `T`'s diagonals in `d` and `e`.
    pub fn sytrd_lower(&self, a: View, d: View, e: View, tau: View) -> Result<()> {
        let uplo = wwr_solver_fill_mode::WWR_SOLVER_FILL_MODE_LOWER;
        let (n, ld) = (dim(a.rows)?, dim(a.ld)?);
        let mut lwork = 0i32;
        // SAFETY: as potrf_lower.
        unsafe {
            solver(
                "wwr_solver_dn_dsytrd_buffer_size",
                wwr_sys::wwr_solver_dn_dsytrd_buffer_size(
                    self.solver,
                    uplo,
                    n,
                    a.ptr,
                    ld,
                    d.ptr,
                    e.ptr,
                    tau.ptr,
                    &mut lwork,
                ),
            )?;
            let work = self.alloc(lwork as usize)?;
            let info = self.alloc(1)?;
            solver(
                "wwr_solver_dn_dsytrd",
                wwr_sys::wwr_solver_dn_dsytrd(
                    self.solver,
                    uplo,
                    n,
                    a.ptr,
                    ld,
                    d.ptr,
                    e.ptr,
                    tau.ptr,
                    work.ptr,
                    lwork,
                    info.ptr.cast(),
                ),
            )?;
            self.info("dsytrd", &info)
        }
    }

    /// `C = Q C`, `Q` the orthogonal factor `sytrd_lower` left in `a` and
    /// `tau`.
    pub fn ormtr_left_lower(&self, a: View, tau: View, c: View) -> Result<()> {
        let side = wwr_solver_side_mode::WWR_SOLVER_SIDE_LEFT;
        let uplo = wwr_solver_fill_mode::WWR_SOLVER_FILL_MODE_LOWER;
        let trans = wwr_solver_operation::WWR_SOLVER_OP_N;
        let (m, n) = (dim(c.rows)?, dim(c.cols)?);
        let mut lwork = 0i32;
        // SAFETY: as potrf_lower.
        unsafe {
            solver(
                "wwr_solver_dn_dormtr_buffer_size",
                wwr_sys::wwr_solver_dn_dormtr_buffer_size(
                    self.solver,
                    side,
                    uplo,
                    trans,
                    m,
                    n,
                    a.ptr,
                    dim(a.ld)?,
                    tau.ptr,
                    c.ptr,
                    dim(c.ld)?,
                    &mut lwork,
                ),
            )?;
            let work = self.alloc(lwork as usize)?;
            let info = self.alloc(1)?;
            solver(
                "wwr_solver_dn_dormtr",
                wwr_sys::wwr_solver_dn_dormtr(
                    self.solver,
                    side,
                    uplo,
                    trans,
                    m,
                    n,
                    a.ptr,
                    dim(a.ld)?,
                    tau.ptr,
                    c.ptr,
                    dim(c.ld)?,
                    work.ptr,
                    lwork,
                    info.ptr.cast(),
                ),
            )?;
            self.info("dormtr", &info)
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: all three are live and no buffer still borrows them.
        // Errors on teardown have nowhere to go.
        unsafe {
            wwr_sys::wwr_stream_synchronize(self.stream);
            wwr_sys::wwr_solver_dn_destroy(self.solver);
            wwr_sys::wwr_blas_destroy(self.blas);
            wwr_sys::wwr_stream_destroy(self.stream);
        }
    }
}

/// `len` doubles on one device, freed in stream order when dropped.
pub struct Buffer<'g> {
    gpu: &'g Gpu,
    ptr: *mut f64,
    len: usize,
    _not_send: PhantomData<*mut f64>,
}

impl Buffer<'_> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// A `rows x cols` matrix with leading dimension `ld`, `offset` doubles
    /// into the buffer.
    pub fn view(&self, offset: usize, rows: usize, cols: usize, ld: usize) -> View {
        assert!(ld >= rows, "view: leading dimension");
        let end = if cols == 0 {
            offset
        } else {
            offset + (cols - 1) * ld + rows
        };
        assert!(end <= self.len, "view: out of the buffer");
        // SAFETY: inside the allocation (or a null pointer plus zero).
        let ptr = if self.len == 0 {
            self.ptr
        } else {
            unsafe { self.ptr.add(offset) }
        };
        View {
            ptr,
            rows,
            cols,
            ld,
        }
    }

    /// The whole buffer as an `n x n` matrix.
    pub fn square(&self, n: usize) -> View {
        self.view(0, n, n, n.max(1))
    }

    /// This buffer's address, for another device's peer copy.
    pub fn peer(&self) -> DevicePtr {
        DevicePtr {
            device: self.gpu.device,
            ptr: self.ptr,
            len: self.len,
        }
    }
}

impl Drop for Buffer<'_> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: allocated by wwr_malloc_async on this stream.
            unsafe { wwr_sys::wwr_free_async(self.ptr.cast(), self.gpu.stream) };
        }
    }
}
