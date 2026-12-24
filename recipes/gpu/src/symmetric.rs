//! The symmetric matrix functions over the guard's eigensolver, on gpu0's
//! stream: the inverse square root `M^(-1/2)` with the [`Cut`] an
//! argument, Löwdin's orthonormalization `B (Bᵀ S B)^(-1/2)`, and the
//! generalized eigenproblem `F C = S C ε` reduced by an `X` with
//! `Xᵀ S X = 1`. Each is one `syevd`, the [`inverse_sqrt`] map of its
//! eigenvalues and gemms, the solver's flag read on the host after the
//! last enqueue and returned as `Numerical`.
//!
//! [`Symmetric::new`] lays out the tenants of the caller's step scratch at
//! one order, which `mem_budget` declares and the body lays out again;
//! [`Symmetric::carve`] carves them from the body's lease into an
//! [`Eigensolver`], which serves any number of calls at that order.

#![forbid(unsafe_code)]

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, part, part_mut, wwr_blas_operation,
    wwr_blas_side_mode,
};

use crate::inverse_sqrt;

/// The GPU the functions run on.
const GPU0: usize = 0;

/// BLAS's untransposed operand.
const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;

/// BLAS's transposed operand.
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;

/// The diagonal scales columns.
const RIGHT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_RIGHT;

/// What [`Eigensolver::inverse_root`] does with an eigenvalue at or below
/// the floor it carries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cut {
    /// Weighted zero: `X = V diag(w^(-1/2)) Vᵀ`, symmetric and `n × n`,
    /// its direction contributing nothing.
    Floor(f64),
    /// Its column dropped: `X = V_r diag(w_r^(-1/2))`, `n × r` over the
    /// `r` eigenvalues above the floor, canonical orthogonalization, so
    /// `Xᵀ M X = 1_r` on a rank-deficient `M`.
    Drop(f64),
}

/// The tenants of gpu0's step scratch at order `n`: on the device the
/// eigenvectors, the eigenvalues, the scaled copy, syevd's work and its
/// flag; pinned, the flag's host end, and under [`Cut::Drop`] the
/// eigenvalues', which the column count is read from.
pub struct Symmetric {
    n: usize,
    cut: Cut,
    vectors: Span<f64>,
    values: Span<f64>,
    scaled: Span<f64>,
    work: Span<f64>,
    info: Span<i32>,
    flag: Span<i32>,
    kept: Option<Span<f64>>,
}

impl Symmetric {
    /// The tenants at order `n` and syevd's work `lwork`
    /// (`fb_core_gpu::device::syevd_lwork` at `n`), appended to the
    /// caller's `device` and `pinned` layouts.
    #[must_use]
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        (n, lwork): (usize, usize),
        cut: Cut,
    ) -> Self {
        Symmetric {
            n,
            cut,
            vectors: device.span(n * n),
            values: device.span(n),
            scaled: device.span(n * n),
            work: device.span(lwork),
            info: device.span(1),
            flag: pinned.span(1),
            kept: matches!(cut, Cut::Drop(_)).then(|| pinned.span(n)),
        }
    }

    /// The tenants carved from `scratch`, the body's lease of the layouts
    /// [`Symmetric::new`] appended to.
    #[must_use]
    pub fn carve<'l>(self, scratch: &'l Lease<'_>) -> Eigensolver<'l> {
        Eigensolver {
            n: self.n,
            cut: self.cut,
            vectors: scratch.device(GPU0, self.vectors),
            values: scratch.device(GPU0, self.values),
            scaled: scratch.device(GPU0, self.scaled),
            work: scratch.device(GPU0, self.work),
            info: scratch.device(GPU0, self.info),
            flag: Some(scratch.pinned(GPU0, self.flag)),
            kept: self.kept.map(|span| scratch.pinned(GPU0, span)),
        }
    }
}

/// [`Symmetric`]'s tenants, carved: the functions at its order.
pub struct Eigensolver<'l> {
    n: usize,
    cut: Cut,
    vectors: DeviceScratch<'l, f64>,
    values: DeviceScratch<'l, f64>,
    scaled: DeviceScratch<'l, f64>,
    work: DeviceScratch<'l, f64>,
    info: DeviceScratch<'l, i32>,
    flag: Option<PinnedScratch<'l, i32>>,
    kept: Option<PinnedScratch<'l, f64>>,
}

impl Eigensolver<'_> {
    /// `M^(-1/2)` of the `n × n` symmetric `m` into `x`, column-major with
    /// leading dimension `n`, by the [`Cut`]: `x`'s `n × n` under
    /// [`Cut::Floor`], its first `r` columns under [`Cut::Drop`]. Returns
    /// x's column count, `n` or `r`; under [`Cut::Drop`] the eigenvalues
    /// and the flag are read before the columns are formed, so `r` is
    /// known.
    ///
    /// # Errors
    /// `Unsupported` for an order past the solver's `i32`; `Numerical` for
    /// a nonzero flag; an enqueue's or a read's failure.
    pub fn inverse_root(
        &mut self,
        gpu: &GpuResources,
        m: &impl DeviceSlice<f64>,
        x: &mut impl DeviceSliceMut<f64>,
    ) -> Result<usize> {
        let n = self.n;
        let ni = order(n)?;
        gpu.stream().copy_device(&mut self.vectors, m)?;
        gpu.syevd(
            n,
            &mut self.vectors,
            &mut self.values,
            &mut self.work,
            &mut self.info,
        )?;
        match self.cut {
            Cut::Floor(floor) => {
                inverse_sqrt(gpu, &mut self.values, floor)?;
                // scaled = V diag(w^(-1/2)); X = scaled Vᵀ.
                gpu.dgmm(
                    RIGHT,
                    ni,
                    ni,
                    &self.vectors,
                    ni,
                    &self.values,
                    &mut self.scaled,
                    ni,
                )?;
                gpu.gemm(
                    OP_N,
                    OP_T,
                    ni,
                    ni,
                    ni,
                    1.0,
                    &self.scaled,
                    ni,
                    &self.vectors,
                    ni,
                    0.0,
                    x,
                    ni,
                )?;
                self.check_flag(gpu)?;
                Ok(n)
            }
            Cut::Drop(floor) => {
                let r = self.kept_count(gpu, floor)?;
                if r == 0 {
                    return Ok(0);
                }
                // In range: r ≤ n, which fits an i32.
                let ri = r as i32;
                // The eigenvalues ascend, so the kept ones are the tail.
                let tail = n - r;
                let mut values = part_mut(&mut self.values, tail, r);
                inverse_sqrt(gpu, &mut values, floor)?;
                let vectors = part(&self.vectors, n * tail, n * r);
                gpu.dgmm(RIGHT, ni, ri, &vectors, ni, &values, x, ni)?;
                Ok(r)
            }
        }
    }

    /// Löwdin's orthonormalization of the `n_ao × n` columns `b` against
    /// the metric `s`, `b ← b (bᵀ s b)^(-1/2)`, the root's eigenvalues by
    /// [`Cut::Floor`]'s rule at this solver's floor, `sb` the `n_ao × n`
    /// scratch it forms `s b` and `b V D` in.
    ///
    /// # Errors
    /// `Unsupported` for an order past the solver's `i32`; `Numerical` for
    /// a nonzero flag; an enqueue's or a read's failure.
    pub fn lowdin(
        &mut self,
        gpu: &GpuResources,
        (n_ao, s): (usize, &impl DeviceSlice<f64>),
        b: &mut impl DeviceSliceMut<f64>,
        sb: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let n = self.n;
        let (ni, ai) = (order(n)?, order(n_ao)?);
        let (Cut::Floor(floor) | Cut::Drop(floor)) = self.cut;
        // M = bᵀ (s b), into the eigenvectors' tenant.
        gpu.gemm(OP_N, OP_N, ai, ni, ai, 1.0, s, ai, &*b, ai, 0.0, sb, ai)?;
        gpu.gemm(
            OP_T,
            OP_N,
            ni,
            ni,
            ai,
            1.0,
            &*b,
            ai,
            &*sb,
            ai,
            0.0,
            &mut self.vectors,
            ni,
        )?;
        gpu.syevd(
            n,
            &mut self.vectors,
            &mut self.values,
            &mut self.work,
            &mut self.info,
        )?;
        inverse_sqrt(gpu, &mut self.values, floor)?;
        // b M^(-1/2) = (b V D) Vᵀ, D = diag(w^(-1/2)).
        gpu.dgmm(
            RIGHT,
            ni,
            ni,
            &self.vectors,
            ni,
            &self.values,
            &mut self.scaled,
            ni,
        )?;
        gpu.gemm(
            OP_N,
            OP_N,
            ai,
            ni,
            ni,
            1.0,
            &*b,
            ai,
            &self.scaled,
            ni,
            0.0,
            sb,
            ai,
        )?;
        gpu.gemm(
            OP_N,
            OP_T,
            ai,
            ni,
            ni,
            1.0,
            &*sb,
            ai,
            &self.vectors,
            ni,
            0.0,
            b,
            ai,
        )?;
        self.check_flag(gpu)
    }

    /// `F C = S C ε` of the `n × n` symmetric `f`, through `x`, the `n × r`
    /// `Xᵀ S X = 1` [`Eigensolver::inverse_root`] returned: `F' = Xᵀ F X`,
    /// its eigensolve, and `C = X C'` into `c` (`n × r`, leading dimension
    /// `n`), the `r` eigenvalues ascending into `epsilon`.
    ///
    /// # Errors
    /// `Unsupported` for an order past the solver's `i32`; `Numerical` for
    /// a nonzero flag; an enqueue's or a read's failure.
    pub fn generalized(
        &mut self,
        gpu: &GpuResources,
        (f, x, r): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>, usize),
        c: &mut impl DeviceSliceMut<f64>,
        epsilon: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (ni, ri) = (order(self.n)?, order(r)?);
        // T = F X into the scaled copy, F' = Xᵀ T into the eigenvectors.
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            ri,
            ni,
            1.0,
            f,
            ni,
            x,
            ni,
            0.0,
            &mut self.scaled,
            ni,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            ri,
            ri,
            ni,
            1.0,
            x,
            ni,
            &self.scaled,
            ni,
            0.0,
            &mut self.vectors,
            ri,
        )?;
        gpu.syevd(
            r,
            &mut self.vectors,
            epsilon,
            &mut self.work,
            &mut self.info,
        )?;
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            ri,
            ri,
            1.0,
            x,
            ni,
            &self.vectors,
            ri,
            0.0,
            c,
            ni,
        )?;
        self.check_flag(gpu)
    }

    /// The solver's flag, read on the host after the last enqueue.
    fn check_flag(&mut self, gpu: &GpuResources) -> Status {
        let Some(flag) = self.flag.take() else {
            return Err(Error::gpu(
                "the eigensolver's flag was lost to an earlier failed read",
            ));
        };
        let read = gpu.stream().download(flag, &self.info)?;
        #[allow(
            clippy::disallowed_methods,
            reason = "a recipe reading a solver's flag after its last enqueue (docs/gpu_layer.md, \"The runtime\")"
        )]
        let flag = self.flag.insert(read.sync()?);
        solved(self.n, flag[0])
    }

    /// The eigenvalues above `floor` and the flag, read on the host.
    fn kept_count(&mut self, gpu: &GpuResources, floor: f64) -> Result<usize> {
        let (Some(flag), Some(kept)) = (self.flag.take(), self.kept.take()) else {
            return Err(Error::gpu(
                "the eigensolver's host ends were lost to an earlier failed read",
            ));
        };
        let stream = gpu.stream();
        let read = stream
            .download(kept, &self.values)?
            .join(stream.download(flag, &self.info)?)?;
        #[allow(
            clippy::disallowed_methods,
            reason = "a recipe reading the spectrum its column count depends on (docs/gpu_layer.md, \"The runtime\")"
        )]
        let (kept, flag) = read.sync()?;
        let (kept, flag) = (self.kept.insert(kept), self.flag.insert(flag));
        solved(self.n, flag[0])?;
        Ok(kept.iter().filter(|&&w| w > floor).count())
    }
}

/// An order as the solver's `i32`.
fn order(n: usize) -> Result<i32> {
    i32::try_from(n).map_err(|_| Error::unsupported(format!("order {n} is past the solver's i32")))
}

/// The solver's flag `info` at order `n` as a status.
fn solved(n: usize, info: i32) -> Status {
    if info == 0 {
        Ok(())
    } else {
        Err(Error::numerical(format!(
            "syevd at order {n}: info = {info}"
        )))
    }
}
