//! X = S^(-1/2), the symmetric orthogonalizer the loop reads
//! (`docs/programming_model.md`, "The MainBus and its steps"): an
//! eigensolve of S on gpu0's stream, then `V diag(w^(-1/2)) Vᵀ`, each
//! eigenvalue at or below [`EIGENVALUE_FLOOR`] dropped. The simple library
//! user: everything goes on the GPU's stream, in the order it is enqueued,
//! with no event. The eigenvectors, the scaled copy, syevd's work buffer
//! and its flag are the caller's step scratch, laid out by
//! [`Orthogonalizer::new`] and carved by [`Orthogonalizer::run`].

use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::{Layout, Lease, Span};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources};

use crate::{GPU0, OP_N, OP_T, RIGHT};

/// The eigenvalues of S at or below which a direction is dropped: the
/// C++ tree's `kOrthogonalizeEigenvalueFloor`.
pub const EIGENVALUE_FLOOR: f64 = 1e-10;

/// The orthogonalizer's tenants of gpu0's step scratch at `n` AOs: on the
/// device the eigenvectors, the eigenvalues, the scaled copy, syevd's work
/// and its flag; pinned, the flag's host end.
pub struct Orthogonalizer {
    n: usize,
    vectors: Span<f64>,
    values: Span<f64>,
    scaled: Span<f64>,
    work: Span<f64>,
    info: Span<i32>,
    flag: Span<i32>,
}

impl Orthogonalizer {
    /// The tenants at `n` AOs and syevd's work `lwork`
    /// (`fb_core_gpu::device::syevd_lwork` at the order `n`), appended to
    /// the caller's `device` and `pinned` layouts, which `mem_budget`
    /// declares and the body lays out again at the same arguments.
    #[must_use]
    pub fn new(device: &mut Layout, pinned: &mut Layout, (n, lwork): (usize, usize)) -> Self {
        Orthogonalizer {
            n,
            vectors: device.span(n * n),
            values: device.span(n),
            scaled: device.span(n * n),
            work: device.span(lwork),
            info: device.span(1),
            flag: pinned.span(1),
        }
    }

    /// X = S^(-1/2) of `s` into `x`, both `n × n` column-major on `gpu`,
    /// gpu0, its tenants carved from `scratch`: S copied, syevd, the
    /// eigenvalues' inverse square roots above the floor
    /// (`fb_recipes::inverse_sqrt`), `V diag(w^(-1/2))` and its product
    /// with Vᵀ; then the solver's flag read on the host after the last
    /// enqueue.
    ///
    /// # Errors
    /// `Unsupported` for an order past the solver's `i32`; `Numerical` for
    /// a nonzero flag; an enqueue's or the read's failure.
    pub fn run(
        self,
        gpu: &GpuResources,
        scratch: &Lease<'_>,
        s: &impl DeviceSlice<f64>,
        x: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let n = self.n;
        let ni = i32::try_from(n)
            .map_err(|_| Error::unsupported(format!("{n} AOs is past the solver's i32")))?;
        let mut vectors = scratch.device(GPU0, self.vectors);
        let mut values = scratch.device(GPU0, self.values);
        let mut scaled = scratch.device(GPU0, self.scaled);
        let mut work = scratch.device(GPU0, self.work);
        let mut info = scratch.device(GPU0, self.info);

        gpu.stream().copy_device(&mut vectors, s)?;
        gpu.syevd(n, &mut vectors, &mut values, &mut work, &mut info)?;
        fb_recipes::inverse_sqrt(gpu, &mut values, EIGENVALUE_FLOOR)?;
        // scaled = V diag(w^(-1/2)); X = scaled Vᵀ.
        gpu.dgmm(RIGHT, ni, ni, &vectors, ni, &values, &mut scaled, ni)?;
        gpu.gemm(
            OP_N, OP_T, ni, ni, ni, 1.0, &scaled, ni, &vectors, ni, 0.0, x, ni,
        )?;
        // The solver's flag, read on the host after the last enqueue.
        let read = gpu
            .stream()
            .download(scratch.pinned(GPU0, self.flag), &info)?;
        let flag = solver_flag!(read)?;
        if flag[0] != 0 {
            return Err(Error::numerical(format!("syevd of S: info = {}", flag[0])));
        }
        Ok(())
    }
}
