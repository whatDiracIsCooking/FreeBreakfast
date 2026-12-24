//! X = S^(-1/2), the symmetric orthogonalizer the loop reads
//! (`docs/programming_model.md`, "The MainBus and its steps"):
//! `fb_recipes::symmetric`'s inverse root of S on gpu0's stream at
//! [`Cut::Floor`] of [`EIGENVALUE_FLOOR`], each eigenvalue at or below it
//! dropped. Its tenants are the caller's step scratch, laid out by
//! [`Orthogonalizer::new`] and carved by [`Orthogonalizer::run`].

use fb_core::error_handling::Status;
use fb_core_gpu::budget::{Layout, Lease};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources};
use fb_recipes::symmetric::{Cut, Symmetric};

/// The eigenvalues of S at or below which a direction is dropped: the
/// C++ tree's `kOrthogonalizeEigenvalueFloor`.
pub const EIGENVALUE_FLOOR: f64 = 1e-10;

/// The orthogonalizer's tenants of gpu0's step scratch at `n` AOs,
/// [`Symmetric`]'s at [`Cut::Floor`].
pub struct Orthogonalizer(Symmetric);

impl Orthogonalizer {
    /// The tenants at `n` AOs and syevd's work `lwork`
    /// (`fb_core_gpu::device::syevd_lwork` at the order `n`), appended to
    /// the caller's `device` and `pinned` layouts, which `mem_budget`
    /// declares and the body lays out again at the same arguments.
    #[must_use]
    pub fn new(device: &mut Layout, pinned: &mut Layout, (n, lwork): (usize, usize)) -> Self {
        Orthogonalizer(Symmetric::new(
            device,
            pinned,
            (n, lwork),
            Cut::Floor(EIGENVALUE_FLOOR),
        ))
    }

    /// X = S^(-1/2) of `s` into `x`, both `n × n` column-major on `gpu`,
    /// gpu0, its tenants carved from `scratch`.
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
        self.0.carve(scratch).inverse_root(gpu, s, x).map(drop)
    }
}
