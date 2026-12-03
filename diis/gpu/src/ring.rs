//! Pulay DIIS on a Fock matrix, the extrapolation of `fb_steps::ScfStep`'s
//! loop: the host's cursor over the ring of held pairs, and the device
//! half, the ring itself, a tenant of a step's scratch.
//!
//! One step, on the GPU's stream: F and its residual, scaled, into the
//! ring's column the cursor names; the Gram of the held residuals; the
//! bordered solve for the coefficients; and `F* = Σ c_i F_i`. Under two
//! pairs it is F itself. The solve's flag says whether the subspace was
//! singular; the host reads it and restarts the cursor at the residual's
//! scale.

#![forbid(unsafe_code)]

use contracts::debug_requires;
use fb_core::error_handling::Status;
use fb_core::{fits_i32, le};
use fb_core_gpu::budget::DeviceScratch;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, part, part_mut, wwr_blas_operation,
};

use crate::{FB_DIIS_SOLVE_MAX_DIM, diis_solve};

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;

/// The DIIS cursor: host state of one `run`. The history itself is a
/// [`DiisRing`] of the step's scratch and lives exactly as long as the
/// `run`.
pub struct Diis {
    cap: usize,
    size: usize,
    head: usize,
    scale: f64,
}

/// What the cursor decided for one turn's step.
#[derive(Clone, Copy)]
pub struct DiisTurn {
    /// The ring's column this turn's pair takes.
    slot: usize,
    /// The pairs held after it.
    held_pairs: usize,
    /// The ring's size.
    cap: usize,
    /// The residual's scale.
    scale: f64,
}

impl Diis {
    /// An empty ring of `cap` pairs at unit scale.
    #[debug_requires(
        le!(1, cap) && le!(cap, FB_DIIS_SOLVE_MAX_DIM as usize - 1),
        "the ring is under the solve's largest order"
    )]
    #[must_use]
    pub fn new(cap: usize) -> Self {
        Self {
            cap,
            size: 0,
            head: 0,
            scale: 1.0,
        }
    }

    /// The ring emptied, its residuals scaled by `scale` from the next pair.
    pub fn reset(&mut self, scale: f64) {
        (self.size, self.head, self.scale) = (0, 0, scale);
    }

    /// The column the next pair takes, and the pairs held after it.
    pub fn advance(&mut self) -> DiisTurn {
        let (slot, held_pairs) = if self.size < self.cap {
            self.size += 1;
            (self.size - 1, self.size)
        } else {
            let slot = self.head;
            self.head = (self.head + 1) % self.cap;
            (slot, self.cap)
        };
        DiisTurn {
            slot,
            held_pairs,
            cap: self.cap,
            scale: self.scale,
        }
    }
}

/// The ring on one GPU: `cap` Fock matrices and their scaled residuals,
/// the Gram of the residuals, the solve's coefficients and its singular
/// flag, each a tenant of the step's scratch.
pub struct DiisRing<'a> {
    /// The `cap` Fock matrices, `n²` each, column by column.
    pub iterates: DeviceScratch<'a, f64>,
    /// Their scaled residuals, the same shape.
    pub residuals: DeviceScratch<'a, f64>,
    /// The residuals' Gram, `cap × cap`.
    pub gram: DeviceScratch<'a, f64>,
    /// The solve's `cap` coefficients.
    pub coefficients: DeviceScratch<'a, f64>,
    /// The solve's singular flag, one.
    pub singular: DeviceScratch<'a, i32>,
}

impl DiisRing<'_> {
    /// The DIIS step at `n` AOs, on the GPU's stream: `f` and the scaled
    /// `error` into the ring's column, the Gram of the held residuals, the
    /// bordered solve, and `F* = Σ c_i F_i` into `f_star`.
    ///
    /// # Errors
    /// A copy's, a BLAS call's or the solve's failure.
    #[debug_requires(fits_i32!(n.checked_mul(n)), "n² is an i32")]
    pub fn extrapolate(
        &mut self,
        gpu: &mut GpuResources,
        n: usize,
        t: DiisTurn,
        f: &impl DeviceSlice<f64>,
        error: &impl DeviceSlice<f64>,
        f_star: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        // In range: the contract; a step's mem_budget refuses an n² past i32.
        let n2 = n * n;
        let n2i = n2 as i32;
        let DiisTurn {
            slot,
            held_pairs,
            cap,
            scale,
        } = t;
        gpu.stream()
            .copy_device(&mut part_mut(&mut self.iterates, slot * n2, n2), f)?;
        gpu.geam(
            OP_N,
            OP_N,
            n2i,
            1,
            scale,
            error,
            n2i,
            0.0,
            error,
            n2i,
            &mut part_mut(&mut self.residuals, slot * n2, n2),
            n2i,
        )?;
        if held_pairs >= 2 {
            // In range: held_pairs and cap are under the solve's 65.
            let (m, ld) = (held_pairs as i32, cap as i32);
            gpu.gemm(
                OP_T,
                OP_N,
                m,
                m,
                n2i,
                1.0,
                &part(&self.residuals, 0, n2 * held_pairs),
                n2i,
                &part(&self.residuals, 0, n2 * held_pairs),
                n2i,
                0.0,
                &mut self.gram,
                ld,
            )?;
            diis_solve(
                gpu,
                held_pairs,
                cap,
                slot,
                &self.gram,
                &mut self.coefficients,
                &mut self.singular,
            )?;
            gpu.gemv(
                OP_N,
                n2i,
                m,
                1.0,
                &part(&self.iterates, 0, n2 * held_pairs),
                n2i,
                &part(&self.coefficients, 0, held_pairs),
                0.0,
                f_star,
            )
        } else {
            gpu.stream().copy_device(f_star, f)?;
            gpu.stream().zero(&mut self.singular)
        }
    }
}
