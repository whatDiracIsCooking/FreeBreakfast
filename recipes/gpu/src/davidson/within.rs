//! The Davidson kept in a subspace of the caller's: [`Eigensolver::solve`]'s
//! iteration ([`Eigensolver::run`]) with each new direction put back.

#![forbid(unsafe_code)]

use contracts::requires;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part};
use fb_core_gpu::flow::Held;

use super::{Eigensolver, Preconditioner, Problem, Start};

/// A caller's subspace, as the function that puts an `n × m` block of
/// vectors back in it, in place on the guard's stream: a linear map, the
/// identity on it.
pub type Keep<'k> = dyn Fn(&GpuResources, &mut PartMut<'_, f64>) -> Status + 'k;

/// What [`Eigensolver::solve_within`] takes beside the operator.
pub struct Within<'s> {
    /// The step, which the errors name.
    pub step: &'s str,
    /// The diagonal d of the shifted preconditioner, `n` long.
    pub diagonal: &'s [f64],
    /// The least `|d − θ_j|` divided by.
    pub floor: f64,
    /// What puts vectors back in the subspace.
    pub keep: &'s Keep<'s>,
    /// The start's vectors on gpu0, `n` each side by side and in the
    /// subspace, orthonormalized as [`Start::Vectors`]'.
    pub start: Part<'s, f64>,
    /// The bar on each residual's norm.
    pub tolerance: f64,
    /// The most iterations.
    pub max_iterations: usize,
}

impl Eigensolver<'_> {
    /// [`Eigensolver::solve`] kept in a subspace the operator maps into
    /// itself and `keep` puts vectors back in: the lowest pairs with their
    /// vectors in it, from a start in it.
    ///
    /// Each iteration's corrections, by the shifted preconditioner
    /// `(d − θ_j)⁻¹` held off zero at the floor, go through `keep` before
    /// they are projected off V, and so do the residuals that take their
    /// place, so V leaves the subspace by its own rounding alone and none of
    /// it is carried from one iteration to the next. d is such that the
    /// preconditioner keeps the subspace too, or `keep` moves the
    /// corrections by more than rounding.
    ///
    /// # Errors
    /// [`Eigensolver::solve`]'s, and `keep`'s.
    ///
    /// # Panics
    /// If an earlier solve's read failed, which took a host end with it.
    #[requires(
        le!(1, values.len())
            && le!(self.n * values.len(), within.start.len())
            && le!(within.start.len(), self.n * self.k)
            && eq!(within.start.len() % self.n, 0)
            && eq!(values.len(), residuals.len())
            && le!(within.start.len(), vectors.len())
            && le!(self.n, within.diagonal.len()),
        "a pair and at most the start's vectors, whole ones and at most k, a residual a pair, \
         vectors and the diagonal hold them"
    )]
    #[debug_requires(self.shift.is_some(), "the layout has the shifted tenants")]
    #[debug_requires(self.hessenberg.is_none(), "the layout is Davidson::new's")]
    pub fn solve_within(
        &mut self,
        held: &mut Held<'_>,
        within: &Within<'_>,
        values: &mut [f64],
        residuals: &mut [f64],
        vectors: &mut impl DeviceSliceMut<f64>,
        op: impl FnMut(&mut Held<'_>, &Part<'_, f64>, &mut PartMut<'_, f64>) -> Status,
    ) -> Result<usize> {
        let problem = Problem {
            step: within.step,
            diagonal: Preconditioner::Shifted(within.diagonal, within.floor),
            start: &Start::Vectors(part(&within.start, 0, within.start.len())),
            tolerance: within.tolerance,
            max_iterations: within.max_iterations,
            below: f64::NEG_INFINITY,
            want: values.len(),
            keep: Some(within.keep),
        };
        self.run(held, &problem, values, residuals, vectors, op)
    }
}
