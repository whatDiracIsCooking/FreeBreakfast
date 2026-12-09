//! `[scf] follow_instability`: after convergence, the lowest eigenpairs of
//! the closed shell's orbital Hessian at the converged orbitals, by the
//! [`Davidson`] over `fb_scf::OrbitalHessian`'s product (the stability
//! check's solve, inside the loop), and the follow's record (`fb-scf`'s
//! crate doc's "`[scf] follow_instability`"). The line search along the
//! eigenvector is `fb-scf`'s driver's, over GDM's rotation.
//!
//! [`Follower::lowest`] is the hook a second-order loop calls for the
//! Hessian's lowest pairs at its own orbitals: it is handed M as a
//! [`LinearOperator`], its diagonal's floored inverse on gpu0 and the
//! start the loop chose from the diagonal on the host (RHF's
//! `fb_scf::gaps`, then [`davidson_start`]), and runs the
//! Davidson, its vectors in the loop's scratch.

use contracts::debug_requires;
use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core::{eq, le, lt};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part};
use fb_core_gpu::flow::Held;
use fb_recipes::LinearOperator;
use fb_recipes::davidson::{Davidson, Eigensolver, Start};

use crate::GPU0;

/// The most follows a run makes: a constant, not a key. Each is a
/// Davidson, a line search and a converged loop; a solution still
/// unstable after three is left, and the log says so.
pub const MAX_FOLLOWS: usize = 3;

/// `[scf] follow_instability`'s Davidson: the roots (the step asks for
/// one, the lowest, whose eigenvector it follows), at most the rotations,
/// `[scf.stability]`'s `tolerance` and `max_iterations` (its defaults with no
/// table), and the Hessian product's pass width, the most left factors the
/// ERI buffer holds at one aux row.
#[derive(Clone, Copy, Debug)]
pub struct Follow {
    /// The lowest eigenpairs the Davidson finds.
    pub roots: usize,
    /// The Davidson's residual tolerance, and the bar: a lowest eigenvalue
    /// below `−tolerance` is followed.
    pub tolerance: f64,
    /// The most Davidson iterations.
    pub max_iterations: usize,
    /// The densities of one J/K pass of the product, at least 1.
    pub width: usize,
}

/// The follow's tenants of the loop's layout: on gpu0 the Davidson's and
/// the Ritz vectors; pinned, the eigenvalues' and the residuals' host
/// ends; and the block's column indices. M's product and its diagonal are
/// the loop's.
pub struct FollowSpans {
    dims: (usize, usize),
    follow: Follow,
    davidson: Davidson,
    columns: Vec<usize>,
    vectors: Span<f64>,
    h_values: Span<f64>,
    h_residuals: Span<f64>,
}

/// The Davidson's subspace at `roots` pairs of an operator of order `vo`:
/// eight vectors a root and at least 24, at most the operator's order (the
/// stability check's and the follow's). At one root from three unit
/// vectors, gly10's lowest converged in 71 iterations at 24 against 93 at
/// 8, of the default 100 (#2502).
fn subspace(vo: usize, roots: usize) -> usize {
    (8 * roots).max(24).min(vo)
}

impl FollowSpans {
    /// The follow's spans at `n` AOs and `o` occupied orbitals, after the
    /// loop's in `dev` and `pin`.
    ///
    /// # Errors
    /// `Unsupported` for a subspace or a pass's left factors past the
    /// BLAS's i32; `lwork`'s failure, asked for the Davidson's syevd at a
    /// subspace above 64.
    #[debug_requires(
        lt!(0, o) && lt!(o, n),
        "an occupied and a virtual orbital, as GDM's spans refused"
    )]
    pub fn new(
        dev: &mut Layout,
        pin: &mut Layout,
        (n, o): (usize, usize),
        follow: Follow,
        lwork: impl FnOnce(usize) -> Result<usize>,
    ) -> Result<Self> {
        let v = n - o;
        let vo = v * o;
        let (k, w) = (follow.roots.min(vo), follow.width);
        let (block, s) = (davidson_block(vo, k), subspace(vo, k));
        let fits = |e: Option<usize>| e.is_some_and(|e| i32::try_from(e).is_ok());
        if !(fits(vo.checked_mul(s)) && fits(w.checked_mul(n * o))) {
            return Err(Error::unsupported(format!(
                "scf: [scf] follow_instability: {vo} rotations of {n} AOs past a 32-bit BLAS \
                 extent"
            )));
        }
        let follow = Follow { roots: k, ..follow };
        Ok(FollowSpans {
            dims: (n, o),
            follow,
            davidson: Davidson::new(dev, pin, vo, block, s, lwork)?,
            columns: (0..block).collect(),
            vectors: dev.span(vo * block),
            h_values: pin.span(k),
            h_residuals: pin.span(k),
        })
    }

    /// The tenants, carved from `scratch` once a run.
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Follower<'a> {
        let pin = |span| scratch.pinned(GPU0, span);
        Follower {
            dims: self.dims,
            follow: self.follow,
            solver: self.davidson.carve(scratch),
            columns: self.columns,
            vectors: scratch.device(GPU0, self.vectors),
            h_values: pin(self.h_values),
            h_residuals: pin(self.h_residuals),
        }
    }
}

/// [`Follower::lowest`]'s Davidson: the eigenvalues ascending, the
/// largest residual and the iterations, or its failure to converge.
pub type Lowest<'s> = Result<(&'s [f64], f64, usize)>;

/// The follow's tenants for one run ([`FollowSpans::carve`]).
pub struct Follower<'a> {
    dims: (usize, usize),
    /// The settings, the roots at most the rotations.
    pub follow: Follow,
    solver: Eigensolver<'a>,
    /// The block's column indices, `0..k`: a product's `columns`.
    columns: Vec<usize>,
    /// The Ritz vectors, `n_vir n_occ` each: the lowest first.
    pub vectors: DeviceScratch<'a, f64>,
    h_values: PinnedScratch<'a, f64>,
    h_residuals: PinnedScratch<'a, f64>,
}

impl Follower<'_> {
    /// The lowest [`Follow::roots`] eigenvalues of the orbital Hessian M,
    /// the caller's `op`, at the canonical orbitals the caller formed its
    /// diagonal at: the Davidson from `start`, [`davidson_start`]'s block
    /// over the gaps `ε_a − ε_i` and their floored inverse (RHF's
    /// `fb_scf::gaps`), preconditioned by that inverse on gpu0,
    /// `prec`, each product one of `op`'s over the columns asked, fp64.
    /// The eigenvalues ascending, the largest residual and the iterations,
    /// the eigenvectors in [`Follower::vectors`], or the Davidson's failure
    /// to converge as a value, its `MaxIterationsExceeded` at the cap or
    /// its `Numerical` when it stagnates, each naming `[scf]
    /// follow_instability`: the caller's converged solution stands, its
    /// stability unchecked.
    ///
    /// # Errors
    /// An enqueue's, a read's or `op`'s failure.
    #[debug_requires(
        le!(self.follow.roots, start.0.len() + usize::from(start.1.is_some()))
            && le!(start.0.len() + usize::from(start.1.is_some()), self.columns.len())
            && eq!(prec.len(), (self.dims.0 - self.dims.1) * self.dims.1),
        "the start holds the roots within the block, and prec every pair"
    )]
    pub fn lowest(
        &mut self,
        held: &mut Held<'_>,
        op: &mut impl LinearOperator,
        start: (&[usize], Option<f64>),
        prec: &Part<'_, f64>,
    ) -> Result<Lowest<'_>> {
        let (n, o) = self.dims;
        let vo = (n - o) * o;
        let k = self.follow.roots;
        let columns = &self.columns;
        let solved = self.solver.solve(
            held,
            "[scf] follow_instability",
            prec,
            Start::Units(start.0, start.1),
            (
                self.follow.tolerance,
                self.follow.max_iterations,
                f64::NEG_INFINITY,
            ),
            (&mut self.h_values[..k], &mut self.h_residuals[..k]),
            &mut self.vectors,
            |held, input, output| {
                op.apply(held, &columns[..input.len() / vo], input, output, false)
            },
        );
        let iterations = match solved {
            Ok(iterations) => iterations,
            Err(e)
                if matches!(
                    e.kind,
                    ErrorKind::MaxIterationsExceeded | ErrorKind::Numerical
                ) =>
            {
                return Ok(Err(e));
            }
            Err(e) => return Err(e),
        };
        let largest = self.h_residuals[..k].iter().fold(0.0_f64, |m, r| m.max(*r));
        Ok(Ok((&self.h_values[..k], largest, iterations)))
    }
}

/// The unit vectors the Davidson's start block holds at least: three, the
/// smallest gaps', beside the all-pairs vector ([`davidson_start`]).
const START_UNITS: usize = 3;

/// The Davidson's block over the orbital Hessian at `roots` reported pairs
/// of an operator of order `vo`: [`davidson_start`]'s unit vectors, the
/// roots and at least three, at most `vo`, and its all-pairs vector when
/// they leave a pair out. The stability check's and the follow's layout.
///
/// ```
/// assert_eq!(fb_orbital_opt::follow::davidson_block(95, 1), 4);
/// assert_eq!(fb_orbital_opt::follow::davidson_block(95, 5), 6);
/// assert_eq!(fb_orbital_opt::follow::davidson_block(2, 1), 2);
/// ```
#[must_use]
pub fn davidson_block(vo: usize, roots: usize) -> usize {
    let units = roots.max(START_UNITS).min(vo);
    units + usize::from(units < vo)
}

/// The Davidson's start over the orbital Hessian at `roots` reported
/// pairs: the indices of the smallest `gaps` `ε_a − ε_i`, the roots and at
/// least three, ascending in value, the earlier index first among equals;
/// and, when they leave a pair out, the scale that makes the all-pairs
/// vector, `inverse` (the preconditioner `(ε_a − ε_i)⁻¹`) off those
/// indices, unit norm. That vector is nonzero on every pair, so it
/// overlaps every symmetry block of the Hessian: the unit vectors of the
/// smallest gaps can all lie in blocks without the lowest eigenvector,
/// and a Davidson from them alone never finds it (F2 at 3.0 Å, #2502).
///
/// ```
/// let gaps = [3.0, 1.0, 2.0, 1.0, 5.0, 0.5];
/// let inverse = gaps.map(|g| 1.0 / g);
/// let (units, scale) = fb_orbital_opt::follow::davidson_start(&gaps, &inverse, 1);
/// assert_eq!(units, [5, 1, 3]);
/// let rest: f64 = [0, 2, 4].iter().map(|&i| inverse[i] * inverse[i]).sum();
/// assert_eq!(scale, Some(1.0 / rest.sqrt()));
/// ```
#[must_use]
pub fn davidson_start(gaps: &[f64], inverse: &[f64], roots: usize) -> (Vec<usize>, Option<f64>) {
    let k = roots.max(START_UNITS);
    #[allow(clippy::disallowed_methods, reason = "the start's indices, k of them")]
    let mut best: Vec<usize> = Vec::with_capacity(k + 1);
    for (i, &value) in gaps.iter().enumerate() {
        let at = best.partition_point(|&j| gaps[j] <= value);
        if at < k {
            best.insert(at, i);
            best.truncate(k);
        }
    }
    let rest: f64 = (inverse.iter().enumerate())
        .filter(|(i, _)| !best.contains(i))
        .map(|(_, d)| d * d)
        .sum();
    let scale = (best.len() < gaps.len() && rest > 0.0).then(|| 1.0 / rest.sqrt());
    (best, scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The start is the smallest values' indices, ascending, the earlier
    /// first among equals, at least three and all of them when the roots
    /// are the length, which leaves no all-pairs vector.
    #[test]
    fn the_start_is_the_smallest_gaps() {
        let values = [3.0, 1.0, 2.0, 1.0, 5.0, 0.5];
        let ones = [1.0; 6];
        assert_eq!(
            davidson_start(&values, &ones, 1),
            (Vec::from([5, 1, 3]), Some(1.0 / 3.0_f64.sqrt()))
        );
        assert_eq!(
            davidson_start(&values, &ones, 6),
            (Vec::from([5, 1, 3, 2, 0, 4]), None)
        );
        assert_eq!(davidson_block(6, 6), 6);
    }
}
