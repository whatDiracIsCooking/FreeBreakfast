//! `[scf] follow_instability`: after convergence, the lowest eigenpairs of
//! the closed shell's orbital Hessian at the converged orbitals, by the
//! [`Davidson`] over [`OrbitalHessian`]'s product (the stability check's
//! solve, inside the loop), and the follow's record (the crate doc's
//! "`[scf] follow_instability`"). The line search along the eigenvector is
//! the driver's, over GDM's rotation.
//!
//! [`Follower::lowest`] is the hook a second-order loop calls for the
//! Hessian's lowest pairs at its own orbitals: it reads ε from gpu0, forms
//! the gaps and the preconditioner, and runs the Davidson, its vectors in
//! the loop's scratch.

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::{DeviceBuf, DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{Density, JkSum, PassTimes};

use crate::GPU0;
use crate::davidson::{Davidson, Eigensolver};
use crate::orbital_hessian::{DENOMINATOR_FLOOR, OrbitalHessian};

/// The most follows a run makes: a constant, not a key. Each is a
/// Davidson, a line search and a converged loop; a solution still
/// unstable after three is left, and the log says so.
pub const MAX_FOLLOWS: usize = 3;

/// `[scf] follow_instability`'s Davidson: `[stability]`'s `roots`,
/// `tolerance` and `max_iterations` (its defaults with no table), the
/// roots at most the rotations, and the Hessian product's pass width, the
/// most left factors the ERI buffer holds at one aux row.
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

/// The follow's tenants of the loop's layout: on gpu0 the Davidson's,
/// the gaps and the preconditioner, the product's left factors, `G C_o`
/// blocks and sums at the pass's width, and the Ritz vectors; pinned, ε,
/// the gaps', the eigenvalues', the residuals' and the pass's J/K weights'
/// host ends.
pub(crate) struct FollowSpans {
    dims: (usize, usize),
    follow: Follow,
    davidson: Davidson,
    constants: Span<f64>,
    left: Span<f64>,
    half: Span<f64>,
    sums: Vec<Span<f64>>,
    vectors: Span<f64>,
    h_epsilon: Span<f64>,
    h_constants: Span<f64>,
    h_values: Span<f64>,
    h_residuals: Span<f64>,
    h_weights: Span<f64>,
}

/// The Davidson's subspace at `roots` pairs of an operator of order `vo`:
/// eight vectors a root, at most the operator's order, as the stability
/// check's.
fn subspace(vo: usize, roots: usize) -> usize {
    (8 * roots).min(vo)
}

impl FollowSpans {
    /// The follow's spans at `n` AOs and `o` occupied orbitals, after the
    /// loop's in `dev` and `pin`.
    ///
    /// # Errors
    /// `Unsupported` for no virtual or no occupied orbital, and for a
    /// subspace or a pass's left factors past the BLAS's i32.
    pub(crate) fn new(
        dev: &mut Layout,
        pin: &mut Layout,
        (n, o): (usize, usize),
        follow: Follow,
    ) -> Result<Self> {
        let v = n.saturating_sub(o);
        if o == 0 || v == 0 {
            return Err(Error::unsupported(format!(
                "scf: [scf] follow_instability rotates occupied into virtual orbitals, and {o} \
                 of {n} are occupied"
            )));
        }
        let vo = v * o;
        let (k, w) = (follow.roots.min(vo), follow.width);
        let s = subspace(vo, k);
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
            davidson: Davidson::new(dev, pin, vo, k, s),
            constants: dev.span(2 * vo),
            left: dev.span(n * o * w),
            half: dev.span(n * o * w),
            sums: (0..w).map(|_| dev.span(n * n)).collect(),
            vectors: dev.span(vo * k),
            h_epsilon: pin.span(n),
            h_constants: pin.span(2 * vo),
            h_values: pin.span(k),
            h_residuals: pin.span(k),
            h_weights: pin.span(2 * w * w),
        })
    }

    /// The tenants, carved from `scratch` once a run.
    pub(crate) fn carve<'a>(self, scratch: &'a Lease<'_>) -> Follower<'a> {
        let dev = |span| scratch.device(GPU0, span);
        let pin = |span| scratch.pinned(GPU0, span);
        let mut h_weights = pin(self.h_weights);
        OrbitalHessian::weights(&mut h_weights, self.follow.width);
        Follower {
            dims: self.dims,
            follow: self.follow,
            solver: self.davidson.carve(scratch),
            constants: dev(self.constants),
            left: dev(self.left),
            half: dev(self.half),
            sums: self.sums.into_iter().map(dev).collect(),
            vectors: dev(self.vectors),
            h_epsilon: Some(pin(self.h_epsilon)),
            h_constants: Some(pin(self.h_constants)),
            h_values: pin(self.h_values),
            h_residuals: pin(self.h_residuals),
            h_weights,
        }
    }
}

/// [`Follower::lowest`]'s Davidson: the eigenvalues ascending, the
/// largest residual and the iterations, or its failure to converge.
pub(crate) type Lowest<'s> = Result<(&'s [f64], f64, usize)>;

/// The follow's tenants for one run ([`FollowSpans::carve`]).
pub(crate) struct Follower<'a> {
    dims: (usize, usize),
    pub(crate) follow: Follow,
    solver: Eigensolver<'a>,
    constants: DeviceScratch<'a, f64>,
    left: DeviceScratch<'a, f64>,
    half: DeviceScratch<'a, f64>,
    sums: Vec<DeviceScratch<'a, f64>>,
    /// The Ritz vectors, `n_vir n_occ` each: the lowest first.
    pub(crate) vectors: DeviceScratch<'a, f64>,
    /// The host ends of copies, home between them.
    h_epsilon: Option<PinnedScratch<'a, f64>>,
    h_constants: Option<PinnedScratch<'a, f64>>,
    h_values: PinnedScratch<'a, f64>,
    h_residuals: PinnedScratch<'a, f64>,
    h_weights: PinnedScratch<'a, f64>,
}

impl Follower<'_> {
    /// The lowest `[stability] roots` eigenvalues of the orbital Hessian M
    /// at the canonical orbitals `c` and their energies `epsilon` on gpu0,
    /// which the eigensolve that left them vouches for with `info`: ε and
    /// the flag read through `h_info`, one wait; the gaps `ε_a − ε_i` and
    /// the preconditioner `(ε_a − ε_i)⁻¹` (a pair at or under
    /// [`DENOMINATOR_FLOOR`] unscaled) formed on the host and uploaded, read
    /// alone; then the Davidson from the unit vectors of the smallest gaps,
    /// each product a J/K pass by `jk` of at most the pass's width. The
    /// eigenvalues ascending, the largest residual and the iterations, the
    /// eigenvectors in [`Follower::vectors`], or the Davidson's failure to
    /// converge as a value, its `MaxIterationsExceeded` at the cap or its
    /// `Numerical` when it stagnates, each naming `[scf]
    /// follow_instability`: the caller's converged solution stands, its
    /// stability unchecked. And `h_info`, handed back.
    ///
    /// # Errors
    /// An enqueue's, a read's or `jk`'s failure; `Numerical` for a failed
    /// eigensolve.
    ///
    /// # Panics
    /// If an earlier call's read failed, which took a host end with it.
    pub(crate) fn lowest<'p, F>(
        &mut self,
        held: &mut Held<'_>,
        jk: &mut F,
        (c, epsilon, info): (&DeviceBuf<f64>, &DeviceBuf<f64>, &DeviceScratch<'_, i32>),
        h_info: PinnedScratch<'p, i32>,
    ) -> Result<(Lowest<'_>, PinnedScratch<'p, i32>)>
    where
        F: FnMut(
            &mut Held<'_>,
            (&[Density<'_>], bool),
            &mut [JkSum<'_, '_>],
            Option<&mut PassTimes>,
        ) -> fb_core::error_handling::Status,
    {
        let (n, o) = self.dims;
        let (v, no) = (n - o, n * o);
        let (vo, k, w) = (v * o, self.follow.roots, self.follow.width);
        let h_epsilon = self
            .h_epsilon
            .take()
            .expect("ε's host end is home: no earlier read failed");
        let mut h_constants = self
            .h_constants
            .take()
            .expect("the gaps' host end is home: no earlier read failed");
        let on = held.gpu(GPU0).stream();
        let read = on
            .download(h_epsilon, epsilon)?
            .join(on.download(h_info, info)?)?;
        let (h_epsilon, h_info) = turn_read!(read)?;
        if h_info[0] != 0 {
            return Err(Error::numerical(format!(
                "scf: the converged F's syevd before [scf] follow_instability: info = {}",
                h_info[0]
            )));
        }
        // The gaps and their floored inverse at `a + n_vir i`, and the
        // start, the unit vectors of the k smallest gaps.
        let start = {
            let (gaps, inverse) = h_constants.split_at_mut(vo);
            for i in 0..o {
                for a in 0..v {
                    let d = h_epsilon[o + a] - h_epsilon[i];
                    gaps[a + v * i] = d;
                    inverse[a + v * i] = if d > DENOMINATOR_FLOOR { 1.0 / d } else { 1.0 };
                }
            }
            davidson_start(gaps, k)
        };
        self.h_epsilon = Some(h_epsilon);
        // Read alone, at a stream the read above left idle: the gaps'
        // host end comes home for the next follow.
        let up = held
            .gpu(GPU0)
            .stream()
            .upload(&mut self.constants, h_constants)?;
        self.h_constants = Some(turn_read!(up)?);
        let gap = part(&self.constants, 0, vo);
        let prec = part(&self.constants, vo, vo);
        let c_o = part(c, 0, no);
        let c_v = part(c, no, n * v);
        let hessian = OrbitalHessian::new((n, o), (c_o, c_v), gap, &self.h_weights);
        let (left, half, sums) = (&mut self.left, &mut self.half, &mut self.sums[..]);
        let solved = self.solver.solve(
            held,
            "[scf] follow_instability",
            &prec,
            &start,
            (self.follow.tolerance, self.follow.max_iterations),
            (&mut self.h_values[..k], &mut self.h_residuals[..k]),
            &mut self.vectors,
            |held, input, output| {
                let m = input.len() / vo;
                for c0 in (0..m).step_by(w) {
                    let mc = w.min(m - c0);
                    hessian.apply(
                        held,
                        jk,
                        (&mut *left, &mut *half, &mut *sums),
                        (&part(input, c0 * vo, mc * vo), mc),
                        &mut part_mut(output, c0 * vo, mc * vo),
                    )?;
                }
                Ok(())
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
                return Ok((Err(e), h_info));
            }
            Err(e) => return Err(e),
        };
        let largest = self.h_residuals[..k].iter().fold(0.0_f64, |m, r| m.max(*r));
        Ok((Ok((&self.h_values[..k], largest, iterations)), h_info))
    }
}

/// The indices of the `k` smallest of `values`, ascending in value, the
/// earlier index first among equals: the Davidson's start over the
/// orbital Hessian, the unit vectors of the `k` smallest gaps
/// `ε_a − ε_i`, the stability check's and the follow's.
///
/// ```
/// let gaps = [3.0, 1.0, 2.0, 1.0, 5.0, 0.5];
/// assert_eq!(fb_scf::davidson_start(&gaps, 3), [5, 1, 3]);
/// ```
#[must_use]
pub fn davidson_start(values: &[f64], k: usize) -> Vec<usize> {
    #[allow(clippy::disallowed_methods, reason = "the start's indices, k of them")]
    let mut best: Vec<usize> = Vec::with_capacity(k + 1);
    for (i, &value) in values.iter().enumerate() {
        let at = best.partition_point(|&j| values[j] <= value);
        if at < k {
            best.insert(at, i);
            best.truncate(k);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The start is the k smallest values' indices, ascending, the earlier
    /// first among equals, and all of them when k is the length.
    #[test]
    fn the_start_is_the_smallest_gaps() {
        let values = [3.0, 1.0, 2.0, 1.0, 5.0, 0.5];
        assert_eq!(davidson_start(&values, 3), [5, 1, 3]);
        assert_eq!(davidson_start(&values, 6), [5, 1, 3, 2, 0, 4]);
        assert_eq!(davidson_start(&values, 1), [5]);
    }
}
