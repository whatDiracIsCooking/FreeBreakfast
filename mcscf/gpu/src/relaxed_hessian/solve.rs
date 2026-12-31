//! Solves a block's CI responses off the roots in one `pcg`, with its operator and its
//! preconditioner.

use fb_ci::sigma::{Layout as CiLayout, Sigma, SingletLayout};
use fb_ci::singlets::DeviceSinglets;
use fb_ci::solver::penalize;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::lower_index;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part, part_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_recipes::axpy;
use fb_recipes::pcg::{Deflation, Solver};

use super::{DENOMINATOR_FLOOR, GPU0, MAX_SWEEPS, Responding, ResponseCounts};
use crate::{OP_N, OP_T, as_i32, as_i64};

/// The most a put-back may move a right-hand side, of the solve's stop: it moves the solution by
/// that share of what the stop allows.
const MOVED: f64 = 0.1;

/// `H₀ − E_r` of the response: H₀'s sigma over its sets in the roots' layout, and the roots' energies.
#[derive(Clone, Copy)]
pub(super) struct Operator<'s> {
    pub(super) sigma: &'s Sigma<'s>,
    pub(super) alpha: &'s DeviceStringSet<'s>,
    pub(super) beta: &'s DeviceStringSet<'s>,
    pub(super) layout: CiLayout,
    /// Whether the solver's spin penalty is added to H₀.
    pub(super) penalized: bool,
    pub(super) energies: &'s [f64],
}

impl Operator<'_> {
    /// `Y_j = (H₀ − shift(j)) X_j` of the vectors `x` into `y`, with no penalty and no projection.
    ///
    /// With `singlets` it is the product over their pivots alone
    /// ([`Sigma::apply_singlets`]), whose image of any other vector is wrong: hand the tables only
    /// where `x` is known to hold singlets. With `None` it is [`Sigma::apply_shifted`], right on
    /// every vector, a block of strings at a time where `scratch` is the pivots'.
    ///
    /// # Errors
    /// The sigma's.
    pub(super) fn image(
        &self,
        gpu: &GpuResources,
        singlets: Option<&DeviceSinglets<'_>>,
        x: &impl DeviceSlice<f64>,
        y: &mut impl DeviceSliceMut<f64>,
        scratch: &mut DeviceScratch<'_, f64>,
        shift: impl Fn(usize) -> f64,
    ) -> Status {
        let Operator {
            sigma,
            alpha,
            beta,
            layout,
            ..
        } = *self;
        if let Some(singlets) = singlets {
            let of = SingletLayout::new(alpha, singlets);
            return sigma.apply_singlets(gpu, of, x, y, scratch, shift);
        }
        let l = sigma.dim(layout);
        for j in 0..x.len() / l {
            sigma.apply_shifted(
                gpu,
                alpha,
                beta,
                layout,
                &part(x, j * l, l),
                &mut part_mut(y, j * l, l),
                scratch,
                &[shift(j)],
            )?;
        }
        Ok(())
    }
}

/// The extents of a product over CI vectors.
#[derive(Clone, Copy)]
pub(super) struct Extents {
    /// A CI vector's length in the layout.
    pub(super) length: usize,
    pub(super) roots: usize,
    /// The vectors the product is over.
    pub(super) vectors: usize,
}

/// The roots a product is taken off, the singlets it is kept in, and the device scratch it takes.
pub(super) struct Projector<'t, 'a> {
    /// The roots, `L R`.
    pub(super) c: &'t DeviceScratch<'a, f64>,
    /// The roots' residuals off them, which the operator takes as zero.
    pub(super) drift: &'t DeviceScratch<'a, f64>,
    /// The roots' overlaps' place.
    pub(super) projection: &'t mut DeviceScratch<'a, f64>,
    pub(super) sigma_scratch: &'t mut DeviceScratch<'a, f64>,
    /// The tables a product runs over the pivots of and is put back by,
    /// where the layout has them and the roots and what it is of are
    /// singlets.
    pub(super) singlets: Option<&'t DeviceSinglets<'a>>,
}

/// One vector of a block's solve: column `column`'s root-`root` vector of b, at `(column R + root) L`.
#[derive(Clone, Copy)]
pub(super) struct Vector {
    pub(super) column: usize,
    pub(super) root: usize,
    /// What its right-hand side is b's vector scaled by.
    pub(super) scale: f64,
}

/// The response's one solve over a block's vectors (the module's step
/// 3): each listed [`Vector`] of `b`, scaled by its `scale`, is the
/// right-hand side of `P (H₀ − E_r) P x = P b`, preconditioned by root r's diagonal, and every
/// vector's recurrence runs in one `pcg` ([`Solver::solve_grouped`]), so
/// a sweep's two reads and each H₀ product are the block's, not a root's.
///
/// **Kept in the singlets** where the layout has their tables
/// ([`fb_ci::singlets`]) and every right-hand side is one, to a tenth of
/// the stop. The right-hand sides and each product are put back, and so
/// are the deflation's W and AW where they are made. A diagonal averaged
/// over each spatial configuration maps singlets to singlets, so every
/// vector of the recurrence is a combination of singlets, and what
/// rounding adds outside them stays at the rounding of b. So each H₀ product
/// is the one over the pivots ([`Operator::image`]), and every solve that is
/// not kept takes the product right on any vector.
///
/// - **All of them, or none.** The put-back Q is an oblique projection, so
///   on `v = s + n`, s a singlet and n orthogonal to them all, Q A is not
///   symmetric: `p · Q A p = s · A s + s · Q A n`, whose second term has no
///   sign. Nor does r lose a part that b, W or AW brought in, since no
///   product reaches it. While n is rounding's the first term rules; a
///   W left as harvested ends the deflated solve at `p · A p < 0`.
/// - **A quintet below the root** makes H₀ − E_r indefinite over the
///   layout, not over the singlets, so a kept solve does not see it.
/// - **A root outside the singlets** leaves every solve at its point to
///   the plain one. P then takes a vector out of them and Q puts it back
///   along another direction, so Q A is off symmetric by the root's part
///   outside and the residual stops there, then grows. The CI's penalized solve,
///   that of a space of fewer singlets than its subspace, leaves a root
///   up to its own stop outside.
/// - **A right-hand side outside the singlets** leaves the whole block to
///   the plain solve, nothing put back: a put-back would solve for another
///   right-hand side.
pub(super) struct Solve<'s> {
    pub(super) step: &'s str,
    pub(super) operator: Operator<'s>,
    /// A CI vector's length in the layout.
    pub(super) length: usize,
    pub(super) roots: usize,
    /// The stop on each vector's true residual.
    pub(super) tolerance: f64,
}

/// The tenants [`Solve::run`] takes: b, the right-hand sides and
/// solutions, the preconditioners, the roots with their scratch, the
/// solver, and a read's host end.
pub(super) struct SolveTenants<'t, 'a> {
    pub(super) b: &'t DeviceScratch<'a, f64>,
    pub(super) rhs: &'t mut DeviceScratch<'a, f64>,
    pub(super) x: &'t mut DeviceScratch<'a, f64>,
    pub(super) precondition: &'t DeviceScratch<'a, f64>,
    pub(super) off: Projector<'t, 'a>,
    pub(super) solver: &'t mut Solver<'a>,
    /// A host end of `n` at least, home.
    pub(super) h_io: &'t mut Option<PinnedScratch<'a, f64>>,
}

impl Solve<'_> {
    /// The solve of the `vectors` listed, into the head of `x`, vector i's
    /// at `i L`, off every root; their true residuals into `residuals`,
    /// and its solve, sweeps and sigmas onto `counts`.
    ///
    /// # Errors
    /// `pcg`'s `Divergence` or `MaxIterationsExceeded`, an enqueue's, a
    /// read's or a launch's failure.
    ///
    /// # Panics
    /// If an earlier read through `h_io` failed, which took it.
    pub(super) fn run(
        &self,
        held: &mut Held<'_>,
        vectors: &[Vector],
        tenants: SolveTenants<'_, '_>,
        residuals: &mut [f64],
        deflation: Option<Deflation<'_, '_>>,
        counts: &mut ResponseCounts,
    ) -> Status {
        let mut tenants = tenants;
        let (l, r, n) = (self.length, self.roots, vectors.len());
        let gpu = held.gpu(GPU0);
        self.right_hand_sides(gpu, vectors, &mut tenants)?;
        let SolveTenants {
            rhs,
            x,
            precondition,
            mut off,
            solver,
            ..
        } = tenants;
        let root_of = |at: usize| vectors[at].root;
        let mut solve_sigmas = 0;
        let mut op = |held: &mut Held<'_>,
                      block: &[usize],
                      input: &Part<'_, f64>,
                      output: &mut PartMut<'_, f64>,
                      _: bool|
         -> Status {
            solve_sigmas += block.len();
            let extents = Extents {
                length: l,
                roots: r,
                vectors: block.len(),
            };
            let root = |i: usize| root_of(block[i]);
            shifted(
                held.gpu(GPU0),
                &self.operator,
                &mut off,
                &root,
                extents,
                input,
                output,
            )
        };
        let sweeps = solver.solve_grouped(
            held,
            self.step,
            (
                &part(rhs, 0, l * n),
                &part(precondition, 0, l * r),
                &root_of,
            ),
            &mut part_mut(x, 0, l * n),
            (self.tolerance, MAX_SWEEPS),
            (residuals, deflation),
            &mut op,
        )?;
        counts.solves += 1;
        counts.sweeps += sweeps;
        counts.most_sweeps = counts.most_sweeps.max(sweeps);
        counts.solve_sigmas += solve_sigmas;
        // The preconditioner moves x along the roots, where `P (H₀ − E_r)`
        // is null; off them it is the solution.
        let extents = Extents {
            length: l,
            roots: r,
            vectors: n,
        };
        off_roots(
            held.gpu(GPU0),
            off.c,
            off.projection,
            extents,
            &mut part_mut(x, 0, l * n),
        )
    }

    /// The listed `vectors` of b, each by its scale, side by side into the
    /// right-hand sides, and put back when each is a singlet: moved by it
    /// by at most [`MOVED`] of the stop. Otherwise none is, and the products
    /// lose their tables. One read, x and the roots' overlaps' place its
    /// scratch.
    fn right_hand_sides(
        &self,
        gpu: &GpuResources,
        vectors: &[Vector],
        t: &mut SolveTenants<'_, '_>,
    ) -> Status {
        let (l, r, n) = (self.length, self.roots, vectors.len());
        // The extent the BLAS takes, within `RelaxedHessian::new`'s
        // contracts' i32.
        let li = as_i32(l)?;
        for (
            at,
            &Vector {
                column: j,
                root,
                scale,
            },
        ) in vectors.iter().enumerate()
        {
            let from = part(t.b, (j * r + root) * l, l);
            gpu.geam(
                OP_N,
                OP_N,
                li,
                1,
                scale,
                &from,
                li,
                0.0,
                &from,
                li,
                &mut part_mut(t.rhs, at * l, l),
                li,
            )?;
        }
        let Some(singlets) = t.off.singlets else {
            return Ok(());
        };
        let mut at = Moved {
            x: &mut *t.x,
            squares: &mut *t.off.projection,
            h_io: &mut *t.h_io,
        };
        let most = moved(gpu, singlets, &part(t.rhs, 0, l * n), l, &mut at)?;
        if most > MOVED * self.tolerance {
            t.off.singlets = None;
            log::debug!(
                "{}: a right-hand side {most:.1e} outside the singlets, a stop of {:.1e}: \
                 nothing put back",
                self.step,
                self.tolerance
            );
            return Ok(());
        }
        singlets.put_back(gpu, &mut part_mut(t.rhs, 0, l * n))
    }
}

/// The places [`moved`] works in.
pub(super) struct Moved<'t, 'a> {
    /// The vectors put back.
    pub(super) x: &'t mut DeviceScratch<'a, f64>,
    /// A square a vector.
    pub(super) squares: &'t mut DeviceScratch<'a, f64>,
    /// Their host end, home.
    pub(super) h_io: &'t mut Option<PinnedScratch<'a, f64>>,
}

/// The largest ‖v − Q v‖ of the vectors `given`, `l` long side by side, Q
/// the put-back: none for a singlet. One read.
///
/// # Errors
/// A launch's, an enqueue's or the read's failure.
///
/// # Panics
/// If an earlier read through `h_io` failed, which took it.
pub(super) fn moved(
    gpu: &GpuResources,
    singlets: &DeviceSinglets<'_>,
    given: &Part<'_, f64>,
    l: usize,
    at: &mut Moved<'_, '_>,
) -> Result<f64> {
    let n = given.len() / l;
    // The extents the BLAS takes, each within `RelaxedHessian::new`'s
    // contracts' i32.
    let (li, ni, stride) = (as_i32(l)?, as_i32(n)?, as_i64(l)?);
    let mut x = part_mut(at.x, 0, l * n);
    gpu.stream().copy_device(&mut x, given)?;
    singlets.put_back(gpu, &mut x)?;
    axpy(gpu, -1.0, given, &mut x)?;
    let mut squares = part_mut(at.squares, 0, n);
    gpu.gemm_strided_batched(
        OP_T,
        OP_N,
        1,
        1,
        li,
        1.0,
        &x,
        li,
        stride,
        &x,
        li,
        stride,
        0.0,
        &mut squares,
        1,
        1,
        ni,
    )?;
    let io = at.h_io.take().expect("the host end is home");
    let io = turn_read!(gpu.stream().download(io, &squares)?)?;
    // A NaN is no singlet's.
    let most = io[..n].iter().fold(0.0_f64, |most, &v| match v.is_nan() {
        true => f64::INFINITY,
        false => most.max(v),
    });
    *at.h_io = Some(io);
    Ok(most.sqrt())
}

/// `P (H₀ − E_r) P` on the CI vectors `input` (`extents`', in the layout)
/// into `output`, P off the roots `c`, E_r for input i
/// `energies[root(i)]`: the response's operator (the module's step 3),
/// over `op`'s H₀. The roots
/// are taken as exact, their residuals off them, `drift`, subtracted
/// along the input's part on them, so that the preconditioner's steps
/// along the roots leave the product as it is. E_r joins the sigma's
/// constant ([`Operator::image`]), so the product rounds at the
/// shifted operator's size, not the total energy's. With `penalized`
/// the solver's spin penalty λ (S² − S(S+1)) joins H₀ after the sigma
/// ([`penalize`]), as it joins the roots' residuals. With the singlets'
/// tables H₀'s product is over their pivots, which is right on singlets
/// alone, and the whole is put back by them. `projection` is the roots'
/// overlaps' place.
pub(super) fn shifted(
    gpu: &GpuResources,
    op: &Operator<'_>,
    at: &mut Projector<'_, '_>,
    root: &dyn Fn(usize) -> usize,
    extents: Extents,
    input: &Part<'_, f64>,
    output: &mut PartMut<'_, f64>,
) -> Status {
    let Operator {
        sigma,
        alpha,
        beta,
        layout,
        penalized,
        energies,
    } = *op;
    let (c, drift) = (at.c, at.drift);
    let (projection, scratch) = (&mut *at.projection, &mut *at.sigma_scratch);
    let (l, r, n) = (extents.length, extents.roots, extents.vectors);
    // The extents the BLAS takes, each within `RelaxedHessian::new`'s
    // contracts' i32.
    let (li, ri, ni) = (as_i32(l)?, as_i32(r)?, as_i32(n)?);
    // E_r inside the sigma's constant.
    let shift = |i: usize| energies[root(i)];
    op.image(gpu, at.singlets, input, output, scratch, shift)?;
    // The solver's spin penalty, which the full layout over a restricted
    // space needs to stay positive off the roots.
    if penalized {
        penalize(gpu, sigma, (alpha, beta), layout, input, output)?;
    }
    // The input's part along the roots, whose image is taken as zero.
    gpu.gemm(
        OP_T, OP_N, ri, ni, li, 1.0, c, li, input, li, 0.0, projection, ri,
    )?;
    gpu.gemm(
        OP_N,
        OP_N,
        li,
        ni,
        ri,
        -1.0,
        drift,
        li,
        &*projection,
        ri,
        1.0,
        output,
        li,
    )?;
    off_roots(gpu, c, projection, extents, output)?;
    match at.singlets {
        Some(singlets) => singlets.put_back(gpu, output),
        None => Ok(()),
    }
}

/// Root `root`'s deflation space made ready: each vector of `w`, `one`'s
/// long, taken off the roots and put back in the singlets where the layout
/// has them, and `aw` the operator on it, a sigma each. A
/// harvest's window holds vectors as late as the solve's last, whose part
/// outside the singlets is rounding of b and not of them.
///
/// # Errors
/// A launch's failure.
pub(super) fn images(
    gpu: &GpuResources,
    op: &Operator<'_>,
    off: &mut Projector<'_, '_>,
    root: usize,
    one: Extents,
    w: &mut PartMut<'_, f64>,
    aw: &mut PartMut<'_, f64>,
) -> Status {
    let l = one.length;
    for place in (0..w.len()).step_by(l) {
        let mut on = part_mut(w, place, l);
        off_roots(gpu, off.c, off.projection, one, &mut on)?;
        if let Some(singlets) = off.singlets {
            singlets.put_back(gpu, &mut on)?;
        }
        let mut image = part_mut(aw, place, l);
        shifted(gpu, op, off, &|_| root, one, &part(&on, 0, l), &mut image)?;
    }
    Ok(())
}

/// The CI vectors `v` (`extents`') off the roots `c`, `v − c cᵀ v`,
/// the overlaps through `projection` (`R n`), on gpu0's stream.
pub(super) fn off_roots(
    gpu: &GpuResources,
    c: &DeviceScratch<'_, f64>,
    projection: &mut DeviceScratch<'_, f64>,
    extents: Extents,
    v: &mut PartMut<'_, f64>,
) -> Status {
    let (l, r, n) = (extents.length, extents.roots, extents.vectors);
    // The extents the BLAS takes, each within `RelaxedHessian::new`'s
    // contracts' i32.
    let (li, ri, ni) = (as_i32(l)?, as_i32(r)?, as_i32(n)?);
    gpu.gemm(
        OP_T, OP_N, ri, ni, li, 1.0, c, li, &*v, li, 0.0, projection, ri,
    )?;
    gpu.gemm(
        OP_N,
        OP_N,
        li,
        ni,
        ri,
        -1.0,
        c,
        li,
        &*projection,
        ri,
        1.0,
        v,
        li,
    )
}

/// Each root's solve's preconditioner `1 / max(|diag(H₀)_i − E_r|, 1e-3)`
/// into `t`'s, root r's at `r L` (the module's step 3): diag(H₀) by
/// `sigma` over `alpha` and `beta` in the full layout, down once, taken to
/// the symmetric layout's triangle `I_α ≥ I_β` on the host when the roots
/// are in it (the two determinants of a packed element share their
/// diagonal) and there averaged over each spatial configuration
/// ([`fb_ci::singlets::Singlets::average`]), which a solve kept in the
/// singlets rests on, then up a root at a time
/// through the reads' host end.
///
/// # Errors
/// The launch's, an enqueue's or a read's failure.
///
/// # Panics
/// If an earlier read through `t` failed, which took a host end with it.
pub(super) fn precondition(
    gpu: &GpuResources,
    sigma: &Sigma<'_>,
    alpha: &DeviceStringSet<'_>,
    beta: &DeviceStringSet<'_>,
    energies: &[f64],
    t: &mut Responding<'_>,
) -> Status {
    let s = t.shape;
    let (l, full) = (s.length, s.full());
    sigma.diagonal(
        gpu,
        alpha,
        beta,
        &mut part_mut(&mut t.precondition, 0, full),
    )?;
    let d = t.h_diagonal.take().expect("the host end is home");
    let mut d = turn_read!(gpu.stream().download(d, &part(&t.precondition, 0, full))?)?;
    if matches!(s.layout, CiLayout::Symmetric) {
        // The full layout's `I_α n + I_β` to the triangle's `I_α (I_α + 1)
        // / 2 + I_β`, in place: each element is read at or after where it
        // goes, and after every place written before it.
        let m = s.strings;
        for ia in 0..m {
            for ib in 0..=ia {
                d[lower_index(ia, ib)] = d[ia * m + ib];
            }
        }
        if let Some(singlets) = &t.singlets {
            singlets.host().average(&mut d[..l]);
        }
    }
    for (root, e) in energies.iter().enumerate() {
        let mut io = t.h_io.take().expect("the host end is home");
        for (to, v) in io[..l].iter_mut().zip(&d[..l]) {
            *to = 1.0 / (v - e).abs().max(DENOMINATOR_FLOOR);
        }
        let mut to = part_mut(&mut t.precondition, root * l, l);
        io = turn_read!(gpu.stream().upload(&mut to, io)?)?;
        t.h_io = Some(io);
    }
    t.h_diagonal = Some(d);
    Ok(())
}

#[cfg(test)]
mod tests;
