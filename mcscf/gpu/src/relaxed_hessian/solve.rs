//! Solves a block's CI responses off the roots in one `pcg`, with its operator and its
//! preconditioner.

use fb_ci::sigma::{Layout as CiLayout, Sigma};
use fb_ci::solver::penalize;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Status;
use fb_core::primitives::lower_index;
use fb_core_gpu::budget::DeviceScratch;
use fb_core_gpu::device::{GpuResources, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_recipes::pcg::{Deflation, Solver};

use super::{DENOMINATOR_FLOOR, GPU0, MAX_SWEEPS, Responding, ResponseCounts};
use crate::{OP_N, OP_T, as_i32};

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

/// The extents of a product over CI vectors.
#[derive(Clone, Copy)]
pub(super) struct Extents {
    /// A CI vector's length in the layout.
    pub(super) length: usize,
    pub(super) roots: usize,
    /// The vectors the product is over.
    pub(super) vectors: usize,
}

/// The roots a product is taken off, and the device scratch it takes.
pub(super) struct Projector<'t, 'a> {
    /// The roots, `L R`.
    pub(super) c: &'t DeviceScratch<'a, f64>,
    /// The roots' residuals off them, which the operator takes as zero.
    pub(super) drift: &'t DeviceScratch<'a, f64>,
    /// The roots' overlaps' place.
    pub(super) projection: &'t mut DeviceScratch<'a, f64>,
    pub(super) sigma_scratch: &'t mut DeviceScratch<'a, f64>,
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
/// solutions, the preconditioners, the roots with their scratch, and the
/// solver.
pub(super) struct SolveTenants<'t, 'a> {
    pub(super) b: &'t DeviceScratch<'a, f64>,
    pub(super) rhs: &'t mut DeviceScratch<'a, f64>,
    pub(super) x: &'t mut DeviceScratch<'a, f64>,
    pub(super) precondition: &'t DeviceScratch<'a, f64>,
    pub(super) off: Projector<'t, 'a>,
    pub(super) solver: &'t mut Solver<'a>,
}

impl Solve<'_> {
    /// The solve of the `vectors` listed, into the head of `x`, vector i's
    /// at `i L`, off every root; their true residuals into `residuals`,
    /// and its solve, sweeps and sigmas onto `counts`.
    ///
    /// # Errors
    /// `pcg`'s `Divergence` or `MaxIterationsExceeded`, an enqueue's or a
    /// launch's failure.
    pub(super) fn run(
        &self,
        held: &mut Held<'_>,
        vectors: &[Vector],
        tenants: SolveTenants<'_, '_>,
        residuals: &mut [f64],
        deflation: Option<Deflation<'_, '_>>,
        counts: &mut ResponseCounts,
    ) -> Status {
        let SolveTenants {
            b,
            rhs,
            x,
            precondition,
            mut off,
            solver,
        } = tenants;
        let (l, r) = (self.length, self.roots);
        let n = vectors.len();
        // The extents the BLAS takes, each within `RelaxedHessian::new`'s
        // contracts' i32.
        let li = as_i32(l)?;
        let gpu = held.gpu(GPU0);
        for (
            at,
            &Vector {
                column: j,
                root,
                scale,
            },
        ) in vectors.iter().enumerate()
        {
            let from = part(b, (j * r + root) * l, l);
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
                &mut part_mut(rhs, at * l, l),
                li,
            )?;
        }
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
}

/// `P (H₀ − E_r) P` on the CI vectors `input` (`extents`', in the layout)
/// into `output`, P off the roots `c`, E_r for input i
/// `energies[root(i)]`: the response's operator (the module's step 3),
/// over `op`'s H₀. The roots
/// are taken as exact, their residuals off them, `drift`, subtracted
/// along the input's part on them, so that the preconditioner's steps
/// along the roots leave the product as it is. E_r joins the sigma's
/// constant ([`Sigma::apply_shifted`]), so the product rounds at the
/// shifted operator's size, not the total energy's. With `penalized`
/// the solver's spin penalty λ (S² − S(S+1)) joins H₀ after the sigma
/// ([`penalize`]), as it joins the roots' residuals. `projection` is the
/// roots' overlaps' place.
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
    // E_r inside the sigma's constant, a vector at a time.
    for i in 0..n {
        sigma.apply_shifted(
            gpu,
            alpha,
            beta,
            layout,
            &part(input, i * l, l),
            &mut part_mut(output, i * l, l),
            scratch,
            &[energies[root(i)]],
        )?;
    }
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
    off_roots(gpu, c, projection, extents, output)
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
/// ([`fb_ci::singlets::Singlets::average`]), then up a root at a time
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
            singlets.average(&mut d[..l]);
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
