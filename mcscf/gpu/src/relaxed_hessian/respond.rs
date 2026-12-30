//! Solves the coupled product's CI rows for a right-hand side off the roots, on gpu0.
//!
//! **The CI rows' solve** ([`RelaxedHessian::respond`]) is the coupled
//! product's CI rows at x_o and Θ zero solved for a given right-hand side
//! g, `P (H₀ − E_r) x_c,r = P g_r` a root of weight: step 3's solve, one
//! preconditioned `pcg` over the block's vectors of the roots of weight
//! on `P (H₀ − E_r) P` in the
//! roots' layout, with no H, no H′ and no H_oc, so no J/K call. The block
//! solve's w is it (`crate::zvector`, "The block solve").

use contracts::debug_requires;
use fb_ci::sigma::{Layout as CiLayout, pack, unpack};
use fb_core::error_handling::Status;
use fb_core::le;
use fb_core_gpu::device::{DeviceSlice, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_recipes::pcg::Deflation;

use super::solve::Solve;
use super::{Deflating, GPU0, RelaxedHessian, Responding};
use crate::{OP_N, OP_T, as_i32};

impl RelaxedHessian<'_, '_> {
    /// x_c whose CI rows in [`RelaxedHessian::apply_coupled`] at x_o and Θ
    /// zero are `g`'s off the roots, on k columns (the module's "The CI
    /// rows' solve"): `P (H₀ − E_r) x_c,r = P g_r` for each root of weight
    /// of the products' weights, x_c,r zero for a root of weight 0. `g` and
    /// `into` are in the coupled product's CI coordinates, the full layout,
    /// root r's at `r L` of a column's `L R`, and `into` comes off every
    /// root. One `pcg` solve over the k columns' vectors of the roots of
    /// weight, step 3's, from zero, each vector to `tolerance / √R₊` on its true residual,
    /// R₊ the roots of weight, so that a column's CI rows are within
    /// `tolerance` over every root. No J/K call: H, H′ and H_oc are not
    /// taken. It overwrites the response [`RelaxedHessian::delta`] reads,
    /// and [`Self::counts`] counts its solves, sweeps and sigmas.
    ///
    /// # Errors
    /// `pcg`'s `Divergence` for a direction `P (H₀ − E_r)` is not positive
    /// along, `MaxIterationsExceeded` past 200 sweeps, an enqueue's or a
    /// launch's failure.
    #[debug_requires(le!(1, k) && le!(k, self.t.shape.k), "a column, at most the layout's block")]
    #[debug_requires(
        le!(k * self.t.shape.roots * self.t.shape.full(), g.len())
            && le!(k * self.t.shape.roots * self.t.shape.full(), into.len()),
        "g and into hold k columns of the roots' full layout"
    )]
    #[debug_requires(tolerance > 0.0, "a positive tolerance")]
    #[expect(
        clippy::too_many_lines,
        reason = "one projected solve: its right-hand side, its iteration and its norms share the layout"
    )]
    pub fn respond(
        &mut self,
        held: &mut Held<'_>,
        k: usize,
        g: &Part<'_, f64>,
        into: &mut PartMut<'_, f64>,
        tolerance: f64,
    ) -> Status {
        let s = self.t.shape;
        let (m, a, l, r) = (s.n_mo, s.n_act, s.length, s.roots);
        let vectors = r * k;
        // The extents the BLAS takes, each within `new`'s contracts' i32.
        let (li, ri, vi) = (as_i32(l)?, as_i32(r)?, as_i32(vectors)?);
        let (alpha, beta) = self.sets;
        let (sigma, layout) = (self.sigma, s.layout);
        let (at, energies) = (self.at, self.energies);
        let stop = tolerance / (at.iter().filter(|w| **w > 0.0).count() as f64).sqrt();
        let Responding {
            c,
            b,
            delta,
            rhs,
            x,
            projection,
            precondition,
            drift,
            sigma_scratch,
            solver,
            h_work,
            deflation: deflated,
            ..
        } = &mut *self.t;
        // The residuals' place past the norms', as the product's.
        let residuals = &mut h_work[2 * m * m + a * a + 3 * a.pow(4) + s.k..][..vectors];

        // P g in the layout, through b's place; x_c through δ's.
        let gpu = held.gpu(GPU0);
        {
            let mut packed = part_mut(b, 0, l * vectors);
            match layout {
                CiLayout::Symmetric => pack(gpu, s.strings, vectors, g, &mut packed)?,
                CiLayout::Full => gpu
                    .stream()
                    .copy_device(&mut packed, &part(g, 0, l * vectors))?,
            }
            let mut overlaps = part_mut(projection, 0, r * vectors);
            gpu.gemm(
                OP_T,
                OP_N,
                ri,
                vi,
                li,
                1.0,
                &*c,
                li,
                &packed,
                li,
                0.0,
                &mut overlaps,
                ri,
            )?;
            gpu.gemm(
                OP_N,
                OP_N,
                li,
                vi,
                ri,
                -1.0,
                &*c,
                li,
                &overlaps,
                ri,
                1.0,
                &mut packed,
                li,
            )?;
        }
        gpu.stream().zero(&mut part_mut(delta, 0, l * vectors))?;
        #[expect(
            clippy::disallowed_methods,
            reason = "the block's vectors of the roots of weight, at most R k"
        )]
        let mut solved = Vec::with_capacity(vectors);
        for root in (0..r).filter(|&root| at[root] > 0.0) {
            solved.extend((0..k).map(|j| (j, root, 1.0)));
        }
        if !solved.is_empty() {
            let solve = Solve {
                step: "the CI-relaxed Hessian's CI rows",
                sigma: (sigma, alpha, beta, layout, s.penalized),
                energies,
                tolerance: stop,
            };
            let tenants = (
                &*b,
                &mut *rhs,
                &mut *x,
                (&*c, &*drift, &*precondition),
                (&mut *projection, &mut *sigma_scratch),
                &mut *solver,
            );
            let spaces = deflated
                .as_ref()
                .filter(|_| self.deflation == Deflating::Ready)
                .map(|(m, w, aw, _)| (part(w, 0, l * m * r), part(aw, 0, l * m * r)));
            solve.run(
                held,
                &solved,
                (l, r),
                tenants,
                (
                    &mut residuals[..solved.len()],
                    spaces.as_ref().map(|(w, aw)| Deflation::By(w, aw)),
                ),
                &mut self.counts,
            )?;
        }
        let gpu = held.gpu(GPU0);
        for (at, &(j, root, _)) in solved.iter().enumerate() {
            gpu.stream().copy_device(
                &mut part_mut(delta, (j * r + root) * l, l),
                &part(x, at * l, l),
            )?;
        }
        let gpu = held.gpu(GPU0);
        let full = s.full() * vectors;
        match layout {
            CiLayout::Symmetric => {
                unpack(gpu, s.strings, vectors, &part(delta, 0, l * vectors), into)
            }
            CiLayout::Full => gpu
                .stream()
                .copy_device(&mut part_mut(into, 0, full), &part(delta, 0, full)),
        }
    }
}
