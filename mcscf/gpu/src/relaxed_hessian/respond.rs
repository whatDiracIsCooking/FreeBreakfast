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
use fb_core::error_handling::{Result, Status};
use fb_core::le;
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_recipes::pcg::Deflation;

use super::solve::{Projector, Solve, SolveTenants, Vector};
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
    pub fn respond(
        &mut self,
        held: &mut Held<'_>,
        k: usize,
        g: &Part<'_, f64>,
        into: &mut PartMut<'_, f64>,
        tolerance: f64,
    ) -> Status {
        let s = self.t.shape;
        let (l, r) = (s.length, s.roots);
        let vectors = r * k;
        let stop = tolerance / (self.at.iter().filter(|w| **w > 0.0).count() as f64).sqrt();

        // P g in the layout, through b's place; x_c through δ's.
        self.rows_off_roots(held.gpu(GPU0), k, g)?;
        held.gpu(GPU0)
            .stream()
            .zero(&mut part_mut(&mut self.t.delta, 0, l * vectors))?;
        let solved = self.solve_rows(held, k, stop)?;
        let Responding { delta, x, .. } = &mut *self.t;
        let gpu = held.gpu(GPU0);
        for (
            at,
            &Vector {
                column: j, root, ..
            },
        ) in solved.iter().enumerate()
        {
            gpu.stream().copy_device(
                &mut part_mut(delta, (j * r + root) * l, l),
                &part(x, at * l, l),
            )?;
        }
        let gpu = held.gpu(GPU0);
        let full = s.full() * vectors;
        match s.layout {
            CiLayout::Symmetric => {
                unpack(gpu, s.strings, vectors, &part(delta, 0, l * vectors), into)
            }
            CiLayout::Full => gpu
                .stream()
                .copy_device(&mut part_mut(into, 0, full), &part(delta, 0, full)),
        }
    }

    /// Takes `g`'s `k` columns to the roots' layout in b's place and off every root there.
    fn rows_off_roots(&mut self, gpu: &GpuResources, k: usize, g: &Part<'_, f64>) -> Status {
        let s = self.t.shape;
        let (l, r) = (s.length, s.roots);
        let vectors = r * k;
        // The extents the BLAS takes, each within `new`'s contracts' i32.
        let (li, ri, vi) = (as_i32(l)?, as_i32(r)?, as_i32(vectors)?);
        let Responding {
            c, b, projection, ..
        } = &mut *self.t;
        let mut packed = part_mut(b, 0, l * vectors);
        match s.layout {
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
        )
    }

    /// Solves the `k` columns' vectors of the roots of weight from b's place into x's head, each to
    /// `stop` on its true residual.
    ///
    /// It returns the vectors solved, in x's order.
    fn solve_rows(&mut self, held: &mut Held<'_>, k: usize, stop: f64) -> Result<Vec<Vector>> {
        let s = self.t.shape;
        let (m, a, l, r) = (s.n_mo, s.n_act, s.length, s.roots);
        let vectors = r * k;
        let at = self.at;
        let operator = self.operator();
        let Responding {
            c,
            b,
            rhs,
            x,
            projection,
            precondition,
            drift,
            sigma_scratch,
            solver,
            h_work,
            deflation: deflated,
            singlets,
            singlet_roots,
            h_io,
            ..
        } = &mut *self.t;
        // The residuals' place past the norms', as the product's.
        let residuals = &mut h_work[2 * m * m + a * a + 3 * a.pow(4) + s.k..][..vectors];
        #[expect(
            clippy::disallowed_methods,
            reason = "the block's vectors of the roots of weight, at most R k"
        )]
        let mut solved = Vec::with_capacity(vectors);
        for root in (0..r).filter(|&root| at[root] > 0.0) {
            solved.extend((0..k).map(|j| Vector {
                column: j,
                root,
                scale: 1.0,
            }));
        }
        if !solved.is_empty() {
            let solve = Solve {
                step: "the CI-relaxed Hessian's CI rows",
                operator,
                length: l,
                roots: r,
                tolerance: stop,
            };
            let tenants = SolveTenants {
                b: &*b,
                rhs: &mut *rhs,
                x: &mut *x,
                precondition: &*precondition,
                off: Projector {
                    c: &*c,
                    drift: &*drift,
                    projection: &mut *projection,
                    sigma_scratch: &mut *sigma_scratch,
                    singlets: singlets.as_ref().filter(|_| *singlet_roots),
                },
                solver: &mut *solver,
                h_io: &mut *h_io,
            };
            let spaces = deflated
                .as_ref()
                .filter(|_| self.deflation == Deflating::Ready)
                .map(|(m, w, aw, _)| (part(w, 0, l * m * r), part(aw, 0, l * m * r)));
            solve.run(
                held,
                &solved,
                tenants,
                &mut residuals[..solved.len()],
                spaces.as_ref().map(|(w, aw)| Deflation::By(w, aw)),
                &mut self.counts,
            )?;
        }
        Ok(solved)
    }
}
