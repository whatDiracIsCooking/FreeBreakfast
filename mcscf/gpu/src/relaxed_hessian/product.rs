//! Applies H̃ to a block of columns: H's product, then each column's CI response.

use fb_ci::rdm;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{Part, PartMut, part, part_mut, split_at_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_recipes::pcg::Deflation;
use fb_recipes::{LinearOperator, axpy};

use super::integrals::Integrals;
use super::solve::{Extents, Operator, Projector, Solve, SolveTenants, Vector, images};
use super::tenants::work_len;
use super::{Deflating, GAP_FLOOR, GPU0, ROUNDOFF, RelaxedHessian, Responding, Shape};
use crate::{OP_N, OP_T, as_i32, as_i64};

impl LinearOperator for RelaxedHessian<'_, '_> {
    /// `output = H̃ input`: H's product, then each column's CI response
    /// (the module's four steps), one solve over the block's roots; there
    /// is no fp32 product.
    fn apply(
        &mut self,
        held: &mut Held<'_>,
        columns: &[usize],
        input: &Part<'_, f64>,
        output: &mut PartMut<'_, f64>,
        _: bool,
    ) -> Status {
        self.hessian.apply(held, columns, input, output, false)?;
        let s = self.t.shape;
        let k = columns.len();
        let count = self.pairs.count();

        // The columns on the host, each's norm, and b = H′(x̂) c a column.
        let host = self.derivatives(held, k, input)?;

        // Each b's overlaps with the roots and its norm, then b off the
        // roots and that norm: one read.
        self.off_roots_norms(held, k)?;

        // δ: one solve over the block's vectors of the roots of weight
        // that need one, then the other roots' part.
        held.gpu(GPU0).stream().zero(&mut part_mut(
            &mut self.t.delta,
            0,
            s.length * s.roots * k,
        ))?;
        let solved = self.stops(columns);
        if !solved.is_empty() {
            let state = self.deflation;
            self.solve(held, k, &solved)?;
            if state == Deflating::Armed {
                self.harvest(held)?;
            }
        }
        self.responses(held, k, &solved)?;

        // H_oc δ a column: γ_T and Γ_T from c ± δ, then the adjoint.
        let host = self.adjoints(held, k, host)?;

        // The responses up, and onto H's products.
        let gpu = held.gpu(GPU0);
        let mut to = part_mut(&mut self.t.added, 0, count * k);
        self.t.h_columns = Some(turn_read!(gpu.stream().upload(&mut to, host)?)?);
        axpy(gpu, 1.0, &to, &mut part_mut(output, 0, count * k))
    }
}

/// The host work's pieces a product over `k` columns takes, [`work_len`]'s in order.
pub(super) struct Work<'w> {
    pub(super) kappa: &'w mut [f64],
    pub(super) adjoint: &'w mut [f64],
    pub(super) h1: &'w mut [f64],
    pub(super) eri1: &'w mut [f64],
    pub(super) xs: &'w mut [f64],
    pub(super) sym: &'w mut [f64],
    /// Each column's norm.
    pub(super) norms: &'w mut [f64],
    /// The solve's residuals, `R k`.
    residuals: &'w mut [f64],
    /// The dots read back.
    pub(super) read: &'w mut [f64],
    /// Each column's first norm since [`RelaxedHessian::relax`].
    first: &'w mut [f64],
}

impl<'w> Work<'w> {
    /// The pieces of `h_work` at shape `s`.
    fn carve(h_work: &'w mut [f64], s: &Shape, k: usize) -> Self {
        let (m, a, r) = (s.n_mo, s.n_act, s.roots);
        let (a2, a4) = (a * a, a.pow(4));
        let (h_work, first) = h_work.split_at_mut(work_len(s) - s.k);
        let (kappa, rest) = h_work.split_at_mut(m * m);
        let (adjoint, rest) = rest.split_at_mut(m * m);
        let (h1, rest) = rest.split_at_mut(a2);
        let (eri1, rest) = rest.split_at_mut(a4);
        let (xs, rest) = rest.split_at_mut(a4);
        let (sym, rest) = rest.split_at_mut(a4);
        let (norms, rest) = rest.split_at_mut(k);
        let (residuals, read) = rest.split_at_mut(r * k);
        Work {
            kappa,
            adjoint,
            h1,
            eri1,
            xs,
            sym,
            norms,
            residuals,
            read,
            first,
        }
    }

    /// The pieces the coupled product takes of `h_work`: the norms' place, `k` left free, then the
    /// dots to the end, with no residuals and no first norms.
    pub(super) fn carve_coupled(h_work: &'w mut [f64], s: &Shape, k: usize) -> Self {
        let (m, a) = (s.n_mo, s.n_act);
        let (a2, a4) = (a * a, a.pow(4));
        let (kappa, rest) = h_work.split_at_mut(m * m);
        let (adjoint, rest) = rest.split_at_mut(m * m);
        let (h1, rest) = rest.split_at_mut(a2);
        let (eri1, rest) = rest.split_at_mut(a4);
        let (xs, rest) = rest.split_at_mut(a4);
        let (sym, rest) = rest.split_at_mut(a4);
        let (norms, rest) = rest.split_at_mut(k);
        let (_, read) = rest.split_at_mut(k);
        Work {
            kappa,
            adjoint,
            h1,
            eri1,
            xs,
            sym,
            norms,
            residuals: &mut [],
            read,
            first: &mut [],
        }
    }
}

impl<'a, 't> RelaxedHessian<'a, 't> {
    /// `H₀ − E_r` over the sets and in the layout the response runs in.
    pub(super) fn operator(&self) -> Operator<'a> {
        let (alpha, beta) = self.sets;
        Operator {
            sigma: self.sigma,
            alpha,
            beta,
            layout: self.t.shape.layout,
            penalized: self.t.shape.penalized,
            energies: self.energies,
        }
    }

    /// Reads the block's `k` columns back, takes each one's norm and applies H′ along its direction
    /// to the roots, into b.
    ///
    /// It returns the columns' host end, the columns in it.
    fn derivatives(
        &mut self,
        held: &mut Held<'_>,
        k: usize,
        input: &Part<'_, f64>,
    ) -> Result<PinnedScratch<'t, f64>> {
        let s = self.t.shape;
        let (m, l, r) = (s.n_mo, s.length, s.roots);
        let count = self.pairs.count();
        let operator = self.operator();
        let Responding {
            c,
            b,
            sigma_scratch,
            singlets,
            singlet_roots,
            h_integrals,
            h_io,
            h_columns,
            h_work,
            ..
        } = &mut *self.t;
        let [fi, ppaa, papa] = h_integrals.as_ref().expect("the host ends are home");
        let ints = Integrals {
            orbitals: (s.n_mo, s.n_core, s.n_act),
            fi,
            ppaa,
            papa,
        };
        let Work {
            kappa,
            h1,
            eri1,
            xs,
            norms,
            ..
        } = Work::carve(h_work, &s, k);
        // The columns on the host, each's norm, and b = H′(x̂) c a column.
        let mut host = h_columns.take().expect("the host end is home");
        host = turn_read!(
            held.gpu(GPU0)
                .stream()
                .download(host, &part(input, 0, count * k))?
        )?;
        for (j, norm) in norms.iter_mut().enumerate() {
            let column = &host[j * count..][..count];
            *norm = column.iter().map(|v| v * v).sum::<f64>().sqrt();
        }
        for j in 0..k {
            let mut bj = part_mut(b, j * r * l, r * l);
            if norms[j] == 0.0 {
                held.gpu(GPU0).stream().zero(&mut bj)?;
                continue;
            }
            kappa.fill(0.0);
            for q in 0..m {
                for p in q + 1..m {
                    if let Some(at) = self.pairs.position(p, q) {
                        let v = host[j * count + at] / norms[j];
                        kappa[p + m * q] = v;
                        kappa[q + m * p] = -v;
                    }
                }
            }
            ints.derivative(kappa, h1, eri1, xs);
            let gpu = held.gpu(GPU0);
            let io = h_io.take().expect("the host end is home");
            let pending = self
                .response
                .set_integrals(gpu.stream(), 0.0, h1, eri1, io)?;
            *h_io = Some(turn_read!(pending)?);
            // H′ keeps the spin, so it runs over the roots' pivots where
            // they are singlets.
            let derivative = Operator {
                sigma: &*self.response,
                ..operator
            };
            let within = singlets.as_ref().filter(|_| *singlet_roots);
            derivative.image(gpu, within, &*c, &mut bj, sigma_scratch, |_| 0.0)?;
            self.counts.derivative_sigmas += r;
        }
        self.counts.columns += k;
        Ok(host)
    }

    /// Takes each b's overlaps with the roots and its norm, then b off the roots and that norm, and
    /// reads the three back in one read.
    fn off_roots_norms(&mut self, held: &mut Held<'_>, k: usize) -> Status {
        let s = self.t.shape;
        let (l, r) = (s.length, s.roots);
        let vectors = r * k;
        // The extents the BLAS takes, each within `new`'s contracts' i32.
        let (li, ri) = (as_i32(l)?, as_i32(r)?);
        let Responding {
            c,
            b,
            dots,
            h_io,
            h_work,
            ..
        } = &mut *self.t;
        let Work { read, .. } = Work::carve(h_work, &s, k);
        // Each b's overlaps with the roots and its norm, then b off the
        // roots and that norm: one read.
        {
            let gpu = held.gpu(GPU0);
            let nb = as_i32(vectors)?;
            let o = r * vectors;
            let mut overlaps = part_mut(dots, 0, o);
            gpu.gemm(
                OP_T,
                OP_N,
                ri,
                nb,
                li,
                1.0,
                &*c,
                li,
                &part(b, 0, l * vectors),
                li,
                0.0,
                &mut overlaps,
                ri,
            )?;
            for (at, projected) in [(o, false), (o + vectors, true)] {
                if projected {
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        li,
                        nb,
                        ri,
                        -1.0,
                        &*c,
                        li,
                        &part(dots, 0, o),
                        ri,
                        1.0,
                        &mut part_mut(b, 0, l * vectors),
                        li,
                    )?;
                }
                let every = part(b, 0, l * vectors);
                gpu.gemm_strided_batched(
                    OP_T,
                    OP_N,
                    1,
                    1,
                    li,
                    1.0,
                    &every,
                    li,
                    as_i64(l)?,
                    &every,
                    li,
                    as_i64(l)?,
                    0.0,
                    &mut part_mut(dots, at, vectors),
                    1,
                    1,
                    nb,
                )?;
            }
            let io = h_io.take().expect("the host end is home");
            let io = turn_read!(gpu.stream().download(io, &part(dots, 0, o + 2 * vectors))?)?;
            read[..o + 2 * vectors].copy_from_slice(&io[..o + 2 * vectors]);
            *h_io = Some(io);
        }
        Ok(())
    }

    /// Lists the block's vectors that take a solve, each with the scale that makes the tolerance its
    /// stop.
    fn stops(&mut self, columns: &[usize]) -> Vec<Vector> {
        let s = self.t.shape;
        let (r, k) = (s.roots, columns.len());
        let vectors = r * k;
        let (tolerance, bound, relaxed) = (self.tolerance, self.bound, self.relaxed);
        // The roots that take a solve, whose CI rows share the bound.
        let solving = self.at.iter().filter(|w| **w > 0.0).count() as f64;
        let Work {
            norms, read, first, ..
        } = Work::carve(&mut self.t.h_work, &s, k);
        let (_, rest) = read.split_at(r * vectors);
        let (whole, off) = rest.split_at(vectors);
        // The stop on P b̂'s rows, b̂ the column's unit direction's:
        // `tolerance` of them, no tighter than rounding, and at most the
        // root's share of the bound over the column's norm. The right-hand
        // side is scaled so `tolerance` on it is that stop; one already
        // within it takes no solve.
        // Relaxed, the relative stop is `½ √(ν / ‖x‖)` of `tolerance`, ν
        // the column's first norm since `relax`.
        let loosen: &[f64] = match relaxed {
            true => {
                for (j, &column) in columns.iter().enumerate() {
                    if first[column] == 0.0 {
                        first[column] = norms[j];
                    }
                }
                first
            }
            false => &[],
        };
        let scale = |j: usize, root: usize| {
            let (whole, off) = (whole[j * r + root].sqrt(), off[j * r + root].sqrt());
            let relative = match loosen.is_empty() || norms[j] == 0.0 {
                true => tolerance,
                false => 0.5 * (loosen[columns[j]] / norms[j]).sqrt() * tolerance,
            };
            let stop = (relative * off)
                .max(ROUNDOFF * whole)
                .min(bound / (solving.sqrt() * norms[j]));
            match off <= stop {
                true => 0.0,
                false => tolerance / stop,
            }
        };
        #[expect(
            clippy::disallowed_methods,
            reason = "the block's vectors that take a solve, at most R k"
        )]
        let mut solved = Vec::with_capacity(vectors);
        for root in (0..r).filter(|&root| self.at[root] > 0.0) {
            solved.extend(
                (0..k)
                    .map(|j| Vector {
                        column: j,
                        root,
                        scale: scale(j, root),
                    })
                    .filter(|v| v.scale > 0.0),
            );
        }
        solved
    }

    /// Solves the listed vectors in one `pcg`, deflated by the harvested vectors or harvesting them.
    fn solve(&mut self, held: &mut Held<'_>, k: usize, solved: &[Vector]) -> Status {
        let s = self.t.shape;
        let (l, r) = (s.length, s.roots);
        let tolerance = self.tolerance;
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
        let Work { residuals, .. } = Work::carve(h_work, &s, k);
        let solve = Solve {
            step: "the CI-relaxed Hessian's response",
            operator,
            length: l,
            roots: r,
            tolerance,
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
        let state = self.deflation;
        let (mut w_out, w_in, aw_in);
        let deflation = match (state, deflated.as_mut()) {
            (Deflating::Armed, Some((m, w, _, harvested))) => {
                w_out = part_mut(w, 0, l * *m * r);
                Some(Deflation::Harvest(&mut w_out, &mut harvested[..]))
            }
            (Deflating::Ready, Some((m, w, aw, _))) => {
                (w_in, aw_in) = (part(w, 0, l * *m * r), part(aw, 0, l * *m * r));
                Some(Deflation::By(&w_in, &aw_in))
            }
            _ => None,
        };
        solve.run(
            held,
            solved,
            tenants,
            &mut residuals[..solved.len()],
            deflation,
            &mut self.counts,
        )?;
        Ok(())
    }

    /// Takes AW by the operator on each harvested vector off the roots ([`images`]), or leaves the response
    /// undeflated when a root of weight harvested short.
    fn harvest(&mut self, held: &mut Held<'_>) -> Status {
        let s = self.t.shape;
        let (l, r) = (s.length, s.roots);
        let operator = self.operator();
        let Responding {
            c,
            projection,
            drift,
            sigma_scratch,
            deflation: deflated,
            singlets,
            singlet_roots,
            ..
        } = &mut *self.t;
        let Some((m, w, aw, harvested)) = deflated.as_mut() else {
            return Ok(());
        };
        // AW by the operator on each harvested vector off the
        // roots, or no deflation when a root of weight harvested
        // short.
        let at = self.at;
        let every = (0..r).all(|root| at[root] <= 0.0 || harvested[root] == *m);
        self.deflation = if every {
            let gpu = held.gpu(GPU0);
            let one = Extents {
                length: l,
                roots: r,
                vectors: 1,
            };
            for root in (0..r).filter(|&root| at[root] > 0.0) {
                let mut off = Projector {
                    c: &*c,
                    drift: &*drift,
                    projection: &mut *projection,
                    sigma_scratch: &mut *sigma_scratch,
                    singlets: singlets.as_ref().filter(|_| *singlet_roots),
                };
                let place = root * *m * l;
                images(
                    gpu,
                    &operator,
                    &mut off,
                    root,
                    one,
                    &mut part_mut(w, place, *m * l),
                    &mut part_mut(aw, place, *m * l),
                )?;
                self.counts.solve_sigmas += *m;
            }
            log::debug!(
                "the CI-relaxed Hessian's response: deflated from here by {m} harvested \
                 vectors a root of weight"
            );
            Deflating::Ready
        } else {
            log::debug!(
                "the CI-relaxed Hessian's response: a root of weight harvested fewer \
                 than {m} ({harvested:?}); not deflated"
            );
            Deflating::Spent
        };
        Ok(())
    }

    /// Scatters the solutions into δ, scaled back, and adds the other roots' part.
    fn responses(&mut self, held: &mut Held<'_>, k: usize, solved: &[Vector]) -> Status {
        let s = self.t.shape;
        let (l, r) = (s.length, s.roots);
        let vectors = r * k;
        // The extents the BLAS takes, each within `new`'s contracts' i32.
        let li = as_i32(l)?;
        let Responding {
            c,
            delta,
            x,
            ones,
            h_work,
            ..
        } = &mut *self.t;
        let Work { read, .. } = Work::carve(h_work, &s, k);
        let (overlap, _) = read.split_at(r * vectors);
        let gpu = held.gpu(GPU0);
        for (
            at,
            &Vector {
                column: j,
                root,
                scale,
            },
        ) in solved.iter().enumerate()
        {
            let from = part(x, at * l, l);
            gpu.geam(
                OP_N,
                OP_N,
                li,
                1,
                -1.0 / scale,
                &from,
                li,
                0.0,
                &from,
                li,
                &mut part_mut(delta, (j * r + root) * l, l),
                li,
            )?;
        }
        for root in (0..r).filter(|&root| self.at[root] > 0.0) {
            let e_r = self.energies[root];
            for j in 0..k {
                let mut to = part_mut(delta, (j * r + root) * l, l);
                for other in (0..r).filter(|&other| other != root) {
                    let gap = self.energies[other] - e_r;
                    if gap.abs() < GAP_FLOOR {
                        continue;
                    }
                    let coefficient = -overlap[other + r * (j * r + root)] / gap;
                    // Not `fb_recipes::axpy`: the gemm rounds the product
                    // before the sum, axpy's fma once.
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        li,
                        1,
                        1,
                        coefficient,
                        &part(c, other * l, l),
                        li,
                        &*ones,
                        1,
                        1.0,
                        &mut to,
                        li,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Takes H_oc δ a column into the columns' host end `host`: γ_T and Γ_T from c ± δ, then the
    /// adjoint.
    ///
    /// It returns `host`, the packed responses in it.
    fn adjoints(
        &mut self,
        held: &mut Held<'_>,
        k: usize,
        mut host: PinnedScratch<'t, f64>,
    ) -> Result<PinnedScratch<'t, f64>> {
        let s = self.t.shape;
        let (m, a, l, r) = (s.n_mo, s.n_act, s.length, s.roots);
        let (a2, a4) = (a * a, a.pow(4));
        let count = self.pairs.count();
        // The extents the BLAS takes, each within `new`'s contracts' i32.
        let (li, ri) = (as_i32(l)?, as_i32(r)?);
        let (alpha, beta) = self.sets;
        let layout = s.layout;
        let Responding {
            c,
            delta,
            plus_minus,
            rdms,
            rdm_scratch,
            h_integrals,
            h_io,
            h_work,
            ..
        } = &mut *self.t;
        let [fi, ppaa, papa] = h_integrals.as_ref().expect("the host ends are home");
        let ints = Integrals {
            orbitals: (s.n_mo, s.n_core, s.n_act),
            fi,
            ppaa,
            papa,
        };
        let Work {
            adjoint,
            h1,
            eri1,
            sym,
            norms,
            ..
        } = Work::carve(h_work, &s, k);
        // H_oc δ a column: γ_T and Γ_T from c ± δ, then the adjoint.
        for j in 0..k {
            let packed = &mut host[j * count..][..count];
            if norms[j] == 0.0 {
                packed.fill(0.0);
                continue;
            }
            let gpu = held.gpu(GPU0);
            let dj = part(delta, j * r * l, r * l);
            for (sign, at) in [(1.0, 0), (-1.0, a2 + a4)] {
                gpu.geam(
                    OP_N, OP_N, li, ri, 1.0, &*c, li, sign, &dj, li, plus_minus, li,
                )?;
                let mut region = part_mut(rdms, at, a2 + a4);
                let (mut gamma, mut gamma2) = split_at_mut(&mut region, a2);
                rdm::rdm12(
                    gpu,
                    (alpha, beta),
                    layout,
                    self.at,
                    &*plus_minus,
                    &mut gamma,
                    &mut gamma2,
                    rdm_scratch,
                )?;
            }
            let io = h_io.take().expect("the host end is home");
            let io = turn_read!(gpu.stream().download(io, &part(rdms, 0, 2 * (a2 + a4)))?)?;
            let (plus, minus) = io[..2 * (a2 + a4)].split_at(a2 + a4);
            for (i, v) in h1.iter_mut().enumerate() {
                *v = 0.5 * (plus[i] - minus[i]);
            }
            for (i, v) in eri1.iter_mut().enumerate() {
                *v = 0.5 * (plus[a2 + i] - minus[a2 + i]);
            }
            *h_io = Some(io);
            ints.adjoint(h1, eri1, sym, adjoint);
            for q in 0..m {
                for p in q + 1..m {
                    if let Some(at) = self.pairs.position(p, q) {
                        packed[at] = norms[j] * (adjoint[p + m * q] - adjoint[q + m * p]);
                    }
                }
            }
        }
        Ok(host)
    }
}
