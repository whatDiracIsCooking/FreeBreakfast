//! Applies H̃ to a block of columns: H's product, then each column's CI response.

use fb_ci::rdm;
use fb_core::error_handling::Status;
use fb_core_gpu::device::{Part, PartMut, part, part_mut, split_at_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_recipes::pcg::Deflation;
use fb_recipes::{LinearOperator, axpy};

use super::integrals::Integrals;
use super::solve::{Solve, off_roots, shifted};
use super::tenants::work_len;
use super::{Deflating, GAP_FLOOR, GPU0, ROUNDOFF, RelaxedHessian, Responding};
use crate::{OP_N, OP_T, as_i32, as_i64};

impl LinearOperator for RelaxedHessian<'_, '_> {
    /// `output = H̃ input`: H's product, then each column's CI response
    /// (the module's four steps), one solve over the block's roots; there
    /// is no fp32 product.
    #[expect(clippy::too_many_lines, reason = "the product, step by step")]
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
        let (m, a, l, r, k) = (s.n_mo, s.n_act, s.length, s.roots, columns.len());
        let (a2, a4) = (a * a, a.pow(4));
        let count = self.pairs.count();
        let vectors = r * k;
        // The extents the BLAS takes, each within `new`'s contracts' i32.
        let (li, ri) = (as_i32(l)?, as_i32(r)?);
        let (alpha, beta) = self.sets;
        let (sigma, layout) = (self.sigma, s.layout);
        let (tolerance, bound, relaxed) = (self.tolerance, self.bound, self.relaxed);
        // The roots that take a solve, whose CI rows share the bound.
        let solving = self.at.iter().filter(|w| **w > 0.0).count() as f64;
        let Responding {
            c,
            b,
            delta,
            rhs,
            x,
            plus_minus,
            rdms,
            projection,
            dots,
            added,
            ones,
            precondition,
            drift,
            sigma_scratch,
            rdm_scratch,
            solver,
            h_integrals,
            h_io,
            h_columns,
            h_work,
            deflation: deflated,
            ..
        } = &mut *self.t;
        let [fi, ppaa, papa] = h_integrals.as_ref().expect("the host ends are home");
        let ints = Integrals {
            orbitals: (s.n_mo, s.n_core, s.n_act),
            fi,
            ppaa,
            papa,
        };
        let (h_work, first) = h_work.split_at_mut(work_len(&s) - s.k);
        let (kappa, rest) = h_work.split_at_mut(m * m);
        let (adjoint, rest) = rest.split_at_mut(m * m);
        let (h1, rest) = rest.split_at_mut(a2);
        let (eri1, rest) = rest.split_at_mut(a4);
        let (xs, rest) = rest.split_at_mut(a4);
        let (sym, rest) = rest.split_at_mut(a4);
        let (norms, rest) = rest.split_at_mut(k);
        let (residuals, read) = rest.split_at_mut(r * k);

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
            self.response
                .apply(gpu, alpha, beta, layout, &*c, &mut bj, sigma_scratch)?;
            self.counts.derivative_sigmas += r;
        }
        self.counts.columns += k;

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
        let (overlap, rest) = read.split_at(r * vectors);
        let (whole, off) = rest.split_at(vectors);

        // δ: one solve over the block's vectors of the roots of weight
        // that need one, then the other roots' part.
        held.gpu(GPU0)
            .stream()
            .zero(&mut part_mut(delta, 0, l * vectors))?;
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
                    .map(|j| (j, root, scale(j, root)))
                    .filter(|v| v.2 > 0.0),
            );
        }
        if !solved.is_empty() {
            let solve = Solve {
                step: "the CI-relaxed Hessian's response",
                sigma: (sigma, alpha, beta, layout, s.penalized),
                energies: self.energies,
                tolerance,
            };
            let tenants = (
                &*b,
                &mut *rhs,
                &mut *x,
                (&*c, &*drift, &*precondition),
                (&mut *projection, &mut *sigma_scratch),
                &mut *solver,
            );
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
                &solved,
                (l, r),
                tenants,
                (&mut residuals[..solved.len()], deflation),
                &mut self.counts,
            )?;
            if state == Deflating::Armed
                && let Some((m, w, aw, harvested)) = deflated.as_mut()
            {
                // AW by the operator on each harvested vector off the
                // roots, or no deflation when a root of weight harvested
                // short.
                let at = self.at;
                let every = (0..r).all(|root| at[root] <= 0.0 || harvested[root] == *m);
                self.deflation = if every {
                    let gpu = held.gpu(GPU0);
                    for root in (0..r).filter(|&root| at[root] > 0.0) {
                        for i in 0..*m {
                            let place = (root * *m + i) * l;
                            off_roots(
                                gpu,
                                (&*c, &mut *projection),
                                (l, r, 1),
                                &mut part_mut(w, place, l),
                            )?;
                            shifted(
                                gpu,
                                (sigma, alpha, beta, layout, s.penalized),
                                (&*c, &*drift),
                                (&mut *projection, &mut *sigma_scratch),
                                (self.energies, &|_| root),
                                (l, r, 1),
                                &part(w, place, l),
                                &mut part_mut(aw, place, l),
                            )?;
                            self.counts.solve_sigmas += 1;
                        }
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
            }
        }
        let gpu = held.gpu(GPU0);
        for (at, &(j, root, scale)) in solved.iter().enumerate() {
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

        // The responses up, and onto H's products.
        let gpu = held.gpu(GPU0);
        let mut to = part_mut(added, 0, count * k);
        *h_columns = Some(turn_read!(gpu.stream().upload(&mut to, host)?)?);
        axpy(gpu, 1.0, &to, &mut part_mut(output, 0, count * k))
    }
}
