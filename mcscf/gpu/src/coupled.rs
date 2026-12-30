//! Solves the coupled orbital–CI system of the CP-CASSCF's equations, on
//! gpu0.
//!
//! It is the unreduced system `A λ = −b` over (λ_o, λ_c) by one
//! `fb_recipes::pcg` a block of at most k columns, its product
//! [`RelaxedHessian::apply_coupled`] over the block's columns still going,
//! which solves nothing, beside the block solve
//! ([`BlockTenants::solve`](crate::zvector::BlockTenants::solve)), whose
//! every product of H̃ solves the CI response inside it
//! (`docs/casscf_gradient.md`, "The state-averaged Lagrangian", has the
//! trade).
//!
//! 1. **The rows** are the energy's, the block solve's right-hand side as
//!    it is: the pairs, and root r's CI rows `2 w_r Q H^x c_r` in the full
//!    layout. The operator in them, root r's CI rows of the coupled
//!    product taken `2 w_r` times, is symmetric, so `pcg` takes it; λ is
//!    the block solve's, the rows scaled and not the unknowns.
//! 2. **The roots' complement.** Every λ_c,r is projected off every root
//!    before each product and its CI rows after it, −b's CI rows once at
//!    the start, and the CI part of λ at the end: the recurrence then runs
//!    on the roots' complement, where A is positive at a minimum of the
//!    averaged energy.
//! 3. **The preconditioner** is diagonal: `1 / diag(H)` over the pairs (a
//!    pair under 1e-8 left unscaled), the block solve's, and
//!    `1 / (2 w_r max(|diag(H₀) − E_r|, 1e-3))` over root r's CI rows, the
//!    CI response's own over `2 w_r`.
//! 4. **The stop** is column j's tolerance t_j times `min(1, min_r 2 w_r)`
//!    on the residual in the energy's rows, so the unreduced residual in
//!    the block solve's coordinates, the CI rows over `2 w_r`, is at or
//!    under t_j: the one `Lambda` reports, from `pcg`'s closing product. No
//!    inner tolerance: the products are exact but for rounding.
//! 5. **A block of columns.** Each column is its own recurrence and stops
//!    on its own; a sweep's product is one `apply_coupled` over the
//!    columns still going, which shares H's J/K calls among them when H is
//!    lent a block ([`Hessian::block`](crate::hessian::Hessian::block)).
//!    `pcg` stops every column at one tolerance, so column j's −b is
//!    scaled by the block's tightest stop over its own: the system is
//!    linear and `pcg` starts from zero, so the scaled column's iterates
//!    are its own scaled, and its λ and residual are scaled back.
//! 6. **The probe** is the block solve's ([`Tenants::probe`](crate::zvector::Tenants::probe)),
//!    once an H̃: the ρ an earlier probe left on it, with no product, or
//!    one probe now. A saddle or a singular H̃ is refused there, before any
//!    column.
//!
//! **Not taken**: the rotation rows Θ, which a weight that differs from
//! another's adds (the solve refuses such weights), and the dynamic
//! weights' term `G W′ Gᵀ` (no argument holds it). Both are the block
//! solve's.
//!
//! Its scratch is laid out by [`Spans::new`] and carved once a body, past
//! H̃'s own ([`Response::new`](crate::relaxed_hessian::Response::new) at
//! the block's k columns or more).

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part, part_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_recipes::pcg::{Pcg, Solver};

use crate::relaxed_hessian::RelaxedHessian;
use crate::zvector::{self, Lambda, rotating_pairs};
use crate::{OP_N, OP_T, as_i32, home};

/// The GPU the solve runs on: the privileged one.
const GPU0: usize = 0;
/// The most sweeps a column takes: a product is a J/K call, and the
/// coupled operator takes more of them than H̃ does.
const MAX_SWEEPS: usize = 1000;
/// A pair whose diag(H) is under this is left unscaled, the block
/// solve's floor.
const DIAGONAL_FLOOR: f64 = 1e-8;
/// The floor on `|diag(H₀) − E_r|`, the CI response's.
const DENOMINATOR_FLOOR: f64 = 1e-3;
/// The step its `pcg` names in an error.
const STEP: &str = "the coupled solve";

/// The coupled solve's tenants of the caller's scratch past H̃'s own: the
/// one layout `mem_budget` declares and the body carves.
pub struct Spans {
    count: usize,
    roots: usize,
    full: usize,
    k: usize,
    pcg: Pcg,
    probe: zvector::Spans,
    rhs: Span<f64>,
    x: Span<f64>,
    inverse: Span<f64>,
    x_o: Span<f64>,
    y_o: Span<f64>,
    x_c: Span<f64>,
    y_c: Span<f64>,
    overlap: Span<f64>,
    h_io: Span<f64>,
}

/// The coupled solve's tenants carved from a lease for one body
/// ([`Spans::carve`]): it solves block after block in them.
pub struct Tenants<'a> {
    count: usize,
    roots: usize,
    full: usize,
    k: usize,
    solver: Solver<'a>,
    /// The probe's, the block solve's own tenants.
    probe: zvector::Tenants<'a>,
    /// A block's −b and λ, a column the pairs then the CI rows, and the
    /// preconditioner.
    rhs: DeviceScratch<'a, f64>,
    x: DeviceScratch<'a, f64>,
    inverse: DeviceScratch<'a, f64>,
    /// A product's orbital input and rows, its projected CI input and its
    /// CI rows, each the active columns' side by side, and the
    /// projection's overlaps.
    x_o: DeviceScratch<'a, f64>,
    y_o: DeviceScratch<'a, f64>,
    x_c: DeviceScratch<'a, f64>,
    y_c: DeviceScratch<'a, f64>,
    overlap: DeviceScratch<'a, f64>,
    h_io: Option<PinnedScratch<'a, f64>>,
}

impl Spans {
    /// The tenants after what `device` and `pinned` already hold, for
    /// blocks of at most `k` columns of `count` packed pairs and `n_roots`
    /// roots whose CI vectors are `full` long in the full layout, the order
    /// `n = count + R L`: on gpu0 −b and λ (`n k` each), the
    /// preconditioner (n), a product's orbital input and rows (`count k`
    /// each), its CI input and rows (`R L k` each) and the overlaps
    /// (`R² k`), then [`Pcg::new`]'s at order n and k columns and the
    /// probe's ([`zvector::Spans::new`]); pinned, the reads' host end
    /// (`n k`).
    #[debug_requires(
        le!(1, count) && le!(1, n_roots) && le!(1, full) && le!(1, k),
        "a pair, a root, a determinant and a column"
    )]
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        (count, n_roots, full): (usize, usize, usize),
        k: usize,
    ) -> Self {
        let rows = n_roots * full;
        let order = count + rows;
        Self {
            count,
            roots: n_roots,
            full,
            k,
            rhs: device.span(order * k),
            x: device.span(order * k),
            inverse: device.span(order),
            x_o: device.span(count * k),
            y_o: device.span(count * k),
            x_c: device.span(rows * k),
            y_c: device.span(rows * k),
            overlap: device.span(n_roots * n_roots * k),
            h_io: pinned.span(order * k),
            pcg: Pcg::new(device, pinned, order, k),
            probe: zvector::Spans::new(device, pinned, count, n_roots),
        }
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        let dev = |span| scratch.device(GPU0, span);
        Tenants {
            count: self.count,
            roots: self.roots,
            full: self.full,
            k: self.k,
            solver: self.pcg.carve(scratch),
            probe: self.probe.carve(scratch),
            rhs: dev(self.rhs),
            x: dev(self.x),
            inverse: dev(self.inverse),
            x_o: dev(self.x_o),
            y_o: dev(self.y_o),
            x_c: dev(self.x_c),
            y_c: dev(self.y_c),
            overlap: dev(self.overlap),
            h_io: Some(scratch.pinned(GPU0, self.h_io)),
        }
    }
}

impl Tenants<'_> {
    /// λ for the columns of `rhs` (the module's steps), in blocks of at
    /// most the layout's k, on `relaxed`, H̃ at the weights it was built
    /// at with its response laid out for k columns or more, over `roots`
    /// (on gpu0, the full layout side by side) at `energies`, with
    /// `diagonal` H's diagonal over the pairs and `ci_diagonal` diag(H₀)
    /// over the full layout, column j to its unreduced residual at or
    /// under `tolerances[j]`. `rhs` is the energy's rows, as the block
    /// solve takes them: the pairs (`count` a column) and each root's CI
    /// rows (`R L` a column). Into `into`'s stacks, which hold no rotation,
    /// each column's products the `apply_coupled` calls it was in; the
    /// probe's ρ back (the module's step 6, at the tightest tolerance).
    ///
    /// # Errors
    /// `InvalidConfig` for weights with a rotating pair; the probe's
    /// `Divergence` for a saddle or a singular H̃; `pcg`'s `Divergence` for
    /// a direction the coupled operator is not positive along, or its
    /// `MaxIterationsExceeded` past 1000 sweeps, naming the solve; a
    /// product's, an enqueue's or a read's failure.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took a host
    /// end with it.
    #[debug_requires(
        eq!(relaxed.weights.len(), self.roots) && relaxed.weights.iter().all(|w| *w > 0.0),
        "H̃ is over the layout's roots, each of positive weight"
    )]
    #[debug_requires(
        eq!(energies.len(), self.roots)
            && le!(self.roots * self.full, roots.len())
            && le!(self.count, diagonal.len())
            && le!(self.full, ci_diagonal.len()),
        "an energy a root, the roots, and the two diagonals"
    )]
    #[debug_requires(
        le!(1, into.products.len())
            && eq!(rhs.0.len(), into.products.len() * self.count)
            && eq!(rhs.1.len(), into.products.len() * self.roots * self.full)
            && eq!(into.orbital.len(), rhs.0.len())
            && eq!(into.ci.len(), rhs.1.len())
            && eq!(into.theta.len(), 0)
            && eq!(into.residuals.len(), into.products.len()),
        "a column of pairs and CI rows a column, in and out, and no rotation"
    )]
    #[debug_requires(
        eq!(tolerances.len(), into.products.len()) && tolerances.iter().all(|t| *t > 0.0),
        "a positive tolerance a column"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    pub fn solve(
        &mut self,
        held: &mut Held<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
        rhs: (&[f64], &[f64]),
        (roots, energies): (&Part<'_, f64>, &[f64]),
        (diagonal, ci_diagonal): (&[f64], &[f64]),
        tolerances: &[f64],
        into: &mut Lambda<'_>,
    ) -> Result<f64> {
        let weights: &[f64] = relaxed.weights;
        if rotating_pairs(weights).any(|r| r) {
            return Err(Error::config(format!(
                "mcscf: the coupled solve takes no rotation rows, and the weights {weights:?} \
                 rotate a pair: the block solve takes them"
            )));
        }
        let tightest = tolerances.iter().copied().fold(f64::INFINITY, f64::min);
        let rho = self.probe.probe(held, relaxed, diagonal, tightest)?;
        let (n, r, l, most) = (self.count, self.roots, self.full, self.k);
        let rows = r * l;
        let order = n + rows;
        // `Pcg::new`'s contracts held `order k` within an i32.
        let (ni, ci, ri, li) = (as_i32(order)?, as_i32(n)?, as_i32(rows)?, as_i32(l)?);
        let roots = part(roots, 0, rows);
        let rows_scale = weights.iter().fold(1.0_f64, |s, w| s.min(2.0 * w));
        let call = Call {
            n,
            r,
            l,
            rows,
            order,
            ni,
            ci,
            ri,
            li,
            roots,
            weights,
            rhs,
            tolerances,
        };

        // The preconditioner (the module's step 3).
        self.preconditioner(held, &call, energies, diagonal, ci_diagonal)?;

        let columns = into.products.len();
        for start in (0..columns).step_by(most) {
            let kb = most.min(columns - start);
            let block = start..start + kb;
            // Column j's −b at the block's tightest stop over its own (the
            // module's step 5): pcg's one tolerance is then each column's
            // stop in its own scale.
            let least = tolerances[block.clone()]
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let stop = least * rows_scale;
            let of = Columns {
                start,
                kb,
                least,
                stop,
            };

            // −b up, its CI rows off the roots.
            self.minus_up(held, &call, of)?;

            let products = &mut into.products[block.clone()];
            products.fill(0);
            let Tenants {
                solver,
                rhs: minus,
                x,
                inverse,
                x_o,
                y_o,
                x_c,
                y_c,
                overlap,
                ..
            } = self;
            let mut product = Product {
                x_o,
                y_o,
                x_c,
                y_c,
                overlap,
            };
            let mut op = |held: &mut Held<'_>,
                          active: &[usize],
                          input: &Part<'_, f64>,
                          output: &mut PartMut<'_, f64>,
                          _: bool| {
                let ka = active.len();
                active.iter().for_each(|&c| products[c] += 1);
                product.coupled_product(held, relaxed, &call, ka, input, output)
            };
            let residuals = &mut into.residuals[block.clone()];
            let sweeps = solver.solve_grouped(
                held,
                STEP,
                (&part(minus, 0, order * kb), inverse, &|_| 0),
                &mut part_mut(x, 0, order * kb),
                (stop, MAX_SWEEPS),
                (residuals, None),
                &mut op,
            )?;

            // λ_c off the roots, λ down and scaled back, and the unreduced
            // residual in the block solve's coordinates from `pcg`'s
            // closing product.
            self.lambda_back(held, &call, of, sweeps, into)?;
        }
        Ok(rho)
    }

    /// Writes the diagonal preconditioner (the module's step 3) and uploads it.
    fn preconditioner(
        &mut self,
        held: &mut Held<'_>,
        call: &Call<'_>,
        energies: &[f64],
        diagonal: &[f64],
        ci_diagonal: &[f64],
    ) -> Status {
        let &Call {
            n,
            l,
            order,
            weights,
            ..
        } = call;
        let Tenants { inverse, h_io, .. } = self;
        let mut host = home(h_io, "coupled solve's reads");
        for (to, d) in host[..n].iter_mut().zip(diagonal) {
            *to = if *d > DIAGONAL_FLOOR { 1.0 / d } else { 1.0 };
        }
        for (root, (e, w)) in energies.iter().zip(weights).enumerate() {
            let to = &mut host[n + root * l..][..l];
            for (to, d) in to.iter_mut().zip(ci_diagonal) {
                *to = 1.0 / (2.0 * w * (d - e).abs().max(DENOMINATOR_FLOOR));
            }
        }
        let gpu = held.gpu(GPU0);
        host = turn_read!(
            gpu.stream()
                .upload(&mut part_mut(inverse, 0, order), host)?
        )?;
        *h_io = Some(host);
        Ok(())
    }

    /// Uploads the block `of`'s −b, each column at the block's tightest stop over its own
    /// (the module's step 5), and projects its CI rows off the roots.
    fn minus_up(&mut self, held: &mut Held<'_>, call: &Call<'_>, of: Columns) -> Status {
        let &Call {
            n,
            r,
            l,
            rows,
            order,
            roots,
            rhs,
            tolerances,
            ..
        } = call;
        let Columns {
            start, kb, least, ..
        } = of;
        let scale = |j: usize| least / tolerances[start + j];
        let Tenants {
            rhs: minus,
            overlap,
            h_io,
            ..
        } = self;
        let mut host = home(h_io, "coupled solve's reads");
        for c in 0..kb {
            let (j, f) = (start + c, scale(c));
            let to = &mut host[c * order..][..order];
            for (to, v) in to[..n].iter_mut().zip(&rhs.0[j * n..][..n]) {
                *to = -v * f;
            }
            for (to, v) in to[n..].iter_mut().zip(&rhs.1[j * rows..][..rows]) {
                *to = -v * f;
            }
        }
        let gpu = held.gpu(GPU0);
        host = turn_read!(
            gpu.stream()
                .upload(&mut part_mut(minus, 0, order * kb), host)?
        )?;
        *h_io = Some(host);
        for c in 0..kb {
            let mut b_c = part_mut(minus, c * order + n, rows);
            project(gpu, &roots, l, r, r, &mut b_c, overlap)?;
        }
        Ok(())
    }

    /// Brings the block `of`'s λ back after its `sweeps`: λ_c off the roots, λ down and scaled
    /// back into `into`, and each column's unreduced residual in the block solve's coordinates
    /// from `pcg`'s closing product.
    fn lambda_back(
        &mut self,
        held: &mut Held<'_>,
        call: &Call<'_>,
        of: Columns,
        sweeps: usize,
        into: &mut Lambda<'_>,
    ) -> Status {
        let &Call {
            n,
            r,
            l,
            rows,
            order,
            roots,
            weights,
            tolerances,
            ..
        } = call;
        let Columns {
            start,
            kb,
            least,
            stop,
        } = of;
        let scale = |j: usize| least / tolerances[start + j];
        let Tenants {
            solver,
            x,
            overlap,
            h_io,
            ..
        } = self;
        let gpu = held.gpu(GPU0);
        for c in 0..kb {
            let mut l_c = part_mut(x, c * order + n, rows);
            project(gpu, &roots, l, r, r, &mut l_c, overlap)?;
        }
        let mut host = home(h_io, "coupled solve's reads");
        host = turn_read!(gpu.stream().download(host, &part(x, 0, order * kb))?)?;
        for c in 0..kb {
            let (j, f) = (start + c, scale(c));
            let from = &host[c * order..][..order];
            for (to, v) in into.orbital[j * n..][..n].iter_mut().zip(&from[..n]) {
                *to = v / f;
            }
            for (to, v) in into.ci[j * rows..][..rows].iter_mut().zip(&from[n..]) {
                *to = v / f;
            }
        }
        host = turn_read!(gpu.stream().download(host, &solver.residual(kb))?)?;
        for c in 0..kb {
            let (j, f) = (start + c, scale(c));
            let from = &host[c * order..][..order];
            let orbital: f64 = from[..n].iter().map(|v| v * v).sum();
            let ci: f64 = (from[n..].chunks(l).zip(weights))
                .map(|(block, w)| block.iter().map(|v| v * v).sum::<f64>() / (2.0 * w).powi(2))
                .sum();
            let reported = into.residuals[j];
            into.residuals[j] = (orbital + ci).sqrt() / f;
            log::debug!(
                "the coupled solve: column {j}: {} products over {} sweeps of its block of \
                 {kb}, unreduced residual {:.3e} against {:.1e}, the energy's rows' {:.3e} \
                 against {:.1e}",
                into.products[j],
                sweeps,
                into.residuals[j],
                tolerances[j],
                reported / f,
                stop / f
            );
        }
        *h_io = Some(host);
        Ok(())
    }
}

/// The solve's extents with their 32-bit forms, the roots and their weights, the right-hand
/// sides and the columns' tolerances: what every stage reads.
struct Call<'c> {
    /// The packed pairs.
    n: usize,
    /// The roots.
    r: usize,
    /// A CI vector's length in the full layout.
    l: usize,
    /// `r l`, a column's CI rows.
    rows: usize,
    /// `n + rows`, a column.
    order: usize,
    ni: i32,
    ci: i32,
    ri: i32,
    li: i32,
    roots: Part<'c, f64>,
    weights: &'c [f64],
    rhs: (&'c [f64], &'c [f64]),
    tolerances: &'c [f64],
}

/// One block of columns: its first column, its count, its tightest tolerance and `pcg`'s
/// stop at it.
#[derive(Clone, Copy)]
struct Columns {
    start: usize,
    kb: usize,
    least: f64,
    stop: f64,
}

/// A product's tenants, lent beside the solver's for a block's `pcg`.
struct Product<'p, 'a> {
    x_o: &'p mut DeviceScratch<'a, f64>,
    y_o: &'p mut DeviceScratch<'a, f64>,
    x_c: &'p mut DeviceScratch<'a, f64>,
    y_c: &'p mut DeviceScratch<'a, f64>,
    overlap: &'p mut DeviceScratch<'a, f64>,
}

impl Product<'_, '_> {
    /// Applies the coupled operator to `ka` gathered columns of `input` into `output`.
    ///
    /// The CI input is projected off the roots before [`RelaxedHessian::apply_coupled`] and
    /// the CI rows after it, root r's taken at 2 w_r (the module's steps 1 and 2).
    fn coupled_product(
        &mut self,
        held: &mut Held<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
        call: &Call<'_>,
        ka: usize,
        input: &Part<'_, f64>,
        output: &mut PartMut<'_, f64>,
    ) -> Status {
        let &Call {
            n,
            r,
            l,
            rows,
            order,
            ni,
            ci,
            ri,
            li,
            roots,
            weights,
            ..
        } = call;
        let Product {
            x_o,
            y_o,
            x_c,
            y_c,
            overlap,
        } = self;
        let (x_o, y_o, x_c) = (&mut **x_o, &mut **y_o, &mut **x_c);
        let (y_c, overlap) = (&mut **y_c, &mut **overlap);
        // `ka` is at most the layout's k.
        let ki = as_i32(ka)?;
        // The active columns' x_o and x_c out of the gathered
        // ones, x_c off the roots.
        let gpu = held.gpu(GPU0);
        let mut xo = part_mut(x_o, 0, n * ka);
        gpu.stream().copy_2d(&mut xo, ci, input, ni, ci, ki)?;
        let from = part(input, n, ka * order - n);
        let mut xc = part_mut(x_c, 0, rows * ka);
        gpu.stream().copy_2d(&mut xc, ri, &from, ni, ri, ki)?;
        project(gpu, &roots, l, r, r * ka, &mut xc, overlap)?;
        relaxed.apply_coupled(
            held,
            ka,
            (&part(x_o, 0, n * ka), &part(x_c, 0, rows * ka), &[]),
            (
                &mut part_mut(y_o, 0, n * ka),
                &mut part_mut(y_c, 0, rows * ka),
                &mut [],
            ),
        )?;
        // The rows back into the gathered columns, the CI rows off
        // the roots, root r's at 2 w_r.
        let gpu = held.gpu(GPU0);
        project(
            gpu,
            &roots,
            l,
            r,
            r * ka,
            &mut part_mut(y_c, 0, rows * ka),
            overlap,
        )?;
        let yo = part(y_o, 0, n * ka);
        gpu.stream().copy_2d(output, ni, &yo, ci, ci, ki)?;
        for (root, w) in weights.iter().enumerate() {
            let from = part(y_c, root * l, ka * rows - root * l);
            gpu.geam(
                OP_N,
                OP_N,
                li,
                ki,
                2.0 * w,
                &from,
                ri,
                0.0,
                &from,
                ri,
                &mut part_mut(output, n + root * l, ka * order - n - root * l),
                ni,
            )?;
        }
        Ok(())
    }
}

/// `x ← x − C (Cᵀ x)`: the `v` CI vectors of `x`, each `l` long in the
/// full layout, off every root of C (`l × r`, column-major), the overlaps
/// (`r × v`) through `overlap`.
fn project(
    gpu: &GpuResources,
    c: &Part<'_, f64>,
    l: usize,
    r: usize,
    v: usize,
    x: &mut impl DeviceSliceMut<f64>,
    overlap: &mut DeviceScratch<'_, f64>,
) -> Status {
    // `Pcg::new`'s contracts held `v l`, at most `R L k`, within an i32.
    let (li, ri, vi) = (as_i32(l)?, as_i32(r)?, as_i32(v)?);
    let mut o = part_mut(overlap, 0, r * v);
    gpu.gemm(OP_T, OP_N, ri, vi, li, 1.0, c, li, &*x, li, 0.0, &mut o, ri)?;
    gpu.gemm(OP_N, OP_N, li, vi, ri, -1.0, c, li, &o, ri, 1.0, x, li)
}
