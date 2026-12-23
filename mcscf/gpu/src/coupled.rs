//! The coupled orbital–CI solve of the CP-CASSCF's equations, on gpu0:
//! the unreduced system `A λ = −b` over (λ_o, λ_c) by one
//! `fb_recipes::pcg` a column, its product
//! [`RelaxedHessian::apply_coupled`], which solves nothing, beside the
//! block solve ([`BlockTenants::solve`](crate::zvector::BlockTenants::solve)),
//! whose every product of H̃ solves the CI response inside it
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
//! 4. **The stop** is the column's tolerance t times `min(1, min_r 2 w_r)`
//!    on the residual in the energy's rows, so the unreduced residual in
//!    the block solve's coordinates, the CI rows over `2 w_r`, is at or
//!    under t: the one `Lambda` reports, from `pcg`'s closing product. No
//!    inner tolerance: the products are exact but for rounding.
//! 5. **The probe** is the block solve's ([`Tenants::probe`](crate::zvector::Tenants::probe)),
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
//! one column or more).

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_recipes::pcg::{Pcg, Solver};

use crate::relaxed_hessian::RelaxedHessian;
use crate::zvector::{self, Lambda, rotating_pairs};
use crate::{OP_N, OP_T, home};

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
    pcg: Pcg,
    probe: zvector::Spans,
    rhs: Span<f64>,
    x: Span<f64>,
    inverse: Span<f64>,
    x_c: Span<f64>,
    y_c: Span<f64>,
    overlap: Span<f64>,
    h_io: Span<f64>,
}

/// The coupled solve's tenants carved from a lease for one body
/// ([`Spans::carve`]): it solves column after column in them.
pub struct Tenants<'a> {
    count: usize,
    roots: usize,
    full: usize,
    solver: Solver<'a>,
    /// The probe's, the block solve's own tenants.
    probe: zvector::Tenants<'a>,
    /// −b and λ, the pairs then the CI rows, and the preconditioner.
    rhs: DeviceScratch<'a, f64>,
    x: DeviceScratch<'a, f64>,
    inverse: DeviceScratch<'a, f64>,
    /// A product's projected CI input and its CI rows, and the
    /// projection's overlaps.
    x_c: DeviceScratch<'a, f64>,
    y_c: DeviceScratch<'a, f64>,
    overlap: DeviceScratch<'a, f64>,
    h_io: Option<PinnedScratch<'a, f64>>,
}

impl Spans {
    /// The tenants after what `device` and `pinned` already hold, for
    /// `count` packed pairs and `n_roots` roots whose CI vectors are `full`
    /// long in the full layout, the order `n = count + R L`: on gpu0 −b, λ
    /// and the preconditioner (n each), a product's CI input and rows
    /// (`R L` each) and the overlaps (R²), then [`Pcg::new`]'s at order n
    /// and one column and the probe's ([`zvector::Spans::new`]); pinned,
    /// the reads' host end (n).
    #[debug_requires(
        le!(1, count) && le!(1, n_roots) && le!(1, full),
        "a pair, a root and a determinant"
    )]
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        (count, n_roots, full): (usize, usize, usize),
    ) -> Spans {
        let rows = n_roots * full;
        let order = count + rows;
        Spans {
            count,
            roots: n_roots,
            full,
            rhs: device.span(order),
            x: device.span(order),
            inverse: device.span(order),
            x_c: device.span(rows),
            y_c: device.span(rows),
            overlap: device.span(n_roots * n_roots),
            h_io: pinned.span(order),
            pcg: Pcg::new(device, pinned, order, 1),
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
            solver: self.pcg.carve(scratch),
            probe: self.probe.carve(scratch),
            rhs: dev(self.rhs),
            x: dev(self.x),
            inverse: dev(self.inverse),
            x_c: dev(self.x_c),
            y_c: dev(self.y_c),
            overlap: dev(self.overlap),
            h_io: Some(scratch.pinned(GPU0, self.h_io)),
        }
    }
}

impl Tenants<'_> {
    /// λ for the columns of `rhs` (the module's steps), on `relaxed`, H̃
    /// at the weights it was built at, over `roots` (on gpu0, the full
    /// layout side by side) at `energies`, with `diagonal` H's diagonal
    /// over the pairs and `ci_diagonal` diag(H₀) over the full layout,
    /// each column to its unreduced residual at or under `tolerance`.
    /// `rhs` is the energy's rows, as the block solve takes them: the pairs
    /// (`count` a column) and each root's CI rows (`R L` a column). Into
    /// `into`'s stacks, which hold no rotation; the probe's ρ back (the
    /// module's step 5).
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
    #[debug_requires(tolerance > 0.0, "a positive tolerance")]
    #[allow(
        clippy::too_many_arguments,
        reason = "the system, the point's roots and diagonals, its stop and its results"
    )]
    #[allow(clippy::too_many_lines, reason = "the solve, column by column")]
    pub fn solve(
        &mut self,
        held: &mut Held<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
        rhs: (&[f64], &[f64]),
        (roots, energies): (&Part<'_, f64>, &[f64]),
        (diagonal, ci_diagonal): (&[f64], &[f64]),
        tolerance: f64,
        into: &mut Lambda<'_>,
    ) -> Result<f64> {
        let weights: &[f64] = relaxed.weights;
        if rotating_pairs(weights).any(|r| r) {
            return Err(Error::config(format!(
                "mcscf: the coupled solve takes no rotation rows, and the weights {weights:?} \
                 rotate a pair: the block solve takes them"
            )));
        }
        let rho = self.probe.probe(held, relaxed, diagonal, tolerance)?;
        let Tenants {
            count,
            roots: r,
            full,
            solver,
            rhs: minus,
            x,
            inverse,
            x_c,
            y_c,
            overlap,
            h_io,
            ..
        } = self;
        let (n, r, l) = (*count, *r, *full);
        let rows = r * l;
        let order = n + rows;
        // `Pcg::new`'s contracts held the order within an i32.
        let li = l as i32;
        let roots = part(roots, 0, rows);
        let stop = tolerance * weights.iter().fold(1.0_f64, |s, w| s.min(2.0 * w));

        // The preconditioner (the module's step 3).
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

        for j in 0..into.products.len() {
            // −b up, its CI rows off the roots.
            let mut host = home(h_io, "coupled solve's reads");
            for (to, v) in host[..n].iter_mut().zip(&rhs.0[j * n..][..n]) {
                *to = -v;
            }
            for (to, v) in host[n..order].iter_mut().zip(&rhs.1[j * rows..][..rows]) {
                *to = -v;
            }
            let gpu = held.gpu(GPU0);
            host = turn_read!(gpu.stream().upload(&mut part_mut(minus, 0, order), host)?)?;
            *h_io = Some(host);
            project(gpu, &roots, (l, r), &mut part_mut(minus, n, rows), overlap)?;

            let mut op = |held: &mut Held<'_>,
                          _: &[usize],
                          input: &Part<'_, f64>,
                          output: &mut PartMut<'_, f64>,
                          _: bool| {
                let gpu = held.gpu(GPU0);
                let mut projected = part_mut(x_c, 0, rows);
                gpu.stream()
                    .copy_device(&mut projected, &part(input, n, rows))?;
                project(gpu, &roots, (l, r), &mut projected, overlap)?;
                let (mut y_o, mut tail) = split_at_mut(output, n);
                relaxed.apply_coupled(
                    held,
                    1,
                    (&part(input, 0, n), &part(x_c, 0, rows), &[]),
                    (&mut y_o, &mut part_mut(y_c, 0, rows), &mut []),
                )?;
                // The CI rows off the roots, root r's at 2 w_r.
                let gpu = held.gpu(GPU0);
                project(gpu, &roots, (l, r), &mut part_mut(y_c, 0, rows), overlap)?;
                for (root, w) in weights.iter().enumerate() {
                    let from = part(y_c, root * l, l);
                    gpu.geam(
                        OP_N,
                        OP_N,
                        li,
                        1,
                        2.0 * w,
                        &from,
                        li,
                        0.0,
                        &from,
                        li,
                        &mut part_mut(&mut tail, root * l, l),
                        li,
                    )?;
                }
                Ok(())
            };
            let mut residual = [0.0];
            let (sweeps, _) = solver.solve(
                held,
                STEP,
                (&part(minus, 0, order), inverse),
                &mut part_mut(x, 0, order),
                (stop, MAX_SWEEPS, false),
                &mut residual,
                &mut op,
            )?;

            // λ_c off the roots, λ down, and the unreduced residual in the
            // block solve's coordinates from `pcg`'s closing product.
            let gpu = held.gpu(GPU0);
            project(gpu, &roots, (l, r), &mut part_mut(x, n, rows), overlap)?;
            let mut host = home(h_io, "coupled solve's reads");
            host = turn_read!(gpu.stream().download(host, &part(x, 0, order))?)?;
            into.orbital[j * n..][..n].copy_from_slice(&host[..n]);
            into.ci[j * rows..][..rows].copy_from_slice(&host[n..order]);
            host = turn_read!(gpu.stream().download(host, &solver.residual(1))?)?;
            let orbital: f64 = host[..n].iter().map(|v| v * v).sum();
            let ci: f64 = (host[n..order].chunks(l).zip(weights))
                .map(|(block, w)| block.iter().map(|v| v * v).sum::<f64>() / (2.0 * w).powi(2))
                .sum();
            *h_io = Some(host);
            into.products[j] = sweeps + 1;
            into.residuals[j] = (orbital + ci).sqrt();
            log::debug!(
                "the coupled solve: column {j}: {} products, unreduced residual {:.3e} against \
                 {tolerance:.1e}, the energy's rows' {:.3e} against {stop:.1e}",
                sweeps + 1,
                into.residuals[j],
                residual[0]
            );
        }
        Ok(rho)
    }
}

/// `x ← x − C (Cᵀ x)`: the `r` CI vectors of `x`, each `l` long in the full
/// layout, off every root of C (`l × r`, column-major), the overlaps
/// through `overlap`.
fn project(
    gpu: &GpuResources,
    c: &Part<'_, f64>,
    (l, r): (usize, usize),
    x: &mut impl DeviceSliceMut<f64>,
    overlap: &mut DeviceScratch<'_, f64>,
) -> Status {
    // `Pcg::new`'s contracts held `r l` within an i32.
    let (li, ri) = (l as i32, r as i32);
    let mut o = part_mut(overlap, 0, r * r);
    gpu.gemm(OP_T, OP_N, ri, ri, li, 1.0, c, li, &*x, li, 0.0, &mut o, ri)?;
    gpu.gemm(OP_N, OP_N, li, ri, ri, -1.0, c, li, &o, ri, 1.0, x, li)
}
