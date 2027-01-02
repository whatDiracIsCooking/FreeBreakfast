//! One probe column a point, the three Z-vectors after it (#4798).
//!
//! The block solve's steps 3 to 5 (`mcscf/gpu/src/zvector.rs`, "The block
//! solve"), and its refinement (step 6) on the unreduced residual,
//! reassembled from the public pieces: w by `RelaxedHessian::respond`,
//! H_oc w by `apply_coupled` at x_o = 0, `fb_recipes::pcg` on H̃'s product
//! preconditioned by `1 / diag(H)`, λ_c by `RelaxedHessian::delta` plus w,
//! and the unreduced equations by one `apply_coupled` at λ. The probe
//! column (`zvector::Tenants::probe`) is taken **once a point**, before
//! the three columns; its first product harvests the CI response's
//! deflation vectors, and nothing after it harvests again, so the three
//! columns all solve on the probe's.
//!
//! What the public API does not reach, and so is not here: H̃'s relaxed
//! products (`RelaxedHessian::relax`, the module's "Inexact products")
//! and the inner responses' bound (`RelaxedHessian::bound`), both
//! crate-private. Every product here runs at H̃'s fixed response
//! tolerance, `response_tolerance_for` the tightest column's, which is
//! 1e-10, the floor, at every point here. The baseline's products relax.
//!
//! The point step is the harness's (`crate::PointS`), its body copied up
//! to H̃, then the baseline's three calls and this module's on the same
//! H̃ in one process. `solved` holds seven: the baseline's three, the
//! probe, and the three columns here; `residuals` six, the baseline's
//! three then these.

use std::sync::Arc;
use std::time::Instant;

use fb_basis::molecule::nuclear_repulsion_energy;
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceScratch, Kind, Layout, Lease, Ledger, PinnedScratch, Span,
};
use fb_core_gpu::device::{
    DeviceSlice, Part, PartMut, part, part_mut, sync_meter,
    wwr_blas_operation::WWR_BLAS_OP_N as OP_N,
};
use fb_core_gpu::flow::{
    Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager, PassSize};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::{Block, Hessian};
use fb_mcscf::nac;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::{RelaxedHessian, Response, ResponseCounts};
use fb_mcscf::zvector::{self, BlockSpans, response_tolerance_for, rotating_pairs};
use fb_recipes::LinearOperator;
use fb_recipes::pcg::{Pcg, Solver};

use crate::{
    Column, EriS, Point, PointOutput, PointS, RING, Residual, Results, Run, SEEDS, Shared, Solved,
    TOLERANCE, Tables, baseline, ci_rows, download, norm, probe_products, random, unreduced,
    upload,
};

/// The most products of H̃ a column takes, its refinements' among them
/// (`fb_mcscf::zvector`'s, private there).
const MAX_PRODUCTS: usize = 200;
/// A pair whose diag(H) is under this is left unscaled by the
/// preconditioner (`fb_mcscf::zvector`'s).
const DIAGONAL_FLOOR: f64 = 1e-8;
/// The share of the tolerance w's solve and H̃'s stop at
/// (`fb_mcscf::zvector`'s `UNREDUCED_SHARE`): the unreduced residual adds
/// the two in quadrature.
const SHARE: f64 = 0.5;
/// An unreduced residual above this is refused (`fb_mcscf::zvector`'s).
const CEILING: f64 = 1e-6;
/// The refinements past the first pass, at most (`fb_mcscf::zvector`'s).
const REFINEMENTS: usize = 3;

/// The module's tenants past the harness's, for blocks of at most k
/// columns: the probe's (`zvector::Spans`), a `pcg` over the pairs for k
/// columns, over the pairs b, −b̃, λ_o, zeros, a product's rows and the
/// preconditioner (`n k` each), over the CI rows −y, w, λ_c and a
/// product's rows (`L R k` each), and a host end.
pub(crate) struct Spans {
    k: usize,
    probe: zvector::Spans,
    pcg: Pcg,
    orbital: [Span<f64>; 6],
    ci: [Span<f64>; 4],
    h_io: Span<f64>,
}

/// [`Spans`] carved for the body.
pub(crate) struct Tenants<'a> {
    k: usize,
    probe: zvector::Tenants<'a>,
    solver: Solver<'a>,
    orbital: [DeviceScratch<'a, f64>; 6],
    ci: [DeviceScratch<'a, f64>; 4],
    h_io: Option<PinnedScratch<'a, f64>>,
}

impl Spans {
    pub(crate) fn carve<'a>(self, lease: &'a Lease<'_>) -> Tenants<'a> {
        let dev = |span| lease.device(0, span);
        Tenants {
            k: self.k,
            probe: self.probe.carve(lease),
            solver: self.pcg.carve(lease),
            orbital: self.orbital.map(dev),
            ci: self.ci.map(dev),
            h_io: Some(lease.pinned(0, self.h_io)),
        }
    }
}

/// The point step's layouts at blocks of k columns: the harness's tables,
/// H̃'s response at k columns and the baseline's block spans, H's block of
/// k columns where k is over 1 (`Hessian::block`), and this module's
/// [`Spans`] at k.
pub(crate) struct Laid {
    pub(crate) layouts: (Tables, Response, BlockSpans),
    pub(crate) block: Option<Block>,
    pub(crate) spans: Spans,
}

/// The harness's layouts with H̃'s response at `k` columns, into `device`
/// and `pinned`.
fn harness(
    s: &Shared,
    k: usize,
    device: &mut Layout,
    pinned: &mut Layout,
) -> Result<(Tables, Response, BlockSpans)> {
    let (m, nc, a) = s.point.space;
    let count = Pairs::new(m, nc, a)?.count();
    let dim = s.alpha.count() * s.beta.count();
    let roots = s.point.weights.len();
    let tables = Tables::new(device, s)?;
    let response = Response::new(
        device,
        pinned,
        &tables.sigmas.0,
        (&s.alpha, &s.beta),
        (m, nc, a),
        (roots, k),
    )
    .deflating(device, pinned);
    let block = BlockSpans::new(device, pinned, (count, roots, dim), 1);
    Ok((tables, response, block))
}

/// The point step's scratch at blocks of `k` columns ([`Laid`]): the
/// harness's bytes (device, pinned), as `PointS` lays them at k = 1, the
/// layouts, and the whole's bytes. At k = 1 the layouts are the
/// harness's, then the spans after them.
#[allow(clippy::type_complexity, reason = "two byte counts and the layouts")]
pub(crate) fn laid(s: &Shared, k: usize) -> Result<((usize, usize), Laid, (usize, usize))> {
    let (m, nc, a) = s.point.space;
    let count = Pairs::new(m, nc, a)?.count();
    let rows = s.alpha.count() * s.beta.count() * s.point.weights.len();
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _ = harness(s, 1, &mut device, &mut pinned)?;
    let base = (device.bytes(), pinned.bytes());
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let layouts = harness(s, k, &mut device, &mut pinned)?;
    let block = (k > 1).then(|| Block::new(&mut device, (s.dims.n_ao, m, nc, a), k));
    let spans = Spans {
        k,
        probe: zvector::Spans::new(&mut device, &mut pinned, count, s.point.weights.len()),
        pcg: Pcg::new(&mut device, &mut pinned, count, k),
        orbital: [(); 6].map(|()| device.span(count * k)),
        ci: [(); 4].map(|()| device.span(rows * k)),
        h_io: pinned.span(count.max(rows) * k),
    };
    let laid = Laid {
        layouts,
        block,
        spans,
    };
    Ok((base, laid, (device.bytes(), pinned.bytes())))
}

/// `len` of `device` down through the host end `host`.
fn read<'a>(
    held: &mut Held<'_>,
    device: &impl DeviceSlice<f64>,
    len: usize,
    host: PinnedScratch<'a, f64>,
) -> Result<(Vec<f64>, PinnedScratch<'a, f64>)> {
    let host = held
        .gpu(0)
        .stream()
        .download(host, &part(device, 0, len))?
        .sync()?;
    Ok((host[..len].to_vec(), host))
}

/// What a call cost, from the meters at its start.
pub(crate) struct Meter {
    counts: ResponseCounts,
    passes: usize,
    waits: u64,
    start: Instant,
}

impl Meter {
    pub(crate) fn start(relaxed: &RelaxedHessian<'_, '_>, manager: &EriManager) -> Meter {
        Meter {
            counts: relaxed.counts(),
            passes: manager.passes(),
            waits: sync_meter().0,
            start: Instant::now(),
        }
    }

    pub(crate) fn read(
        self,
        relaxed: &RelaxedHessian<'_, '_>,
        manager: &EriManager,
        into: &mut Solved,
    ) {
        into.seconds = self.start.elapsed().as_secs_f64();
        into.waits = sync_meter().0 - self.waits;
        into.passes = manager.passes() - self.passes;
        let (now, was) = (relaxed.counts(), self.counts);
        into.counts = ResponseCounts {
            columns: now.columns - was.columns,
            solves: now.solves - was.solves,
            sweeps: now.sweeps - was.sweeps,
            most_sweeps: now.most_sweeps,
            solve_sigmas: now.solve_sigmas - was.solve_sigmas,
            derivative_sigmas: now.derivative_sigmas - was.derivative_sigmas,
        };
    }
}

/// Each product of H̃ a solve made: its columns, and the J/K passes it
/// took.
pub type Products = Vec<(usize, usize)>;

/// The probe column once on `relaxed` (H̃ at equal `weights`) with
/// `diagonal` H's over the pairs, to `tightest`: its costs, `products` its
/// products, `rho` its Rayleigh quotient. Then the preconditioner
/// `1 / diag(H)` and the zeros up, for the solves after it.
///
/// # Errors
/// `InvalidConfig` at unequal weights; the probe's `Divergence` for a
/// singular H̃; an upload's failure.
///
/// # Panics
/// If an earlier read through the tenants failed.
pub(crate) fn probe(
    tenants: &mut Tenants<'_>,
    held: &mut Held<'_>,
    relaxed: &mut RelaxedHessian<'_, '_>,
    manager: &EriManager,
    (diagonal, tightest): (&[f64], f64),
    weights: &[f64],
) -> Result<Solved> {
    if rotating_pairs(weights).any(|p| p) {
        return Err(Error::config(
            "shared_probe: the prototype is at equal weights, with no rotation rows",
        ));
    }
    let mut probed = Solved::default();
    crate::PROBE_LINES.lock().unwrap().clear();
    let meter = Meter::start(relaxed, manager);
    probed.rho = tenants.probe.probe(held, relaxed, diagonal, tightest)?;
    meter.read(relaxed, manager, &mut probed);
    probed.probe = probe_products()?;
    probed.products = probed.probe;

    let [_, _, _, zeros, _, inverse] = &mut tenants.orbital;
    let n = diagonal.len();
    let mut host = tenants.h_io.take().expect("the host end is home");
    for (to, d) in host.iter_mut().zip(diagonal) {
        *to = if *d > DIAGONAL_FLOOR { 1.0 / d } else { 1.0 };
    }
    host = held
        .gpu(0)
        .stream()
        .upload(&mut part_mut(inverse, 0, n), host)?
        .sync()?;
    held.gpu(0).stream().zero(zeros)?;
    tenants.h_io = Some(host);
    Ok(probed)
}

/// Each of `columns` solved alone after [`probe`], one call a column
/// ([`together`] at k = 1), each with its call's costs and `rho`: #4798's
/// three calls. And every product's columns and J/K passes.
///
/// # Errors
/// [`together`]'s.
///
/// # Panics
/// If an earlier read through the tenants failed.
pub(crate) fn one_at_a_time(
    tenants: &mut Tenants<'_>,
    held: &mut Held<'_>,
    relaxed: &mut RelaxedHessian<'_, '_>,
    manager: &EriManager,
    (columns, rho): (&[Column], f64),
    weights: &[f64],
) -> Result<(Vec<Solved>, Products)> {
    let (mut out, mut products) = (Vec::with_capacity(columns.len()), Vec::new());
    for column in columns {
        let meter = Meter::start(relaxed, manager);
        let (solved, made) = together(
            tenants,
            held,
            relaxed,
            manager,
            std::slice::from_ref(column),
            weights,
        )?;
        let mut solved = solved.into_iter().next().expect("one column");
        meter.read(relaxed, manager, &mut solved);
        solved.rho = rho;
        out.push(solved);
        products.extend(made);
    }
    Ok((out, products))
}

/// The probe column once, then each of `columns` solved after it, one at
/// a time, on `relaxed` (H̃ at equal `weights`) with `diagonal` H's over
/// the pairs: the probe's costs first, then a column's each ([`probe`],
/// [`one_at_a_time`]).
///
/// # Errors
/// [`probe`]'s and [`together`]'s.
///
/// # Panics
/// If an earlier read through the tenants failed.
pub(crate) fn probed(
    tenants: &mut Tenants<'_>,
    held: &mut Held<'_>,
    relaxed: &mut RelaxedHessian<'_, '_>,
    manager: &EriManager,
    (columns, diagonal): (&[Column], &[f64]),
    weights: &[f64],
) -> Result<Vec<Solved>> {
    let tightest = columns.iter().map(|c| c.tolerance).fold(1.0, f64::min);
    let probed = probe(
        tenants,
        held,
        relaxed,
        manager,
        (diagonal, tightest),
        weights,
    )?;
    let rho = probed.rho;
    let mut out = vec![probed];
    let (solved, _) = one_at_a_time(tenants, held, relaxed, manager, (columns, rho), weights)?;
    out.extend(solved);
    Ok(out)
}

/// `columns`, at most the tenants' k, solved in one block after
/// [`probe`]: the block solve's steps 3 to 5 over the columns side by
/// side, one `respond`, one `apply_coupled` and one lockstep `pcg` on H̃'s
/// block product, a column's own recurrence each. Each column stops at
/// its own tolerance: column j's right-hand side is scaled by `t / t_j`,
/// t the block's tightest and t_j its own, so `pcg`'s one stop `t / 2` is
/// `t_j / 2` on the column, and its λ is scaled back. A converged column
/// leaves the block's products. Then each column is refined on its
/// unreduced residual at most three times while that is above its
/// tolerance, the columns still above it a block again. Back: a column's
/// λ, its own unreduced residual and its products of H̃ (a block product
/// counts one a column it holds); and every product's columns and J/K
/// passes. At k = 1 it is #4798's column.
///
/// # Errors
/// `pcg`'s; a column's unreduced residual above 1e-6 as a `Divergence`;
/// a product's, an upload's or a download's failure.
///
/// # Panics
/// If an earlier read through the tenants failed, or `columns` is more
/// than the tenants' k.
#[allow(clippy::too_many_lines, reason = "the solve, step by step")]
pub(crate) fn together(
    tenants: &mut Tenants<'_>,
    held: &mut Held<'_>,
    relaxed: &mut RelaxedHessian<'_, '_>,
    manager: &EriManager,
    columns: &[Column],
    weights: &[f64],
) -> Result<(Vec<Solved>, Products)> {
    assert!(
        columns.len() <= tenants.k,
        "together: {} columns past the tenants' k = {}",
        columns.len(),
        tenants.k
    );
    let Tenants {
        solver,
        orbital,
        ci,
        h_io,
        ..
    } = tenants;
    let [b, minus, lambda_o, zeros, y_o, inverse] = orbital;
    let [minus_y, w, lambda_c, y_c] = ci;
    let n = columns.first().map_or(0, |c| c.orbital.len());
    let l = columns.first().map_or(0, |c| c.ci.len());
    let r = weights.len();
    let dim = l / r;
    let tightest = columns.iter().map(|c| c.tolerance).fold(1.0, f64::min);
    // Column j's right-hand side at t / t_j: 1 for the tightest.
    let scale: Vec<f64> = columns.iter().map(|c| tightest / c.tolerance).collect();
    let scaled = scale.iter().any(|s| *s != 1.0);
    let mut solved: Vec<Solved> = (columns.iter())
        .map(|_| Solved {
            orbital: vec![0.0; n],
            ci: vec![0.0; l],
            ..Solved::default()
        })
        .collect();
    // A pass's rows in the energy's: the column's, then its residual's.
    let mut rows: Vec<(Vec<f64>, Vec<f64>)> = (columns.iter())
        .map(|c| (c.orbital.clone(), c.ci.clone()))
        .collect();
    let mut products = vec![0; columns.len()];
    let mut made = Vec::new();
    let mut along = vec![0.0; r * r];
    let mut active: Vec<usize> = (0..columns.len()).collect();
    for pass in 0..=REFINEMENTS {
        if active.is_empty() {
            break;
        }
        let k = active.len();
        // `Pcg::new`'s contracts held n k and the rows k within an i32.
        let (ni, li, ki) = (n as i32, l as i32, k as i32);

        // b and −y = −b_c,r / (2 w_r) up, each column at its scale.
        let mut host = h_io.take().expect("the host end is home");
        for (j, &c) in active.iter().enumerate() {
            for (to, v) in host[j * n..][..n].iter_mut().zip(&rows[c].0) {
                *to = v * scale[c];
            }
        }
        host = held
            .gpu(0)
            .stream()
            .upload(&mut part_mut(b, 0, n * k), host)?
            .sync()?;
        for (j, &c) in active.iter().enumerate() {
            let to = &mut host[j * l..][..l];
            for (at, (to, v)) in to.iter_mut().zip(&rows[c].1).enumerate() {
                *to = -v / (2.0 * weights[at / dim]) * scale[c];
            }
        }
        host = held
            .gpu(0)
            .stream()
            .upload(&mut part_mut(minus_y, 0, l * k), host)?
            .sync()?;
        *h_io = Some(host);

        // w = −(H₀ − E_r)⁻¹ P y_r, and H_oc w by one coupled product at
        // x_o = 0, with no J/K call.
        let any_ci = active.iter().any(|&c| rows[c].1.iter().any(|v| *v != 0.0));
        if any_ci {
            relaxed.respond(
                held,
                k,
                &part(minus_y, 0, l * k),
                &mut part_mut(w, 0, l * k),
                SHARE * tightest,
            )?;
            relaxed.apply_coupled(
                held,
                k,
                (&part(zeros, 0, n * k), &part(w, 0, l * k), &[]),
                (
                    &mut part_mut(y_o, 0, n * k),
                    &mut part_mut(y_c, 0, l * k),
                    &mut [],
                ),
            )?;
        } else {
            held.gpu(0).stream().zero(&mut part_mut(w, 0, l * k))?;
            held.gpu(0).stream().zero(&mut part_mut(y_o, 0, n * k))?;
        }
        // −b̃ = −(b + H_oc w).
        held.gpu(0).geam(
            OP_N,
            OP_N,
            ni,
            ki,
            -1.0,
            &part(b, 0, n * k),
            ni,
            -1.0,
            &part(y_o, 0, n * k),
            ni,
            &mut part_mut(minus, 0, n * k),
            ni,
        )?;

        // H̃ λ_o = −b̃ to half the tightest tolerance, its products counted
        // a column and their J/K passes a product.
        let most = active.iter().map(|&c| products[c]).max().unwrap_or(0);
        let left = MAX_PRODUCTS.saturating_sub(most);
        let mut residual = vec![0.0; k];
        let mut counted = |held: &mut Held<'_>,
                           block: &[usize],
                           input: &Part<'_, f64>,
                           output: &mut PartMut<'_, f64>,
                           fp32: bool|
         -> Status {
            for &j in block {
                products[active[j]] += 1;
            }
            let passes = manager.passes();
            relaxed.apply(held, block, input, output, fp32)?;
            made.push((block.len(), manager.passes() - passes));
            Ok(())
        };
        solver.solve(
            held,
            "shared_probe's column",
            (&part(minus, 0, n * k), &*inverse),
            &mut part_mut(lambda_o, 0, n * k),
            (SHARE * tightest, left, false),
            &mut residual,
            &mut counted,
        )?;

        // λ_c = δ + w: the last product was at every column's λ_o.
        for j in 0..k {
            relaxed.delta(held, j, &mut part_mut(y_c, j * l, l), &mut along)?;
        }
        held.gpu(0).geam(
            OP_N,
            OP_N,
            li,
            ki,
            1.0,
            &part(y_c, 0, l * k),
            li,
            1.0,
            &part(w, 0, l * k),
            li,
            &mut part_mut(lambda_c, 0, l * k),
            li,
        )?;

        // This pass's λ down, scaled back and onto the column's; the whole
        // λ back up after a refinement or a scale.
        let host = h_io.take().expect("the host end is home");
        let (pass_o, host) = read(held, lambda_o, n * k, host)?;
        let (pass_c, mut host) = read(held, lambda_c, l * k, host)?;
        for (j, &c) in active.iter().enumerate() {
            for (to, v) in solved[c].orbital.iter_mut().zip(&pass_o[j * n..][..n]) {
                *to += v / scale[c];
            }
            for (to, v) in solved[c].ci.iter_mut().zip(&pass_c[j * l..][..l]) {
                *to += v / scale[c];
            }
        }
        if pass > 0 || scaled {
            for (j, &c) in active.iter().enumerate() {
                host[j * n..][..n].copy_from_slice(&solved[c].orbital);
            }
            host = held
                .gpu(0)
                .stream()
                .upload(&mut part_mut(lambda_o, 0, n * k), host)?
                .sync()?;
            for (j, &c) in active.iter().enumerate() {
                host[j * l..][..l].copy_from_slice(&solved[c].ci);
            }
            host = held
                .gpu(0)
                .stream()
                .upload(&mut part_mut(lambda_c, 0, l * k), host)?
                .sync()?;
        }

        // The unreduced equations at λ: one coupled product, then
        // A λ + b in the solve's coordinates, a column each.
        relaxed.apply_coupled(
            held,
            k,
            (&part(lambda_o, 0, n * k), &part(lambda_c, 0, l * k), &[]),
            (
                &mut part_mut(y_o, 0, n * k),
                &mut part_mut(y_c, 0, l * k),
                &mut [],
            ),
        )?;
        let (r_o, host) = read(held, y_o, n * k, host)?;
        let (r_c, host) = read(held, y_c, l * k, host)?;
        *h_io = Some(host);
        for (j, &c) in active.iter().enumerate() {
            let column = &columns[c];
            let b_o: Vec<f64> = (r_o[j * n..][..n].iter().zip(&column.orbital))
                .map(|(y, b)| y + b)
                .collect();
            let b_c: Vec<f64> = (r_c[j * l..][..l].iter().zip(&column.ci).enumerate())
                .map(|(at, (y, b))| {
                    let twice = 2.0 * weights[at / dim];
                    (y + b / twice) * twice
                })
                .collect();
            let unreduced_ci: f64 = (b_c.iter().enumerate())
                .map(|(at, v)| (v / (2.0 * weights[at / dim])).powi(2))
                .sum();
            let total = (norm(&b_o).powi(2) + unreduced_ci).sqrt();
            log::debug!(
                "shared_probe: {} pass {pass}: unreduced residual {total:.3e} after {} \
                 products, H̃'s {:.3e}",
                column.name,
                products[c],
                residual[j] / scale[c]
            );
            solved[c].reported = total;
            if total.is_nan() || total > CEILING {
                return Err(Error::divergence(format!(
                    "shared_probe: {}: its unreduced residual {total:.3e} is above {CEILING:.0e}",
                    column.name
                )));
            }
            rows[c] = (b_o, b_c);
        }
        active.retain(|&c| solved[c].reported > columns[c].tolerance);
    }
    for (solved, products) in solved.iter_mut().zip(products) {
        solved.products = products;
    }
    Ok((solved, made))
}

/// The harness's point step with this module's solves after the
/// baseline's, on the same H̃.
#[derive(Clone, Copy)]
struct SharedS;

impl Step<Run> for SharedS {
    const NAME: &'static str = "shared_probe";
    type Output = PointOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<PointOutput> {
        &bus.point
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (m, nc, a) = s.point.space;
        let integrals = EriManager::active_space_least(&s.dims, (m, a), RING);
        let pass = EriManager::jk_least(&s.dims, (Some(nc + a), 1), PassSize::new(2, RING));
        on.bytes(EriS, integrals.0.max(pass.0), integrals.1.max(pass.1));
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<PointOutput> {
        let out = <PointS as Step<Run>>::mem_budget(s, budget)?;
        let (base, _, whole) = laid(s, 1)?;
        budget.scratch(0, Kind::Device, whole.0 - base.0);
        budget.scratch(0, Kind::Pinned, whole.1 - base.1);
        Ok(out)
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the harness's point, then the solves"
    )]
    fn compute(
        out: &mut PointOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        // The harness's `PointS::compute`, to H̃.
        let s = view.shared();
        let p = &s.point;
        let (tables, response, block) = out.layouts.take().expect("laid out once");
        let mut t = tables.carve(lease, s);
        let (n, (m, nc, a)) = (s.dims.n_ao, p.space);
        let count = Pairs::new(m, nc, a)?.count();
        let dim = s.alpha.count() * s.beta.count();
        let roots = p.weights.len();
        let rows = dim * roots;
        let manager = &view.read(EriS).manager;
        let (passes0, start) = (manager.passes(), Instant::now());
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut t.sets.0, &s.alpha), (&mut t.sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        staging = upload(held, &p.c, &mut out.c, staging)?;
        staging = upload(held, &p.ci, &mut out.roots, staging)?;

        // H₀ at the point's orbitals.
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(&mut out.h_eff, 0, a * a),
            eri: part_mut(&mut out.eri, 0, a.pow(4)),
            ppaa: part_mut(&mut out.ppaa, 0, m * m * a * a),
            papa: part_mut(&mut out.papa, 0, m * m * a * a),
        };
        let e_core = manager.active_space(
            &s.dims,
            &s.basis,
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
            (nc, a),
            s.e_nuc,
            (&mut t.work, &mut out.slab),
            &mut into,
        )?;
        let (h_eff, back) = download(held, &into.h_eff, a * a, staging)?;
        let (eri, back) = download(held, &into.eri, a.pow(4), back)?;
        staging = t
            .sigma
            .set_integrals(held.gpu(0).stream(), e_core, &h_eff, &eri, back)?
            .sync()?;

        // g_1 at root 1's RDMs, g^(01) at the pair's symmetrized transition
        // RDMs, then the Fock at the weighted RDMs, H's.
        let mut one_hot = vec![0.0; roots];
        one_hot[1] = 1.0;
        let len = out.rdm_scratch.len();
        for what in 0..3 {
            let gpu = held.gpu(0);
            let (gamma, gamma2) = (
                &mut part_mut(&mut out.gamma, 0, a * a),
                &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
            );
            let scratch = &mut part_mut(&mut out.rdm_scratch, 0, len);
            let vectors = part(&out.roots, 0, rows);
            match what {
                0 => rdm::rdm12(
                    gpu,
                    (&t.sets.0, &t.sets.1),
                    CiLayout::Full,
                    &one_hot,
                    &vectors,
                    gamma,
                    gamma2,
                    scratch,
                ),
                1 => rdm::trans_rdm12(
                    gpu,
                    (&t.sets.0, &t.sets.1),
                    CiLayout::Full,
                    &part(&out.roots, 0, dim),
                    &part(&out.roots, dim, dim),
                    gamma,
                    gamma2,
                    scratch,
                ),
                _ => rdm::rdm12(
                    gpu,
                    (&t.sets.0, &t.sets.1),
                    CiLayout::Full,
                    &p.weights,
                    &vectors,
                    gamma,
                    gamma2,
                    scratch,
                ),
            }?;
            let [inactive, active, generalized, gradient] = &mut out.matrices;
            let mut matrices = Matrices {
                inactive: part_mut(inactive, 0, m * m),
                active: part_mut(active, 0, m * m),
                generalized: part_mut(generalized, 0, m * m),
                gradient: part_mut(gradient, 0, count),
            };
            (_, staging) = fock::build(
                manager,
                (&s.dims, &s.basis),
                held,
                (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                (nc, a),
                (e_core, &into),
                (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
                (&mut out.fock_scratch, staging),
                &mut matrices,
            )?;
            let gpu = held.gpu(0);
            match what {
                0 => gpu.stream().copy_device(
                    &mut part_mut(&mut out.gradients, 0, count),
                    &matrices.gradient,
                )?,
                1 => nac::transition_gradient(
                    gpu,
                    (m, nc),
                    &part(&matrices.inactive, 0, m * m),
                    &part(&matrices.gradient, 0, count),
                    &mut part_mut(&mut out.gradients, count, count),
                )?,
                _ => (),
            }
        }
        let (gradients, back) = download(held, &out.gradients, 2 * count, staging)?;
        staging = back;

        // The three columns, in the energy's rows.
        let (g1, g01) = gradients.split_at(count);
        let size = norm(g1);
        let mut random_orbital = vec![0.0; count];
        random(SEEDS[1], &mut random_orbital);
        let scale = size / norm(&random_orbital);
        random_orbital.iter_mut().for_each(|v| *v *= scale);
        let gap = p.energies[1] - p.energies[0];
        let swap = (p.electrons.0 == p.electrons.1).then(|| s.alpha.count());
        out.columns = vec![
            Column {
                name: "g_1 + random CI rows",
                orbital: g1.to_vec(),
                ci: ci_rows(SEEDS[0], &p.ci, (dim, swap), size),
                tolerance: TOLERANCE,
            },
            Column {
                name: "coupling g^(01)",
                orbital: g01.to_vec(),
                ci: vec![0.0; rows],
                tolerance: nac::tolerance(TOLERANCE, gap),
            },
            Column {
                name: "random, both kinds",
                orbital: random_orbital,
                ci: ci_rows(SEEDS[2], &p.ci, (dim, swap), size),
                tolerance: TOLERANCE,
            },
        ];
        let tightest = out.columns.iter().map(|c| c.tolerance).fold(1.0, f64::min);

        // H, H̃ and H's diagonal.
        let [inactive, active, generalized, gradient] = &mut out.matrices;
        let matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, count),
        };
        let (hessian, host) = Hessian::new(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
            (nc, a),
            &into,
            (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
            &matrices,
            (&mut out.store, staging),
        )?;
        let diagonal = host[..count].to_vec();
        staging = host;
        let mut responding = response.carve(lease);
        let mut relaxed = RelaxedHessian::new(
            hessian,
            held,
            (&t.sigma, &mut t.response),
            (&t.sets.0, &t.sets.1),
            (&p.energies, &p.weights, part(&out.roots, 0, rows)),
            (
                part(&matrices.inactive, 0, m * m),
                part(&into.ppaa, 0, m * m * a * a),
                part(&into.papa, 0, m * m * a * a),
            ),
            &mut responding,
        )?
        .response_tolerance(response_tolerance_for(tightest));
        out.build = (manager.passes() - passes0, start.elapsed().as_secs_f64());

        // The baseline's three calls, then the probe once and the three
        // columns after it, on the same H̃.
        let mut block = block.carve(lease);
        for column in &out.columns {
            let solved = baseline(&mut block, held, &mut relaxed, manager, column, &diagonal)?;
            out.solved.push(solved);
        }
        let (_, laid, _) = laid(s, 1)?;
        let mut tenants = laid.spans.carve(lease);
        let shared = probed(
            &mut tenants,
            held,
            &mut relaxed,
            manager,
            (&out.columns, &diagonal),
            &p.weights,
        )?;
        out.solved.extend(shared);

        // The harness's check of all six.
        let [x_o, x_c, y_o, y_c] = &mut out.check;
        let solved = out.solved[..3].iter().chain(&out.solved[4..]);
        for (column, solved) in out.columns.iter().cycle().zip(solved) {
            let residual;
            (residual, staging) = unreduced(
                held,
                &mut relaxed,
                (column, &p.weights),
                (&solved.orbital, &solved.ci),
                [&mut *x_o, &mut *x_c, &mut *y_o, &mut *y_c],
                staging,
            )?;
            out.residuals.push(residual);
        }
        out.staging = Some(staging);
        Ok(())
    }
    fn load(
        _: &mut PointOutput,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &PointOutput,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// A point's two runs: the baseline's three calls and their checks
/// (`baseline`), the probe once (`probe`), and the three columns after it
/// with their checks (`shared`, `residuals`).
pub struct Compared {
    pub baseline: Results,
    pub probe: Solved,
    pub shared: Vec<Solved>,
    pub residuals: Vec<Residual>,
}

/// `point`'s H̃ built on gpu0, the baseline's three calls and this
/// module's after them, each checked, in one plan.
///
/// # Errors
/// The bases', the caps', the plan's budget and execution.
///
/// # Panics
/// If the runtime's library mismatches.
pub fn run(point: &Point) -> Result<Compared> {
    // The harness's `run`, with this module's step in `PointS`'s place.
    fb_core_gpu::check_library().map_err(Error::config)?;
    let place = |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&point.molecule);
    let basis = place(fb_io::basis::resolve_basis("cc-pvdz")?)?;
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")?)?;
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            metric[p + q * r] = v;
            metric[r + q * p] = v;
        }
    }
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = fb_integrals_host::v_potential_en::point_charges(&point.molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let mut h = vec![0.0; n * n];
    for p in 0..n {
        for r in 0..=p {
            let v = kinetic[p * (p + 1) / 2 + r] + potential[p * (p + 1) / 2 + r];
            h[p + n * r] = v;
            h[r + n * p] = v;
        }
    }
    let e_nuc = nuclear_repulsion_energy(&point.molecule);
    let alpha = StringSet::new(point.space.2, point.electrons.0)?;
    let beta = StringSet::new(point.space.2, point.electrons.1)?;
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real)?;
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
            h,
            e_nuc,
            point: point.clone(),
            alpha,
            beta,
        },
        eri: Slot::new(),
        point: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(SharedS);
    let plan: Plan<Run> = dag.build(bus)?;
    let executor = Executor::new(2);
    plan.budget(&executor)?;
    plan.execute(&executor)?;
    let s = &plan.bus().shared;
    let (m, nc, a) = s.point.space;
    let (n_pairs, dim) = (
        Pairs::new(m, nc, a)?.count(),
        s.alpha.count() * s.beta.count(),
    );
    let o = plan.output(SharedS);
    Ok(Compared {
        baseline: Results {
            n_pairs,
            dim,
            build: o.build,
            columns: o.columns.clone(),
            solved: o.solved[..3].to_vec(),
            residuals: o.residuals[..3].to_vec(),
        },
        probe: o.solved[3].clone(),
        shared: o.solved[4..].to_vec(),
        residuals: o.residuals[3..].to_vec(),
    })
}
