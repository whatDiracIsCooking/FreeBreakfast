//! `nevpt2_response`'s QD coupling (`docs/nevpt2_gradient.md`, "The
//! coupling"): [`solve`], the Z-vectors of a pair of QD states, h_PQ's
//! (the QD Lagrangian at W^PQ, with dynamic weights its q and u) and
//! d^CAS's and d^PT2's ([`fb_mcscf::nac::Tenants::combination`], D^PT2 the
//! latter's density, with dynamic weights each moved by its own u; with
//! `[nac] pieces = false` one combination of their sum), their
//! part of the `Output` ([`Coupling`]), its scratch ([`Spans`]) and its
//! record.

use fb_basis::BasisSet;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, DeviceScratch, Layout, Lease};
use fb_core_gpu::budget::{PinnedScratch, Span};
use fb_core_gpu::device::{Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_mcscf::nevpt2::adjoint::BMo;
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::lagrangian::Tenants;
use fb_mcscf::nevpt2::nac::sum_pieces;
use fb_mcscf::relaxed_hessian::RelaxedHessian;

use super::coupling::{Coupling, CouplingReport, HPq};
use super::dynamic::Weighted;
use super::files::Nevpt2ResponseOutput;
use super::qd::{multipliers, set};
use super::walks::{density, qd_forward};
use crate::bus::{Config, Shared};
use crate::steps::GPU0;
use crate::steps::densities::Nevpt2;
use crate::steps::nac::Nac;
use crate::steps::nevpt2::Nevpt2Step;

mod numerator;

pub(in crate::steps::nevpt2) use numerator::{Numerator, numerator};

/// QD states `[nac] states`, bra and ket, where the config asks for the
/// QD-NEVPT2 coupling: `[nac]` beside `[nevpt2] quasi_degenerate`.
pub(crate) fn states(config: &Config) -> Option<(usize, usize)> {
    let qd = config.written::<Nevpt2Step>() && config.options::<Nevpt2Step>().quasi_degenerate;
    let states = config.options::<Nac<Nevpt2>>().states;
    (states.filter(|_| qd && config.written::<Nac<Nevpt2>>())).map(|[p, q]| (p, q))
}

/// The coupling's tenants of the step's scratch on gpu0: the combination's,
/// each piece's basis-motion matrix, D^PT2 and a host end.
pub(super) struct Spans {
    combination: fb_mcscf::nac::Spans,
    motion: [Span<f64>; 2],
    d_pt2: Span<f64>,
    end: Span<f64>,
}

impl Spans {
    /// At `n` orbitals and AOs, `n_core` and `n_act`, `roots` roots of CI
    /// vectors `dim` long and `count` packed pairs.
    ///
    /// # Errors
    /// [`fb_mcscf::nac::Spans::new`]'s.
    pub(super) fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        (n, nc, a): (usize, usize, usize),
        (roots, dim, count): (usize, usize, usize),
    ) -> Result<Spans> {
        let combination = fb_mcscf::nac::Spans::new(device, pinned, (n, n, nc, a), (roots, dim))?;
        Ok(Spans {
            combination,
            motion: [(); 2].map(|()| device.span(n * n)),
            d_pt2: device.span(n * n),
            end: pinned.span((n * n).max(count).max(roots * dim)),
        })
    }
}

/// The coupling's part of the `Output` where [`states`] has a pair, over
/// `roots` roots of CI vectors `dim` long, `count` packed pairs and `q` aux
/// functions.
pub(super) fn budget(
    shared: &Shared,
    budget: &Budget<'_>,
    (roots, dim, count, q): (usize, usize, usize, usize),
) -> Option<Coupling> {
    let n = shared.dims.n_ao;
    let pairs = roots * (roots - 1) / 2;
    states(&shared.config).map(|states| Coupling {
        states,
        pieces: shared.options::<Nac<Nevpt2>>().pieces,
        eigenvectors: budget.heap(roots * roots),
        h_pq: HPq {
            z_o: budget.device(GPU0, count),
            z_c: budget.device(GPU0, roots * dim),
            zc: budget.heap(n * n),
            h_bar: budget.heap(n * n),
            lambda: budget.heap(q * n * n),
            x: budget.heap(n * n),
            mix: budget.heap(roots),
            pairs: budget.heap(roots * roots),
            theta: budget.heap(pairs),
        },
        z_o: [(); 2].map(|()| budget.device(GPU0, count)),
        z_c: [(); 2].map(|()| budget.device(GPU0, roots * dim)),
        theta: [(); 2].map(|()| budget.heap(pairs)),
        pairs: [(); 2].map(|()| budget.heap(roots * roots)),
        u: [(); 2].map(|()| budget.heap(roots)),
        motion: budget.heap(2 * n * n),
        report: CouplingReport::default(),
    })
}

/// QD states P and Q's Z-vectors into `out` (`docs/nevpt2_gradient.md`,
/// "The coupling", "Steps"): h_PQ's by [`numerator`] at the coupling's
/// pair, its Z and z into the host ends `z_o` and `z_c`, its z^c, Λ, mix,
/// ζ's pair matrix and Θ into the coupling's [`HPq`] (h̄ and X into
/// `adjoint`, for the caller to keep there), the report and the QD state's
/// spectrum by [`set`]; D^PT2 at T^PQ ([`density`]); then, with
/// `[nac] pieces`, d^CAS's combination at T^PQ and d^PT2's at T = 0 and
/// D^X = D^PT2, each at `fb_mcscf::nac::tolerance` of the root gap, into
/// the coupling's own; without, their sum, the one combination at T^PQ and
/// D^X = D^PT2 at that tolerance, into d^CAS's place, d^PT2's zero.
/// With `dynamic` weights the roots' G and Z-vectors first
/// ([`Roots::solve`](super::dynamic::Roots::solve)), h_PQ's q and u by its
/// Lagrangian, and each combination's u at its own right-hand side
/// ([`Roots::correct`](super::dynamic::Roots::correct)). With `[nac]
/// pieces = false` the summed combination's multipliers, Θ, P and u join
/// h_PQ's (u its mix) at E_Q − E_P (`Nac<Nevpt2>`'s combine divides the
/// pass by it).
///
/// # Errors
/// [`numerator`]'s, the walk's, the root gap's, the
/// combinations' and the dynamic weights'; a copy's or a read's failure.
#[allow(
    clippy::too_many_arguments,
    reason = "the Lagrangian's call, the point, the walk and its ends"
)]
#[allow(
    clippy::type_complexity,
    reason = "the point's fields, as the Lagrangian takes them"
)]
#[allow(clippy::too_many_lines, reason = "the three solves, in order")]
pub(super) fn solve<'a>(
    out: &mut Nevpt2ResponseOutput,
    (lagrange, (spans, scratch)): (&mut Tenants<'a>, (Spans, &Lease<'_>)),
    (manager, at): (&EriManager, (&EriDims, &BasisSet)),
    held: &mut Held<'_>,
    ((c, h), integrals, (strings, vectors), (weights, energies)): (
        (Part<'_, f64>, Part<'_, f64>),
        (Part<'_, f64>, BMo<'_>),
        ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>),
        (&[f64], &[f64]),
    ),
    (space, e_core): ((usize, usize), (f64, &ActiveSpaceInto<'_>)),
    (pc, counts, mult_ediff, dynamic): (Option<f64>, &Counts, bool, Option<Weighted<'_, '_>>),
    (relaxed, diagonal, tolerance): (&mut RelaxedHessian<'_, '_>, &[f64], f64),
    adjoint: (&mut DeviceScratch<'_, f64>, &mut DeviceScratch<'_, f64>),
    (z_o, z_c): (&mut [f64], &mut [f64]),
    (host_info, info): (
        &mut Option<PinnedScratch<'_, i32>>,
        &mut DeviceScratch<'_, i32>,
    ),
) -> Status {
    let Nevpt2ResponseOutput {
        qd: Some(_),
        coupling: Some(k),
        residuals,
        ..
    } = out
    else {
        return Err(Error::config(
            "nevpt2_response: a coupling's solve without the QD state's or the coupling's part",
        ));
    };
    let mut dynamic = dynamic;
    if let Some((roots, space)) = dynamic.as_mut() {
        roots.solve(
            (manager, at),
            held,
            ((c, h), (strings, &vectors), *space),
            relaxed,
            (diagonal, tolerance),
            residuals,
        )?;
    }
    let mut roots = dynamic.map(|(roots, _)| roots);
    let Numerator {
        pq,
        eigenvalues,
        eigenvectors,
        elements,
        got,
        theta,
        zeta,
    } = numerator(
        k.states,
        lagrange,
        (manager, at),
        held,
        ((c, h), integrals, (strings, vectors), (weights, energies)),
        (pc, counts, mult_ediff),
        roots.as_ref().map(|r| r.dynamic(energies)).as_ref(),
        (&mut *relaxed, diagonal, tolerance),
        (adjoint.0, &mut k.h_pq.lambda[..], adjoint.1),
        (&mut k.h_pq.zc[..], &mut *z_o, &mut *z_c),
        (&mut *host_info, &mut *info),
    )?;
    k.h_pq.mix.copy_from_slice(&got.mix);
    let terms = (&mut k.h_pq.pairs[..], &mut k.h_pq.theta[..]);
    multipliers(weights, &zeta, &theta, terms);
    set(
        out,
        &got,
        (&pq.w, weights, energies),
        &zeta,
        (&eigenvalues, pq.heff_gap),
        &elements,
    );

    // D^PT2 at T^PQ, then d^CAS and d^PT2.
    let m = at.0.n_ao;
    let mut d_pt2 = scratch.device(GPU0, spans.d_pt2);
    let density_scope = scope!(info, "D^PT2");
    qd_forward!(
        lagrange,
        held.gpu(GPU0),
        integrals,
        (strings, vectors),
        weights,
        |gpu, built, blocks, host, walk| {
            density(
                pc,
                (gpu, counts, (built, blocks), &pq.t),
                (host, walk),
                (&mut *host_info, &mut *info),
                &mut d_pt2,
            )
        }
    )?;
    drop(density_scope);
    let pieces_scope = scope!(info, "d^CAS and d^PT2");
    let Nevpt2ResponseOutput {
        qd: Some(qd),
        coupling: Some(k),
        report,
        ..
    } = out
    else {
        return Err(Error::config(
            "nevpt2_response: a coupling's solve without the QD state's part",
        ));
    };
    let mut combining = spans.combination.carve(scratch);
    let mut motion = spans.motion.map(|span| scratch.device(GPU0, span));
    let (count, rows, n_ao) = (z_o.len(), z_c.len(), at.0.n_ao);
    let root_gap = pq.root_gap(energies)?;
    let tolerance = fb_mcscf::nac::tolerance(tolerance, root_gap);
    let zero: Vec<f64> = pq.t.iter().map(|_| 0.0).collect();
    let d_x = || Some(part(&d_pt2, 0, m * m));
    // Apart, d^CAS's at T^PQ and d^PT2's at T = 0 with D^X; summed, the
    // one combination at T^PQ with D^X, into d^CAS's place, d^PT2's zero.
    let cas = (&pq.t[..], if k.pieces { None } else { d_x() });
    let solves = [cas, (&zero[..], d_x())];
    let mut solved = [(0.0, 0); 2];
    for (piece, (t, d_x)) in solves
        .into_iter()
        .take(1 + usize::from(k.pieces))
        .enumerate()
    {
        let (z_piece, c_piece) = (
            &mut part_mut(&mut k.z_o[piece], 0, count),
            &mut part_mut(&mut k.z_c[piece], 0, rows),
        );
        let got = combining.combination(
            manager,
            at,
            held,
            (h, c, m),
            space,
            e_core,
            ((strings, vectors), energies),
            (t, d_x),
            (&mut *relaxed, diagonal, tolerance),
            (&mut *z_piece, &mut *c_piece, &mut k.theta[piece][..]),
            &mut part_mut(&mut motion[piece], 0, n_ao * n_ao),
        )?;
        k.pairs[piece].copy_from_slice(&got.pairs);
        k.u[piece].fill(0.0);
        if let Some(roots) = roots.as_mut() {
            let u = roots.correct(
                held,
                energies,
                &combining.rhs(),
                (z_piece, c_piece, &mut k.theta[piece][..]),
            )?;
            k.u[piece].copy_from_slice(&u);
        }
        solved[piece] = (got.residual, got.products);
    }
    if !k.pieces {
        let stream = held.gpu(GPU0).stream();
        stream.zero(&mut part_mut(&mut k.z_o[1], 0, count))?;
        stream.zero(&mut part_mut(&mut k.z_c[1], 0, rows))?;
        stream.zero(&mut part_mut(&mut motion[1], 0, n_ao * n_ao))?;
        for to in [&mut k.theta[1], &mut k.pairs[1], &mut k.u[1]] {
            to.fill(0.0);
        }
    }
    drop(pieces_scope);
    let mut end = scratch.pinned(GPU0, spans.end);
    let on = held.gpu(GPU0).stream();
    for (from, to) in motion.iter().zip(k.motion.chunks_mut(n_ao * n_ao)) {
        end = turn_read!(on.download(end, &part(from, 0, n_ao * n_ao))?)?;
        to.copy_from_slice(&end[..n_ao * n_ao]);
    }
    k.eigenvectors.copy_from_slice(&eigenvectors);
    k.report = CouplingReport {
        ediff: pq.ediff,
        heff_gap: pq.heff_gap,
        root_gap,
        max_zeta: qd.report.max_zeta,
        residuals: [report.residual, solved[0].0, solved[1].0],
        products: [report.products, solved[0].1, solved[1].1],
    };
    if k.pieces {
        return Ok(());
    }
    // One pass: h_PQ's plus (E_Q − E_P) times d^CAS's and d^PT2's summed.
    let device = (part(&k.z_o[0], 0, count), part(&k.z_c[0], 0, rows));
    let host = (&k.theta[0][..], &k.pairs[0][..], &k.u[0][..]);
    let h_pq = &mut k.h_pq;
    let into = (&mut h_pq.theta[..], &mut h_pq.pairs[..], &mut h_pq.mix[..]);
    sum_pieces(
        held.gpu(GPU0),
        pq.ediff,
        (device, host),
        end,
        ((z_o, z_c), into),
    )?;
    Ok(())
}
