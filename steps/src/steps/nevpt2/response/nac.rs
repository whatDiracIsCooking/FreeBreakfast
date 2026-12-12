//! `nevpt2_response`'s QD coupling (`docs/nevpt2_gradient.md`, "The
//! coupling"): [`solve`], the three Z-vectors of a pair of QD states, h_PQ's
//! (the QD Lagrangian at W^PQ, with dynamic weights its q and u) and
//! d^CAS's and d^PT2's ([`fb_mcscf::nac::Tenants::combination`], D^PT2 the
//! latter's density, with dynamic weights each moved by its own u), their
//! part of the `Output` ([`Coupling`]), its scratch ([`Spans`]) and its
//! record.

use fb_basis::BasisSet;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, DeviceScratch, Layout, Lease};
use fb_core_gpu::budget::{PinnedScratch, Span};
use fb_core_gpu::device::{Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::lagrangian::Tenants;
use fb_mcscf::nevpt2::nac::pair;
use fb_mcscf::nevpt2::qd::heff;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::rotating_pairs;

use super::coupling::{Coupling, CouplingReport};
use super::dynamic::{Weighted, lagrangian};
use super::files::Nevpt2ResponseOutput;
use super::qd::set;
use super::walks::{density, forward};
use crate::bus::{Config, Shared};
use crate::steps::GPU0;
use crate::steps::casscf::gradient::nac::CasscfNacStep;
use crate::steps::nevpt2::Nevpt2Step;

/// QD states `[nac] states`, bra and ket, where the config asks for the
/// QD-NEVPT2 coupling: `[nac]` beside `[nevpt2] quasi_degenerate`.
pub(crate) fn states(config: &Config) -> Option<(usize, usize)> {
    let qd = config.written::<Nevpt2Step>() && config.options::<Nevpt2Step>().quasi_degenerate;
    let states = config.options::<CasscfNacStep>().states;
    (states.filter(|_| qd && config.written::<CasscfNacStep>())).map(|[p, q]| (p, q))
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

/// The coupling's part of the `Output` where [`states`] has a pair.
pub(super) fn budget(
    shared: &Shared,
    budget: &Budget<'_>,
    (roots, dim, count): (usize, usize, usize),
) -> Option<Coupling> {
    let n = shared.dims.n_ao;
    let pairs = roots * (roots - 1) / 2;
    states(&shared.config).map(|states| Coupling {
        states,
        pieces: shared.options::<CasscfNacStep>().pieces,
        eigenvectors: budget.heap(roots * roots),
        z_o: [(); 2].map(|()| budget.device(GPU0, count)),
        z_c: [(); 2].map(|()| budget.device(GPU0, roots * dim)),
        theta: [(); 2].map(|()| budget.heap(pairs)),
        pairs: [(); 2].map(|()| budget.heap(roots * roots)),
        u: [(); 2].map(|()| budget.heap(roots)),
        motion: budget.heap(2 * n * n),
        report: CouplingReport::default(),
    })
}

/// QD states P and Q's three Z-vectors into `out` (`docs/nevpt2_gradient.md`,
/// "The coupling", "Steps"): E\[W\]'s elements [`forward`], H_eff's
/// eigenpairs ([`heff`]) and the pair ([`pair`], refused under `mult_ediff`'s
/// gap and within 1e-8 of another state); h_PQ's Lagrangian at W^PQ and
/// its [`Pair::tolerance`](fb_mcscf::nevpt2::nac::Pair::tolerance)
/// ([`lagrangian`]), its multipliers into the host ends `z_o`, `z_c` and
/// the QD state's part by [`set`]; D^PT2 at T^PQ ([`density`]); then
/// d^CAS's combination at T^PQ and d^PT2's at T = 0 and D^X = D^PT2, each
/// at `fb_mcscf::nac::tolerance` of the root gap, into the coupling's own.
/// With `dynamic` weights the roots' G and Z-vectors first
/// ([`Roots::solve`](super::dynamic::Roots::solve)), h_PQ's q and u by its
/// Lagrangian, and d^CAS's and d^PT2's u each at its own right-hand side
/// ([`Roots::correct`](super::dynamic::Roots::correct)). With `[nac]
/// pieces = false` d^CAS's and d^PT2's multipliers, Θ, P and u join h_PQ's
/// (u its mix) at E_Q − E_P (`nevpt2_nac`'s combine divides the pass by
/// it).
///
/// # Errors
/// The walks', [`pair`]'s, the Lagrangian's, the root gap's, the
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
        (Part<'_, f64>, Part<'_, f64>),
        ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>),
        (&[f64], &[f64]),
    ),
    (space, e_core): ((usize, usize), (f64, &ActiveSpaceInto<'_>)),
    (pc, counts, mult_ediff, dynamic): (bool, &Counts, bool, Option<Weighted<'_, '_>>),
    (relaxed, diagonal, tolerance): (&mut RelaxedHessian<'_, '_>, &[f64], f64),
    adjoint: (
        &mut DeviceScratch<'_, f64>,
        &mut DeviceScratch<'_, f64>,
        &mut DeviceScratch<'_, f64>,
    ),
    (z_o, z_c): (&mut [f64], &mut [f64]),
    (host_info, info): (
        &mut Option<PinnedScratch<'_, i32>>,
        &mut DeviceScratch<'_, i32>,
    ),
) -> Status {
    let Some(states) = out.coupling.as_ref().map(|k| k.states) else {
        return Err(Error::config(
            "nevpt2_response: a coupling's solve without the coupling's part",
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
            &mut out.residuals,
        )?;
    }
    let mut roots = dynamic.map(|(roots, _)| roots);
    let n = weights.len();
    let elements = lagrange.qd_forward(
        held.gpu(GPU0),
        integrals,
        (strings, vectors),
        weights,
        |gpu, built, host, scratch| {
            forward(
                pc,
                (gpu, counts, built),
                (host, scratch),
                (&mut *host_info, &mut *info),
            )
        },
    )?;
    let (eigenvalues, eigenvectors) = heff(energies, &elements.totals);
    let pq = pair(&eigenvalues, &eigenvectors, states, mult_ediff)?;
    let rotating = rotating_pairs(weights).filter(|&p| p).count();
    let zeros = |len: usize| -> Vec<f64> { (0..len).map(|_| 0.0).collect() };
    let (mut theta, mut zeta) = (zeros(rotating), zeros(n * (n - 1) / 2));
    let got = lagrangian(
        lagrange,
        (manager, at),
        held,
        (c, h, integrals.0, integrals.1),
        (strings, vectors),
        (weights, energies, &pq.w),
        (pc, counts, &mut *host_info, &mut *info),
        (&mut *relaxed, diagonal, pq.tolerance(tolerance)),
        adjoint,
        (&mut out.zc[..], &mut *z_o, &mut *z_c, &mut theta, &mut zeta),
        roots.as_ref().map(|r| r.dynamic(energies)).as_ref(),
    )?;
    set(
        out,
        &got,
        (&pq.w, weights, energies),
        (&zeta, &theta),
        (&eigenvalues, pq.heff_gap),
        &elements,
    );

    // D^PT2 at T^PQ, then d^CAS and d^PT2.
    let m = at.0.n_ao;
    let mut d_pt2 = scratch.device(GPU0, spans.d_pt2);
    lagrange.qd_forward(
        held.gpu(GPU0),
        integrals,
        (strings, vectors),
        weights,
        |gpu, built, host, walk| {
            density(
                pc,
                (gpu, counts, built, &pq.t),
                (host, walk),
                (&mut *host_info, &mut *info),
                &mut d_pt2,
            )
        },
    )?;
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
    let mut solved = [(0.0, 0); 2];
    for (piece, (t, d_x)) in [(&pq.t[..], None), (&zero[..], Some(part(&d_pt2, 0, m * m)))]
        .into_iter()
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
    // One pass: h_PQ's functional plus (E_Q − E_P) times d^CAS's and
    // d^PT2's, their u in the mix.
    let scale = pq.ediff;
    for (o, ci) in k.z_o.iter().zip(&k.z_c) {
        end = turn_read!(on.download(end, &part(o, 0, count))?)?;
        (z_o.iter_mut().zip(&end[..count])).for_each(|(z, p)| *z += scale * p);
        end = turn_read!(on.download(end, &part(ci, 0, rows))?)?;
        (z_c.iter_mut().zip(&end[..rows])).for_each(|(z, p)| *z += scale * p);
    }
    for ((theta, pairs), u) in k.theta.iter().zip(&k.pairs).zip(&k.u) {
        (qd.theta.iter_mut().zip(&theta[..])).for_each(|(t, p)| *t += scale * p);
        (qd.pairs.iter_mut().zip(&pairs[..])).for_each(|(z, p)| *z += scale * p);
        (qd.mix.iter_mut().zip(&u[..])).for_each(|(v, u)| *v += scale * u);
    }
    Ok(())
}
