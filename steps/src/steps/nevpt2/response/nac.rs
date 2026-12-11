//! `nevpt2_response`'s QD coupling (`docs/nevpt2_gradient.md`, "The
//! coupling"): [`solve`], the three Z-vectors of a pair of QD states, h_PQ's
//! ([`fb_mcscf::nevpt2::nac::numerator`] at W^PQ) and d^CAS's and d^PT2's
//! ([`fb_mcscf::nevpt2::nac::pieces`] over D^PT2), their part of the
//! `Output` ([`Coupling`]), its scratch ([`Spans`]) and its record.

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
use fb_mcscf::nevpt2::nac::{numerator, pair, pieces};
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::rotating_pairs;

use super::coupling::{Coupling, CouplingReport};
use super::files::Nevpt2ResponseOutput;
use super::qd::{heff, set};
use super::walks::{backwards, density, forward};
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
        motion: budget.heap(2 * n * n),
        report: CouplingReport::default(),
    })
}

/// QD states P and Q's three Z-vectors into `out` (`docs/nevpt2_gradient.md`,
/// "The coupling", "Steps"): E\[W\]'s elements [`forward`], H_eff's
/// eigenpairs ([`heff`]) and the pair ([`pair`], refused under `mult_ediff`'s
/// gap and within 1e-8 of another state); h_PQ's Lagrangian at W^PQ
/// ([`numerator`]) over the walk [`backwards`], its multipliers into the
/// host ends `z_o`, `z_c` and the QD state's part by [`set`]; D^PT2 at T^PQ
/// ([`density`]); then [`pieces`] into the coupling's own. With `[nac]
/// pieces = false` d^CAS's and d^PT2's multipliers, Θ and P join h_PQ's at
/// E_Q − E_P (`nevpt2_nac`'s combine divides the pass by it).
///
/// # Errors
/// The walks', [`pair`]'s, [`numerator`]'s and [`pieces`]'; a copy's or a
/// read's failure.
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
    (pc, counts, mult_ediff): (bool, &Counts, bool),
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
    let got = numerator(
        lagrange,
        manager,
        at,
        held,
        (c, h, integrals.0, integrals.1),
        (strings, vectors),
        (weights, energies, &pq),
        |gpu, built, bars, lambda, handoff, host, scratch| {
            backwards(
                pc,
                &pq.w,
                (gpu, counts, built, bars),
                (lambda, handoff, host, scratch),
                (&mut *host_info, &mut *info),
            )
        },
        (&mut *relaxed, diagonal, tolerance),
        adjoint,
        (&mut out.zc[..], &mut *z_o, &mut *z_c, &mut theta, &mut zeta),
    )?;
    set(
        out,
        &got.lagrangian,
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
    let [cas_o, pt2_o] = &mut k.z_o;
    let [cas_c, pt2_c] = &mut k.z_c;
    let [cas_theta, pt2_theta] = &mut k.theta;
    let [cas_motion, pt2_motion] = &mut motion;
    let both = pieces(
        &mut combining,
        manager,
        at,
        held,
        (h, c, m),
        space,
        e_core,
        ((strings, vectors), energies),
        (&pq, part(&d_pt2, 0, m * m)),
        (relaxed, diagonal, tolerance),
        [
            (
                &mut part_mut(cas_o, 0, count),
                &mut part_mut(cas_c, 0, rows),
                &mut cas_theta[..],
                &mut part_mut(cas_motion, 0, n_ao * n_ao),
            ),
            (
                &mut part_mut(pt2_o, 0, count),
                &mut part_mut(pt2_c, 0, rows),
                &mut pt2_theta[..],
                &mut part_mut(pt2_motion, 0, n_ao * n_ao),
            ),
        ],
    )?;
    let mut end = scratch.pinned(GPU0, spans.end);
    let on = held.gpu(GPU0).stream();
    for (from, to) in motion.iter().zip(k.motion.chunks_mut(n_ao * n_ao)) {
        end = turn_read!(on.download(end, &part(from, 0, n_ao * n_ao))?)?;
        to.copy_from_slice(&end[..n_ao * n_ao]);
    }
    for (to, got) in k.pairs.iter_mut().zip([&both.cas, &both.pt2]) {
        to.copy_from_slice(&got.pairs);
    }
    k.eigenvectors.copy_from_slice(&eigenvectors);
    k.report = CouplingReport {
        ediff: pq.ediff,
        heff_gap: pq.heff_gap,
        root_gap: both.root_gap,
        max_zeta: got.max_zeta,
        residuals: [report.residual, both.cas.residual, both.pt2.residual],
        products: [report.products, both.cas.products, both.pt2.products],
    };
    if k.pieces {
        return Ok(());
    }
    // One pass: h_PQ's functional plus (E_Q − E_P) times d^CAS's and d^PT2's.
    let scale = pq.ediff;
    for (o, ci) in k.z_o.iter().zip(&k.z_c) {
        end = turn_read!(on.download(end, &part(o, 0, count))?)?;
        (z_o.iter_mut().zip(&end[..count])).for_each(|(z, p)| *z += scale * p);
        end = turn_read!(on.download(end, &part(ci, 0, rows))?)?;
        (z_c.iter_mut().zip(&end[..rows])).for_each(|(z, p)| *z += scale * p);
    }
    for (theta, pairs) in k.theta.iter().zip(&k.pairs) {
        (qd.theta.iter_mut().zip(&theta[..])).for_each(|(t, p)| *t += scale * p);
        (qd.pairs.iter_mut().zip(&pairs[..])).for_each(|(z, p)| *z += scale * p);
    }
    Ok(())
}
