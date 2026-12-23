//! `nevpt2_response`'s QD coupling (`docs/nevpt2_gradient.md`, "The
//! coupling"): [`solve`], the Z-vectors of a pair of QD states, h_PQ's
//! (the QD Lagrangian at W^PQ, with dynamic weights its q and u) and
//! d^CAS's and d^PT2's ([`fb_mcscf::nac::Tenants::combination`], D^PT2 the
//! latter's density, with dynamic weights each moved by its own u), or with
//! `[nac] pieces = false` one, h_PQ's folded with their sum's right-hand
//! side; their part of the `Output` ([`Coupling`]), its scratch
//! ([`Spans`]) and its record.

use fb_basis::BasisSet;
use fb_ci::rdm::Parity;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_mcscf::nevpt2::adjoint::BAt;
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::lagrangian::Tenants;
use fb_mcscf::nevpt2::nac::pair;
use fb_mcscf::nevpt2::qd_adjoint::QdAdjoint;
use fb_mcscf::relaxed_hessian::RelaxedHessian;

use super::coupling::{Coupling, CouplingReport, HPq};
use super::dynamic::Weighted;
use super::output::Nevpt2ResponseOutput;
use super::qd::{multipliers, set};
use super::walks::{Elements, density, qd_forward};
use crate::bus::{Config, Shared};
use crate::steps::GPU0;
use crate::steps::densities::{Nevpt2, Scf};
use crate::steps::gradient::sum::Gradient;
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

/// Whether `nevpt2_response` solves a state's Lagrangian, the one root's
/// or QD state K's: with no coupling, or with `[gradient]` beside one, the
/// one step then solving both, the state's first
/// (`docs/nevpt2_gradient.md`, "Steps").
pub(crate) fn solves_state(config: &Config) -> bool {
    states(config).is_none() || config.written::<Gradient<Scf>>()
}

/// The seeds E\[W\] is walked backwards over at once over `roots` roots: two
/// beside a state's solve, the state's and h_PQ's (`qd::solve`), else one.
pub(super) fn seeds(config: &Config, roots: usize) -> usize {
    1 + usize::from(roots > 1 && states(config).is_some() && solves_state(config))
}

/// The coupling's tenants of the step's scratch on gpu0: the combination's,
/// each piece's basis-motion matrix, D^PT2 and a host end, which the step
/// takes and carves itself (beside a state's solve the state's adjoint
/// comes down through it first).
pub(super) struct Spans {
    combination: fb_mcscf::nac::Spans,
    motion: [Span<f64>; 2],
    d_pt2: Span<f64>,
    pub(super) end: Option<Span<f64>>,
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
            end: Some(pinned.span((n * n).max(count).max(roots * dim))),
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
/// "The coupling", "Steps") at the QD point's `spectrum`, E\[W\]'s
/// elements and H_eff's eigenpairs (`qd::spectrum`'s, which the caller runs
/// once and a state's solve shares). First the pair ([`pair`]) and D^PT2
/// at T^PQ ([`density`]). Then h_PQ's Z-vector by [`numerator`] at the
/// coupling's pair, its Z and z into the host ends `z_o` and `z_c`, its
/// z^c, Λ, mix, ζ's pair matrix and Θ into the coupling's [`HPq`] (h̄ and X
/// into `adjoint`, for the caller to keep there), its Φ, z^c's largest,
/// the smallest inactive gap and the gate's blocks into the coupling's
/// report, and of a coupling alone (not `solves_state`) the step's report
/// and the QD state's spectrum by [`set`].
///
/// With `[nac] pieces`, d^CAS's combination at T^PQ and d^PT2's at T = 0
/// and D^X = D^PT2 are then solved, each at `fb_mcscf::nac::tolerance` of
/// the root gap, into the coupling's own, with `dynamic` weights each
/// moved by its own u ([`Roots::correct`](super::dynamic::Roots::correct)).
/// Without, their sum's right-hand side, the one combination at T^PQ and
/// D^X = D^PT2 ([`fb_mcscf::nac::Tenants::combination_rhs`]), comes first
/// and joins h_PQ's at E_Q − E_P, one solve at the tighter of the two
/// tolerances (the fold): its multipliers, Θ and u are h_PQ's, the pieces'
/// zeros, h_PQ's gate is skipped, and the sum's P joins ζ's pair matrix at
/// E_Q − E_P (`Nac<Nevpt2>`'s combine divides the pass by it), P and the
/// basis motion d^CAS's place's. With `dynamic` weights the roots' G and
/// Z-vectors come first, unless a state's solve took them
/// ([`Roots::solve`](super::dynamic::Roots::solve)), and h_PQ's q and u
/// are its Lagrangian's. The pieces' basis-motion matrices come down
/// through `end`. With `walked`, h_PQ's answer of E\[W\] backwards over
/// both seeds (`qd::solve`'s), h_PQ's Lagrangian is its rest alone
/// ([`numerator::seeded`]), its h̄ in the Lagrangian's tenants; h_PQ's solve from `start`.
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
#[allow(clippy::too_many_lines, reason = "the solves, in order")]
pub(super) fn solve<'a: 'r, 'r>(
    out: &mut Nevpt2ResponseOutput,
    (lagrange, (spans, scratch)): (&mut Tenants<'a>, (Spans, &Lease<'_>)),
    (manager, at): (&EriManager, (&EriDims, &BasisSet)),
    held: &mut Held<'_>,
    ((c, h), (h_mo, b), (strings, (vectors, parity)), (weights, energies)): (
        (Part<'_, f64>, Part<'_, f64>),
        (
            Part<'_, f64>,
            impl Into<BAt<'r, 'r, PinnedScratch<'a, f64>>>,
        ),
        (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        (&[f64], &[f64]),
    ),
    (space, e_core): ((usize, usize), (f64, &ActiveSpaceInto<'_>)),
    (pc, counts, mult_ediff, dynamic): (Option<f64>, &Counts, bool, &mut Option<Weighted<'_, '_>>),
    ((elements, eigenvalues, eigenvectors), solves_state, walked): (
        &(Elements, Vec<f64>, Vec<f64>),
        bool,
        Option<QdAdjoint<()>>,
    ),
    (relaxed, diagonal, tolerance, start): (
        &mut RelaxedHessian<'_, '_>,
        &[f64],
        f64,
        Option<(&[f64], &[f64], &[f64])>,
    ),
    adjoint: (&mut DeviceScratch<'_, f64>, &mut DeviceScratch<'_, f64>),
    (z_o, z_c, mut end): (&mut [f64], &mut [f64], PinnedScratch<'_, f64>),
    (host_info, info, perturbers): (
        &mut Option<PinnedScratch<'_, i32>>,
        &mut DeviceScratch<'_, i32>,
        &mut [f64],
    ),
) -> Status {
    let mut b: BAt<'_, '_, _> = b.into();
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
    if let Some((roots, space)) = dynamic.as_mut().filter(|_| !solves_state) {
        roots.solve(
            (manager, at),
            held,
            ((c, h), (strings, &vectors), *space),
            relaxed,
            (diagonal, tolerance),
            residuals,
        )?;
    }
    let mut roots = dynamic.as_mut().map(|(roots, _)| roots);
    // The pair first: D^PT2 and the combinations are at its T^PQ.
    let pq = pair(eigenvalues, eigenvectors, k.states, mult_ediff)?;
    let (count, rows, m) = (z_o.len(), z_c.len(), at.0.n_ao);
    let root_gap = pq.root_gap(energies)?;
    let apart = fb_mcscf::nac::tolerance(tolerance, root_gap);

    // D^PT2 at T^PQ, over the held forward: E[W]'s builders are not run
    // again, and neither h_PQ's h̄ nor its ȳ, which a walked rest reads, is
    // the walk's.
    let mut d_pt2 = scratch.device(GPU0, spans.d_pt2);
    let density_scope = scope!(info, "D^PT2");
    qd_forward!(
        lagrange,
        held.gpu(GPU0),
        (h_mo, b.reborrow()),
        (strings, (vectors, parity)),
        weights,
        |gpu, built, blocks, host, walk| {
            density(
                pc,
                (gpu, counts, (built, blocks), &pq.t),
                (host, walk),
                (&mut *host_info, &mut *info, &mut *perturbers),
                &mut d_pt2,
            )
        }
    )?;
    drop(density_scope);
    let mut combining = spans.combination.carve(scratch);
    let mut motion = spans.motion.map(|span| scratch.device(GPU0, span));
    let d_x = || Some(part(&d_pt2, 0, m * m));

    // Folded, d^CAS + d^PT2's right-hand side, the one combination at T^PQ
    // and D^X = D^PT2 unsolved, its P and basis motion d^CAS's place's.
    let folded = match k.pieces {
        true => None,
        false => {
            let _rhs = scope!(info, "d^CAS and d^PT2");
            let pairs = combining.combination_rhs(
                manager,
                at,
                held,
                (h, c, m),
                space,
                e_core,
                ((strings, vectors), energies),
                (&pq.t[..], d_x()),
                &mut part_mut(&mut motion[0], 0, m * m),
            )?;
            let on = held.gpu(GPU0).stream();
            end = turn_read!(on.download(end, &combining.rhs())?)?;
            Some((pairs, pq.tolerance(tolerance).min(apart)))
        }
    };
    let fold = (folded.as_ref()).map(|(_, to)| (&end[..count], pq.ediff, *to));
    let Numerator {
        got, theta, zeta, ..
    } = numerator::seeded(
        (k.states, (eigenvalues, eigenvectors)),
        lagrange,
        (manager, at),
        held,
        (
            (c, h),
            (h_mo, b),
            (strings, (vectors, parity)),
            (weights, energies),
        ),
        (pc, counts, mult_ediff),
        roots.as_ref().map(|r| r.dynamic(energies)).as_ref(),
        (&mut *relaxed, diagonal, tolerance),
        (adjoint.0, &mut k.h_pq.lambda[..], adjoint.1),
        (&mut k.h_pq.zc[..], &mut *z_o, &mut *z_c),
        (&mut *host_info, &mut *info, &mut *perturbers),
        (walked, fold, start),
    )?;
    k.h_pq.mix.copy_from_slice(&got.mix);
    let terms = (&mut k.h_pq.pairs[..], &mut k.h_pq.theta[..]);
    multipliers(weights, &zeta, &theta, terms);

    // Apart, d^CAS's at T^PQ and d^PT2's at T = 0 with D^X, each solved.
    let pieces_scope = scope!(info, "d^CAS and d^PT2");
    let zero: Vec<f64> = pq.t.iter().map(|_| 0.0).collect();
    let solves = [(&pq.t[..], None), (&zero[..], d_x())];
    let mut solved = [(0.0, 0); 2];
    let apart_solves = if k.pieces { solves.len() } else { 0 };
    for (piece, (t, d_x)) in solves.into_iter().take(apart_solves).enumerate() {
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
            (&mut *relaxed, diagonal, apart),
            (&mut *z_piece, &mut *c_piece, &mut k.theta[piece][..]),
            &mut part_mut(&mut motion[piece], 0, m * m),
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
    // Folded, the pieces' multipliers and u are h_PQ's solve's, their own
    // zeros, and the sum's P joins ζ's pair matrix at E_Q − E_P.
    if let Some((pairs, _)) = &folded {
        let stream = held.gpu(GPU0).stream();
        for piece in 0..2 {
            stream.zero(&mut part_mut(&mut k.z_o[piece], 0, count))?;
            stream.zero(&mut part_mut(&mut k.z_c[piece], 0, rows))?;
            for to in [&mut k.theta[piece], &mut k.u[piece]] {
                to.fill(0.0);
            }
        }
        stream.zero(&mut part_mut(&mut motion[1], 0, m * m))?;
        k.pairs[0].copy_from_slice(pairs);
        k.pairs[1].fill(0.0);
        for (z, p) in k.h_pq.pairs.iter_mut().zip(pairs) {
            *z += pq.ediff * p;
        }
    }
    drop(pieces_scope);
    let on = held.gpu(GPU0).stream();
    for (from, to) in motion.iter().zip(k.motion.chunks_mut(m * m)) {
        end = turn_read!(on.download(end, &part(from, 0, m * m))?)?;
        to.copy_from_slice(&end[..m * m]);
    }
    k.eigenvectors.copy_from_slice(eigenvectors);
    let tolerances = match &folded {
        Some((_, to)) => [*to, 0.0, 0.0],
        None => [pq.tolerance(tolerance), apart, apart],
    };
    k.report = CouplingReport {
        ediff: pq.ediff,
        heff_gap: pq.heff_gap,
        root_gap,
        max_zeta: zeta.iter().fold(0.0_f64, |m, z| m.max(z.abs())),
        residuals: [got.residual, solved[0].0, solved[1].0],
        products: [got.products, solved[0].1, solved[1].1],
        tolerances,
        phi: got.phi,
        max_zc: got.multipliers.max_z,
        min_inactive_gap: got.multipliers.min_gap,
        asymmetry: got.asymmetry,
    };
    // Beside a state's solve the step's report is the state's.
    if !solves_state {
        let w = (&pq.w[..], weights, energies);
        set(out, 0, &got, w, &zeta, (eigenvalues, pq.heff_gap), elements);
    }
    Ok(())
}
