//! `nevpt2_response`'s QD coupling (`docs/nevpt2_gradient.md`, "The
//! coupling"): [`solve`], the Z-vectors of a pair of QD states, h_PQ's
//! (the QD Lagrangian at W^PQ, with dynamic weights its q and u) and
//! d^CAS's and d^PT2's ([`fb_mcscf::nac::Tenants::combination`], D^PT2 the
//! latter's density, with dynamic weights each moved by its own u), or with
//! `[nac] pieces = false` one, h_PQ's folded with their sum's right-hand
//! side, under either perturber space; and its scratch ([`Spans`]). Its
//! part of the `Output` and its record are `coupling`'s.

use fb_basis::BasisSet;
use fb_ci::rdm::Parity;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mrpt::nevpt2::adjoint::{BRead, Functional};
use fb_mrpt::nevpt2::lagrangian::Tenants;
use fb_mrpt::nevpt2::nac::pair;
use fb_mrpt::nevpt2::qd_adjoint::QdAdjoint;

use super::coupling::CouplingReport;
use super::dynamic::Weighted;
use super::output::Nevpt2ResponseOutput;
use super::qd::roles::{Ci, Walk};
use super::qd::{Reported, multipliers, set};
use super::uniform::Forward;
use super::walks::{Elements, qd_forward};
use crate::bus::Config;
use crate::steps::GPU0;
use crate::steps::densities::{Nevpt2, Scf};
use crate::steps::gradient::sum::Gradient;
use crate::steps::nac::Nac;
use crate::steps::nevpt2::Nevpt2Step;

mod numerator;

pub(in crate::steps::nevpt2) use numerator::{LambdaEnd, Numerator, numerator};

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
/// beside a state's solve, the state's and h_PQ's (`qd::solve`), else (and
/// under the uniform space, whose walk takes one) one.
pub(super) fn seeds(config: &Config, roots: usize) -> usize {
    let uniform = !config
        .options::<Nevpt2Step>()
        .perturbers
        .is_state_specific();
    1 + usize::from(roots > 1 && !uniform && states(config).is_some() && solves_state(config))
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
    ) -> Result<Self> {
        let combination = fb_mcscf::nac::Spans::new(device, pinned, (n, n, nc, a), (roots, dim))?;
        Ok(Self {
            combination,
            motion: [(); 2].map(|()| device.span(n * n)),
            d_pt2: device.span(n * n),
            end: Some(pinned.span((n * n).max(count).max(roots * dim))),
        })
    }
}

/// QD states P and Q's Z-vectors into `out` (`docs/nevpt2_gradient.md`,
/// "The coupling", "Steps") at the QD point's `spectrum`, E\[W\]'s elements
/// and H_eff's eigenpairs (`qd::spectrum`'s, which the caller runs once and
/// a state's solve shares). First the pair ([`pair`]) and D^PT2 at T^PQ
/// ([`super::uniform::density`] over `f`). Then h_PQ's Z-vector by
/// [`numerator`] at the coupling's pair (each in `out`'s perturber space),
/// its Z and z into the host ends `z_o` and `z_c`, its z^c, Λ, mix, ζ's
/// pair matrix and Θ into the coupling's [`HPq`] (h̄ and X into `adjoint`,
/// for the caller to keep there), its Φ, z^c's largest, the smallest
/// inactive gap and the gate's blocks into the coupling's report, and of a
/// coupling alone (not `solves_state`) the step's report and the QD state's
/// spectrum by [`set`].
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
#[expect(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "its callers are outside this file group"
)]
#[expect(clippy::too_many_lines, reason = "the solves, in order")]
pub(super) fn solve<'a: 'r, 'r, 'l>(
    out: &mut Nevpt2ResponseOutput,
    (lagrange, (spans, scratch)): (&mut Tenants<'a>, (Spans, &Lease<'_>)),
    (manager, at): (&EriManager, (&EriDims, &BasisSet)),
    held: &mut Held<'_>,
    ((c, h), (h_mo, b), (strings, (vectors, parity)), (weights, energies)): (
        (Part<'_, f64>, Part<'_, f64>),
        (
            Part<'_, f64>,
            impl Into<BRead<'r, 'r, PinnedScratch<'a, f64>>>,
        ),
        (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        (&[f64], &[f64]),
    ),
    (space, e_core): ((usize, usize), (f64, &ActiveSpaceInto<'_>)),
    (pc, f, mult_ediff, dynamic): (
        Option<f64>,
        &Functional,
        bool,
        &mut Option<Weighted<'_, '_>>,
    ),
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
    adjoint: (&mut DeviceScratch<'l, f64>, &mut DeviceScratch<'l, f64>),
    (z_o, z_c, mut end): (&mut [f64], &mut [f64], PinnedScratch<'_, f64>),
    (host_info, info, perturbers): (
        &mut Option<PinnedScratch<'l, i32>>,
        &mut DeviceScratch<'l, i32>,
        &mut [f64],
    ),
) -> Status {
    let mut b: BRead<'_, '_, _> = b.into();
    let counts = &f.counts;
    let uniform = (!out.perturbers.is_state_specific()).then_some(f);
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
        |gpu, built, blocks, host, scratch| super::uniform::density(
            Forward {
                gpu,
                built,
                blocks,
                host,
                scratch,
            },
            uniform,
            Ci {
                strings,
                vectors,
                parity,
            },
            &pq.t,
            Walk {
                pc,
                counts,
                uniform: uniform.is_some(),
                host_info: &mut *host_info,
                info: &mut *info,
                perturbers: &mut *perturbers,
            },
            &mut d_pt2,
        )
    )?;
    drop(density_scope);
    let mut combining = spans.combination.carve(scratch);
    let mut motion = spans.motion.map(|span| scratch.device(GPU0, span));
    let d_x = || Some(part(&d_pt2, 0, m * m));

    // Folded, d^CAS + d^PT2's right-hand side, the one combination at T^PQ
    // and D^X = D^PT2 unsolved, its P and basis motion d^CAS's place's.
    let folded = if k.pieces {
        None
    } else {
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
        (pc, (counts, uniform.is_some()), mult_ediff),
        roots.as_ref().map(|r| r.dynamic(energies)).as_ref(),
        (&mut *relaxed, diagonal, tolerance),
        (adjoint.0, k.h_pq.lambda.rows(), adjoint.1),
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
        max_zeta: max_abs(&zeta),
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
        let of = Reported {
            w: &pq.w,
            weights,
            energies,
            zeta: &zeta,
            eigenvalues,
            heff_gap: pq.heff_gap,
            elements,
        };
        set(out, 0, &got, &of);
    }
    Ok(())
}
