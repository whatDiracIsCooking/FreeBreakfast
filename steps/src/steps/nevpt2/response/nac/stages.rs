//! The coupling's solves after the roots' (`docs/nevpt2_gradient.md`, "The
//! coupling", "Steps"): [`solves`], each stage in order, the pair, D^PT2
//! ([`walk_density`]), the folded right-hand side, h_PQ's Z-vector
//! ([`seeded`]), the pieces ([`Combinations`]), the basis motion and the
//! coupling's report ([`coupling_report`]), over the roles of the QD
//! Lagrangian's call and the coupling's own inputs ([`Coupled`]).

use fb_core::error_handling::{Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch};
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_integrals::df_eri::ActiveSpaceInto;
use fb_mrpt::nevpt2::adjoint::Functional;
use fb_mrpt::nevpt2::lagrangian::{QdLagrangian, Tenants};
use fb_mrpt::nevpt2::nac::{Pair, pair};
use fb_mrpt::nevpt2::qd_adjoint::QdAdjoint;

use super::super::coupling::{Coupling, CouplingReport};
use super::super::dynamic::{Active, Roots};
use super::super::qd::multipliers;
use super::super::qd::roles::{Ends, Reference, Solve, Walk};
use super::super::uniform::{self, Forward};
use super::super::walks::qd_forward;
use super::Spans;
#[cfg(doc)]
use super::combinations::Combinations;
use super::numerator::{Numerator, Pq, Seeded, seeded};
use crate::steps::GPU0;

/// The coupling's own inputs, beside the roles of the QD Lagrangian's
/// call.
pub(super) struct Coupled<'o, 'q, 'l, 'd> {
    /// The coupling's tenants of the step's scratch, and the lease.
    pub(super) spans: Spans,
    pub(super) scratch: &'o Lease<'q>,
    /// The core and active counts.
    pub(super) space: (usize, usize),
    /// E_core and the manager's active-space integrals.
    pub(super) e_core: (f64, &'o ActiveSpaceInto<'o>),
    /// Under the uniform perturber space, its functional.
    pub(super) uniform: Option<&'o Functional>,
    /// With dynamic weights, the roots, solved.
    pub(super) roots: Option<&'o mut Roots<'d>>,
    /// H_eff's eigenpairs, the QD point's.
    pub(super) eigenvalues: &'o [f64],
    pub(super) eigenvectors: &'o [f64],
    /// `[nac] mult_ediff`.
    pub(super) mult_ediff: bool,
    /// h_PQ's answer of E\[W\] backwards over both seeds.
    pub(super) walked: Option<QdAdjoint<()>>,
    /// h_PQ's h̄ and X, on gpu0.
    pub(super) h_bar: &'o mut DeviceScratch<'l, f64>,
    pub(super) x: &'o mut DeviceScratch<'l, f64>,
    /// h_PQ's multipliers' host ends.
    pub(super) z_o: &'o mut [f64],
    pub(super) z_c: &'o mut [f64],
    /// The host end the right-hand side and the basis motion come down
    /// through.
    pub(super) end: PinnedScratch<'o, f64>,
}

/// What [`solves`] hands back for the step's report: h_PQ's Lagrangian, its
/// ζ and the pair.
pub(super) struct Solved {
    pub(super) got: QdLagrangian<()>,
    pub(super) zeta: Vec<f64>,
    pub(super) pq: Pair,
}

/// QD states P and Q's Z-vectors into the coupling `k`, its stages in
/// order ([`super::solve`], after the roots' solve).
///
/// # Errors
/// [`pair`]'s, the root gap's, the walk's, the combinations' and
/// [`seeded`]'s; a copy's or a read's failure.
pub(super) fn solves<'a>(
    k: &mut Coupling,
    lagrange: &mut Tenants<'a>,
    held: &mut Held<'_>,
    mut at: Reference<'_, '_, '_, 'a>,
    mut walk: Walk<'_, '_>,
    mut solve: Solve<'_, '_, '_>,
    own: Coupled<'_, '_, '_, '_>,
) -> Result<Solved> {
    let (scratch, spans, roots, mut end) = (own.scratch, own.spans, own.roots, own.end);
    // The pair first: D^PT2 and the combinations are at its T^PQ.
    let pq = pair(own.eigenvalues, own.eigenvectors, k.states, own.mult_ediff)?;
    let root_gap = pq.root_gap(at.energies)?;
    let apart = fb_mcscf::nac::tolerance(solve.tolerance, root_gap);

    // D^PT2 at T^PQ, over the held forward: E[W]'s builders are not run
    // again, and neither h_PQ's h̄ nor its ȳ, which a walked rest reads, is
    // the walk's.
    let space = Active {
        n_core: own.space.0,
        n_act: own.space.1,
        integrals: own.e_core,
    };
    let (count, rows) = (own.z_o.len(), own.z_c.len());
    let mut combined = spans.carve(scratch, space, count, rows, at.dims.n_ao);
    walk_density(
        lagrange,
        held,
        at.reborrow(),
        walk.reborrow(),
        own.uniform,
        &pq.t,
        &mut combined.d_pt2,
    )?;

    // Folded, d^CAS + d^PT2's right-hand side, the one combination at T^PQ
    // and D^X = D^PT2 unsolved, its P and basis motion d^CAS's place's.
    let folded = if k.pieces {
        None
    } else {
        let pairs;
        (pairs, end) = combined.rhs(held, &at, &pq.t, end)?;
        Some((pairs, pq.tolerance(solve.tolerance).min(apart)))
    };
    let fold = (folded.as_ref()).map(|(_, to)| (&end[..combined.count], pq.ediff, *to));
    let dynamic = roots.as_ref().map(|r| r.dynamic(at.energies));
    let Numerator { got, theta, zeta } = seeded(
        Seeded {
            pq: Pq {
                states: k.states,
                eigenvalues: own.eigenvalues,
                eigenvectors: own.eigenvectors,
                mult_ediff: own.mult_ediff,
            },
            walked: own.walked,
            fold,
        },
        lagrange,
        held,
        at.reborrow(),
        walk,
        Solve {
            dynamic: dynamic.as_ref(),
            ..solve.reborrow()
        },
        Ends {
            h_bar: own.h_bar,
            lambda: k.h_pq.lambda.rows().into(),
            x: own.x,
            zc: &mut k.h_pq.zc[..],
            z_o: own.z_o,
            z_c: own.z_c,
        },
    )?;
    k.h_pq.mix.copy_from_slice(&got.mix);
    let terms = (&mut k.h_pq.pairs[..], &mut k.h_pq.theta[..]);
    multipliers(at.weights, &zeta, &theta, terms);

    // Apart, d^CAS's at T^PQ and d^PT2's at T = 0 with D^X, each solved.
    let pieces_scope = scope!(info, "d^CAS and d^PT2");
    let to = Solve {
        tolerance: apart,
        ..solve.reborrow()
    };
    let solved = match k.pieces {
        true => combined.apart(held, &at, &pq.t, to, &mut k.combined, roots)?,
        false => [(0.0, 0); 2],
    };
    // Folded, the pieces' multipliers and u are h_PQ's solve's, their own
    // zeros, and the sum's P joins ζ's pair matrix at E_Q − E_P.
    if let Some((pairs, _)) = &folded {
        combined.zeroed(held, &mut k.combined, &mut k.h_pq.pairs, pairs, pq.ediff)?;
    }
    drop(pieces_scope);
    combined.motions(held, &mut k.combined.motion, end)?;
    k.eigenvectors.copy_from_slice(own.eigenvectors);
    let tolerances = match &folded {
        Some((_, to)) => [*to, 0.0, 0.0],
        None => [pq.tolerance(solve.tolerance), apart, apart],
    };
    k.report = coupling_report(&pq, root_gap, &got, &zeta, solved, tolerances);
    Ok(Solved { got, zeta, pq })
}

/// D^PT2 at T `t` into `d_pt2` under its scope, over the forward the
/// tenants hold ([`uniform::density`], under `uniform`'s functional the
/// uniform space's).
///
/// # Errors
/// The walk's.
fn walk_density<'a>(
    lagrange: &mut Tenants<'a>,
    held: &mut Held<'_>,
    at: Reference<'_, '_, '_, 'a>,
    mut walk: Walk<'_, '_>,
    uniform: Option<&Functional>,
    t: &[f64],
    d_pt2: &mut DeviceScratch<'_, f64>,
) -> Status {
    let density_scope = scope!(info, "D^PT2");
    qd_forward!(
        lagrange,
        held.gpu(GPU0),
        (at.h_mo, at.b),
        (at.ci.strings, (at.ci.vectors, at.ci.parity)),
        at.weights,
        |gpu, built, blocks, host, scratch| uniform::density(
            Forward {
                gpu,
                built,
                blocks,
                host,
                scratch,
            },
            uniform,
            at.ci,
            t,
            walk.reborrow(),
            d_pt2,
        )
    )?;
    drop(density_scope);
    Ok(())
}

/// The coupling's report: the pair's gaps, ζ's largest, h_PQ's solve `got`
/// and the pieces' `solved`, each at its tolerance.
fn coupling_report(
    pq: &Pair,
    root_gap: f64,
    got: &QdLagrangian<()>,
    zeta: &[f64],
    solved: [(f64, usize); 2],
    tolerances: [f64; 3],
) -> CouplingReport {
    CouplingReport {
        ediff: pq.ediff,
        heff_gap: pq.heff_gap,
        root_gap,
        max_zeta: max_abs(zeta),
        residuals: [got.residual, solved[0].0, solved[1].0],
        products: [got.products, solved[0].1, solved[1].1],
        tolerances,
        phi: got.phi,
        max_zc: got.multipliers.max_z,
        min_inactive_gap: got.multipliers.min_gap,
        asymmetry: got.asymmetry,
    }
}
