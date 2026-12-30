//! `couplings`' body at the point ([`every_pair`]): the pair loop's
//! tenants carved once ([`Carved`]), with dynamic weights the roots'
//! Z-vectors, the QD point's spectrum, then a pair at a time its
//! Lagrangian, the copies, the pass, h_PQ on the host and the keeps, each
//! a method of [`Carved`] at the point ([`At`]) in the sibling module
//! `stages`.

use fb_basis::molecule::nuclear_repulsion_gradient;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch};
use fb_mcscf::gradient;
use fb_mrpt::integrals::Counts;
use fb_mrpt::nevpt2::adjoint::Functional;
use fb_mrpt::nevpt2::lagrangian;

use super::super::files::Nevpt2EigenvectorResponseOutput;
use super::{Part, Reads};
use crate::steps::GPU0;
use crate::steps::casscf::gradient::passes::Prelude;
use crate::steps::nevpt2::response::dynamic;
use crate::steps::nevpt2::response::prelude::Point;

/// What `couplings` holds before the point: its reads, the lengths, C and
/// the roots on gpu0, and the run's settings.
pub(super) struct Given<'a> {
    pub(super) reads: Reads<'a>,
    /// The AOs, and the orbitals: every orbital is an AO's.
    pub(super) n: usize,
    /// The aux functions.
    pub(super) q: usize,
    /// The active orbitals.
    pub(super) a: usize,
    /// The core orbitals.
    pub(super) nc: usize,
    /// A root's determinants.
    pub(super) dim: usize,
    /// The packed rotating pairs.
    pub(super) count: usize,
    pub(super) c: Part<'a>,
    /// Every root.
    pub(super) vectors: Part<'a>,
    /// `[casscf] response_tolerance`.
    pub(super) tolerance: f64,
    pub(super) f: &'a Functional,
    /// Whether the perturber space is the uniform one.
    pub(super) uniform: bool,
}

/// The pair loop's spans: the step's past the two preludes'.
pub(super) struct LoopSpans {
    pub(super) body: gradient::Spans,
    pub(super) d: Span<f64>,
    pub(super) w: Span<f64>,
    pub(super) h_d: Span<f64>,
    pub(super) h_w: Span<f64>,
    pub(super) walk_info: Span<i32>,
    /// h̄, Λ and X on gpu0.
    pub(super) adjoint: [Span<f64>; 3],
    pub(super) lagrangian: lagrangian::Spans,
    pub(super) h_walk_info: Span<i32>,
    pub(super) h_perturbers: Span<f64>,
    pub(super) h_zo: Span<f64>,
    pub(super) h_zc: Span<f64>,
    pub(super) dynamic: Option<dynamic::Spans>,
    /// Z and z on gpu0.
    pub(super) z: [Span<f64>; 2],
    /// The ten host ends, in [`Carved::carve`]'s order.
    pub(super) host: [Span<f64>; 10],
    /// PC's U.
    pub(super) u: Span<f64>,
    /// Λ's own host end, the uniform space's.
    pub(super) lambda: Span<f64>,
}

/// What the pair loop's stages are taken at: [`Given`] and the point's.
pub(super) struct At<'a> {
    pub(super) g: &'a Given<'a>,
    pub(super) strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    /// The roots on gpu0, the point's.
    pub(super) roots: Part<'a>,
    /// h and B over every orbital on gpu0.
    pub(super) integrals: (Part<'a>, Part<'a>),
    pub(super) e_core: f64,
    pub(super) into: &'a ActiveSpaceInto<'a>,
    /// H's diagonal over the packed pairs.
    pub(super) diagonal: &'a [f64],
    /// The pass's F^I, ppaa and papa.
    pub(super) fock: (Part<'a>, Part<'a>, Part<'a>),
    /// PC's floor, none under SC.
    pub(super) floor: Option<f64>,
    pub(super) counts: Counts,
}

/// The pair loop's tenants, carved once; a host end a copy takes is back
/// in its field once the copy is read.
pub(super) struct Carved<'l> {
    pub(super) lagrange: lagrangian::Tenants<'l>,
    pub(super) info: DeviceScratch<'l, i32>,
    pub(super) host_info: Option<PinnedScratch<'l, i32>>,
    pub(super) perturbers: PinnedScratch<'l, f64>,
    /// h̄, Λ and X on gpu0.
    pub(super) adjoint: [DeviceScratch<'l, f64>; 3],
    pub(super) h_zo: PinnedScratch<'l, f64>,
    pub(super) h_zc: PinnedScratch<'l, f64>,
    pub(super) z_o: DeviceScratch<'l, f64>,
    pub(super) z_c: DeviceScratch<'l, f64>,
    pub(super) body: gradient::Tenants<'l>,
    pub(super) d: DeviceScratch<'l, f64>,
    pub(super) w: DeviceScratch<'l, f64>,
    /// D's and W's host ends.
    pub(super) ends: (PinnedScratch<'l, f64>, PinnedScratch<'l, f64>),
    pub(super) zc: PinnedScratch<'l, f64>,
    pub(super) h_bar: PinnedScratch<'l, f64>,
    pub(super) x: PinnedScratch<'l, f64>,
    /// ζ's pair matrix.
    pub(super) pairs: PinnedScratch<'l, f64>,
    pub(super) theta: PinnedScratch<'l, f64>,
    pub(super) three_center: PinnedScratch<'l, f64>,
    pub(super) w_pq: PinnedScratch<'l, f64>,
    /// D then W.
    pub(super) densities: PinnedScratch<'l, f64>,
    pub(super) store: PinnedScratch<'l, f64>,
    pub(super) partner: PinnedScratch<'l, f64>,
    /// B's host end, where the uniform Lagrangian reads B from it.
    pub(super) b_end: Option<PinnedScratch<'l, f64>>,
    /// Λ on the host.
    pub(super) lambda: PinnedScratch<'l, f64>,
    /// With dynamic weights, G and the roots' Z-vectors.
    pub(super) roots: Option<dynamic::Roots<'l>>,
}

impl<'l> Carved<'l> {
    /// `t` carved from `scratch`: under the `uniform` space the
    /// Lagrangian borrows the point's `active_space` scratch, B stays on
    /// its host end `h_b` and Λ takes its own; `pc` picks PC's U for the
    /// walks' perturbers.
    ///
    /// # Errors
    /// The pass's body's carve's.
    fn carve(
        t: LoopSpans,
        scratch: &'l Lease<'_>,
        g: &Given<'_>,
        h_b: PinnedScratch<'l, f64>,
        active_space: ActiveSpaceScratch<DeviceScratch<'l, f64>>,
    ) -> Result<Self> {
        let (uniform, pc) = (g.uniform, g.reads.pc);
        let (dev, pin) = (
            |span| scratch.device(GPU0, span),
            |span| scratch.pinned(GPU0, span),
        );
        // The uniform space's streamed Lagrangian borrows the point's
        // active-space scratch, done with, for its gate.
        let lagrange = match uniform {
            true => t.lagrangian.carve_lent(scratch, active_space),
            false => t.lagrangian.carve(scratch),
        };
        let info = scratch.device(GPU0, t.walk_info);
        let host_info = Some(scratch.pinned(GPU0, t.h_walk_info));
        let perturbers = pin(if pc { t.u } else { t.h_perturbers });
        let adjoint = t.adjoint.map(dev);
        let (h_zo, h_zc) = (pin(t.h_zo), pin(t.h_zc));
        let [z_o, z_c] = t.z.map(dev);
        let body = t.body.carve(scratch)?;
        let (d, w) = (dev(t.d), dev(t.w));
        let ends = (pin(t.h_d), pin(t.h_w));
        let [
            zc,
            h_bar,
            x,
            pairs,
            theta,
            three_center,
            w_pq,
            densities,
            store,
            partner,
        ] = t.host.map(pin);
        // B stays on its host end for the uniform Lagrangian, Λ on its own.
        let (b_end, lambda) = match uniform {
            true => (Some(h_b), pin(t.lambda)),
            false => (None, h_b),
        };
        Ok(Self {
            lagrange,
            info,
            host_info,
            perturbers,
            adjoint,
            h_zo,
            h_zc,
            z_o,
            z_c,
            body,
            d,
            w,
            ends,
            zc,
            h_bar,
            x,
            pairs,
            theta,
            three_center,
            w_pq,
            densities,
            store,
            partner,
            b_end,
            lambda,
            // With dynamic weights G and the roots' Z-vectors, once: every
            // pair's Lagrangian takes its q and u over them.
            roots: t.dynamic.map(|spans| spans.carve(scratch)),
        })
    }
}

/// `couplings`' body at the `point` and the pass's prelude's `fock`:
/// the tenants carved, the roots' Z-vectors and the spectrum once, then
/// every pair's h_PQ and, where `out` holds them, every state's h_QQ.
///
/// # Errors
/// [`Carved`]'s stages'.
pub(super) fn every_pair<'l>(
    out: &mut Nevpt2EigenvectorResponseOutput,
    held: &mut Held<'_>,
    g: &Given<'_>,
    spans: LoopSpans,
    scratch: &'l Lease<'_>,
    point: Point<'_, 'l>,
    fock: &Prelude<'l>,
) -> Status {
    let Point {
        roots: ci,
        e_core,
        into,
        integrals,
        mut relaxed,
        diagonal,
        h_b,
        active_space,
        ..
    } = point;
    let (shared, pc) = (g.reads.shared, g.reads.pc);
    let (m2, a, k) = (g.n * g.n, g.a, 3 * shared.dims.n_atom);
    let r = g.reads.casscf.weights().len();
    let mut carved = Carved::carve(spans, scratch, g, h_b, active_space)?;
    // The Hessian's builders declare no parity: neither does its
    // forward.
    let at = At {
        g,
        strings: ci.0,
        roots: ci.1.0,
        integrals,
        e_core,
        into,
        diagonal,
        fock: (
            part(&fock.inactive, 0, m2),
            part(&fock.ppaa, 0, m2 * a * a),
            part(&fock.papa, 0, m2 * a * a),
        ),
        floor: pc.then(|| crate::HessianTable::floor(&shared.config)),
        counts: g.f.counts,
    };
    carved.solve_roots(held, &at, &mut relaxed)?;
    // Every pair, then under the request every state at (Q, Q):
    // W^QQ is the state's W, its tolerance the state's.
    let (pairs_of, states) = (r * (r - 1) / 2, out.gradients.len() / k);
    let every = (0..r)
        .flat_map(|p| (p + 1..r).map(move |q| (p, q)))
        .chain((0..states).map(|s| (s, s)));
    let nuclear = (states > 0).then(|| nuclear_repulsion_gradient(&shared.molecule));
    // The QD point's spectrum once: every pair's h_PQ is in its R's
    // sign.
    let eigen = carved.spectrum(held, &at)?;
    out.eigenvalues.copy_from_slice(&eigen[0]);
    out.eigenvectors.copy_from_slice(&eigen[1]);
    for (at_pair, (p, q_state)) in every.enumerate() {
        let label = if p == q_state {
            scope!(info, "h_QQ")
        } else {
            scope!(info, "h_PQ")
        };
        let lagrangian = carved.lagrangian(held, &at, &mut relaxed, [p, q_state], &eigen)?;
        carved = carved.copies(held, g)?;
        carved = carved.pass(held, &at, &lagrangian)?;
        let h_pq = match at_pair.checked_sub(pairs_of) {
            None => &mut out.couplings[at_pair * k..(at_pair + 1) * k],
            Some(s) => &mut out.gradients[s * k..(s + 1) * k],
        };
        carved.h_pq(g, h_pq);
        // At tr W^Q = 1 the numerator and V_nn's gradient are state Q's.
        if let Some(nuclear) = nuclear.as_ref().filter(|_| p == q_state) {
            h_pq.iter_mut().zip(nuclear).for_each(|(h, v)| *h += v);
        }
        out.residuals[at_pair] = lagrangian.got.residual;
        carved.keep(out, at_pair, &lagrangian.got);
        drop(label);
    }
    Ok(())
}
