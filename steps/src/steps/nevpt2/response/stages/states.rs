//! `nevpt2_response`'s QD states, the stages of their solves on one set of
//! tenants (`docs/nevpt2_gradient.md`, "Steps"): the QD point ([`point`]),
//! each state's solve ([`Qd::each`]) and a coupling's ([`Qd::coupled`]).

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::flow::Held;
use fb_mrpt::nevpt2::adjoint::BPieces;
use fb_mrpt::nevpt2::qd_adjoint::QdAdjoint;

use super::super::dynamic::Weighted;
use super::super::edge::Edge;
use super::super::keep::keep;
use super::super::qd::roles::Walk;
use super::super::walks::Elements;
use super::super::{Nevpt2ResponseOutput, nac, qd, start};
use super::{Carved, Given, Here, QdSpans};
use crate::steps::GPU0;
use crate::steps::densities::Nevpt2;
use crate::steps::nac::Nac;

/// The QD solves' state between their stages: the step's tenants, the QD
/// states' own carved, and the QD point.
pub(super) struct Qd<'p, 'l> {
    pub(super) carved: Carved<'p, 'l>,
    pub(super) dynamic: Option<Weighted<'l, 'p>>,
    edge: Option<Edge<'l>>,
    /// PC's floor in a Hessian's or a cubic's run, `None` under SC.
    floor: Option<f64>,
    /// `[nac] mult_ediff`.
    mult_ediff: bool,
    solves_state: bool,
    /// E\[W\]'s elements and H_eff's eigenpairs.
    spectrum: (Elements, Vec<f64>, Vec<f64>),
    carried: Option<start::Start<'l>>,
    coupling: Option<nac::Spans>,
    /// The host end a kept state's h̄ and X, and a coupling's reads, come
    /// down through.
    end: Option<PinnedScratch<'l, f64>>,
    /// h_PQ's answer of E\[W\] backwards beside the last state's.
    walked: Option<QdAdjoint<()>>,
}

/// The QD point, once for the states and the coupling: the QD states' own
/// tenants carved, E\[W\]'s walk forward and H_eff ([`qd::spectrum`]), and
/// with `start = "input"` the last step's columns here ([`start::carry`]),
/// its ρ H̃'s.
///
/// # Errors
/// [`qd::spectrum`]'s and [`start::carry`]'s.
pub(super) fn point<'p, 'l>(
    held: &mut Held<'_>,
    g: &Given<'_, 'l>,
    mut carved: Carved<'p, 'l>,
    b: BPieces<'_, '_, PinnedScratch<'l, f64>>,
    here: &Here<'p>,
    spans: QdSpans,
) -> Result<Qd<'p, 'l>> {
    let (shared, scratch) = (g.view.shared(), g.scratch);
    let mult_ediff = shared.options::<Nac<Nevpt2>>().mult_ediff;
    let solves_state = nac::solves_state(&shared.config);
    let space = (g.space, (here.e_core, here.into));
    let dynamic = (spans.dynamic).map(|s| (s.carve(scratch), space));
    let edge = spans.edge.map(|s| s.carve(scratch));
    let floor = g.pc.then(|| crate::HessianTable::floor(&shared.config));
    // The QD point once, the states' and the coupling's.
    let walk = Walk {
        pc: floor,
        counts: &g.f.counts,
        uniform: g.uniform,
        host_info: &mut carved.host_info,
        info: &mut carved.info,
        perturbers: &mut carved.perturbers[..],
    };
    let at = here.reference(g, b.into());
    let spectrum = qd::spectrum(&mut carved.lagrange, held, at, walk, g.f)?;
    carved.lagrange.hold_forward(); // h, B and the roots stay put until `roots.keep`
    // `start = "input"`: the last step's columns here, its ρ H̃'s.
    let vectors_here = (g.c, g.vectors, g.weights);
    let lent = (spans.carried, scratch);
    let carried = start::carry(g.view, held, lent, vectors_here, &spectrum.2)?;
    if let Some(rho) = carried.as_ref().map(|s| s.rho) {
        carved.relaxed = carved.relaxed.probed(rho);
    }
    let mut coupling = spans.coupling;
    let end = (coupling.as_mut().and_then(|s| s.end.take()))
        .or(spans.end)
        .map(|span| scratch.pinned(GPU0, span));
    Ok(Qd {
        carved,
        dynamic,
        edge,
        floor,
        mult_ediff,
        solves_state,
        spectrum,
        carried,
        coupling,
        end,
        walked: None,
    })
}

impl<'l> Qd<'_, 'l> {
    /// Each of `states` on the same tenants ([`qd::solve`]), the last's
    /// walk beside h_PQ's seed (the uniform space's walks a seed alone),
    /// and each but the last, or beside a coupling each, kept into `out`
    /// before the next solve takes the same ends ([`keep`]).
    ///
    /// # Errors
    /// [`qd::solve`]'s and [`keep`]'s.
    ///
    /// # Panics
    /// If a state is kept and the layout holds no host end for it.
    pub(super) fn each(
        mut self,
        out: &mut Nevpt2ResponseOutput,
        held: &mut Held<'_>,
        g: &Given<'_, 'l>,
        here: &Here<'_>,
        mut b: BPieces<'_, '_, PinnedScratch<'l, f64>>,
        states: &[usize],
    ) -> Result<Self> {
        let (shared, solves_state) = (g.view.shared(), self.solves_state);
        let walked_as = (&g.f.counts, g.uniform); // a QD state's, the uniform space's or its own
        let last = out.report.len() - 1;
        for (at, &k) in states.iter().enumerate().filter(|_| solves_state) {
            let pq = out.coupling.is_some() && at == last && !g.uniform;
            let c = &mut self.carved;
            let start = self.carried.as_ref().map(|s| s.column(at));
            self.walked = qd::solve(
                out,
                &mut c.lagrange,
                (g.manager, (&shared.dims.eri, &shared.basis)),
                held,
                (
                    (g.c, g.h),
                    (here.h_mo, b.reborrow()),
                    here.roots,
                    (g.weights, g.energies),
                ),
                (
                    self.floor,
                    walked_as,
                    ((at, k, pq), self.mult_ediff),
                    &mut self.dynamic,
                ),
                &self.spectrum,
                (self.edge.as_mut(), here.sigma),
                (&mut c.relaxed, here.diagonal, g.tolerance, start),
                (&mut c.h_bar, &mut c.x),
                (&mut c.h_zo[..], &mut c.h_zc[..]),
                (&mut c.host_info, &mut c.info, &mut c.perturbers[..]),
            )?;
            // Kept into the `Output` before the next solve takes the same ends.
            if at < last || out.coupling.is_some() {
                let c = self.carved;
                let ends = (c.h_zo, c.h_zc, self.end.take().expect("an end"));
                let kept = keep((out, at), false, held, [&c.h_bar, &c.x], ends)?;
                self.carved = Carved {
                    h_zo: kept.0,
                    h_zc: kept.1,
                    ..c
                };
                self.end = Some(kept.2);
            }
        }
        Ok(self)
    }

    /// A coupling's solves on the same tenants ([`nac::solve`]), where the
    /// layout holds its spans and a host end is left for it.
    ///
    /// # Errors
    /// [`nac::solve`]'s.
    pub(super) fn coupled(
        &mut self,
        out: &mut Nevpt2ResponseOutput,
        held: &mut Held<'_>,
        g: &Given<'_, 'l>,
        here: &Here<'_>,
        b: BPieces<'_, '_, PinnedScratch<'l, f64>>,
    ) -> Status {
        let (shared, c) = (g.view.shared(), &mut self.carved);
        if let (Some(spans), Some(staged)) = (self.coupling.take(), self.end.take()) {
            nac::solve(
                out,
                (&mut c.lagrange, (spans, g.scratch)),
                (g.manager, (&shared.dims.eri, &shared.basis)),
                held,
                (
                    (g.c, g.h),
                    (here.h_mo, b),
                    here.roots,
                    (g.weights, g.energies),
                ),
                (g.space, (here.e_core, here.into)),
                (self.floor, g.f, self.mult_ediff, &mut self.dynamic),
                (&self.spectrum, self.solves_state, self.walked.take()),
                (
                    &mut c.relaxed,
                    here.diagonal,
                    g.tolerance,
                    self.carried.as_ref().map(start::Start::coupling),
                ),
                (&mut c.h_bar, &mut c.x),
                (&mut c.h_zo[..], &mut c.h_zc[..], staged),
                (&mut c.host_info, &mut c.info, &mut c.perturbers[..]),
            )?;
        }
        Ok(())
    }
}
