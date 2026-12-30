//! `nevpt2_response`'s QD states, the stages of their solves on one set of
//! tenants (`docs/nevpt2_gradient.md`, "Steps"): the QD point ([`point`]),
//! each state's solve ([`Qd::each`]) and a coupling's ([`Qd::coupled`]).

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::flow::Held;
use fb_mrpt::nevpt2::adjoint::BPieces;
use fb_mrpt::nevpt2::qd_adjoint::QdAdjoint;

use super::super::dynamic::{Active, Weighted};
use super::super::edge::Edge;
use super::super::keep::keep;
use super::super::nac::Pairing;
use super::super::qd::State;
use super::super::qd::roles::{Solve, Walk};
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
    let space = Active {
        n_core: g.space.0,
        n_act: g.space.1,
        integrals: (here.e_core, here.into),
    };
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

impl<'p, 'l> Qd<'p, 'l> {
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
        here: &Here<'p>,
        b: BPieces<'_, '_, PinnedScratch<'l, f64>>,
        states: &[usize],
    ) -> Result<Self> {
        let (solves_state, last) = (self.solves_state, out.report.len() - 1);
        let mut reference = here.reference(g, b.into());
        // A QD state's walk, the uniform space's or its own.
        let mut walk = Walk {
            pc: self.floor,
            counts: &g.f.counts,
            uniform: g.uniform,
            host_info: &mut self.carved.host_info,
            info: &mut self.carved.info,
            perturbers: &mut self.carved.perturbers[..],
        };
        for (at, &k) in states.iter().enumerate().filter(|_| solves_state) {
            let solve = Solve {
                relaxed: &mut self.carved.relaxed,
                diagonal: here.diagonal,
                tolerance: g.tolerance,
                start: self.carried.as_ref().map(|s| s.column(at)),
                dynamic: None,
            };
            let state = State {
                at,
                k,
                pq: out.coupling.is_some() && at == last && !g.uniform,
                mult_ediff: self.mult_ediff,
                dynamic: &mut self.dynamic,
                spectrum: &self.spectrum,
                edge: self.edge.as_mut(),
                sigma: here.sigma,
                h_bar: &mut self.carved.h_bar,
                x: &mut self.carved.x,
                z_o: &mut self.carved.h_zo[..],
                z_c: &mut self.carved.h_zc[..],
            };
            let (lagrange, at_k) = (&mut self.carved.lagrange, reference.reborrow());
            self.walked = qd::solve(out, lagrange, held, at_k, walk.reborrow(), solve, state)?;
            // Kept into the `Output` before the next solve takes the same ends.
            if at < last || out.coupling.is_some() {
                let end = self.end.take().expect("an end");
                let ends = (self.carved.h_zo, self.carved.h_zc, end);
                let adjoint = [&self.carved.h_bar, &self.carved.x];
                let kept = keep((out, at), false, held, adjoint, ends)?;
                (self.carved.h_zo, self.carved.h_zc, self.end) = (kept.0, kept.1, Some(kept.2));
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
        here: &Here<'p>,
        b: BPieces<'_, '_, PinnedScratch<'l, f64>>,
    ) -> Status {
        let c = &mut self.carved;
        if let (Some(spans), Some(staged)) = (self.coupling.take(), self.end.take()) {
            let walk = Walk {
                pc: self.floor,
                counts: &g.f.counts,
                uniform: g.uniform,
                host_info: &mut c.host_info,
                info: &mut c.info,
                perturbers: &mut c.perturbers[..],
            };
            let solve = Solve {
                relaxed: &mut c.relaxed,
                diagonal: here.diagonal,
                tolerance: g.tolerance,
                start: self.carried.as_ref().map(start::Start::coupling),
                dynamic: None,
            };
            let own = Pairing {
                spans,
                scratch: g.scratch,
                space: g.space,
                e_core: (here.e_core, here.into),
                f: g.f,
                mult_ediff: self.mult_ediff,
                dynamic: &mut self.dynamic,
                spectrum: &self.spectrum,
                solves_state: self.solves_state,
                walked: self.walked.take(),
                h_bar: &mut c.h_bar,
                x: &mut c.x,
                z_o: &mut c.h_zo[..],
                z_c: &mut c.h_zc[..],
                end: staged,
            };
            let at = here.reference(g, b.into());
            nac::solve(out, &mut c.lagrange, held, at, walk, solve, own)?;
        }
        Ok(())
    }
}
