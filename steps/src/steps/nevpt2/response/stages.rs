//! `nevpt2_response`'s Lagrangian, the stages of its body after the point
//! (`docs/nevpt2_gradient.md`, "Steps"): [`lagrangian`] carves the step's
//! tenants, fills B's pieces and keeps the last answer; between them the one
//! state's solve ([`single`]), or of a QD state the QD point ([`states::point`]),
//! each state's solve ([`Qd::each`](states::Qd::each)) and a coupling's ([`Qd::coupled`](states::Qd::coupled)),
//! [`states`]'. What they are given is [`Given`], the step's own, [`Here`],
//! the point's, and the tenants [`Spans`], carved into [`Carved`].

mod states;

use fb_ci::rdm::Parity;
use fb_ci::sigma::Sigma;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::Status;
use fb_core_gpu::budget::{DeviceBuf, DeviceScratch, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{ForkStream, Part, part};
use fb_core_gpu::flow::{Held, View};
use fb_core_gpu::scope;
use fb_integrals::df_eri::{ActiveSpaceInto, EriManager};
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mrpt::functional::Functional;
use fb_mrpt::inputs::EnergyBars;
use fb_mrpt::integrals::{BPieces, BRead};
use fb_mrpt::nevpt2::adjoint::Built;
use fb_mrpt::nevpt2::lagrangian::Tenants as Lagrange;

use super::edge::order;
use super::keep::keep;
use super::prelude::{self, Point};
use super::qd::roles::{Ci, Reference};
use super::tenants::{PreludeSpans, Tenants};
use super::walks::walk_back as walk;
use super::{Nevpt2ResponseOutput, Nevpt2ResponseStep, b_mo, files, nac, start};
use crate::bus::MainBus;
use crate::steps::GPU0;

/// What the step's body reads beside the point: its reads, the functional
/// and the CASSCF's solution.
pub(super) struct Given<'g, 'l> {
    pub(super) view: &'g View<'g, MainBus, Nevpt2ResponseStep>,
    pub(super) scratch: &'l Lease<'l>,
    /// The step's two streams on gpu0, none on a plan with no device.
    pub(super) streams: Option<[&'l ForkStream; 2]>,
    pub(super) manager: &'g EriManager,
    pub(super) f: &'g Functional,
    pub(super) sets: &'g (StringSet, StringSet),
    /// Whether the contraction is PC's.
    pub(super) pc: bool,
    /// Whether the perturber space is the uniform one.
    pub(super) uniform: bool,
    /// The core and active counts.
    pub(super) space: (usize, usize),
    /// The CASSCF's orbitals and the core Hamiltonian over the AOs, on gpu0.
    pub(super) c: Part<'g, f64>,
    pub(super) h: Part<'g, f64>,
    /// The roots' vectors, side by side, their weights and their energies.
    pub(super) vectors: Part<'g, f64>,
    pub(super) weights: &'g [f64],
    pub(super) energies: &'g [f64],
    /// `[casscf] response_tolerance`.
    pub(super) tolerance: f64,
}

/// The Lagrangian's tenants of the step's scratch, the point's apart.
pub(super) struct Spans {
    lagrangian: fb_mrpt::nevpt2::lagrangian::Spans,
    walk_info: Span<i32>,
    h_walk_info: Span<i32>,
    /// SC's kets and norms, or PC's U, one class's at a time.
    perturbers: Span<f64>,
    adjoint: [Span<f64>; 3],
    h_zo: Span<f64>,
    h_zc: Span<f64>,
    qd: QdSpans,
}

/// A QD state's own tenants: the dynamic weights', the edge's, a
/// coupling's, the states' host end and a carried start's.
struct QdSpans {
    dynamic: Option<super::dynamic::Spans>,
    edge: Option<super::edge::Spans>,
    coupling: Option<nac::Spans>,
    end: Option<Span<f64>>,
    carried: Option<start::Spans>,
}

impl Spans {
    /// `t`'s point's tenants and the Lagrangian's, with a `carried` start's
    /// and, under PC, U's span `u` in place of SC's perturbers.
    pub(super) fn split(
        t: Tenants,
        carried: Option<start::Spans>,
        u: Option<Span<f64>>,
    ) -> (PreludeSpans, Self) {
        let qd = QdSpans {
            dynamic: t.dynamic,
            edge: t.edge,
            coupling: t.coupling,
            end: t.end,
            carried,
        };
        let spans = Self {
            lagrangian: t.lagrangian,
            walk_info: t.walk_info,
            h_walk_info: t.h_walk_info,
            perturbers: u.unwrap_or(t.h_perturbers),
            adjoint: t.adjoint,
            h_zo: t.h_zo,
            h_zc: t.h_zc,
            qd,
        };
        (t.prelude, spans)
    }
}

/// The point's parts a Lagrangian reads (`prelude::Point`'s).
#[derive(Clone, Copy)]
struct Here<'p> {
    /// The strings, and the roots over them at the parity the builders
    /// are told.
    roots: (
        (&'p DeviceStringSet<'p>, &'p DeviceStringSet<'p>),
        (Part<'p, f64>, Parity),
    ),
    e_core: f64,
    sigma: &'p Sigma<'p>,
    into: &'p ActiveSpaceInto<'p>,
    /// h over the orbitals, on gpu0.
    h_mo: Part<'p, f64>,
    gradient: &'p [f64],
    diagonal: &'p [f64],
}

impl<'p> Here<'p> {
    /// The reference a QD Lagrangian is taken at here, over `g`'s reads
    /// and B as `b` holds it.
    fn reference<'r, 'b, 'a>(
        &self,
        g: &Given<'p, '_>,
        b: BRead<'r, 'b, PinnedScratch<'a, f64>>,
    ) -> Reference<'p, 'r, 'b, 'a> {
        let (shared, roots) = (g.view.shared(), self.roots);
        Reference {
            manager: g.manager,
            dims: &shared.dims.eri,
            basis: &shared.basis,
            c: g.c,
            h: g.h,
            h_mo: self.h_mo,
            b,
            ci: Ci {
                strings: roots.0,
                vectors: roots.1.0,
                parity: roots.1.1,
            },
            weights: g.weights,
            energies: g.energies,
        }
    }
}

/// The tenants every solve writes, carved, and H̃.
struct Carved<'p, 'l> {
    lagrange: Lagrange<'l>,
    info: DeviceScratch<'l, i32>,
    host_info: Option<PinnedScratch<'l, i32>>,
    perturbers: PinnedScratch<'l, f64>,
    relaxed: RelaxedHessian<'p, 'l>,
    /// The sums' h̄ and X, on gpu0.
    h_bar: DeviceScratch<'l, f64>,
    x: DeviceScratch<'l, f64>,
    /// The multipliers' host ends.
    h_zo: PinnedScratch<'l, f64>,
    h_zc: PinnedScratch<'l, f64>,
}

/// The step's Lagrangian at `point` under its scope `lagrangian`, into `out`.
///
/// B's pieces `b_pieces` are filled from its host end first and handed to
/// `out` last; between them the one state's solve ([`single`]) or the QD
/// states' and a coupling's ([`states::point`], [`Qd::each`](states::Qd::each), [`Qd::coupled`](states::Qd::coupled)), with
/// dynamic weights the roots' solves kept through B's host end, and the
/// last answer kept ([`keep`]).
///
/// # Errors
/// [`b_mo::fill`]'s, the solves' and [`keep`]'s.
///
/// # Panics
/// If a solve left B's host end away.
pub(super) fn lagrangian<'l>(
    out: &mut Nevpt2ResponseOutput,
    held: &mut Held<'_>,
    g: &Given<'_, 'l>,
    spans: Spans,
    point: Point<'_, 'l>,
    b_pieces: &mut [Option<DeviceBuf<f64>>; 2],
) -> Status {
    let (shared, scratch) = (g.view.shared(), g.scratch);
    let dev = |span| scratch.device(GPU0, span);
    // B on its host end (`layout`'s), its pieces filled from it, to every reader.
    let mut end = Some(point.h_b);
    let mut b = b_mo::fill(held, g.f, &mut end, b_pieces)?;
    let solve = scope!(info, "lagrangian");
    let mut lagrange = (spans.lagrangian).carve_lent(scratch, point.active_space);
    if let Some(streams) = g.streams {
        lagrange.copies_beside(streams);
    }
    let info = scratch.device(GPU0, spans.walk_info);
    let host_info = Some(scratch.pinned(GPU0, spans.h_walk_info));
    let perturbers = scratch.pinned(GPU0, spans.perturbers);
    let mut roots = point.roots;
    roots.1.1 = prelude::parity(shared, g.sets);
    let [h_bar, _, x] = spans.adjoint.map(dev); // Λ the `Output`'s
    let (h_zo, h_zc) = (
        scratch.pinned(GPU0, spans.h_zo),
        scratch.pinned(GPU0, spans.h_zc),
    );
    let here = Here {
        roots,
        e_core: point.e_core,
        sigma: point.sigma,
        into: point.into,
        h_mo: point.integrals.0,
        gradient: point.gradient,
        diagonal: point.diagonal,
    };
    let mut carved = Carved {
        lagrange,
        info,
        host_info,
        perturbers,
        relaxed: point.relaxed,
        h_bar,
        x,
        h_zo,
        h_zc,
    };
    let last = out.report.len() - 1;
    if let Some(states) = out.qd.as_ref().map(|q| q.states.clone()) {
        let qd = states::point(held, g, carved, b.reborrow(), &here, spans.qd)?;
        let mut qd = qd.each(out, held, g, &here, b.reborrow(), &states)?;
        qd.coupled(out, held, g, &here, b.reborrow())?;
        // B's host end, read for the last time, stages the roots' solves.
        if let (Some((roots, _)), Some(kept)) = (&qd.dynamic, out.kept.as_mut()) {
            *b.end = Some(roots.keep(held, b.end.take().expect("B is home"), kept)?);
        }
        carved = qd.carved;
    } else {
        single(out, held, g, &mut carved, b.reborrow(), &here)?;
    }
    out.rho = carved.relaxed.rho();
    let (coupling, h_b) = (out.coupling.is_some(), b.end.take().expect("B is home"));
    let ends = (carved.h_zo, carved.h_zc, h_b);
    keep(
        (out, last),
        coupling,
        held,
        [&carved.h_bar, &carved.x],
        ends,
    )?;
    drop(solve);
    out.b_mo = std::mem::take(b_pieces);
    Ok(())
}

/// The one state's Lagrangian, its Z-vector and the symmetry gate
/// ([`Lagrange::lagrangian_rows`] over the class walk backwards), and its
/// class energies and report into `out` ([`files::set`]).
///
/// # Errors
/// [`Lagrange::lagrangian_rows`]'s and the walk's.
fn single<'l>(
    out: &mut Nevpt2ResponseOutput,
    held: &mut Held<'_>,
    g: &Given<'_, 'l>,
    carved: &mut Carved<'_, 'l>,
    b: BPieces<'_, '_, PinnedScratch<'l, f64>>,
    here: &Here<'_>,
) -> Status {
    let shared = g.view.shared();
    let dim = g.sets.0.count() * g.sets.1.count();
    // A Hessian's or a cubic's run refuses PC's thin kept classes.
    let hessian = order(&shared.config).is_some();
    let mut dropped = [0; 8];
    let (host_info, info) = (&mut carved.host_info, &mut carved.info);
    let got = carved.lagrange.lagrangian_rows(
        g.manager,
        (&shared.dims.eri, &shared.basis),
        held,
        (g.c, g.h, here.h_mo, b),
        (here.roots.0, (part(&g.vectors, 0, dim), here.roots.1.1)),
        |gpu, built: &Built<'_>, source, bars: &mut EnergyBars<'_>, lambda, host, scratch| {
            walk(
                (g.pc, crate::HessianTable::floor(&shared.config), hessian),
                (gpu, &g.f.counts, (built, source), bars),
                (lambda, host, scratch),
                (host_info, info),
                &mut dropped,
            )
        },
        (
            &mut carved.relaxed,
            here.gradient,
            here.diagonal,
            g.tolerance,
        ),
        (&mut carved.h_bar, out.lambda[0].rows(), &mut carved.x),
        (&mut out.zc[..], &mut carved.h_zo[..], &mut carved.h_zc[..]),
    )?;
    files::set(out, &got, g.energies[0], dropped);
    Ok(())
}
