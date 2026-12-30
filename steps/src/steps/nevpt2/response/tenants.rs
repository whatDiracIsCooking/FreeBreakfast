//! `nevpt2_response`'s scratch on gpu0 ([`layout`]): the point the Lagrangian is taken at, as
//! `casscf_response` builds it (the active-space integrals, the root's RDMs, the Fock matrices,
//! H's store and H̃'s response), h over every orbital and B's host end, h̄ and X (B and Λ on
//! gpu0 too for [`layout_past`]'s caller), the class walk's scratch, SC's QD walks'
//! perturbers, and [`lagrangian::Spans`]' (`docs/nevpt2_gradient.md`, "What it holds").

use fb_ci::rdm;
use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::{StringSet, StringSpans};
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{DeviceScratch, Layout, PinnedScratch, Span};
use fb_core_gpu::device::{OP_N, OP_T, Part};
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceScratch, EriManager};
use fb_mcscf::fock;
use fb_mcscf::hessian::{self, host_len};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::Response;
use fb_mrpt::integrals::Counts;
use fb_mrpt::nevpt2::adjoint::Functional;
use fb_mrpt::nevpt2::lagrangian::Spans;
use fb_mrpt::nevpt2::sc_adjoint::sc_effective_hamiltonian_adjoint_seeds_host as seeds_host;
use fb_recipes::congruence;

use super::parts::Parts;
use super::{Nevpt2ResponseStep, scratch};
use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::options::ResponseSolve;
use crate::steps::nevpt2::Nevpt2Step;
use crate::steps::selection::Space;

/// The functional's shape at `space`: every orbital an AO's, the lowest
/// `[nevpt2] frozen_core` of the core frozen and the rest the walk's
/// correlated core (`docs/nevpt2_gradient.md`, "Frozen core").
pub(in crate::steps::nevpt2) fn functional(shared: &Shared, space: &Space) -> Functional {
    let (d, options) = (&shared.dims.eri, shared.options::<Nevpt2Step>());
    let ((nc, a), (na, nb)) = ((space.n_core, space.n_act), space.electrons);
    // `Nevpt2Table::check` refuses a count past the reference's core.
    let frozen = options.frozen(&shared.dims).min(nc);
    Functional {
        counts: Counts {
            aux: d.n_aux,
            core: nc - frozen,
            act: a,
            virt: d.n_ao - nc - a,
        },
        frozen,
        electrons: na + nb,
        tile_bytes: options.tile_bytes(),
    }
}

/// The step's tenants of its scratch on gpu0, and their host ends: the
/// point's ([`PreludeSpans`]), then the Lagrangian's.
pub(in crate::steps) struct Tenants {
    pub(in crate::steps) device: Layout,
    pub(in crate::steps) pinned: Layout,
    pub(in crate::steps) prelude: PreludeSpans,
    pub(in crate::steps) walk_info: Span<i32>,
    /// The sums' h̄, Λ and X, `n_mo²`, `n_aux n_mo²` and `n_mo²`, until they
    /// come down into the `Output`; Λ empty in [`layout`]'s, the `Output`'s.
    pub(in crate::steps) adjoint: [Span<f64>; 3],
    pub(in crate::steps) lagrangian: Spans,
    pub(in crate::steps) h_walk_info: Span<i32>,
    pub(in crate::steps) h_perturbers: Span<f64>,
    /// Z and z, the Lagrangian's on the host, on their way up.
    pub(in crate::steps) h_zo: Span<f64>,
    pub(in crate::steps) h_zc: Span<f64>,
    /// Of a QD coupling, d^CAS's and d^PT2's, else of several QD states their h̄ and X's end.
    pub(super) coupling: Option<super::nac::Spans>,
    pub(super) end: Option<Span<f64>>,
    /// With dynamic weights, G's and the roots' Z-vectors'.
    pub(in crate::steps::nevpt2) dynamic: Option<super::dynamic::Spans>,
    /// In a QD Hessian's or cubic's run, [`layout`]'s alone, the edge's solve.
    pub(super) edge: Option<super::edge::Spans>,
    /// Each group of tenants by name, its `(device, pinned)` bytes, in
    /// the layout's order ([`Parts`]).
    pub(super) parts: Vec<(&'static str, usize, usize)>,
}

/// [`Tenants`]' share that `prelude::prelude` carves, the point the
/// Lagrangian is taken at: the strings, H₀'s sigma and H̃'s response sigma,
/// the active-space integrals and their call's scratch, γ and Γ, the Fock
/// matrices and their and the RDMs' scratch, H's store, H̃'s response, and
/// h, and B where [`layout_past`] holds it on gpu0; pinned, their host ends.
pub(in crate::steps) struct PreludeSpans {
    pub(in crate::steps) strings: StringSpans,
    pub(in crate::steps) sigmas: (SigmaSpans, SigmaSpans),
    pub(in crate::steps) h_eff: Span<f64>,
    pub(in crate::steps) eri: Span<f64>,
    pub(in crate::steps) ppaa: Span<f64>,
    pub(in crate::steps) papa: Span<f64>,
    pub(in crate::steps) active_space: ActiveSpaceScratch<Span<f64>>,
    pub(in crate::steps) gamma: Span<f64>,
    pub(in crate::steps) gamma2: Span<f64>,
    /// F^I, F^A, F and g, `fock::build`'s.
    pub(in crate::steps) matrices: [Span<f64>; 4],
    pub(in crate::steps) fock: Span<f64>,
    pub(in crate::steps) rdm: Span<f64>,
    pub(in crate::steps) store: Span<f64>,
    pub(in crate::steps) response: Response,
    /// h C, then h over every orbital; B on gpu0, [`layout_past`]'s alone.
    pub(in crate::steps) t: Span<f64>,
    pub(in crate::steps) h_mo: Span<f64>,
    pub(in crate::steps) b_mo: Option<Span<f64>>,
    pub(in crate::steps) h_slab: Span<f64>,
    pub(in crate::steps) h_energy: Span<f64>,
    pub(in crate::steps) h_h_eff: Span<f64>,
    pub(in crate::steps) h_eri: Span<f64>,
    pub(in crate::steps) h_sigma: Span<f64>,
    pub(in crate::steps) h_hessian: Span<f64>,
    /// g over the packed pairs on its way down.
    pub(in crate::steps) h_g: Span<f64>,
    /// B over every orbital, the transform's host end, [`layout`]'s B.
    pub(in crate::steps) h_b: Span<f64>,
}

/// `nevpt2_response`'s own [`Tenants`], from the region's start, B on its
/// host end alone, Λ the `Output`'s (`docs/nevpt2_gradient.md`, "What it holds").
///
/// # Errors
/// [`layout_past`]'s.
pub(in crate::steps) fn layout(
    shared: &Shared,
    space: &Space,
    sets: &(StringSet, StringSet),
    pc: bool,
    lwork: impl FnMut(usize) -> Result<usize>,
) -> Result<Tenants> {
    let start = (Layout::new(), Layout::new());
    lay(shared, space, sets, (pc, false), lwork, start)
}

/// [`Tenants`] over `space` and the strings `sets`, PC's walk where `pc`, `lwork` syevd's
/// work at an order on gpu0, laid past `(device, pinned)` (another step's tenants that must
/// start the region); over `[casscf] nroots` past one (a QD state) every root's: H̃'s
/// response at the roots, z every root's, the Lagrangian's QD layout with the QD walks'
/// scratch and SC's perturbers. At one root the layout is the single state's, span for span.
/// B and Λ are on gpu0 too, so the body may read through `h_b` as a free end (another
/// step's pair loop takes Λ down there between its solves); under the uniform perturber
/// space the Lagrangian is the streamed one, B on `h_b` and Λ on the caller's host end.
///
/// # Errors
/// `Unsupported` past a 32-bit extent; [`Pairs::new`]'s, [`SigmaSpans::new`]'s, `lwork`'s, the walk's
/// refusals at these counts and [`lagrangian::Spans::new`]'s.
pub(in crate::steps) fn layout_past(
    shared: &Shared,
    space: &Space,
    sets: &(StringSet, StringSet),
    pc: bool,
    lwork: impl FnMut(usize) -> Result<usize>,
    start: (Layout, Layout),
) -> Result<Tenants> {
    lay(shared, space, sets, (pc, true), lwork, start)
}

/// [`layout`]'s and [`layout_past`]'s, B on gpu0 too with `on_gpu` but under the uniform
/// space, else the streamed Lagrangian.
#[expect(
    clippy::too_many_lines,
    reason = "one layout: every span's length is read off the same counts, in the order they lie"
)]
fn lay(
    shared: &Shared,
    space: &Space,
    sets: &(StringSet, StringSet),
    (pc, on_gpu): (bool, bool),
    mut lwork: impl FnMut(usize) -> Result<usize>,
    (mut device, mut pinned): (Layout, Layout),
) -> Result<Tenants> {
    let dims = &shared.dims;
    let (n, q, a, nc) = (dims.n_ao, dims.eri.n_aux, space.n_act, space.n_core);
    let fits = |e: Option<usize>| e.is_some_and(|e| i32::try_from(e).is_ok());
    if !(fits(q.checked_mul(n).and_then(|x| x.checked_mul(n)))
        && fits(a.checked_pow(6))
        && fits(n.checked_mul(n).and_then(|x| x.checked_mul(a * a))))
    {
        return Err(Error::unsupported(format!(
            "nevpt2_response: {n} orbitals and {q} aux functions over {a} active orbitals \
             pass a 32-bit extent"
        )));
    }
    let (m, count) = (n, Pairs::new(n, nc, a)?.count());
    let dim = sets.0.count() * sets.1.count();
    let roots = shared.options::<CasscfStep>().nroots;
    let f = functional(shared, space);
    // The uniform space's Lagrangian is the streamed one, B and Λ on their
    // host ends alone, [`layout_past`]'s too.
    let uniform = super::uniform::spans(shared);
    let device_b = on_gpu && !uniform;
    let mut parts = Parts::past(&device, &pinned);
    let (m2a2, a4) = (m * m * a * a, a.pow(4));
    let strings = StringSpans::new(&mut device, &mut pinned, sets, true);
    let sigma = |device: &mut Layout| SigmaSpans::new(device, &sets.0, &sets.1);
    let sigmas = (sigma(&mut device)?, sigma(&mut device)?);
    parts.mark("the strings and sigmas", &device, &pinned);
    let h_eff = device.span(a * a);
    let eri = device.span(a4);
    let ppaa = device.span(m2a2);
    let papa = device.span(m2a2);
    let active_space = EriManager::active_space_scratch(&mut device, &dims.eri, (m, a));
    parts.mark("the active-space integrals", &device, &pinned);
    let (gamma, gamma2) = (device.span(a * a), device.span(a4));
    let matrices = [m * m, m * m, m * m, count].map(|len| device.span(len));
    let fock = device.span(fock::scratch_len(n, m, a));
    let rdm = device.span(rdm::scratch_len(a, dim));
    parts.mark("the RDMs and Fock matrices", &device, &pinned);
    let store = device.span(hessian::store_len(n, m, nc, a));
    parts.mark("H's store", &device, &pinned);
    let response = Response::new(
        &mut device,
        &mut pinned,
        &sigmas.0,
        (&sets.0, &sets.1),
        (m, nc, a),
        (roots, 1),
    )
    .deflating(&mut device, &mut pinned);
    parts.mark("H̃'s response", &device, &pinned);
    let t = device.span(n * m);
    let h_mo = device.span(m * m);
    let b_mo = device_b.then(|| device.span(q * m * m));
    let group = ["h over every orbital", "h and B over every orbital"][usize::from(device_b)];
    parts.mark(group, &device, &pinned);
    let coupling = super::nac::states(&shared.config).is_some();
    let seeds = [super::nac::seeds(&shared.config, roots), 1][usize::from(on_gpu)];
    let declared = ((&sets.0, &sets.1), super::prelude::parity(shared, sets));
    let at = (roots, dim, declared.1);
    let walk = scratch::walk(&f, (pc, uniform), &mut lwork, at, (coupling, seeds))?;
    let walk_info = device.span(1);
    // Λ on gpu0 for `layout_past`'s caller alone; `layout`'s is the `Output`'s.
    let adjoint = [m * m, usize::from(device_b) * q * m * m, m * m].map(|len| device.span(len));
    let group = ["the sums' h̄ and X", "the sums' h̄, Λ and X"][usize::from(device_b)];
    parts.mark(group, &device, &pinned);
    let (ab, at) = ((&sets.0, &sets.1), (&dims.eri, roots));
    let lagrangian = match device_b {
        true => Spans::new(&mut device, &mut pinned, &f, ab, at, walk),
        false => Spans::streamed(
            &mut device,
            &mut pinned,
            &f,
            declared,
            at,
            walk,
            (seeds, shared.options::<Nevpt2ResponseStep>().symmetry_gate),
            shared.options::<CasscfStep>().response_solve == ResponseSolve::Coupled,
        ),
    }?;
    parts.mark("the Lagrangian's", &device, &pinned);
    let host = [
        q * a * m,
        2,
        a * a,
        a4,
        sigmas.0.staging_len(),
        host_len(m, nc, a),
        count,
    ];
    let [h_slab, h_energy, h_h_eff, h_eri, h_sigma, h_hessian, h_g] = host.map(|l| pinned.span(l));
    parts.mark("host ends", &device, &pinned);
    let h_b = pinned.span(q * m * m);
    parts.mark("B's host end", &device, &pinned);
    let (h_walk_info, h_zo, h_zc) = (pinned.span(1), pinned.span(count), pinned.span(roots * dim));
    let h_perturbers = pinned.span(usize::from(!pc) * seeds_host(&f.counts, roots, seeds));
    parts.mark("host ends", &device, &pinned);
    let at = (&mut device, &mut pinned);
    let coupling = coupling.then(|| super::nac::Spans::new(at, (n, nc, a), (roots, dim, count)));
    let coupling = coupling.transpose()?;
    let end = super::qd::end(shared, coupling.is_some(), &mut pinned);
    parts.mark("a coupling's", &device, &pinned);
    let at = (&mut device, &mut pinned);
    let dynamic = super::dynamic::Spans::new(shared, at, (n, a), (roots, dim, count))?;
    parts.mark("dynamic weights'", &device, &pinned);
    let at = (&mut device, &mut pinned);
    let edge = (!on_gpu).then(|| super::edge::Spans::new(shared, at, &sigmas.0, sets, lwork));
    let edge = edge.transpose()?.flatten();
    parts.mark("the ensemble's edge", &device, &pinned);
    Ok(Tenants {
        prelude: PreludeSpans {
            strings,
            sigmas,
            h_eff,
            eri,
            ppaa,
            papa,
            active_space,
            gamma,
            gamma2,
            matrices,
            fock,
            rdm,
            store,
            response,
            t,
            h_mo,
            b_mo,
            h_slab,
            h_energy,
            h_h_eff,
            h_eri,
            h_sigma,
            h_hessian,
            h_g,
            h_b,
        },
        walk_info,
        adjoint,
        lagrangian,
        h_walk_info,
        h_perturbers,
        h_zo,
        h_zc,
        coupling,
        end,
        dynamic,
        edge,
        parts: parts.named,
        device,
        pinned,
    })
}

/// h and B over every orbital into `h_mo` (`n_mo²`) on gpu0 and B
/// (`[p][q][Q]`) into the host end `h_b`, which it hands back, and with a
/// `b_mo` up into it on gpu0 too, the upload waited on: h C into `hc`, then
/// Cᵀ (h C), and B by one `EriManager::transform` of C by C. `h` is
/// `n × n` and `c` `n × n`, every orbital an AO's.
///
/// # Errors
/// A gemm's, the transform's, an upload's or a read's failure.
pub(in crate::steps) fn integrals<'s, 'b, 'd: 'b>(
    manager: &EriManager,
    (dims, basis): (&fb_integrals::df_eri::EriDims, &fb_basis::BasisSet),
    held: &mut fb_core_gpu::flow::Held<'_>,
    (h, c, n): (Part<'_, f64>, Part<'_, f64>, usize),
    (hc, h_mo, b_mo, mut h_b): (
        &mut DeviceScratch<'_, f64>,
        &mut DeviceScratch<'_, f64>,
        impl Into<Option<&'b mut DeviceScratch<'d, f64>>>,
        PinnedScratch<'s, f64>,
    ),
) -> Result<PinnedScratch<'s, f64>> {
    let gpu = held.gpu(GPU0);
    // Within an i32: mem_budget refuses n_aux n_ao² past one.
    congruence(
        gpu,
        (n, n, n, n),
        (OP_T, &c),
        &h,
        (OP_N, &c),
        (1.0, 0.0),
        hc,
        h_mo,
    )?;
    manager.transform(dims, basis, held, (c, n), (c, n), (None, &mut h_b[..]))?;
    match b_mo.into() {
        Some(b_mo) => Ok(turn_read!(held.gpu(GPU0).stream().upload(b_mo, h_b)?)?),
        None => Ok(h_b),
    }
}
