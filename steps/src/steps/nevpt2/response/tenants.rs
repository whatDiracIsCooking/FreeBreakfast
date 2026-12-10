//! `nevpt2_response`'s scratch on gpu0 ([`layout`]): the point the
//! Lagrangian is taken at, as `casscf_response` builds it (the active-space
//! integrals, the root's RDMs, the Fock matrices, H's store and H̃'s
//! response), h and B over every orbital, the class walk's scratch, and
//! [`lagrangian::Spans`]' (`docs/nevpt2_gradient.md`, "What it holds").

use fb_ci::rdm;
use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::StringSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Layout, Span};
use fb_core_gpu::device::PartMut;
use fb_core_gpu::device::syevd_lwork;
use fb_integrals::df_eri::{ActiveSpaceScratch, EriManager};
use fb_mcscf::fock;
use fb_mcscf::hessian::{self, host_len};
use fb_mcscf::nevpt2::adjoint::Built;
use fb_mcscf::nevpt2::adjoint::Functional;
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::lagrangian;
use fb_mcscf::nevpt2::sc::{Batch, ClassEnergies, ClassEnergy};
use fb_mcscf::nevpt2::sc_adjoint::EnergyBars;
use fb_mcscf::nevpt2::{pc_adjoint, sc_adjoint};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::Response;

use crate::bus::Shared;
use crate::steps::nevpt2::Nevpt2Step;
use crate::steps::selection::{Space, StringSpans};

/// The most bytes, of each kind, a class walk's scratch takes backwards:
/// the whole walk's where it is under this, else the widest batch under
/// it, never under one row's, as the energy's walk is bounded
/// (`fb_mcscf::nevpt2::state`).
const WALK_BYTES: usize = 1 << 30;

/// The functional's shape at `space`: every orbital an AO's, the lowest
/// `[nevpt2] frozen_core` of the core frozen and the rest the walk's
/// correlated core (`docs/nevpt2_gradient.md`, "Frozen core").
pub(super) fn functional(shared: &Shared, space: &Space) -> Functional {
    let d = &shared.dims.eri;
    let (nc, a) = (space.n_core, space.n_act);
    let (na, nb) = space.electrons;
    // `Nevpt2Table::check` refuses a count past the reference's core.
    let frozen = shared.options::<Nevpt2Step>().frozen(&shared.dims).min(nc);
    Functional {
        counts: Counts {
            aux: d.n_aux,
            core: nc - frozen,
            act: a,
            virt: d.n_ao - nc - a,
        },
        frozen,
        electrons: na + nb,
    }
}

/// PC's `syevd` work at every order of its largest basis, `max(n_act³, 2
/// n_act²)`; 0 for SC.
pub(super) fn pc_lwork(
    counts: &Counts,
    pc: bool,
    lwork: &mut impl FnMut(usize) -> Result<usize>,
) -> Result<usize> {
    let n = counts.act;
    match pc {
        false => Ok(0),
        true => syevd_lwork(1..=n.pow(3).max(2 * n * n), lwork),
    }
}

/// The `(device, pinned)` doubles of the class walk's scratch backwards:
/// the whole walk's, each kind capped at [`WALK_BYTES`] but never under a
/// batch of one row's, so [`Batch::Budget`] fits the widest batch it holds.
fn walk(counts: &Counts, pc: bool, work: usize) -> Result<(usize, usize)> {
    let of = |batch| match pc {
        false => sc_adjoint::class_energies_adjoint_scratch(counts, batch),
        true => pc_adjoint::class_energies_adjoint_scratch(counts, batch, work),
    };
    let (whole, least) = (of(Batch::Width(0))?, of(Batch::Budget)?);
    let cap = WALK_BYTES / size_of::<f64>();
    let bound = |whole: usize, least: usize| whole.min(least.max(cap));
    Ok((bound(whole.0, least.0), bound(whole.1, least.1)))
}

/// The step's tenants of its scratch on gpu0, and their host ends.
pub(super) struct Tenants {
    pub(super) device: Layout,
    pub(super) pinned: Layout,
    pub(super) strings: StringSpans,
    /// H₀'s sigma and H̃'s response sigma.
    pub(super) sigmas: (SigmaSpans, SigmaSpans),
    pub(super) h_eff: Span<f64>,
    pub(super) eri: Span<f64>,
    pub(super) ppaa: Span<f64>,
    pub(super) papa: Span<f64>,
    pub(super) active_space: ActiveSpaceScratch<Span<f64>>,
    pub(super) gamma: Span<f64>,
    pub(super) gamma2: Span<f64>,
    /// F^I, F^A, F and g, `fock::build`'s.
    pub(super) matrices: [Span<f64>; 4],
    pub(super) fock: Span<f64>,
    pub(super) rdm: Span<f64>,
    pub(super) store: Span<f64>,
    pub(super) response: Response,
    /// h C, then h over every orbital; B over every orbital.
    pub(super) t: Span<f64>,
    pub(super) h_mo: Span<f64>,
    pub(super) b_mo: Span<f64>,
    pub(super) walk_info: Span<i32>,
    /// The sums' h̄, Λ and X, `n_mo²`, `n_aux n_mo²` and `n_mo²`, until they
    /// come down into the `Output`.
    pub(super) adjoint: [Span<f64>; 3],
    pub(super) lagrangian: lagrangian::Spans,
    pub(super) h_slab: Span<f64>,
    pub(super) h_energy: Span<f64>,
    pub(super) h_h_eff: Span<f64>,
    pub(super) h_eri: Span<f64>,
    pub(super) h_sigma: Span<f64>,
    pub(super) h_hessian: Span<f64>,
    /// g over the packed pairs on its way down.
    pub(super) h_g: Span<f64>,
    /// B over every orbital, the transform's host end.
    pub(super) h_b: Span<f64>,
    pub(super) h_walk_info: Span<i32>,
    /// Z and z, the Lagrangian's on the host, on their way up.
    pub(super) h_zo: Span<f64>,
    pub(super) h_zc: Span<f64>,
}

/// [`Tenants`] over `space` and the strings `sets`, PC's walk where `pc`,
/// `lwork` syevd's work at an order on gpu0.
///
/// # Errors
/// [`Pairs::new`]'s, [`SigmaSpans::new`]'s, `lwork`'s, the walk's
/// refusals at these counts and [`lagrangian::Spans::new`]'s.
pub(super) fn layout(
    shared: &Shared,
    space: &Space,
    sets: &(StringSet, StringSet),
    pc: bool,
    mut lwork: impl FnMut(usize) -> Result<usize>,
) -> Result<Tenants> {
    let dims = &shared.dims;
    let (n, q, a, nc) = (dims.n_ao, dims.eri.n_aux, space.n_act, space.n_core);
    let m = n;
    let count = Pairs::new(m, nc, a)?.count();
    let dim = sets.0.count() * sets.1.count();
    let f = functional(shared, space);
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let (m2a2, a4) = (m * m * a * a, a.pow(4));
    let strings = StringSpans::new(&mut device, &mut pinned, sets, true);
    let sigma = |device: &mut Layout| SigmaSpans::new(device, &sets.0, &sets.1);
    let sigmas = (sigma(&mut device)?, sigma(&mut device)?);
    let h_eff = device.span(a * a);
    let eri = device.span(a4);
    let ppaa = device.span(m2a2);
    let papa = device.span(m2a2);
    let active_space = EriManager::active_space_scratch(&mut device, &dims.eri, (m, a));
    let gamma = device.span(a * a);
    let gamma2 = device.span(a4);
    let matrices = [m * m, m * m, m * m, count].map(|len| device.span(len));
    let fock = device.span(fock::scratch_len(n, m, a));
    let rdm = device.span(rdm::scratch_len(a, dim));
    let store = device.span(hessian::store_len(n, m, nc, a));
    let response = Response::new(
        &mut device,
        &mut pinned,
        &sigmas.0,
        (&sets.0, &sets.1),
        (m, nc, a),
        (1, 1),
    );
    let t = device.span(n * m);
    let h_mo = device.span(m * m);
    let b_mo = device.span(q * m * m);
    let work = pc_lwork(&f.counts, pc, &mut lwork)?;
    let walk = walk(&f.counts, pc, work)?;
    let walk_info = device.span(1);
    let adjoint = [m * m, q * m * m, m * m].map(|len| device.span(len));
    let lagrangian = lagrangian::Spans::new(
        &mut device,
        &mut pinned,
        &f,
        (&sets.0, &sets.1),
        (&dims.eri, 1),
        walk,
    )?;
    Ok(Tenants {
        strings,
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
        walk_info,
        adjoint,
        lagrangian,
        h_slab: pinned.span(q * a * m),
        h_energy: pinned.span(2),
        h_h_eff: pinned.span(a * a),
        h_eri: pinned.span(a4),
        h_sigma: pinned.span(sigmas.0.staging_len()),
        h_hessian: pinned.span(host_len(m, nc, a)),
        h_g: pinned.span(count),
        h_b: pinned.span(q * m * m),
        h_walk_info: pinned.span(1),
        h_zo: pinned.span(count),
        h_zc: pinned.span(dim),
        sigmas,
        device,
        pinned,
    })
}

/// The class walk backwards, SC's or PC's at the energy's floor, 0, its
/// widest batch the scratch holds; PC's dropped counts into `dropped`, its
/// energies handed back as SC's, the norms and amplitudes empty, which is
/// all the Lagrangian reads of them.
#[allow(
    clippy::type_complexity,
    reason = "the walk's operands, as the Lagrangian hands them"
)]
pub(super) fn walk_back<'a>(
    pc: bool,
    (gpu, counts, built, bars): (
        &fb_core_gpu::device::GpuResources,
        &fb_mcscf::nevpt2::integrals::Counts,
        &Built<'_>,
        &mut EnergyBars<'_>,
    ),
    (lambda, host, scratch): (
        (&mut PartMut<'_, f64>, usize),
        &mut Option<fb_core_gpu::budget::PinnedScratch<'a, f64>>,
        &mut PartMut<'_, f64>,
    ),
    (host_info, info): (
        &mut Option<fb_core_gpu::budget::PinnedScratch<'_, i32>>,
        &mut fb_core_gpu::budget::DeviceScratch<'_, i32>,
    ),
    dropped: &mut [u64; 8],
) -> Result<ClassEnergies> {
    let (blocks, inputs) = (built.blocks(), built.inputs());
    if !pc {
        return sc_adjoint::class_energies_adjoint(
            gpu,
            counts,
            &blocks,
            &inputs,
            Batch::Budget,
            bars,
            lambda,
            host,
            scratch,
        );
    }
    let e = pc_adjoint::class_energies_adjoint(
        gpu,
        counts,
        &blocks,
        &inputs,
        Batch::Budget,
        0.0,
        bars,
        lambda,
        host,
        host_info,
        scratch,
        info,
    )?;
    for (to, class) in dropped.iter_mut().zip(&e.classes) {
        *to = class.dropped as u64;
    }
    Ok(ClassEnergies {
        classes: e.classes.clone().map(|c| ClassEnergy {
            norm: 0.0,
            energy: c.energy,
            amplitudes: Vec::new(),
        }),
        total: e.total,
    })
}
