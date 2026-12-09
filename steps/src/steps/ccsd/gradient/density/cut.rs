//! The `ccsd_density` step's cut (`docs/ccsd_gradient.md`, "What it
//! holds"): the dress and the density phases cut from `[ccsd]
//! mem_per_gpu` beside the resident amplitudes and multipliers
//! ([`Phases`]); the one layout of each GPU's scratch that `mem_budget`
//! declares and the body carves ([`Tenants`], [`OnGpu`]); and the heap
//! buffers ([`Work`], [`lens`]).

use fb_cc::ccsd::density::DensityPhase;
use fb_cc::ccsd::dress::DressPhase;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, HeapSlab, Layout, Lease, PinnedScratch, Span};

use crate::steps::ccsd::cut::Cut;

/// The two phases the step runs, cut from one grant, the same on every
/// GPU: the dress phase at the converged `t1`, for `B̃_vv`, and the density
/// phase.
#[derive(Clone, Copy, Debug)]
pub(super) struct Phases {
    pub(super) dress: DressPhase,
    pub(super) density: DensityPhase,
}

/// The resident spans on every GPU, into `l`: `[t2, t1]` and `[λ2, λ1]`.
pub(super) fn resident(cut: &Cut, l: &mut Layout) -> [Span<f64>; 2] {
    [l.span(cut.column()), l.span(cut.column())]
}

impl Phases {
    /// The resident tensors' bytes on each GPU, at the 64-byte boundary
    /// the phases' scratch begins at.
    pub(super) fn resident_bytes(cut: &Cut) -> u64 {
        let mut l = Layout::new();
        let _ = resident(cut, &mut l);
        l.bytes().next_multiple_of(64) as u64
    }

    /// The fewest bytes of each GPU the step runs at: the resident tensors
    /// beside the larger of the two phases' leasts.
    pub(super) fn least(cut: &Cut) -> u64 {
        let (q, f, o, v) = (cut.q, cut.f, cut.o, cut.v);
        let phases =
            DressPhase::least_bytes(q, (f, o, v)).max(DensityPhase::least_bytes(q, f, o, v));
        Phases::resident_bytes(cut).saturating_add(phases as u64)
    }

    /// The limit an unset `[ccsd] mem_per_gpu` gives the step past 2 GiB:
    /// its least, or more where the density phase's batch of
    /// [`DENSITY_BATCH`](crate::steps::ccsd::cut::DENSITY_BATCH) aux rows
    /// takes more, beside the resident tensors.
    pub(super) fn wide(cut: &Cut) -> u64 {
        (Phases::least(cut)).max(Phases::resident_bytes(cut).saturating_add(cut.density_grant()))
    }

    /// The two phases within `limit` bytes of each GPU, beside the
    /// resident tensors.
    ///
    /// # Errors
    /// A phase's refusal of a grant under its least, which `mem_budget`
    /// refuses first.
    pub(super) fn within(cut: &Cut, limit: u64) -> Result<Phases> {
        let grant = limit.saturating_sub(Phases::resident_bytes(cut));
        let grant = usize::try_from(grant).unwrap_or(usize::MAX);
        let (q, f, o, v) = (cut.q, cut.f, cut.o, cut.v);
        Ok(Phases {
            dress: DressPhase::new(q, (f, o, v), grant)?,
            density: DensityPhase::new(q, f, o, v, grant)?,
        })
    }
}

/// The step's scratch, one layout for `mem_budget`'s declaration and the
/// body's carving: on every GPU the resident tensors, the phases' one
/// scratch and their pinned ends, `device_common` and `pinned_common`
/// bytes; then on gpu0 alone `H C`, h and h's host end.
pub(super) struct Tenants {
    pub(super) device: Layout,
    pub(super) pinned: Layout,
    pub(super) device_common: usize,
    pub(super) pinned_common: usize,
    pub(super) amps: Span<f64>,
    pub(super) lam: Span<f64>,
    pub(super) phases: Span<f64>,
    pub(super) h_amps: Span<f64>,
    pub(super) h_lam: Span<f64>,
    pub(super) h_dress: Span<f64>,
    pub(super) h_stage: Span<f64>,
    pub(super) h_land: Span<f64>,
    pub(super) hc: Span<f64>,
    pub(super) h: Span<f64>,
    pub(super) h_h: Span<f64>,
}

/// The layout at `cut` and the phases `p`.
pub(super) fn layout_of(cut: &Cut, p: &Phases) -> Tenants {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let [amps, lam] = resident(cut, &mut device);
    let phases = device.span(p.dress.device_len().max(p.density.device_len()));
    let device_common = device.bytes();
    let column = cut.column();
    let h_amps = pinned.span(column);
    let h_lam = pinned.span(column);
    let h_dress = pinned.span(p.dress.staging_len());
    let h_stage = pinned.span(p.density.staging_len());
    let h_land = pinned.span(p.density.landing_len());
    let pinned_common = pinned.bytes();
    let n = cut.f + cut.o + cut.v;
    Tenants {
        amps,
        lam,
        phases,
        h_amps,
        h_lam,
        h_dress,
        h_stage,
        h_land,
        hc: device.span(n * n),
        h: device.span(n * n),
        h_h: pinned.span(n * n),
        device_common,
        pinned_common,
        device,
        pinned,
    }
}

/// One GPU's tenants, carved once.
pub(super) struct OnGpu<'l> {
    /// `[t2, t1]`, the converged amplitudes.
    pub(super) amps: DeviceScratch<'l, f64>,
    /// `[λ2, λ1]`, the converged multipliers.
    pub(super) lam: DeviceScratch<'l, f64>,
    pub(super) phases: DeviceScratch<'l, f64>,
    pub(super) h_amps: Option<PinnedScratch<'l, f64>>,
    pub(super) h_lam: Option<PinnedScratch<'l, f64>>,
    pub(super) h_dress: Option<PinnedScratch<'l, f64>>,
    pub(super) h_stage: Option<PinnedScratch<'l, f64>>,
    pub(super) h_land: Option<PinnedScratch<'l, f64>>,
}

impl<'l> OnGpu<'l> {
    /// GPU `k`'s tenants of `t`, carved from `scratch`.
    pub(super) fn carve(scratch: &'l Lease<'_>, k: usize, t: Tenants) -> OnGpu<'l> {
        OnGpu {
            amps: scratch.device(k, t.amps),
            lam: scratch.device(k, t.lam),
            phases: scratch.device(k, t.phases),
            h_amps: Some(scratch.pinned(k, t.h_amps)),
            h_lam: Some(scratch.pinned(k, t.h_lam)),
            h_dress: Some(scratch.pinned(k, t.h_dress)),
            h_stage: Some(scratch.pinned(k, t.h_stage)),
            h_land: Some(scratch.pinned(k, t.h_land)),
        }
    }
}

/// The phases' host buffers, on the heap, charged by `mem_budget`: the
/// dress phase's four slabs and its batches' shares, of which the density
/// phase reads `B̃_vv`; the ladder's part of Γ̃3_vv; the generalized Fock
/// matrix's shares; and h in the orbitals.
pub(super) struct Work {
    pub(super) oo: HeapSlab<f64>,
    pub(super) vo: HeapSlab<f64>,
    pub(super) ov: HeapSlab<f64>,
    pub(super) vv: HeapSlab<f64>,
    pub(super) shares: HeapSlab<f64>,
    pub(super) lad: HeapSlab<f64>,
    pub(super) fock: HeapSlab<f64>,
    pub(super) h: HeapSlab<f64>,
}

/// Every heap buffer's length at `cut` and `p`: the `Output`'s D, Γ3,
/// `F^g`, x and ℓ³, then [`Work`]'s in its fields' order.
pub(super) fn lens(cut: &Cut, p: &Phases) -> [usize; 13] {
    let [oo, vo, ov, vv, shares] = p.dress.host_lens();
    let (q, f, o, v) = (cut.q, cut.f, cut.o, cut.v);
    let n = f + o + v;
    [
        n * n,
        q * n * n,
        n * n,
        f * o,
        v * (f + o),
        oo,
        vo,
        ov,
        vv,
        shares,
        vv,
        p.density.fock_shares_len(),
        n * n,
    ]
}
