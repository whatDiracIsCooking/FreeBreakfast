//! The densities' cut (`docs/ccsd_gradient.md`, "What it holds"): the
//! dress and the density phases cut from one grant beside the resident
//! amplitudes and multipliers ([`Phases`]); the one layout of each GPU's
//! scratch that a caller's `mem_budget` declares and its body carves
//! ([`Tenants`], [`OnGpu`], [`Gpu0`]); and the heap buffers ([`Work`],
//! [`lens`]).

use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, HeapBuf, Layout, Lease, PinnedScratch, Span};

use super::DensityPhase;
use crate::ccsd::OrbitalCounts;
use crate::ccsd::dress::DressPhase;
use crate::ccsd::iteration::Cut;

/// gpu0, where h is formed.
const GPU0: usize = 0;

/// The two phases the step runs, cut from one grant, the same on every
/// GPU: the dress phase at the converged `t1`, for `B̃_vv`, and the density
/// phase.
#[derive(Clone, Copy, Debug)]
pub struct Phases {
    /// The dress phase at the converged `t1`.
    pub dress: DressPhase,
    /// The density phase.
    pub density: DensityPhase,
}

/// The resident spans on every GPU, into `l`: `[t2, t1]` and `[λ2, λ1]`.
fn resident(cut: &Cut, l: &mut Layout) -> [Span<f64>; 2] {
    [l.span(cut.column()), l.span(cut.column())]
}

impl Phases {
    /// The resident tensors' bytes on each GPU, at the 64-byte boundary
    /// the phases' scratch begins at.
    #[must_use]
    pub fn resident_bytes(cut: &Cut) -> u64 {
        let mut l = Layout::new();
        let _ = resident(cut, &mut l);
        l.bytes().next_multiple_of(64) as u64
    }

    /// The fewest bytes of each GPU the densities run at: the resident tensors
    /// beside the larger of the two phases' leasts.
    #[must_use]
    pub fn least(cut: &Cut) -> u64 {
        let (q, f, o, v) = (cut.q, cut.f, cut.o, cut.v);
        let phases = DressPhase::least_bytes(
            q,
            OrbitalCounts {
                n_frz: f,
                n_act: o,
                n_vir: v,
            },
        )
        .max(DensityPhase::least_bytes(q, f, o, v));
        Self::resident_bytes(cut).saturating_add(phases as u64)
    }

    /// The limit an unset grant (`[ccsd] mem_per_gpu`) gives the densities
    /// past 2 GiB:
    /// its least, or more where the density phase's batch of
    /// [`DENSITY_BATCH`](crate::ccsd::iteration::DENSITY_BATCH) aux rows
    /// takes more, beside the resident tensors.
    #[must_use]
    pub fn wide(cut: &Cut) -> u64 {
        (Self::least(cut)).max(Self::resident_bytes(cut).saturating_add(cut.density_grant()))
    }

    /// The two phases within `limit` bytes of each GPU, beside the
    /// resident tensors.
    ///
    /// # Errors
    /// A phase's refusal of a grant under its least, which the caller's
    /// `mem_budget` refuses first.
    pub fn within(cut: &Cut, limit: u64) -> Result<Self> {
        let grant = limit.saturating_sub(Self::resident_bytes(cut));
        let grant = usize::try_from(grant).unwrap_or(usize::MAX);
        let (q, f, o, v) = (cut.q, cut.f, cut.o, cut.v);
        Ok(Self {
            dress: DressPhase::new(
                q,
                OrbitalCounts {
                    n_frz: f,
                    n_act: o,
                    n_vir: v,
                },
                grant,
            )?,
            density: DensityPhase::new(q, f, o, v, grant)?,
        })
    }
}

/// Holds the layout of the step's scratch, one for `mem_budget`'s declaration
/// and the body's carving.
///
/// It covers on every GPU the resident tensors, the phases' one scratch and
/// their pinned ends, `device_common` and `pinned_common` bytes; then on gpu0
/// alone `H C`, h and h's host end.
pub struct Tenants {
    /// Every device span, gpu0's beside the grant last.
    pub device: Layout,
    /// Every pinned span, gpu0's last.
    pub pinned: Layout,
    /// The device bytes every GPU holds.
    pub device_common: usize,
    /// The pinned bytes every GPU holds.
    pub pinned_common: usize,
    amps: Span<f64>,
    lam: Span<f64>,
    phases: Span<f64>,
    h_amps: Span<f64>,
    h_lam: Span<f64>,
    h_dress: Span<f64>,
    h_stage: Span<f64>,
    h_land: Span<f64>,
    hc: Span<f64>,
    h: Span<f64>,
    h_h: Span<f64>,
}

/// The layout at `cut` and the phases `p`.
#[must_use]
pub fn layout_of(cut: &Cut, p: &Phases) -> Tenants {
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
pub struct OnGpu<'l> {
    /// `[t2, t1]`, the converged amplitudes.
    pub amps: DeviceScratch<'l, f64>,
    /// `[λ2, λ1]`, the converged multipliers.
    pub lam: DeviceScratch<'l, f64>,
    /// The phases' one scratch.
    pub phases: DeviceScratch<'l, f64>,
    /// The amplitudes' host end.
    pub h_amps: Option<PinnedScratch<'l, f64>>,
    /// The multipliers' host end.
    pub h_lam: Option<PinnedScratch<'l, f64>>,
    /// The dress phase's staging.
    pub h_dress: Option<PinnedScratch<'l, f64>>,
    /// The density phase's staging.
    pub h_stage: Option<PinnedScratch<'l, f64>>,
    /// The density phase's landing.
    pub h_land: Option<PinnedScratch<'l, f64>>,
}

impl<'l> OnGpu<'l> {
    /// GPU `k`'s tenants of `t`, carved from `scratch`.
    #[must_use]
    pub fn carve(scratch: &'l Lease<'_>, k: usize, t: Tenants) -> Self {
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

/// gpu0's tenants beside the grant, carved once: `H C`, h in the
/// orbitals, and h's host end.
pub struct Gpu0<'l> {
    /// `H C`.
    pub hc: DeviceScratch<'l, f64>,
    /// h in the orbitals.
    pub h: DeviceScratch<'l, f64>,
    /// h's host end.
    pub h_h: Option<PinnedScratch<'l, f64>>,
}

impl<'l> Gpu0<'l> {
    /// gpu0's tenants of `t`, carved from `scratch`.
    #[must_use]
    pub fn carve(scratch: &'l Lease<'_>, t: Tenants) -> Self {
        Gpu0 {
            hc: scratch.device(GPU0, t.hc),
            h: scratch.device(GPU0, t.h),
            h_h: Some(scratch.pinned(GPU0, t.h_h)),
        }
    }
}

/// Holds the host buffers of the step's phases, on the heap and charged by
/// `mem_budget`.
///
/// They are the dress phase's four slabs and its batches' shares, of which
/// the density phase reads `B̃_vv`; the ladder's part of Γ̃3_vv; the
/// generalized Fock matrix's shares; and h in the orbitals.
pub struct Work {
    /// `B̃_oo`'s slab.
    pub oo: HeapBuf<f64>,
    /// `B̃_vo`'s slab.
    pub vo: HeapBuf<f64>,
    /// `B_ov`'s slab, undressed.
    pub ov: HeapBuf<f64>,
    /// `B̃_vv`'s slab.
    pub vv: HeapBuf<f64>,
    /// The dress batches' shares of F̃.
    pub shares: HeapBuf<f64>,
    /// The ladder's part of Γ̃3_vv.
    pub lad: HeapBuf<f64>,
    /// The generalized Fock matrix's shares.
    pub fock: HeapBuf<f64>,
    /// h in the orbitals, `n_mo × n_mo`.
    pub h: HeapBuf<f64>,
}

/// Every heap buffer's length at `cut` and `p`: the `Output`'s D, Γ3,
/// `F^g`, x and ℓ³, then [`Work`]'s in its fields' order.
#[must_use]
pub fn lens(cut: &Cut, p: &Phases) -> [usize; 13] {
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
