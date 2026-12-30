//! The Λ iteration's cut (`docs/ccsd_gradient.md`, "What it holds"):
//! the five phases a Λ turn runs, cut from one grant beside the resident
//! tensors ([`Phases`]); the one layout of each GPU's scratch that a
//! caller's budget declares and its lease carves ([`Tenants`], [`OnGpu`],
//! [`Gpu0`]); and the turn's host buffers on the heap ([`Work`]).

use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Budget, DeviceScratch, HeapBuf, Layout, Lease, PinnedScratch, Span};
use fb_recipes::diis::DiisRing;

use super::LambdaPhase;
use crate::ccsd::OrbitalCounts;
use crate::ccsd::density::DensityPhase;
use crate::ccsd::dress::DressPhase;
use crate::ccsd::iteration::Cut;
use crate::ccsd::ladder::LadderPhase;
use crate::ccsd::residual::ResidualPhase;

/// gpu0, where the sum and the update run.
const GPU0: usize = 0;

/// Holds the phases of a Λ turn, cut from one grant, the same on every GPU.
///
/// They are the dress phase, run once at the converged `t1`; the ladder phase
/// over the exchanged `B̃_vv` with λ2 in `t2`'s place; the residual phase's
/// start, `u`, Φ and Jacobi update; the Λ phase; and the density phase's
/// ladder part and Λ1's residual.
#[derive(Clone, Copy, Debug)]
pub struct Phases {
    /// The dress phase, run once at the converged `t1`.
    pub dress: DressPhase,
    /// The ladder phase, over the exchanged `B̃_vv`.
    pub ladder: LadderPhase,
    /// The residual phase: the start, `u`, Φ and the Jacobi update.
    pub residual: ResidualPhase,
    /// The Λ phase.
    pub lambda: LambdaPhase,
    /// The density phase: Γ̃3's ladder part and Λ1's residual.
    pub density: DensityPhase,
}

impl Phases {
    /// The doubles of the one scratch the five share: the largest's.
    #[must_use]
    pub fn scratch_len(&self) -> usize {
        (self.dress.device_len())
            .max(self.ladder.device_len())
            .max(self.residual.device_len())
            .max(self.lambda.device_len())
            .max(self.density.device_len())
    }

    /// The doubles of the one pinned staging the ladder, the Λ and the
    /// density phases share; the dress phase's is its own, of its exact
    /// length.
    fn staging_len(&self) -> usize {
        (self.ladder.staging_len())
            .max(self.lambda.staging_len())
            .max(self.density.staging_len())
    }

    /// The doubles of the one pinned landing the ladder and the density
    /// phases share.
    fn landing_len(&self) -> usize {
        self.ladder.landing_len().max(self.density.landing_len())
    }
}

/// The resident spans on every GPU, in [`Tenants`]' order, into `l`:
/// `[t2, t1]`, `u`, `(ia|jb)`, `up` (F̃'s blocks, `B̃_oo`, `B̃_vo`, the
/// active orbital energies and `B_ov`, as [`Cut::up_lens`] orders them),
/// `[λ2, λ1]` and the Λ phase's result.
fn resident(cut: &Cut, l: &mut Layout) -> [Span<f64>; 6] {
    let column = cut.column();
    [
        l.span(column),
        l.span(cut.l2()),
        l.span(cut.l2()),
        l.span(cut.up_lens().1),
        l.span(column),
        l.span(column),
    ]
}

/// The resident tensors' bytes on each GPU, at the 64-byte boundary the
/// phases' scratch begins at.
fn resident_bytes(cut: &Cut) -> u64 {
    let mut l = Layout::new();
    let _ = resident(cut, &mut l);
    l.bytes().next_multiple_of(64) as u64
}

/// The fewest bytes of each GPU the iteration runs at: the resident tensors,
/// λ among them, beside the largest of the five phases' leasts.
#[must_use]
pub fn least(cut: &Cut) -> u64 {
    let (q, f, o, v) = (cut.q, cut.f, cut.o, cut.v);
    let phases = (DressPhase::least_bytes(
        q,
        OrbitalCounts {
            n_frz: f,
            n_act: o,
            n_vir: v,
        },
    ))
    .max(LadderPhase::least_bytes(q, o, v))
    .max(ResidualPhase::bytes(q, o, v, 1, 1))
    .max(LambdaPhase::bytes(q, o, v, 1, 1))
    .max(DensityPhase::least_bytes(q, f, o, v));
    resident_bytes(cut).saturating_add(phases as u64)
}

/// The limit an unset grant (`[ccsd] mem_per_gpu`) gives the iteration past 2 GiB: its
/// least, or more where the density phase's batch of
/// [`DENSITY_BATCH`](crate::ccsd::iteration::DENSITY_BATCH) aux rows takes
/// more, beside the resident tensors.
#[must_use]
pub fn wide(cut: &Cut) -> u64 {
    least(cut).max(resident_bytes(cut).saturating_add(cut.density_grant()))
}

/// The five phases within `limit` bytes of each GPU, beside the resident
/// tensors. The Λ phase's grant counts λ, which the resident spans hold,
/// so it is given that beside the others'.
///
/// # Errors
/// A phase's refusal of a grant under its least, which the caller's
/// `mem_budget` refuses first.
pub fn phases(cut: &Cut, limit: u64) -> Result<Phases> {
    let grant = limit.saturating_sub(resident_bytes(cut));
    let grant = usize::try_from(grant).unwrap_or(usize::MAX);
    let (q, f, o, v) = (cut.q, cut.f, cut.o, cut.v);
    let lambda = LambdaPhase::resident_len(o, v).saturating_mul(size_of::<f64>());
    Ok(Phases {
        dress: DressPhase::new(
            q,
            OrbitalCounts {
                n_frz: f,
                n_act: o,
                n_vir: v,
            },
            grant,
        )?,
        ladder: LadderPhase::new(q, o, v, grant)?,
        residual: ResidualPhase::new(q, o, v, grant)?,
        lambda: LambdaPhase::new(q, o, v, grant.saturating_add(lambda))?,
        density: DensityPhase::new(q, f, o, v, grant)?,
    })
}

/// Holds the layout of the step's scratch, one for `mem_budget`'s declaration
/// and the body's carving.
///
/// It covers on every GPU first, the resident tensors then the phases' one
/// scratch, `device_common` and `pinned_common` bytes; then on gpu0 alone,
/// beside the grant, the update's and h's.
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
    u: Span<f64>,
    g: Span<f64>,
    up: Span<f64>,
    lam: Span<f64>,
    out: Span<f64>,
    phases: Span<f64>,
    omega: Span<f64>,
    star: Span<f64>,
    iterates: Span<f64>,
    residuals: Span<f64>,
    gram: Span<f64>,
    coefficients: Span<f64>,
    singular: Span<i32>,
    phi: Span<f64>,
    hc: Span<f64>,
    h: Span<f64>,
    h_up: Span<f64>,
    h_amps: Span<f64>,
    h_out: Span<f64>,
    h_dress: Span<f64>,
    h_stage: Span<f64>,
    h_land: Span<f64>,
    h_phi: Span<f64>,
    h_singular: Span<i32>,
    h_h: Span<f64>,
    h_g1: Span<f64>,
}

/// Φ's two blocks, `Φ_vv` then `Φ_oo`, which gpu0 forms once.
pub(crate) fn phi_len(cut: &Cut) -> usize {
    cut.v * cut.v + cut.o * cut.o
}

/// The layout at `cut`, the phases `p` and a DIIS ring of `space`
/// pairs: what a caller's `mem_budget` declares and its body carves
/// ([`gpu_of`], [`gpu0_of`]).
#[must_use]
pub fn layout_of(cut: &Cut, p: &Phases, space: usize) -> Tenants {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let [amps, u, g, up, lam, out] = resident(cut, &mut device);
    let phases = device.span(p.scratch_len());
    let device_common = device.bytes();
    let column = cut.column();
    let h_up = pinned.span(cut.up_lens().1);
    let h_amps = pinned.span(column);
    let h_out = pinned.span(column);
    let h_dress = pinned.span(p.dress.staging_len());
    let h_stage = pinned.span(p.staging_len());
    let h_land = pinned.span(p.landing_len());
    let pinned_common = pinned.bytes();
    let n = cut.f + cut.o + cut.v;
    Tenants {
        amps,
        u,
        g,
        up,
        lam,
        out,
        phases,
        omega: device.span(column),
        star: device.span(column),
        iterates: device.span(space * column),
        residuals: device.span(space * column),
        gram: device.span(space * space),
        coefficients: device.span(space),
        singular: device.span(1),
        phi: device.span(phi_len(cut)),
        hc: device.span(n * n),
        h: device.span(n * n),
        h_up,
        h_amps,
        h_out,
        h_dress,
        h_stage,
        h_land,
        h_phi: pinned.span(phi_len(cut)),
        h_singular: pinned.span(1),
        h_h: pinned.span(n * n),
        h_g1: pinned.span(cut.o * cut.v),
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
    /// `u = 2 t2 − t2ᵀ`.
    pub u: DeviceScratch<'l, f64>,
    /// The undressed `(ia|jb)`, `[i, j, a, b]`.
    pub g: DeviceScratch<'l, f64>,
    /// What goes up ([`up_at`](crate::ccsd::iteration::up_at)).
    pub up: DeviceScratch<'l, f64>,
    /// `[λ2, λ1]`.
    pub lam: DeviceScratch<'l, f64>,
    /// The Λ phase's result.
    pub out: DeviceScratch<'l, f64>,
    /// The phases' one scratch.
    pub phases: DeviceScratch<'l, f64>,
    /// `up`'s host end.
    pub h_up: Option<PinnedScratch<'l, f64>>,
    /// The amplitudes' and λ's host end.
    pub h_amps: Option<PinnedScratch<'l, f64>>,
    /// The Λ phase's result's host end.
    pub h_out: Option<PinnedScratch<'l, f64>>,
    /// The dress phase's staging.
    pub h_dress: Option<PinnedScratch<'l, f64>>,
    /// The ladder, Λ and density phases' staging.
    pub h_stage: Option<PinnedScratch<'l, f64>>,
    /// The ladder and density phases' landing.
    pub h_land: Option<PinnedScratch<'l, f64>>,
}

/// gpu0's tenants beside the grant, carved once: the turn's g, which the
/// update turns into its step, the extrapolation and the ring; Φ; h C and
/// h in the orbitals; their host ends, and g1's on its way up.
pub struct Gpu0<'l> {
    /// The turn's g, which the update turns into its step.
    pub omega: DeviceScratch<'l, f64>,
    /// The extrapolation.
    pub star: DeviceScratch<'l, f64>,
    /// The DIIS ring.
    pub ring: DiisRing<'l>,
    /// Φ, `Φ_vv` then `Φ_oo`.
    pub phi: DeviceScratch<'l, f64>,
    /// `H C`.
    pub hc: DeviceScratch<'l, f64>,
    /// h in the orbitals.
    pub h: DeviceScratch<'l, f64>,
    /// Φ's host end.
    pub h_phi: Option<PinnedScratch<'l, f64>>,
    /// The ring's flag's host end.
    pub h_singular: Option<PinnedScratch<'l, i32>>,
    /// h's host end.
    pub h_h: Option<PinnedScratch<'l, f64>>,
    /// g1's host end, on its way up.
    pub h_g1: Option<PinnedScratch<'l, f64>>,
}

/// One GPU's tenants of `t`, carved from `scratch`.
#[must_use]
pub fn gpu_of<'l>(scratch: &'l Lease<'_>, k: usize, t: Tenants) -> OnGpu<'l> {
    OnGpu {
        amps: scratch.device(k, t.amps),
        u: scratch.device(k, t.u),
        g: scratch.device(k, t.g),
        up: scratch.device(k, t.up),
        lam: scratch.device(k, t.lam),
        out: scratch.device(k, t.out),
        phases: scratch.device(k, t.phases),
        h_up: Some(scratch.pinned(k, t.h_up)),
        h_amps: Some(scratch.pinned(k, t.h_amps)),
        h_out: Some(scratch.pinned(k, t.h_out)),
        h_dress: Some(scratch.pinned(k, t.h_dress)),
        h_stage: Some(scratch.pinned(k, t.h_stage)),
        h_land: Some(scratch.pinned(k, t.h_land)),
    }
}

/// gpu0's tenants of `t`, carved from `scratch`.
#[must_use]
pub fn gpu0_of<'l>(scratch: &'l Lease<'_>, t: Tenants) -> Gpu0<'l> {
    Gpu0 {
        omega: scratch.device(GPU0, t.omega),
        star: scratch.device(GPU0, t.star),
        ring: DiisRing {
            iterates: scratch.device(GPU0, t.iterates),
            residuals: scratch.device(GPU0, t.residuals),
            gram: scratch.device(GPU0, t.gram),
            coefficients: scratch.device(GPU0, t.coefficients),
            singular: scratch.device(GPU0, t.singular),
            energy: None,
        },
        phi: scratch.device(GPU0, t.phi),
        hc: scratch.device(GPU0, t.hc),
        h: scratch.device(GPU0, t.h),
        h_phi: Some(scratch.pinned(GPU0, t.h_phi)),
        h_singular: Some(scratch.pinned(GPU0, t.h_singular)),
        h_h: Some(scratch.pinned(GPU0, t.h_h)),
        h_g1: Some(scratch.pinned(GPU0, t.h_g1)),
    }
}

/// Holds a turn's host buffers, on the heap and charged by `mem_budget`.
///
/// They are the dress phase's four slabs and its batches' shares and F̃, once
/// at the converged `t1`; `B̃_vv` with its virtual indices exchanged; the
/// ladder's slices of every GPU but gpu0, on their way to gpu0's sum; the
/// density phase's ladder part of Γ̃3 and its batches' g1 shares; and h in
/// the orbitals.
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
    /// F̃, `n_mo × n_mo` row-major.
    pub fock: HeapBuf<f64>,
    /// `B̃_vv` with its virtual indices exchanged.
    pub exchanged: HeapBuf<f64>,
    /// The ladder's slices of every GPU but gpu0.
    pub slices: HeapBuf<f64>,
    /// The density phase's ladder part of Γ̃3.
    pub lad: HeapBuf<f64>,
    /// The density phase's batches' g1 shares.
    pub g1: HeapBuf<f64>,
    /// h in the orbitals, `n_mo × n_mo`.
    pub h: HeapBuf<f64>,
}

impl Work {
    /// Its buffers' lengths at `cut` and `p`, in its fields' order.
    #[must_use]
    pub fn lens(cut: &Cut, p: &Phases) -> [usize; 11] {
        let [oo, vo, ov, vv, shares] = p.dress.host_lens();
        let n = cut.f + cut.o + cut.v;
        [
            oo,
            vo,
            ov,
            vv,
            shares,
            n * n,
            vv,
            p.ladder.slices_len(),
            vv,
            p.density.batch_tasks() * cut.o * cut.v,
            n * n,
        ]
    }

    /// The buffers charged on `budget`'s heap at `lens`.
    #[must_use]
    pub fn budget(lens: [usize; 11], budget: &Budget<'_>) -> Self {
        let [oo, vo, ov, vv, shares, fock, exchanged, slices, lad, g1, h] =
            lens.map(|l| budget.heap(l));
        Self {
            oo,
            vo,
            ov,
            vv,
            shares,
            fock,
            exchanged,
            slices,
            lad,
            g1,
            h,
        }
    }
}
