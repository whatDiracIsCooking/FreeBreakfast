//! The `ccsd_lambda` step's cut (`docs/ccsd_gradient.md`, "What it
//! holds"): the five phases a Λ turn runs, cut from `[ccsd] mem_per_gpu`
//! beside the resident tensors ([`Phases`]); the one layout of each GPU's
//! scratch that `mem_budget` declares and the body carves ([`Tenants`],
//! [`OnGpu`], [`Gpu0`]); and the turn's host buffers on the heap
//! ([`Work`]).

use fb_cc::ccsd::density::DensityPhase;
use fb_cc::ccsd::dress::DressPhase;
use fb_cc::ccsd::ladder::LadderPhase;
use fb_cc::ccsd::lambda::LambdaPhase;
use fb_cc::ccsd::residual::ResidualPhase;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Budget, DeviceScratch, HeapSlab, Layout, Lease, PinnedScratch, Span};
use fb_recipes::diis::DiisRing;

use crate::steps::GPU0;
use crate::steps::ccsd::cut::Cut;

/// The phases of a Λ turn, cut from one grant, the same on every GPU: the
/// dress phase, run once at the converged `t1`; the ladder phase over the
/// exchanged `B̃_vv` with λ2 in `t2`'s place; the residual phase's start,
/// `u`, Φ and Jacobi update; the Λ phase; and the density phase's ladder
/// part and Λ1's residual.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Phases {
    pub(crate) dress: DressPhase,
    pub(crate) ladder: LadderPhase,
    pub(crate) residual: ResidualPhase,
    pub(crate) lambda: LambdaPhase,
    pub(crate) density: DensityPhase,
}

impl Phases {
    /// The doubles of the one scratch the five share: the largest's.
    pub(crate) fn scratch_len(&self) -> usize {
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

/// The fewest bytes of each GPU the step runs at: the resident tensors,
/// λ among them, beside the largest of the five phases' leasts.
pub(crate) fn least(cut: &Cut) -> u64 {
    let (q, f, o, v) = (cut.q, cut.f, cut.o, cut.v);
    let phases = (DressPhase::least_bytes(q, (f, o, v)))
        .max(LadderPhase::least_bytes(q, o, v))
        .max(ResidualPhase::bytes(q, o, v, 1, 1))
        .max(LambdaPhase::bytes(q, o, v, 1, 1))
        .max(DensityPhase::least_bytes(q, f, o, v));
    resident_bytes(cut).saturating_add(phases as u64)
}

/// The limit an unset `[ccsd] mem_per_gpu` gives the step past 2 GiB: its
/// least, or more where the density phase's batch of
/// [`DENSITY_BATCH`](crate::steps::ccsd::cut::DENSITY_BATCH) aux rows takes
/// more, beside the resident tensors.
pub(crate) fn wide(cut: &Cut) -> u64 {
    least(cut).max(resident_bytes(cut).saturating_add(cut.density_grant()))
}

/// The five phases within `limit` bytes of each GPU, beside the resident
/// tensors. The Λ phase's grant counts λ, which the resident spans hold,
/// so it is given that beside the others'.
///
/// # Errors
/// A phase's refusal of a grant under its least, which `mem_budget`
/// refuses first.
pub(crate) fn phases(cut: &Cut, limit: u64) -> Result<Phases> {
    let grant = limit.saturating_sub(resident_bytes(cut));
    let grant = usize::try_from(grant).unwrap_or(usize::MAX);
    let (q, f, o, v) = (cut.q, cut.f, cut.o, cut.v);
    let lambda = LambdaPhase::resident_len(o, v).saturating_mul(size_of::<f64>());
    Ok(Phases {
        dress: DressPhase::new(q, (f, o, v), grant)?,
        ladder: LadderPhase::new(q, o, v, grant)?,
        residual: ResidualPhase::new(q, o, v, grant)?,
        lambda: LambdaPhase::new(q, o, v, grant.saturating_add(lambda))?,
        density: DensityPhase::new(q, f, o, v, grant)?,
    })
}

/// The step's scratch, one layout for `mem_budget`'s declaration and the
/// body's carving: on every GPU first, the resident tensors then the
/// phases' one scratch, `device_common` and `pinned_common` bytes; then
/// on gpu0 alone, beside the grant, the update's and h's.
pub(crate) struct Tenants {
    pub(crate) device: Layout,
    pub(crate) pinned: Layout,
    pub(crate) device_common: usize,
    pub(crate) pinned_common: usize,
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
}

/// Φ's two blocks, `Φ_vv` then `Φ_oo`, which gpu0 forms once.
pub(crate) fn phi_len(cut: &Cut) -> usize {
    cut.v * cut.v + cut.o * cut.o
}

/// The layout at `cut`, the phases `p` and a ring of `space` pairs.
pub(crate) fn layout_of(cut: &Cut, p: &Phases, space: usize) -> Tenants {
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
        device_common,
        pinned_common,
        device,
        pinned,
    }
}

/// One GPU's tenants, carved once.
pub(crate) struct OnGpu<'l> {
    /// `[t2, t1]`, the converged amplitudes.
    pub(crate) amps: DeviceScratch<'l, f64>,
    pub(crate) u: DeviceScratch<'l, f64>,
    /// The undressed `(ia|jb)`, `[i, j, a, b]`.
    pub(crate) g: DeviceScratch<'l, f64>,
    pub(crate) up: DeviceScratch<'l, f64>,
    /// `[λ2, λ1]`.
    pub(crate) lam: DeviceScratch<'l, f64>,
    /// The Λ phase's result.
    pub(crate) out: DeviceScratch<'l, f64>,
    pub(crate) phases: DeviceScratch<'l, f64>,
    pub(crate) h_up: Option<PinnedScratch<'l, f64>>,
    pub(crate) h_amps: Option<PinnedScratch<'l, f64>>,
    pub(crate) h_out: Option<PinnedScratch<'l, f64>>,
    pub(crate) h_dress: Option<PinnedScratch<'l, f64>>,
    pub(crate) h_stage: Option<PinnedScratch<'l, f64>>,
    pub(crate) h_land: Option<PinnedScratch<'l, f64>>,
}

/// gpu0's tenants beside the grant, carved once: the update's Ω, the
/// extrapolation and the ring; Φ; h C and h in the orbitals; their host
/// ends.
pub(crate) struct Gpu0<'l> {
    pub(crate) omega: DeviceScratch<'l, f64>,
    pub(crate) star: DeviceScratch<'l, f64>,
    pub(crate) ring: DiisRing<'l>,
    pub(crate) phi: DeviceScratch<'l, f64>,
    pub(crate) hc: DeviceScratch<'l, f64>,
    pub(crate) h: DeviceScratch<'l, f64>,
    pub(crate) h_phi: Option<PinnedScratch<'l, f64>>,
    pub(crate) h_singular: Option<PinnedScratch<'l, i32>>,
    pub(crate) h_h: Option<PinnedScratch<'l, f64>>,
}

/// One GPU's tenants of `t`, carved from `scratch`.
pub(crate) fn gpu_of<'l>(scratch: &'l Lease<'_>, k: usize, t: Tenants) -> OnGpu<'l> {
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
pub(crate) fn gpu0_of<'l>(scratch: &'l Lease<'_>, t: Tenants) -> Gpu0<'l> {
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
    }
}

/// The turn's host buffers, on the heap, charged by `mem_budget`: the
/// dress phase's four slabs and its batches' shares and F̃, once at the
/// converged `t1`; `B̃_vv` with its virtual indices exchanged; the
/// ladder's slices, whose buffer then takes the residual, and their
/// gathered `t̄^lad`; the Λ phase's gathered rows with g1; the density
/// phase's ladder part of Γ̃3 and its batches' g1 shares; and h in the
/// orbitals.
pub(crate) struct Work {
    pub(crate) oo: HeapSlab<f64>,
    pub(crate) vo: HeapSlab<f64>,
    pub(crate) ov: HeapSlab<f64>,
    pub(crate) vv: HeapSlab<f64>,
    pub(crate) shares: HeapSlab<f64>,
    pub(crate) fock: HeapSlab<f64>,
    pub(crate) exchanged: HeapSlab<f64>,
    pub(crate) slices: HeapSlab<f64>,
    pub(crate) ladder: HeapSlab<f64>,
    pub(crate) residual: HeapSlab<f64>,
    pub(crate) lad: HeapSlab<f64>,
    pub(crate) g1: HeapSlab<f64>,
    pub(crate) h: HeapSlab<f64>,
}

impl Work {
    /// Its buffers' lengths at `cut` and `p`, in its fields' order.
    pub(crate) fn lens(cut: &Cut, p: &Phases) -> [usize; 13] {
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
            cut.column(),
            cut.l2(),
            cut.column(),
            vv,
            p.density.batch_tasks() * cut.o * cut.v,
            n * n,
        ]
    }

    /// The buffers charged on `budget`'s heap at `lens`.
    pub(crate) fn budget(lens: [usize; 13], budget: &Budget<'_>) -> Work {
        let [
            oo,
            vo,
            ov,
            vv,
            shares,
            fock,
            exchanged,
            slices,
            ladder,
            residual,
            lad,
            g1,
            h,
        ] = lens.map(|l| budget.heap(l));
        Work {
            oo,
            vo,
            ov,
            vv,
            shares,
            fock,
            exchanged,
            slices,
            ladder,
            residual,
            lad,
            g1,
            h,
        }
    }
}
