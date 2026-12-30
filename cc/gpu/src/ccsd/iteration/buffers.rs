//! The iteration's buffers: the turn's host buffers on the heap
//! ([`Work`]), each GPU's tenants carved once from the caller's lease
//! ([`OnGpu`], and gpu0's [`Gpu0`]), and the layout of what goes up each
//! turn ([`up_at`], [`fill_fock`]).

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, DeviceScratch, HeapBuf, Lease, PinnedScratch};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, part, part_mut,
    split_at_mut,
};
use fb_core_gpu::turn_read;
use fb_recipes::congruence;
use fb_recipes::diis::DiisRing;

use super::GPU0;
use super::cut::{Cut, Phases, Tenants, scalars_len};
use crate::ccsd::Vv;

/// Holds a turn's host buffers, on the heap and charged by `mem_budget`.
///
/// They are the dress phase's four slabs and its batches' shares, F̃, and the
/// ladder's slices of every GPU but gpu0, on their way to gpu0's sum.
/// `B̃_vv`'s slab is empty where one GPU holds it ([`Phases::held`]).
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
    /// The ladder's slices of every GPU but gpu0.
    pub slices: HeapBuf<f64>,
}

impl Work {
    /// Its buffers' lengths at `cut` and `p` over `n` GPUs, in its
    /// fields' order.
    #[must_use]
    pub fn lens(cut: &Cut, p: &Phases, n: usize) -> [usize; 7] {
        let [oo, vo, ov, vv, shares] = p.dress.host_lens();
        let vv = if p.held && n == 1 { 0 } else { vv };
        let n = cut.f + cut.o + cut.v;
        [oo, vo, ov, vv, shares, n * n, p.ladder.slices_len()]
    }

    /// The buffers charged on `budget`'s heap at `lens`.
    #[must_use]
    pub fn budget(lens: [usize; 7], budget: &Budget<'_>) -> Self {
        let [oo, vo, ov, vv, shares, fock, slices] = lens.map(|l| budget.heap(l));
        Self {
            oo,
            vo,
            ov,
            vv,
            shares,
            fock,
            slices,
        }
    }
}

/// One GPU's tenants, carved once. Each is [`Tenants`]' span of its
/// name; a pinned one is `None` while a copy holds it.
pub struct OnGpu<'l> {
    /// The amplitude vector `[t2, t1]`.
    pub amps: DeviceScratch<'l, f64>,
    /// `u = 2 t2 − t2ᵀ`.
    pub u: DeviceScratch<'l, f64>,
    /// The undressed `(ia|jb)`.
    pub g: DeviceScratch<'l, f64>,
    /// What goes up ([`up_at`]).
    pub up: DeviceScratch<'l, f64>,
    /// The residual phase's result.
    pub out: DeviceScratch<'l, f64>,
    /// `B̃_vv`, held through the turn; empty where it is not.
    pub vv: DeviceScratch<'l, f64>,
    /// The phases' one scratch.
    pub phases: DeviceScratch<'l, f64>,
    /// `up`'s host end.
    pub h_up: Option<PinnedScratch<'l, f64>>,
    /// The amplitudes' host end.
    pub h_amps: Option<PinnedScratch<'l, f64>>,
    /// The residual's result's host end.
    pub h_out: Option<PinnedScratch<'l, f64>>,
    /// The dress phase's staging.
    pub h_dress: Option<PinnedScratch<'l, f64>>,
    /// The ladder phase's staging.
    pub h_ladder: Option<PinnedScratch<'l, f64>>,
    /// The ladder phase's landing.
    pub h_landing: Option<PinnedScratch<'l, f64>>,
    /// The residual phase's staging.
    pub h_residual: Option<PinnedScratch<'l, f64>>,
}

/// gpu0's update tenants, carved once: each [`Tenants`]' span of its
/// name, and the DIIS ring over theirs.
pub struct Gpu0<'l> {
    /// The update's Ω.
    pub omega: DeviceScratch<'l, f64>,
    /// The extrapolation.
    pub star: DeviceScratch<'l, f64>,
    /// The DIIS ring over gpu0's spans.
    pub ring: DiisRing<'l>,
    /// The turn's scalars, `E`, `‖Δt‖²`, `Φ_vv` and `Φ_oo`.
    pub scalars: DeviceScratch<'l, f64>,
    /// The scalars' host end.
    pub h_scalars: Option<PinnedScratch<'l, f64>>,
    /// The ring's flag's host end.
    pub h_singular: Option<PinnedScratch<'l, i32>>,
}

/// `B̃_vv` as the ladder and residual phases read it: `vv`, held on this
/// GPU through the turn ([`Phases::held`]), or else `host`, its slab.
pub(crate) fn b_vv<'a>(held: bool, vv: &'a DeviceScratch<'_, f64>, host: &'a [f64]) -> Vv<'a> {
    if held {
        Vv::Device(part(vv, 0, vv.len()))
    } else {
        Vv::Host(host)
    }
}

/// A pinned buffer that is home: every one is between the calls that
/// take it.
///
/// # Errors
/// `InvalidConfig` for one a copy still holds.
pub fn home<T>(buffer: &mut Option<T>) -> Result<T> {
    buffer
        .take()
        .ok_or_else(|| Error::config("the ccsd step's pinned buffer is held by a copy"))
}

/// The offsets in `up` ([`Cut::up_lens`]): F̃'s four blocks, `B̃_oo`,
/// `B̃_vo`, the orbital energies and `B_ov`.
#[must_use]
pub fn up_at(c: &Cut) -> [(usize, usize); 8] {
    let (q, o, v) = (c.q, c.o, c.v);
    let lens = [
        o * v,
        v * o,
        o * o,
        v * v,
        q * o * o,
        q * v * o,
        o + v,
        q * o * v,
    ];
    let mut at = 0;
    lens.map(|len| {
        at += len;
        (at - len, len)
    })
}

/// `F̃_ov`'s index among the blocks of `up` ([`up_at`]), and of the EOM
/// sigma's first-order `up_x`, laid out the same.
pub(crate) const UP_F_OV: usize = 0;
/// `F̃_vo`'s index among the blocks.
pub(crate) const UP_F_VO: usize = 1;
/// `F′_oo`'s index among the blocks.
pub(crate) const UP_F_OO: usize = 2;
/// `F′_vv`'s index among the blocks.
pub(crate) const UP_F_VV: usize = 3;
/// `B̃_oo`'s index among the blocks.
pub(crate) const UP_OO: usize = 4;
/// `B̃_vo`'s index among the blocks.
pub(crate) const UP_VO: usize = 5;
/// `B_ov`'s index among the blocks.
pub(crate) const UP_OV: usize = 7;

/// F̃'s four blocks as the residual phase takes them into the head of
/// `up`: `F̃_ov`, `F̃_vo`, `F′_oo = F̃_oo + Φ_oo` and `F′_vv = F̃_vv −
/// Φ_vv`, from F̃ (`n_mo × n_mo` row-major) and the last Φ, `phi`, `Φ_vv`
/// then `Φ_oo`.
pub fn fill_fock(c: &Cut, fock: &[f64], phi: &[f64], up: &mut [f64]) {
    let (f, o, v) = (c.f, c.o, c.v);
    let (nocc, n) = (f + o, f + o + v);
    let at = up_at(c);
    let (phi_vv, phi_oo) = phi.split_at(v * v);
    for k in 0..o {
        for c_ in 0..v {
            up[at[0].0 + c_ + v * k] = fock[(f + k) * n + nocc + c_];
            up[at[1].0 + k + o * c_] = fock[(nocc + c_) * n + f + k];
        }
        for j in 0..o {
            up[at[2].0 + j + o * k] = fock[(f + k) * n + f + j] + phi_oo[j + o * k];
        }
    }
    for b in 0..v {
        for c_ in 0..v {
            up[at[3].0 + c_ + v * b] = fock[(nocc + b) * n + nocc + c_] - phi_vv[c_ + v * b];
        }
    }
}

/// One GPU's tenants of `t`, carved from `scratch`.
#[must_use]
pub fn carve<'l>(scratch: &'l Lease<'_>, k: usize, t: Tenants) -> OnGpu<'l> {
    OnGpu {
        amps: scratch.device(k, t.amps),
        u: scratch.device(k, t.u),
        g: scratch.device(k, t.g),
        up: scratch.device(k, t.up),
        out: scratch.device(k, t.out),
        vv: scratch.device(k, t.vv),
        phases: scratch.device(k, t.phases),
        h_up: Some(scratch.pinned(k, t.h_up)),
        h_amps: Some(scratch.pinned(k, t.h_amps)),
        h_out: Some(scratch.pinned(k, t.h_out)),
        h_dress: Some(scratch.pinned(k, t.h_dress)),
        h_ladder: Some(scratch.pinned(k, t.h_ladder)),
        h_landing: Some(scratch.pinned(k, t.h_landing)),
        h_residual: Some(scratch.pinned(k, t.h_residual)),
    }
}

/// gpu0's update tenants of `t`, carved from `scratch`.
#[must_use]
pub fn carve_gpu0<'l>(scratch: &'l Lease<'_>, t: Tenants) -> Gpu0<'l> {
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
        scalars: scratch.device(GPU0, t.scalars),
        h_scalars: Some(scratch.pinned(GPU0, t.h_scalars)),
        h_singular: Some(scratch.pinned(GPU0, t.h_singular)),
    }
}

/// On gpu0, from its amplitudes, `u` and `(ia|jb)`: the energy into the
/// scalars' head, Φ after `‖Δt‖²`.
///
/// # Errors
/// The residual phase's energy's or Φ's failure.
pub fn energy_and_phi(
    gpu: &GpuResources,
    (c, p): (&Cut, &Phases),
    on: &mut OnGpu<'_>,
    zero: &mut Gpu0<'_>,
) -> Status {
    let (l2, ov) = (c.l2(), c.o * c.v);
    let (t2, t1) = (part(&on.amps, 0, l2), part(&on.amps, l2, ov));
    let e = &mut part_mut(&mut zero.scalars, 0, 1);
    p.residual.energy(gpu, &on.g, &t1, &t2, e, &mut on.phases)?;
    let len = scalars_len(c) - 2;
    let mut rest = part_mut(&mut zero.scalars, 2, len);
    let (mut vv, mut oo) = split_at_mut(&mut rest, c.v * c.v);
    p.residual
        .phi(gpu, &on.g, &on.u, &mut vv, &mut oo, &mut on.phases)
}

/// On gpu0, Ω from the turn's results into `omega`, whose head holds
/// gpu0's ladder share: over `n > 1` GPUs first the other GPUs' residual
/// rows (each read into `h_out`) and their ladder `slices` up through
/// gpu0's pinned ends into `star` and placed by task, then
/// `Ω^lad + Ŝ + Ŝᵀ` by the permute-add. One host wait, for those copies.
///
/// # Errors
/// A copy's, a permute's or a pinned end's failure.
pub(crate) fn sum_on_gpu0(
    gpu: &GpuResources,
    (c, p): (&Cut, &Phases),
    n: usize,
    gpus: &mut [OnGpu<'_>],
    (omega, star): (&mut DeviceScratch<'_, f64>, &mut DeviceScratch<'_, f64>),
    slices: &[f64],
) -> Status {
    let (l2, column) = (c.l2(), c.column());
    if n > 1 {
        // The other GPUs' rows into gpu0's pinned amplitudes' end, its own
        // read from its stale results' end and never placed.
        let mut rows = home(&mut gpus[GPU0].h_amps)?;
        let shares: Option<Vec<&[f64]>> = (gpus.iter())
            .map(|on| on.h_out.as_deref().map(|h| &h[..column]))
            .collect();
        let shares =
            shares.ok_or_else(|| Error::config("the ccsd step's results are held by a copy"))?;
        p.residual.gather(&shares, &mut rows[..column]);
        let mut lands = home(&mut gpus[GPU0].h_out)?;
        lands[..l2].copy_from_slice(slices);
        let on = &mut gpus[GPU0];
        let lands = (gpu.stream()).upload(&mut part_mut(star, 0, l2), lands)?;
        let mut lad = part_mut(omega, 0, l2);
        (p.ladder).gather_rest(gpu, n, &part(star, 0, l2), &mut lad)?;
        let rows = gpu.stream().upload(star, rows)?;
        p.residual.gather_rest(gpu, n, star, &mut on.out)?;
        let (h_out, h_amps) = turn_read!(lands.join(rows)?)?;
        (on.h_out, on.h_amps) = (Some(h_out), Some(h_amps));
    }
    p.residual.sum(gpu, &gpus[GPU0].out, omega)
}

/// `h = Cᵀ H C` on gpu0 from the core Hamiltonian `core_h` and the
/// orbitals `c_mo`, each `n × n` column-major, through `hc` and `h_dev`,
/// read into `h` through `staging`, which comes back: `n × n` and
/// symmetric, so row-major as the density phase takes it. The Λ
/// iteration's and the densities' one copy.
///
/// # Errors
/// A product's or the copy's failure.
pub(crate) fn h_mo<S: HostSliceMut<f64> + std::ops::Deref<Target = [f64]>>(
    gpu: &GpuResources,
    (core_h, c_mo): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    (hc, h_dev): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    staging: S,
    (n, h): (usize, &mut [f64]),
) -> Result<S> {
    congruence(
        gpu,
        (n, n, n, n),
        (OP_T, c_mo),
        core_h,
        (OP_N, c_mo),
        (1.0, 0.0),
        hc,
        h_dev,
    )?;
    let down = gpu.stream().download(staging, &*h_dev)?;
    let back = turn_read!(down)?;
    let len = h.len();
    h.copy_from_slice(&back[..len]);
    Ok(back)
}
