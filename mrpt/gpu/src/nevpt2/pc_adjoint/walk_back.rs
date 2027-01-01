//! Walks one class's batches backwards: the body the own walk and the fixed walk share.
//!
//! # The solve backwards
//!
//! A tuple's energy is `−c bᵀ A⁺ b`, `A = K + Δ S`, `b = S x + S₁ h1`,
//! run by [`crate::nevpt2::pc`]'s solve in the eigenbasis U of K over S's kept
//! range: `y = Tᵀ x + t1ᵀ h1` with `T = S U` and `t1 = S₁ᵀ U`,
//! `g = y / (λ + Δ)` and `E = −c Σ_k y_k g_k`. With U held,
//! `dE = ⟨ȳ, dy⟩ + ⟨M, Uᵀ dA U⟩`, so **no eigenvalue or eigenvector
//! derivative appears**: exact where S's kept rank is locally constant and K
//! annihilates S's dropped modes; the kept span's rotation (`span`) is the
//! rest. Each tuple gives the host its multipliers, `ȳ = −2c g`, a weight
//! `w = c g` and `∂E/∂Δ = g·w`; Sijr's and Srsi's `2 direct − exchange`
//! `w = 2g − g′` and, on its own row, `ȳ = −(4g − 2g′)` (Sijr, the partner
//! `g′` a row of the same read) or `ȳ = −(4g − g_x)` and `x̄ = g` on the
//! exchange row (Srsi, `g_x` the SrsiT slab's). `M = Σ_t g_t w_tᵀ` and
//! `M_Δ = Σ_t Δ_t g_t w_tᵀ` accumulate on gpu0 by gemms over each read's
//! rows, `T̄ = Σ_t x_t ȳ_tᵀ` and `t̄1 = Σ_t h1_t ȳ_tᵀ` by each einsum's
//! adjoint, which also gives the slab's bar and so Λ's, and `h1e_v`'s
//! (Si's on the dense copy of its columns the forward reads, permuted back
//! into the strided block). After the walk
//!
//! ```text
//! ∂E/∂K = U M Uᵀ        ∂E/∂S = T̄ Uᵀ + U M_Δ Uᵀ + Y        ∂E/∂S₁ = U t̄1ᵀ
//! ```
//!
//! S's and K's each symmetrized, as the solve symmetrized S and K, and
//! `∂E/∂Δ` onto the orbital energies Δ reads, `+` a virtual's and `−` a
//! core's.
//!
//! **The conditioning floor** is the forward's, an argument: the cut drops
//! S's modes at or below `max(1e-13, 100 ε √d, floor)` of its largest
//! eigenvalue ([`crate::class_solve`], "The cut"), the one `solve_class` the energy
//! and its reverse both run, so each is the other's at any floor.
//!
//! **Refusals.** The solve is the forward's, and its poles the forward's,
//! checked after the walk: a class the energy refuses is refused here with
//! the energy's error, never summed in as zero, and on an error the bars
//! are unspecified. A fixed walk (`one_class`) meets none: its bars divide by no
//! λ + Δ. Sijrs is SC's ([`crate::nevpt2::sc_adjoint`]'s reverse, its
//! energy alone returned).

mod bars;
mod batches;
mod bras;
mod checks;
mod phases;
mod solve;
mod totals;

use std::ops::DerefMut;

use fb_core::error_handling::Result;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, Part, PartMut, split_at_mut,
};

use self::checks::{batch_plan, refuse_held, refuse_walk};
use self::phases::{Carved, Phases};
use super::held::{Held, HeldField, Report, Rows};
use super::one_class::{Ket, none};
use crate::class::{Batch, Class, n1, sizes, tuples};
use crate::class_solve::{ClassEnergy, Walk, dispatch, matrices};
use crate::inputs::EnergyBars;
use crate::integrals::{BlockSource, Counts, LambdaTarget};
use crate::nevpt2::pc::transition_matrices;

/// The class a walk runs and how: its counts, its blocks and its ket
/// with its bras, the batch asked for and the conditioning floor.
pub(super) struct Of<'a, 'k, 'i, BL> {
    pub(super) class: Class,
    pub(super) counts: &'a Counts,
    pub(super) blocks: &'a BL,
    pub(super) ket: &'a Ket<'k, 'i>,
    pub(super) batch: Batch,
    pub(super) floor: f64,
}

/// What a fixed walk runs at: the held set and, when given, the held
/// matrices at the base inputs.
pub(super) struct Fixed<'a, B> {
    pub(super) held: &'a Held<B>,
    pub(super) mats: Option<Part<'a, f64>>,
}

/// Where a walk's bars land: each seed's bars and Λ target, and the
/// pairs' transition bars, `plen` doubles a bra.
pub(super) struct Out<'a, 'e, P, L> {
    pub(super) bars: &'a mut [EnergyBars<'e>],
    pub(super) pair_bars: &'a mut P,
    pub(super) plen: usize,
    pub(super) lambdas: &'a mut [L],
}

/// What a walk hands back beside its bars: its matrices into `keep`
/// (an own walk's, [`matrices_len`](super::held::matrices_len) doubles), and its report.
pub(super) struct Kept<'a, 'p, R> {
    pub(super) keep: Option<&'a mut PartMut<'p, f64>>,
    pub(super) rep: R,
}

/// A walk's room: its two host ends, its device scratch and the
/// eigensolves' flag.
pub(super) struct Room<'a, H, I, S, N> {
    pub(super) host: &'a mut Option<H>,
    pub(super) host_info: &'a mut Option<I>,
    pub(super) scratch: &'a mut S,
    pub(super) info: &'a mut N,
}

/// What a walk gives back: the ket's class energy, each seed's bras'
/// couplings, and what it ran at and read, empty without a report.
pub(super) struct Back<S> {
    pub(super) own: ClassEnergy,
    pub(super) couplings: Vec<Vec<f64>>,
    pub(super) held: Held<S>,
}

/// The walk [`reverse`](super::one_class::reverse) and [`class_energy_walk`](super::class_energy_walk) share.
///
/// With `fixed` none it is [`reverse`](super::one_class::reverse)'s, at
/// the multipliers its own solve gives; with `fixed`, the fixed walk (the
/// module's "The fixed walk"), each bra's `ȳ` the held set's. With
/// `keep`'s report what it ran at and read comes back filled; else the
/// returned [`Held`] is empty.
#[expect(clippy::disallowed_macros, reason = "the empty class's couplings")]
#[track_caller]
pub(super) fn walk_back<BL, B, R, H, I, L, P, S, N>(
    gpu: &GpuResources,
    of: &Of<'_, '_, '_, BL>,
    fixed: Option<Fixed<'_, B>>,
    batched: Option<&mut dyn Rows<H>>,
    out: Out<'_, '_, P, L>,
    keep: Kept<'_, '_, R>,
    room: Room<'_, H, I, S, N>,
) -> Result<Back<R::Buf>>
where
    BL: BlockSource,
    B: HeldField,
    R: Report,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    L: LambdaTarget,
    P: DeviceSliceMut<f64>,
    S: DeviceSliceMut<f64>,
    N: DeviceSliceMut<i32>,
{
    let (class, counts, ket) = (of.class, of.counts, of.ket);
    let report = keep.rep.on();
    let nbra = ket.bras.len();
    let k = ket.weights.len();
    refuse_walk(
        class,
        ket,
        out.bars.len(),
        out.lambdas.len(),
        fixed.is_some(),
        report,
        batched.is_some(),
    )?;
    let n = counts.act;
    let (d, extent) = sizes(class, counts);
    if tuples(class, counts, extent) == 0 {
        return Ok(Back {
            own: none(),
            couplings: vec![vec![0.0; nbra]; k],
            held: Held::empty(),
        });
    }
    if let Some(f) = &fixed {
        let mats = f.mats.as_ref().map(DeviceSlice::len);
        refuse_held(class, counts, f.held, mats, nbra, batched.is_some())?;
    }
    let host_len = room.host.as_ref().map_or(0, HostSlice::len);
    let scratch = room.scratch.len();
    let plan = batch_plan(gpu, class, counts, ket, of.batch, scratch, host_len)?;
    let n1 = n1(class, n);
    let di = dispatch(class, d)?;
    let built = matrices(class);
    let lens: Vec<usize> = built.iter().map(|b| b.len(n)).collect();
    let made_len: usize = lens.iter().sum();
    let tbuilt = transition_matrices(class);
    let tlens: Vec<usize> = tbuilt.iter().map(|b| b.len(n)).collect();
    let tmade_len: usize = tlens.iter().sum();
    let (made, mut rest) = split_at_mut(room.scratch, made_len);
    // Each seed's bars past the one walk's: the intermediates', T̄, t̄1,
    // M and M_Δ, a seed's at `s` times its length.
    let (made_bar, mut rest) = split_at_mut(&mut rest, k * made_len);
    let (t, mut rest) = split_at_mut(&mut rest, d * d);
    let (t1, mut rest) = split_at_mut(&mut rest, d * n1);
    let (u, mut rest) = split_at_mut(&mut rest, d * d);
    let (t_bars, mut rest) = split_at_mut(&mut rest, k * d * d);
    let (t1_bars, mut rest) = split_at_mut(&mut rest, k * d * n1);
    let (mggs, mut rest) = split_at_mut(&mut rest, k * d * d);
    let (mgg_deltas, mut rest) = split_at_mut(&mut rest, k * d * d);
    // Each bra's intermediates, T and t1, and each seed's bars on them.
    let (b_made, mut rest) = split_at_mut(&mut rest, nbra * tmade_len);
    let (b_made_bar, mut rest) = split_at_mut(&mut rest, k * nbra * tmade_len);
    let (b_t, mut rest) = split_at_mut(&mut rest, nbra * d * d);
    let (b_t1, mut rest) = split_at_mut(&mut rest, nbra * d * n1);
    let (b_t_bar, mut rest) = split_at_mut(&mut rest, k * nbra * d * d);
    let (b_t1_bar, region) = split_at_mut(&mut rest, k * nbra * d * n1);
    let carved = Carved {
        made,
        made_bar,
        t,
        t1,
        u,
        t_bars,
        t1_bars,
        mggs,
        mgg_deltas,
        b_made,
        b_made_bar,
        b_t,
        b_t1,
        b_t_bar,
        b_t1_bar,
        region,
    };
    let walk = Walk {
        gpu,
        counts,
        inputs: ket.inputs,
        host: room.host,
        host_info: room.host_info,
    };
    Phases {
        gpu,
        of,
        fixed,
        report,
        step: plan.step,
        extent,
        d,
        n1,
        di,
        built,
        lens,
        tbuilt,
        tlens,
    }
    .walk_carved(carved, walk, room.info, batched, keep, out)
}
