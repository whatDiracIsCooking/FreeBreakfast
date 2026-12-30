//! Holds the one-root product's entries, their scratch and the shifted
//! entry's layout.
//!
//! # The floor and the kept span
//!
//! The product differentiates the energy the adjoint does
//! ([`super::super::pc_adjoint`], "The conditioning floor"): the base walk is the
//! caller's, at the floor `[hessian] pc_floor` gives, and
//! [`class_energy_hvp_at`] checks its kept count against the cut at that
//! floor. Where the cut drops modes, the fixed walks carry the span bar Y
//! at the base walk's V and σ (its tangent at the held eigenbasis); what
//! they leave out is the eigenbasis's own motion, the kept span's rotation
//! `Θ_nl = (V_nᵀ Ṡ V_k)_nl / (σ_l − σ_n)` and its share of Ẏ, which is
//! [`Rotation::In`]'s (below). [`Rotation::Out`]
//! leaves it out: **exact where the dropped modes stay null along the
//! direction**, `Ṡ V_n = 0` with K and S₁ annihilating them, so Θ = 0 and
//! V_nᵀ Ū stays zero; structural null modes along any direction, and spin
//! null modes (Sr's and Si's quartets) along a singlet's, are so, and
//! every null mode along a direction at the CI held, which moves no
//! metric. A real mode a raised floor drops is not, nor a null mode a CI
//! direction moves (16 of Sr's 44 at N₂'s CAS(4,4) along every CI
//! direction `nevpt2_pc_hvp_walk_device.rs` tried).
//!
//! # PC-QD
//!
//! A ket J with its bras I ([`super::super::pc_adjoint`], "PC-QD") is the same
//! product over [`class_couplings_walk`](super::super::pc_adjoint::class_couplings_walk), one body
//! ([`class_couplings_hvp_at`]) whose n = 1, weight-1 case is
//! [`class_energy_hvp_at`], as `pc_couplings_hvp` is the C++'s (the
//! energy README's PC-QD product, under its PC Hessian-vector product).
//! Each bra's coupling `C_IJ = −c Σ y_{I←J}·g_J`
//! reads J's one solve, so per bra:
//!
//! - **its multipliers' tangent** through J's factorization,
//!   `ġ_I = (ẏ_{I←J} − Ȧ g_I) / (λ + Δ)`, and the reverse's rules in the
//!   ġ's: `−W̄_IJ ẇ` on `y_{I←J}`, its share of the ket's `ȳ`, and M, M_Δ
//!   and R over `a = W̄_JJ g + Σ_I W̄_IJ g_I` (`Ṙ = ȧ·w + a·ẇ + aᵀ Ṡ′ w`);
//! - **its T and t1 at shifted inputs**: each rung moves every bra's
//!   entry along its own direction (the blocks are the ket's), so its
//!   transition metrics, its rows and its pair bars move with it;
//! - **the kept span's rotation**: the probe at U = V reads each bra's
//!   leak `Vᵀ b_{I←J}`, whose `Θ′ᵀ V_nᵀ b_{I←J}` joins ẏ_{I←J}, U's two
//!   walks move every bra's T with U, and the span bar's Daleckii–Krein
//!   derivative reads every bra's rows in `Vᵀ Ū`.
//!
//! PC-QD always takes the rotation ([`Rotation::In`]): without it the
//! one-root product misses by 4e-3 to 7e-2 wherever a real mode is dropped,
//! so [`Rotation::Out`] beside a bra is refused.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, part, split_at_mut,
};

use super::super::pc_adjoint::{
    Held, HeldField, adjoint_scratch, class_matrices_scratch, matrices_len,
    pc_effective_hamiltonian_adjoint_scratch,
};
use super::super::sc::EnergyInputs;
use super::super::sc_adjoint::EnergyBars;
#[cfg(doc)]
use super::super::sc_hvp::shift;
use super::super::sc_hvp::shifted_lens;
use super::algebra::algebra_len;
use super::body::class_couplings_hvp_at;
use crate::class::{Batch, Class, sizes};
use crate::integrals::{Counts, MoBlocks};

/// The classes [`class_energy_hvp_at`] takes: every class with a solve.
pub(super) const TAKEN: [Class; 7] = [
    Class::Sijr,
    Class::Srsi,
    Class::Srs,
    Class::Sij,
    Class::Sir,
    Class::Sr,
    Class::Si,
];

/// Whether [`class_energy_hvp_at`] takes the kept span's rotation (the
/// module's "The floor and the kept span").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rotation {
    /// The eigenbasis held at the base walk's: exact where the dropped
    /// modes stay null along the direction.
    Out,
    /// The kept span's rotation into the dropped modes too (the module's
    /// "The kept span's rotation"): the derivative wherever the cut drops a
    /// mode.
    In,
}

/// Returns the `(device, pinned)` doubles of scratch [`class_energy_hvp`]
/// takes for `class` over `counts` at `batch`, `lwork` as
/// [`adjoint_scratch`]'s.
///
/// They are the shifted inputs (every device field of [`EnergyInputs`] but
/// δ at its whole length, and the five B blocks), one set of S, K and S₁
/// ([`matrices_len`]) and the product's d² algebra (the module's "On the
/// device", 21 `d²` and one) beside the larger of [`adjoint_scratch`]'s
/// and a build of S, K and S₁; pinned, [`adjoint_scratch`]'s or S, K and
/// S₁'s.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc_adjoint::adjoint_scratch;
/// use fb_mrpt::nevpt2::pc_hvp::hvp_scratch;
/// use fb_mrpt::class::{Batch, Class};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (reverse, _) = adjoint_scratch(Class::Srs, &counts, Batch::Budget, 64).unwrap();
/// let (hvp, pinned) = hvp_scratch(Class::Srs, &counts, Batch::Budget, 64).unwrap();
/// assert!(hvp > reverse && pinned >= 2 * 81);
/// ```
///
/// # Errors
/// [`adjoint_scratch`]'s.
pub fn hvp_scratch(
    class: Class,
    counts: &Counts,
    batch: Batch,
    lwork: usize,
) -> Result<(usize, usize)> {
    couplings_hvp_scratch(class, counts, batch, lwork, 0)
}

/// Returns [`hvp_scratch`]'s doubles for a ket with `bras` bras
/// ([`class_couplings_hvp_at`]).
///
/// It is each bra's shifted entry beside the ket's (every device field of
/// [`EnergyInputs`] but δ, no B), and the walks' scratch
/// [`pc_effective_hamiltonian_adjoint_scratch`]'s at `bras + 1` states.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc_hvp::{couplings_hvp_scratch, hvp_scratch};
/// use fb_mrpt::class::{Batch, Class};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let one = hvp_scratch(Class::Sr, &counts, Batch::Budget, 64).unwrap();
/// assert_eq!(couplings_hvp_scratch(Class::Sr, &counts, Batch::Budget, 64, 0).unwrap(), one);
/// let (with, _) = couplings_hvp_scratch(Class::Sr, &counts, Batch::Budget, 64, 1).unwrap();
/// assert!(with > one.0);
/// ```
///
/// # Errors
/// [`adjoint_scratch`]'s.
pub fn couplings_hvp_scratch(
    class: Class,
    counts: &Counts,
    batch: Batch,
    lwork: usize,
    bras: usize,
) -> Result<(usize, usize)> {
    let (device, pinned) = if bras == 0 {
        adjoint_scratch(class, counts, batch, lwork)?
    } else {
        pc_effective_hamiltonian_adjoint_scratch(counts, bras + 1, batch, lwork)?
    };
    let build = if class == Class::Sijrs {
        0
    } else {
        class_matrices_scratch(class, counts)?
    };
    let mats = matrices_len(class, counts);
    let lens = shifted_lens(counts);
    let shifted = lens.iter().sum::<usize>() + bras * lens[..ENTRY].iter().sum::<usize>();
    let algebra = algebra_len(sizes(class, counts).0);
    Ok((
        shifted + mats + algebra + device.max(build).max(8),
        pinned.max(mats).max(8),
    ))
}

/// The fields of [`shift`]'s layout an entry holds, before the five B
/// blocks: a bra's shifted entry is these alone.
pub(in crate::nevpt2) const ENTRY: usize = 10;

/// [`class_energy_hvp_at`] at the round-off cut, floor 0, with the kept
/// span's rotation left out ([`Rotation::Out`]): `base` walked at floor 0.
///
/// # Errors
/// [`class_energy_hvp_at`]'s.
///
/// # Panics
/// [`class_energy_hvp_at`]'s.
#[debug_requires(eq!(inputs.e_core.len(), counts.core), "e_core is n_core long")]
#[debug_requires(eq!(inputs.e_virt.len(), counts.virt), "e_virt is n_virt long")]
#[debug_requires(
    direction.1.e_core.len() == counts.core && direction.1.e_virt.len() == counts.virt,
    "the direction's orbital energies are n_core and n_virt long"
)]
#[debug_requires(
    direction.1.h1e.len() == inputs.h1e.len()
        && direction.1.h2e.len() == inputs.h2e.len()
        && direction.1.h1e_v_sr.len() == inputs.h1e_v_sr.len()
        && direction.1.h1e_v_si.len() == inputs.h1e_v_si.len()
        && direction.1.h1e_v_sir.len() == inputs.h1e_v_sir.len()
        && direction.1.dm1.len() == inputs.dm1.len()
        && direction.1.dm2.len() == inputs.dm2.len()
        && direction.1.dm3.len() == inputs.dm3.len()
        && direction.1.f3ca.len() == inputs.f3ca.len()
        && direction.1.f3ac.len() == inputs.f3ac.len(),
    "each of the direction's fields is its input's length"
)]
#[debug_requires(
    direction.0.aa.len() == blocks.aa.len()
        && direction.0.ca.len() == blocks.ca.len()
        && direction.0.va.len() == blocks.va.len()
        && direction.0.cv.len() == blocks.cv.len()
        && direction.0.vc.len() == blocks.vc.len(),
    "each of the direction's blocks is its block's length"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy_walk's, the direction and the base walk"
)]
#[track_caller]
pub fn class_energy_hvp<B, H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    inputs: &EnergyInputs<'_>,
    direction: (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    batch: Batch,
    base: (&Held<B>, Part<'_, f64>),
    bars: &mut EnergyBars<'_>,
    lambda: (&mut impl DeviceSliceMut<f64>, usize),
    host: (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Status
where
    B: HeldField,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    class_energy_hvp_at(
        gpu,
        class,
        counts,
        blocks,
        inputs,
        direction,
        (batch, 0.0, Rotation::Out),
        base,
        bars,
        lambda,
        host,
        scratch,
        info,
    )
}

/// Builds the tangent of the bars of `class` at the state `inputs` over
/// the MO blocks `blocks` on gpu0 along `direction`, the module's two
/// terms.
///
/// `direction` is its blocks' and its inputs' tangents (δ's unread). The
/// terms are the tangent of every bar
/// [`class_energy_adjoint`](super::super::pc_adjoint::class_energy_adjoint) gives
/// at `floor`, added onto `bars`, and of Λ's, added onto `lambda` (Λ's
/// layout, the frozen orbitals before the correlated frame), the kept
/// span's rotation as `rotation` says. `base` is the class's own walk at
/// `inputs` at `floor`
/// ([`class_energy_walk`](super::super::pc_adjoint::class_energy_walk) with no
/// held set, its report on), and `base_matrices` the S, K and S₁ it kept.
/// Its slabs are walked `batch` of the batch axis at a time; `scratch` and
/// `host` hold [`hvp_scratch`]'s doubles, `info` and `host_info` one `i32`
/// each. It synchronizes a few times a slab, seven walks and two builds a
/// call, and four more walks where the kept span's rotation is taken. It
/// is [`class_couplings_hvp_at`] with no bra at weight 1.
///
/// # Errors
/// `Unsupported` for Sijrs (SC's, [`super::super::sc_hvp`]'s); `InvalidConfig`
/// for `scratch` or `host`
/// under [`hvp_scratch`]'s, a `base` without its report or of another
/// class, or one whose kept count is not the cut's at `floor`; the fixed
/// walk's errors.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(eq!(inputs.e_core.len(), counts.core), "e_core is n_core long")]
#[debug_requires(eq!(inputs.e_virt.len(), counts.virt), "e_virt is n_virt long")]
#[debug_requires(
    direction.1.e_core.len() == counts.core && direction.1.e_virt.len() == counts.virt,
    "the direction's orbital energies are n_core and n_virt long"
)]
#[debug_requires(
    direction.1.h1e.len() == inputs.h1e.len()
        && direction.1.h2e.len() == inputs.h2e.len()
        && direction.1.h1e_v_sr.len() == inputs.h1e_v_sr.len()
        && direction.1.h1e_v_si.len() == inputs.h1e_v_si.len()
        && direction.1.h1e_v_sir.len() == inputs.h1e_v_sir.len()
        && direction.1.dm1.len() == inputs.dm1.len()
        && direction.1.dm2.len() == inputs.dm2.len()
        && direction.1.dm3.len() == inputs.dm3.len()
        && direction.1.f3ca.len() == inputs.f3ca.len()
        && direction.1.f3ac.len() == inputs.f3ac.len(),
    "each of the direction's fields is its input's length"
)]
#[debug_requires(
    direction.0.aa.len() == blocks.aa.len()
        && direction.0.ca.len() == blocks.ca.len()
        && direction.0.va.len() == blocks.va.len()
        && direction.0.cv.len() == blocks.cv.len()
        && direction.0.vc.len() == blocks.vc.len(),
    "each of the direction's blocks is its block's length"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy_walk's, the direction and the base walk"
)]
#[track_caller]
pub fn class_energy_hvp_at<B, H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    inputs: &EnergyInputs<'_>,
    direction: (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    (batch, floor, rotation): (Batch, f64, Rotation),
    base: (&Held<B>, Part<'_, f64>),
    bars: &mut EnergyBars<'_>,
    lambda: (&mut impl DeviceSliceMut<f64>, usize),
    host: (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Status
where
    B: HeldField,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (mut no_bars, mut scratch) = split_at_mut(scratch, 0);
    class_couplings_hvp_at(
        gpu,
        class,
        counts,
        blocks,
        ((inputs, 1.0), &[]),
        (direction.0, direction.1, &[]),
        (batch, floor, rotation),
        base,
        bars,
        &mut no_bars,
        lambda,
        host,
        &mut scratch,
        info,
    )
}

/// The entry [`shift`] laid in `held` from `offset` over `lens` from
/// `of`, each field `of`'s own length, with the moved orbital energies
/// `e`; δ is `of`'s.
pub(in crate::nevpt2) fn laid<'h>(
    (held, offset): (&'h impl DeviceSlice<f64>, usize),
    lens: &[usize; 15],
    of: &EnergyInputs<'h>,
    (e_core, e_virt): (&'h [f64], &'h [f64]),
) -> EnergyInputs<'h> {
    let own = [
        of.h1e.len(),
        of.h2e.len(),
        of.h1e_v_sr.len(),
        of.h1e_v_si.len(),
        of.h1e_v_sir.len(),
        of.dm1.len(),
        of.dm2.len(),
        of.dm3.len(),
        of.f3ca.len(),
        of.f3ac.len(),
    ];
    let mut runs = [(0, 0); ENTRY];
    let mut at = 0;
    for (k, run) in runs.iter_mut().enumerate() {
        *run = (at, own[k].min(lens[k]));
        at += lens[k];
    }
    let get = |k: usize| part(held, offset + runs[k].0, runs[k].1);
    EnergyInputs {
        h1e: get(0),
        h2e: get(1),
        h1e_v_sr: get(2),
        h1e_v_si: get(3),
        h1e_v_sir: get(4),
        dm1: get(5),
        dm2: get(6),
        dm3: get(7),
        f3ca: get(8),
        f3ac: get(9),
        delta: of.delta,
        e_core,
        e_virt,
    }
}
