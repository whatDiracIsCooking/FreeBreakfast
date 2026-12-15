//! Partially contracted NEVPT2's second order, class by class: the
//! Hessian-vector product of a class energy, the tangent of
//! [`super::pc_adjoint`]'s bars along a direction of the class walk's
//! inputs, forward over the reverse pass. The port of
//! `pc_class_energies_hvp`'s first half (`cpp-final:src/nevpt2/energy/reverse.cpp`;
//! the energy README's "The PC Hessian-vector product"), for the Hessian
//! (`docs/nevpt2_hessian.md`, "The Hessian-vector product"): the class
//! solve's tangent and every class with a solve over it, Sijr, Srsi, Srs,
//! Sij, Sir, Sr and Si (Sijrs, SC's, is [`super::sc_hvp`]'s). One class's
//! product is [`class_energy_hvp_at`] at the adjoint's conditioning floor,
//! [`class_energy_hvp`] at the round-off cut, over the scratch
//! [`hvp_scratch`] sizes.
//!
//! # The two terms
//!
//! With U held, a tuple's energy is `−c yᵀ A⁻¹ y` (a pair's `2 direct −
//! exchange` the same over its partner's or its exchange row), `y = Uᵀ b`,
//! `A = K′ + Δ S′`, `K′ = Uᵀ K U` and `S′ = Uᵀ S U`; at the point S′ = 1
//! and K′ = diag(λ), and with no mode dropped U spans everything, so the
//! energy at U held is the energy, whatever U. Its bars are then the fixed
//! walk's ([`class_energy_walk`]) at the multipliers `g = A⁻¹ y` gives
//! (`ȳ`, `M = Σ a wᵀ`, `M_Δ = Σ Δ a wᵀ` and `R = aᵀ S′ w` onto the orbital
//! energies, `a` and `w` linear in g as [`super::pc_adjoint`] says), so
//! their tangent along ẋ is
//!
//! - **the multipliers' tangent**, one fixed walk at them: the solve
//!   differentiated through its own factorization,
//!
//!   ```text
//!   ġ = (ẏ − Ȧ g) / (λ + Δ),   Ȧ = K̇′ + Δ Ṡ′ + Δ̇ 1,
//!   ```
//!
//!   then ȧ and ẇ by the same linear maps, `Ṁ = Σ (ȧ wᵀ + a ẇᵀ)`, `Ṁ_Δ = Σ
//!   (Δ̇ a wᵀ + Δ (ȧ wᵀ + a ẇᵀ))` and `Ṙ = ȧ·w + a·ẇ + aᵀ Ṡ′ w`, on the
//!   host, written analytically: the multipliers are rational in the
//!   inputs;
//! - **the bars at fixed multipliers, differentiated**: the fixed walk at
//!   the base point's multipliers along ẋ.
//!
//! No eigenvalue or eigenvector derivative appears: U's rotation within
//! the kept span is the mode-space solve's, carried by ġ.
//!
//! # The floor and the kept span
//!
//! The product differentiates the energy the adjoint does
//! ([`super::pc_adjoint`], "The conditioning floor"): the base walk is the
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
//! # The kept span's rotation
//!
//! The C++'s `span = true` (the energy README's "The PC Hessian-vector
//! product", `pc_hvp_keep`). S = V σ Vᵀ, V's first `n_d` columns `V_n`
//! dropped and the other `m` `V_k` kept, moves along the direction by
//! `E = Vᵀ Ṡ V`, Ṡ the rungs' own; `V_k` rotates into the dropped modes
//! by `Θ = E_nk ⊘ Γ`, `Γ_nl = σ_l − σ_n`, and U with it,
//! `U̇ = V_n Θ′`, `Θ′ = Θ V_kᵀ U` (its part within the kept span changes
//! no energy). A pair within σ's round-off, `ε √d` of S's largest, rotates
//! nothing, at second order as at first, as the reverse's span bar skips
//! it. Four terms join the module's two, each a fixed walk over the base
//! walk's matrices:
//!
//! - **The rows' leak**, `Vᵀ b` of every row, read by a walk at U = V
//!   with nothing held (its eigenvalues 1e30, so its amplitudes are
//!   round-off and it meets no pole): it gives the span's share of ẏ,
//!   `U̇ᵀ b = Θ′ᵀ V_nᵀ b`, before the multipliers' tangent is formed;
//! - **K̇′'s share**, `X + Xᵀ`, `X = Θ′ᵀ V_nᵀ K U`, on the host over the
//!   base walk's K (Ṡ′ has none: `U̇ᵀ S U = σ_n Θ′ᵀ V_nᵀ U = 0`);
//! - **U's tangent**: at fixed inputs and multipliers the bars are
//!   quadratic in U (T = S U, the matrix bars `U M Uᵀ` and `T̄ Uᵀ + U M_Δ
//!   Uᵀ`, and the span bar's R = Ū Uᵀ with `K U` in Ū), so the symmetric
//!   difference at `U ± s U̇` is exact, s the power of two nearest `‖U‖ /
//!   ‖U̇‖`: two walks;
//! - **the span bar's derivative in V and σ** at fixed R (Daleckii–Krein):
//!   with Y = V_n Ψ V_kᵀ, Ψ = (V_nᵀ R V_k) ⊘ Γ,
//!
//!   ```text
//!   Ẏ = V_n [(E_nn Ψ − Ψ E_kk − Θ R_kk) ⊘ Γ] V_kᵀ + V_n Ψ Θᵀ V_nᵀ − V_k Θᵀ Ψ V_kᵀ
//!   ```
//!
//!   R_kk = V_kᵀ R V_k (R V_n = 0), Ū's rows `Vᵀ Ū = Σ_rows (Vᵀ b) ȳᵀ +
//!   Vᵀ K U (M + Mᵀ)` from the leak, as the reverse's span bar reads Ū
//!   (`S U (M_Δ + M_Δᵀ)` has no dropped part, and the C++ leaves it out of
//!   R_kk too). Every divided difference is a product of two first-order
//!   ones, so no pair on one side of the cut divides. It goes onto S̄ as
//!   `U M_Δ Uᵀ` of a walk at U = 1 with nothing else held, and so through
//!   the regrouping S̄ takes, symmetrized as the span bar is.
//!
//! Four more walks a direction where the cut drops a mode, and the host's
//! `d × d` products. On `n2_ccpvdz_cas44_casscf_df` at a floor of 2e-3,
//! which drops real modes of Srs, Sij, Sir, Sr and Si, the product meets
//! the reverse's difference within 2e-9 of its largest term along a CI
//! direction; left out, it misses by 4e-3 to 7e-2 of it
//! (`nevpt2_pc_hvp_walk_device.rs`).
//!
//! # Exact by degree, not a difference
//!
//! Along a line of the inputs ([`EnergyInputs`] and the five B blocks) at
//! U and the multipliers held, the slabs are quadratic in B, S, K and the
//! intermediates they are regrouped from of degree at most two, y = Uᵀ S x
//! of degree at most four and the bars of degree at most five, and Δ is
//! linear in the orbital energies. So the derivative along ẋ of each of
//! them is
//!
//! ```text
//! Σ_k w_k (A(x + k s ẋ) − A(x − k s ẋ)) / 2ks,   k = 1, 2, 3,   w = (3/2, −3/5, 1/10)
//! ```
//!
//! **exactly**, [`super::sc_hvp`]'s weights, its line and its step: a derivative, not a
//! finite-difference approximation, with no truncation and no generated
//! reference; `s` is chosen for rounding alone, the power of two nearest a
//! 64th of the smallest ‖x‖ / ‖ẋ‖ over the groups ẋ moves (B; `h1e`,
//! `h2e` and the `h1e_v`; the RDMs and f3; the orbital energies). The six
//! fixed walks at the shifted inputs, each at its rung's share of the base
//! multipliers (the bars are linear in them), give the bars' term and,
//! from what each read, ẏ and Δ̇; S and K built at each rung give Ṡ and
//! K̇, hence `Ṡ′ = Uᵀ Ṡ U` and `K̇′`. Each shifted walk builds its own S,
//! K and S₁; the walk at the base inputs reads the base walk's
//! ("One set of matrices at the base inputs", the energy README's). It
//! does **not** hold for the multipliers, which is why their tangent is
//! written analytically.
//!
//! Seven fixed walks a direction, and six builds of S, K and S₁ (and the
//! kept span's rotation's four, below).
//!
//! # PC-QD
//!
//! A ket J with its bras I ([`super::pc_adjoint`], "PC-QD") is the same
//! product over [`class_couplings_walk`], one body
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
//! one-root product misses by 4e-3 to 7e-2 wherever a real mode is dropped
//! (#4040), so [`Rotation::Out`] beside a bra is refused.
//!
//! | C++ (`free_breakfast::nevpt2`) | Here |
//! |---|---|
//! | `pc_couplings_hvp` of one ket and class | [`class_couplings_hvp_at`] |
//! | `pc_class_energies_hvp` along one direction, one class with a solve | [`class_energy_hvp_at`], [`class_energy_hvp`] at the round-off cut |
//! | its `span` flag | [`Rotation`] |
//! | `pc_hvp_keep`'s U̇ and span bar derivative, `pc_span_coefficients` | the private span terms (the module's "The kept span's rotation") |
//! | `pc_solve_tangent`'s Ṫ, K̇′ and Ṡ′ at no rotation | the rungs' y, S and K, by the exact weights |
//! | `pc_tangent_slab`'s ġ and the multipliers' tangent | the host's, from the base walk's report |
//! | `pc_fixed_kets`, `pc_hvp_slab`, `pc_fixed_finish` | [`class_energy_walk`] at a [`Held`] |
//! | `PcMatrixStore`, `PcHvpClass::offsets` | the base walk's S, K and S₁, which the caller holds |
//! | its footprint | [`hvp_scratch`], [`couplings_hvp_scratch`] with bras |

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, part, part_mut, split_at_mut,
};
use fb_core_gpu::turn_read;

use super::integrals::{Counts, MoBlocks};
use super::pc::{relative_cut, shares, sizes, tuples};
use super::pc_adjoint::{
    Held, adjoint_scratch, class_couplings_walk, class_energy_walk, class_matrices,
    class_matrices_scratch, matrices_len, pc_effective_hamiltonian_adjoint_scratch,
};
use super::sc::{Batch, Class, EnergyInputs};
use super::sc_adjoint::EnergyBars;
use super::sc_hvp::{LINE, line_step, moved, shift, shifted_lens};

/// The classes [`class_energy_hvp_at`] takes: every class with a solve.
const TAKEN: [Class; 7] = [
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

/// The `(device, pinned)` doubles of scratch [`class_energy_hvp`] takes
/// for `class` over `counts` at `batch`, `lwork` as [`adjoint_scratch`]'s:
/// the shifted inputs (every device field of [`EnergyInputs`] but δ at its
/// whole length, and the five B blocks) and one set of S, K and S₁
/// ([`matrices_len`]) beside the larger of [`adjoint_scratch`]'s and a
/// build of S, K and S₁; pinned, [`adjoint_scratch`]'s or S, K and S₁'s.
///
/// ```
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::pc_adjoint::adjoint_scratch;
/// use fb_mcscf::nevpt2::pc_hvp::hvp_scratch;
/// use fb_mcscf::nevpt2::sc::{Batch, Class};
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

/// [`hvp_scratch`] of a ket with `bras` bras ([`class_couplings_hvp_at`]):
/// each bra's shifted entry beside the ket's (every device field of
/// [`EnergyInputs`] but δ, no B), and the walks' scratch
/// [`pc_effective_hamiltonian_adjoint_scratch`]'s at `bras + 1` states.
///
/// ```
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::pc_hvp::{couplings_hvp_scratch, hvp_scratch};
/// use fb_mcscf::nevpt2::sc::{Batch, Class};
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
    Ok((
        shifted + mats + device.max(build).max(8),
        pinned.max(mats).max(8),
    ))
}

/// The fields of [`shift`]'s layout an entry holds, before the five B
/// blocks: a bra's shifted entry is these alone.
const ENTRY: usize = 10;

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
#[allow(
    clippy::too_many_arguments,
    reason = "class_energy_walk's, the direction and the base walk"
)]
#[track_caller]
pub fn class_energy_hvp<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    inputs: &EnergyInputs<'_>,
    direction: (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    batch: Batch,
    base: (&Held, Part<'_, f64>),
    bars: &mut EnergyBars<'_>,
    lambda: (&mut impl DeviceSliceMut<f64>, usize),
    host: (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Status
where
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

/// The tangent of `class`'s bars at the state `inputs` over the MO blocks
/// `blocks` on gpu0 along `direction`, its blocks' and its inputs'
/// tangents (δ's unread), the module's two terms: the tangent of every bar
/// [`class_energy_adjoint`](super::pc_adjoint::class_energy_adjoint)
/// gives at `floor`, added onto `bars`, and of Λ's, added onto `lambda`
/// (Λ's layout, the frozen orbitals before the correlated frame), the kept
/// span's rotation as `rotation` says. `base` is the class's own walk at
/// `inputs` at `floor` ([`class_energy_walk`] with no held set, its report
/// on), and `base_matrices` the S, K and S₁ it kept. Its slabs are walked
/// `batch` of the batch axis at a time; `scratch` and `host` hold
/// [`hvp_scratch`]'s doubles, `info` and `host_info` one `i32` each. It
/// synchronizes a few times a slab, seven walks and six builds a call, and
/// four more walks where the kept span's rotation is taken. It is
/// [`class_couplings_hvp_at`] with no bra at weight 1.
///
/// # Errors
/// `Unsupported` for Sijrs (SC's, [`super::sc_hvp`]'s); `InvalidConfig`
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
#[allow(
    clippy::too_many_arguments,
    reason = "class_energy_walk's, the direction and the base walk"
)]
#[allow(
    clippy::disallowed_macros,
    reason = "the rungs' reads and the multipliers' tangent on the host, a double a tuple and mode"
)]
#[track_caller]
pub fn class_energy_hvp_at<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    inputs: &EnergyInputs<'_>,
    direction: (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    (batch, floor, rotation): (Batch, f64, Rotation),
    base: (&Held, Part<'_, f64>),
    bars: &mut EnergyBars<'_>,
    lambda: (&mut impl DeviceSliceMut<f64>, usize),
    host: (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Status
where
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

/// [`class_energy_hvp_at`] of the ket `inputs` at its weight `W̄_JJ` with
/// its `bras` beside it, each the pair (J, I)'s transition entry and its
/// `W̄_IJ`, as [`class_couplings_walk`] takes them (the module's "PC-QD"):
/// the tangent along `direction`, the blocks', the ket's and each bra's
/// entry's tangents in `bras`' order, of every bar that walk gives at
/// `floor` at the weights held, added onto `bars`, Λ's onto `lambda` and
/// each bra's transition dm1, dm2 and dm3 bars' onto its set of
/// `pair_bars`, laid as that walk lays them. `base` is that walk's own
/// walk at `inputs` and `bras` at `floor`, its report on, and the S, K and
/// S₁ it kept. A bra's shared fields (the integrals, the `h1e_v` and the
/// orbital energies) are its entry's own, each moved along its own
/// direction, so a caller gives every entry the same shared tangent.
/// `scratch` and `host` hold [`couplings_hvp_scratch`]'s doubles at the
/// bras' count, `info` and `host_info` one `i32` each. With no bra and
/// `W̄_JJ` 1 it is [`class_energy_hvp_at`]'s arithmetic.
///
/// # Errors
/// [`class_energy_hvp_at`]'s; `InvalidConfig` for a direction count that
/// is not the bras', a `base` without each bra's `y_{I←J}` and `ȳ`, or
/// [`Rotation::Out`] beside a bra (PC-QD always takes the kept span's
/// rotation).
///
/// # Panics
/// [`class_energy_hvp_at`]'s.
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(eq!(ket.0.0.e_core.len(), counts.core), "e_core is n_core long")]
#[debug_requires(eq!(ket.0.0.e_virt.len(), counts.virt), "e_virt is n_virt long")]
#[debug_requires(
    direction.1.e_core.len() == counts.core && direction.1.e_virt.len() == counts.virt,
    "the direction's orbital energies are n_core and n_virt long"
)]
#[debug_requires(
    direction.1.h1e.len() == ket.0.0.h1e.len()
        && direction.1.h2e.len() == ket.0.0.h2e.len()
        && direction.1.h1e_v_sr.len() == ket.0.0.h1e_v_sr.len()
        && direction.1.h1e_v_si.len() == ket.0.0.h1e_v_si.len()
        && direction.1.h1e_v_sir.len() == ket.0.0.h1e_v_sir.len()
        && direction.1.dm1.len() == ket.0.0.dm1.len()
        && direction.1.dm2.len() == ket.0.0.dm2.len()
        && direction.1.dm3.len() == ket.0.0.dm3.len()
        && direction.1.f3ca.len() == ket.0.0.f3ca.len()
        && direction.1.f3ac.len() == ket.0.0.f3ac.len(),
    "each of the direction's fields is its input's length"
)]
#[debug_requires(
    ket.1.iter().zip(direction.2).all(|((b, _), d)| {
        d.dm1.len() == b.dm1.len() && d.dm2.len() == b.dm2.len() && d.dm3.len() == b.dm3.len()
    }),
    "each bra's direction's RDMs are its entry's lengths"
)]
#[debug_requires(
    direction.0.aa.len() == blocks.aa.len()
        && direction.0.ca.len() == blocks.ca.len()
        && direction.0.va.len() == blocks.va.len()
        && direction.0.cv.len() == blocks.cv.len()
        && direction.0.vc.len() == blocks.vc.len(),
    "each of the direction's blocks is its block's length"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "class_couplings_walk's, the direction and the base walk"
)]
#[allow(
    clippy::type_complexity,
    reason = "the ket and its bras, and their directions, as the walk takes them"
)]
#[allow(
    clippy::disallowed_macros,
    reason = "the rungs' reads and the multipliers' tangent on the host, a double a tuple and mode"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the one body: the rungs, the kept span's rotation and the multipliers' walk"
)]
#[track_caller]
pub fn class_couplings_hvp_at<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    ket: ((&EnergyInputs<'_>, f64), &[(&EnergyInputs<'_>, f64)]),
    direction: (
        &MoBlocks<impl DeviceSlice<f64>>,
        &EnergyInputs<'_>,
        &[&EnergyInputs<'_>],
    ),
    (batch, floor, rotation): (Batch, f64, Rotation),
    (base, base_matrices): (&Held, Part<'_, f64>),
    bars: &mut EnergyBars<'_>,
    pair_bars: &mut impl DeviceSliceMut<f64>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let ((inputs, weight), bras) = ket;
    let (dot_blocks, dot_inputs, dot_bras) = direction;
    let nbra = bras.len();
    if !TAKEN.contains(&class) {
        return Err(Error::unsupported(format!(
            "nevpt2 PC {class:?} Hessian-vector product: only the classes with a solve are \
             PC's (Sijrs's is sc_hvp's)"
        )));
    }
    if dot_bras.len() != nbra {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} Hessian-vector product: {} bras' directions for {nbra} bras",
            dot_bras.len()
        )));
    }
    if rotation == Rotation::Out && nbra > 0 {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} Hessian-vector product: Rotation::Out beside {nbra} bras, where \
             PC-QD always takes the kept span's rotation (Rotation::In)"
        )));
    }
    let (d, extent) = sizes(class, counts);
    let m = base.lambda.len();
    if base.sigma.len() != d || m == 0 || m > d {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} Hessian-vector product: its base walk holds {} of S's {d} \
             eigenvalues and {m} kept modes",
            base.sigma.len()
        )));
    }
    let cut = relative_cut(d, floor) * base.sigma[d - 1];
    let dropped = base.sigma.iter().take_while(|&&e| e <= cut).count();
    if dropped != d - m {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} Hessian-vector product: its base walk keeps {m} of {d} modes, \
             and the cut at the floor {floor:e} keeps {}: it was walked at another floor",
            d - dropped
        )));
    }
    let count = tuples(class, counts, extent);
    let rows = count * m;
    let sh = shares(class);
    if base.y.len() != sh * rows || base.delta.len() != count {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} Hessian-vector product: its base walk reports {} of y and {} Δ, \
             not {} and {count}: it was walked without its report",
            base.y.len(),
            base.delta.len(),
            sh * rows
        )));
    }
    if base.ys.len() != nbra * rows || base.ys_bar.len() != nbra * rows {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} Hessian-vector product: its base walk reports {} of the bras' y \
             and {} of their ȳ, not {nbra} bras' {rows}: it was walked without its bras",
            base.ys.len(),
            base.ys_bar.len()
        )));
    }
    let lens = shifted_lens(counts);
    let mut entry_lens = lens;
    entry_lens[ENTRY..].fill(0);
    let entry_len: usize = entry_lens.iter().sum();
    let ket_len: usize = lens.iter().sum();
    let shifted_len = ket_len + nbra * entry_len;
    let mats_len = matrices_len(class, counts);
    let host_len = host.as_ref().map_or(0, |h| h.len());
    if scratch.len() < shifted_len + mats_len + 8 || host_len < mats_len.max(8) {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} Hessian-vector product: its scratch is {} doubles and its host \
             end {host_len}, under the {} and {} it takes before the walks'",
            scratch.len(),
            shifted_len + mats_len + 8,
            mats_len.max(8)
        )));
    }
    let weights: Vec<f64> = bras.iter().map(|&(_, w)| w).collect();
    // The line is the one direction at coefficient one, each entry along
    // its own.
    let along = [((dot_blocks, dot_inputs), 1.0)];
    let bra_along: Vec<[((&MoBlocks<_>, &EnergyInputs<'_>), f64); 1]> =
        dot_bras.iter().map(|&d| [((dot_blocks, d), 1.0)]).collect();
    let (mut held, mut rest) = split_at_mut(scratch, shifted_len);
    let (mut mats, mut work) = split_at_mut(&mut rest, mats_len);
    let mut step = None;
    for (at, dot) in std::iter::once((inputs, dot_inputs))
        .chain(bras.iter().map(|&(b, _)| b).zip(dot_bras.iter().copied()))
    {
        let s = line_step(gpu, (blocks, at), (dot_blocks, dot), false, host, &mut work)?;
        step = match (step, s) {
            (Some(a), Some(b)) => Some(f64::min(a, b)),
            (a, b) => a.or(b),
        };
    }
    let Some(s) = step else {
        return Ok(());
    };

    // The six fixed walks at the shifted inputs, each at its rung's share
    // of the base multipliers, and the rungs' y, Δ, S and K.
    let d2 = d * d;
    let mut dot = Dots {
        y: vec![0.0; sh * rows],
        delta: vec![0.0; count],
        s: vec![0.0; d2],
        k: vec![0.0; d2],
        ys: vec![0.0; nbra * rows],
    };
    for (k, w) in LINE {
        for sign in [1.0, -1.0] {
            let t = sign * k * s;
            let c = sign * w / (2.0 * k * s);
            let scaled = |x: &[f64]| x.iter().map(|v| c * v).collect::<Vec<f64>>();
            let rung = Held {
                y_bar: scaled(&base.y_bar),
                m: scaled(&base.m),
                m_delta: scaled(&base.m_delta),
                core_bar: vec![0.0; counts.core],
                virt_bar: vec![0.0; counts.virt],
                y: Vec::new(),
                delta: Vec::new(),
                ys: Vec::new(),
                ys_bar: scaled(&base.ys_bar),
                ..base.clone()
            };
            let e_core = moved(inputs.e_core, &along, t, |d| d.e_core);
            let e_virt = moved(inputs.e_virt, &along, t, |d| d.e_virt);
            let bra_e: Vec<(Vec<f64>, Vec<f64>)> = bras
                .iter()
                .zip(&bra_along)
                .map(|(&(b, _), a)| {
                    (
                        moved(b.e_core, a, t, |d| d.e_core),
                        moved(b.e_virt, a, t, |d| d.e_virt),
                    )
                })
                .collect();
            let (mut ket_held, mut bra_held) = split_at_mut(&mut held, ket_len);
            for (r, (&(b, _), a)) in bras.iter().zip(&bra_along).enumerate() {
                let mut to = part_mut(&mut bra_held, r * entry_len, entry_len);
                shift(
                    gpu,
                    &entry_lens,
                    (blocks, b),
                    a,
                    t,
                    &mut to,
                    (&bra_e[r].0, &bra_e[r].1),
                )?;
            }
            let (at_inputs, at_blocks) = shift(
                gpu,
                &lens,
                (blocks, inputs),
                &along,
                t,
                &mut ket_held,
                (&e_core, &e_virt),
            )?;
            let at_bras: Vec<EnergyInputs<'_>> = bras
                .iter()
                .zip(&bra_e)
                .enumerate()
                .map(|(r, (&(b, _), (ec, ev)))| {
                    laid((&bra_held, r * entry_len), &entry_lens, b, (ec, ev))
                })
                .collect();
            let at_bras: Vec<(&EnergyInputs<'_>, f64)> =
                at_bras.iter().zip(&weights).map(|(b, &w)| (b, w)).collect();
            let (_, _, read) = class_couplings_walk(
                gpu,
                class,
                counts,
                &at_blocks,
                (&at_inputs, weight),
                &at_bras,
                (batch, 0.0),
                Some((&rung, None)),
                bars,
                pair_bars,
                (&mut *lambda, frozen),
                (None, true),
                (&mut *host, &mut *host_info),
                &mut work,
                info,
            )?;
            class_matrices(
                gpu,
                class,
                counts,
                &at_inputs,
                (&mut *host, &mut *host_info),
                &mut mats,
                &mut work,
            )?;
            for (to, from) in [
                (&mut dot.y, &read.y),
                (&mut dot.delta, &read.delta),
                (&mut dot.ys, &read.ys),
            ] {
                for (x, v) in to.iter_mut().zip(from) {
                    *x += c * v;
                }
            }
            // S and K read back one at a time, d² each: the two at once
            // pass the allocation record's 1 MiB at d = n_act³ = 343 (#4112).
            for (at, to) in [(0, &mut dot.s), (d2, &mut dot.k)] {
                let from = read_back(gpu, host, &part(&mats, at, d2))?;
                for (x, v) in to.iter_mut().zip(&from) {
                    *x += c * v;
                }
            }
        }
    }

    // The kept span's rotation, where it is taken: Θ from Ṡ before it is
    // sandwiched, the rows' leak V_nᵀ b (the ket's and each bra's) by one
    // walk at U = V, and the span's shares of ẏ and K̇′.
    let span = if rotation == Rotation::In && m < d {
        let mut sp = Span::new(base, &dot.s, d);
        let k_base = read_back(gpu, host, &part(&base_matrices, d2, d2))?;
        let probe = Held {
            u: base.v.clone(),
            lambda: vec![FAR; d],
            y: Vec::new(),
            delta: Vec::new(),
            y_bar: vec![0.0; sh * count * d],
            m: vec![0.0; d2],
            m_delta: vec![0.0; d2],
            core_bar: vec![0.0; counts.core],
            virt_bar: vec![0.0; counts.virt],
            ys: Vec::new(),
            ys_bar: vec![0.0; nbra * count * d],
            ..base.clone()
        };
        let (_, _, read) = class_couplings_walk(
            gpu,
            class,
            counts,
            blocks,
            (inputs, weight),
            bras,
            (batch, 0.0),
            Some((&probe, Some(part(&base_matrices, 0, mats_len)))),
            bars,
            pair_bars,
            (&mut *lambda, frozen),
            (None, true),
            (&mut *host, &mut *host_info),
            &mut work,
            info,
        )?;
        sp.leak = read.y;
        sp.leak_bras = read.ys;
        sp.kvu = sp.k_vu(&k_base, &base.u);
        Some(sp)
    } else {
        None
    };
    // Ṡ′ = Uᵀ Ṡ U and K̇′ = Uᵀ K̇ U (U̇ adds nothing to Ṡ′: U̇ᵀ S U = 0),
    // then the multipliers' tangent, and one fixed walk at it over the base
    // walk's matrices.
    dot.s = sandwich(&base.u, &dot.s, d, m);
    dot.k = sandwich(&base.u, &dot.k, d, m);
    if let Some(sp) = &span {
        sp.onto_dots(&mut dot);
    }
    let tangent = multipliers_tangent(class, counts, base, &dot, (weight, &weights));
    class_couplings_walk(
        gpu,
        class,
        counts,
        blocks,
        (inputs, weight),
        bras,
        (batch, 0.0),
        Some((&tangent, Some(part(&base_matrices, 0, mats_len)))),
        bars,
        pair_bars,
        (&mut *lambda, frozen),
        (None, false),
        (&mut *host, &mut *host_info),
        &mut work,
        info,
    )?;
    let Some(sp) = span else {
        return Ok(());
    };

    // U's tangent: the bars at the base multipliers are quadratic in U, so
    // the symmetric difference along U̇ is exact; every bra's T moves with
    // U.
    let (u_norm, dot_norm) = (norm(&base.u), norm(&sp.u_dot));
    if dot_norm > 0.0 {
        let step = (u_norm / dot_norm).log2().round().exp2();
        for sign in [1.0, -1.0] {
            let c = sign / (2.0 * step);
            let scaled = |x: &[f64]| x.iter().map(|v| c * v).collect::<Vec<f64>>();
            let at = Held {
                u: base
                    .u
                    .iter()
                    .zip(&sp.u_dot)
                    .map(|(u, du)| u + sign * step * du)
                    .collect(),
                y_bar: scaled(&base.y_bar),
                m: scaled(&base.m),
                m_delta: scaled(&base.m_delta),
                core_bar: vec![0.0; counts.core],
                virt_bar: vec![0.0; counts.virt],
                y: Vec::new(),
                delta: Vec::new(),
                ys: Vec::new(),
                ys_bar: scaled(&base.ys_bar),
                ..base.clone()
            };
            class_couplings_walk(
                gpu,
                class,
                counts,
                blocks,
                (inputs, weight),
                bras,
                (batch, 0.0),
                Some((&at, Some(part(&base_matrices, 0, mats_len)))),
                bars,
                pair_bars,
                (&mut *lambda, frozen),
                (None, false),
                (&mut *host, &mut *host_info),
                &mut work,
                info,
            )?;
        }
    }

    // The span bar's derivative in V and σ at fixed R, onto S̄ as U M_Δ Uᵀ
    // of a walk at U = 1 with nothing else held (no bra: its T̄ is zero).
    let y_dot = sp.span_bar_tangent(base);
    let mut identity = vec![0.0; d2];
    for k in 0..d {
        identity[k + d * k] = 1.0;
    }
    let inject = Held {
        u: identity,
        lambda: vec![FAR; d],
        y: Vec::new(),
        delta: Vec::new(),
        y_bar: vec![0.0; sh * count * d],
        m: vec![0.0; d2],
        m_delta: y_dot,
        core_bar: vec![0.0; counts.core],
        virt_bar: vec![0.0; counts.virt],
        ys: Vec::new(),
        ys_bar: Vec::new(),
        ..base.clone()
    };
    class_energy_walk(
        gpu,
        class,
        counts,
        blocks,
        inputs,
        (batch, 0.0),
        Some((&inject, Some(part(&base_matrices, 0, mats_len)))),
        bars,
        (lambda, frozen),
        (None, false),
        (host, host_info),
        &mut work,
        info,
    )?;
    Ok(())
}

/// The entry [`shift`] laid in `held` from `offset` over `lens` from
/// `of`, each field `of`'s own length, with the moved orbital energies
/// `e`; δ is `of`'s.
fn laid<'h>(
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

/// The eigenvalues a probe walk holds (the rows' leak at U = V, and the
/// span bar's derivative at U = 1): far past every Δ, so its amplitudes are
/// round-off and no pole is met; its energy is not read.
const FAR: f64 = 1e30;

/// The Euclidean norm.
fn norm(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// The kept span's rotation along one direction (the module's "The kept
/// span's rotation"), on the host: `S = V σ Vᵀ`, the first `nd` columns of
/// V dropped (`V_n`) and the other `m` kept (`V_k`), every matrix
/// column-major.
struct Span {
    d: usize,
    nd: usize,
    m: usize,
    /// V, the base walk's, `d × d`.
    v: Vec<f64>,
    /// `E = Vᵀ Ṡ V`, `d × d`.
    e: Vec<f64>,
    /// `Θ = E_nk ⊘ Γ`, `nd × m`.
    theta: Vec<f64>,
    /// `Θ′ = Θ V_kᵀ U`, `nd × m`.
    theta_u: Vec<f64>,
    /// `U̇ = V_n Θ′`, `d × m`.
    u_dot: Vec<f64>,
    /// `Γ_nl = σ_l − σ_n`, `nd × m`, 0 where the pair is within σ's
    /// round-off (it rotates nothing).
    gap: Vec<f64>,
    /// `Vᵀ b` of every row, `d` a row, the rows as `y`'s.
    leak: Vec<f64>,
    /// `Vᵀ b_{I←J}` of every bra's row, laid as the bras' `y`.
    leak_bras: Vec<f64>,
    /// `Vᵀ K U`, `d × m`.
    kvu: Vec<f64>,
}

#[allow(
    clippy::disallowed_macros,
    reason = "the span's matrices on the host, d × d at most, as the multipliers"
)]
impl Span {
    /// Θ, Θ′ and U̇ at the base walk's V, σ and U along the raw Ṡ (`d × d`).
    fn new(base: &Held, s_dot: &[f64], d: usize) -> Span {
        let m = base.lambda.len();
        let nd = d - m;
        let v = &base.v;
        let mut sv = vec![0.0; d * d];
        for j in 0..d {
            for i in 0..d {
                sv[i + d * j] = (0..d).map(|k| s_dot[i * d + k] * v[k + d * j]).sum();
            }
        }
        let e = transposed_product(v, &sv, (d, d, d));
        let sigma = &base.sigma;
        let round_off = f64::EPSILON * (d as f64).sqrt() * sigma[d - 1];
        let mut gap = vec![0.0; nd * m];
        let mut theta = vec![0.0; nd * m];
        for l in 0..m {
            for n in 0..nd {
                let g = sigma[nd + l] - sigma[n];
                if g > round_off {
                    gap[n + nd * l] = g;
                    theta[n + nd * l] = e[n + d * (nd + l)] / g;
                }
            }
        }
        let vku = transposed_product(&v[d * nd..], &base.u, (d, m, m));
        let theta_u = product(&theta, &vku, (nd, m, m));
        let u_dot = product(&v[..d * nd], &theta_u, (d, nd, m));
        Span {
            d,
            nd,
            m,
            v: v.clone(),
            e,
            theta,
            theta_u,
            u_dot,
            gap,
            leak: Vec::new(),
            leak_bras: Vec::new(),
            kvu: Vec::new(),
        }
    }

    /// `Vᵀ K U` over the base walk's K (`d × d`, symmetric) and U.
    fn k_vu(&self, k: &[f64], u: &[f64]) -> Vec<f64> {
        transposed_product(
            &self.v,
            &product(k, u, (self.d, self.d, self.m)),
            (self.d, self.d, self.m),
        )
    }

    /// The span's shares of ẏ and K̇′ (`m × m`): `U̇ᵀ b` on every row, the
    /// ket's and each bra's, and `X + Xᵀ`, `X = Θ′ᵀ V_nᵀ K U`.
    fn onto_dots(&self, dot: &mut Dots) {
        let (d, nd, m) = (self.d, self.nd, self.m);
        for (leak, y) in [(&self.leak, &mut dot.y), (&self.leak_bras, &mut dot.ys)] {
            for (r, row) in leak.chunks(d).enumerate() {
                for k in 0..m {
                    y[r * m + k] += (0..nd)
                        .map(|n| self.theta_u[n + nd * k] * row[n])
                        .sum::<f64>();
                }
            }
        }
        let x: Vec<f64> = (0..m * m)
            .map(|kl| {
                let (k, l) = (kl % m, kl / m);
                (0..nd)
                    .map(|n| self.theta_u[n + nd * k] * self.kvu[n + d * l])
                    .sum()
            })
            .collect();
        for l in 0..m {
            for k in 0..m {
                dot.k[k + m * l] += x[k + m * l] + x[l + m * k];
            }
        }
    }

    /// The span bar's derivative in V and σ at fixed R = Ū Uᵀ (the module's
    /// "The kept span's rotation"), `d × d`, at the base walk's
    /// multipliers: Ū's dropped and kept rows `Σ_rows (Vᵀ b) ȳᵀ` over the
    /// ket's rows and each bra's, `+ Vᵀ K U (M + Mᵀ)`, then
    /// `Ẏ = V_n [(E_nn Ψ − Ψ E_kk − Θ R_kk) ⊘ Γ] V_kᵀ + V_n Ψ Θᵀ V_nᵀ − V_k Θᵀ Ψ V_kᵀ`.
    fn span_bar_tangent(&self, base: &Held) -> Vec<f64> {
        let (d, nd, m) = (self.d, self.nd, self.m);
        let mut mp = vec![0.0; m * m];
        for l in 0..m {
            for k in 0..m {
                mp[k + m * l] = base.m[k + m * l] + base.m[l + m * k];
            }
        }
        // Vᵀ Ū, d × m.
        let mut vu_bar = product(&self.kvu, &mp, (d, m, m));
        let rows = self
            .leak
            .chunks(d)
            .zip(base.y_bar.chunks(m))
            .chain(self.leak_bras.chunks(d).zip(base.ys_bar.chunks(m)));
        for (row, bar) in rows {
            for l in 0..m {
                for i in 0..d {
                    vu_bar[i + d * l] += row[i] * bar[l];
                }
            }
        }
        // Uᵀ V_k, m × m.
        let uv = transposed_product(&base.u, &self.v[d * nd..], (d, m, m));
        let r = product(&vu_bar, &uv, (d, m, m));
        let block =
            |x: &[f64], (r0, rows): (usize, usize), (c0, cols): (usize, usize), ld: usize| {
                let mut out = vec![0.0; rows * cols];
                for j in 0..cols {
                    for i in 0..rows {
                        out[i + rows * j] = x[r0 + i + ld * (c0 + j)];
                    }
                }
                out
            };
        let by_gaps = |x: &mut [f64]| {
            for (v, g) in x.iter_mut().zip(&self.gap) {
                *v = if *g > 0.0 { *v / g } else { 0.0 };
            }
        };
        let mut psi = block(&r, (0, nd), (0, m), d);
        by_gaps(&mut psi);
        let r_kk = block(&r, (nd, m), (0, m), d);
        let e_nn = block(&self.e, (0, nd), (0, nd), d);
        let e_kk = block(&self.e, (nd, m), (nd, m), d);
        let mut dk = product(&e_nn, &psi, (nd, nd, m));
        for ((x, a), b) in dk
            .iter_mut()
            .zip(product(&psi, &e_kk, (nd, m, m)))
            .zip(product(&self.theta, &r_kk, (nd, m, m)))
        {
            *x -= a + b;
        }
        by_gaps(&mut dk);
        // Ψ Θᵀ and −Θᵀ Ψ.
        let mut dd = vec![0.0; nd * nd];
        for j in 0..nd {
            for i in 0..nd {
                dd[i + nd * j] = (0..m)
                    .map(|l| psi[i + nd * l] * self.theta[j + nd * l])
                    .sum();
            }
        }
        let kk: Vec<f64> = transposed_product(&self.theta, &psi, (nd, m, m))
            .into_iter()
            .map(|x| -x)
            .collect();
        let (vn, vk) = self.v.split_at(d * nd);
        let mut out = vec![0.0; d * d];
        for (left, mid, right, (a, b)) in [
            (vn, &dk, vk, (nd, m)),
            (vn, &dd, vn, (nd, nd)),
            (vk, &kk, vk, (m, m)),
        ] {
            let lm = product(left, mid, (d, a, b));
            for j in 0..d {
                for i in 0..d {
                    out[i + d * j] += (0..b)
                        .map(|p| lm[i + d * p] * right[j + d * p])
                        .sum::<f64>();
                }
            }
        }
        out
    }
}

/// `aᵀ b`, `a` `k × r` and `b` `k × c`, column-major.
#[allow(clippy::disallowed_macros, reason = "the span's matrices on the host")]
fn transposed_product(a: &[f64], b: &[f64], (k, r, c): (usize, usize, usize)) -> Vec<f64> {
    let mut out = vec![0.0; r * c];
    for j in 0..c {
        for i in 0..r {
            out[i + r * j] = (0..k).map(|p| a[p + k * i] * b[p + k * j]).sum();
        }
    }
    out
}

/// `a b`, `a` `r × k` and `b` `k × c`, column-major.
#[allow(clippy::disallowed_macros, reason = "the span's matrices on the host")]
fn product(a: &[f64], b: &[f64], (r, k, c): (usize, usize, usize)) -> Vec<f64> {
    let mut out = vec![0.0; r * c];
    for j in 0..c {
        for i in 0..r {
            out[i + r * j] = (0..k).map(|p| a[i + r * p] * b[p + k * j]).sum();
        }
    }
    out
}

/// The rungs' reads differentiated: y, Δ, Ṡ′ and K̇′ (`d × d` until
/// sandwiched, then `m × m`) and each bra's `y_{I←J}`.
struct Dots {
    y: Vec<f64>,
    delta: Vec<f64>,
    s: Vec<f64>,
    k: Vec<f64>,
    ys: Vec<f64>,
}

/// `Uᵀ X U`, `m × m`, for `X` `d × d` symmetric and `U` `d × m`
/// column-major.
#[allow(
    clippy::disallowed_macros,
    reason = "a d × m product on the host, as the multipliers"
)]
fn sandwich(u: &[f64], x: &[f64], d: usize, m: usize) -> Vec<f64> {
    let mut xu = vec![0.0; d * m];
    for l in 0..m {
        for i in 0..d {
            xu[i + d * l] = (0..d).map(|j| x[i * d + j] * u[j + d * l]).sum();
        }
    }
    let mut out = vec![0.0; m * m];
    for l in 0..m {
        for k in 0..m {
            out[k + m * l] = (0..d).map(|i| u[i + d * k] * xu[i + d * l]).sum();
        }
    }
    out
}

/// What a tuple's energy pairs its row with (the module's "The two
/// terms"): nothing, at its scale `c`; its partner's row (Sijr's); or its
/// exchange row (Srsi's).
#[derive(Clone, Copy)]
enum Pair {
    Single(f64),
    Row(usize),
    Exchange,
}

/// Each tuple of `class` (any but Sijrs) over the whole
/// extent, in [`super::pc`]'s order: its index, its pairing, and the
/// virtual and core orbitals its Δ reads, `+` and `−`.
fn each_tuple(class: Class, c: &Counts, mut f: impl FnMut(usize, Pair, &[usize], &[usize])) {
    let (nc, nv) = (c.core, c.virt);
    match class {
        Class::Sijr => {
            for r in 0..nv {
                for j in 0..nc {
                    for i in 0..nc {
                        let partner = (r * nc + i) * nc + j;
                        f((r * nc + j) * nc + i, Pair::Row(partner), &[r], &[j, i]);
                    }
                }
            }
        }
        Class::Srsi => {
            for r in 0..nv {
                for s in 0..nv {
                    for i in 0..nc {
                        f((r * nv + s) * nc + i, Pair::Exchange, &[r, s], &[i]);
                    }
                }
            }
        }
        Class::Srs => {
            for r in 0..nv {
                for s in 0..nv {
                    f(r * nv + s, Pair::Single(0.5), &[r, s], &[]);
                }
            }
        }
        Class::Sij => {
            for i in 0..nc {
                for j in 0..nc {
                    f(i * nc + j, Pair::Single(0.5), &[], &[i, j]);
                }
            }
        }
        Class::Sir => {
            for r in 0..nv {
                for i in 0..nc {
                    f(r * nc + i, Pair::Single(1.0), &[r], &[i]);
                }
            }
        }
        Class::Sr => {
            for r in 0..nv {
                f(r, Pair::Single(1.0), &[r], &[]);
            }
        }
        Class::Si => {
            for i in 0..nc {
                f(i, Pair::Single(1.0), &[], &[i]);
            }
        }
        Class::Sijrs => {}
    }
}

/// The multipliers' tangent (the module's "The two terms" and "PC-QD") at
/// the base walk's reads `base` along the rungs' `dot`, at the ket's
/// weight and each bra's, as the held set of the one fixed walk that takes
/// it onto the bars.
#[allow(
    clippy::disallowed_macros,
    reason = "the multipliers and their tangent, a double a tuple and mode, as the reverse's own"
)]
fn multipliers_tangent(
    class: Class,
    c: &Counts,
    base: &Held,
    dot: &Dots,
    (weight, bras): (f64, &[f64]),
) -> Held {
    let m = base.lambda.len();
    let (sdot, kdot) = (&dot.s, &dot.k);
    let rows = base.delta.len() * m;
    let sh = base.y.len() / rows;
    let nbra = bras.len();
    // g and ġ of every row (Srsi's exchange rows after its own), then of
    // each bra's, through the ket's one factorization.
    let solve = |y: &[f64], y_dot: &[f64], g: &mut [f64], g_dot: &mut [f64]| {
        for (t, (&delta, &delta_dot)) in base.delta.iter().zip(&dot.delta).enumerate() {
            let at = t * m;
            let gt: Vec<f64> = (0..m)
                .map(|k| y[at + k] / (base.lambda[k] + delta))
                .collect();
            for k in 0..m {
                let a_g: f64 = (0..m)
                    .map(|l| (kdot[k + m * l] + delta * sdot[k + m * l]) * gt[l])
                    .sum::<f64>()
                    + delta_dot * gt[k];
                g[at + k] = gt[k];
                g_dot[at + k] = (y_dot[at + k] - a_g) / (base.lambda[k] + delta);
            }
        }
    };
    let mut g = vec![0.0; sh * rows];
    let mut g_dot = vec![0.0; sh * rows];
    for share in 0..sh {
        let r = share * rows..(share + 1) * rows;
        solve(
            &base.y[r.clone()],
            &dot.y[r.clone()],
            &mut g[r.clone()],
            &mut g_dot[r],
        );
    }
    let mut gb = vec![0.0; nbra * rows];
    let mut gb_dot = vec![0.0; nbra * rows];
    for b in 0..nbra {
        let r = b * rows..(b + 1) * rows;
        solve(
            &base.ys[r.clone()],
            &dot.ys[r.clone()],
            &mut gb[r.clone()],
            &mut gb_dot[r],
        );
    }
    let mut out = Held {
        y: Vec::new(),
        delta: Vec::new(),
        y_bar: vec![0.0; sh * rows],
        m: vec![0.0; m * m],
        m_delta: vec![0.0; m * m],
        core_bar: vec![0.0; c.core],
        virt_bar: vec![0.0; c.virt],
        ys: Vec::new(),
        ys_bar: vec![0.0; nbra * rows],
        ..base.clone()
    };
    let mut w = vec![0.0; m];
    let mut w_dot = vec![0.0; m];
    let mut a = vec![0.0; m];
    let mut a_dot = vec![0.0; m];
    each_tuple(class, c, |t, pair, virt, core| {
        let at = t * m;
        let (delta, delta_dot) = (base.delta[t], dot.delta[t]);
        let (g_t, g_t_dot) = (&g[at..at + m], &g_dot[at..at + m]);
        for k in 0..m {
            let (wk, wk_dot, bar_dot) = match pair {
                Pair::Single(s) => (s * g_t[k], s * g_t_dot[k], -2.0 * s * g_t_dot[k]),
                Pair::Row(p) => {
                    let (gp, gp_dot) = (g[p * m + k], g_dot[p * m + k]);
                    (
                        2.0 * g_t[k] - gp,
                        2.0 * g_t_dot[k] - gp_dot,
                        -(4.0 * g_t_dot[k] - 2.0 * gp_dot),
                    )
                }
                Pair::Exchange => {
                    let (gx, gx_dot) = (g[rows + at + k], g_dot[rows + at + k]);
                    out.y_bar[rows + at + k] += weight * g_t_dot[k];
                    (
                        2.0 * g_t[k] - gx,
                        2.0 * g_t_dot[k] - gx_dot,
                        -(4.0 * g_t_dot[k] - gx_dot),
                    )
                }
            };
            w[k] = wk;
            w_dot[k] = wk_dot;
            out.y_bar[at + k] += weight * bar_dot;
            // Each bra's coupling −Σ y_I w: its ȳ on y_I, its share of
            // the ket's ȳ, and of a.
            let mut ak = weight * g_t[k];
            let mut ak_dot = weight * g_t_dot[k];
            for (r, &wb) in bras.iter().enumerate() {
                let (gbk, gbk_dot) = (gb[r * rows + at + k], gb_dot[r * rows + at + k]);
                ak += wb * gbk;
                ak_dot += wb * gbk_dot;
                out.ys_bar[r * rows + at + k] = -wb * wk_dot;
                match pair {
                    Pair::Single(s) => out.y_bar[at + k] -= s * wb * gbk_dot,
                    Pair::Row(p) => {
                        out.y_bar[at + k] -= 2.0 * wb * gbk_dot;
                        out.y_bar[p * m + k] += wb * gbk_dot;
                    }
                    Pair::Exchange => {
                        out.y_bar[at + k] -= 2.0 * wb * gbk_dot;
                        out.y_bar[rows + at + k] += wb * gbk_dot;
                    }
                }
            }
            a[k] = ak;
            a_dot[k] = ak_dot;
        }
        let mut r_dot = 0.0;
        for l in 0..m {
            for k in 0..m {
                let x = a_dot[k] * w[l] + a[k] * w_dot[l];
                out.m[k + m * l] += x;
                out.m_delta[k + m * l] += delta_dot * a[k] * w[l] + delta * x;
                r_dot += a[k] * sdot[k + m * l] * w[l];
            }
            r_dot += a_dot[l] * w[l] + a[l] * w_dot[l];
        }
        for &v in virt {
            out.virt_bar[v] += r_dot;
        }
        for &i in core {
            out.core_bar[i] -= r_dot;
        }
    });
    out
}

/// `src` read back through the host end.
#[track_caller]
fn read_back<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    host: &mut Option<H>,
    src: &impl DeviceSlice<f64>,
) -> Result<Vec<f64>> {
    let end = crate::home(host, "nevpt2 PC Hessian-vector product's");
    let end = turn_read!(gpu.stream().download(end, src)?)?;
    let out = end[..src.len()].to_vec();
    *host = Some(end);
    Ok(out)
}
