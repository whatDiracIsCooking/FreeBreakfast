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
//! walk's ([`class_energy_walk`](super::pc_adjoint::class_energy_walk)) at the multipliers `g = A⁻¹ y` gives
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
//!   (Δ̇ a wᵀ + Δ (ȧ wᵀ + a ẇᵀ))` and `Ṙ = ȧ·w + a·ẇ + aᵀ Ṡ′ w`, written
//!   analytically: the multipliers are rational in the inputs (the
//!   module's "On the device" says where each runs);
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
//! `E = Vᵀ Ṡ V`, Ṡ the metric's polarization (below); `V_k` rotates into the dropped modes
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
//! Four more walks a direction where the cut drops a mode, and their
//! `d × d` products on the device. On `n2_ccpvdz_cas44_casscf_df` at a floor of 2e-3,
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
//! from what each read, ẏ and Δ̇. Each shifted walk builds its own S, K
//! and S₁; the walk at the base inputs reads the base walk's ("One set of
//! matrices at the base inputs", the energy README's). It does **not**
//! hold for the multipliers, which is why their tangent is written
//! analytically.
//!
//! **Ṡ and K̇ are not the rungs'** but their own central polarization,
//! `(A(x + s_m ẋ) − A(x − s_m ẋ)) / 2 s_m`, exact since S and K are of
//! degree at most two along the line, at `s_m` the power of two nearest
//! the smallest ‖x‖ / ‖ẋ‖ over the integrals and the RDMs (`cpp-final`'s
//! `pc_solve_tangent`, `tangent_steps` and `polarization_step`). The two
//! carry different rounding into `Ṡ′ = Uᵀ Ṡ U`, whose thin modes amplify
//! it by 1 / kept: the six rungs at a 64th of the ratio carry about
//! Σ |w_k| / k · 64 ≈ 117 times a build's rounding over the tangent's
//! scale, the polarization about one. At a class kept near 1e-8 the rungs'
//! left the product asymmetric by 1e-11 of its largest term,
//! `h2co_skew_ccpvdz_sa3_weighted`'s state 1 Hessian by 6e-9 of its
//! largest element against the page's 1e-9; the polarization's by 6e-11
//! (#4218). Then `Ṡ′ = Uᵀ Ṡ U` and `K̇′`.
//!
//! Seven fixed walks a direction, and two builds of S, K and S₁ (and the
//! kept span's rotation's four, below).
//!
//! # On the device
//!
//! Every `d²`- or `m²`-sized matrix of the product is on the device, in
//! [`couplings_hvp_scratch`]'s scratch, `ALGEBRA` (20) slots of `d²` (2 MiB
//! each at n_act = 8, past the allocation record a step's body is held
//! to, `docs/memory.md`, "The budget"), and its products are the guard's
//! gemms: the base walk's U, V, M and M_Δ, put up once; Ṡ and K̇, summed
//! from the polarization's two S and K as `c S · 1 + Ṡ`; Ṡ′ and K̇′; the
//! kept span's E, Θ, Θ′, U̇ and `Vᵀ K U`, and its `Ẏ`; the multipliers'
//! tangent's Ṁ = Ȧ Wᵀ + A Ẇᵀ and Ṁ_Δ = (A Δ̇ + Ȧ Δ) Wᵀ + A Δ Ẇᵀ, `Ȧ g =
//! K̇′ G + Δ Ṡ′ G + Δ̇ g` and `aᵀ Ṡ′ w`, each over a run of tuples a tile
//! holds. Every fixed walk's held set has its four d²-sized fields there,
//! [`Part`]s ([`super::pc_adjoint::HeldField`]): a rung's `c M` and `c M_Δ`
//! are scaled on the device, not cloned on the host. The host keeps what is
//! a row or a tuple long (y, Δ, ȳ and the multipliers' tangent ġ) and the
//! elementwise steps no gemm is, the division by λ + Δ and by the gaps Γ
//! (`nd × m`, a quarter of `d²` at most). The multipliers g = y / (λ + Δ)
//! are not held but read where they are used, and each tuple's a and w,
//! with their tangents, go up a run of tuples at a time through the host
//! end, never a row long on the heap (#4313). The arithmetic is the host's
//! up to each gemm's order of summation.
//!
//! # PC-QD
//!
//! A ket J with its bras I ([`super::pc_adjoint`], "PC-QD") is the same
//! product over [`class_couplings_walk`](super::pc_adjoint::class_couplings_walk), one body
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
//! | `pc_solve_tangent`'s Ṫ, K̇′ and Ṡ′ at no rotation | the rungs' y by the exact weights; S's and K's polarization at its own step |
//! | `pc_tangent_slab`'s ġ and the multipliers' tangent | from the base walk's report, its matrices' products on the device |
//! | `pc_fixed_kets`, `pc_hvp_slab`, `pc_fixed_finish` | [`class_energy_walk`](super::pc_adjoint::class_energy_walk) at a [`Held`] |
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
use super::pc::{dispatch, relative_cut, shares, sizes, tuples};
use super::pc_adjoint::{
    Held, HeldField, adjoint_scratch, class_matrices, class_matrices_scratch, couplings_walk,
    matrices_len, pc_effective_hamiltonian_adjoint_scratch, transition_matrices_len,
};
use super::sc::{Batch, Class, EnergyInputs};
use super::sc_adjoint::EnergyBars;
use super::sc_hvp::{LINE, line_step, metric_step, moved, shift, shifted_lens};
use crate::{OP_N, OP_T};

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
/// whole length, and the five B blocks), one set of S, K and S₁
/// ([`matrices_len`]) and the product's d² algebra (the module's "On the
/// device", 20 `d²` and one) beside the larger of [`adjoint_scratch`]'s
/// and a build of S, K and S₁; pinned, [`adjoint_scratch`]'s or S, K and
/// S₁'s.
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
    let algebra = algebra_len(sizes(class, counts).0);
    Ok((
        shifted + mats + algebra + device.max(build).max(8),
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

/// The tangent of `class`'s bars at the state `inputs` over the MO blocks
/// `blocks` on gpu0 along `direction`, its blocks' and its inputs'
/// tangents (δ's unread), the module's two terms: the tangent of every bar
/// [`class_energy_adjoint`](super::pc_adjoint::class_energy_adjoint)
/// gives at `floor`, added onto `bars`, and of Λ's, added onto `lambda`
/// (Λ's layout, the frozen orbitals before the correlated frame), the kept
/// span's rotation as `rotation` says. `base` is the class's own walk at
/// `inputs` at `floor` ([`class_energy_walk`](super::pc_adjoint::class_energy_walk) with no held set, its report
/// on), and `base_matrices` the S, K and S₁ it kept. Its slabs are walked
/// `batch` of the batch axis at a time; `scratch` and `host` hold
/// [`hvp_scratch`]'s doubles, `info` and `host_info` one `i32` each. It
/// synchronizes a few times a slab, seven walks and two builds a call, and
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

/// [`class_energy_hvp_at`] of the ket `inputs` at its weight `W̄_JJ` with
/// its `bras` beside it, each the pair (J, I)'s transition entry and its
/// `W̄_IJ`, as [`class_couplings_walk`](super::pc_adjoint::class_couplings_walk) takes them (the module's "PC-QD"):
/// the tangent along `direction`, the blocks', the ket's and each bra's
/// entry's tangents in `bras`' order, of every bar that walk gives at
/// `floor` at the weights held, added onto `bars`, Λ's onto `lambda` and
/// each bra's transition dm1, dm2 and dm3 bars' onto its set of
/// `pair_bars`, laid as that walk lays them. `base` is that walk's own
/// walk at `inputs` and `bras` at `floor`, its report on, and the S, K and
/// S₁ it kept with each bra's S^(J,I) and S₁^(J,I) after them
/// ([`transition_matrices_len`] each), which every walk at the base inputs
/// reads (#4218). A bra's shared fields (the integrals, the `h1e_v` and the
/// orbital energies) are its entry's own, each moved along its own
/// direction, so a caller gives every entry the same shared tangent.
/// `scratch` and `host` hold [`couplings_hvp_scratch`]'s doubles at the
/// bras' count, `info` and `host_info` one `i32` each. With no bra and
/// `W̄_JJ` 1 it is [`class_energy_hvp_at`]'s arithmetic.
///
/// # Errors
/// [`class_energy_hvp_at`]'s; `InvalidConfig` for a direction count that
/// is not the bras', a `base` without each bra's `y_{I←J}` and `ȳ`, base
/// matrices not the ket's and every bra's, or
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
pub fn class_couplings_hvp_at<B, H, I>(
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
    (base, base_matrices): (&Held<B>, Part<'_, f64>),
    bars: &mut EnergyBars<'_>,
    pair_bars: &mut impl DeviceSliceMut<f64>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Status
where
    B: HeldField,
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
    let fields = [
        ("U", base.u.doubles(), d * m),
        ("V", base.v.doubles(), d * d),
        ("M", base.m.doubles(), m * m),
        ("M_Δ", base.m_delta.doubles(), m * m),
    ];
    if let Some((what, got, want)) = fields.iter().find(|(_, got, want)| got != want) {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} Hessian-vector product: its base walk reports {got} doubles of \
             {what}, not {want}: it was walked without its report"
        )));
    }
    let lens = shifted_lens(counts);
    let mut entry_lens = lens;
    entry_lens[ENTRY..].fill(0);
    let entry_len: usize = entry_lens.iter().sum();
    let ket_len: usize = lens.iter().sum();
    let shifted_len = ket_len + nbra * entry_len;
    let mats_len = matrices_len(class, counts);
    // The base walk's S, K and S₁ and every bra's S^(J,I) and S₁^(J,I),
    // which each walk at the base inputs reads (#4218).
    let base_len = mats_len + nbra * transition_matrices_len(class, counts);
    if base_matrices.len() != base_len {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} Hessian-vector product: its base walk's matrices are {} \
             doubles, not the ket's {mats_len} and {nbra} bras' transition metrics, {base_len}",
            base_matrices.len()
        )));
    }
    let alg_len = algebra_len(d);
    let host_len = host.as_ref().map_or(0, |h| h.len());
    if scratch.len() < shifted_len + mats_len + alg_len + 8 || host_len < mats_len.max(8) {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} Hessian-vector product: its scratch is {} doubles and its host \
             end {host_len}, under the {} and {} it takes before the walks'",
            scratch.len(),
            shifted_len + mats_len + alg_len + 8,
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
    let (mut mats, mut rest) = split_at_mut(&mut rest, mats_len);
    let (mut alg, mut work) = split_at_mut(&mut rest, alg_len);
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

    // The product's d² algebra on the device (the module's "On the
    // device"): the base walk's U, V, M and M_Δ, the held sets' M and M_Δ,
    // Ṡ and K̇, then Ṡ′ and K̇′, the kept span's matrices and
    // seven tiles, all `d²`, and the one a sum by gemm reads.
    let d2 = d * d;
    let (di, mi, d2i) = (
        dispatch(class, d)?,
        dispatch(class, m)?,
        dispatch(class, d2)?,
    );
    let (mut one, mut rest) = split_at_mut(&mut alg, 1);
    let (mut ub, mut rest) = split_at_mut(&mut rest, d2);
    let (mut vb, mut rest) = split_at_mut(&mut rest, d2);
    let (mut mb, mut rest) = split_at_mut(&mut rest, d2);
    let (mut mdb, mut rest) = split_at_mut(&mut rest, d2);
    let (mut rm, mut rest) = split_at_mut(&mut rest, d2);
    let (mut rmd, mut rest) = split_at_mut(&mut rest, d2);
    let (mut s_prime, mut rest) = split_at_mut(&mut rest, d2);
    let (mut k_prime, mut rest) = split_at_mut(&mut rest, d2);
    let (mut e, mut rest) = split_at_mut(&mut rest, d2);
    let (mut theta, mut rest) = split_at_mut(&mut rest, d2);
    let (mut theta_u, mut rest) = split_at_mut(&mut rest, d2);
    let (mut u_dot, mut rest) = split_at_mut(&mut rest, d2);
    let (mut kvu, mut tiles) = split_at_mut(&mut rest, d2);
    put(gpu, host, &mut one, &[1.0])?;
    base.u.onto(gpu, host, &mut part_mut(&mut ub, 0, d * m))?;
    base.v.onto(gpu, host, &mut vb)?;
    base.m.onto(gpu, host, &mut part_mut(&mut mb, 0, m * m))?;
    base.m_delta
        .onto(gpu, host, &mut part_mut(&mut mdb, 0, m * m))?;
    let (ub, vb, mb, mdb, one) = (
        part(&ub, 0, d * m),
        part(&vb, 0, d2),
        part(&mb, 0, m * m),
        part(&mdb, 0, m * m),
        part(&one, 0, 1),
    );
    let on = gpu.stream();

    // The six fixed walks at the shifted inputs, each at its rung's share
    // of the base multipliers, and the rungs' y and Δ; then S's and K's
    // polarization.
    let mut dot = Dots {
        y: vec![0.0; sh * rows],
        delta: vec![0.0; count],
        ys: vec![0.0; nbra * rows],
    };
    {
        let (mut s_dot, mut rest) = split_at_mut(&mut tiles, d2);
        let (mut k_dot, _) = split_at_mut(&mut rest, d2);
        on.zero(&mut s_dot)?;
        on.zero(&mut k_dot)?;
        for (k, w) in LINE {
            for sign in [1.0, -1.0] {
                let t = sign * k * s;
                let c = sign * w / (2.0 * k * s);
                scale(gpu, (c, &mb, mi), &mut rm)?;
                scale(gpu, (c, &mdb, mi), &mut rmd)?;
                let rung = Held {
                    y_bar: scaled(c, &base.y_bar),
                    ys_bar: scaled(c, &base.ys_bar),
                    ..at_base(
                        base,
                        counts,
                        (ub, vb),
                        (part(&rm, 0, m * m), part(&rmd, 0, m * m)),
                    )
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
                let (_, _, read) = couplings_walk(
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
                for (to, from) in [
                    (&mut dot.y, &read.y),
                    (&mut dot.delta, &read.delta),
                    (&mut dot.ys, &read.ys),
                ] {
                    for (x, v) in to.iter_mut().zip(from) {
                        *x += c * v;
                    }
                }
            }
        }
        // Ṡ and K̇ by their central polarization at the metric step (the
        // module's "Exact by degree"): S and K are of degree at most two
        // along the line, so one pair of builds at ± s_m is exact, and s_m
        // the power of two nearest the smallest ‖x‖ / ‖ẋ‖ over the groups
        // they read keeps the difference's rounding at the tangent's own
        // scale, where the line's six rungs at a 64th of it carry about a
        // hundred times that into Ṡ′ = Uᵀ Ṡ U, whose thin modes amplify it
        // by 1 / kept (#4218).
        if let Some(sm) = metric_step(
            gpu,
            (blocks, inputs),
            (dot_blocks, dot_inputs),
            host,
            &mut work,
        )? {
            for sign in [1.0, -1.0] {
                let t = sign * sm;
                let c = sign / (2.0 * sm);
                let e_core = moved(inputs.e_core, &along, t, |d| d.e_core);
                let e_virt = moved(inputs.e_virt, &along, t, |d| d.e_virt);
                let (mut ket_held, _) = split_at_mut(&mut held, ket_len);
                let (at_inputs, _) = shift(
                    gpu,
                    &lens,
                    (blocks, inputs),
                    &along,
                    t,
                    &mut ket_held,
                    (&e_core, &e_virt),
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
                add(gpu, (c, &part(&mats, 0, d2), d2i), &one, &mut s_dot)?;
                add(gpu, (c, &part(&mats, d2, d2), d2i), &one, &mut k_dot)?;
            }
        }
    }

    // The kept span's rotation, where it is taken: Θ from Ṡ before it is
    // sandwiched, the rows' leak V_nᵀ b (the ket's and each bra's) by one
    // walk at U = V, and the span's shares of ẏ and K̇′.
    let span = if rotation == Rotation::In && m < d {
        let nd = d - m;
        let ndi = dispatch(class, nd)?;
        let (s_dot, mut rest) = split_at_mut(&mut tiles, d2);
        let (_, mut rest) = split_at_mut(&mut rest, d2);
        let (mut t1, mut rest) = split_at_mut(&mut rest, d2);
        let (mut t2, _) = split_at_mut(&mut rest, d2);
        let (v_n, v_k) = (part(&vb, 0, d * nd), part(&vb, d * nd, d * m));
        // E = Vᵀ Ṡ V.
        gpu.gemm(
            OP_N, OP_N, di, di, di, 1.0, &s_dot, di, &vb, di, 0.0, &mut t1, di,
        )?;
        gpu.gemm(
            OP_T, OP_N, di, di, di, 1.0, &vb, di, &t1, di, 0.0, &mut e, di,
        )?;
        // Θ = E_nk ⊘ Γ on the host, `nd × m`, from E's kept columns.
        let round_off = f64::EPSILON * (d as f64).sqrt() * base.sigma[d - 1];
        let mut gap = vec![0.0; nd * m];
        let mut th = vec![0.0; nd * m];
        with_read(gpu, host, &part(&e, d * nd, d * m), |x| {
            for l in 0..m {
                for n in 0..nd {
                    let g = base.sigma[nd + l] - base.sigma[n];
                    if g > round_off {
                        gap[n + nd * l] = g;
                        th[n + nd * l] = x[n + d * l] / g;
                    }
                }
            }
        })?;
        put(gpu, host, &mut theta, &th)?;
        // Θ′ = Θ V_kᵀ U and U̇ = V_n Θ′.
        gpu.gemm(
            OP_T, OP_N, mi, mi, di, 1.0, &v_k, di, &ub, di, 0.0, &mut t2, mi,
        )?;
        gpu.gemm(
            OP_N,
            OP_N,
            ndi,
            mi,
            mi,
            1.0,
            &theta,
            ndi,
            &t2,
            mi,
            0.0,
            &mut theta_u,
            ndi,
        )?;
        gpu.gemm(
            OP_N, OP_N, di, mi, ndi, 1.0, &v_n, di, &theta_u, ndi, 0.0, &mut u_dot, di,
        )?;
        // Vᵀ K U over the base walk's K.
        let k_base = part(&base_matrices, d2, d2);
        gpu.gemm(
            OP_N, OP_N, di, mi, di, 1.0, &k_base, di, &ub, di, 0.0, &mut t1, di,
        )?;
        gpu.gemm(
            OP_T, OP_N, di, mi, di, 1.0, &vb, di, &t1, di, 0.0, &mut kvu, di,
        )?;
        let mut theta_host = vec![0.0; nd * m];
        with_read(gpu, host, &part(&theta_u, 0, nd * m), |x| {
            theta_host.copy_from_slice(x);
        })?;
        on.zero(&mut rm)?;
        on.zero(&mut rmd)?;
        let probe = Held {
            lambda: vec![FAR; d],
            y_bar: vec![0.0; sh * count * d],
            ys_bar: vec![0.0; nbra * count * d],
            ..at_base(
                base,
                counts,
                (vb, vb),
                (part(&rm, 0, d2), part(&rmd, 0, d2)),
            )
        };
        let (_, _, read) = couplings_walk(
            gpu,
            class,
            counts,
            blocks,
            (inputs, weight),
            bras,
            (batch, 0.0),
            Some((&probe, Some(part(&base_matrices, 0, base_len)))),
            bars,
            pair_bars,
            (&mut *lambda, frozen),
            (None, true),
            (&mut *host, &mut *host_info),
            &mut work,
            info,
        )?;
        Some(Span {
            nd,
            gap,
            theta_u: theta_host,
            leak: read.y,
            leak_bras: read.ys,
        })
    } else {
        None
    };
    // Ṡ′ = Uᵀ Ṡ U and K̇′ = Uᵀ K̇ U (U̇ adds nothing to Ṡ′: U̇ᵀ S U = 0),
    // then the span's shares of ẏ and K̇′, the multipliers' tangent, and
    // one fixed walk at it over the base walk's matrices.
    {
        let (s_dot, mut rest) = split_at_mut(&mut tiles, d2);
        let (k_dot, mut rest) = split_at_mut(&mut rest, d2);
        let (_, mut rest) = split_at_mut(&mut rest, d2);
        let (mut t2, _) = split_at_mut(&mut rest, d2);
        for (raw, to) in [(&s_dot, &mut s_prime), (&k_dot, &mut k_prime)] {
            gpu.gemm(
                OP_N, OP_N, di, mi, di, 1.0, raw, di, &ub, di, 0.0, &mut t2, di,
            )?;
            gpu.gemm(OP_T, OP_N, mi, mi, di, 1.0, &ub, di, &t2, di, 0.0, to, mi)?;
        }
    }
    if let Some(sp) = &span {
        sp.onto_dots(m, &mut dot);
        // X + Xᵀ, X = Θ′ᵀ V_nᵀ K U, onto K̇′.
        let ndi = dispatch(class, sp.nd)?;
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            mi,
            ndi,
            1.0,
            &theta_u,
            ndi,
            &kvu,
            di,
            1.0,
            &mut k_prime,
            mi,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            mi,
            ndi,
            1.0,
            &kvu,
            di,
            &theta_u,
            ndi,
            1.0,
            &mut k_prime,
            mi,
        )?;
    }
    let tangent_bars = multipliers_tangent(
        gpu,
        (class, counts),
        base,
        &dot,
        (&part(&s_prime, 0, m * m), &part(&k_prime, 0, m * m)),
        (weight, &weights),
        (&mut rm, &mut rmd),
        (&mut tiles, d2),
        host,
    )?;
    drop(dot);
    let tangent = Held {
        y_bar: tangent_bars.y_bar,
        core_bar: tangent_bars.core_bar,
        virt_bar: tangent_bars.virt_bar,
        ys_bar: tangent_bars.ys_bar,
        ..at_base(
            base,
            counts,
            (ub, vb),
            (part(&rm, 0, m * m), part(&rmd, 0, m * m)),
        )
    };
    couplings_walk(
        gpu,
        class,
        counts,
        blocks,
        (inputs, weight),
        bras,
        (batch, 0.0),
        Some((&tangent, Some(part(&base_matrices, 0, base_len)))),
        bars,
        pair_bars,
        (&mut *lambda, frozen),
        (None, false),
        (&mut *host, &mut *host_info),
        &mut work,
        info,
    )?;
    drop(tangent);
    let Some(sp) = span else {
        return Ok(());
    };
    let nd = sp.nd;
    let ndi = dispatch(class, nd)?;

    // U's tangent: the bars at the base multipliers are quadratic in U, so
    // the symmetric difference along U̇ is exact; every bra's T moves with
    // U.
    let u_dot = part(&u_dot, 0, d * m);
    let u_norm = with_read(gpu, host, &ub, norm)?;
    let dot_norm = with_read(gpu, host, &u_dot, norm)?;
    if dot_norm > 0.0 {
        let step = (u_norm / dot_norm).log2().round().exp2();
        let (mut at_u, _) = split_at_mut(&mut tiles, d * m);
        for sign in [1.0, -1.0] {
            let c = sign / (2.0 * step);
            gpu.geam(
                OP_N,
                OP_N,
                di,
                mi,
                1.0,
                &ub,
                di,
                sign * step,
                &u_dot,
                di,
                &mut at_u,
                di,
            )?;
            scale(gpu, (c, &mb, mi), &mut rm)?;
            scale(gpu, (c, &mdb, mi), &mut rmd)?;
            let at = Held {
                y_bar: scaled(c, &base.y_bar),
                ys_bar: scaled(c, &base.ys_bar),
                ..at_base(
                    base,
                    counts,
                    (part(&at_u, 0, d * m), vb),
                    (part(&rm, 0, m * m), part(&rmd, 0, m * m)),
                )
            };
            couplings_walk(
                gpu,
                class,
                counts,
                blocks,
                (inputs, weight),
                bras,
                (batch, 0.0),
                Some((&at, Some(part(&base_matrices, 0, base_len)))),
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

    // The span bar's derivative in V and σ at fixed R = Ū Uᵀ (the module's
    // "The kept span's rotation"), at the base walk's multipliers: Ū's
    // rows `Vᵀ Ū = Vᵀ K U (M + Mᵀ) + Σ_rows (Vᵀ b) ȳᵀ` over the ket's rows
    // and each bra's, then `Ẏ = V_n [(E_nn Ψ − Ψ E_kk − Θ R_kk) ⊘ Γ] V_kᵀ +
    // V_n Ψ Θᵀ V_nᵀ − V_k Θᵀ Ψ V_kᵀ`, onto S̄ as U M_Δ Uᵀ of a walk at U =
    // 1 with nothing else held (no bra: its T̄ is zero).
    let (v_n, v_k) = (part(&vb, 0, d * nd), part(&vb, d * nd, d * m));
    let (mut t0, mut rest) = split_at_mut(&mut tiles, d2);
    let (mut vu_bar, mut rest) = split_at_mut(&mut rest, d2);
    let (mut t2, mut rest) = split_at_mut(&mut rest, d2);
    let (mut t3, mut rest) = split_at_mut(&mut rest, d2);
    let (mut dk, mut rest) = split_at_mut(&mut rest, d2);
    let (mut dd, mut rest) = split_at_mut(&mut rest, d2);
    let (mut kk, _) = split_at_mut(&mut rest, d2);
    gpu.geam(OP_N, OP_T, mi, mi, 1.0, &mb, mi, 1.0, &mb, mi, &mut t0, mi)?;
    gpu.gemm(
        OP_N,
        OP_N,
        di,
        mi,
        mi,
        1.0,
        &kvu,
        di,
        &t0,
        mi,
        0.0,
        &mut vu_bar,
        di,
    )?;
    for (leak, bar) in [(&sp.leak, &base.y_bar), (&sp.leak_bras, &base.ys_bar)] {
        let rows = leak.len() / d;
        for r0 in (0..rows).step_by(d) {
            let r1 = (r0 + d).min(rows);
            let n = dispatch(class, r1 - r0)?;
            put(
                gpu,
                host,
                &mut part_mut(&mut t2, 0, d * (r1 - r0)),
                &leak[d * r0..d * r1],
            )?;
            put(
                gpu,
                host,
                &mut part_mut(&mut t3, 0, m * (r1 - r0)),
                &bar[m * r0..m * r1],
            )?;
            gpu.gemm(
                OP_N,
                OP_T,
                di,
                mi,
                n,
                1.0,
                &t2,
                di,
                &t3,
                mi,
                1.0,
                &mut vu_bar,
                di,
            )?;
        }
    }
    // R = Ū Uᵀ's columns on V_k: (Vᵀ Ū)(Uᵀ V_k), d × m.
    gpu.gemm(
        OP_T, OP_N, mi, mi, di, 1.0, &ub, di, &v_k, di, 0.0, &mut t0, mi,
    )?;
    gpu.gemm(
        OP_N, OP_N, di, mi, mi, 1.0, &vu_bar, di, &t0, mi, 0.0, &mut t2, di,
    )?;
    let mut psi = vec![0.0; nd * m];
    with_read(gpu, host, &part(&t2, 0, d * m), |r| {
        for l in 0..m {
            for n in 0..nd {
                psi[n + nd * l] = r[n + d * l];
            }
        }
    })?;
    sp.by_gaps(&mut psi);
    put(gpu, host, &mut t3, &psi)?;
    // (E_nn Ψ − Ψ E_kk − Θ R_kk) ⊘ Γ, R_kk = V_kᵀ R V_k.
    let e_kk = part(&e, nd + d * nd, d * m - nd);
    let r_kk = part(&t2, nd, d * m - nd);
    gpu.gemm(
        OP_N, OP_N, ndi, mi, ndi, 1.0, &e, di, &t3, ndi, 0.0, &mut dk, ndi,
    )?;
    gpu.gemm(
        OP_N, OP_N, ndi, mi, mi, -1.0, &t3, ndi, &e_kk, di, 1.0, &mut dk, ndi,
    )?;
    gpu.gemm(
        OP_N, OP_N, ndi, mi, mi, -1.0, &theta, ndi, &r_kk, di, 1.0, &mut dk, ndi,
    )?;
    let mut divided = vec![0.0; nd * m];
    with_read(gpu, host, &part(&dk, 0, nd * m), |x| {
        divided.copy_from_slice(x)
    })?;
    sp.by_gaps(&mut divided);
    put(gpu, host, &mut dk, &divided)?;
    // Ψ Θᵀ and −Θᵀ Ψ.
    gpu.gemm(
        OP_N, OP_T, ndi, ndi, mi, 1.0, &t3, ndi, &theta, ndi, 0.0, &mut dd, ndi,
    )?;
    gpu.gemm(
        OP_T, OP_N, mi, mi, ndi, -1.0, &theta, ndi, &t3, ndi, 0.0, &mut kk, mi,
    )?;
    for (k, (left, mid, right, (a, b))) in [
        (v_n, part(&dk, 0, nd * m), v_k, (ndi, mi)),
        (v_n, part(&dd, 0, nd * nd), v_n, (ndi, ndi)),
        (v_k, part(&kk, 0, m * m), v_k, (mi, mi)),
    ]
    .into_iter()
    .enumerate()
    {
        let beta = if k == 0 { 0.0 } else { 1.0 };
        gpu.gemm(
            OP_N, OP_N, di, b, a, 1.0, &left, di, &mid, a, 0.0, &mut t0, di,
        )?;
        gpu.gemm(
            OP_N, OP_T, di, di, b, 1.0, &t0, di, &right, di, beta, &mut rmd, di,
        )?;
    }
    put_with(gpu, host, &mut vu_bar, |x| {
        x.fill(0.0);
        for k in 0..d {
            x[k + d * k] = 1.0;
        }
    })?;
    on.zero(&mut rm)?;
    let inject = Held {
        lambda: vec![FAR; d],
        y_bar: vec![0.0; sh * count * d],
        ys_bar: Vec::new(),
        ..at_base(
            base,
            counts,
            (part(&vu_bar, 0, d2), vb),
            (part(&rm, 0, d2), part(&rmd, 0, d2)),
        )
    };
    let (mut no_bars, mut work) = split_at_mut(&mut work, 0);
    couplings_walk(
        gpu,
        class,
        counts,
        blocks,
        (inputs, 1.0),
        &[],
        (batch, 0.0),
        Some((&inject, Some(part(&base_matrices, 0, mats_len)))),
        bars,
        &mut no_bars,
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

/// The `d²` slots of the product's d² algebra on the device (the module's
/// "On the device"): the base walk's U, V, M and M_Δ, the held sets' M and
/// M_Δ, Ṡ′ and K̇′, the kept span's E, Θ, Θ′, U̇ and `Vᵀ K U`, and seven
/// tiles, which hold Ṡ and K̇, then the multipliers' and the
/// span bar's operands.
const ALGEBRA: usize = 20;

/// The doubles of the product's d² algebra at a class's `d`: [`ALGEBRA`]
/// slots of `d²` and the one a sum by gemm reads.
fn algebra_len(d: usize) -> usize {
    ALGEBRA * d * d + 1
}

/// The Euclidean norm.
fn norm(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// What the kept span's rotation keeps on the host along one direction
/// (the module's "The kept span's rotation"), `nd` of S's modes dropped
/// and `m` kept, every matrix column-major; its d² matrices are on the
/// device.
struct Span {
    nd: usize,
    /// `Γ_nl = σ_l − σ_n`, `nd × m`, 0 where the pair is within σ's
    /// round-off (it rotates nothing).
    gap: Vec<f64>,
    /// `Θ′ = Θ V_kᵀ U`, `nd × m`.
    theta_u: Vec<f64>,
    /// `Vᵀ b` of every row, `d` a row, the rows as `y`'s.
    leak: Vec<f64>,
    /// `Vᵀ b_{I←J}` of every bra's row, laid as the bras' `y`.
    leak_bras: Vec<f64>,
}

#[allow(
    clippy::disallowed_macros,
    reason = "the span's rows on the host, nd × m at most, as the multipliers"
)]
impl Span {
    /// The span's share of ẏ, `U̇ᵀ b = Θ′ᵀ V_nᵀ b` on every row, the ket's
    /// and each bra's, at `m` kept modes.
    fn onto_dots(&self, m: usize, dot: &mut Dots) {
        let nd = self.nd;
        let d = nd + m;
        for (leak, y) in [(&self.leak, &mut dot.y), (&self.leak_bras, &mut dot.ys)] {
            for (r, row) in leak.chunks(d).enumerate() {
                for k in 0..m {
                    y[r * m + k] += (0..nd)
                        .map(|n| self.theta_u[n + nd * k] * row[n])
                        .sum::<f64>();
                }
            }
        }
    }

    /// `x ⊘ Γ`, `nd × m`, 0 where the pair rotates nothing.
    fn by_gaps(&self, x: &mut [f64]) {
        for (v, g) in x.iter_mut().zip(&self.gap) {
            *v = if *g > 0.0 { *v / g } else { 0.0 };
        }
    }
}

/// The rungs' reads differentiated: y, Δ and each bra's `y_{I←J}`.
struct Dots {
    y: Vec<f64>,
    delta: Vec<f64>,
    ys: Vec<f64>,
}

/// The host fields of the multipliers' tangent's held set.
struct HostBars {
    y_bar: Vec<f64>,
    ys_bar: Vec<f64>,
    core_bar: Vec<f64>,
    virt_bar: Vec<f64>,
}

/// A held set at `base`'s λ and σ over the device's `u`, `v`, `m` and
/// `m_delta`, its orbital-energy bars zero and its `ȳ` empty, for its
/// caller to fill.
#[allow(
    clippy::disallowed_macros,
    reason = "the orbital-energy bars on the host, n_core and n_virt long"
)]
fn at_base<'a, B>(
    base: &Held<B>,
    counts: &Counts,
    (u, v): (Part<'a, f64>, Part<'a, f64>),
    (m, m_delta): (Part<'a, f64>, Part<'a, f64>),
) -> Held<Part<'a, f64>> {
    Held {
        u,
        lambda: base.lambda.clone(),
        v,
        sigma: base.sigma.clone(),
        y: Vec::new(),
        delta: Vec::new(),
        y_bar: Vec::new(),
        m,
        m_delta,
        core_bar: vec![0.0; counts.core],
        virt_bar: vec![0.0; counts.virt],
        ys: Vec::new(),
        ys_bar: Vec::new(),
    }
}

/// `c x`.
fn scaled(c: f64, x: &[f64]) -> Vec<f64> {
    x.iter().map(|v| c * v).collect()
}

/// `to = c x`, `x` `m × m`, into the head of `to`.
#[track_caller]
fn scale(
    gpu: &GpuResources,
    (c, x, m): (f64, &impl DeviceSlice<f64>, i32),
    to: &mut impl DeviceSliceMut<f64>,
) -> Status {
    gpu.geam(OP_N, OP_N, m, m, c, x, m, 0.0, x, m, to, m)
}

/// `y += c x`, `n` long, as the gemm `c x · 1 + y` over `one`, which holds
/// 1.
#[track_caller]
fn add(
    gpu: &GpuResources,
    (c, x, n): (f64, &impl DeviceSlice<f64>, i32),
    one: &impl DeviceSlice<f64>,
    y: &mut impl DeviceSliceMut<f64>,
) -> Status {
    gpu.gemm(OP_N, OP_N, n, 1, 1, c, x, n, one, 1, 1.0, y, n)
}

/// `from` up into the head of `dst` through the host end, its length at a
/// time.
#[track_caller]
fn put<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    host: &mut Option<H>,
    dst: &mut impl DeviceSliceMut<f64>,
    from: &[f64],
) -> Status {
    let mut at = 0;
    while at < from.len() {
        let mut end = crate::home(host, "nevpt2 PC Hessian-vector product's");
        let len = end.len().min(from.len() - at);
        end[..len].copy_from_slice(&from[at..at + len]);
        let mut to = part_mut(dst, at, len);
        *host = Some(turn_read!(gpu.stream().upload(&mut to, end)?)?);
        at += len;
    }
    Ok(())
}

/// `dst` filled on the host end by `fill`, then up.
#[track_caller]
fn put_with<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    host: &mut Option<H>,
    dst: &mut impl DeviceSliceMut<f64>,
    fill: impl FnOnce(&mut [f64]),
) -> Status {
    let mut end = crate::home(host, "nevpt2 PC Hessian-vector product's");
    fill(&mut end[..dst.len()]);
    *host = Some(turn_read!(gpu.stream().upload(dst, end)?)?);
    Ok(())
}

/// `f` of `src` read back through the host end.
#[track_caller]
fn with_read<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, R>(
    gpu: &GpuResources,
    host: &mut Option<H>,
    src: &impl DeviceSlice<f64>,
    f: impl FnOnce(&[f64]) -> R,
) -> Result<R> {
    let end = crate::home(host, "nevpt2 PC Hessian-vector product's");
    let end = turn_read!(gpu.stream().download(end, src)?)?;
    let out = f(&end[..src.len()]);
    *host = Some(end);
    Ok(out)
}

/// What a tuple's energy pairs its row with (the module's "The two
/// terms"): nothing, at its scale `c`; its partner's row (Sijr's); or its
/// exchange row (Srsi's).
#[derive(Clone, Copy, Debug, PartialEq)]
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

/// The pairing of tuple `t` of `class` (any but Sijrs), as
/// [`each_tuple`] gives it.
fn pair_of(class: Class, c: &Counts, t: usize) -> Pair {
    let nc = c.core;
    match class {
        Class::Sijr => {
            let (i, j, r) = (t % nc, (t / nc) % nc, t / (nc * nc));
            Pair::Row((r * nc + i) * nc + j)
        }
        Class::Srsi => Pair::Exchange,
        Class::Srs | Class::Sij => Pair::Single(0.5),
        Class::Sir | Class::Sr | Class::Si | Class::Sijrs => Pair::Single(1.0),
    }
}

/// The multipliers' tangent (the module's "The two terms" and "PC-QD") at
/// the base walk's reads `base` along the rungs' `dot` and the device's
/// `Ṡ′` and `K̇′` (`m × m`), at the ket's weight and each bra's: Ṁ and
/// Ṁ_Δ into the heads of `out`, `m × m`, as gemms over `tiles`, seven
/// tiles of `tile ≥ m` doubles, a run of tuples at a time; the rest, what
/// the one fixed walk that takes it onto the bars holds on the host.
#[allow(
    clippy::disallowed_macros,
    reason = "the multipliers and their tangent, a double a tuple and mode, as the reverse's own"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the base walk's reads, the rungs', the device's matrices and the tiles"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the solve's tangent, then M's and R's"
)]
#[track_caller]
fn multipliers_tangent<B, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    (class, c): (Class, &Counts),
    base: &Held<B>,
    dot: &Dots,
    (s_dot, k_dot): (&Part<'_, f64>, &Part<'_, f64>),
    (weight, bras): (f64, &[f64]),
    (m_out, m_delta_out): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (tiles, tile): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
) -> Result<HostBars> {
    let m = base.lambda.len();
    let count = base.delta.len();
    let rows = count * m;
    let sh = base.y.len() / rows;
    let nbra = bras.len();
    let mi = dispatch(class, m)?;
    // A run of tuples, `run · m` doubles a tile.
    let run = (tile / m).max(1);

    // g = y / (λ + Δ) of a row of `y` (the ket's, Srsi's exchange rows
    // after its own, or the bras' one after another), read where it is
    // used and never held (#4313).
    let g = |y: &[f64], at: usize| y[at] / (base.lambda[at % m] + base.delta[(at % rows) / m]);

    // ġ of every row, then of each bra's, through the ket's one
    // factorization: Ȧ g = K̇′ g + Δ Ṡ′ g + Δ̇ g, K̇′ G and Ṡ′ G a run of
    // tuples at a time on the device.
    let mut g_dot = vec![0.0; sh * rows];
    let mut gb_dot = vec![0.0; nbra * rows];
    let sets = (0..sh)
        .map(|s| (&base.y, &dot.y, s))
        .chain((0..nbra).map(|r| (&base.ys, &dot.ys, sh + r)));
    for (y, y_dot, set) in sets {
        let (g_dot, r0) = if set < sh {
            (&mut g_dot, set * rows)
        } else {
            (&mut gb_dot, (set - sh) * rows)
        };
        let (mut gt, mut rest) = split_at_mut(&mut *tiles, tile);
        let (mut p, mut rest) = split_at_mut(&mut rest, tile);
        let (mut q, _) = split_at_mut(&mut rest, tile);
        for t0 in (0..count).step_by(run) {
            let t1 = (t0 + run).min(count);
            let len = (t1 - t0) * m;
            let n = dispatch(class, t1 - t0)?;
            put_with(gpu, host, &mut part_mut(&mut gt, 0, len), |x| {
                for (i, v) in x.iter_mut().enumerate() {
                    *v = g(y, r0 + t0 * m + i);
                }
            })?;
            gpu.gemm(
                OP_N, OP_N, mi, n, mi, 1.0, k_dot, mi, &gt, mi, 0.0, &mut p, mi,
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, n, mi, 1.0, s_dot, mi, &gt, mi, 0.0, &mut q, mi,
            )?;
            // K̇′ g into ġ, then the rest of Ȧ g and the division.
            let rows_at = r0 + t0 * m..r0 + t1 * m;
            with_read(gpu, host, &part(&p, 0, len), |x| {
                g_dot[rows_at.clone()].copy_from_slice(x);
            })?;
            with_read(gpu, host, &part(&q, 0, len), |x| {
                for t in t0..t1 {
                    let (delta, delta_dot) = (base.delta[t], dot.delta[t]);
                    for k in 0..m {
                        let (at, here) = (r0 + t * m + k, (t - t0) * m + k);
                        let a_g = g_dot[at] + delta * x[here] + delta_dot * g(y, at);
                        g_dot[at] = (y_dot[at] - a_g) / (base.lambda[k] + delta);
                    }
                }
            })?;
        }
    }

    // A tuple's w, ẇ and the tangent of the ket's ȳ on its own row at
    // mode k, by its pairing; and its a and ȧ, over the ket's and every
    // bra's multipliers.
    let w_of = |t: usize, pair: Pair, k: usize| -> (f64, f64, f64) {
        let at = t * m + k;
        let (g_t, g_t_dot) = (g(&base.y, at), g_dot[at]);
        match pair {
            Pair::Single(s) => (s * g_t, s * g_t_dot, -2.0 * s * g_t_dot),
            Pair::Row(p) => {
                let (gp, gp_dot) = (g(&base.y, p * m + k), g_dot[p * m + k]);
                (
                    2.0 * g_t - gp,
                    2.0 * g_t_dot - gp_dot,
                    -(4.0 * g_t_dot - 2.0 * gp_dot),
                )
            }
            Pair::Exchange => {
                let (gx, gx_dot) = (g(&base.y, rows + at), g_dot[rows + at]);
                (
                    2.0 * g_t - gx,
                    2.0 * g_t_dot - gx_dot,
                    -(4.0 * g_t_dot - gx_dot),
                )
            }
        }
    };
    let a_of = |at: usize| -> (f64, f64) {
        let mut ak = weight * g(&base.y, at);
        let mut ak_dot = weight * g_dot[at];
        for (r, &wb) in bras.iter().enumerate() {
            ak += wb * g(&base.ys, r * rows + at);
            ak_dot += wb * gb_dot[r * rows + at];
        }
        (ak, ak_dot)
    };

    // Each tuple's ȳ and R's terms but aᵀ Ṡ′ w on the host; then W, Ẇ,
    // A, Ȧ, A Δ̇ + Ȧ Δ and A Δ a run of tuples at a time through the host
    // end, Ṁ = Ȧ Wᵀ + A Ẇᵀ, Ṁ_Δ = (A Δ̇ + Ȧ Δ) Wᵀ + A Δ Ẇᵀ and Ṡ′ W on the
    // device.
    let mut out = HostBars {
        y_bar: vec![0.0; sh * rows],
        ys_bar: vec![0.0; nbra * rows],
        core_bar: vec![0.0; c.core],
        virt_bar: vec![0.0; c.virt],
    };
    let mut r_dot = vec![0.0; count];
    each_tuple(class, c, |t, pair, _, _| {
        let at = t * m;
        for k in 0..m {
            let (wk, wk_dot, bar_dot) = w_of(t, pair, k);
            if let Pair::Exchange = pair {
                out.y_bar[rows + at + k] += weight * g_dot[at + k];
            }
            out.y_bar[at + k] += weight * bar_dot;
            // Each bra's coupling −Σ y_I w: its ȳ on y_I, its share of
            // the ket's ȳ, and of a.
            for (r, &wb) in bras.iter().enumerate() {
                let gbk_dot = gb_dot[r * rows + at + k];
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
            let (ak, ak_dot) = a_of(at + k);
            r_dot[t] += ak_dot * wk + ak * wk_dot;
        }
    });
    let on = gpu.stream();
    on.zero(m_out)?;
    on.zero(m_delta_out)?;
    let (mut w, mut rest) = split_at_mut(&mut *tiles, tile);
    let (mut w_dot, mut rest) = split_at_mut(&mut rest, tile);
    let (mut a, mut rest) = split_at_mut(&mut rest, tile);
    let (mut a_dot, mut rest) = split_at_mut(&mut rest, tile);
    let (mut a1, mut rest) = split_at_mut(&mut rest, tile);
    let (mut a2, mut rest) = split_at_mut(&mut rest, tile);
    let (mut z, _) = split_at_mut(&mut rest, tile);
    for t0 in (0..count).step_by(run) {
        let t1 = (t0 + run).min(count);
        let len = (t1 - t0) * m;
        let n = dispatch(class, t1 - t0)?;
        for (f, to) in [&mut w, &mut w_dot, &mut a, &mut a_dot, &mut a1, &mut a2]
            .into_iter()
            .enumerate()
        {
            put_with(gpu, host, &mut part_mut(to, 0, len), |x| {
                for t in t0..t1 {
                    let pair = pair_of(class, c, t);
                    let (delta, delta_dot) = (base.delta[t], dot.delta[t]);
                    for k in 0..m {
                        let here = (t - t0) * m + k;
                        x[here] = if f < 2 {
                            let (wk, wk_dot, _) = w_of(t, pair, k);
                            if f == 0 { wk } else { wk_dot }
                        } else {
                            let (ak, ak_dot) = a_of(t * m + k);
                            match f {
                                2 => ak,
                                3 => ak_dot,
                                4 => delta_dot * ak + delta * ak_dot,
                                _ => delta * ak,
                            }
                        };
                    }
                }
            })?;
        }
        gpu.gemm(
            OP_N, OP_T, mi, mi, n, 1.0, &a_dot, mi, &w, mi, 1.0, m_out, mi,
        )?;
        gpu.gemm(
            OP_N, OP_T, mi, mi, n, 1.0, &a, mi, &w_dot, mi, 1.0, m_out, mi,
        )?;
        gpu.gemm(
            OP_N,
            OP_T,
            mi,
            mi,
            n,
            1.0,
            &a1,
            mi,
            &w,
            mi,
            1.0,
            m_delta_out,
            mi,
        )?;
        gpu.gemm(
            OP_N,
            OP_T,
            mi,
            mi,
            n,
            1.0,
            &a2,
            mi,
            &w_dot,
            mi,
            1.0,
            m_delta_out,
            mi,
        )?;
        // aᵀ Ṡ′ w, each tuple's.
        gpu.gemm(
            OP_N, OP_N, mi, n, mi, 1.0, s_dot, mi, &w, mi, 0.0, &mut z, mi,
        )?;
        with_read(gpu, host, &part(&z, 0, len), |x| {
            for t in t0..t1 {
                r_dot[t] += (0..m)
                    .map(|k| a_of(t * m + k).0 * x[(t - t0) * m + k])
                    .sum::<f64>();
            }
        })?;
    }
    each_tuple(class, c, |t, _, virt, core| {
        for &v in virt {
            out.virt_bar[v] += r_dot[t];
        }
        for &i in core {
            out.core_bar[i] -= r_dot[t];
        }
    });
    Ok(out)
}

#[cfg(test)]
mod tests;
