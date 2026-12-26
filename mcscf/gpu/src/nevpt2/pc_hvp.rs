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
//! reference; `s` is chosen for rounding alone, the power of two nearest an
//! eighth of the smallest ‖x‖ / ‖ẋ‖ over the groups ẋ moves (B; `h1e`,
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
//! it by 1 / kept: the six rungs at an eighth of the ratio carry about
//! Σ |w_k| / k · 8 ≈ 15 times a build's rounding over the tangent's
//! scale, the polarization about one. At a class kept near 1e-8 rungs at a 64th,
//! 117 times, left the product asymmetric by 1e-11 of its largest term,
//! `h2co_skew_ccpvdz_sa3_weighted`'s state 1 Hessian by 6e-9 of its
//! largest element against the page's 1e-9; the polarization's by 6e-11.
//! Then `Ṡ′ = Uᵀ Ṡ U` and `K̇′`.
//!
//! Seven fixed walks a direction, and two builds of S, K and S₁ (and the
//! kept span's rotation's four, below).
//!
//! # On the device
//!
//! Every `d²`- or `m²`-sized matrix of the product is on the device, in
//! [`couplings_hvp_scratch`]'s scratch, `ALGEBRA` (21) slots of `d²` (2 MiB
//! each at n_act = 8, past the allocation record a step's body is held
//! to, `docs/memory.md`, "The budget"), and its products are the guard's
//! gemms: the base walk's U, V, M and M_Δ, put up once; Ṡ and K̇, summed
//! from the polarization's two S and K as `c S · 1 + Ṡ`; Ṡ′ and K̇′; the
//! kept span's E, Θ, Θ′, U̇ and `Vᵀ K U`, and its `Ẏ`; the multipliers'
//! tangent's Ṁ = Ȧ Wᵀ + A Ẇᵀ and Ṁ_Δ = (A Δ̇ + Ȧ Δ) Wᵀ + A Δ Ẇᵀ, `Ȧ g =
//! K̇′ G + Δ Ṡ′ G + Δ̇ g` and `aᵀ Ṡ′ w`, each over a run of tuples a tile
//! holds. Every fixed walk's held set has its four d²-sized fields there,
//! [`Part`]s ([`super::pc_adjoint::HeldField`]): a rung's `c M` and `c M_Δ`
//! are scaled on the device, not cloned on the host. The host keeps the
//! rows (below) and the elementwise steps no gemm is, the division by
//! λ + Δ and by the gaps Γ (`nd × m`, a quarter of `d²` at most). The
//! multipliers g = y / (λ + Δ) are not held but read where they are used,
//! and each tuple's a and w, with their tangents, go up a run of tuples at
//! a time through the host end, never a row long on the heap. The
//! arithmetic is the host's up to each gemm's order of summation.
//!
//! # What it holds
//!
//! A fixed walk takes its `ȳ` and hands over what it read a batch of
//! tuples at a time, through the walk's own host end (its batch loop's
//! hooks, [`super::pc_adjoint`]'s "The fixed walk"): a rung's and U's
//! walks' `ȳ` is the base walk's scaled, read by batch slice, the probe's
//! and the inject's zero, the tangent walk's formed from ġ a batch at a
//! time; the probe's leak `Vᵀ b` goes onto ẏ and onto Ū's rows on the
//! device as it is read. What one walk leaves for the next, ẏ of the
//! ket's rows and each bra's and Δ̇ from the six rungs and the probe, then
//! ġ in ẏ's place, is row-long by nature, six walks at different inputs
//! each passing over every batch, so it is declared: a slab of the heap
//! kind lent by the pool the base walk's report is held on
//! ([`HeldField::lend`]), `(shares + bras) · tuples · m + tuples` doubles,
//! `rows_len`'s, which a step's plan sizes at `m = d` for the largest
//! class (`pc_hessian_product_pool`); a held set of another storage has
//! them on its own heap. The multipliers' tangent passes over the tuples
//! in batches each closed under its pairing (`pair_closed`: Sijr's
//! partner rows and Srsi's exchange rows in one), so a tuple's w and ẇ
//! read only its own batch's ġ. Nothing else row-long is formed between
//! the walks; the base walk's own rows, y, Δ, ȳ and each bra's, are the
//! caller's [`Held`]'s, read by batch slice, on the same pool's slabs
//! when the base walk reported onto one.
//!
//! [`uniform_class_hvp`] lends from its caller's [`HeldPool`] what it
//! forms on the host: every root's ẏ and ȳ̇, a slab each, and each fixed
//! walk's held set, U, V, M and M_Δ a slab each (the inject's U the
//! identity), with the leak's `Vᵀ Ū` and U̇ read back beside them, so its
//! uniform walks take [`Pooled`] held sets; at its most two rows slabs
//! and five of the stack's `(n d)²` are lent at once, which
//! [`pc_effective_hamiltonian_uniform_hvp_pool`](super::qd_hvp::pc_effective_hamiltonian_uniform_hvp_pool)
//! declares. The base walk's rows are the caller's.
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
//! one-root product misses by 4e-3 to 7e-2 wherever a real mode is dropped,
//! so [`Rotation::Out`] beside a bra is refused.
//!
//! # The uniform product
//!
//! [`uniform_class_hvp`] is the same product over the uniform space's one
//! stacked pencil ([`super::pc_adjoint`], "The uniform solve backwards"),
//! over [`uniform_hvp_scratch`]'s, in h′'s frame (`h′ = V e Vᵀ`, the
//! multipliers on C′ `C̄′ = Vᵀ W̄ V`, every root's rows `y′` mixed by V).
//! With U held, ket N's coupling solves
//! `A_N = K′ + (Δ − e_N) S′` (`K′ = Uᵀ A U`, A the stacked `K + S (h′ ⊗
//! 1)`), so each ket's multipliers `w_N = c A_N⁻¹ y_N` (`A_N⁻¹ (2 y_N −
//! y′_N)` of the pair forms) and `a_N = A_N⁻¹ Q_N`, `Q_N = Σ_P C̄′_PN
//! y_P`, take the tangent `v̇ = (ż − Ȧ_N v) / (λ + Δ − e_N)`,
//! `Ȧ_N = K̇′ + (Δ − e_N) Ṡ′ + (Δ̇ − ė_N) 1`, and the reverse's rules in
//! them: ȳ̇, `Ṁ = Σ (ȧ wᵀ + a ẇᵀ)`, `Ṁ_Δ = Σ ((Δ − e_N)(ȧ wᵀ + a ẇᵀ) +
//! (Δ̇ − ė_N) a wᵀ)`, the orbital energies' `Σ_N (ȧ·w + a·ẇ + aᵀ Ṡ′ w)`
//! and `H̄′_KN`'s `−Σ (ȧ_K·w_N + a_K·ẇ_N + a_Kᵀ Ṡ′ w_N)`, which one fixed
//! walk ([`uniform_class_walk`](super::pc_adjoint::uniform_class_walk))
//! at the base inputs takes. A mode whose numerators are at round-off is
//! skipped only on a pole, as the reverse skips it: elsewhere its bra's
//! numerators carry its a, and along a line its own leave round-off at
//! first order, which ȧ and ẇ carry (skipped, Srs and Sij missed their
//! second difference by up to all of it along h2e, and by 1e-3 of it
//! along the metric at a raised floor). The bars at fixed multipliers are
//! the six
//! rungs' fixed walks, which give ẏ of every root too; h enters them
//! linearly. Ṡ′ and K̇′ are the stack's five-point polarization at the
//! metric step: `S (h′ ⊗ 1)` puts A at degree three along a line that
//! moves h, which the central pair's would not differentiate exactly.
//!
//! **The frame's turn.** Along ḣ, with `G = Vᵀ ḣ′ V`, the frame moves by
//! `ė = diag G` and `V̇ = V Ω`, `Ω_KL = G_KL / (e_L − e_K)`, a pair of e
//! within round-off that ḣ turns between refused. A rung's frame `V_t =
//! V R` is its own h's, and at fixed multipliers the walk at `V R` is the
//! walk at V with ȳ turned by R and H̄′ by `R · Rᵀ` (every T mixes by V as
//! its rows do), so each rung holds its ȳ turned into its frame and turns
//! what it read back: the rungs are the walk at the base frame, exact by
//! degree as above, h′ moving A. The turn is then first order in Ω and
//! analytic: every root's rows take `ẏ′_K = Σ_L Ω_LK y′_L` before the
//! multipliers' tangent, which reads `Ċ̄′ = Ωᵀ C̄′ + C̄′ Ω` in Q̇_N and in
//! ȳ̇'s `−Σ_N C̄′_PN w_N`, and the tangent walk holds Ω ȳ and `Ω H̄′ + H̄′
//! Ωᵀ` beside ȳ̇ and H̄̇′, the turn's share of B, S₁ and the slabs' bars
//! through every T and of `h̄ = V H̄′ Vᵀ`. At h and ḣ diagonal V = 1 and
//! Ω = 0, and the product is the diagonal one's.
//!
//! The kept span's rotation ([`Rotation::In`]) is the one-root product's
//! four walks over the stacked `n d × n d` pencil, V and σ the stacked
//! metric's and Ṡ its polarization symmetrized: the probe at U = V reads
//! every root's leak `Vᵀ b`, whose `Θ′ᵀ V_nᵀ b` joins that root's ẏ;
//! K̇′ takes `X + Xᵀ`, `X = Θ′ᵀ V_nᵀ A U` over a build of the stack at
//! the base inputs, A symmetrized as the pencil read it; U's two walks
//! move every root's T with U; and the span bar's Daleckii–Krein
//! derivative reads `Vᵀ Ū = Vᵀ A U (M + Mᵀ) + Σ_rows (Vᵀ b) ȳᵀ` over
//! every root's rows, as the uniform reverse reads Ū. The leak's `n d × m`
//! sum is the host's, as it reads each batch's rows. Its eigen-derivative's
//! d³ products are the stack's `(n d)³`, n³ the one-root product's. At two
//! roots or more [`Rotation::Out`] with a mode dropped above the round-off
//! cut is refused, where leaving the rotation out misses, as PC-QD refuses
//! it beside a bra. The stack's null modes at the round-off cut, its
//! cross-root combinations among them, stay null along h2e, which moves
//! no metric, once a mode is skipped only on a pole: [`Rotation::Out`] is
//! the derivative along h2e at any number of roots.

use std::ops::{Deref, DerefMut, Range};

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, PartMut, part,
    part_mut, split_at_mut,
};
use fb_core_gpu::turn_read;

use super::integrals::{Counts, MoBlocks};
use super::pc::{Poles, dispatch, frame, n1, relative_cut, shares, sizes, stack, tuples};
use super::pc_adjoint::{
    Held, HeldField, HeldPool, Pooled, Report as Lender, Rows, adjoint_scratch, class_matrices,
    class_matrices_scratch, couplings_walk, matrices_len, pc_effective_hamiltonian_adjoint_scratch,
    transition_matrices_len, uniform_adjoint_scratch, uniform_walk,
};
use super::sc::{Batch, Class, EnergyInputs};
use super::sc_adjoint::EnergyBars;
use super::sc_hvp::{LINE, STEP_DIVISOR, line_step, metric_step, moved, shift, shifted_lens};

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
/// device", 21 `d²` and one) beside the larger of [`adjoint_scratch`]'s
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
pub(super) const ENTRY: usize = 10;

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
/// reads. A bra's shared fields (the integrals, the `h1e_v` and the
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
    if base.y.host().len() != sh * rows || base.delta.host().len() != count {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} Hessian-vector product: its base walk reports {} of y and {} Δ, \
             not {} and {count}: it was walked without its report",
            base.y.host().len(),
            base.delta.host().len(),
            sh * rows
        )));
    }
    if base.ys.host().len() != nbra * rows || base.ys_bar.host().len() != nbra * rows {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} Hessian-vector product: its base walk reports {} of the bras' y \
             and {} of their ȳ, not {nbra} bras' {rows}: it was walked without its bras",
            base.ys.host().len(),
            base.ys_bar.host().len()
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
    let (mut kvu, mut rest) = split_at_mut(&mut rest, d2);
    let (mut vu_bar, mut tiles) = split_at_mut(&mut rest, d2);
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
    // The rows the walks carry from one to the next (the module's "What
    // it holds"): ẏ of the ket's rows, then of each bra's, then Δ̇, on a
    // slab of the pool the base walk's report is held on, ġ taking ẏ's
    // place once the multipliers' tangent forms it.
    let need = rows_len(class, counts, nbra, m);
    let mut lent = base.u.lend(need)?;
    let mut unpooled;
    let slab: &mut [f64] = match lent.as_deref_mut() {
        Some(x) => x,
        None => {
            unpooled = vec![0.0; need];
            &mut unpooled
        }
    };
    slab.fill(0.0);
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
                let rung = at_base(
                    base,
                    counts,
                    (ub, vb),
                    (part(&rm, 0, m * m), part(&rmd, 0, m * m), part(&rm, 0, 0)),
                );
                let mut rows_of = Scaled {
                    c,
                    bars: (base.y_bar.host(), base.ys_bar.host()),
                    m,
                    count,
                    dots: Some(&mut *slab),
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
                couplings_walk(
                    gpu,
                    class,
                    counts,
                    &at_blocks,
                    (&at_inputs, weight),
                    &at_bras,
                    (batch, 0.0),
                    (Some((&rung, None)), Some(&mut rows_of)),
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
        // Ṡ and K̇ by their central polarization at the metric step (the
        // module's "Exact by degree"): S and K are of degree at most two
        // along the line, so one pair of builds at ± s_m is exact, and s_m
        // the power of two nearest the smallest ‖x‖ / ‖ẋ‖ over the groups
        // they read keeps the difference's rounding at the tangent's own
        // scale, where the line's six rungs at an eighth of it carry about
        // fifteen times that into Ṡ′ = Uᵀ Ṡ U, whose thin modes amplify it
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
        let (s_dot, mut rest) = split_at_mut(&mut tiles, d2);
        let (_, mut rest) = split_at_mut(&mut rest, d2);
        let (mut t1, mut rest) = split_at_mut(&mut rest, d2);
        let (mut t2, _) = split_at_mut(&mut rest, d2);
        let (sp, theta_host) = span_turn(
            gpu,
            class,
            host,
            (&s_dot, vb, ub),
            &base.sigma,
            (&mut t1, &mut t2),
            (&mut e, &mut theta, &mut theta_u, &mut u_dot),
        )?;
        // Vᵀ K U over the base walk's K.
        let k_base = part(&base_matrices, d2, d2);
        gpu.gemm(
            OP_N, OP_N, di, mi, di, 1.0, &k_base, di, &ub, di, 0.0, &mut t1, di,
        )?;
        gpu.gemm(
            OP_T, OP_N, di, mi, di, 1.0, &vb, di, &t1, di, 0.0, &mut kvu, di,
        )?;
        // Ū's rows' first term, `Vᵀ K U (M + Mᵀ)`; the probe adds the
        // leak's, `Σ_rows (Vᵀ b) ȳᵀ`, a batch at a time.
        fb_recipes::symmetrize(gpu, m, (1.0, fb_recipes::Parity::Symmetric), &mb, &mut t1)?;
        gpu.gemm(
            OP_N,
            OP_N,
            di,
            mi,
            mi,
            1.0,
            &kvu,
            di,
            &t1,
            mi,
            0.0,
            &mut vu_bar,
            di,
        )?;
        on.zero(&mut rm)?;
        on.zero(&mut rmd)?;
        let probe = Held {
            lambda: vec![FAR; d],
            ..at_base(
                base,
                counts,
                (vb, vb),
                (part(&rm, 0, d2), part(&rmd, 0, d2), part(&rm, 0, 0)),
            )
        };
        let mut rows_of = Probe {
            class,
            dims: (d, m, count, nd),
            theta_u: &theta_host,
            dots: (&mut *slab, sh * rows),
            bars: (base.y_bar.host(), base.ys_bar.host()),
            vu_bar: &mut vu_bar,
            tile: &mut t2,
        };
        couplings_walk(
            gpu,
            class,
            counts,
            blocks,
            (inputs, weight),
            bras,
            (batch, 0.0),
            (
                Some((&probe, Some(part(&base_matrices, 0, base_len)))),
                Some(&mut rows_of),
            ),
            bars,
            pair_bars,
            (&mut *lambda, frozen),
            (None, false),
            (&mut *host, &mut *host_info),
            &mut work,
            info,
        )?;
        Some(sp)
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
    let (core_bar, virt_bar) = multipliers_tangent(
        gpu,
        (class, counts),
        base,
        &mut *slab,
        (&part(&s_prime, 0, m * m), &part(&k_prime, 0, m * m)),
        (weight, &weights),
        (&mut rm, &mut rmd),
        (&mut tiles, d2),
        host,
    )?;
    let tangent = Held {
        core_bar,
        virt_bar,
        ..at_base(
            base,
            counts,
            (ub, vb),
            (part(&rm, 0, m * m), part(&rmd, 0, m * m), part(&rm, 0, 0)),
        )
    };
    let mut rows_of = Tangent {
        of: Mults::of(base, &*slab, (weight, &weights)),
        class,
        counts,
    };
    couplings_walk(
        gpu,
        class,
        counts,
        blocks,
        (inputs, weight),
        bras,
        (batch, 0.0),
        (
            Some((&tangent, Some(part(&base_matrices, 0, base_len)))),
            Some(&mut rows_of),
        ),
        bars,
        pair_bars,
        (&mut *lambda, frozen),
        (None, false),
        (&mut *host, &mut *host_info),
        &mut work,
        info,
    )?;
    drop(tangent);
    // The rows are spent: the slab goes back to its pool.
    drop(lent);
    let Some(sp) = span else {
        return Ok(());
    };
    let nd = sp.nd;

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
            let at = at_base(
                base,
                counts,
                (part(&at_u, 0, d * m), vb),
                (part(&rm, 0, m * m), part(&rmd, 0, m * m), part(&rm, 0, 0)),
            );
            let mut rows_of = Scaled {
                c,
                bars: (base.y_bar.host(), base.ys_bar.host()),
                m,
                count,
                dots: None,
            };
            couplings_walk(
                gpu,
                class,
                counts,
                blocks,
                (inputs, weight),
                bras,
                (batch, 0.0),
                (
                    Some((&at, Some(part(&base_matrices, 0, base_len)))),
                    Some(&mut rows_of),
                ),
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
    {
        let (mut t0, mut rest) = split_at_mut(&mut tiles, d2);
        let (_, mut rest) = split_at_mut(&mut rest, d2);
        let (mut t2, mut rest) = split_at_mut(&mut rest, d2);
        let (mut t3, mut rest) = split_at_mut(&mut rest, d2);
        let (mut dk, mut rest) = split_at_mut(&mut rest, d2);
        let (mut dd, mut rest) = split_at_mut(&mut rest, d2);
        let (mut kk, _) = split_at_mut(&mut rest, d2);
        span_bar_dot(
            gpu,
            class,
            host,
            &sp,
            (vb, ub, part(&vu_bar, 0, d * m)),
            (part(&e, 0, d2), part(&theta, 0, nd * m)),
            [&mut t0, &mut t2, &mut t3, &mut dk, &mut dd, &mut kk],
            &mut rmd,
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
        ..at_base(
            base,
            counts,
            (part(&vu_bar, 0, d2), vb),
            (part(&rm, 0, d2), part(&rmd, 0, d2), part(&rm, 0, 0)),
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
        (
            Some((&inject, Some(part(&base_matrices, 0, mats_len)))),
            Some(&mut Scaled {
                c: 0.0,
                bars: (&[], &[]),
                m: d,
                count,
                dots: None,
            }),
        ),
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

/// The `(device, pinned)` doubles of scratch [`uniform_class_hvp`] takes
/// over `counts` and `roots` states at `batch`, `lwork` as
/// [`uniform_adjoint_scratch`]'s: every pair's shifted inputs (the first
/// pair's with the five B blocks, the others' without), the product's
/// algebra on the device (seventeen `(roots d)²` and one, d the largest
/// class's basis, nine of them the kept span's rotation's) and
/// [`uniform_adjoint_scratch`]'s, which the fixed walks, the builds of
/// the stack and the multipliers' tiles take in turn; pinned,
/// [`uniform_adjoint_scratch`]'s.
///
/// ```
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::pc_adjoint::uniform_adjoint_scratch;
/// use fb_mcscf::nevpt2::pc_hvp::uniform_hvp_scratch;
/// use fb_mcscf::nevpt2::sc::Batch;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (reverse, pinned) = uniform_adjoint_scratch(&counts, 2, Batch::Width(0), 64).unwrap();
/// let product = uniform_hvp_scratch(&counts, 2, Batch::Width(0), 64).unwrap();
/// assert!(product.0 > reverse && product.1 == pinned.max(8));
/// ```
///
/// # Errors
/// [`uniform_adjoint_scratch`]'s.
pub fn uniform_hvp_scratch(
    counts: &Counts,
    roots: usize,
    batch: Batch,
    lwork: usize,
) -> Result<(usize, usize)> {
    let (device, pinned) = uniform_adjoint_scratch(counts, roots, batch, lwork)?;
    let n = counts.act;
    let big = roots * n.pow(3).max(2 * n * n);
    Ok((
        shifted_pairs_len(counts, roots) + uniform_algebra_len(big) + device,
        pinned.max(8),
    ))
}

/// The doubles every pair's shifted inputs take: the first pair's whole
/// [`shift`] layout, the others' its first [`ENTRY`] fields.
fn shifted_pairs_len(counts: &Counts, roots: usize) -> usize {
    let lens = shifted_lens(counts);
    lens.iter().sum::<usize>()
        + (roots * roots).saturating_sub(1) * lens[..ENTRY].iter().sum::<usize>()
}

/// The uniform product's algebra at a stack of order `big`: U, Ṡ and Ȧ,
/// their symmetrized copy, Ṡ′ and K̇′, Ṁ and Ṁ_Δ, the kept span's V, E,
/// Θ, Θ′, U̇, `Vᵀ A U` and `Vᵀ Ū` and two tiles, `big²` each, and the one
/// a sum by gemm reads.
fn uniform_algebra_len(big: usize) -> usize {
    17 * big * big + 1
}

/// The doubles of a rows slab and of a square slab [`uniform_class_hvp`]
/// lends for `class` over `counts` at `roots` roots, at its most
/// `m = roots · d` kept modes (the module's "What it holds"): every root's
/// rows, ẏ's or ȳ̇'s, and the stack's `(roots d)²`, a held set's U, V, M
/// or M_Δ, the leak's or U̇'s.
pub(super) fn uniform_slab_lens(class: Class, counts: &Counts, roots: usize) -> (usize, usize) {
    let (d, extent) = sizes(class, counts);
    let big = roots * d;
    (
        roots * shares(class) * tuples(class, counts, extent) * big,
        big * big,
    )
}

/// The rows slabs and the square slabs [`uniform_class_hvp`] holds at
/// once at its most: ẏ and ȳ̇ across the multipliers' tangent, and U̇
/// beside U's tangent's held set.
pub(super) const UNIFORM_SLABS: (usize, usize) = (2, 5);

/// `len` zeros, the row or field `what`, lent from `pool`.
fn lend(pool: &HeldPool, what: &str, len: usize) -> Result<Pooled> {
    <&HeldPool as Lender>::lend(&pool, what, len)
}

/// A uniform held set on `pool`'s slabs over `counts` at `roots` roots:
/// U, V, and M and M_Δ each, of the lengths given, zero, ω `lambda`, σ
/// `sigma`, and every bar zero.
#[allow(
    clippy::disallowed_macros,
    reason = "the orbital energies' and H̄′'s zero bars, n_core, n_virt and n² doubles"
)]
fn lent(
    pool: &HeldPool,
    (u, v, m): (usize, usize, usize),
    (lambda, sigma): (Vec<f64>, Vec<f64>),
    counts: &Counts,
    roots: usize,
) -> Result<Held<Pooled>> {
    Ok(Held {
        u: lend(pool, "a held set's U", u)?,
        lambda,
        v: lend(pool, "a held set's V", v)?,
        sigma,
        m: lend(pool, "a held set's M", m)?,
        m_delta: lend(pool, "a held set's M_Δ", m)?,
        core_bar: vec![0.0; counts.core],
        virt_bar: vec![0.0; counts.virt],
        h_frame: vec![0.0; roots * roots],
        ..Held::empty()
    })
}

/// The tangent along `direction` (the blocks', every pair's and ḣ, each
/// pair's in `pairs`' order) at the weights `w_bar` of every bar
/// [`uniform_class_walk`](super::pc_adjoint::uniform_class_walk) gives at
/// `floor` over the n × n `pairs`, h and W̄ (the module's "The uniform
/// product"), added onto `bars`, Λ's onto `lambda` and h̄'s onto `h_bar`.
/// `base` is that walk's own walk at these inputs and `floor`, its
/// report on. A pair's shared fields (the integrals, the `h1e_v` and
/// the orbital energies) are its entry's own, each moved along its own
/// direction, so a caller gives every pair the same shared tangent.
/// The kept span's rotation is taken as `rotation` says. `scratch` and
/// `host` hold [`uniform_hvp_scratch`]'s doubles, `info` and `host_info`
/// one `i32` each, and `pool` the rows and held sets it lends (the
/// module's "What it holds"), every one back in it by the return.
///
/// # Errors
/// `Unsupported` for Sijrs (SC's, [`super::sc_hvp`]'s); `InvalidConfig`,
/// before anything is enqueued, naming the pair and its gap, for two of
/// h′'s eigenvalues within round-off of each other that ḣ turns the
/// frame between (the module's "The uniform product"), at two roots
/// or more [`Rotation::Out`] where the cut drops a mode above the energy's
/// round-off cut, a `base` without its report or walked at another floor,
/// or `scratch` or `host`
/// under [`uniform_hvp_scratch`]'s, or no free slab of `pool` to hold a
/// row or a held set's field; the fixed walks' errors.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(
    le!(1, pairs.len()) && eq!(pairs.len().isqrt().pow(2), pairs.len()),
    "pairs are n × n for some n ≥ 1"
)]
#[debug_requires(
    eq!(h.len(), pairs.len()) && eq!(w_bar.len(), pairs.len()) && eq!(direction.2.len(), pairs.len()),
    "h, W̄ and ḣ are n × n"
)]
#[debug_requires(
    eq!(bars.len(), pairs.len()) && eq!(h_bar.len(), pairs.len()) && eq!(direction.1.len(), pairs.len()),
    "a bar set and a direction a pair, and h̄ n × n"
)]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(
    pairs.iter().zip(direction.1).all(|(p, d)| {
        d.h1e.len() == p.h1e.len()
            && d.h2e.len() == p.h2e.len()
            && d.h1e_v_sr.len() == p.h1e_v_sr.len()
            && d.h1e_v_si.len() == p.h1e_v_si.len()
            && d.h1e_v_sir.len() == p.h1e_v_sir.len()
            && d.dm1.len() == p.dm1.len()
            && d.dm2.len() == p.dm2.len()
            && d.dm3.len() == p.dm3.len()
            && d.f3ca.len() == p.f3ca.len()
            && d.f3ac.len() == p.f3ac.len()
            && d.e_core.len() == p.e_core.len()
            && d.e_virt.len() == p.e_virt.len()
    }),
    "each of a pair's direction's fields is its input's length"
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
    reason = "uniform_class_walk's, the direction and the base walk"
)]
#[allow(
    clippy::type_complexity,
    reason = "the blocks', every pair's and h's directions, as the walk takes their points"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the refusals, the rungs, the polarization, the kept span's rotation, the multipliers' tangent and the walks, in order"
)]
#[allow(
    clippy::disallowed_macros,
    reason = "the rungs' ẏ, a batch's multipliers and their tangent, and the tangent's held set on the host"
)]
#[track_caller]
pub fn uniform_class_hvp<B, H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    pairs: &[&EnergyInputs<'_>],
    (h, w_bar): (&[f64], &[f64]),
    direction: (
        &MoBlocks<impl DeviceSlice<f64>>,
        &[&EnergyInputs<'_>],
        &[f64],
    ),
    (batch, floor, rotation): (Batch, f64, Rotation),
    (base, pool): (&Held<B>, &HeldPool),
    bars: &mut [EnergyBars<'_>],
    h_bar: &mut [f64],
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Status
where
    B: Deref<Target = [f64]>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (dot_blocks, dot_pairs, h_dot) = direction;
    let roots = pairs.len().isqrt();
    let what = format!("nevpt2 PC {class:?} uniform Hessian-vector product");
    if class == Class::Sijrs {
        return Err(Error::unsupported(format!(
            "{what}: Sijrs has no solve, and its product is SC's (sc_hvp)"
        )));
    }
    let turn = FrameTurn::new(&what, (h, h_dot, w_bar), roots)?;
    let (d, extent) = sizes(class, counts);
    let big = roots * d;
    let total = tuples(class, counts, extent);
    let sh = shares(class);
    let m = base.lambda.len();
    if total == 0 {
        return Ok(());
    }
    if m == 0 || m > big {
        return Err(Error::config(format!(
            "{what}: its base walk keeps {m} modes of {big}"
        )));
    }
    let rows_len = roots * sh * total * m;
    let fields = [
        ("U", base.u.len(), big * m),
        ("y", base.y.len(), rows_len),
        ("ȳ", base.y_bar.len(), rows_len),
        ("Δ", base.delta.len(), total),
        ("M", base.m.len(), m * m),
        ("M_Δ", base.m_delta.len(), m * m),
        ("H̄′", base.h_frame.len(), roots * roots),
        (
            "σ",
            base.sigma.len(),
            if m < big { big } else { base.sigma.len() },
        ),
    ];
    if let Some((field, got, want)) = fields.iter().find(|(_, got, want)| got != want) {
        return Err(Error::config(format!(
            "{what}: its base walk reports {got} doubles of {field}, not {want}: it was walked \
             without its report"
        )));
    }
    if m < big {
        let top = base.sigma[big - 1];
        let below = |cut: f64| base.sigma.iter().take_while(|&&e| e <= cut * top).count();
        let dropped = below(relative_cut(big, floor));
        if dropped != big - m {
            return Err(Error::config(format!(
                "{what}: its base walk keeps {m} of {big} modes, and the cut at the floor \
                 {floor:e} keeps {}: it was walked at another floor",
                big - dropped
            )));
        }
        let round_off = below(relative_cut(big, 0.0));
        if roots > 1 && dropped > round_off && rotation == Rotation::Out {
            return Err(Error::config(format!(
                "{what}: Rotation::Out where the floor {floor:e} drops {} modes above the \
                 round-off cut, where the product misses without the kept span's rotation \
                 (Rotation::In)",
                dropped - round_off
            )));
        }
    }
    let lens = shifted_lens(counts);
    let mut entry_lens = lens;
    entry_lens[ENTRY..].fill(0);
    let (ket_len, entry_len) = (lens.iter().sum::<usize>(), entry_lens.iter().sum::<usize>());
    let shifted_len = shifted_pairs_len(counts, roots);
    let alg_len = uniform_algebra_len(big);
    let host_len = host.as_ref().map_or(0, |x| x.len());
    if scratch.len() < shifted_len + alg_len || host_len < (big * big).max(8) {
        return Err(Error::config(format!(
            "{what}: its scratch is {} doubles and its host end {host_len}, under the {} and {} \
             it takes before the walks'",
            scratch.len(),
            shifted_len + alg_len,
            (big * big).max(8)
        )));
    }
    let alongs: Vec<[((&MoBlocks<_>, &EnergyInputs<'_>), f64); 1]> = dot_pairs
        .iter()
        .map(|&x| [((dot_blocks, x), 1.0)])
        .collect();
    let (mut held, mut rest) = split_at_mut(scratch, shifted_len);
    let (mut alg, mut work) = split_at_mut(&mut rest, alg_len);
    let mut step = None;
    let mut metric = None;
    for (&at, &dot) in pairs.iter().zip(dot_pairs) {
        let s = line_step(gpu, (blocks, at), (dot_blocks, dot), false, host, &mut work)?;
        let sm = metric_step(gpu, (blocks, at), (dot_blocks, dot), host, &mut work)?;
        let least = |a: Option<f64>, b: Option<f64>| match (a, b) {
            (Some(a), Some(b)) => Some(f64::min(a, b)),
            (a, b) => a.or(b),
        };
        step = least(step, s);
        metric = least(metric, sm);
    }
    // h at fixed multipliers enters the bars linearly and S h′ is affine
    // in h, so a direction along ḣ alone is exact at any step.
    let (s, s_m) = (step.unwrap_or(1.0 / STEP_DIVISOR), metric.unwrap_or(1.0));
    let (e, e_dot, cb, cb_dot) = (&turn.e, &turn.e_dot, &turn.cb, &turn.cb_dot);

    let (bigi, mi) = (dispatch(class, big)?, dispatch(class, m)?);
    let big2 = big * big;
    let (mut one, mut rest) = split_at_mut(&mut alg, 1);
    let (mut ub, mut rest) = split_at_mut(&mut rest, big2);
    let (mut s_dot, mut rest) = split_at_mut(&mut rest, big2);
    let (mut a_dot, mut rest) = split_at_mut(&mut rest, big2);
    let (mut sym, mut rest) = split_at_mut(&mut rest, big2);
    let (mut s_prime, mut rest) = split_at_mut(&mut rest, big2);
    let (mut k_prime, mut rest) = split_at_mut(&mut rest, big2);
    let (mut m_dot, mut rest) = split_at_mut(&mut rest, big2);
    let (mut m_delta_dot, mut rest) = split_at_mut(&mut rest, big2);
    let (mut vb, mut rest) = split_at_mut(&mut rest, big2);
    let (mut e_turn, mut rest) = split_at_mut(&mut rest, big2);
    let (mut theta, mut rest) = split_at_mut(&mut rest, big2);
    let (mut theta_u, mut rest) = split_at_mut(&mut rest, big2);
    let (mut u_dot, mut rest) = split_at_mut(&mut rest, big2);
    let (mut avu, mut rest) = split_at_mut(&mut rest, big2);
    let (mut vu_bar, mut rest) = split_at_mut(&mut rest, big2);
    let (mut t1, mut t2) = split_at_mut(&mut rest, big2);
    put(gpu, host, &mut one, &[1.0])?;
    put(gpu, host, &mut part_mut(&mut ub, 0, big * m), &base.u)?;
    let (one, ub) = (part(&one, 0, 1), part(&ub, 0, big * m));
    let on = gpu.stream();
    on.zero(&mut s_dot)?;
    on.zero(&mut a_dot)?;

    // The six rungs' fixed walks at their shares of the base multipliers,
    // each reading ẏ's share, then the stack's five-point polarization:
    // S h′ makes A of degree three along a line that moves h.
    let mut y_dot = lend(pool, "ẏ", rows_len)?;
    let none_held = |(u, v, mm): (usize, usize, usize), lambda: Vec<f64>, sigma: Vec<f64>| {
        lent(pool, (u, v, mm), (lambda, sigma), counts, roots)
    };
    // A held set at the base's U, V, ω and σ, its M and M_Δ the base's
    // scaled by `c`.
    let at_base = |c: f64| -> Result<Held<Pooled>> {
        let lens = (big * m, base.v.len(), m * m);
        let mut held = none_held(lens, base.lambda.clone(), base.sigma.clone())?;
        held.u.copy_from_slice(&base.u);
        held.v.copy_from_slice(&base.v);
        for (to, from) in [(&mut held.m, &base.m), (&mut held.m_delta, &base.m_delta)] {
            to.iter_mut().zip(from.iter()).for_each(|(t, x)| *t = c * x);
        }
        Ok(held)
    };
    let mut evaluations: Vec<(f64, Option<f64>)> = Vec::new();
    for (k, w) in LINE {
        for sign in [1.0, -1.0] {
            evaluations.push((sign * k * s, Some(sign * w / (2.0 * k * s))));
        }
    }
    for (t, c) in [(1.0, 8.0), (-1.0, -8.0), (2.0, -1.0), (-2.0, 1.0)] {
        evaluations.push((t * s_m, Some(c / (12.0 * s_m))));
    }
    for (at, &(t, c)) in evaluations.iter().enumerate() {
        let c = c.unwrap_or(0.0);
        let rung = at < 2 * LINE.len();
        let e_core = moved(pairs[0].e_core, &alongs[0], t, |x| x.e_core);
        let e_virt = moved(pairs[0].e_virt, &alongs[0], t, |x| x.e_virt);
        let h_t: Vec<f64> = h.iter().zip(h_dot).map(|(x, y)| x + t * y).collect();
        let (mut first, mut others) = split_at_mut(&mut held, ket_len);
        for (k, (&pair, along)) in pairs.iter().zip(&alongs).enumerate().skip(1) {
            let mut to = part_mut(&mut others, (k - 1) * entry_len, entry_len);
            shift(
                gpu,
                &entry_lens,
                (blocks, pair),
                along,
                t,
                &mut to,
                (&e_core, &e_virt),
            )?;
        }
        let (p0, at_blocks) = shift(
            gpu,
            &lens,
            (blocks, pairs[0]),
            &alongs[0],
            t,
            &mut first,
            (&e_core, &e_virt),
        )?;
        let others: &PartMut<'_, f64> = &others;
        let mut at_pairs = vec![p0];
        at_pairs.extend(pairs.iter().enumerate().skip(1).map(|(k, &pair)| {
            laid(
                (others, (k - 1) * entry_len),
                &entry_lens,
                pair,
                (&e_core, &e_virt),
            )
        }));
        let refs: Vec<&EnergyInputs<'_>> = at_pairs.iter().collect();
        if rung {
            let rung_held = at_base(c)?;
            // The rung's frame V_t is the base's turned by R = Vᵀ V_t: its
            // ȳ is the base's turned into it, and what it read is turned
            // back, so the walk is the one at the base's frame.
            let r_t = turn.to(&h_t);
            let mut rows_of = |ts: Range<usize>, y: &[f64], y_bar: &mut [f64]| {
                let rows = ts.len() * m;
                if rows == 0 {
                    return;
                }
                for share in 0..sh {
                    let run = |root: usize| (root * sh + share) * rows;
                    let from = |root: usize| ((root * sh + share) * total + ts.start) * m;
                    for j in 0..rows {
                        for k in 0..roots {
                            let bar: f64 = (0..roots)
                                .map(|l| r_t[l * roots + k] * base.y_bar[from(l) + j])
                                .sum();
                            let got: f64 =
                                (0..roots).map(|l| r_t[k * roots + l] * y[run(l) + j]).sum();
                            y_bar[run(k) + j] = c * bar;
                            y_dot[from(k) + j] += c * got;
                        }
                    }
                }
            };
            uniform_walk(
                gpu,
                class,
                counts,
                &at_blocks,
                &refs,
                (&h_t, w_bar),
                (batch, floor),
                (Some(&rung_held), Some(&mut rows_of)),
                false,
                &mut *bars,
                &mut *h_bar,
                (&mut *lambda, frozen),
                (&mut *host, &mut *host_info),
                &mut work,
                info,
            )?;
        } else {
            let n1 = n1(class, counts.act);
            let (hc, _, v) = frame(&h_t, roots);
            let (mut sb, mut rest) = split_at_mut(&mut work, big2);
            let (mut ab, mut rest) = split_at_mut(&mut rest, big2);
            let (mut bb, mut rest) = split_at_mut(&mut rest, big2);
            let (mut s1b, mut region) = split_at_mut(&mut rest, roots * big * n1);
            stack(
                gpu,
                class,
                counts,
                &refs,
                (&hc, &v),
                (&mut sb, &mut ab, &mut bb, &mut s1b),
                &mut region,
                (&mut *host, &mut *host_info),
            )?;
            // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
            let n = i32::try_from(big2).map_err(|_| {
                Error::config(format!(
                    "{what}: a stack of {big2} doubles passes a 32-bit count"
                ))
            })?;
            add(gpu, (c, &sb, n), &one, &mut s_dot)?;
            add(gpu, (c, &ab, n), &one, &mut a_dot)?;
        }
    }
    // The kept span's rotation, where it is taken (the module's "The kept
    // span's rotation", over the stack): Θ from Ṡ symmetrized, `Vᵀ A U`
    // over the base stack's A, and the rows' leak by one walk at U = V,
    // its share of every root's ẏ and its `Σ_rows (Vᵀ b) ȳᵀ` onto `Vᵀ Ū`.
    let span = if rotation == Rotation::In && m < big {
        let nd = big - m;
        put(gpu, host, &mut vb, &base.v)?;
        fb_recipes::symmetrize(
            gpu,
            big,
            (0.5, fb_recipes::Parity::Symmetric),
            &s_dot,
            &mut sym,
        )?;
        let (sp, theta_host) = span_turn(
            gpu,
            class,
            host,
            (&sym, part(&vb, 0, big2), ub),
            &base.sigma,
            (&mut t1, &mut t2),
            (&mut e_turn, &mut theta, &mut theta_u, &mut u_dot),
        )?;
        {
            let n1 = n1(class, counts.act);
            let (hc, _, v) = frame(h, roots);
            let (mut sb, mut rest) = split_at_mut(&mut work, big2);
            let (mut ab, mut rest) = split_at_mut(&mut rest, big2);
            let (mut bb, mut rest) = split_at_mut(&mut rest, big2);
            let (mut s1b, mut region) = split_at_mut(&mut rest, roots * big * n1);
            stack(
                gpu,
                class,
                counts,
                pairs,
                (&hc, &v),
                (&mut sb, &mut ab, &mut bb, &mut s1b),
                &mut region,
                (&mut *host, &mut *host_info),
            )?;
            // A U, A symmetrized as the pencil read it, then Vᵀ A U.
            gpu.gemm(
                OP_N, OP_N, bigi, mi, bigi, 0.5, &ab, bigi, &ub, bigi, 0.0, &mut t1, bigi,
            )?;
            gpu.gemm(
                OP_T, OP_N, bigi, mi, bigi, 0.5, &ab, bigi, &ub, bigi, 1.0, &mut t1, bigi,
            )?;
            gpu.gemm(
                OP_T, OP_N, bigi, mi, bigi, 1.0, &vb, bigi, &t1, bigi, 0.0, &mut avu, bigi,
            )?;
        }
        // Ū's rows' first term, `Vᵀ A U (M + Mᵀ)`.
        put(gpu, host, &mut t2, &base.m)?;
        fb_recipes::symmetrize(gpu, m, (1.0, fb_recipes::Parity::Symmetric), &t2, &mut t1)?;
        gpu.gemm(
            OP_N,
            OP_N,
            bigi,
            mi,
            mi,
            1.0,
            &avu,
            bigi,
            &t1,
            mi,
            0.0,
            &mut vu_bar,
            bigi,
        )?;
        // The probe at U = V reads every row's leak `Vᵀ b`, `big` a row.
        let mut leak = lend(pool, "the leak's Vᵀ Ū", big * m)?;
        let mut rows_of = |ts: Range<usize>, y: &[f64], y_bar: &mut [f64]| {
            y_bar.fill(0.0);
            if ts.is_empty() {
                return;
            }
            for (set, rows) in y.chunks(ts.len() * big).enumerate() {
                for (r, read) in rows.chunks(big).enumerate() {
                    let at = (set * total + ts.start + r) * m;
                    for k in 0..m {
                        y_dot[at + k] += (0..nd)
                            .map(|n| theta_host[n + nd * k] * read[n])
                            .sum::<f64>();
                        let bar = base.y_bar[at + k];
                        for (to, x) in leak[k * big..(k + 1) * big].iter_mut().zip(read) {
                            *to += x * bar;
                        }
                    }
                }
            }
        };
        let mut probe = none_held((big2, 0, big2), vec![FAR; big], Vec::new())?;
        probe.u.copy_from_slice(&base.v);
        uniform_walk(
            gpu,
            class,
            counts,
            blocks,
            pairs,
            (h, w_bar),
            (batch, floor),
            (Some(&probe), Some(&mut rows_of)),
            false,
            &mut *bars,
            &mut *h_bar,
            (&mut *lambda, frozen),
            (&mut *host, &mut *host_info),
            &mut work,
            info,
        )?;
        put(gpu, host, &mut t1, &leak)?;
        let n = dispatch(class, big * m)?;
        add(gpu, (1.0, &t1, n), &one, &mut vu_bar)?;
        Some(sp)
    } else {
        None
    };
    // Ṡ′ = Uᵀ Ṡ U and K̇′ = Uᵀ Ȧ U, each symmetrized as the pencil read it.
    for (dot, to) in [(&s_dot, &mut s_prime), (&a_dot, &mut k_prime)] {
        fb_recipes::symmetrize(
            gpu,
            big,
            (0.5, fb_recipes::Parity::Symmetric),
            dot,
            &mut sym,
        )?;
        let mut z = part_mut(&mut work, 0, big * m);
        gpu.gemm(
            OP_N, OP_N, bigi, mi, bigi, 1.0, &sym, bigi, &ub, bigi, 0.0, &mut z, bigi,
        )?;
        gpu.gemm(
            OP_T, OP_N, mi, mi, bigi, 1.0, &ub, bigi, &z, bigi, 0.0, to, mi,
        )?;
    }
    if let Some(sp) = &span {
        // X + Xᵀ, X = Θ′ᵀ V_nᵀ A U, onto K̇′ (Ṡ′ has none: V_nᵀ S U = 0).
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
            &avu,
            bigi,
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
            &avu,
            bigi,
            &theta_u,
            ndi,
            1.0,
            &mut k_prime,
            mi,
        )?;
    }

    // The frame's turn V̇ = V Ω moves every root's rows, `ẏ′_K += Σ_L
    // Ω_LK y′_L`.
    turn.turn_rows(1.0, &base.y, &mut y_dot, sh * total * m);

    // The multipliers' tangent through the stack's own factorization, a
    // pair-closed batch of tuples at a time: every ket's a and w, their
    // Ȧ products on the device, then ȧ, ẇ and every root's ȳ̇, Ṁ, Ṁ_Δ,
    // the orbital energies' bars and H̄′'s.
    let pole = Poles::uniform(big);
    let width = (work.len() / (10 * roots * m))
        .min(host_len / (2 * roots * m))
        .max(1);
    let dots = (dot_pairs[0].e_core, dot_pairs[0].e_virt);
    let mut y_bar_dot = lend(pool, "ȳ̇", rows_len)?;
    let mut core_dot = vec![0.0; counts.core];
    let mut virt_dot = vec![0.0; counts.virt];
    let mut h_frame_dot = vec![0.0; roots * roots];
    on.zero(&mut m_dot)?;
    on.zero(&mut m_delta_dot)?;
    let (s_prime, k_prime) = (part(&s_prime, 0, m * m), part(&k_prime, 0, m * m));
    let row = |root: usize, share: usize, t: usize| ((root * sh + share) * total + t) * m;
    for ts in pair_closed(class, counts, width) {
        let cnt = ts.len();
        let r_len = roots * cnt * m;
        if 10 * r_len > work.len() || 2 * r_len > host_len {
            return Err(Error::config(format!(
                "{what}: a pair-closed batch of {cnt} tuples passes its scratch"
            )));
        }
        let at = |ket: usize, t: usize| (ket * cnt + t - ts.start) * m;
        let mut x = vec![0.0; 2 * r_len];
        let mut live = vec![false; r_len];
        let partner_of = |pair: Pair, ket: usize, t: usize, k: usize, of: &[f64]| match pair {
            Pair::Single(_) => None,
            Pair::Row(p) => Some(of[row(ket, 0, p) + k]),
            Pair::Exchange => Some(of[row(ket, 1, t) + k]),
        };
        each_tuple(class, counts, ts.clone(), |t, pair, virt, core| {
            let delta = base.delta[t];
            for ket in 0..roots {
                let own = &base.y[row(ket, 0, t)..row(ket, 0, t) + m];
                let scale = (0..m)
                    .flat_map(|k| [Some(own[k]), partner_of(pair, ket, t, k, &base.y)])
                    .flatten()
                    .fold(0.0_f64, |a, y| a.max(y.abs()));
                for k in 0..m {
                    let partner = partner_of(pair, ket, t, k, &base.y);
                    let den = base.lambda[k] - e[ket] + delta;
                    // The reverse's rule: a mode whose numerators are at
                    // round-off is skipped only on a pole.
                    let size = base.lambda[k].abs() + e[ket].abs() + delta.abs();
                    if !pole.live(own[k], partner, scale) && !pole.live(den, None, size) {
                        continue;
                    }
                    let q: f64 = (0..roots)
                        .map(|bra| cb[bra * roots + ket] * base.y[row(bra, 0, t) + k])
                        .sum();
                    let w = match pair {
                        Pair::Single(c) => c * own[k],
                        _ => 2.0 * own[k] - partner.unwrap_or(0.0),
                    } / den;
                    live[at(ket, t) + k] = true;
                    x[at(ket, t) + k] = q / den;
                    x[r_len + at(ket, t) + k] = w;
                }
            }
            let _ = (virt, core);
        });
        let (mut xd, mut rest) = split_at_mut(&mut work, 2 * r_len);
        let (mut kx, mut rest) = split_at_mut(&mut rest, 2 * r_len);
        let (mut sx, mut rest) = split_at_mut(&mut rest, 2 * r_len);
        let (mut dots_d, _) = split_at_mut(&mut rest, 4 * r_len);
        put(gpu, host, &mut xd, &x)?;
        let ni = dispatch(class, 2 * roots * cnt)?;
        gpu.gemm(
            OP_N, OP_N, mi, ni, mi, 1.0, &k_prime, mi, &xd, mi, 0.0, &mut kx, mi,
        )?;
        gpu.gemm(
            OP_N, OP_N, mi, ni, mi, 1.0, &s_prime, mi, &xd, mi, 0.0, &mut sx, mi,
        )?;
        let kxh = with_read(gpu, host, &kx, <[f64]>::to_vec)?;
        let sxh = with_read(gpu, host, &sx, <[f64]>::to_vec)?;
        // ȧ, ẇ, (Δ − e_N) a and (Δ − e_N) ȧ + (Δ̇ − ė_N) a, every ket's.
        let mut rows = vec![0.0; 4 * r_len];
        each_tuple(class, counts, ts.clone(), |t, pair, virt, core| {
            let delta = base.delta[t];
            let delta_dot = virt.iter().map(|&i| dots.1[i]).sum::<f64>()
                - core.iter().map(|&i| dots.0[i]).sum::<f64>();
            let mut on_delta = 0.0;
            for k in 0..m {
                for ket in 0..roots {
                    let o = at(ket, t) + k;
                    if !live[o] {
                        continue;
                    }
                    let den = base.lambda[k] - e[ket] + delta;
                    let shift = delta_dot - e_dot[ket];
                    let (a, w) = (x[o], x[r_len + o]);
                    let a_a = kxh[o] + (delta - e[ket]) * sxh[o] + shift * a;
                    let a_w = kxh[r_len + o] + (delta - e[ket]) * sxh[r_len + o] + shift * w;
                    let q_dot: f64 = (0..roots)
                        .map(|bra| {
                            let at = row(bra, 0, t) + k;
                            cb[bra * roots + ket] * y_dot[at]
                                + cb_dot[bra * roots + ket] * base.y[at]
                        })
                        .sum();
                    let own_dot = y_dot[row(ket, 0, t) + k];
                    let z_dot = match pair {
                        Pair::Single(c) => c * own_dot,
                        _ => 2.0 * own_dot - partner_of(pair, ket, t, k, &y_dot).unwrap_or(0.0),
                    };
                    let a_dot = (q_dot - a_a) / den;
                    let w_dot = (z_dot - a_w) / den;
                    rows[o] = a_dot;
                    rows[r_len + o] = w_dot;
                    rows[2 * r_len + o] = (delta - e[ket]) * a;
                    rows[3 * r_len + o] = (delta - e[ket]) * a_dot + shift * a;
                    for bra in 0..roots {
                        let (c, c_dot) = (cb[bra * roots + ket], cb_dot[bra * roots + ket]);
                        y_bar_dot[row(bra, 0, t) + k] -= c * w_dot + c_dot * w;
                    }
                    let own_at = row(ket, 0, t) + k;
                    match pair {
                        Pair::Single(c) => y_bar_dot[own_at] -= c * a_dot,
                        Pair::Row(p) => {
                            y_bar_dot[own_at] -= 2.0 * a_dot;
                            y_bar_dot[row(ket, 0, p) + k] += a_dot;
                        }
                        Pair::Exchange => {
                            y_bar_dot[own_at] -= 2.0 * a_dot;
                            y_bar_dot[row(ket, 1, t) + k] += a_dot;
                        }
                    }
                    on_delta += a_dot * w + a * w_dot + a * sxh[r_len + o];
                }
                // H̄′_KN −= ȧ_K w_N + a_K ẇ_N + a_K (Ṡ′ w_N), mode k's.
                for kk in 0..roots {
                    for kn in 0..roots {
                        let (ok, on_) = (at(kk, t) + k, at(kn, t) + k);
                        h_frame_dot[kk * roots + kn] -= rows[ok] * x[r_len + on_]
                            + x[ok] * rows[r_len + on_]
                            + x[ok] * sxh[r_len + on_];
                    }
                }
            }
            for &i in virt {
                virt_dot[i] += on_delta;
            }
            for &i in core {
                core_dot[i] -= on_delta;
            }
        });
        put(gpu, host, &mut dots_d, &rows)?;
        let ci = dispatch(class, roots * cnt)?;
        let (a_rows, w_rows) = (part(&xd, 0, r_len), part(&xd, r_len, r_len));
        let (ad_rows, wd_rows) = (part(&dots_d, 0, r_len), part(&dots_d, r_len, r_len));
        let (dd_rows, ddd_rows) = (
            part(&dots_d, 2 * r_len, r_len),
            part(&dots_d, 3 * r_len, r_len),
        );
        // Ṁ += Ȧ Wᵀ + A Ẇᵀ and Ṁ_Δ += ((Δ − e) Ȧ + (Δ̇ − ė) A) Wᵀ + (Δ − e) A Ẇᵀ.
        for (of, by, delta) in [
            (&ad_rows, &w_rows, false),
            (&a_rows, &wd_rows, false),
            (&ddd_rows, &w_rows, true),
            (&dd_rows, &wd_rows, true),
        ] {
            let to = if delta { &mut m_delta_dot } else { &mut m_dot };
            gpu.gemm(OP_N, OP_T, mi, mi, ci, 1.0, of, mi, by, mi, 1.0, to, mi)?;
        }
    }

    // The one fixed walk at the base inputs and the multipliers' tangent,
    // and the frame's turn at fixed multipliers: the walk at V R is the
    // walk at V with ȳ turned by R and H̄′ by R · Rᵀ, so V̇ = V Ω's share
    // is Ω ȳ and `Ω H̄′ + H̄′ Ωᵀ`.
    drop(y_dot);
    turn.turn_rows(-1.0, &base.y_bar, &mut y_bar_dot, sh * total * m);
    turn.turn_frame(&base.h_frame, &mut h_frame_dot);
    let mut tangent = at_base(0.0)?;
    with_read(gpu, host, &part(&m_dot, 0, m * m), |x| {
        tangent.m.copy_from_slice(x);
    })?;
    with_read(gpu, host, &part(&m_delta_dot, 0, m * m), |x| {
        tangent.m_delta.copy_from_slice(x);
    })?;
    tangent.y_bar = y_bar_dot;
    tangent.core_bar = core_dot;
    tangent.virt_bar = virt_dot;
    tangent.h_frame = h_frame_dot;
    uniform_walk(
        gpu,
        class,
        counts,
        blocks,
        pairs,
        (h, w_bar),
        (batch, floor),
        (Some(&tangent), None),
        false,
        &mut *bars,
        &mut *h_bar,
        (&mut *lambda, frozen),
        (&mut *host, &mut *host_info),
        &mut work,
        info,
    )?;
    drop(tangent);
    let Some(sp) = span else {
        return Ok(());
    };

    // U's tangent: the bars at the base multipliers are quadratic in U,
    // so the symmetric difference along U̇ is exact.
    let mut u_dot_host = lend(pool, "U̇", big * m)?;
    with_read(gpu, host, &part(&u_dot, 0, big * m), |x| {
        u_dot_host.copy_from_slice(x);
    })?;
    let u_dot = u_dot_host;
    let dot_norm = norm(&u_dot);
    if dot_norm > 0.0 {
        let step = (norm(&base.u) / dot_norm).log2().round().exp2();
        for sign in [1.0, -1.0] {
            let c = sign / (2.0 * step);
            let mut at = at_base(c)?;
            for (to, y) in at.u.iter_mut().zip(&*u_dot) {
                *to += sign * step * y;
            }
            let mut rows_of = |ts: Range<usize>, _: &[f64], y_bar: &mut [f64]| {
                let rows = ts.len() * m;
                if rows == 0 {
                    return;
                }
                for (r, bar) in y_bar.chunks_mut(rows).enumerate() {
                    let from = (r * total + ts.start) * m;
                    for (b, x) in bar.iter_mut().zip(&base.y_bar[from..from + rows]) {
                        *b = c * x;
                    }
                }
            };
            uniform_walk(
                gpu,
                class,
                counts,
                blocks,
                pairs,
                (h, w_bar),
                (batch, floor),
                (Some(&at), Some(&mut rows_of)),
                false,
                &mut *bars,
                &mut *h_bar,
                (&mut *lambda, frozen),
                (&mut *host, &mut *host_info),
                &mut work,
                info,
            )?;
        }
    }

    // The span bar's derivative in V and σ at fixed R = Ū Uᵀ, from Ū's
    // rows `Vᵀ Ū = Vᵀ A U (M + Mᵀ) + Σ_rows (Vᵀ b) ȳᵀ` over every root's
    // rows, onto S̄ as U M_Δ Uᵀ of a walk at U = 1 with nothing else held.
    span_bar_dot(
        gpu,
        class,
        host,
        &sp,
        (part(&vb, 0, big2), ub, part(&vu_bar, 0, big * m)),
        (part(&e_turn, 0, big2), part(&theta, 0, sp.nd * m)),
        [
            &mut s_dot, &mut a_dot, &mut sym, &mut m_dot, &mut t1, &mut t2,
        ],
        &mut m_delta_dot,
    )?;
    drop(u_dot);
    let mut inject = none_held((big2, 0, big2), vec![FAR; big], Vec::new())?;
    inject.u.iter_mut().step_by(big + 1).for_each(|x| *x = 1.0);
    with_read(gpu, host, &m_delta_dot, |x| {
        inject.m_delta.copy_from_slice(x)
    })?;
    uniform_walk(
        gpu,
        class,
        counts,
        blocks,
        pairs,
        (h, w_bar),
        (batch, floor),
        (
            Some(&inject),
            Some(&mut |_, _, y_bar: &mut [f64]| y_bar.fill(0.0)),
        ),
        false,
        bars,
        h_bar,
        (lambda, frozen),
        (host, host_info),
        &mut work,
        info,
    )?;
    Ok(())
}

/// The entry [`shift`] laid in `held` from `offset` over `lens` from
/// `of`, each field `of`'s own length, with the moved orbital energies
/// `e`; δ is `of`'s.
pub(super) fn laid<'h>(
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
pub(super) const FAR: f64 = 1e30;

/// The `d²` slots of the product's d² algebra on the device (the module's
/// "On the device"): the base walk's U, V, M and M_Δ, the held sets' M and
/// M_Δ, Ṡ′ and K̇′, the kept span's E, Θ, Θ′, U̇, `Vᵀ K U` and Ū's rows
/// `Vᵀ Ū`, and seven tiles, which hold Ṡ and K̇, then the multipliers' and
/// the span bar's operands.
const ALGEBRA: usize = 21;

/// The doubles of the product's d² algebra at a class's `d`: [`ALGEBRA`]
/// slots of `d²` and the one a sum by gemm reads.
pub(super) fn algebra_len(d: usize) -> usize {
    ALGEBRA * d * d + 1
}

/// The Euclidean norm.
pub(super) fn norm(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// The model space's frame and its turn along ḣ (the module's "The
/// uniform product"), every n × n matrix row-major: `h′ = V e Vᵀ`, the
/// multipliers on C′ `C̄′ = Vᵀ W̄ V`, and with `G = Vᵀ ḣ′ V` the first
/// order `ė = diag G` and `V̇ = V Ω`, `Ω_KL = G_KL / (e_L − e_K)`, so
/// `Ċ̄′ = Ωᵀ C̄′ + C̄′ Ω`.
struct FrameTurn {
    n: usize,
    /// V, column-major as [`frame`] gives it: column K the eigenvector of
    /// `e[K]`.
    v: Vec<f64>,
    e: Vec<f64>,
    e_dot: Vec<f64>,
    omega: Vec<f64>,
    cb: Vec<f64>,
    cb_dot: Vec<f64>,
}

impl FrameTurn {
    /// The frame of `h` and its turn along `h_dot` at the weights `w_bar`,
    /// over `n` roots.
    ///
    /// # Errors
    /// `InvalidConfig`, its message from `what`, for a pair of h′'s
    /// eigenvalues within round-off of each other, `100 ε √n` of h′'s
    /// largest, that ḣ turns the frame between: V̇ divides by their gap.
    #[allow(
        clippy::disallowed_macros,
        reason = "the frame's n × n matrices on the host"
    )]
    fn new(what: &str, (h, h_dot, w_bar): (&[f64], &[f64], &[f64]), n: usize) -> Result<Self> {
        let (_, e, v) = frame(h, n);
        let vv = |m: usize, k: usize| v[k * n + m];
        let sandwich = |x: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0; n * n];
            for p in 0..n {
                for q in 0..n {
                    let mut sum = 0.0;
                    for i in 0..n {
                        for j in 0..n {
                            sum += vv(i, p) * x[i * n + j] * vv(j, q);
                        }
                    }
                    out[p * n + q] = sum;
                }
            }
            out
        };
        let mean = (0..n).map(|k| h_dot[k * (n + 1)]).sum::<f64>() / n as f64;
        let g = sandwich(h_dot);
        let e_dot = (0..n).map(|k| g[k * (n + 1)] - mean).collect();
        let scale = fb_core::primitives::max_abs(&e);
        let cut = relative_cut(n, 0.0) * scale;
        let mut omega = vec![0.0; n * n];
        for k in 0..n {
            for l in (0..n).filter(|&l| l != k) {
                let gap = e[l] - e[k];
                if g[k * n + l] == 0.0 {
                    continue;
                }
                if gap.abs() <= cut {
                    return Err(Error::config(format!(
                        "{what}: h′'s eigenvalues {k} and {l} are {:e} apart, within the \
                         round-off {cut:e} of its largest, and ḣ turns the frame between them",
                        gap.abs()
                    )));
                }
                omega[k * n + l] = g[k * n + l] / gap;
            }
        }
        let cb = sandwich(w_bar);
        let mut cb_dot = vec![0.0; n * n];
        for p in 0..n {
            for q in 0..n {
                cb_dot[p * n + q] = (0..n)
                    .map(|r| omega[r * n + p] * cb[r * n + q] + cb[p * n + r] * omega[r * n + q])
                    .sum();
            }
        }
        Ok(Self {
            n,
            v,
            e,
            e_dot,
            omega,
            cb,
            cb_dot,
        })
    }

    /// `R = Vᵀ V_t`, V_t the frame of `h_t`: `V_t = V R`, R orthogonal,
    /// whatever order and signs [`frame`] gives V_t's columns.
    #[allow(clippy::disallowed_macros, reason = "R, n × n on the host")]
    fn to(&self, h_t: &[f64]) -> Vec<f64> {
        let n = self.n;
        let v_t = frame(h_t, n).2;
        let mut r = vec![0.0; n * n];
        for l in 0..n {
            for k in 0..n {
                r[l * n + k] = (0..n).map(|i| self.v[l * n + i] * v_t[k * n + i]).sum();
            }
        }
        r
    }

    /// `onto_K += scale Σ_L Ω_LK from_L` over rows laid root by root,
    /// `stride` doubles a root.
    fn turn_rows(&self, scale: f64, from: &[f64], onto: &mut [f64], stride: usize) {
        let n = self.n;
        for k in 0..n {
            for l in (0..n).filter(|&l| self.omega[l * n + k] != 0.0) {
                let w = scale * self.omega[l * n + k];
                let (to, of) = (k * stride..(k + 1) * stride, l * stride..(l + 1) * stride);
                for (x, y) in onto[to].iter_mut().zip(&from[of]) {
                    *x += w * y;
                }
            }
        }
    }

    /// `onto += Ω H̄′ + H̄′ Ωᵀ`.
    fn turn_frame(&self, h_frame: &[f64], onto: &mut [f64]) {
        let n = self.n;
        for x in 0..n {
            for y in 0..n {
                onto[x * n + y] += (0..n)
                    .map(|z| {
                        self.omega[x * n + z] * h_frame[z * n + y]
                            + h_frame[x * n + z] * self.omega[y * n + z]
                    })
                    .sum::<f64>();
            }
        }
    }
}

/// What the kept span's rotation keeps on the host along one direction
/// (the module's "The kept span's rotation"), `nd` of S's modes dropped
/// and `m` kept, every matrix column-major; its d² matrices are on the
/// device.
pub(super) struct Span {
    pub(super) nd: usize,
    /// `Γ_nl = σ_l − σ_n`, `nd × m`, 0 where the pair is within σ's
    /// round-off (it rotates nothing).
    pub(super) gap: Vec<f64>,
}

impl Span {
    /// `x ⊘ Γ`, `nd × m`, 0 where the pair rotates nothing.
    pub(super) fn by_gaps(&self, x: &mut [f64]) {
        for (v, g) in x.iter_mut().zip(&self.gap) {
            *v = if *g > 0.0 { *v / g } else { 0.0 };
        }
    }
}

/// The kept span's turn along `s_dot` (the module's "The kept span's
/// rotation"), over S's eigenvectors `v` (`d × d`, the dropped first), its
/// eigenvalues `sigma` and U (`d × m`): `E = Vᵀ Ṡ V` into `e`, `Θ = E_nk ⊘
/// Γ` into `theta`, `Θ′ = Θ V_kᵀ U` into `theta_u` and `U̇ = V_n Θ′` into
/// `u_dot`, through the tiles `t`; it returns the gaps and Θ′ on the host.
#[allow(
    clippy::disallowed_macros,
    reason = "the gaps, Θ and Θ′ on the host, nd × m each"
)]
#[track_caller]
pub(super) fn span_turn<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    host: &mut Option<H>,
    (s_dot, v, u): (&impl DeviceSlice<f64>, Part<'_, f64>, Part<'_, f64>),
    sigma: &[f64],
    (t1, t2): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (e, theta, theta_u, u_dot): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
) -> Result<(Span, Vec<f64>)> {
    let d = sigma.len();
    let m = DeviceSlice::len(&u) / d;
    let nd = d - m;
    let (di, mi, ndi) = (
        dispatch(class, d)?,
        dispatch(class, m)?,
        dispatch(class, nd)?,
    );
    let (v_n, v_k) = (part(&v, 0, d * nd), part(&v, d * nd, d * m));
    gpu.gemm(OP_N, OP_N, di, di, di, 1.0, s_dot, di, &v, di, 0.0, t1, di)?;
    gpu.gemm(OP_T, OP_N, di, di, di, 1.0, &v, di, &*t1, di, 0.0, e, di)?;
    // Θ on the host from E's kept columns, a pair within σ's round-off
    // rotating nothing.
    let round_off = f64::EPSILON * (d as f64).sqrt() * sigma[d - 1];
    let mut gap = vec![0.0; nd * m];
    let mut th = vec![0.0; nd * m];
    with_read(gpu, host, &part(&*e, d * nd, d * m), |x| {
        for l in 0..m {
            for n in 0..nd {
                let g = sigma[nd + l] - sigma[n];
                if g > round_off {
                    gap[n + nd * l] = g;
                    th[n + nd * l] = x[n + d * l] / g;
                }
            }
        }
    })?;
    put(gpu, host, theta, &th)?;
    gpu.gemm(OP_T, OP_N, mi, mi, di, 1.0, &v_k, di, &u, di, 0.0, t2, mi)?;
    gpu.gemm(
        OP_N, OP_N, ndi, mi, mi, 1.0, &*theta, ndi, &*t2, mi, 0.0, theta_u, ndi,
    )?;
    gpu.gemm(
        OP_N, OP_N, di, mi, ndi, 1.0, &v_n, di, &*theta_u, ndi, 0.0, u_dot, di,
    )?;
    let theta_host = with_read(gpu, host, &part(&*theta_u, 0, nd * m), <[f64]>::to_vec)?;
    Ok((Span { nd, gap }, theta_host))
}

/// The span bar's derivative in V and σ at fixed R = Ū Uᵀ (the module's
/// "The kept span's rotation"), from `Vᵀ Ū` (`vu_bar`, `d × m`), V and U,
/// E and Θ as [`span_turn`] left them: `Ẏ = V_n [(E_nn Ψ − Ψ E_kk − Θ
/// R_kk) ⊘ Γ] V_kᵀ + V_n Ψ Θᵀ V_nᵀ − V_k Θᵀ Ψ V_kᵀ` into `out` (`d × d`),
/// through six tiles of `d²`.
#[allow(
    clippy::disallowed_macros,
    reason = "Ψ and the divided differences on the host, nd × m each"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the span, its matrices, the tiles and the result"
)]
#[track_caller]
pub(super) fn span_bar_dot<
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    T: DeviceSliceMut<f64>,
>(
    gpu: &GpuResources,
    class: Class,
    host: &mut Option<H>,
    sp: &Span,
    (v, u, vu_bar): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    (e, theta): (Part<'_, f64>, Part<'_, f64>),
    [t0, t2, t3, dk, dd, kk]: [&mut T; 6],
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let nd = sp.nd;
    let m = sp.gap.len() / nd;
    let d = nd + m;
    let (di, mi, ndi) = (
        dispatch(class, d)?,
        dispatch(class, m)?,
        dispatch(class, nd)?,
    );
    let (v_n, v_k) = (part(&v, 0, d * nd), part(&v, d * nd, d * m));
    // R = Ū Uᵀ's columns on V_k: (Vᵀ Ū)(Uᵀ V_k), d × m.
    gpu.gemm(OP_T, OP_N, mi, mi, di, 1.0, &u, di, &v_k, di, 0.0, t0, mi)?;
    gpu.gemm(
        OP_N, OP_N, di, mi, mi, 1.0, &vu_bar, di, &*t0, mi, 0.0, t2, di,
    )?;
    let mut psi = vec![0.0; nd * m];
    with_read(gpu, host, &part(&*t2, 0, d * m), |r| {
        for l in 0..m {
            for n in 0..nd {
                psi[n + nd * l] = r[n + d * l];
            }
        }
    })?;
    sp.by_gaps(&mut psi);
    put(gpu, host, t3, &psi)?;
    // (E_nn Ψ − Ψ E_kk − Θ R_kk) ⊘ Γ, R_kk = V_kᵀ R V_k.
    let e_kk = part(&e, nd + d * nd, d * m - nd);
    let r_kk = part(&*t2, nd, d * m - nd);
    gpu.gemm(
        OP_N, OP_N, ndi, mi, ndi, 1.0, &e, di, &*t3, ndi, 0.0, dk, ndi,
    )?;
    gpu.gemm(
        OP_N, OP_N, ndi, mi, mi, -1.0, &*t3, ndi, &e_kk, di, 1.0, dk, ndi,
    )?;
    gpu.gemm(
        OP_N, OP_N, ndi, mi, mi, -1.0, &theta, ndi, &r_kk, di, 1.0, dk, ndi,
    )?;
    let mut divided = with_read(gpu, host, &part(&*dk, 0, nd * m), <[f64]>::to_vec)?;
    sp.by_gaps(&mut divided);
    put(gpu, host, dk, &divided)?;
    // Ψ Θᵀ and −Θᵀ Ψ.
    gpu.gemm(
        OP_N, OP_T, ndi, ndi, mi, 1.0, &*t3, ndi, &theta, ndi, 0.0, dd, ndi,
    )?;
    gpu.gemm(
        OP_T, OP_N, mi, mi, ndi, -1.0, &theta, ndi, &*t3, ndi, 0.0, kk, mi,
    )?;
    for (k, (left, mid, right, (a, b))) in [
        (v_n, part(&*dk, 0, nd * m), v_k, (ndi, mi)),
        (v_n, part(&*dd, 0, nd * nd), v_n, (ndi, ndi)),
        (v_k, part(&*kk, 0, m * m), v_k, (mi, mi)),
    ]
    .into_iter()
    .enumerate()
    {
        let beta = if k == 0 { 0.0 } else { 1.0 };
        gpu.gemm(OP_N, OP_N, di, b, a, 1.0, &left, di, &mid, a, 0.0, t0, di)?;
        gpu.gemm(
            OP_N, OP_T, di, di, b, 1.0, &*t0, di, &right, di, beta, out, di,
        )?;
    }
    Ok(())
}

/// The doubles of the rows [`class_couplings_hvp_at`] carries from one
/// fixed walk to the next for `class` over `counts` with `bras` bras at
/// `m` kept modes (the module's "What it holds"): ẏ, then ġ in its place,
/// of the ket's rows and each bra's, and each tuple's Δ̇.
pub(super) fn rows_len(class: Class, counts: &Counts, bras: usize, m: usize) -> usize {
    let count = tuples(class, counts, sizes(class, counts).1);
    (shares(class) + bras) * count * m + count
}

/// The rows of a batch of tuples `ts` within the whole extent's, `n`
/// sets of them (shares or bras) laid one after another, `rows` a set:
/// each set's run in the whole and in the batch.
pub(super) fn runs(
    n: usize,
    rows: usize,
    (ts, m): (&Range<usize>, usize),
) -> impl Iterator<Item = (Range<usize>, Range<usize>)> {
    let nb = ts.len() * m;
    (0..n).map(move |s| {
        let at = s * rows + ts.start * m;
        (at..at + nb, s * nb..(s + 1) * nb)
    })
}

/// A fixed walk's rows at the base walk's `ȳ` scaled by `c` (none, zero),
/// `m` modes over `count` tuples, its reads added at `c` onto the
/// product's ẏ and Δ̇ (`dots`, [`rows_len`]'s layout) when it is a rung's.
struct Scaled<'r> {
    c: f64,
    bars: (&'r [f64], &'r [f64]),
    m: usize,
    count: usize,
    dots: Option<&'r mut [f64]>,
}

impl<H> Rows<H> for Scaled<'_> {
    fn bars(&mut self, ts: Range<usize>, y_bar: &mut [f64], ys_bar: &mut [f64]) {
        let rows = self.count * self.m;
        for (from, to) in [(self.bars.0, y_bar), (self.bars.1, ys_bar)] {
            if from.is_empty() {
                to.fill(0.0);
                continue;
            }
            for (whole, here) in runs(to.len() / (ts.len() * self.m), rows, (&ts, self.m)) {
                for (x, v) in to[here].iter_mut().zip(&from[whole]) {
                    *x = self.c * v;
                }
            }
        }
    }

    fn read(&mut self, ts: Range<usize>, y: &[f64], ys: &[f64], delta: &[f64]) {
        let Some(dots) = self.dots.as_deref_mut() else {
            return;
        };
        let (rows, nb) = (self.count * self.m, ts.len() * self.m);
        let (own, theirs) = (y.len() / nb, ys.len() / nb);
        let (yd, rest) = dots.split_at_mut(own * rows);
        let (ysd, dd) = rest.split_at_mut(theirs * rows);
        for (from, to, n) in [(y, yd, own), (ys, ysd, theirs)] {
            for (whole, here) in runs(n, rows, (&ts, self.m)) {
                for (x, v) in to[whole].iter_mut().zip(&from[here]) {
                    *x += self.c * v;
                }
            }
        }
        for (x, v) in dd[ts].iter_mut().zip(delta) {
            *x += self.c * v;
        }
    }
}

/// The kept span's probe walk's rows (the module's "The kept span's
/// rotation"): its `ȳ` zero; of what it reads, the rows' leak `Vᵀ b` (`d`
/// a row), the span's share of ẏ, `Θ′ᵀ V_nᵀ b`, added onto `dots` (the
/// ket's rows, then each bra's from `.1`) on the host, and `Σ_rows (Vᵀ b)
/// ȳᵀ` onto `vu_bar` on the device, d rows at a time through `tile`, the
/// base walk's `bars` read by batch slice. `dims` is `(d, m, count, nd)`.
struct Probe<'r, V, T> {
    class: Class,
    dims: (usize, usize, usize, usize),
    theta_u: &'r [f64],
    dots: (&'r mut [f64], usize),
    bars: (&'r [f64], &'r [f64]),
    vu_bar: &'r mut V,
    tile: &'r mut T,
}

#[allow(
    clippy::disallowed_macros,
    reason = "the span's share of a batch's rows on the host, nd × m a row"
)]
impl<H, V, T> Rows<H> for Probe<'_, V, T>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    V: DeviceSliceMut<f64>,
    T: DeviceSliceMut<f64>,
{
    fn bars(&mut self, _: Range<usize>, y_bar: &mut [f64], ys_bar: &mut [f64]) {
        y_bar.fill(0.0);
        ys_bar.fill(0.0);
    }

    fn read(&mut self, ts: Range<usize>, y: &[f64], ys: &[f64], _: &[f64]) {
        let (d, m, count, nd) = self.dims;
        let nb = ts.len();
        let (dots, theirs) = (&mut *self.dots.0, self.dots.1);
        for (leak, from) in [(y, 0), (ys, theirs)] {
            for (r, row) in leak.chunks(d).enumerate() {
                let at = from + ((r / nb) * count + ts.start + r % nb) * m;
                for k in 0..m {
                    dots[at + k] += (0..nd)
                        .map(|n| self.theta_u[n + nd * k] * row[n])
                        .sum::<f64>();
                }
            }
        }
    }

    fn on_device(
        &mut self,
        gpu: &GpuResources,
        host: &mut Option<H>,
        ts: Range<usize>,
        (y, ys): (Part<'_, f64>, Part<'_, f64>),
    ) -> Status {
        let (d, m, count, _) = self.dims;
        let nb = ts.len();
        let (di, mi) = (dispatch(self.class, d)?, dispatch(self.class, m)?);
        for (leak, bar) in [(y, self.bars.0), (ys, self.bars.1)] {
            let rows = DeviceSlice::len(&leak) / d;
            for r0 in (0..rows).step_by(d) {
                let r1 = (r0 + d).min(rows);
                let n = dispatch(self.class, r1 - r0)?;
                put_with(gpu, host, &mut part_mut(self.tile, 0, m * (r1 - r0)), |x| {
                    for r in r0..r1 {
                        let at = ((r / nb) * count + ts.start + r % nb) * m;
                        x[(r - r0) * m..(r - r0 + 1) * m].copy_from_slice(&bar[at..at + m]);
                    }
                })?;
                gpu.gemm(
                    OP_N,
                    OP_T,
                    di,
                    mi,
                    n,
                    1.0,
                    &part(&leak, d * r0, d * (r1 - r0)),
                    di,
                    &*self.tile,
                    mi,
                    1.0,
                    self.vu_bar,
                    di,
                )?;
            }
        }
        Ok(())
    }
}

/// The multipliers and their tangent where they are used, never held:
/// the base walk's reads, ġ of the ket's rows then of each bra's
/// (`dots`, [`rows_len`]'s layout), the ket's weight and each bra's.
struct Mults<'r> {
    y: &'r [f64],
    ys: &'r [f64],
    lambda: &'r [f64],
    delta: &'r [f64],
    dots: &'r [f64],
    weight: f64,
    bras: &'r [f64],
}

impl<'r> Mults<'r> {
    /// Over `base`'s reads and ġ `dots`.
    fn of<B: HeldField>(
        base: &'r Held<B>,
        dots: &'r [f64],
        (weight, bras): (f64, &'r [f64]),
    ) -> Mults<'r> {
        Mults {
            y: base.y.host(),
            ys: base.ys.host(),
            lambda: &base.lambda,
            delta: base.delta.host(),
            dots,
            weight,
            bras,
        }
    }

    /// The kept count and the rows a share or a bra.
    fn shape(&self) -> (usize, usize) {
        let m = self.lambda.len();
        (m, self.delta.len() * m)
    }

    /// g = y / (λ + Δ) at row `at` of `y` (the ket's, Srsi's exchange
    /// rows after its own, or the bras' one after another).
    fn g(&self, y: &[f64], at: usize) -> f64 {
        let (m, rows) = self.shape();
        y[at] / (self.lambda[at % m] + self.delta[(at % rows) / m])
    }

    /// Tuple `t`'s w, ẇ and the tangent of the ket's ȳ on its own row at
    /// mode k, by its pairing.
    fn w_of(&self, t: usize, pair: Pair, k: usize) -> (f64, f64, f64) {
        let (m, rows) = self.shape();
        let g_dot = self.dots;
        let at = t * m + k;
        let (g_t, g_t_dot) = (self.g(self.y, at), g_dot[at]);
        match pair {
            Pair::Single(s) => (s * g_t, s * g_t_dot, -2.0 * s * g_t_dot),
            Pair::Row(p) => {
                let (gp, gp_dot) = (self.g(self.y, p * m + k), g_dot[p * m + k]);
                (
                    2.0 * g_t - gp,
                    2.0 * g_t_dot - gp_dot,
                    -(4.0 * g_t_dot - 2.0 * gp_dot),
                )
            }
            Pair::Exchange => {
                let (gx, gx_dot) = (self.g(self.y, rows + at), g_dot[rows + at]);
                (
                    2.0 * g_t - gx,
                    2.0 * g_t_dot - gx_dot,
                    -(4.0 * g_t_dot - gx_dot),
                )
            }
        }
    }

    /// a and ȧ at row `at`, over the ket's and every bra's multipliers.
    fn a_of(&self, at: usize) -> (f64, f64) {
        let (_, rows) = self.shape();
        let own = self.y.len();
        let mut ak = self.weight * self.g(self.y, at);
        let mut ak_dot = self.weight * self.dots[at];
        for (r, &wb) in self.bras.iter().enumerate() {
            ak += wb * self.g(self.ys, r * rows + at);
            ak_dot += wb * self.dots[own + r * rows + at];
        }
        (ak, ak_dot)
    }

    /// Bra `r`'s ġ at row `at`.
    fn gb_dot(&self, r: usize, at: usize) -> f64 {
        let (_, rows) = self.shape();
        self.dots[self.y.len() + r * rows + at]
    }
}

/// The multipliers' tangent's fixed walk's rows: each batch's `ȳ`, the
/// ket's and each bra's, from ġ (the module's "PC-QD").
struct Tangent<'r> {
    of: Mults<'r>,
    class: Class,
    counts: &'r Counts,
}

impl<H> Rows<H> for Tangent<'_> {
    fn bars(&mut self, ts: Range<usize>, y_bar: &mut [f64], ys_bar: &mut [f64]) {
        let of = &self.of;
        let (m, _) = of.shape();
        let (t0, nb) = (ts.start, ts.len() * m);
        y_bar.fill(0.0);
        ys_bar.fill(0.0);
        each_tuple(self.class, self.counts, ts, |t, pair, _, _| {
            let (at, here) = (t * m, (t - t0) * m);
            for k in 0..m {
                let (_, wk_dot, bar_dot) = of.w_of(t, pair, k);
                if let Pair::Exchange = pair {
                    y_bar[nb + here + k] += of.weight * of.dots[at + k];
                }
                y_bar[here + k] += of.weight * bar_dot;
                // Each bra's coupling −Σ y_I w: its ȳ on y_I, its share
                // of the ket's ȳ. A partner row is in the batch.
                for (r, &wb) in of.bras.iter().enumerate() {
                    let gbk_dot = of.gb_dot(r, at + k);
                    ys_bar[r * nb + here + k] = -wb * wk_dot;
                    match pair {
                        Pair::Single(s) => y_bar[here + k] -= s * wb * gbk_dot,
                        Pair::Row(p) => {
                            y_bar[here + k] -= 2.0 * wb * gbk_dot;
                            y_bar[(p - t0) * m + k] += wb * gbk_dot;
                        }
                        Pair::Exchange => {
                            y_bar[here + k] -= 2.0 * wb * gbk_dot;
                            y_bar[nb + here + k] += wb * gbk_dot;
                        }
                    }
                }
            }
        });
    }

    fn read(&mut self, _: Range<usize>, _: &[f64], _: &[f64], _: &[f64]) {}
}

/// A held set at `base`'s λ and σ over the device's `u`, `v`, `m` and
/// `m_delta`, its orbital-energy bars zero and its rows `none`, empty:
/// its walk takes them a batch at a time.
#[allow(
    clippy::disallowed_macros,
    reason = "the orbital-energy bars on the host, n_core and n_virt long"
)]
pub(super) fn at_base<'a, B>(
    base: &Held<B>,
    counts: &Counts,
    (u, v): (Part<'a, f64>, Part<'a, f64>),
    (m, m_delta, none): (Part<'a, f64>, Part<'a, f64>, Part<'a, f64>),
) -> Held<Part<'a, f64>> {
    Held {
        u,
        lambda: base.lambda.clone(),
        v,
        sigma: base.sigma.clone(),
        y: none,
        delta: none,
        y_bar: none,
        m,
        m_delta,
        core_bar: vec![0.0; counts.core],
        virt_bar: vec![0.0; counts.virt],
        ys: none,
        ys_bar: none,
        h_frame: Vec::new(),
    }
}

/// `to = c x`, `x` `m × m`, into the head of `to`.
#[track_caller]
pub(super) fn scale(
    gpu: &GpuResources,
    (c, x, m): (f64, &impl DeviceSlice<f64>, i32),
    to: &mut impl DeviceSliceMut<f64>,
) -> Status {
    gpu.geam(OP_N, OP_N, m, m, c, x, m, 0.0, x, m, to, m)
}

/// `y += c x`, `n` long, as the gemm `c x · 1 + y` over `one`, which holds
/// 1.
#[track_caller]
pub(super) fn add(
    gpu: &GpuResources,
    (c, x, n): (f64, &impl DeviceSlice<f64>, i32),
    one: &impl DeviceSlice<f64>,
    y: &mut impl DeviceSliceMut<f64>,
) -> Status {
    // Not fb_recipes::axpy: the BLAS's epilogue need not round c x + y as one fma.
    gpu.gemm(OP_N, OP_N, n, 1, 1, c, x, n, one, 1, 1.0, y, n)
}

/// `from` up into the head of `dst` through the host end, its length at a
/// time.
#[track_caller]
pub(super) fn put<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    host: &mut Option<H>,
    dst: &mut impl DeviceSliceMut<f64>,
    from: &[f64],
) -> Status {
    // Not Ring::upload_chunked: that copies on a fork stream, this on the GPU's own.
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
pub(super) fn put_with<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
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
pub(super) fn with_read<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, R>(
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
pub(super) enum Pair {
    Single(f64),
    Row(usize),
    Exchange,
}

/// The tuples `ts` of `class` (any but Sijrs), in [`super::pc`]'s order:
/// each one's index, its pairing, and the virtual and core orbitals its Δ
/// reads, `+` and `−`.
pub(super) fn each_tuple(
    class: Class,
    c: &Counts,
    ts: Range<usize>,
    mut f: impl FnMut(usize, Pair, &[usize], &[usize]),
) {
    let (nc, nv) = (c.core, c.virt);
    for t in ts {
        match class {
            Class::Sijr => {
                let (i, j, r) = (t % nc, (t / nc) % nc, t / (nc * nc));
                f(t, Pair::Row((r * nc + i) * nc + j), &[r], &[j, i]);
            }
            Class::Srsi => {
                let (i, s, r) = (t % nc, (t / nc) % nv, t / (nc * nv));
                f(t, Pair::Exchange, &[r, s], &[i]);
            }
            Class::Srs => f(t, Pair::Single(0.5), &[t / nv, t % nv], &[]),
            Class::Sij => f(t, Pair::Single(0.5), &[], &[t / nc, t % nc]),
            Class::Sir => f(t, Pair::Single(1.0), &[t / nc], &[t % nc]),
            Class::Sr => f(t, Pair::Single(1.0), &[t], &[]),
            Class::Si => f(t, Pair::Single(1.0), &[], &[t]),
            Class::Sijrs => {}
        }
    }
}

/// The tuples of `class` (any but Sijrs) over `c` in batches of at least
/// `width`, in order, each closed under the pairing [`each_tuple`] gives:
/// Sijr's are whole runs of a virtual's `n_core²` tuples, so a tuple's
/// partner row is in its batch; any run of the others' is, Srsi's
/// exchange row the same tuple's.
fn pair_closed(class: Class, c: &Counts, width: usize) -> impl Iterator<Item = Range<usize>> {
    let count = tuples(class, c, sizes(class, c).1);
    let unit = if class == Class::Sijr {
        (c.core * c.core).max(1)
    } else {
        1
    };
    let w = width.div_ceil(unit).max(1) * unit;
    (0..count).step_by(w).map(move |t0| t0..(t0 + w).min(count))
}

/// The multipliers' tangent (the module's "The two terms" and "PC-QD") at
/// the base walk's reads `base` along the rungs' ẏ and Δ̇ in `dots`
/// ([`rows_len`]'s layout) and the device's `Ṡ′` and `K̇′` (`m × m`), at
/// the ket's weight and each bra's, in one pass over pair-closed batches
/// of tuples ([`pair_closed`]): ġ in ẏ's place, Ṁ and Ṁ_Δ into the heads
/// of `out`, `m × m`, as gemms over `tiles`, seven tiles of `tile ≥ m`
/// doubles, a run of tuples at a time; and the core and virtual orbital
/// energies' bars, which the one fixed walk that takes it holds.
#[allow(
    clippy::disallowed_macros,
    reason = "the orbital energies' bars and a run's R, n_core, n_virt and a tile long"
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
fn multipliers_tangent<B: HeldField, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    (class, c): (Class, &Counts),
    base: &Held<B>,
    dots: &mut [f64],
    (s_dot, k_dot): (&Part<'_, f64>, &Part<'_, f64>),
    (weight, bras): (f64, &[f64]),
    (m_out, m_delta_out): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (tiles, tile): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let m = base.lambda.len();
    let count = base.delta.host().len();
    let rows = count * m;
    let sh = base.y.host().len() / rows;
    let nbra = bras.len();
    let sets = sh + nbra;
    let mi = dispatch(class, m)?;
    // A run of tuples, `run · m` doubles a tile.
    let run = (tile / m).max(1);
    let (mut core_bar, mut virt_bar) = (vec![0.0; c.core], vec![0.0; c.virt]);
    let mut r_dot = vec![0.0; run];
    let on = gpu.stream();
    on.zero(m_out)?;
    on.zero(m_delta_out)?;
    for batch in pair_closed(class, c, run) {
        // ġ of the batch's rows, the ket's and each bra's, through the
        // ket's one factorization: Ȧ g = K̇′ g + Δ Ṡ′ g + Δ̇ g, K̇′ G and
        // Ṡ′ G a run of tuples at a time on the device, side by side in
        // two tiles and read in one.
        {
            let of = Mults::of(base, &[], (weight, bras));
            let (mut gt, mut rest) = split_at_mut(&mut *tiles, tile);
            let (mut pq, _) = split_at_mut(&mut rest, 2 * tile);
            for set in 0..sets {
                let y = if set < sh {
                    base.y.host()
                } else {
                    base.ys.host()
                };
                let r0 = if set < sh { set } else { set - sh } * rows;
                let at0 = set * rows;
                for t0 in batch.clone().step_by(run) {
                    let t1 = (t0 + run).min(batch.end);
                    let len = (t1 - t0) * m;
                    let n = dispatch(class, t1 - t0)?;
                    put_with(gpu, host, &mut part_mut(&mut gt, 0, len), |x| {
                        for (i, v) in x.iter_mut().enumerate() {
                            *v = of.g(y, r0 + t0 * m + i);
                        }
                    })?;
                    {
                        let (mut p, mut q) = split_at_mut(&mut pq, tile);
                        gpu.gemm(
                            OP_N, OP_N, mi, n, mi, 1.0, k_dot, mi, &gt, mi, 0.0, &mut p, mi,
                        )?;
                        gpu.gemm(
                            OP_N, OP_N, mi, n, mi, 1.0, s_dot, mi, &gt, mi, 0.0, &mut q, mi,
                        )?;
                    }
                    with_read(gpu, host, &part(&pq, 0, tile + len), |x| {
                        for t in t0..t1 {
                            let (delta, delta_dot) = (base.delta.host()[t], dots[sets * rows + t]);
                            for k in 0..m {
                                let (at, here) = (r0 + t * m + k, (t - t0) * m + k);
                                let a_g =
                                    x[here] + delta * x[tile + here] + delta_dot * of.g(y, at);
                                let to = &mut dots[at0 + t * m + k];
                                *to = (*to - a_g) / (base.lambda[k] + delta);
                            }
                        }
                    })?;
                }
            }
        }

        // Each tuple's W, Ẇ, A, Ȧ, A Δ̇ + Ȧ Δ and A Δ a run of tuples at a
        // time through the host end, Ṁ = Ȧ Wᵀ + A Ẇᵀ, Ṁ_Δ = (A Δ̇ + Ȧ Δ)
        // Wᵀ + A Δ Ẇᵀ and Ṡ′ W on the device; R's tangent on the host, onto
        // the orbital energies' bars.
        let of = Mults::of(base, dots, (weight, bras));
        let (mut w, mut rest) = split_at_mut(&mut *tiles, tile);
        let (mut w_dot, mut rest) = split_at_mut(&mut rest, tile);
        let (mut a, mut rest) = split_at_mut(&mut rest, tile);
        let (mut a_dot, mut rest) = split_at_mut(&mut rest, tile);
        let (mut a1, mut rest) = split_at_mut(&mut rest, tile);
        let (mut a2, mut rest) = split_at_mut(&mut rest, tile);
        let (mut z, _) = split_at_mut(&mut rest, tile);
        for t0 in batch.clone().step_by(run) {
            let t1 = (t0 + run).min(batch.end);
            let len = (t1 - t0) * m;
            let n = dispatch(class, t1 - t0)?;
            for (f, to) in [&mut w, &mut w_dot, &mut a, &mut a_dot, &mut a1, &mut a2]
                .into_iter()
                .enumerate()
            {
                put_with(gpu, host, &mut part_mut(to, 0, len), |x| {
                    each_tuple(class, c, t0..t1, |t, pair, _, _| {
                        let (delta, delta_dot) = (base.delta.host()[t], dots[sets * rows + t]);
                        for k in 0..m {
                            let here = (t - t0) * m + k;
                            x[here] = if f < 2 {
                                let (wk, wk_dot, _) = of.w_of(t, pair, k);
                                if f == 0 { wk } else { wk_dot }
                            } else {
                                let (ak, ak_dot) = of.a_of(t * m + k);
                                match f {
                                    2 => ak,
                                    3 => ak_dot,
                                    4 => delta_dot * ak + delta * ak_dot,
                                    _ => delta * ak,
                                }
                            };
                        }
                    });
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
            // R's tangent, ȧ·w + a·ẇ + aᵀ Ṡ′ w, each tuple's.
            gpu.gemm(
                OP_N, OP_N, mi, n, mi, 1.0, s_dot, mi, &w, mi, 0.0, &mut z, mi,
            )?;
            with_read(gpu, host, &part(&z, 0, len), |x| {
                each_tuple(class, c, t0..t1, |t, pair, _, _| {
                    let mut rd = 0.0;
                    for k in 0..m {
                        let (wk, wk_dot, _) = of.w_of(t, pair, k);
                        let (ak, ak_dot) = of.a_of(t * m + k);
                        rd += ak_dot * wk + ak * wk_dot;
                    }
                    rd += (0..m)
                        .map(|k| of.a_of(t * m + k).0 * x[(t - t0) * m + k])
                        .sum::<f64>();
                    r_dot[t - t0] = rd;
                });
            })?;
            each_tuple(class, c, t0..t1, |t, _, virt, core| {
                for &v in virt {
                    virt_bar[v] += r_dot[t - t0];
                }
                for &i in core {
                    core_bar[i] -= r_dot[t - t0];
                }
            });
        }
    }
    Ok((core_bar, virt_bar))
}

#[cfg(test)]
mod tests;
