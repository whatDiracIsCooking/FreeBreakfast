//! The tangent of the functional E(h, B, c)'s adjoint at a point along
//! directions of its integrals, forward over the reverse pass
//! (`docs/nevpt2_hessian.md`, "The Hessian-vector product"): the core of
//! the port of `cpp-final:src/nevpt2/gradient/hessian_product.cpp`'s
//! `hessian_product` and `bars_tangent` (its README, "The SC
//! Hessian-vector product in (h, B, c)"). [`adjoint_tangent`] takes the
//! class walk backwards and its second order as two closures, so SC's walk
//! and PC's feed the one body: [`sc_hessian_product`] and
//! [`pc_hessian_product`] (its README's "The PC Hessian-vector product in
//! (h, B, c)").
//!
//! # Forward over reverse
//!
//! [`sc_adjoint`]'s (h̄, Λ, y) is Jᵀ Ē: Ē the class walk's bars on the
//! builders' outputs I(h, B, c), J the builders' Jacobian. Along a
//! direction (ḣ, Ḃ) its tangent has two kinds of term, run in one sweep,
//! the builds the last first as [`sc_adjoint`] runs them:
//!
//! - **Jᵀ Ė**: the walk's second order takes Ē to its tangent Ė along the
//!   builders' tangent ([`builders_tangent`]'s outputs, the walk's blocks
//!   among them), and Ė runs back through the same reverse pass: the
//!   frame, the table, B_cc's diagonal, `rdm3_adjoint`, (tu|vw)'s permute,
//!   [`h2e_adjoint`], the blocks onto Λ, and the symmetrization.
//! - **J̇ᵀ Ē, the one-slot terms**: every table term's adjoint at the fixed
//!   bar of its output with one other operand at its tangent, the same
//!   einsum with that operand swapped (the product rule of an adjoint
//!   linear in each operand), so no derivative is written by hand; the δs
//!   are constants. [`h2e_adjoint`] is linear in B, so it runs once more
//!   over Ḃ's blocks at Ē's h2e bar. `rdm3_adjoint` is linear in (tu|vw)
//!   through f3 alone, so its share is the adjoint at (tu|vw)'s tangent
//!   with Ē's f3 bars and dm3's bar zero, onto y; the (tu|vw) bar that
//!   call gives does not move with (tu|vw), and is dropped. Every
//!   one-slot term lands on a bar of Ė before that bar runs back.
//!
//! The walk's blocks' bars go onto Λ in the walk, as in [`sc_adjoint`].
//!
//! # The CI slot
//!
//! A direction's ċ = u moves the RDMs, whose tangents [`builders_tangent`]
//! gives, so the table's one-slot terms at dm1's and dm2's tangents are
//! the ones above. What is left is `rdm3_adjoint`'s own share at Ē: its y
//! is ∂/∂c ⟨Ē, R(c)⟩ with R = (dm3, f3ca, f3ac) quadratic in c, so y is
//! linear in c and its tangent is the bra/ket adjoint at (c, u) plus
//! (u, c), and its (tu|vw) bar is quadratic in c. Both are taken by
//! polarization, exactly:
//!
//! ```text
//! ẏ += (y(c + s u) − y(c − s u)) / 2s,   (tu|vw)̄̇ += ((tu|vw)̄(c + s u) − (tu|vw)̄(c − s u)) / 2s
//! ```
//!
//! at Ē's dm3 and f3 bars, s = 1 / ‖u‖ so that ‖s u‖ = ‖c‖ = 1 and the
//! rounding is a few ulps of y, as [`builders_tangent`] takes f3's share.
//! The (tu|vw) bar's tangent runs back with Ė's. The functional is the raw
//! one, c unnormalized: the sphere's terms are `sc_hessian_product`'s.
//! A direction with u = 0 takes no polarization.
//!
//! # What it holds
//!
//! All-electron, as [`builders_tangent`] is: [`adjoint_tangent`]'s buffers
//! and [`Functional::adjoint_tangent_scratch`]'s scratch.
//!
//! # Φ's share
//!
//! Φ = ⟨z, f⟩ at fixed z adds its own adjoint ([`zc::adjoint`]'s h̄^Φ = z,
//! Λ^Φ and y^c), whose tangent [`phi_tangent`] adds onto the product's.
//! h̄^Φ does not move. Λ^Φ = z g_L + D w_L − ½ (z B^L D + D B^L z) is
//! bilinear in (B, D), and D's active block γ is quadratic in c; y^c =
//! σ(𝒲 + 𝒲ᵀ) c with 𝒲 quadratic in B. Neither reads h. So along a line
//! (B + t Ḃ, c + t u) both are polynomials of degree three in t, and the
//! five-point stencil
//!
//! ```text
//! A' = (8 (A(s) − A(−s)) − (A(2s) − A(−2s))) / 12 s
//! ```
//!
//! over [`zc::adjoint`] at the shifted points is their tangent **exactly**:
//! it is exact through degree four, so it is the closed form Λ^Φ(Ḃ, D) +
//! Λ^Φ(B, Ḋ) and σ(𝒲̇ + 𝒲̇ᵀ) c + σ(𝒲 + 𝒲ᵀ) u summed by the stencil, not a
//! finite-difference approximation. `s` is chosen for rounding alone: the
//! power of two nearest an eighth of the smaller of ‖B‖ / ‖Ḃ‖ and
//! ‖c‖ / ‖u‖.
//!
//! # X and A
//!
//! [`source_tangent`] forms the orbital source term's tangent in the MO
//! basis (`cpp-final`'s `add_source`), B whole: X = 2 h h̄ + 2 Σ_L B^L Λ_L
//! is [`super::adjoint::orbital_source`]'s X exactly (Cᵀ B_AO C Λ = B_MO Λ),
//! so its tangent is
//!
//! ```text
//! Ẋ = 2 h ḣ̄ + 2 Σ_L B^L Λ̇_L + 2 ḣ h̄ + 2 Σ_L Ḃ^L Λ_L,    Ȧ = Ẋ − Ẋᵀ
//! ```
//!
//! at the summed adjoint (E_corr's and Φ's) and its summed tangent, four
//! gemms a direction, B read as an `(n_aux n_mo) × n_mo` matrix by its
//! symmetry in the pair.
//!
//! # The product on the sphere
//!
//! [`sc_hessian_product`] is SC's product of E_corr + Φ in (h, B, c): the
//! Hessian of the Rayleigh-normalized functional F(h, B, c) =
//! (E_corr + Φ)(h, B, c / |c|), degree 0 in c, at the unit `vector`
//! (`docs/nevpt2_hessian.md`, "The Hessian-vector product"; the README's
//! "The CI direction is on the unit sphere"). With P = 1 − c cᵀ and
//! u = ċ − (c·ċ) c, h̄, Λ, X and A are the raw ones' tangents along
//! (ḣ, Ḃ, u), and F's c-gradient P y / |c| (y = y^corr + y^c) moves by
//!
//! ```text
//! P ẏ(ḣ, Ḃ, u) − u (c·y) − c (u·y) − (c·ċ) P y
//! ```
//!
//! the first extra term the sphere's −(u·v) N_c·c on CI–CI pairs, which a
//! linear unnormalized c misses; along c itself the product's y is −P y,
//! Euler's identity for a functional of degree 0. The off-shell extension
//! is the gradient's, the rank-reduced one: the product differentiates the
//! same functional `sc_adjoint` and the gradient's multipliers do.
//!
//! # Partners
//!
//! Along a pair of directions that both populate an empty perturber, the
//! class walk takes the pair's mean η and scores it by ρ_τ
//! ([`class_energies_hvp_partnered`], `docs/nevpt2_hessian.md`, "SC"). A
//! caller hands one partner a direction, laid out as the directions are:
//! its ċ is projected off c the same way, its [`builders_tangent`] is
//! built once beside the directions', and the walk along direction k takes
//! partner k. Where no perturber is empty a partner changes nothing, bit
//! for bit: the walk reads its tables only past the population floor.
//!
//! # Batched from the budget
//!
//! The directions are taken in chunks, the widest the caller's scratch
//! holds past [`sc_hessian_product_scratch`]'s head and work: a direction
//! is one set of the head's per-direction share, a partnered one two. Each
//! chunk runs the whole product over its directions, the base point's
//! adjoint again, so a chunk's directions see the same arithmetic as in
//! one pass, and the class energies, Φ and the reports are the first
//! chunk's and every chunk's in order.
//!
//! # The QD body
//!
//! [`qd_adjoint_tangent`] is [`adjoint_tangent`] over a state average
//! (`docs/nevpt2_hessian.md`, "The Hessian-vector product"; the README's
//! "The SC-QD Hessian-vector product in (h, B, {c_r})"): the tangent of
//! [`qd_adjoint()`]'s h̄, Λ and every root's raw ȳ_r, E\[W\]'s adjoint at
//! any W, along (ḣ, Ḃ, {ċ_r}) and the weight slot, the pair walk backwards
//! and its second order passed in, so SC-QD's walk and PC-QD's
//! feed the one body. The kept pass is [`qd_adjoint()`]'s bars (the shared
//! ones and each root's own RDMs', folded) and each ordered pair's
//! transition bars, kept as the walk hands them over and folded into dm3's
//! by the traces' adjoint. Per direction:
//!
//! - **Jᵀ Ė**: the pair walk's second order along [`qd_builders_tangent`]'s
//!   tangent onto the shared bars, each root's own and Λ̇, each pair's
//!   transition bars' tangent folded and through `trans_rdm3_adjoint` at
//!   (c_M, c_N) onto ẏ_M and ẏ_N; the frame and the table backwards but the
//!   traces, γ̄_SA's tangent collecting in the shared dm1 bar; each root's
//!   own step, w_r γ̄_SA's tangent onto its dm1 bar, the traces' adjoint
//!   and `rdm3_adjoint` at c_r onto ẏ_r; then the integrals, as one root's.
//! - **J̇ᵀ Ē**: the table's one-slot terms at the shared Ē; each root's
//!   (tu|vw) tangent and its bra/ket share at c_r ± s ċ_r by polarization,
//!   at its own Ē, as one root's; and each pair's at its fixed dm3 bar: the
//!   transition dm3 is bilinear in (bra, ket), so one `trans_rdm3_adjoint`
//!   at (ċ_M, ċ_N) is both roots' share.
//!
//! **The weight slot** is the direction's fourth entry, the weights'
//! tangent ẇ as [`qd_builders_tangent`] takes it (`docs/nevpt2_hessian.md`,
//! "Dynamic weights"): γ_SA = Σ_r w_r γ_r is where E\[W\] reads a weight,
//! so ẇ moves γ_SA, ε and f^SA in the builders' tangent, whose Ė runs back
//! as any direction's, and its one-slot term is ẇ_r γ̄_SA onto each root's
//! dm1 bar beside w_r γ̄_SA's tangent. With none, or ẇ = 0, it is the
//! fixed-weight path. Beside h̄, Λ and ȳ's tangents the body returns
//! E\[W\]'s share of **ṗ**, the tangent of the explicit weight derivative
//! p_r = ∂E\[W\]/∂w_r = ⟨γ̄_SA, γ_r⟩:
//!
//! ```text
//! ṗ_r = ⟨γ̄̇_SA, γ_r⟩ + ⟨γ̄_SA, γ̇_r⟩
//! ```
//!
//! γ̄̇_SA the shared dm1 bar once the table has run back, γ̇_r the root's
//! own dm1 tangent, along the whole direction, ẇ inside it. At one root of
//! weight 1 and W = \[1\] it is [`adjoint_tangent`]'s arithmetic.
//!
//! **The uniform pairs** (`docs/nevpt2.md`, "The uniform perturber
//! space") read each ordered pair's f3ca and f3ac besides, (J, I)'s by the
//! f3 reversal from (I, J)'s, so the gradient's fold of an unordered pair,
//! [`qd_adjoint::uniform_pair_fold`], is no longer linear in the pair's
//! inputs: [`uniform_pair_fold_tangent`] is its tangent along (ċ_I, ċ_J),
//! (tu|vw)'s and dm3's tangents and the bars' Ė, the traces' adjoint
//! before it a linear map, its tangent itself at Ė. **Jᵀ Ė** is the fold
//! at the point over Ė. **J̇ᵀ Ē** is three products at the point's folded
//! bars: the f3 reversal's adjoint, bilinear in (tu|vw) and dm3, at their
//! tangents onto (tu|vw)'s and dm3's bars, its f3 rows' constant share
//! dropped; `trans_rdm3_f3_adjoint`, bilinear in (bra, ket), at (ċ_I, c_J)
//! for ẏ_J and (c_I, ċ_J) for ẏ_I, each with its (tu|vw) bar, which is
//! bilinear in them too; and at (tu|vw)'s tangent with dm3's bar zero, the
//! vectors' bars linear in (tu|vw) through the f3s alone, its own (tu|vw)
//! bar, blind to (tu|vw), dropped. [`qd_uniform_adjoint_tangent`] is the
//! body over them: the uniform walk and its second order on n² bar sets,
//! each pair's five transition bars kept, every unordered pair through the
//! fold at the point and its tangent along each direction, the roots' own
//! steps and the integrals as [`qd_adjoint_tangent`]'s.
//!
//! # The QD product
//!
//! [`qd_sc_hessian_product`] is SC-QD's product of E\[W\] + Φ^SA in
//! (h, B, {c_r}) and its weight slot (the README's "The SC-QD Hessian-vector
//! product in (h, B, {c_r})"): [`qd_adjoint_tangent`] over SC's pair walks,
//! Φ^SA's share by the same exact stencil at the weights and every root,
//! and X and A at the summed adjoint, as [`sc_hessian_product`] composes
//! them. A CI
//! direction moves the root set by c_r(K) = e^K c_r (`nevpt2.tex`, Eq.
//! `qd-K`), so a raw ċ is first taken to the generators',
//!
//! ```text
//! u_r = ċ_r − ½ Σ_s c_s (c_s·ċ_r + c_r·ċ_s)
//! ```
//!
//! and the builders' tangent, the walk and Φ^SA run along (ḣ, Ḃ, u). The
//! product's y is the gradient over raw CI directions of the Hessian in K,
//!
//! ```text
//! y = K*(Σ_r ẏ_r c_rᵀ + ½ Σ_r [ȳ_r u_rᵀ − (K_u ȳ_r) c_rᵀ]),
//! K*(M) = (M − Mᵀ) C − ½ C (Q − Qᵀ),   Q = Cᵀ M C,
//! ```
//!
//! ȳ every root's raw adjoint (E\[W\]'s and Φ^SA's), K_u y = Σ_r [u_r (c_r·y)
//! − c_r (ξ_r·y)] with ξ_r = u_r − Σ_s c_s (c_s·u_r): the first term is Π ẏ,
//! the second the root set's curvature ½ {K_t, K_u} c_r. M is a sum of
//! rank-one terms over Ẏ, Ȳ, U and C, so y = Ẏ K_ẏ + Ȳ K_ȳ + U K_u + C K_c
//! with n × n coefficients formed on the host from five overlaps (Cᵀ C,
//! Cᵀ Ẏ, Cᵀ Ȳ, Cᵀ U and Uᵀ Ȳ, a gemm and a read each), the vectors never
//! leaving the card. At one root, ċ ⊥ c, it is [`sc_hessian_product`]'s y
//! but along c: the sphere's −c (u·y) is the normalization's, which the
//! exponential parametrization does not have. A partner is passed to the
//! walk, which scores it.
//!
//! **The raw ẏ**, Σ_r ẏ_r c_rᵀ's own ẏ_r before K* takes it, is the tangent
//! of every root's raw ȳ_r along (ḣ, Ḃ, u, ẇ). Along an orthonormal path of
//! the roots, where c_s·ċ_r = −c_r·ċ_s and so u = ċ, it is the CI part of
//! N″ t, the first-order adjoint the cubic's 𝔞^C takes
//! (`docs/nevpt2_cubic.md`, eq. nabc); a product given room for it past its
//! fields keeps it there.
//!
//! **The weight slot** ẇ rides the QD body and Φ^SA's stencil, whose line
//! is (B + t Ḃ, c + t u, w + t ẇ): Φ^SA is linear in w through γ_SA, so its
//! adjoint stays a polynomial of degree four on the line and the stencil is
//! still exact. The product's **ṗ** is E\[W\]'s from the body plus Φ^SA's,
//! p_r^Φ = ⟨𝒲, γ_r⟩ with 𝒲 = ∂Φ/∂γ quadratic in B and blind to c and w:
//!
//! ```text
//! ṗ_r^Φ = ⟨𝒲̇, γ_r⟩ + ⟨𝒲, γ̇_r⟩
//! ```
//!
//! 𝒲̇ the same stencil over [`zc::adjoint`]'s 𝒲, γ_r and γ̇_r the builders'
//! value and tangent. ⟨ẇ_a, ṗ_b⟩ joins ⟨ḣ_a, ḣ̄_b⟩ + ⟨Ḃ_a, Λ̇_b⟩ + ⟨ċ_a, ẏ_b⟩
//! in a pairing of two directions, so the product with its weight row is
//! the Hessian of E\[W\] + Φ^SA in (h, B, K, w). A partner takes no weight
//! slot (`docs/nevpt2_hessian.md`, "The Hessian-vector product"): its ẇ
//! would reach the builders through ε alone (G, then ε_core and ε_virt).
//!
//! # PC
//!
//! [`pc_hessian_product`] is the same body with PC's walks in SC's places
//! (`docs/nevpt2_hessian.md`, "PC"), at the caller's floor `[hessian]
//! pc_floor`, with no partners (PC has no empty perturbers). The walk
//! backwards runs each class with a solve as `pc_adjoint`'s own walk with
//! its report on the caller's [`HeldPool`] (U, V, M, M_Δ and the rows
//! each a [`Pooled`] slab, [`pc_hessian_product_pool`]'s, back in the pool when
//! the call's end drops them), keeping its S, K and S₁ in one store held
//! across the call's directions: the first chunk's walk backwards fills
//! the store and keeps the base walks, and every later chunk's is the
//! fixed walk at them (`docs/nevpt2_hessian.md`, "PC"), so
//! every chunk reads one set of matrices; and Sijrs as SC's; along each
//! direction each class's second order is `pc_hvp`'s at that base walk
//! and its matrices, the kept
//! span's rotation in ([`Rotation::In`]: the derivative wherever the cut
//! drops a mode), and Sijrs's SC's. Then each class's Schur lift
//! ([`class_lift`]) along the direction's CI part u, the path c(t) =
//! cos(t |u|) c + sin(t |u|) u / |u|, whose RDMs' derivatives are the
//! builders' tangent's Γ(c, u) + Γ(u, c) and 2 Γ(u, u) − 2 |u|² Γ(c, c): ℓ
//! and t* in the direction's own units, per direction and class, reported
//! and not refused.
//!
//! # PC-QD
//!
//! [`qd_pc_hessian_product`] is [`qd_sc_hessian_product`] with PC's pair
//! walks in SC's places (`docs/nevpt2_hessian.md`, "PC"), every pair at
//! the caller's floor. The walk backwards runs each ket's classes with a
//! solve as `pc_adjoint`'s `class_couplings_walk`, its bras beside it, its
//! report on the caller's [`HeldPool`] (every ket's,
//! [`pc_hessian_product_pool`]'s at the roots) and its S, K and S₁ kept in
//! one store of every ket's, the first chunk's, every later chunk's walk
//! backwards each ket's fixed walk at them, and
//! Sijrs SC's at tr W; along each direction, first the Schur lift on every
//! model state (`qd_hvp`'s `pc_effective_hamiltonian_lifts`), a block
//! [`PcQdLifts::refused`] along the direction and its partner refused
//! `Numerical`, then `qd_hvp`'s `pc_effective_hamiltonian_hvp` over those
//! base walks. The partners serve the refusal alone: PC has no empty
//! perturbers, so no walk reads them, and they carry no weight slot, as
//! SC-QD's. At one root the lifts are the same call's, along u = ċ − (c·ċ) c
//! per |u|², with no bra to overlap or refuse a block with.
//!
//! # Uniform PC-QD
//!
//! [`qd_pc_uniform_hessian_product`] is [`qd_pc_hessian_product`] over
//! [`qd_uniform_adjoint_tangent`] (`docs/nevpt2.md`, "The uniform
//! perturber space"; `docs/nevpt2_hessian.md`, "PC"), every pair at the
//! caller's floor. The walk backwards runs each class with a solve by
//! `pc_adjoint`'s `uniform_class_walk` at h = diag of `active_hamiltonian`'s,
//! its report on, and h̄ through h after them, as
//! `pc_effective_hamiltonian_uniform_adjoint` ends; the first chunk's walk
//! keeps the base walks, each holding its matrices, every later chunk's is
//! the fixed walk at them, and each chunk's h̄ is what its walk laid, so no
//! walk runs twice. Along each direction, first `qd_hvp`'s
//! `pc_effective_hamiltonian_uniform_lifts`, ℓ and t* per class of the
//! stacked metric along the root set's path, returned; then
//! `pc_effective_hamiltonian_uniform_hvp` at those base walks and h̄. A
//! uniform lift carries no bra overlap (each root's right-hand side is a
//! column block of the one stacked metric), so the product refuses no
//! block and takes no partners: the refusal of a t* under the step's
//! bound is its caller's. Φ^SA, X and A, the root set's terms and ṗ are
//! [`qd_pc_hessian_product`]'s.

use std::cell::RefCell;
use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm::{
    Parity, rdm3_adjoint, rdm3_adjoint_scratch_len, rdm3_scratch_len, trans_rdm3,
    trans_rdm3_adjoint, trans_rdm3_f3_adjoint,
};
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::stencil::FIRST_5;
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, PartMut, part,
    part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::adjoint::{
    BUILDS, Built, Dims, Field, From, Functional, Shape, Term, cut, put, read, read_write,
    sc_adjoint, symmetrize, tile_of, whole,
};
use super::integrals::{Counts, MoBlocks, h2e_adjoint, mo_blocks_adjoint};
use super::pc::{shares, sizes, tuples};
use super::pc_adjoint::{
    Held, HeldPool, Pooled, Report as Lender, class_couplings_walk_pooled, matrices_len,
    pc_effective_hamiltonian_adjoint_scratch, transition_matrices_len, uniform_adjoint_scratch,
    uniform_walk,
};
use super::pc_hvp::{Rotation, class_energy_hvp_at};
use super::pc_lift::{LIFT_OVERLAP, Lift, class_lift, lift_scratch};
use super::qd_adjoint::{
    self, Handoff, QdAdjoint, QdBuilt, active_hamiltonian, off_diagonal, own_len, qd_adjoint,
    reverse_dm3_onto, reversed_f3_adjoint, traces_adjoint,
};
use super::qd_hvp::{
    PcQdLifts, QdEmptyReport, pc_effective_hamiltonian_hvp, pc_effective_hamiltonian_hvp_scratch,
    pc_effective_hamiltonian_lifts, pc_effective_hamiltonian_lifts_scratch,
    pc_effective_hamiltonian_uniform_hvp, pc_effective_hamiltonian_uniform_hvp_pool,
    pc_effective_hamiltonian_uniform_hvp_scratch, pc_effective_hamiltonian_uniform_lifts,
    pc_effective_hamiltonian_uniform_lifts_scratch, sc_effective_hamiltonian_hvp_pool,
    sc_effective_hamiltonian_hvp_pooled, sc_effective_hamiltonian_hvp_scratch,
};
use super::sc::{Batch, Class, ClassEnergies, ClassEnergy, EnergyInputs};
use super::sc_adjoint::{
    EnergyBars, Seed, class_energies_adjoint, class_energies_adjoint_scratch, einsum_adjoint,
    joined, reverse as sc_reverse, sc_effective_hamiltonian_adjoint_scratch,
    sc_effective_hamiltonian_adjoint_seeds, sc_effective_hamiltonian_adjoint_seeds_host,
    term_adjoint, transition_len,
};
use super::sc_hvp::{EmptyReport, class_energies_hvp_partnered, class_energies_hvp_scratch};
use super::tangent::{
    builders_tangent, qd_builders_tangent, qd_builders_tangent_uniform, qd_outputs_len,
    qd_uniform_outputs_len,
};
use super::zc;
use super::{pc, pc_adjoint, pc_hvp, sc_hvp};

use Field as F;

/// The scratch's head [`adjoint_tangent`] holds across a direction: dm3's
/// zero bar, `n_act⁶`; two spare bars of y and the moved vector, `n_det`
/// each; two of (tu|vw), `n_act⁴` each; and ‖ċ‖².
fn spares_len(s: &Shape, n_det: usize) -> usize {
    s.a.pow(6) + 3 * n_det + 2 * s.a.pow(4) + 1
}

/// The held head, carved: dm3's zero bar, the two spare bars of y and of
/// (tu|vw), and the moved vector.
struct Spares<'a> {
    zero_dm3: PartMut<'a, f64>,
    y: [PartMut<'a, f64>; 2],
    eri: [PartMut<'a, f64>; 2],
    moved: PartMut<'a, f64>,
}

impl Functional {
    /// The `(device, pinned)` doubles of scratch [`adjoint_tangent`] takes
    /// over a CI vector of `n_det` determinants beside its walks', `walks`
    /// the more of the class walk's backwards and of its second order's
    /// `(device, pinned)`: a held head (dm3's zero bar, two spare bars of y
    /// and of (tu|vw), the moved vector, ‖ċ‖²) and the most of [`Self::tangent_scratch`]'s,
    /// [`Self::adjoint_scratch`]'s and the walks', which take the rest in
    /// turn; and the host end, the most of theirs.
    ///
    /// ```
    /// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
    /// use fb_mcscf::nevpt2::integrals::Counts;
    ///
    /// let f = Functional {
    ///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
    ///     frozen: 0,
    ///     electrons: 4,
    ///     tile_bytes: TILE_BYTES,
    /// };
    /// let (device, pinned) = f.adjoint_tangent_scratch(36, (1 << 20, 64)).unwrap();
    /// assert!(device > (1 << 20) + 4usize.pow(6));
    /// assert!(device > f.adjoint_scratch(36).unwrap().0);
    /// assert!(pinned >= 64);
    /// ```
    ///
    /// # Errors
    /// [`Self::tangent_scratch`]'s and [`Self::adjoint_scratch`]'s.
    pub fn adjoint_tangent_scratch(
        &self,
        n_det: usize,
        walks: (usize, usize),
    ) -> Result<(usize, usize)> {
        let (td, tp) = self.tangent_scratch(n_det)?;
        let (ad, ap) = self.adjoint_scratch(n_det)?;
        Ok((
            spares_len(&Shape::of(self), n_det) + td.max(ad).max(walks.0),
            tp.max(ap).max(walks.1),
        ))
    }
}

/// The tangent of [`sc_adjoint`]'s h̄, Λ and y along each direction
/// (ḣ, Ḃ, ċ) at the point `(h_mo, b_mo, vector)` (the module's "Forward
/// over reverse"), the class walk backwards and its second order passed in
/// as `walks`.
///
/// The point and the directions are as [`builders_tangent`] takes them:
/// direction k's ḣ at `h_dot + k n_mo²`, Ḃ at `b_dot + k n_aux n_mo²` in
/// `b_mo`'s layout, and ċ at `c_dot + k n_det`, raw (the module's "The
/// CI slot"); as many directions as ḣ holds. First
/// [`sc_adjoint`] runs with `walks.0`, its arrays in `value`'s head, its
/// bars Ē kept in `bars` and its adjoints written to `adjoint`, `(h̄, Λ,
/// y)`; then [`builders_tangent`] fills `value` and `tangents`; then per
/// direction `walks.1` takes the value's and the direction's [`Built`]
/// and adds Ė onto bars in `bar_dot` (zeroed, the frame's, each
/// [`EnergyBars`] field a run of it) and Λ's tangent onto Λ (zeroed, at its
/// corner `(lambda, 0)`), returning the walk's report for that direction,
/// and the sweep writes direction k's ḣ̄, Λ̇ and ẏ at `k n_mo²`,
/// `k n_aux n_mo²` and `k n_det` of `product`, in [`sc_adjoint`]'s layouts,
/// ḣ̄ and each Λ̇_L symmetrized and ẏ raw. It returns `walks.0`'s energies
/// and each direction's report.
///
/// `value` holds [`Functional::outputs_len`] doubles, `tangents` that a
/// direction, `bars` and `bar_dot` [`Functional::arrays_len`] each;
/// `scratch` and the host end hold
/// [`Functional::adjoint_tangent_scratch`]'s at the walks'.
///
/// SC's walks are [`class_energies_adjoint`] and
/// [`class_energies_hvp_partnered`], whose [`EmptyReport`] is the report:
///
/// ```no_run
/// # use fb_core::error_handling::Result;
/// # use fb_core_gpu::budget::PinnedBuf;
/// # use fb_core_gpu::device::{GpuResources, Part, PartMut};
/// # use fb_ci::strings::DeviceStringSet;
/// # use fb_mcscf::nevpt2::adjoint::Functional;
/// # use fb_mcscf::nevpt2::hessian_product::adjoint_tangent;
/// # use fb_mcscf::nevpt2::sc::{Batch, ClassEnergies};
/// # use fb_mcscf::nevpt2::sc_adjoint::class_energies_adjoint;
/// # use fb_mcscf::nevpt2::sc_hvp::{EmptyReport, class_energies_hvp_partnered};
/// # #[allow(clippy::too_many_arguments)]
/// # fn run(
/// #     gpu: &GpuResources,
/// #     f: &Functional,
/// #     integrals: (Part<'_, f64>, Part<'_, f64>),
/// #     strings: (&DeviceStringSet, &DeviceStringSet),
/// #     vector: Part<'_, f64>,
/// #     directions: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
/// #     buffers: [PartMut<'_, f64>; 4],
/// #     adjoint: [PartMut<'_, f64>; 3],
/// #     product: [PartMut<'_, f64>; 3],
/// #     host: &mut Option<PinnedBuf<f64>>,
/// #     scratch: &mut PartMut<'_, f64>,
/// # ) -> Result<(ClassEnergies, Vec<EmptyReport>)> {
/// let [mut value, mut tangents, mut bars, mut bar_dot] = buffers;
/// let [mut h_bar, mut lambda, mut y] = adjoint;
/// let [mut h_dot, mut lambda_dot, mut y_dot] = product;
/// adjoint_tangent(
///     gpu,
///     f,
///     integrals,
///     strings,
///     &vector,
///     directions,
///     (
///         |x, bars, lambda, host, scratch| {
///             let (blocks, inputs) = (x.blocks(), x.inputs());
///             class_energies_adjoint(
///                 gpu, &f.counts, &blocks, &inputs, Batch::Budget, bars, lambda, host, scratch,
///             )
///         },
///         |x, dot, bars, lambda, host, scratch| {
///             let (blocks, inputs) = (x.blocks(), x.inputs());
///             let direction = (&dot.blocks(), &dot.inputs());
///             class_energies_hvp_partnered(
///                 gpu, &f.counts, &blocks, &inputs, direction, &[], Batch::Budget, bars,
///                 lambda, host, scratch,
///             )
///             .map(|(_, report)| report)
///         },
///     ),
///     (&mut value, &mut tangents, &mut bars, &mut bar_dot),
///     (&mut h_bar, &mut lambda, &mut y),
///     (&mut h_dot, &mut lambda_dot, &mut y_dot),
///     host,
///     scratch,
/// )
/// # }
/// ```
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a `scratch` or a
/// host end under [`Functional::adjoint_tangent_scratch`]'s at one
/// determinant and no walk, or `n_det` past the BLAS's 32-bit dispatch;
/// [`sc_adjoint`]'s, [`builders_tangent`]'s and the walks';
/// `rdm3_adjoint`'s, [`h2e_adjoint`]'s, and a permute's, a gemv's or a
/// copy's failure.
///
/// # Panics
/// [`sc_adjoint`]'s and [`builders_tangent`]'s; if the host end is not
/// home: an earlier read failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the tangent is all-electron")]
#[debug_requires(
    eq!(directions.0.len() % (f.n_mo() * f.n_mo()), 0),
    "ḣ is whole n_mo² directions"
)]
#[debug_requires(
    eq!(directions.1.len(), directions.0.len() * f.counts.aux),
    "Ḃ is n_aux n_mo² a direction"
)]
#[debug_requires(
    eq!(directions.2.len() * f.n_mo() * f.n_mo(), directions.0.len() * vector.len()),
    "ċ is the vector's length a direction"
)]
#[debug_requires(
    le!(f.outputs_len(), buffers.0.len())
        && le!(directions.0.len() / (f.n_mo() * f.n_mo()) * f.outputs_len(), buffers.1.len()),
    "value and tangents hold the outputs"
)]
#[debug_requires(
    le!(f.arrays_len(), buffers.2.len()) && le!(f.arrays_len(), buffers.3.len()),
    "bars and bar_dot hold every array's bar"
)]
#[debug_requires(
    eq!(adjoint.0.len(), f.n_mo() * f.n_mo())
        && eq!(adjoint.1.len(), f.n_mo() * f.n_mo() * f.counts.aux)
        && eq!(adjoint.2.len(), vector.len()),
    "the adjoint is h̄, Λ and y"
)]
#[debug_requires(
    eq!(product.0.len(), directions.0.len())
        && eq!(product.1.len(), directions.1.len())
        && eq!(product.2.len(), directions.2.len()),
    "the product is ḣ̄, Λ̇ and ẏ a direction"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "sc_adjoint's, the directions, the second walk and the product"
)]
#[allow(
    clippy::type_complexity,
    reason = "the two walks' closures, their arguments spelled out once"
)]
#[track_caller]
pub fn adjoint_tangent<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, R>(
    gpu: &GpuResources,
    f: &Functional,
    integrals: (Part<'_, f64>, Part<'_, f64>),
    strings: (&DeviceStringSet, &DeviceStringSet),
    vector: &impl DeviceSlice<f64>,
    directions: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    (walk, mut hvp): (
        impl FnOnce(
            &Built<'_>,
            &mut EnergyBars<'_>,
            (&mut PartMut<'_, f64>, usize),
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<ClassEnergies>,
        impl FnMut(
            &Built<'_>,
            &Built<'_>,
            &mut EnergyBars<'_>,
            (&mut PartMut<'_, f64>, usize),
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<R>,
    ),
    buffers: (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    adjoint: (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    product: (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(ClassEnergies, Vec<R>)> {
    let s = Shape::of(f);
    let (m, q) = (s.m(), s.q);
    let n_det = vector.len();
    let (need, pinned) = f.adjoint_tangent_scratch(1, (0, 0))?;
    let room = host.as_ref().map_or(0, |h| h.len());
    if scratch.len() < need || room < pinned {
        return Err(Error::config(format!(
            "nevpt2 adjoint tangent: the scratch is {} doubles and the host end {room}, under \
             the {need} and {pinned} a tile of one determinant takes",
            scratch.len()
        )));
    }
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let n_det32 = i32::try_from(n_det).map_err(|_| {
        Error::config(format!(
            "nevpt2 adjoint tangent: {n_det} determinants are past the BLAS's 32-bit dispatch"
        ))
    })?;
    let (m2, bq) = (m * m, m * m * q);
    let (h_dot, b_dot, c_dot) = directions;
    let count = h_dot.len() / m2;
    let (value, tangents, bars, bar_dot) = buffers;
    let (h_t, lambda_t, y_t) = product;

    let (mut held, mut work) = split_at_mut(scratch, spares_len(&s, n_det));
    let (zero_dm3, mut rest) = split_at_mut(&mut held, s.a.pow(6));
    let (y0, mut rest) = split_at_mut(&mut rest, n_det);
    let (y1, mut rest) = split_at_mut(&mut rest, n_det);
    let (moved, mut rest) = split_at_mut(&mut rest, n_det);
    let (eri0, mut rest) = split_at_mut(&mut rest, s.a.pow(4));
    let (eri1, mut norm) = split_at_mut(&mut rest, s.a.pow(4));

    // Each ċ's polarization step, 1 / ‖ċ‖, none where ċ is zero.
    #[allow(clippy::disallowed_methods, reason = "a step a direction")]
    let mut steps = Vec::with_capacity(count);
    for k in 0..count {
        let cd = part(&c_dot, k * n_det, n_det);
        // Not fb_recipes::dot: the BLAS's gemv sums in its own order, so it rounds otherwise.
        gpu.gemv(OP_T, n_det32, 1, 1.0, &cd, n_det32, &cd, 0.0, &mut norm)?;
        let squared = read(gpu, host, &norm)?[0];
        steps.push((squared > 0.0).then(|| 1.0 / squared.sqrt()));
    }
    let mut spares = Spares {
        zero_dm3,
        y: [y0, y1],
        eri: [eri0, eri1],
        moved,
    };

    // The base point's adjoint, its bars Ē kept.
    let energies = sc_adjoint(
        gpu,
        f,
        integrals,
        strings,
        // The Hessian's callers do not carry the roots' parity yet: none.
        (vector, Parity::None),
        walk,
        (&mut part_mut(value, 0, f.arrays_len()), bars),
        adjoint,
        host,
        &mut work,
    )?;
    let (energies, _) = energies;

    // The builders' value and every direction's tangent.
    let (x, dots) = builders_tangent(
        gpu,
        f,
        integrals,
        strings,
        vector,
        (h_dot, b_dot, c_dot),
        (value, tangents),
        host,
        &mut work,
    )?;
    let fixed = Built {
        shape: s,
        arrays: part(bars, 0, f.arrays_len()),
        epsilon: Vec::new(),
    };
    gpu.stream().zero(&mut spares.zero_dm3)?;

    #[allow(clippy::disallowed_methods, reason = "a report a direction")]
    let mut reports = Vec::with_capacity(count);
    for (k, dot) in dots.iter().enumerate() {
        let mut h_k = part_mut(h_t, k * m2, m2);
        let mut lambda_k = part_mut(lambda_t, k * bq, bq);
        let mut y_k = part_mut(y_t, k * n_det, n_det);
        let report = sweep(
            gpu,
            f,
            (strings, vector),
            (&x.built, &dot.built, &fixed),
            &mut hvp,
            bar_dot,
            (&mut h_k, &mut lambda_k, &mut y_k),
            (&mut spares, steps[k], part(&c_dot, k * n_det, n_det)),
            host,
            &mut work,
        )?;
        reports.push(report);
    }
    Ok((energies, reports))
}

/// `to += scale ∂/∂A_k ⟨out_bar, t(A)⟩` for the table term `t` over
/// `operands`: [`term_adjoint`] for a batched dot, [`einsum_adjoint`]
/// otherwise.
#[allow(
    clippy::too_many_arguments,
    reason = "the term, its operands and slot, the bar, the output's bar, δ, the scale and the work"
)]
fn term_back(
    gpu: &GpuResources,
    t: &Term,
    operands: &[(Part<'_, f64>, &[usize])],
    k: usize,
    to: &mut PartMut<'_, f64>,
    (out_bar, out_dims): (Part<'_, f64>, &[usize]),
    delta: Part<'_, f64>,
    scale: f64,
    work: &mut PartMut<'_, f64>,
) -> Status {
    match t.batched {
        true => term_adjoint(gpu, t.spec, operands, k, to, (out_bar, delta), scale, work),
        false => einsum_adjoint(
            gpu,
            t.spec,
            operands,
            k,
            to,
            (out_bar, out_dims),
            delta,
            scale,
            work,
        ),
    }
}

/// One direction's sweep (the module's "Forward over reverse"): the walk's
/// second order onto Ė in `bar_dot` and Λ̇, then the reverse pass at Ė
/// with the one-slot terms at Ē (`fixed`), into `(h_k, lambda_k, y_k)`.
#[allow(
    clippy::too_many_arguments,
    reason = "the strings and the vector, the three arrays, the walk, Ė, the product, the held spares, the host end and the work"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the walk, the frame and the table, the RDMs, then the integrals, in order"
)]
#[allow(
    clippy::type_complexity,
    reason = "the second walk's closure, as adjoint_tangent takes it"
)]
fn sweep<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, R>(
    gpu: &GpuResources,
    f: &Functional,
    (strings, vector): ((&DeviceStringSet, &DeviceStringSet), &impl DeviceSlice<f64>),
    (x, dot, fixed): (&Built<'_>, &Built<'_>, &Built<'_>),
    hvp: &mut impl FnMut(
        &Built<'_>,
        &Built<'_>,
        &mut EnergyBars<'_>,
        (&mut PartMut<'_, f64>, usize),
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<R>,
    bar_dot: &mut impl DeviceSliceMut<f64>,
    (h_k, lambda_k, y_k): (
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
    ),
    (spares, step, cd): (&mut Spares<'_>, Option<f64>, Part<'_, f64>),
    host: &mut Option<H>,
    work: &mut PartMut<'_, f64>,
) -> Result<R> {
    let s = x.shape;
    let total = f.arrays_len();
    let stream = gpu.stream();
    stream.zero(h_k)?;
    stream.zero(lambda_k)?;
    let mut bars = part_mut(bar_dot, 0, total);
    stream.zero(&mut bars)?;
    let mut lens = s.lens().into_iter();
    let mut rest = part_mut(&mut bars, 0, total);
    cut!(rest, lens;
        aa, ca, va, cv, vc, cc, ccd, vvd, delta_a, delta_c, h2e_out, eri, dm3, f3ca,
        f3ac, dm2, dm1, d, g, h1e, sr, si_w, sir_w, eps_c, eps_v, si, sir);
    let mut runs = [
        aa, ca, va, cv, vc, cc, ccd, vvd, delta_a, delta_c, h2e_out, eri, dm3, f3ca, f3ac, dm2,
        dm1, d, g, h1e, sr, si_w, sir_w, eps_c, eps_v, si, sir,
    ];

    // The walk's second order onto Ė, the frame's bars, and onto Λ̇.
    #[allow(
        clippy::disallowed_macros,
        reason = "the orbital energies' bars' tangents, a double an orbital"
    )]
    let (mut e_core, mut e_virt) = (vec![0.0; s.c], vec![0.0; s.v]);
    let report = {
        let [
            ..,
            h2e_b,
            _,
            dm3_b,
            f3ca_b,
            f3ac_b,
            dm2_b,
            dm1_b,
            _,
            _,
            h1e_b,
            sr_b,
            _,
            _,
            _,
            _,
            si_b,
            sir_b,
        ] = &mut runs;
        let mut energy_bars = EnergyBars {
            h1e: whole(h1e_b),
            h2e: whole(h2e_b),
            h1e_v_sr: whole(sr_b),
            h1e_v_si: whole(si_b),
            h1e_v_sir: whole(sir_b),
            dm1: whole(dm1_b),
            dm2: whole(dm2_b),
            dm3: whole(dm3_b),
            f3ca: whole(f3ca_b),
            f3ac: whole(f3ac_b),
            e_core: &mut e_core,
            e_virt: &mut e_virt,
        };
        hvp(x, dot, &mut energy_bars, (lambda_k, 0), host, work)?
    };

    // 1. to 3. The frame, the table and B_cc's diagonal backwards.
    table_back(
        gpu,
        f,
        (x, dot, fixed),
        &mut runs,
        (e_core, e_virt),
        true,
        h_k,
        host,
        work,
    )?;

    // 4. The RDMs: Ė's bars onto ẏ and (tu|vw)'s, then (tu|vw)'s tangent
    // at Ē's f3 bars, dm3's zero, onto ẏ.
    {
        let [
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            eri_b,
            dm3_b,
            f3ca_b,
            f3ac_b,
            ..,
        ] = &mut runs;
        let len = |w| rdm3_adjoint_scratch_len(s.a, vector.len(), w, Parity::None, true);
        let f3 = (
            part(&*f3ca_b, 0, f3ca_b.len()),
            part(&*f3ac_b, 0, f3ac_b.len()),
            None,
        );
        rdm3_adjoint(
            gpu,
            strings,
            (vector, Parity::None),
            &x.get(F::Eri),
            &part(&*dm3_b, 0, dm3_b.len()),
            Some(f3),
            y_k,
            eri_b,
            &mut tile_of(f.tile_bytes, work, vector.len(), len),
        )?;
        let fixed_f3 = || Some((fixed.get(F::F3ca), fixed.get(F::F3ac), None));
        let Spares {
            zero_dm3,
            y: [y0, y1],
            eri: [eri0, eri1],
            moved,
        } = spares;
        rdm3_adjoint(
            gpu,
            strings,
            (vector, Parity::None),
            &dot.get(F::Eri),
            &*zero_dm3,
            fixed_f3(),
            y0,
            eri0,
            &mut tile_of(f.tile_bytes, work, vector.len(), len),
        )?;
        let along = Block::whole(&[vector.len()]);
        permute(gpu, 1.0, (&*y0, &along), 1.0, (y_k, &along))?;
        // The CI slot (the module's "The CI slot"): y's and (tu|vw)'s bars
        // at c ± s u, Ē's dm3 and f3 bars, by polarization.
        if let Some(step) = step {
            polarized(
                gpu,
                strings,
                (vector, cd, step),
                (&x.get(F::Eri), &fixed.get(F::Dm3), fixed_f3()),
                ([y0, y1], [eri0, eri1], moved),
                (y_k, eri_b),
                (work, f.tile_bytes),
            )?;
        }
    }

    // 5. and 6. (tu|vw)'s bar onto h2e's, the integrals backwards, and
    // the symmetrization.
    integrals_back(gpu, f, (x, dot, fixed), &mut runs, (h_k, lambda_k), work)?;
    Ok(report)
}

/// The bra/ket share of `rdm3_adjoint` at Ē's dm3 and f3 bars (the
/// module's "The CI slot"): y's and (tu|vw)'s bars at `c ± step u`, their
/// difference over `2 step` onto `y_k` and `eri_b`, the spares' two bars
/// of each and the moved vector its room.
#[allow(
    clippy::type_complexity,
    reason = "the point and the line, the bars, the spares and the two outputs"
)]
fn polarized(
    gpu: &GpuResources,
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vector, cd, step): (&impl DeviceSlice<f64>, Part<'_, f64>, f64),
    (eri, dm3, f3): (
        &Part<'_, f64>,
        &Part<'_, f64>,
        Option<(Part<'_, f64>, Part<'_, f64>, Option<Part<'_, f64>>)>,
    ),
    ([y0, y1], [eri0, eri1], moved): (
        [&mut PartMut<'_, f64>; 2],
        [&mut PartMut<'_, f64>; 2],
        &mut PartMut<'_, f64>,
    ),
    (y_k, eri_b): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (work, cap): (&mut PartMut<'_, f64>, usize),
) -> Status {
    let (n_det, a, a4) = (vector.len(), strings.0.n_orbitals(), eri0.len());
    let len = |w| rdm3_adjoint_scratch_len(a, n_det, w, Parity::None, true);
    let along = Block::whole(&[n_det]);
    for (sign, y, e) in [(1.0, &mut *y0, &mut *eri0), (-1.0, &mut *y1, &mut *eri1)] {
        gpu.stream().copy_device(moved, &part(vector, 0, n_det))?;
        permute(gpu, sign * step, (&cd, &along), 1.0, (&mut *moved, &along))?;
        rdm3_adjoint(
            gpu,
            strings,
            (&*moved, Parity::None),
            eri,
            dm3,
            f3,
            y,
            e,
            &mut tile_of(cap, work, n_det, len),
        )?;
    }
    let half = 0.5 / step;
    let whole4 = Block::whole(&[a4]);
    for (scale, y, e) in [(half, &*y0, &*eri0), (-half, &*y1, &*eri1)] {
        permute(gpu, scale, (y, &along), 1.0, (&mut *y_k, &along))?;
        permute(gpu, scale, (e, &whole4), 1.0, (&mut *eri_b, &whole4))?;
    }
    Ok(())
}

/// Steps 1 to 3 of a sweep over the shared bars `runs` (the module's
/// "Forward over reverse"): the frame backwards, ε's bars' tangents up,
/// the table backwards (each term's Jᵀ Ė at Ė's output bar and its J̇ᵀ Ē,
/// one other operand at its tangent, at Ē's), the traces among them where
/// `traces` (a QD sweep takes them each root's own), its h blocks onto
/// `h_k`, and B_cc's diagonal's bar onto B_cc's.
#[allow(
    clippy::too_many_arguments,
    reason = "the three arrays, the bars, ε's, the traces, ḣ̄, the host end and the work"
)]
fn table_back<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (x, dot, fixed): (&Built<'_>, &Built<'_>, &Built<'_>),
    runs: &mut [PartMut<'_, f64>],
    (e_core, e_virt): (Vec<f64>, Vec<f64>),
    traces: bool,
    h_k: &mut PartMut<'_, f64>,
    host: &mut Option<H>,
    work: &mut PartMut<'_, f64>,
) -> Status {
    let s = x.shape;
    let (m, q, cw) = (s.m(), s.q, s.cw);

    // 1. The frame backwards.
    for (field, whole_core, rows) in [(F::Si, F::SiW, s.a), (F::Sir, F::SirW, s.v)] {
        let (bar, to) = read_write(runs, field, whole_core)?;
        let at = Block::of(&[rows, cw], &[0, s.f], &[rows, s.c]);
        permute(
            gpu,
            1.0,
            (&bar, &Block::whole(&[rows, s.c])),
            1.0,
            (to, &at),
        )?;
    }
    put(gpu, host, &mut runs[F::EpsC as usize], e_core.into_iter())?;
    put(gpu, host, &mut runs[F::EpsV as usize], e_virt.into_iter())?;

    // 2. The table backwards: each term's Jᵀ Ė at Ė's output bar, and its
    // J̇ᵀ Ē, one other operand at its tangent, at Ē's.
    let per_electron = 1.0 / f.electrons as f64;
    let delta_a = x.get(F::DeltaA);
    for build in BUILDS
        .iter()
        .rev()
        .filter(|b| traces || !matches!(b.out, F::Dm1 | F::Dm2))
    {
        let out_dims = s.dims(build.out);
        for t in build.terms {
            let dims: Vec<Dims> = t.ops.iter().map(|&o| s.dims(o)).collect();
            let values: Vec<(Part<'_, f64>, &[usize])> = t
                .ops
                .iter()
                .zip(&dims)
                .map(|(&o, d)| (x.get(o), d.s()))
                .collect();
            let scale = match t.per_electron {
                true => t.scale * per_electron,
                false => t.scale,
            };
            let delta = t.delta.map_or(delta_a, |d| x.get(d));
            for (k, &op) in t.ops.iter().enumerate() {
                {
                    let (out_bar, to) = read_write(runs, build.out, op)?;
                    term_back(
                        gpu,
                        t,
                        &values,
                        k,
                        to,
                        (out_bar, out_dims.s()),
                        delta,
                        scale,
                        work,
                    )?;
                }
                for (j, &other) in t.ops.iter().enumerate() {
                    if j == k {
                        continue;
                    }
                    let mut swapped = values.clone();
                    swapped[j].0 = dot.get(other);
                    term_back(
                        gpu,
                        t,
                        &swapped,
                        k,
                        &mut runs[op as usize],
                        (fixed.get(build.out), out_dims.s()),
                        delta,
                        scale,
                        work,
                    )?;
                }
            }
        }
        let bar = &runs[build.out as usize];
        let bar = part(bar, 0, bar.len());
        match build.from {
            From::Zero => {}
            From::H(rows, cols) => {
                let ((r0, nr), (k0, nk)) = (s.space(rows), s.space(cols));
                let at = Block::of(&[m, m], &[r0, k0], &[nr, nk]);
                permute(gpu, 1.0, (&bar, &Block::whole(&[nr, nk])), 1.0, (h_k, &at))?;
            }
            From::Diagonal(space) => {
                let (p0, n) = s.space(space);
                let at = Block::of(&[m, m + 1], &[p0, 0], &[n, 1]);
                permute(gpu, 1.0, (&bar, &Block::whole(&[n, 1])), 1.0, (h_k, &at))?;
            }
        }
    }

    // 3. B_cc's diagonal's bar onto B_cc's diagonal.
    let (bar, to) = read_write(runs, F::Ccd, F::Cc)?;
    let at = Block::of(&[cw, (cw + 1) * q], &[0, 0], &[cw, q]);
    permute(gpu, 1.0, (&bar, &Block::whole(&[cw, q])), 1.0, (to, &at))
}

/// Steps 5 and 6 of a sweep over the shared bars `runs`: (tu|vw)'s bar
/// onto h2e's, [`h2e_adjoint`] at Ė's h2e bar and at Ḃ's blocks with Ē's,
/// the builders' blocks onto Λ̇ over the whole core, and ḣ̄ and each Λ̇_L
/// symmetrized.
fn integrals_back(
    gpu: &GpuResources,
    f: &Functional,
    (x, dot, fixed): (&Built<'_>, &Built<'_>, &Built<'_>),
    runs: &mut [PartMut<'_, f64>],
    (h_k, lambda_k): (&mut PartMut<'_, f64>, &mut PartMut<'_, f64>),
    work: &mut PartMut<'_, f64>,
) -> Status {
    let s = x.shape;
    let (m, q, cw) = (s.m(), s.q, s.cw);
    {
        let (eri_b, h2e_b) = read_write(runs, F::Eri, F::H2e)?;
        let from = Block::whole(&[s.a; 4]).permuted(&[0, 2, 1, 3]);
        permute(
            gpu,
            1.0,
            (&eri_b, &from),
            1.0,
            (h2e_b, &Block::whole(&[s.a; 4])),
        )?;
    }
    {
        let mut lambda = part_mut(lambda_k, 0, m * m * q);
        let h2e_b = &runs[F::H2e as usize];
        h2e_adjoint(
            gpu,
            &f.counts,
            &x.blocks(),
            &part(h2e_b, 0, h2e_b.len()),
            (&mut lambda, 0),
            work,
        )?;
        h2e_adjoint(
            gpu,
            &f.counts,
            &dot.blocks(),
            &fixed.get(F::H2e),
            (&mut lambda, 0),
            work,
        )?;
    }

    // The builders' blocks onto Λ̇ over the whole core.
    {
        let whole_core = Counts {
            core: cw,
            ..f.counts
        };
        let read_bar = |field: Field| {
            let r = &runs[field as usize];
            part(r, 0, r.len())
        };
        let block_bars = MoBlocks {
            aa: read_bar(F::Aa),
            ca: read_bar(F::Ca),
            va: read_bar(F::Va),
            cv: read_bar(F::Cv),
            vc: part(&runs[F::Vc as usize], 0, 0),
        };
        mo_blocks_adjoint(
            gpu,
            &whole_core,
            &block_bars,
            &read_bar(F::Cc),
            &read_bar(F::Vvd),
            (lambda_k, 0),
        )?;
    }

    // ḣ̄ and each Λ̇_L symmetrized.
    symmetrize(gpu, h_k, (m, 1), work, f.tile_bytes)?;
    symmetrize(gpu, lambda_k, (m, q), work, f.tile_bytes)
}

/// [`qd_adjoint_tangent`]'s name in its errors.
const QD_WHO: &str = "nevpt2::qd_adjoint_tangent";

/// The head [`qd_adjoint_tangent`] holds over `roots` roots: each ordered
/// pair's transition bars twice (Ē's, folded, and one direction's Ė, as
/// the walk hands them over; dm1, dm2 and dm3 each), then
/// [`adjoint_tangent`]'s spares.
fn qd_held_len(s: &Shape, roots: usize, n_det: usize) -> usize {
    2 * roots * roots.saturating_sub(1) * transition_len(s.a) + spares_len(s, n_det)
}

/// The `(device, pinned)` doubles of scratch [`qd_adjoint_tangent`] takes
/// over `roots` roots of `n_det` determinants each, `walks` the more of
/// the QD walk backwards' and of its second order's: a held head (each
/// ordered pair's transition bars, Ē's and a direction's Ė, held whole,
/// and [`Functional::adjoint_tangent_scratch`]'s spares) and the more of
/// [`Functional::tangent_scratch`]'s and [`qd_adjoint::adjoint_scratch`]'s
/// at the walks', which take the rest in turn; pinned, the more of theirs.
///
/// ```
/// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mcscf::nevpt2::hessian_product::qd_adjoint_tangent_scratch;
/// use fb_mcscf::nevpt2::integrals::Counts;
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
///     frozen: 0,
///     electrons: 4,
///     tile_bytes: TILE_BYTES,
/// };
/// let one = qd_adjoint_tangent_scratch(&f, 1, 36, (1 << 20, 64)).unwrap();
/// let two = qd_adjoint_tangent_scratch(&f, 2, 36, (1 << 20, 64)).unwrap();
/// // Two roots hold two ordered pairs' transition bars twice.
/// assert_eq!(two.0 - one.0, 2 * 2 * (16 + 4usize.pow(4) + 4usize.pow(6)));
/// ```
///
/// # Errors
/// [`Functional::tangent_scratch`]'s and [`qd_adjoint::adjoint_scratch`]'s.
pub fn qd_adjoint_tangent_scratch(
    f: &Functional,
    roots: usize,
    n_det: usize,
    walks: (usize, usize),
) -> Result<(usize, usize)> {
    let (td, tp) = f.tangent_scratch(n_det)?;
    let (ad, ap) = qd_adjoint::adjoint_scratch(f, n_det, walks)?;
    Ok((
        qd_held_len(&Shape::of(f), roots, n_det) + td.max(ad),
        tp.max(ap),
    ))
}

/// The tangent of [`qd_adjoint()`]'s h̄, Λ and every root's ȳ, E\[W\]'s
/// adjoint at `weights`, along each direction (ḣ, Ḃ, {ċ_r}) at the point
/// `(h_mo, b_mo, vectors)` (the module's "The QD body"), the QD walk
/// backwards and its second order passed in as `walks`.
///
/// The roots are stacked as [`qd_adjoint()`] takes them, root r at
/// `r n_det`. Direction k's ḣ is at `h_dot + k n_mo²`, its Ḃ at
/// `b_dot + k n_aux n_mo²` and every root's ċ_r at
/// `c_dot + (k n + r) n_det`, raw, as [`qd_builders_tangent`] takes them;
/// the fourth entry is the weights' tangent ẇ, direction k's ẇ_r at
/// `k n + r`, or `None` at fixed weights (the module's "The QD body").
/// First [`qd_adjoint()`] runs with `walks.0`, its
/// arrays in `value`'s head, its bars Ē kept in `bars` and each ordered
/// pair's transition bars kept as the walk hands them over, its adjoints
/// written to `adjoint`, `(h̄, Λ, ȳ)`; then [`qd_builders_tangent`] fills
/// `value` and `tangents`; then per direction `walks.1` takes the
/// value's and the direction's [`QdBuilt`] and adds Ė onto bars laid as
/// [`qd_adjoint()`] lays them (zeroed, one [`EnergyBars`] a root), Λ's
/// tangent onto Λ (zeroed) and hands each ordered pair's transition bars'
/// tangent over, returning the walk's report for that direction; the
/// sweep writes direction k's ḣ̄, Λ̇ and every root's ẏ_r at `k n_mo²`,
/// `k n_aux n_mo²` and `(k n + r) n_det` of `product`, in [`qd_adjoint()`]'s
/// layouts, ḣ̄ and each Λ̇_L symmetrized and ẏ raw. It returns
/// [`qd_adjoint()`]'s result, each direction's report and E\[W\]'s ṗ,
/// direction k's ṗ_r at `k n + r`.
///
/// `value` holds [`qd_outputs_len`] doubles, `tangents` that a direction,
/// `bars` and `bar_dot` [`qd_adjoint::arrays_len`]'s second count each;
/// `scratch` and the host end hold [`qd_adjoint_tangent_scratch`]'s at the
/// walks'.
///
/// SC's walks are
/// [`sc_effective_hamiltonian_adjoint`]
/// and [`sc_effective_hamiltonian_hvp_partnered`](super::qd_hvp::sc_effective_hamiltonian_hvp_partnered), whose
/// [`QdEmptyReport`] is the report:
///
/// ```no_run
/// # use fb_core::error_handling::Result;
/// # use fb_core_gpu::budget::PinnedBuf;
/// # use fb_core_gpu::device::{GpuResources, Part, PartMut};
/// # use fb_ci::strings::DeviceStringSet;
/// # use fb_mcscf::nevpt2::adjoint::Functional;
/// # use fb_mcscf::nevpt2::hessian_product::qd_adjoint_tangent;
/// # use fb_mcscf::nevpt2::qd_adjoint::QdAdjoint;
/// # use fb_mcscf::nevpt2::qd_hvp::{QdEmptyReport, sc_effective_hamiltonian_hvp_partnered};
/// # use fb_mcscf::nevpt2::sc::{Batch, ClassEnergies};
/// # use fb_mcscf::nevpt2::sc_adjoint::sc_effective_hamiltonian_adjoint;
/// # #[allow(clippy::too_many_arguments)]
/// # fn run(
/// #     gpu: &GpuResources,
/// #     f: &Functional,
/// #     integrals: (Part<'_, f64>, Part<'_, f64>),
/// #     strings: (&DeviceStringSet, &DeviceStringSet),
/// #     vectors: Part<'_, f64>,
/// #     directions: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
/// #     buffers: [PartMut<'_, f64>; 4],
/// #     adjoint: [PartMut<'_, f64>; 3],
/// #     product: [PartMut<'_, f64>; 3],
/// #     host: &mut Option<PinnedBuf<f64>>,
/// #     scratch: &mut PartMut<'_, f64>,
/// # ) -> Result<(QdAdjoint<Vec<ClassEnergies>>, Vec<QdEmptyReport>, Vec<f64>)> {
/// // Two roots at weights (0.6, 0.4), W a state's R Rᵀ.
/// let (weights, w) = ([0.6, 0.4], [0.64, 0.48, 0.48, 0.36]);
/// let [mut value, mut tangents, mut bars, mut bar_dot] = buffers;
/// let [mut h_bar, mut lambda, mut y] = adjoint;
/// let [mut h_dot, mut lambda_dot, mut y_dot] = product;
/// let (h, b, c) = directions;
/// qd_adjoint_tangent(
///     gpu,
///     f,
///     &weights,
///     integrals,
///     strings,
///     &vectors,
///     (h, b, c, None),
///     (
///         |qd, bars, lambda, transition, host, scratch| {
///             sc_effective_hamiltonian_adjoint(
///                 gpu, &f.counts, &qd.blocks(), &qd.pairs(), &w, Batch::Budget, bars,
///                 lambda, transition, host, scratch,
///             )
///         },
///         |x, dot, bars, (lambda, frozen), transition, host, scratch| {
///             let (blocks, pairs) = (dot.blocks(), dot.pairs());
///             sc_effective_hamiltonian_hvp_partnered(
///                 gpu, &f.counts, &x.blocks(), &x.pairs(), &w, Batch::Budget,
///                 &[(&blocks, &pairs[..])], &[], bars,
///                 (std::slice::from_mut(lambda), frozen),
///                 |_, bra, ket, got| transition(bra, ket, got), host, scratch,
///             )
///             .map(|(_, mut reports)| reports.remove(0))
///         },
///     ),
///     (&mut value, &mut tangents, &mut bars, &mut bar_dot),
///     (&mut h_bar, &mut lambda, &mut y),
///     (&mut h_dot, &mut lambda_dot, &mut y_dot),
///     host,
///     scratch,
/// )
/// # }
/// ```
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a
/// `vectors`, a `y` or a `product`'s ẏ not one vector a root (and a
/// direction), a `scratch` under its held head, or `n_det` past the
/// BLAS's 32-bit dispatch; [`qd_adjoint()`]'s, [`qd_builders_tangent`]'s and
/// the walks'; `rdm3_adjoint`'s, `trans_rdm3_adjoint`'s, [`h2e_adjoint`]'s,
/// and an einsum's, a permute's, a gemv's or a copy's failure.
///
/// # Panics
/// [`qd_adjoint()`]'s and [`qd_builders_tangent`]'s; if the host end is not
/// home: an earlier read failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the tangent is all-electron")]
#[debug_requires(
    eq!(directions.0.len() % (f.n_mo() * f.n_mo()), 0),
    "ḣ is whole n_mo² directions"
)]
#[debug_requires(
    eq!(directions.1.len(), directions.0.len() * f.counts.aux),
    "Ḃ is n_aux n_mo² a direction"
)]
#[debug_requires(
    eq!(directions.2.len() * f.n_mo() * f.n_mo(), directions.0.len() * vectors.len()),
    "ċ is every root's vector a direction"
)]
#[debug_requires(
    eq!(
        directions.3.map_or(directions.0.len() * weights.len(), |w| w.len() * f.n_mo() * f.n_mo()),
        directions.0.len() * weights.len()
    ),
    "ẇ is one number a root and direction"
)]
#[debug_requires(
    le!(qd_outputs_len(f, weights.len()), buffers.0.len())
        && le!(
            directions.0.len() / (f.n_mo() * f.n_mo()) * qd_outputs_len(f, weights.len()),
            buffers.1.len()
        ),
    "value and tangents hold the outputs"
)]
#[debug_requires(
    le!(qd_adjoint::arrays_len(f, weights.len()).1, buffers.2.len())
        && le!(qd_adjoint::arrays_len(f, weights.len()).1, buffers.3.len()),
    "bars and bar_dot hold every bar"
)]
#[debug_requires(
    eq!(adjoint.0.len(), f.n_mo() * f.n_mo())
        && eq!(adjoint.1.len(), f.n_mo() * f.n_mo() * f.counts.aux),
    "h̄ is n_mo² and Λ n_aux n_mo²"
)]
#[debug_requires(
    eq!(product.0.len(), directions.0.len()) && eq!(product.1.len(), directions.1.len()),
    "the product's ḣ̄ and Λ̇ are a direction's ḣ and Ḃ"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "qd_adjoint's, the directions, the second walk and the product"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the checks, the held head, the base adjoint with its pairs kept, the tangent and the sweeps, in order"
)]
#[allow(
    clippy::type_complexity,
    reason = "the two walks' closures, their arguments spelled out once"
)]
#[track_caller]
pub fn qd_adjoint_tangent<H, T, R>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    integrals: (Part<'_, f64>, Part<'_, f64>),
    strings: (&DeviceStringSet, &DeviceStringSet),
    vectors: &impl DeviceSlice<f64>,
    directions: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
    (walk, mut hvp): (
        impl FnOnce(
            &QdBuilt<'_>,
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Handoff<'_>,
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
        impl FnMut(
            &QdBuilt<'_>,
            &QdBuilt<'_>,
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Handoff<'_>,
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<R>,
    ),
    buffers: (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    adjoint: (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    product: (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(QdAdjoint<T>, Vec<R>, Vec<f64>)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let (h_dot, b_dot, c_dot, w_dot) = directions;
    let s = Shape::of(f);
    let (m, q, a) = (s.m(), s.q, s.a);
    let n = weights.len();
    let n_det = strings.0.strings().len() * strings.1.strings().len();
    let (m2, bq, ny) = (m * m, m * m * q, n * n_det);
    let count = h_dot.len() / m2;
    let (value, tangents, bars, bar_dot) = buffers;
    let (h_t, lambda_t, y_t) = product;
    let held = qd_held_len(&s, n, n_det);
    if n == 0
        || vectors.len() != ny
        || adjoint.2.len() != ny
        || y_t.len() != count * ny
        || scratch.len() < held
    {
        return Err(Error::config(format!(
            "{QD_WHO}: {n} roots of {n_det} determinants take vectors and ȳ of {ny} doubles, ẏ \
             of {} for {count} directions and a scratch of at least {held}; given {}, {}, {} and \
             {}",
            count * ny,
            vectors.len(),
            adjoint.2.len(),
            y_t.len(),
            scratch.len()
        )));
    }
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let n_det32 = i32::try_from(n_det).map_err(|_| {
        Error::config(format!(
            "{QD_WHO}: {n_det} determinants are past the BLAS's 32-bit dispatch"
        ))
    })?;
    let (pairs, tl) = (n * (n - 1), transition_len(a));

    let (mut head, mut work) = split_at_mut(scratch, held);
    let (mut fixed_pairs, mut rest) = split_at_mut(&mut head, pairs * tl);
    let (mut pairs_dot, mut rest) = split_at_mut(&mut rest, pairs * tl);
    let (zero_dm3, mut rest) = split_at_mut(&mut rest, a.pow(6));
    let (y0, mut rest) = split_at_mut(&mut rest, n_det);
    let (y1, mut rest) = split_at_mut(&mut rest, n_det);
    let (moved, mut rest) = split_at_mut(&mut rest, n_det);
    let (eri0, mut rest) = split_at_mut(&mut rest, a.pow(4));
    let (eri1, mut norm) = split_at_mut(&mut rest, a.pow(4));

    // Each ċ_r's polarization step, 1 / ‖ċ_r‖, none where ċ_r is zero.
    #[allow(clippy::disallowed_methods, reason = "a step a root and direction")]
    let mut steps = Vec::with_capacity(count * n);
    for k in 0..count * n {
        let cd = part(&c_dot, k * n_det, n_det);
        // Not fb_recipes::dot: the BLAS's gemv sums in its own order, so it rounds otherwise.
        gpu.gemv(OP_T, n_det32, 1, 1.0, &cd, n_det32, &cd, 0.0, &mut norm)?;
        let squared = read(gpu, host, &norm)?[0];
        steps.push((squared > 0.0).then(|| 1.0 / squared.sqrt()));
    }
    let mut spares = Spares {
        zero_dm3,
        y: [y0, y1],
        eri: [eri0, eri1],
        moved,
    };

    // The base point's adjoint, its bars Ē kept, and each ordered pair's
    // transition bars as the walk hands them over.
    let (arrays, _) = qd_adjoint::arrays_len(f, n);
    let base = {
        let kept = &mut fixed_pairs;
        qd_adjoint(
            gpu,
            f,
            weights,
            integrals,
            strings,
            // The Hessian's callers do not carry the roots' parity yet: none.
            (vectors, Parity::None),
            |qd: &QdBuilt<'_>,
             bars: &mut [EnergyBars<'_>],
             lambda: (&mut PartMut<'_, f64>, usize),
             transition: &mut Handoff<'_>,
             host: &mut Option<H>,
             scratch: &mut PartMut<'_, f64>| {
                let mut keep = |bra: usize, ket: usize, got: [Part<'_, f64>; 3]| -> Status {
                    keep_pair(gpu, (n, bra, ket), got, &mut *kept)?;
                    transition(bra, ket, got)
                };
                walk(qd, bars, lambda, &mut keep, host, scratch)
            },
            (&mut part_mut(value, 0, arrays), &mut *bars),
            adjoint,
            host,
            &mut work,
        )?
    };

    // The builders' value and every direction's tangent, and Ē's
    // transition bars folded by the traces' adjoint.
    let (x, dots) = qd_builders_tangent(
        gpu,
        f,
        weights,
        integrals,
        strings,
        vectors,
        (h_dot, b_dot, c_dot),
        w_dot,
        (value, tangents),
        host,
        &mut work,
    )?;
    let values = x.qd.pairs();
    let gammas = (0..n)
        .map(|r| read(gpu, host, &values[r * n + r].dm1))
        .collect::<Result<Vec<_>>>()?;
    let delta = x.qd.built.get(F::DeltaA);
    for (k, (bra, ket)) in off_diagonal(n).enumerate() {
        fold(
            gpu,
            (a, f.electrons),
            delta,
            &values[bra * n + ket],
            &mut part_mut(&mut fixed_pairs, k * tl, tl),
            &mut work,
        )?;
    }
    let total = f.arrays_len();
    let fixed = Built {
        shape: s,
        arrays: part(&*bars, 0, total),
        epsilon: Vec::new(),
    };
    let fixed_own = part(&*bars, total, n * own_len(a));
    gpu.stream().zero(&mut spares.zero_dm3)?;

    #[allow(clippy::disallowed_methods, reason = "a report a direction")]
    let mut reports = Vec::with_capacity(count);
    #[allow(clippy::disallowed_methods, reason = "ṗ, n numbers a direction")]
    let mut p_dot = Vec::with_capacity(count * n);
    for (k, dot) in dots.iter().enumerate() {
        let mut h_k = part_mut(h_t, k * m2, m2);
        let mut lambda_k = part_mut(lambda_t, k * bq, bq);
        let mut y_k = part_mut(y_t, k * ny, ny);
        let (report, p_k) = qd_sweep(
            gpu,
            f,
            (weights, w_dot.map(|w| &w[k * n..(k + 1) * n])),
            (&base.gamma_bar, &gammas),
            (strings, vectors),
            (&x.qd, &dot.qd),
            (&fixed, fixed_own, part(&fixed_pairs, 0, pairs * tl)),
            &mut hvp,
            (bar_dot, &mut pairs_dot),
            (&mut h_k, &mut lambda_k, &mut y_k),
            (
                &mut spares,
                &steps[k * n..(k + 1) * n],
                part(&c_dot, k * ny, ny),
            ),
            host,
            &mut work,
        )?;
        reports.push(report);
        p_dot.extend(p_k);
    }
    Ok((base, reports, p_dot))
}

/// The transition bars `got` (dm1, dm2 and dm3) of the ordered pair
/// `(bra, ket)` of `n` roots copied into its run of `store`, the pairs in
/// [`off_diagonal`]'s order, [`transition_len`] doubles each.
fn keep_pair(
    gpu: &GpuResources,
    (n, bra, ket): (usize, usize, usize),
    got: [Part<'_, f64>; 3],
    store: &mut PartMut<'_, f64>,
) -> Status {
    let len: usize = got.iter().map(DeviceSlice::len).sum();
    let k = bra * (n - 1) + ket - usize::from(ket > bra);
    let mut at = k * len;
    for g in got {
        gpu.stream()
            .copy_device(&mut part_mut(store, at, g.len()), &g)?;
        at += g.len();
    }
    Ok(())
}

/// One ordered pair's transition bars in `slot` (dm1, dm2, dm3) folded
/// into its dm3 bar by the traces' adjoint over the pair's inputs
/// `values`, as [`qd_adjoint()`]'s hand-off folds them.
fn fold(
    gpu: &GpuResources,
    (a, electrons): (usize, usize),
    delta: Part<'_, f64>,
    values: &EnergyInputs<'_>,
    slot: &mut PartMut<'_, f64>,
    work: &mut PartMut<'_, f64>,
) -> Status {
    let (dm1, mut rest) = split_at_mut(slot, a * a);
    let (mut dm2, mut dm3) = split_at_mut(&mut rest, a.pow(4));
    traces_adjoint(
        gpu,
        (a, 1.0 / electrons as f64),
        delta,
        (values.dm2, values.dm3),
        part(&dm1, 0, a * a),
        &mut dm2,
        &mut dm3,
        work,
    )
}

/// `onto += from`, both `from.len()` long.
fn add_onto(
    gpu: &GpuResources,
    from: &impl DeviceSlice<f64>,
    onto: &mut impl DeviceSliceMut<f64>,
) -> Status {
    fb_recipes::axpy(gpu, 1.0, from, &mut part_mut(onto, 0, from.len()))
}

/// The tangent of [`qd_adjoint::uniform_pair_fold`] (the module's "The QD
/// body", the uniform pairs) at its point, `vectors` (c_I, c_J) of the
/// swap `parity`, `eri`, `delta` and (I, J)'s transition `dm3`, and the
/// bars `bars` (I, J)'s dm3, f3ca and f3ac then (J, I)'s, along
/// `vectors_dot`, `eri`'s and `dm3`'s tangents `dot` and the bars'
/// tangents `bars_dot`, laid as the fold takes them: ẏ_I, ẏ_J and (tu|vw)'s
/// bar's tangent added onto `onto`. `bars` is read; `bars_dot`'s (I, J)
/// three and (J, I)'s dm3 bar are consumed, as the fold consumes its bars.
/// `scratch` holds `5 n_act⁶` doubles beyond
/// [`qd_adjoint::uniform_pair_fold_scratch`]'s. Enqueue-only.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for `scratch` under its
/// need; a copy's, a zero's, the reversals' and `trans_rdm3_f3_adjoint`'s
/// failures.
#[debug_requires(
    eq!(eri.len(), f.counts.act.pow(4))
        && eq!(delta.len(), f.counts.act.pow(2))
        && eq!(dm3.len(), f.counts.act.pow(6))
        && eq!(dot.0.len(), f.counts.act.pow(4))
        && eq!(dot.1.len(), f.counts.act.pow(6)),
    "eri and its tangent are n_act⁴, delta n_act², dm3 and its tangent n_act⁶"
)]
#[debug_requires(
    bars.iter().all(|b| b.len() == f.counts.act.pow(6))
        && bars_dot.0.iter().all(|b| b.len() == f.counts.act.pow(6))
        && eq!(bars_dot.1.0.len(), f.counts.act.pow(6))
        && eq!(bars_dot.1.1.len(), f.counts.act.pow(6))
        && eq!(bars_dot.1.2.len(), f.counts.act.pow(6)),
    "both orders' bars and their tangents are n_act⁶"
)]
#[debug_requires(
    eq!(vectors_dot.0.len(), vectors.0.len())
        && eq!(vectors_dot.1.len(), vectors.1.len())
        && eq!(onto.0.len(), vectors.0.len())
        && eq!(onto.1.len(), vectors.1.len())
        && eq!(onto.2.len(), f.counts.act.pow(4)),
    "the vectors' tangents and bars are theirs and (tu|vw)'s n_act⁴"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the fold's arguments beside the point's and the bars' tangents"
)]
#[allow(
    clippy::type_complexity,
    reason = "the fold's, (J, I)'s consumed dm3 bar beside its two read f3 bars"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the point's folded bars, then Jᵀ Ė, then J̇ᵀ Ē's three products, in order"
)]
#[track_caller]
pub fn uniform_pair_fold_tangent(
    gpu: &GpuResources,
    f: &Functional,
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vectors, vectors_dot, parity): (
        (Part<'_, f64>, Part<'_, f64>),
        (Part<'_, f64>, Part<'_, f64>),
        Parity,
    ),
    (eri, delta, dm3): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    dot: (Part<'_, f64>, Part<'_, f64>),
    bars: [Part<'_, f64>; 6],
    bars_dot: (
        [&mut PartMut<'_, f64>; 3],
        (&mut PartMut<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    ),
    onto: (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    scratch: &mut PartMut<'_, f64>,
) -> Status {
    let ((bra, ket), (bra_dot, ket_dot)) = (vectors, vectors_dot);
    let (eri_dot, dm3_dot) = dot;
    let a = f.counts.act;
    let (a4, a6) = (a.pow(4), a.pow(6));
    let n_det = strings.0.strings().len() * strings.1.strings().len();
    let need = 5 * a6 + qd_adjoint::uniform_pair_fold_scratch(f, n_det, parity)?;
    if scratch.len() < need {
        return Err(Error::config(format!(
            "nevpt2 uniform pair fold's tangent: its scratch is {} doubles, under the {need} it \
             takes",
            scratch.len()
        )));
    }
    let (bra_out, ket_out, eri_out) = onto;
    let stream = gpu.stream();
    let (mut m3, mut rest) = split_at_mut(scratch, a6);
    let (mut mca, mut rest) = split_at_mut(&mut rest, a6);
    let (mut mac, mut rest) = split_at_mut(&mut rest, a6);
    let (mut t1, mut rest) = split_at_mut(&mut rest, a6);
    let (mut t2, mut work) = split_at_mut(&mut rest, a6);

    // The point's folded bars, as the fold folds them, (tu|vw)'s dropped.
    for (to, from) in [
        (&mut m3, bars[0]),
        (&mut mca, bars[1]),
        (&mut mac, bars[2]),
        (&mut t1, bars[3]),
    ] {
        stream.copy_device(to, &from)?;
    }
    reversed_f3_adjoint(
        gpu,
        a,
        (eri, delta),
        dm3,
        (bars[4], bars[5]),
        (
            &mut part_mut(&mut t2, 0, a4),
            &mut whole(&mut m3),
            &mut whole(&mut mca),
            &mut whole(&mut mac),
        ),
        &mut work,
    )?;
    reverse_dm3_onto(gpu, a, &mut t1, &mut t2, &mut m3)?;

    // Jᵀ Ė, the fold's at the point; then the reversal's adjoint at (tu|vw)'s
    // and dm3's tangents over the point's (J, I) f3 bars, its f3 rows'
    // constant share dropped into t1 and t2.
    let ([d3, dca, dac], (o3, oca, oac)) = bars_dot;
    let mut eri_bar = part_mut(eri_out, 0, a4);
    reversed_f3_adjoint(
        gpu,
        a,
        (eri, delta),
        dm3,
        (oca, oac),
        (
            &mut whole(&mut eri_bar),
            &mut whole(d3),
            &mut whole(dca),
            &mut whole(dac),
        ),
        &mut work,
    )?;
    reversed_f3_adjoint(
        gpu,
        a,
        (eri_dot, delta),
        dm3_dot,
        (bars[4], bars[5]),
        (
            &mut whole(&mut eri_bar),
            &mut whole(d3),
            &mut whole(&mut t1),
            &mut whole(&mut t2),
        ),
        &mut work,
    )?;
    reverse_dm3_onto(gpu, a, o3, &mut t1, d3)?;

    let (mut y_bra, mut rest) = split_at_mut(&mut work, n_det);
    let (mut y_ket, mut rest) = split_at_mut(&mut rest, n_det);
    let (mut eri_one, mut tile) = split_at_mut(&mut rest, a4);
    let mut tile = tile_of(f.tile_bytes, &mut tile, n_det, |w| {
        rdm3_adjoint_scratch_len(a, n_det, w, parity, true)
    });
    // Jᵀ Ė through the bra/ket adjoint at the point, all three bars kept.
    trans_rdm3_f3_adjoint(
        gpu,
        strings,
        (&bra, &ket),
        (parity, parity),
        &eri,
        &*d3,
        (part(dca, 0, a6), part(dac, 0, a6), Some(dm3)),
        (&mut y_bra, &mut y_ket),
        &mut eri_one,
        &mut tile,
    )?;
    add_onto(gpu, &y_bra, bra_out)?;
    add_onto(gpu, &y_ket, ket_out)?;
    add_onto(gpu, &eri_one, &mut eri_bar)?;
    // J̇ᵀ Ē, bilinear in (bra, ket): at (ċ_I, c_J) the ket's bar and
    // (tu|vw)'s are the tangent's share, the bra's the point's; at
    // (c_I, ċ_J) the bra's and (tu|vw)'s.
    let f3_bars = (part(&mca, 0, a6), part(&mac, 0, a6));
    for (moved_bra, (b, k)) in [(true, (bra_dot, ket)), (false, (bra, ket_dot))] {
        trans_rdm3_f3_adjoint(
            gpu,
            strings,
            (&b, &k),
            (parity, parity),
            &eri,
            &m3,
            (f3_bars.0, f3_bars.1, None),
            (&mut y_bra, &mut y_ket),
            &mut eri_one,
            &mut tile,
        )?;
        if moved_bra {
            add_onto(gpu, &y_ket, ket_out)?;
        } else {
            add_onto(gpu, &y_bra, bra_out)?;
        }
        add_onto(gpu, &eri_one, &mut eri_bar)?;
    }
    // and at (tu|vw)'s tangent, dm3's bar zero: the vectors' bars are
    // linear in (tu|vw) through the f3s alone; its (tu|vw) bar is blind to
    // (tu|vw), dropped.
    stream.zero(&mut t1)?;
    trans_rdm3_f3_adjoint(
        gpu,
        strings,
        (&bra, &ket),
        (parity, parity),
        &eri_dot,
        &t1,
        (f3_bars.0, f3_bars.1, Some(dm3)),
        (&mut y_bra, &mut y_ket),
        &mut eri_one,
        &mut tile,
    )?;
    add_onto(gpu, &y_bra, bra_out)?;
    add_onto(gpu, &y_ket, ket_out)
}

/// One direction's QD sweep (the module's "The QD body"): the pair walk's
/// second order onto Ė in `bar_dot` and Λ̇, each pair's transition bars'
/// tangent kept in `pairs_dot`; each pair's Ė folded and onto ẏ_bra and
/// ẏ_ket at the roots, and Ē's at the direction's (ċ_bra, ċ_ket); the
/// frame and the table but the traces backwards; each root's own RDM
/// step, as [`sweep`]'s at its root with w_r γ̄_SA's tangent onto its dm1
/// bar first; then the integrals, into `(h_k, lambda_k, y_k)`.
#[allow(
    clippy::too_many_arguments,
    reason = "the weights, the strings and the roots, the arrays, Ē, the walk, Ė, the product, the spares, the host end and the work"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the walk, the pairs, the frame and the table, the roots' own, then the integrals, in order"
)]
#[allow(
    clippy::type_complexity,
    reason = "the second walk's closure, as qd_adjoint_tangent takes it"
)]
fn qd_sweep<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, R>(
    gpu: &GpuResources,
    f: &Functional,
    (weights, w_dot): (&[f64], Option<&[f64]>),
    (gamma_bar, gammas): (&[f64], &[Vec<f64>]),
    (strings, vectors): ((&DeviceStringSet, &DeviceStringSet), &impl DeviceSlice<f64>),
    (x, dot): (&QdBuilt<'_>, &QdBuilt<'_>),
    (fixed, fixed_own, fixed_pairs): (&Built<'_>, Part<'_, f64>, Part<'_, f64>),
    hvp: &mut impl FnMut(
        &QdBuilt<'_>,
        &QdBuilt<'_>,
        &mut [EnergyBars<'_>],
        (&mut PartMut<'_, f64>, usize),
        &mut Handoff<'_>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<R>,
    (bar_dot, pairs_dot): (&mut impl DeviceSliceMut<f64>, &mut PartMut<'_, f64>),
    (h_k, lambda_k, y_k): (
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
    ),
    (spares, steps, cd): (&mut Spares<'_>, &[Option<f64>], Part<'_, f64>),
    host: &mut Option<H>,
    work: &mut PartMut<'_, f64>,
) -> Result<(R, Vec<f64>)> {
    let s = x.built.shape;
    let a = s.a;
    let (a2, a4, a6) = (a * a, a.pow(4), a.pow(6));
    let n = weights.len();
    let n_det = vectors.len() / n;
    let tl = transition_len(a);
    let stream = gpu.stream();
    stream.zero(h_k)?;
    stream.zero(lambda_k)?;
    stream.zero(y_k)?;
    let (_, bars_len) = qd_adjoint::arrays_len(f, n);
    let mut bars = part_mut(bar_dot, 0, bars_len);
    stream.zero(&mut bars)?;
    let c = |r: usize| part(vectors, r * n_det, n_det);
    let u = |r: usize| part(&cd, r * n_det, n_det);
    let x_pairs = x.pairs();
    let delta = x.built.get(F::DeltaA);
    let lens: Vec<usize> = s
        .lens()
        .into_iter()
        .chain((0..n).flat_map(|_| [a2, a4, a6, a6, a6, 0, 0, 0, 0, 0]))
        .collect();
    crate::cut(
        bars,
        &lens,
        Vec::new(),
        |runs: &mut [PartMut<'_, f64>]| {
            let (shared, owns) = runs.split_at_mut(Field::ALL.len());

            // The pair walk's second order onto Ė, each root's own RDMs' on
            // its set and the shared fields' on root 0's, onto Λ̇, and each
            // pair's transition bars' tangent kept.
            #[allow(
                clippy::disallowed_macros,
                reason = "the orbital energies' bars' tangents, a double an orbital"
            )]
            let (mut e_core, mut e_virt) = (vec![0.0; s.c], vec![0.0; s.v]);
            let report = {
                let [
                    ..,
                    h2e_b,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    h1e_b,
                    sr_b,
                    _,
                    _,
                    _,
                    _,
                    si_b,
                    sir_b,
                ] = <&mut [PartMut<'_, f64>; 27]>::try_from(&mut *shared).map_err(|_| {
                    Error::config(format!("{QD_WHO}: the shared bars are not laid out"))
                })?;
                let mut first = Some([h1e_b, h2e_b, sr_b, si_b, sir_b].map(|b| whole(b)));
                let mut energies = Some((&mut e_core[..], &mut e_virt[..]));
                let mut energy_bars = owns
                    .chunks_mut(10)
                    .map(|chunk| {
                        let [dm1, dm2, dm3, f3ca, f3ac, x1, x2, x3, x4, x5] =
                            <&mut [PartMut<'_, f64>; 10]>::try_from(chunk).map_err(|_| {
                                Error::config(format!("{QD_WHO}: a root's bars are not laid out"))
                            })?;
                        let [h1e, h2e, h1e_v_sr, h1e_v_si, h1e_v_sir] = first
                            .take()
                            .unwrap_or_else(|| [x1, x2, x3, x4, x5].map(|b| whole(b)));
                        let (e_core, e_virt): (&mut [f64], &mut [f64]) =
                            energies.take().unwrap_or((&mut [], &mut []));
                        Ok(EnergyBars {
                            h1e,
                            h2e,
                            h1e_v_sr,
                            h1e_v_si,
                            h1e_v_sir,
                            dm1: whole(dm1),
                            dm2: whole(dm2),
                            dm3: whole(dm3),
                            f3ca: whole(f3ca),
                            f3ac: whole(f3ac),
                            e_core,
                            e_virt,
                        })
                    })
                    .collect::<Result<Vec<EnergyBars<'_>>>>()?;
                let mut keep = |bra: usize, ket: usize, got: [Part<'_, f64>; 3]| -> Status {
                    keep_pair(gpu, (n, bra, ket), got, &mut *pairs_dot)
                };
                hvp(
                    x,
                    dot,
                    &mut energy_bars,
                    (lambda_k, 0),
                    &mut keep,
                    host,
                    work,
                )?
            };

            // Each pair: Ė folded and through the bra/ket adjoint at the roots
            // onto ẏ_bra and ẏ_ket, Jᵀ Ė; and Ē's at the direction's
            // (ċ_bra, ċ_ket), J̇ᵀ Ē, bilinear in (bra, ket), so one call is
            // both roots' tangent.
            let Spares { y: [y0, y1], .. } = &mut *spares;
            let moves = steps.iter().any(Option::is_some);
            for (k, (bra, ket)) in off_diagonal(n).enumerate() {
                let mut slot = part_mut(pairs_dot, k * tl, tl);
                fold(
                    gpu,
                    (a, f.electrons),
                    delta,
                    &x_pairs[bra * n + ket],
                    &mut slot,
                    work,
                )?;
                let tile = |w| rdm3_adjoint_scratch_len(a, n_det, w, Parity::None, false);
                let at = [
                    Some((c(bra), c(ket), part(&slot, a2 + a4, a6))),
                    moves.then(|| (u(bra), u(ket), part(&fixed_pairs, k * tl + a2 + a4, a6))),
                ];
                for (bra_v, ket_v, dm3_bar) in at.into_iter().flatten() {
                    trans_rdm3_adjoint(
                        gpu,
                        strings,
                        (&bra_v, &ket_v),
                        (Parity::None, Parity::None),
                        &dm3_bar,
                        (&mut *y0, &mut *y1),
                        &mut tile_of(f.tile_bytes, work, n_det, tile),
                    )?;
                    add_onto(gpu, &*y0, &mut part_mut(y_k, bra * n_det, n_det))?;
                    add_onto(gpu, &*y1, &mut part_mut(y_k, ket * n_det, n_det))?;
                }
            }

            let p_dot = qd_roots_back(
                gpu,
                f,
                (weights, w_dot),
                (gamma_bar, gammas),
                (strings, vectors, cd),
                (x, dot),
                (fixed, fixed_own),
                (shared, owns),
                (e_core, e_virt),
                (h_k, lambda_k, y_k),
                (&mut *spares, steps),
                host,
                work,
            )?;
            Ok((report, p_dot))
        },
    )
}

/// The doubles of the uniform walk's pair bars over `a` active orbitals
/// and `roots` roots, [`uniform_bars_lens`]' runs.
fn uniform_bars_len(a: usize, roots: usize) -> usize {
    uniform_bars_lens(a, roots).iter().sum()
}

/// The runs of the uniform walk's pair bars, laid as
/// [`qd_adjoint::qd_adjoint_uniform_streamed`] lays them: each ordered
/// pair's h1eff, h2e, three empty `h1e_v` runs (a pair's are root 0's),
/// dm1, dm2, dm3, f3ca and f3ac, the pairs in [`off_diagonal`]'s order,
/// then every root's but the first's h1eff and h2e, which a root's own
/// set does not hold.
fn uniform_bars_lens(a: usize, roots: usize) -> Vec<usize> {
    let (a2, a4, a6) = (a * a, a.pow(4), a.pow(6));
    (0..roots * roots.saturating_sub(1))
        .flat_map(|_| [a2, a4, 0, 0, 0, a2, a4, a6, a6, a6])
        .chain((1..roots).flat_map(|_| [a2, a4]))
        .collect()
}

/// The held head of [`qd_uniform_adjoint_tangent`]: every ordered pair's
/// f3s at the point, two sets of the uniform pair bars (Ē's, kept, and a
/// direction's Ė), the pairs' share of ȳ, (tu|vw)'s bar, and
/// [`Functional::adjoint_tangent_scratch`]'s spares.
fn qd_uniform_held_len(s: &Shape, roots: usize, n_det: usize) -> usize {
    let a = s.a;
    2 * roots * roots.saturating_sub(1) * a.pow(6)
        + 2 * uniform_bars_len(a, roots)
        + roots * n_det
        + a.pow(4)
        + spares_len(s, n_det)
}

/// The uniform walk's n × n bar sets over each root's own `own` (root 0's
/// with the shared fields') and the pair bars `runs`
/// ([`uniform_bars_lens`]'): set (r, r) root r's own, its h1eff and h2e
/// past root 0 the runs' tail's; set (r, s) the pair's runs.
fn uniform_sets<'s>(
    own: &'s mut [EnergyBars<'_>],
    runs: &'s mut [PartMut<'_, f64>],
) -> Result<Vec<EnergyBars<'s>>> {
    let n = own.len();
    let laid = || Error::config(format!("{UNIFORM_WHO}: the pairs' bars are not laid out"));
    let (pairs, extra) = runs.split_at_mut(n * n.saturating_sub(1) * 10);
    let mut chunks = pairs.chunks_mut(10);
    let mut extras = extra.chunks_mut(2);
    let mut own = own.iter_mut();
    #[allow(clippy::disallowed_methods, reason = "a bar set a pair, n² of them")]
    let mut sets = Vec::with_capacity(n * n);
    for at in 0..n * n {
        if at % (n + 1) == 0 {
            let b = own.next().ok_or_else(laid)?;
            let (h1e, h2e) = match at {
                0 => (whole(&mut b.h1e), whole(&mut b.h2e)),
                _ => {
                    let [h1e, h2e] =
                        <&mut [PartMut<'_, f64>; 2]>::try_from(extras.next().ok_or_else(laid)?)
                            .map_err(|_| laid())?;
                    (whole(h1e), whole(h2e))
                }
            };
            sets.push(EnergyBars {
                h1e,
                h2e,
                h1e_v_sr: whole(&mut b.h1e_v_sr),
                h1e_v_si: whole(&mut b.h1e_v_si),
                h1e_v_sir: whole(&mut b.h1e_v_sir),
                dm1: whole(&mut b.dm1),
                dm2: whole(&mut b.dm2),
                dm3: whole(&mut b.dm3),
                f3ca: whole(&mut b.f3ca),
                f3ac: whole(&mut b.f3ac),
                e_core: &mut b.e_core[..],
                e_virt: &mut b.e_virt[..],
            });
        } else {
            let [h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac] =
                <&mut [PartMut<'_, f64>; 10]>::try_from(chunks.next().ok_or_else(laid)?)
                    .map_err(|_| laid())?;
            sets.push(EnergyBars {
                h1e: whole(h1e),
                h2e: whole(h2e),
                h1e_v_sr: whole(sr),
                h1e_v_si: whole(si),
                h1e_v_sir: whole(sir),
                dm1: whole(dm1),
                dm2: whole(dm2),
                dm3: whole(dm3),
                f3ca: whole(f3ca),
                f3ac: whole(f3ac),
                e_core: &mut [],
                e_virt: &mut [],
            });
        }
    }
    Ok(sets)
}

/// The pair bars `runs` of `n` roots after a uniform walk: every pair's
/// and every other root's h1eff and h2e bars added onto `onto`, then each
/// pair's dm1 and dm2 bars folded into its dm3's by the traces' adjoint at
/// the pair's `values`.
fn uniform_gathered(
    gpu: &GpuResources,
    (a, electrons): (usize, usize),
    (delta, values): (Part<'_, f64>, &[EnergyInputs<'_>]),
    runs: &mut [PartMut<'_, f64>],
    onto: (&mut PartMut<'_, f64>, &mut PartMut<'_, f64>),
    work: &mut PartMut<'_, f64>,
) -> Status {
    let n = values.len().isqrt();
    let (h1e, h2e) = onto;
    let (pairs, extra) = runs.split_at_mut(n * n.saturating_sub(1) * 10);
    for (one, two) in
        (pairs.chunks(10).map(|c| (&c[0], &c[1]))).chain(extra.chunks(2).map(|c| (&c[0], &c[1])))
    {
        add_onto(gpu, one, h1e)?;
        add_onto(gpu, two, h2e)?;
    }
    for ((bra, ket), chunk) in off_diagonal(n).zip(pairs.chunks_mut(10)) {
        let [.., dm1, dm2, dm3, _, _] = <&mut [PartMut<'_, f64>; 10]>::try_from(chunk)
            .map_err(|_| Error::config(format!("{UNIFORM_WHO}: a pair's bars are not laid out")))?;
        let at = &values[bra * n + ket];
        traces_adjoint(
            gpu,
            (a, 1.0 / electrons as f64),
            delta,
            (at.dm2, at.dm3),
            part(dm1, 0, a * a),
            dm2,
            dm3,
            work,
        )?;
    }
    Ok(())
}

/// The ordered pairs' runs (dm3, f3ca, f3ac) of the unordered pair
/// (bra, ket), bra < ket, of `n` roots in `runs`: (bra, ket)'s then
/// (ket, bra)'s.
#[allow(
    clippy::type_complexity,
    reason = "both orders' three runs, the first's and the second's dm3 written"
)]
fn uniform_pair_runs<'r, 'x>(
    runs: &'r mut [PartMut<'x, f64>],
    n: usize,
    (bra, ket): (usize, usize),
) -> Result<([&'r mut PartMut<'x, f64>; 3], [&'r mut PartMut<'x, f64>; 3])> {
    let index = |i: usize, j: usize| i * (n - 1) + j - usize::from(j > i);
    let (lo, hi) = (index(bra, ket), index(ket, bra));
    let laid = || Error::config(format!("{UNIFORM_WHO}: a pair's bars are not laid out"));
    let (front, back) = runs.split_at_mut(hi * 10);
    let [.., m3, mca, mac] =
        <&mut [PartMut<'_, f64>; 10]>::try_from(&mut front[lo * 10..lo * 10 + 10])
            .map_err(|_| laid())?;
    let [.., o3, oca, oac] =
        <&mut [PartMut<'_, f64>; 10]>::try_from(&mut back[..10]).map_err(|_| laid())?;
    Ok(([m3, mca, mac], [o3, oca, oac]))
}

/// [`qd_uniform_adjoint_tangent`]'s name in its errors.
const UNIFORM_WHO: &str = "nevpt2::qd_uniform_adjoint_tangent";

/// The `(device, pinned)` doubles of scratch [`qd_uniform_adjoint_tangent`]
/// takes over `roots` roots of `n_det` determinants each, `walks` the
/// more of the uniform walk backwards' and of its second order's: a held
/// head (every ordered pair's f3s at the point, the uniform pair bars of
/// Ē and of a direction's Ė, the pairs' share of ȳ and the integrals'
/// bar they collect, and [`Functional::adjoint_tangent_scratch`]'s spares)
/// and the most of [`Functional::tangent_scratch`]'s, of
/// [`qd_adjoint::adjoint_scratch`]'s at the walks' with the pairs' f3s and
/// fold beside them, and of [`uniform_pair_fold_tangent`]'s; pinned, the
/// more of theirs.
///
/// ```
/// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mcscf::nevpt2::hessian_product::qd_uniform_adjoint_tangent_scratch;
/// use fb_mcscf::nevpt2::integrals::Counts;
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
///     frozen: 0,
///     electrons: 4,
///     tile_bytes: TILE_BYTES,
/// };
/// let one = qd_uniform_adjoint_tangent_scratch(&f, 1, 36, (1 << 20, 64)).unwrap();
/// let two = qd_uniform_adjoint_tangent_scratch(&f, 2, 36, (1 << 20, 64)).unwrap();
/// // Two roots hold two ordered pairs' f3s and their bars twice, root 1's
/// // h1eff and h2e bars twice and its share of ȳ.
/// let (a2, a4, a6) = (16, 256, 4usize.pow(6));
/// assert_eq!(two.0 - one.0, 4 * a6 + 2 * (2 * (2 * (a2 + a4) + 3 * a6) + a2 + a4) + 36);
/// ```
///
/// # Errors
/// [`Functional::tangent_scratch`]'s, [`qd_adjoint::adjoint_scratch`]'s and
/// [`qd_adjoint::uniform_pair_fold_scratch`]'s.
pub fn qd_uniform_adjoint_tangent_scratch(
    f: &Functional,
    roots: usize,
    n_det: usize,
    walks: (usize, usize),
) -> Result<(usize, usize)> {
    let a6 = f.counts.act.pow(6);
    let (td, tp) = f.tangent_scratch(n_det)?;
    let fold = qd_adjoint::uniform_pair_fold_scratch(f, n_det, Parity::None)?;
    let room = walks.0.max(4 * a6 + fold).max(td);
    let (ad, ap) = qd_adjoint::adjoint_scratch(f, n_det, (room, walks.1))?;
    Ok((
        qd_uniform_held_len(&Shape::of(f), roots, n_det) + td.max(ad).max(5 * a6 + fold),
        tp.max(ap),
    ))
}

/// [`qd_adjoint_tangent`] under the uniform perturber space (the module's
/// "The QD body", the uniform pairs): the tangent of
/// [`qd_adjoint::qd_adjoint_uniform_streamed`]'s h̄, Λ and every root's ȳ,
/// E\[W\]'s adjoint at `weights` over the uniform pairs, along each
/// direction at the point, its arguments, layouts and result
/// [`qd_adjoint_tangent`]'s but the walks', `value` and `tangents` holding
/// [`qd_uniform_outputs_len`] doubles a set.
///
/// First [`qd_adjoint()`] runs, its walk every ordered pair's f3s by
/// [`qd_adjoint::uniform_f3s`] and then `walks.0` over the n × n
/// [`QdBuilt::uniform_pairs`] and one [`EnergyBars`] a pair, laid as
/// [`qd_adjoint::qd_adjoint_uniform_streamed`] lays them, Ē's pair bars
/// kept, each pair's dm1 and dm2 bars in its dm3's, and each unordered
/// pair folded by [`qd_adjoint::uniform_pair_fold`]; then
/// [`qd_builders_tangent_uniform`] fills `value` and `tangents`; then per
/// direction `walks.1` takes the value's [`QdBuilt`] and uniform pairs and
/// the direction's and adds Ė onto n² sets laid the same way and Λ's
/// tangent onto Λ, and each unordered pair's Ė and Ē are taken through
/// [`uniform_pair_fold_tangent`] onto ẏ and (tu|vw)'s bar; the roots' own
/// steps and the integrals are [`qd_adjoint_tangent`]'s. The uniform walk
/// is [`qd_adjoint::pc_effective_hamiltonian_uniform_adjoint`], its second
/// order [`super::qd_hvp::pc_effective_hamiltonian_uniform_hvp`] over
/// `pc_adjoint::uniform_class_walk`'s base walks at the same point.
/// `scratch` and the host end hold [`qd_uniform_adjoint_tangent_scratch`]'s
/// at the walks'.
///
/// # Errors
/// [`qd_adjoint_tangent`]'s; [`qd_adjoint::uniform_f3s`]',
/// [`qd_builders_tangent_uniform`]'s, the folds' and their tangents'.
///
/// # Panics
/// [`qd_adjoint_tangent`]'s.
#[debug_requires(eq!(f.frozen, 0), "the tangent is all-electron")]
#[debug_requires(
    eq!(directions.0.len() % (f.n_mo() * f.n_mo()), 0),
    "ḣ is whole n_mo² directions"
)]
#[debug_requires(
    eq!(directions.1.len(), directions.0.len() * f.counts.aux),
    "Ḃ is n_aux n_mo² a direction"
)]
#[debug_requires(
    eq!(directions.2.len() * f.n_mo() * f.n_mo(), directions.0.len() * vectors.len()),
    "ċ is every root's vector a direction"
)]
#[debug_requires(
    eq!(
        directions.3.map_or(directions.0.len() * weights.len(), |w| w.len() * f.n_mo() * f.n_mo()),
        directions.0.len() * weights.len()
    ),
    "ẇ is one number a root and direction"
)]
#[debug_requires(
    le!(qd_uniform_outputs_len(f, weights.len()), buffers.0.len())
        && le!(
            directions.0.len() / (f.n_mo() * f.n_mo()) * qd_uniform_outputs_len(f, weights.len()),
            buffers.1.len()
        ),
    "value and tangents hold the outputs"
)]
#[debug_requires(
    le!(qd_adjoint::arrays_len(f, weights.len()).1, buffers.2.len())
        && le!(qd_adjoint::arrays_len(f, weights.len()).1, buffers.3.len()),
    "bars and bar_dot hold every bar"
)]
#[debug_requires(
    eq!(adjoint.0.len(), f.n_mo() * f.n_mo())
        && eq!(adjoint.1.len(), f.n_mo() * f.n_mo() * f.counts.aux),
    "h̄ is n_mo² and Λ n_aux n_mo²"
)]
#[debug_requires(
    eq!(product.0.len(), directions.0.len()) && eq!(product.1.len(), directions.1.len()),
    "the product's ḣ̄ and Λ̇ are a direction's ḣ and Ḃ"
)]
#[allow(clippy::too_many_arguments, reason = "qd_adjoint_tangent's")]
#[allow(
    clippy::too_many_lines,
    reason = "the checks, the held head, the base adjoint with its pairs folded, the tangent and the sweeps, in order"
)]
#[allow(
    clippy::type_complexity,
    reason = "the two walks' closures, their arguments spelled out once"
)]
#[track_caller]
pub fn qd_uniform_adjoint_tangent<H, T, R>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    integrals: (Part<'_, f64>, Part<'_, f64>),
    strings: (&DeviceStringSet, &DeviceStringSet),
    vectors: &impl DeviceSlice<f64>,
    directions: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
    (walk, mut hvp): (
        impl FnOnce(
            &QdBuilt<'_>,
            &[EnergyInputs<'_>],
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
        impl FnMut(
            (&QdBuilt<'_>, &[EnergyInputs<'_>]),
            (&QdBuilt<'_>, &[EnergyInputs<'_>]),
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<R>,
    ),
    buffers: (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    adjoint: (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    product: (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(QdAdjoint<T>, Vec<R>, Vec<f64>)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let (h_dot, b_dot, c_dot, w_dot) = directions;
    let s = Shape::of(f);
    let (m, q, a) = (s.m(), s.q, s.a);
    let n = weights.len();
    let n_det = strings.0.strings().len() * strings.1.strings().len();
    let (m2, bq, ny) = (m * m, m * m * q, n * n_det);
    let count = h_dot.len() / m2;
    let (value, tangents, bars, bar_dot) = buffers;
    let (h_t, lambda_t, y_t) = product;
    let (h_bar, lambda, y) = adjoint;
    let held = qd_uniform_held_len(&s, n, n_det);
    if n == 0
        || vectors.len() != ny
        || y.len() != ny
        || y_t.len() != count * ny
        || scratch.len() < held
    {
        return Err(Error::config(format!(
            "{UNIFORM_WHO}: {n} roots of {n_det} determinants take vectors and ȳ of {ny} \
             doubles, ẏ of {} for {count} directions and a scratch of at least {held}; given \
             {}, {}, {} and {}",
            count * ny,
            vectors.len(),
            y.len(),
            y_t.len(),
            scratch.len()
        )));
    }
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let n_det32 = i32::try_from(n_det).map_err(|_| {
        Error::config(format!(
            "{UNIFORM_WHO}: {n_det} determinants are past the BLAS's 32-bit dispatch"
        ))
    })?;
    let (a4, a6) = (a.pow(4), a.pow(6));
    let pairs = n * (n - 1);
    let ub = uniform_bars_len(a, n);

    let (mut head, mut work) = split_at_mut(scratch, held);
    let (mut f3s, mut rest) = split_at_mut(&mut head, 2 * pairs * a6);
    let (mut fixed_pairs, mut rest) = split_at_mut(&mut rest, ub);
    let (mut pairs_dot, mut rest) = split_at_mut(&mut rest, ub);
    let (mut y_pairs, mut rest) = split_at_mut(&mut rest, ny);
    let (mut eri_bar, mut rest) = split_at_mut(&mut rest, a4);
    let (zero_dm3, mut rest) = split_at_mut(&mut rest, a6);
    let (y0, mut rest) = split_at_mut(&mut rest, n_det);
    let (y1, mut rest) = split_at_mut(&mut rest, n_det);
    let (moved, mut rest) = split_at_mut(&mut rest, n_det);
    let (eri0, mut rest) = split_at_mut(&mut rest, a4);
    let (eri1, mut norm) = split_at_mut(&mut rest, a4);

    // Each ċ_r's polarization step, 1 / ‖ċ_r‖, none where ċ_r is zero.
    #[allow(clippy::disallowed_methods, reason = "a step a root and direction")]
    let mut steps = Vec::with_capacity(count * n);
    for k in 0..count * n {
        let cd = part(&c_dot, k * n_det, n_det);
        // Not fb_recipes::dot: the BLAS's gemv sums in its own order, so it rounds otherwise.
        gpu.gemv(OP_T, n_det32, 1, 1.0, &cd, n_det32, &cd, 0.0, &mut norm)?;
        let squared = read(gpu, host, &norm)?[0];
        steps.push((squared > 0.0).then(|| 1.0 / squared.sqrt()));
    }
    let mut spares = Spares {
        zero_dm3,
        y: [y0, y1],
        eri: [eri0, eri1],
        moved,
    };

    // The base point's adjoint over the uniform pairs: their f3s, the walk
    // onto n² bar sets, Ē's pair bars kept with their traces folded, and
    // each unordered pair's fold onto its roots' ȳ and (tu|vw)'s bar.
    let (arrays, _) = qd_adjoint::arrays_len(f, n);
    let lens = uniform_bars_lens(a, n);
    let base = qd_adjoint(
        gpu,
        f,
        weights,
        integrals,
        strings,
        // The Hessian's callers do not carry the roots' parity yet: none.
        (vectors, Parity::None),
        |qd: &QdBuilt<'_>,
         bars: &mut [EnergyBars<'_>],
         lambda: (&mut PartMut<'_, f64>, usize),
         _: &mut Handoff<'_>,
         host: &mut Option<H>,
         scratch: &mut PartMut<'_, f64>| {
            qd_adjoint::uniform_f3s(
                gpu,
                f,
                qd,
                strings,
                (vectors, Parity::None),
                &mut f3s,
                scratch,
            )?;
            let stream = gpu.stream();
            for run in [&mut fixed_pairs, &mut y_pairs, &mut eri_bar] {
                stream.zero(run)?;
            }
            let pairs = qd.uniform_pairs(&f3s);
            crate::cut(
                part_mut(&mut fixed_pairs, 0, ub),
                &lens,
                Vec::new(),
                |runs: &mut [PartMut<'_, f64>]| {
                    let walked = {
                        let mut sets = uniform_sets(bars, runs)?;
                        walk(qd, &pairs, &mut sets, lambda, host, scratch)?
                    };
                    let delta = qd.built.get(F::DeltaA);
                    let first = bars
                        .first_mut()
                        .ok_or_else(|| Error::config(format!("{UNIFORM_WHO}: no root's bars")))?;
                    uniform_gathered(
                        gpu,
                        (a, f.electrons),
                        (delta, &pairs),
                        runs,
                        (&mut first.h1e, &mut first.h2e),
                        scratch,
                    )?;
                    let eri = qd.built.get(F::Eri);
                    let c = |r: usize| part(vectors, r * n_det, n_det);
                    for (bra, ket) in off_diagonal(n).filter(|(i, j)| i < j) {
                        let (mine, theirs) = uniform_pair_runs(runs, n, (bra, ket))?;
                        // The fold consumes its dm3s' and f3 bars: it runs
                        // on copies, and Ē's stay for the directions.
                        let (mut t3, mut rest) = split_at_mut(scratch, a6);
                        let (mut tca, mut rest) = split_at_mut(&mut rest, a6);
                        let (mut tac, mut rest) = split_at_mut(&mut rest, a6);
                        let (mut o3, mut work) = split_at_mut(&mut rest, a6);
                        for (to, from) in [
                            (&mut t3, &*mine[0]),
                            (&mut tca, &*mine[1]),
                            (&mut tac, &*mine[2]),
                            (&mut o3, &*theirs[0]),
                        ] {
                            stream.copy_device(to, &part(from, 0, a6))?;
                        }
                        let (mut y_lo, mut y_hi) = split_at_mut(&mut y_pairs, ket * n_det);
                        qd_adjoint::uniform_pair_fold(
                            gpu,
                            f,
                            strings,
                            ((c(bra), c(ket)), Parity::None),
                            (eri, delta, pairs[bra * n + ket].dm3),
                            [&mut t3, &mut tca, &mut tac],
                            (&mut o3, part(&*theirs[1], 0, a6), part(&*theirs[2], 0, a6)),
                            (
                                &mut part_mut(&mut y_lo, bra * n_det, n_det),
                                &mut part_mut(&mut y_hi, 0, n_det),
                                &mut eri_bar,
                            ),
                            &mut work,
                        )?;
                    }
                    // (tu|vw)'s bar onto h2e's, h2e[t, u, v, w] = (tv|uw).
                    let swapped = Block::whole(&[a; 4]).permuted(&[0, 2, 1, 3]);
                    permute(
                        gpu,
                        1.0,
                        (&eri_bar, &swapped),
                        1.0,
                        (&mut first.h2e, &Block::whole(&[a; 4])),
                    )?;
                    Ok(walked)
                },
            )
        },
        (&mut part_mut(value, 0, arrays), &mut *bars),
        (&mut *h_bar, &mut *lambda, &mut *y),
        host,
        &mut work,
    )?;
    add_onto(gpu, &y_pairs, y)?;

    // The builders' value and every direction's tangent, the pairs' f3s
    // among them.
    let (x, dots) = qd_builders_tangent_uniform(
        gpu,
        f,
        weights,
        integrals,
        strings,
        vectors,
        (h_dot, b_dot, c_dot),
        w_dot,
        (value, tangents),
        host,
        &mut work,
    )?;
    let no_f3s = || Error::config(format!("{UNIFORM_WHO}: the uniform tangent gave no f3s"));
    let x_f3s = x.f3s.ok_or_else(no_f3s)?;
    let x_pairs = x.qd.uniform_pairs(&x_f3s);
    let gammas = (0..n)
        .map(|r| read(gpu, host, &x_pairs[r * n + r].dm1))
        .collect::<Result<Vec<_>>>()?;
    let total = f.arrays_len();
    let fixed = Built {
        shape: s,
        arrays: part(&*bars, 0, total),
        epsilon: Vec::new(),
    };
    let fixed_own = part(&*bars, total, n * own_len(a));
    gpu.stream().zero(&mut spares.zero_dm3)?;

    #[allow(clippy::disallowed_methods, reason = "a report a direction")]
    let mut reports = Vec::with_capacity(count);
    #[allow(clippy::disallowed_methods, reason = "ṗ, n numbers a direction")]
    let mut p_dot = Vec::with_capacity(count * n);
    for (k, dot) in dots.iter().enumerate() {
        let dot_f3s = dot.f3s.ok_or_else(no_f3s)?;
        let dot_pairs = dot.qd.uniform_pairs(&dot_f3s);
        let mut h_k = part_mut(h_t, k * m2, m2);
        let mut lambda_k = part_mut(lambda_t, k * bq, bq);
        let mut y_k = part_mut(y_t, k * ny, ny);
        let (report, p_k) = qd_uniform_sweep(
            gpu,
            f,
            (weights, w_dot.map(|w| &w[k * n..(k + 1) * n])),
            (&base.gamma_bar, &gammas),
            (strings, vectors),
            ((&x.qd, &x_pairs), (&dot.qd, &dot_pairs)),
            (&fixed, fixed_own, part(&fixed_pairs, 0, ub)),
            &mut hvp,
            (bar_dot, &mut pairs_dot),
            (&mut h_k, &mut lambda_k, &mut y_k),
            (
                &mut spares,
                &steps[k * n..(k + 1) * n],
                part(&c_dot, k * ny, ny),
            ),
            host,
            &mut work,
        )?;
        reports.push(report);
        p_dot.extend(p_k);
    }
    Ok((base, reports, p_dot))
}

/// One direction's uniform QD sweep (the module's "The QD body", the
/// uniform pairs): the uniform walk's second order onto Ė's n² sets, the
/// shared fields' and each root's own in `bar_dot`, the pairs' in
/// `pairs_dot`, and onto Λ̇; every pair's and other root's h1eff and h2e
/// Ė onto the shared ones and each pair's traces folded; each unordered
/// pair's Ė and Ē through [`uniform_pair_fold_tangent`] onto ẏ and
/// (tu|vw)'s bar; then [`qd_roots_back`].
#[allow(
    clippy::too_many_arguments,
    reason = "qd_sweep's, the pairs' inputs beside the arrays"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the walk, the pairs' gather and folds, then the roots, in order"
)]
#[allow(
    clippy::type_complexity,
    reason = "the second walk's closure, as qd_uniform_adjoint_tangent takes it"
)]
fn qd_uniform_sweep<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, R>(
    gpu: &GpuResources,
    f: &Functional,
    (weights, w_dot): (&[f64], Option<&[f64]>),
    (gamma_bar, gammas): (&[f64], &[Vec<f64>]),
    (strings, vectors): ((&DeviceStringSet, &DeviceStringSet), &impl DeviceSlice<f64>),
    ((x, x_pairs), (dot, dot_pairs)): (
        (&QdBuilt<'_>, &[EnergyInputs<'_>]),
        (&QdBuilt<'_>, &[EnergyInputs<'_>]),
    ),
    (fixed, fixed_own, fixed_pairs): (&Built<'_>, Part<'_, f64>, Part<'_, f64>),
    hvp: &mut impl FnMut(
        (&QdBuilt<'_>, &[EnergyInputs<'_>]),
        (&QdBuilt<'_>, &[EnergyInputs<'_>]),
        &mut [EnergyBars<'_>],
        (&mut PartMut<'_, f64>, usize),
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<R>,
    (bar_dot, pairs_dot): (&mut impl DeviceSliceMut<f64>, &mut PartMut<'_, f64>),
    (h_k, lambda_k, y_k): (
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
    ),
    (spares, steps, cd): (&mut Spares<'_>, &[Option<f64>], Part<'_, f64>),
    host: &mut Option<H>,
    work: &mut PartMut<'_, f64>,
) -> Result<(R, Vec<f64>)> {
    let s = x.built.shape;
    let a = s.a;
    let (a2, a4, a6) = (a * a, a.pow(4), a.pow(6));
    let n = weights.len();
    let n_det = vectors.len() / n;
    let ub = uniform_bars_len(a, n);
    let stream = gpu.stream();
    stream.zero(h_k)?;
    stream.zero(lambda_k)?;
    stream.zero(y_k)?;
    let (_, bars_len) = qd_adjoint::arrays_len(f, n);
    let mut bars = part_mut(bar_dot, 0, bars_len);
    stream.zero(&mut bars)?;
    let mut pair_bars = part_mut(pairs_dot, 0, ub);
    stream.zero(&mut pair_bars)?;
    let c = |r: usize| part(vectors, r * n_det, n_det);
    let u = |r: usize| part(&cd, r * n_det, n_det);
    let lens: Vec<usize> = s
        .lens()
        .into_iter()
        .chain((0..n).flat_map(|_| [a2, a4, a6, a6, a6, 0, 0, 0, 0, 0]))
        .collect();
    let pair_lens = uniform_bars_lens(a, n);
    // A point pair's run k of the unordered pair's order: dm3, f3ca, f3ac.
    let point_run = |ordered: usize, k: usize| {
        let per = 2 * (a2 + a4) + 3 * a6;
        part(&fixed_pairs, ordered * per + 2 * (a2 + a4) + k * a6, a6)
    };
    let index = |i: usize, j: usize| i * (n - 1) + j - usize::from(j > i);
    crate::cut(
        bars,
        &lens,
        Vec::new(),
        |runs: &mut [PartMut<'_, f64>]| {
            let (shared, owns) = runs.split_at_mut(Field::ALL.len());
            #[allow(
                clippy::disallowed_macros,
                reason = "the orbital energies' bars' tangents, a double an orbital"
            )]
            let (mut e_core, mut e_virt) = (vec![0.0; s.c], vec![0.0; s.v]);
            let report = crate::cut(
                pair_bars,
                &pair_lens,
                Vec::new(),
                |pairs: &mut [PartMut<'_, f64>]| -> Result<R> {
                    // The walk's second order onto Ė: each root's own RDMs'
                    // on its set and the shared fields' on root 0's, the
                    // pairs' on theirs.
                    let report = {
                        let [
                            ..,
                            h2e_b,
                            _,
                            _,
                            _,
                            _,
                            _,
                            _,
                            _,
                            _,
                            h1e_b,
                            sr_b,
                            _,
                            _,
                            _,
                            _,
                            si_b,
                            sir_b,
                        ] = <&mut [PartMut<'_, f64>; 27]>::try_from(&mut *shared).map_err(
                            |_| {
                                Error::config(format!(
                                    "{UNIFORM_WHO}: the shared bars are not laid out"
                                ))
                            },
                        )?;
                        let mut first = Some([h1e_b, h2e_b, sr_b, si_b, sir_b].map(|b| whole(b)));
                        let mut energies = Some((&mut e_core[..], &mut e_virt[..]));
                        let mut own = owns
                            .chunks_mut(10)
                            .map(|chunk| {
                                let [dm1, dm2, dm3, f3ca, f3ac, x1, x2, x3, x4, x5] =
                                    <&mut [PartMut<'_, f64>; 10]>::try_from(chunk).map_err(
                                        |_| {
                                            Error::config(format!(
                                                "{UNIFORM_WHO}: a root's bars are not laid out"
                                            ))
                                        },
                                    )?;
                                let [h1e, h2e, h1e_v_sr, h1e_v_si, h1e_v_sir] = first
                                    .take()
                                    .unwrap_or_else(|| [x1, x2, x3, x4, x5].map(|b| whole(b)));
                                let (e_core, e_virt): (&mut [f64], &mut [f64]) =
                                    energies.take().unwrap_or((&mut [], &mut []));
                                Ok(EnergyBars {
                                    h1e,
                                    h2e,
                                    h1e_v_sr,
                                    h1e_v_si,
                                    h1e_v_sir,
                                    dm1: whole(dm1),
                                    dm2: whole(dm2),
                                    dm3: whole(dm3),
                                    f3ca: whole(f3ca),
                                    f3ac: whole(f3ac),
                                    e_core,
                                    e_virt,
                                })
                            })
                            .collect::<Result<Vec<EnergyBars<'_>>>>()?;
                        let mut sets = uniform_sets(&mut own, pairs)?;
                        hvp(
                            (x, x_pairs),
                            (dot, dot_pairs),
                            &mut sets,
                            (lambda_k, 0),
                            host,
                            work,
                        )?
                    };

                    // The pairs' and other roots' h1eff and h2e Ė onto the
                    // shared ones, each pair's traces folded.
                    {
                        let (low, high) = shared.split_at_mut(Field::H1e as usize);
                        uniform_gathered(
                            gpu,
                            (a, f.electrons),
                            (x.built.get(F::DeltaA), x_pairs),
                            pairs,
                            (&mut high[0], &mut low[Field::H2e as usize]),
                            work,
                        )?;
                    }

                    // Each unordered pair: Ė and Ē through the fold's
                    // tangent onto ẏ_I, ẏ_J and (tu|vw)'s bar.
                    let (eri, delta) = (x.built.get(F::Eri), x.built.get(F::DeltaA));
                    let eri_dot = dot.built.get(F::Eri);
                    for (bra, ket) in off_diagonal(n).filter(|(i, j)| i < j) {
                        let (lo, hi) = (index(bra, ket), index(ket, bra));
                        let ([d3, dca, dac], [o3, oca, oac]) =
                            uniform_pair_runs(pairs, n, (bra, ket))?;
                        let (mut y_lo, mut y_hi) = split_at_mut(y_k, ket * n_det);
                        uniform_pair_fold_tangent(
                            gpu,
                            f,
                            strings,
                            ((c(bra), c(ket)), (u(bra), u(ket)), Parity::None),
                            (eri, delta, x_pairs[bra * n + ket].dm3),
                            (eri_dot, dot_pairs[bra * n + ket].dm3),
                            [
                                point_run(lo, 0),
                                point_run(lo, 1),
                                point_run(lo, 2),
                                point_run(hi, 0),
                                point_run(hi, 1),
                                point_run(hi, 2),
                            ],
                            ([d3, dca, dac], (o3, part(&*oca, 0, a6), part(&*oac, 0, a6))),
                            (
                                &mut part_mut(&mut y_lo, bra * n_det, n_det),
                                &mut part_mut(&mut y_hi, 0, n_det),
                                &mut shared[Field::Eri as usize],
                            ),
                            work,
                        )?;
                    }
                    Ok(report)
                },
            )?;
            let p_dot = qd_roots_back(
                gpu,
                f,
                (weights, w_dot),
                (gamma_bar, gammas),
                (strings, vectors, cd),
                (x, dot),
                (fixed, fixed_own),
                (shared, owns),
                (e_core, e_virt),
                (h_k, lambda_k, y_k),
                (&mut *spares, steps),
                host,
                work,
            )?;
            Ok((report, p_dot))
        },
    )
}

/// A QD sweep's rest once its pairs are folded (the module's "The QD
/// body"): the frame and the table but the traces backwards over the
/// shared bars `shared`, ṗ, each root's own RDM step over `owns` and the
/// integrals, into `(h_k, lambda_k, y_k)`; it returns ṗ. [`qd_sweep`]'s and
/// [`qd_uniform_sweep`]'s, whose pairs differ.
#[allow(
    clippy::too_many_arguments,
    reason = "the weights, γ, the roots, the arrays, the bars, ε's bars, the product, the spares, the host end and the work"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the table, ṗ, each root's own, then the integrals, in order"
)]
#[allow(
    clippy::type_complexity,
    reason = "the strings, the roots and their directions, as the sweep holds them"
)]
fn qd_roots_back<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (weights, w_dot): (&[f64], Option<&[f64]>),
    (gamma_bar, gammas): (&[f64], &[Vec<f64>]),
    (strings, vectors, cd): (
        (&DeviceStringSet, &DeviceStringSet),
        &impl DeviceSlice<f64>,
        Part<'_, f64>,
    ),
    (x, dot): (&QdBuilt<'_>, &QdBuilt<'_>),
    (fixed, fixed_own): (&Built<'_>, Part<'_, f64>),
    (shared, owns): (&mut [PartMut<'_, f64>], &mut [PartMut<'_, f64>]),
    (e_core, e_virt): (Vec<f64>, Vec<f64>),
    (h_k, lambda_k, y_k): (
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
    ),
    (spares, steps): (&mut Spares<'_>, &[Option<f64>]),
    host: &mut Option<H>,
    work: &mut PartMut<'_, f64>,
) -> Result<Vec<f64>> {
    let a = x.built.shape.a;
    let (a2, a4, a6) = (a * a, a.pow(4), a.pow(6));
    let n = weights.len();
    let n_det = vectors.len() / n;
    let own = own_len(a);
    let c = |r: usize| part(vectors, r * n_det, n_det);
    let u = |r: usize| part(&cd, r * n_det, n_det);
    let xs = (&x.built, &dot.built, fixed);
    let x_pairs = x.pairs();
    let delta = x.built.get(F::DeltaA);
    let Spares {
        zero_dm3,
        y: [y0, y1],
        eri: [eri0, eri1],
        moved,
    } = spares;
    // 1. to 3. The frame and the table but the traces backwards, and
    // B_cc's diagonal: γ̄_SA's tangent collects in the shared dm1 bar.
    table_back(gpu, f, xs, shared, (e_core, e_virt), false, h_k, host, work)?;

    // ṗ_r = ⟨γ̄̇_SA, γ_r⟩ + ⟨γ̄_SA, γ̇_r⟩, E[W]'s weight row.
    let gamma_bar_dot = read(gpu, host, &part(&shared[Field::Dm1 as usize], 0, a2))?;
    let dot_pairs = dot.pairs();
    let p_dot = (0..n)
        .map(|r| {
            let gamma_dot = read(gpu, host, &dot_pairs[r * n + r].dm1)?;
            let along = |p: &[f64], q: &[f64]| -> f64 { p.iter().zip(q).map(|(p, q)| p * q).sum() };
            Ok(along(&gamma_bar_dot, &gammas[r]) + along(gamma_bar, &gamma_dot))
        })
        .collect::<Result<Vec<f64>>>()?;

    // 4. Each root's own: w_r γ̄_SA's tangent onto its dm1 bar, the
    // traces backwards, its RDMs' Ė onto ẏ_r and (tu|vw)'s bar; then
    // (tu|vw)'s tangent at Ē's f3 bars, dm3's zero, and Ē's bra/ket
    // share at c_r ± s ċ_r by polarization.
    let square = Block::whole(&[a, a]);
    let len = |w| rdm3_adjoint_scratch_len(a, n_det, w, Parity::None, true);
    for (r, chunk) in owns.chunks_mut(10).enumerate() {
        let [dm1_b, dm2_b, dm3_b, f3ca_b, f3ac_b, ..] =
            <&mut [PartMut<'_, f64>; 10]>::try_from(chunk)
                .map_err(|_| Error::config(format!("{QD_WHO}: a root's bars are not laid out")))?;
        {
            let gamma = &shared[Field::Dm1 as usize];
            let gamma = part(gamma, 0, a2);
            permute(gpu, weights[r], (&gamma, &square), 1.0, (dm1_b, &square))?;
        }
        // The weight slot's one-slot term: ẇ_r γ̄_SA at Ē's bar.
        if let Some(rate) = w_dot.map(|w| w[r]).filter(|&w| w != 0.0) {
            let bar = fixed.get(F::Dm1);
            let gamma = part(&bar, 0, a2);
            permute(gpu, rate, (&gamma, &square), 1.0, (dm1_b, &square))?;
        }
        let at = &x_pairs[r * n + r];
        traces_adjoint(
            gpu,
            (a, 1.0 / f.electrons as f64),
            delta,
            (at.dm2, at.dm3),
            part(dm1_b, 0, a2),
            dm2_b,
            dm3_b,
            work,
        )?;
        let mut y_r = part_mut(y_k, r * n_det, n_det);
        rdm3_adjoint(
            gpu,
            strings,
            (&c(r), Parity::None),
            &x.built.get(F::Eri),
            &part(dm3_b, 0, a6),
            Some((part(f3ca_b, 0, a6), part(f3ac_b, 0, a6), None)),
            &mut *y0,
            &mut *eri0,
            &mut tile_of(f.tile_bytes, work, n_det, len),
        )?;
        add_onto(gpu, &*y0, &mut y_r)?;
        add_onto(gpu, &*eri0, &mut shared[Field::Eri as usize])?;
        let fixed_at = |k: usize| part(&fixed_own, r * own + a2 + a4 + k * a6, a6);
        let fixed_f3 = || Some((fixed_at(1), fixed_at(2), None));
        rdm3_adjoint(
            gpu,
            strings,
            (&c(r), Parity::None),
            &dot.built.get(F::Eri),
            &*zero_dm3,
            fixed_f3(),
            &mut *y0,
            &mut *eri0,
            &mut tile_of(f.tile_bytes, work, n_det, len),
        )?;
        add_onto(gpu, &*y0, &mut y_r)?;
        if let Some(step) = steps[r] {
            polarized(
                gpu,
                strings,
                (&c(r), u(r), step),
                (&x.built.get(F::Eri), &fixed_at(0), fixed_f3()),
                ([&mut *y0, &mut *y1], [&mut *eri0, &mut *eri1], &mut *moved),
                (&mut y_r, &mut shared[Field::Eri as usize]),
                (work, f.tile_bytes),
            )?;
        }
    }

    // 5. and 6. (tu|vw)'s bar onto h2e's, the integrals backwards, and
    // the symmetrization.
    integrals_back(gpu, f, xs, shared, (h_k, lambda_k), work)?;
    Ok(p_dot)
}

/// The `(device, host end, host work)` doubles [`phi_tangent`] takes at
/// `f`'s shape over the sigma `sigma` lays out: a held head (the shifted B
/// and c, Λ^Φ and y^c there, h̄^Φ and 𝒲 dropped, a dot) beside
/// [`zc::adjoint_scratch`]'s at one root, and its host end and work.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mcscf::nevpt2::hessian_product::phi_tangent_scratch;
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::zc::adjoint_scratch;
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let (device, host, work) = phi_tangent_scratch(&f, &sigma);
/// let zc = adjoint_scratch(&f, 1, &sigma);
/// assert!(device > zc.0 + 2 * 10 * 11 * 11);
/// assert_eq!((host, work), (zc.1, zc.2));
/// ```
#[must_use]
pub fn phi_tangent_scratch(f: &Functional, sigma: &SigmaSpans) -> (usize, usize, usize) {
    let (device, host, work) = zc::adjoint_scratch(f, 1, sigma);
    let n_det = sigma.dim(fb_ci::sigma::Layout::Full);
    (phi_held(f, n_det) + device, host, work)
}

/// [`phi_tangent`]'s held head over `n_det` determinants.
fn phi_held(f: &Functional, n_det: usize) -> usize {
    let (m, q, a) = (f.n_mo(), f.counts.aux, f.counts.act);
    2 * q * m * m + 2 * n_det + m * m + a * a + 1
}

/// Φ's share of the product (the module's "Φ's share"): along each
/// direction (Ḃ, u), stacked as [`adjoint_tangent`] takes them (Ḃ at
/// `k n_aux n_mo²`, u at `k n_det`, raw), the tangent of [`zc::adjoint`]'s
/// Λ^Φ and y^c at the point `(h_mo, b_mo, vector)` and the fixed
/// multipliers `z`, one root of weight 1, added onto direction k's Λ̇ and
/// ẏ in `product`; h̄^Φ = z does not move, and Φ reads no ḣ. Four
/// [`zc::adjoint`] calls a direction, none where Ḃ and u are both zero.
/// Everything is on gpu0, enqueued on `gpu`'s stream with three reads a
/// direction; `scratch`, the host end and `work` hold
/// [`phi_tangent_scratch`]'s.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a `scratch` under
/// the held head of [`phi_tangent_scratch`]'s or an extent past the BLAS's
/// 32-bit dispatch; [`zc::adjoint`]'s; a gemv's, a read's, a copy's or a
/// permute's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the product is all-electron")]
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo()) && eq!(z.len(), f.n_mo() * f.n_mo()),
    "h and z are n_mo²"
)]
#[debug_requires(
    eq!(b_mo.len(), f.counts.aux * f.n_mo() * f.n_mo()),
    "B is n_aux n_mo²"
)]
#[debug_requires(
    eq!(directions.0.len() % b_mo.len(), 0)
        && eq!(directions.1.len() * b_mo.len(), directions.0.len() * vector.len()),
    "Ḃ and u are whole directions"
)]
#[debug_requires(
    eq!(product.0.len(), directions.0.len()) && eq!(product.1.len(), directions.1.len()),
    "Λ̇ and ẏ are a direction's each"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "zc::adjoint's, the directions and the product"
)]
#[track_caller]
pub fn phi_tangent<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    vector: Part<'_, f64>,
    z: Part<'_, f64>,
    directions: (Part<'_, f64>, Part<'_, f64>),
    product: (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    phi_tangent_at(
        gpu,
        f,
        (h_mo, b_mo),
        (sigma, strings),
        (&[1.0], vector),
        z,
        (directions.0, directions.1, None),
        product,
        (host, work),
        scratch,
    )
    .map(drop)
}

/// The `(device, host end, host work)` doubles [`qd_phi_tangent`] takes
/// over `roots` roots of the sigma `sigma` lays out: [`phi_tangent`]'s
/// held head over every root's determinants beside
/// [`zc::adjoint_scratch`]'s at the roots.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mcscf::nevpt2::hessian_product::{phi_tangent_scratch, qd_phi_tangent_scratch};
/// use fb_mcscf::nevpt2::integrals::Counts;
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// assert_eq!(qd_phi_tangent_scratch(&f, &sigma, 1), phi_tangent_scratch(&f, &sigma));
/// assert!(qd_phi_tangent_scratch(&f, &sigma, 3).0 > phi_tangent_scratch(&f, &sigma).0);
/// ```
#[must_use]
pub fn qd_phi_tangent_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    roots: usize,
) -> (usize, usize, usize) {
    let (device, host, work) = zc::adjoint_scratch(f, roots, sigma);
    let n_det = sigma.dim(fb_ci::sigma::Layout::Full);
    (phi_held(f, roots * n_det) + device, host, work)
}

/// Φ^SA's share of the QD product at fixed weights (the module's "The QD
/// product"): [`phi_tangent`] at `weights` over the roots `vectors`, each
/// root's `n_det` side by side, each direction's u every root's (`k n
/// n_det`, raw), added onto direction k's Λ̇ and ẏ in `product`; returns
/// each direction's 𝒲̇ (`k n_act²`, [`zc::adjoint`]'s layout). `scratch`,
/// the host end and `work` hold [`qd_phi_tangent_scratch`]'s.
///
/// # Errors
/// [`phi_tangent`]'s.
///
/// # Panics
/// [`phi_tangent`]'s.
#[debug_requires(eq!(f.frozen, 0), "the product is all-electron")]
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo()) && eq!(z.len(), f.n_mo() * f.n_mo()),
    "h and z are n_mo²"
)]
#[debug_requires(
    eq!(b_mo.len(), f.counts.aux * f.n_mo() * f.n_mo()),
    "B is n_aux n_mo²"
)]
#[debug_requires(
    le!(1, weights.len()) && eq!(vectors.len() % weights.len(), 0),
    "every root is one length"
)]
#[debug_requires(
    eq!(directions.0.len() % b_mo.len(), 0)
        && eq!(directions.1.len() * b_mo.len(), directions.0.len() * vectors.len()),
    "Ḃ and u are whole directions"
)]
#[debug_requires(
    eq!(product.0.len(), directions.0.len()) && eq!(product.1.len(), directions.1.len()),
    "Λ̇ and ẏ are a direction's each"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "zc::adjoint's, the directions and the product"
)]
#[track_caller]
pub fn qd_phi_tangent<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (weights, vectors): (&[f64], Part<'_, f64>),
    z: Part<'_, f64>,
    directions: (Part<'_, f64>, Part<'_, f64>),
    product: (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<f64>> {
    phi_tangent_at(
        gpu,
        f,
        (h_mo, b_mo),
        (sigma, strings),
        (weights, vectors),
        z,
        (directions.0, directions.1, None),
        product,
        (host, work),
        scratch,
    )
}

/// [`phi_tangent`] over a state average (the module's "The QD product"):
/// Φ^SA's share at `weights` over the roots `vectors`, stacked root r at
/// `r n_det`, each direction's u every root's (`k n n_det`) and, with a
/// weight slot, its ẇ (`k n`), the line's weights w + t ẇ; one root of
/// weight 1 and no slot is [`phi_tangent`]'s. It returns each direction's
/// 𝒲̇ (`k n_act²`, [`zc::adjoint`]'s layout), the stencil over 𝒲,
/// quadratic in B and so exact. The held head is [`phi_held`]'s at
/// `n n_det`.
#[allow(
    clippy::too_many_arguments,
    reason = "zc::adjoint's, the directions and the product"
)]
#[track_caller]
fn phi_tangent_at<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (weights, vector): (&[f64], Part<'_, f64>),
    z: Part<'_, f64>,
    directions: (Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
    product: (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<f64>> {
    let (m, q, a) = (f.n_mo(), f.counts.aux, f.counts.act);
    let (n_det, bq) = (vector.len(), q * m * m);
    let held = phi_held(f, n_det);
    if scratch.len() < held {
        return Err(Error::config(format!(
            "nevpt2 Φ's tangent: the scratch is {} doubles, under the {held} its head holds",
            scratch.len()
        )));
    }
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let blas = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "nevpt2 Φ's tangent: {what} of {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let (bqi, ni) = (blas("n_aux n_mo²", bq)?, blas("n_det", n_det)?);
    let (b_dot, c_dot, w_dot) = directions;
    let (lambda_t, y_t) = product;
    let count = b_dot.len() / bq;
    let n = weights.len();
    let rate = |k: usize| w_dot.map_or(&[][..], |w| &w[k * n..(k + 1) * n]);
    // How far the line moves each weight: max_r |ẇ_r| / w_r, so every
    // stencil point's weights stay an average (ẇ sums to 0).
    let moved =
        |k: usize| -> Result<f64> {
            rate(k).iter().zip(weights).try_fold(0.0_f64, |most, (&d, &w)| match d {
            0.0 => Ok(most),
            _ if w > 0.0 => Ok(most.max(d.abs() / w)),
            _ => Err(Error::config(format!(
                "nevpt2 Φ's tangent: direction {k}'s weight slot moves a weight of {w}, which \
                 the line would take negative"
            ))),
        })
        };

    let (mut b_s, mut rest) = split_at_mut(scratch, bq);
    let (mut c_s, mut rest) = split_at_mut(&mut rest, n_det);
    let (mut lambda_s, mut rest) = split_at_mut(&mut rest, bq);
    let (mut y_s, mut rest) = split_at_mut(&mut rest, n_det);
    let (mut h_s, mut rest) = split_at_mut(&mut rest, m * m);
    let (mut w_s, mut rest) = split_at_mut(&mut rest, a * a);
    let (mut dot, mut work_d) = split_at_mut(&mut rest, 1);
    // Not fb_recipes::dot: the BLAS's gemv sums in its own order, so it rounds otherwise.
    let mut norm = |v: &Part<'_, f64>, n: i32| -> Result<f64> {
        gpu.gemv(OP_T, n, 1, 1.0, v, n, v, 0.0, &mut dot)?;
        Ok(read(gpu, host, &dot)?[0].sqrt())
    };
    let (b_norm, c_norm) = (norm(&b_mo, bqi)?, norm(&vector, ni)?);
    #[allow(clippy::disallowed_methods, reason = "a step a direction")]
    let mut steps = Vec::with_capacity(count);
    for k in 0..count {
        let r = (norm(&part(&b_dot, k * bq, bq), bqi)? / b_norm)
            .max(norm(&part(&c_dot, k * n_det, n_det), ni)? / c_norm)
            .max(moved(k)?);
        steps.push((r > 0.0).then(|| (1.0 / (8.0 * r)).log2().round().exp2()));
    }

    let (whole_b, whole_c) = (Block::whole(&[bq]), Block::whole(&[n_det]));
    #[allow(clippy::disallowed_macros, reason = "𝒲̇, n_act² a direction")]
    let mut w_dot_act = vec![0.0; count * a * a];
    for (k, step) in steps.into_iter().enumerate() {
        let Some(s) = step else { continue };
        let (bd, cd) = (part(&b_dot, k * bq, bq), part(&c_dot, k * n_det, n_det));
        let mut lambda_k = part_mut(lambda_t, k * bq, bq);
        let mut y_k = part_mut(y_t, k * n_det, n_det);
        for &(o, weight) in FIRST_5.points() {
            let (o, weight) = (f64::from(o), f64::from(weight));
            let at: Vec<f64> = match rate(k) {
                [] => weights.to_vec(),
                wd => weights.iter().zip(wd).map(|(w, d)| w + o * s * d).collect(),
            };
            let stream = gpu.stream();
            stream.copy_device(&mut b_s, &b_mo)?;
            permute(gpu, o * s, (&bd, &whole_b), 1.0, (&mut b_s, &whole_b))?;
            stream.copy_device(&mut c_s, &vector)?;
            permute(gpu, o * s, (&cd, &whole_c), 1.0, (&mut c_s, &whole_c))?;
            stream.zero(&mut lambda_s)?;
            stream.zero(&mut y_s)?;
            stream.zero(&mut h_s)?;
            zc::adjoint(
                gpu,
                f,
                (h_mo, part(&b_s, 0, bq)),
                (&mut *sigma, strings),
                (&at, part(&c_s, 0, n_det)),
                z,
                (&mut h_s, &mut lambda_s, &mut y_s, &mut w_s),
                (&mut *host, &mut *work),
                &mut work_d,
            )?;
            let scale = weight / (f64::from(FIRST_5.denominator()) * s);
            let w_at = read(gpu, host, &w_s)?;
            for (d, w) in w_dot_act[k * a * a..(k + 1) * a * a].iter_mut().zip(w_at) {
                *d += scale * w;
            }
            permute(
                gpu,
                scale,
                (&lambda_s, &whole_b),
                1.0,
                (&mut lambda_k, &whole_b),
            )?;
            permute(gpu, scale, (&y_s, &whole_c), 1.0, (&mut y_k, &whole_c))?;
        }
    }
    Ok(w_dot_act)
}

/// The orbital source term's tangent in the MO basis (the module's "X and
/// A"): along each direction (ḣ, Ḃ), stacked as [`adjoint_tangent`] takes
/// them, with the adjoint `(h_bar, lambda)` at the point and its tangent
/// `(h_bar_dot, lambda_dot)` stacked the same way (E_corr's and Φ's summed,
/// symmetric, in [`sc_adjoint`]'s layouts), direction k's Ẋ and Ȧ written
/// at `k n_mo²` of `x_dot` and `a_dot`, each `n_mo²` column-major, X_xy at
/// `x + n_mo y`, as [`super::adjoint::orbital_source`] lays X and A out.
/// Four gemms, a copy and a permute a direction, on `gpu`'s stream.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for an extent past the
/// BLAS's 32-bit dispatch; a gemm's, a copy's or a permute's failure.
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo()) && eq!(adjoint.0.len(), f.n_mo() * f.n_mo()),
    "h and h̄ are n_mo²"
)]
#[debug_requires(
    eq!(b_mo.len(), f.counts.aux * f.n_mo() * f.n_mo()) && eq!(adjoint.1.len(), b_mo.len()),
    "B and Λ are n_aux n_mo²"
)]
#[debug_requires(
    eq!(directions.0.len() % h_mo.len(), 0)
        && eq!(directions.1.len() * h_mo.len(), directions.0.len() * b_mo.len()),
    "ḣ and Ḃ are whole directions"
)]
#[debug_requires(
    eq!(tangent.0.len(), directions.0.len()) && eq!(tangent.1.len(), directions.1.len()),
    "ḣ̄ and Λ̇ are a direction's each"
)]
#[debug_requires(
    eq!(source.0.len(), directions.0.len()) && eq!(source.1.len(), directions.0.len()),
    "Ẋ and Ȧ are n_mo² a direction"
)]
#[track_caller]
pub fn source_tangent(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    adjoint: (Part<'_, f64>, Part<'_, f64>),
    directions: (Part<'_, f64>, Part<'_, f64>),
    tangent: (Part<'_, f64>, Part<'_, f64>),
    source: (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
) -> Status {
    let (m, q) = (f.n_mo(), f.counts.aux);
    let (m2, bq) = (m * m, q * m * m);
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let blas = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "nevpt2 source tangent: {what} of {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let (mi, qmi) = (blas("n_mo", m)?, blas("n_aux n_mo", q * m)?);
    let (h_bar, lambda) = adjoint;
    let (h_dot, b_dot) = directions;
    let (h_bar_dot, lambda_dot) = tangent;
    let (x_dot, a_dot) = source;
    let count = h_dot.len() / m2;
    let transposed = Block::whole(&[m, m]).permuted(&[1, 0]);
    for k in 0..count {
        let mut x = part_mut(x_dot, k * m2, m2);
        let (hd, bd) = (part(&h_dot, k * m2, m2), part(&b_dot, k * bq, bq));
        let (hbd, ld) = (part(&h_bar_dot, k * m2, m2), part(&lambda_dot, k * bq, bq));
        gpu.gemm(
            OP_N, OP_N, mi, mi, mi, 2.0, &h_mo, mi, &hbd, mi, 0.0, &mut x, mi,
        )?;
        gpu.gemm(
            OP_T, OP_N, mi, mi, qmi, 2.0, &b_mo, qmi, &ld, qmi, 1.0, &mut x, mi,
        )?;
        gpu.gemm(
            OP_N, OP_N, mi, mi, mi, 2.0, &hd, mi, &h_bar, mi, 1.0, &mut x, mi,
        )?;
        gpu.gemm(
            OP_T, OP_N, mi, mi, qmi, 2.0, &bd, qmi, &lambda, qmi, 1.0, &mut x, mi,
        )?;
        let mut a = part_mut(a_dot, k * m2, m2);
        gpu.stream().copy_device(&mut a, &x)?;
        permute(
            gpu,
            -1.0,
            (&x, &transposed),
            1.0,
            (&mut a, &Block::whole(&[m, m])),
        )?;
    }
    Ok(())
}

/// How far |c|² may sit from 1: the Rayleigh normalization's formulas are
/// taken at a unit vector, and a converged CI root is one to rounding.
const UNIT: f64 = 1e-10;

/// The doubles one direction's product takes in [`sc_hessian_product`]'s
/// `product` over `n_det` determinants: ḣ̄ (`n_mo²`), Λ̇ (`n_aux n_mo²`),
/// ẏ (`n_det`), Ẋ and Ȧ (`n_mo²` each).
///
/// ```
/// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mcscf::nevpt2::hessian_product::product_len;
/// use fb_mcscf::nevpt2::integrals::Counts;
///
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// assert_eq!(product_len(&f, 36), 3 * 121 + 10 * 121 + 36);
/// ```
#[must_use]
pub fn product_len(f: &Functional, n_det: usize) -> usize {
    let m2 = f.n_mo() * f.n_mo();
    3 * m2 + f.counts.aux * m2 + n_det
}

/// What [`sc_hessian_product`] returns beside the product.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ScHessianProduct {
    /// SC's class energies at the point, as `sc_energy`'s.
    pub energies: ClassEnergies,
    /// Φ = ⟨z, f⟩ at the point.
    pub phi: f64,
    /// Per direction, the class walk's report of its empty perturbers.
    pub reports: Vec<EmptyReport>,
}

/// The `(device, pinned, host work)` doubles of scratch
/// [`sc_hessian_product`] takes at `f`'s shape over `count` sets, the
/// sigma `sigma` lays out and the walk's `batch`, a direction one set and
/// a partnered direction two (its partner's tangent beside its own): the
/// held head (the builders' value twice, Ē and one direction's Ė, the base
/// adjoint, 𝒲 and a dot, and a set's tangent and projected u each) beside
/// the more of [`Functional::adjoint_tangent_scratch`]'s at SC's walks and
/// [`phi_tangent_scratch`]'s, which take the rest in turn; the host end the
/// more of theirs; and the host work [`zc::adjoint`]'s. A smaller scratch
/// is taken in chunks of directions (the module's "Batched from the
/// budget"), at least one direction's.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mcscf::nevpt2::hessian_product::{phi_tangent_scratch, sc_hessian_product_scratch};
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::sc::Batch;
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let one = sc_hessian_product_scratch(&f, &sigma, 1, Batch::Width(0)).unwrap();
/// let two = sc_hessian_product_scratch(&f, &sigma, 2, Batch::Width(0)).unwrap();
/// assert_eq!(two.0 - one.0, f.outputs_len() + 36);
/// assert_eq!(one.2, phi_tangent_scratch(&f, &sigma).2);
/// ```
///
/// # Errors
/// The walks' scratch's and [`Functional::adjoint_tangent_scratch`]'s.
pub fn sc_hessian_product_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    count: usize,
    batch: Batch,
) -> Result<(usize, usize, usize)> {
    let n_det = sigma.dim(fb_ci::sigma::Layout::Full);
    let zc = zc::adjoint_scratch(f, 1, sigma);
    let (work, pinned) = product_work(f, n_det, batch, zc)?;
    Ok((
        product_fixed(f, n_det) + count * product_set(f, n_det) + work,
        pinned,
        zc.2,
    ))
}

/// The `(device, pinned)` doubles past the held head: the more of the
/// adjoint's tangent's at SC's walks and Φ's tangent's, `zc` being
/// [`zc::adjoint_scratch`]'s at one root.
fn product_work(
    f: &Functional,
    n_det: usize,
    batch: Batch,
    zc: (usize, usize, usize),
) -> Result<(usize, usize)> {
    let (ad, ap) = class_energies_adjoint_scratch(&f.counts, batch)?;
    let (hd, hp) = class_energies_hvp_scratch(&f.counts, batch)?;
    let (td, tp) = f.adjoint_tangent_scratch(n_det, (ad.max(hd), ap.max(hp)))?;
    Ok((td.max(phi_held(f, n_det) + zc.0), tp.max(zc.1)))
}

/// The held head's part no set takes: the builders' value and the
/// partners' (the same arrays), Ē, Ė, the base adjoint, 𝒲 and a dot.
fn product_fixed(f: &Functional, n_det: usize) -> usize {
    let (m, q, a) = (f.n_mo(), f.counts.aux, f.counts.act);
    2 * f.outputs_len() + 2 * f.arrays_len() + m * m + q * m * m + n_det + a * a + 1
}

/// One set's share of the held head: its tangent and its projected u.
fn product_set(f: &Functional, n_det: usize) -> usize {
    f.outputs_len() + n_det
}

/// SC-NEVPT2's Hessian-vector product of E_corr + Φ in (h, B, c) at the
/// point `(h_mo, b_mo, vector)` and the fixed multipliers `z` (the
/// module's "The product on the sphere"), one root of weight 1,
/// all-electron, the class walks SC's at `batch`.
///
/// `vector` is the unit root over `strings` in the sigma's full layout,
/// `sigma` the caller's over the same strings (its integrals are left
/// [`zc::adjoint`]'s). The directions are stacked as [`adjoint_tangent`]
/// takes them, ċ any vector: direction k's ḣ at `k n_mo²`, Ḃ at
/// `k n_aux n_mo²` and ċ at `k n_det`. `partners` is empty, or one partner
/// a direction laid out the same way, projected the same way, and handed
/// to [`class_energies_hvp_partnered`] with its direction (the module's
/// "Partners"); `parts` must be false. Per direction the product
/// goes into `product`, [`product_len`] doubles a direction laid out field
/// by field over the directions: every ḣ̄ (`n_mo²` each), then every Λ̇,
/// ẏ, Ẋ and Ȧ, ḣ̄ and Λ̇ in [`sc_adjoint`]'s layouts, ẏ F's (on the
/// sphere), Ẋ and Ȧ [`source_tangent`]'s. It returns the class energies,
/// Φ and each direction's [`EmptyReport`], its `defects` its partner's.
/// The host end and `work` hold [`sc_hessian_product_scratch`]'s; the
/// directions are taken in chunks of the most `scratch` holds (the
/// module's "Batched from the budget"), all of them in one at
/// [`sc_hessian_product_scratch`]'s over every set.
///
/// # Errors
/// `InvalidConfig`, before the adjoint runs, for `parts`, a `partners`
/// neither empty nor one a direction, a scratch under one direction's (two
/// sets where partnered), an extent past the BLAS's 32-bit dispatch, or a
/// `vector` whose |c|² is more than 1e-10 from 1; then
/// [`adjoint_tangent`]'s, the walks' (a partner pair refused `Numerical`),
/// [`builders_tangent`]'s, [`zc::adjoint`]'s, [`phi_tangent`]'s and
/// [`source_tangent`]'s; a gemv's, a read's, a copy's or a permute's
/// failure.
///
/// # Panics
/// [`adjoint_tangent`]'s; if the host end is not home: an earlier read
/// failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the product is all-electron")]
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo()) && eq!(z.len(), f.n_mo() * f.n_mo()),
    "h and z are n_mo²"
)]
#[debug_requires(
    eq!(b_mo.len(), f.counts.aux * f.n_mo() * f.n_mo()),
    "B is n_aux n_mo²"
)]
#[debug_requires(
    eq!(directions.0.len() % h_mo.len(), 0)
        && eq!(directions.1.len() * h_mo.len(), directions.0.len() * b_mo.len())
        && eq!(directions.2.len() * h_mo.len(), directions.0.len() * vector.len()),
    "ḣ, Ḃ and ċ are whole directions"
)]
#[debug_requires(
    eq!(
        product.len(),
        directions.0.len() / h_mo.len() * product_len(f, vector.len())
    ),
    "product holds every direction's"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the integrals, the strings and sigma, the root, z, the batch, the directions, the partners, the product and the three scratches"
)]
#[track_caller]
pub fn sc_hessian_product<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    vector: Part<'_, f64>,
    z: Part<'_, f64>,
    batch: Batch,
    directions: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    partners: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    (product, parts): (&mut impl DeviceSliceMut<f64>, bool),
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ScHessianProduct> {
    if parts {
        return Err(Error::config(format!(
            "{WHO}: the parts are not built (#4018)"
        )));
    }
    let (m, q) = (f.n_mo(), f.counts.aux);
    let (m2, bq, n_det) = (m * m, q * m * m, vector.len());
    let count = directions.0.len() / m2;
    let partnered = !(partners.0.is_empty() && partners.1.is_empty() && partners.2.is_empty());
    let lens =
        |d: &(Part<'_, f64>, Part<'_, f64>, Part<'_, f64>)| (d.0.len(), d.1.len(), d.2.len());
    if partnered && lens(&partners) != lens(&directions) {
        return Err(Error::config(format!(
            "{WHO}: the partners are none or one a direction: {} doubles of ḣ, {} of Ḃ and {} of \
             ċ for {count} directions",
            partners.0.len(),
            partners.1.len(),
            partners.2.len()
        )));
    }
    let layout = fb_ci::sigma::Layout::Full;
    let zc = zc::lens(
        f,
        1,
        (
            sigma.dim(layout),
            sigma.scratch_len(layout),
            sigma.staging_len(),
        ),
    );
    let (need, _) = product_work(f, n_det, batch, zc)?;
    let (fixed, per) = (
        product_fixed(f, n_det),
        (1 + usize::from(partnered)) * product_set(f, n_det),
    );
    let width = (scratch.len().saturating_sub(fixed + need) / per).min(count);
    if (count > 0 && width == 0) || scratch.len() < fixed + need {
        return Err(Error::config(format!(
            "{WHO}: the scratch is {} doubles, under the {} one direction takes",
            scratch.len(),
            fixed + need + per
        )));
    }

    let (mut ht, mut rest) = split_at_mut(product, count * m2);
    let (mut lt, mut rest) = split_at_mut(&mut rest, count * bq);
    let (mut yt, mut rest) = split_at_mut(&mut rest, count * n_det);
    let (mut xt, mut at) = split_at_mut(&mut rest, count * m2);
    let sizes = (m2, bq, n_det);
    #[allow(clippy::disallowed_methods, reason = "a report a direction")]
    let mut reports = Vec::with_capacity(count);
    let mut first = None;
    let mut k = 0;
    loop {
        let w = width.min(count - k);
        let counts = f.counts;
        let (energies, phi, got) = chunk(
            gpu,
            f,
            (h_mo, b_mo),
            (&mut *sigma, strings),
            (vector, z, WHO),
            (
                stacked(&directions, (k, w), sizes),
                stacked(&partners, (k, w), sizes),
            ),
            (
                &mut part_mut(&mut ht, k * m2, w * m2),
                &mut part_mut(&mut lt, k * bq, w * bq),
                &mut part_mut(&mut yt, k * n_det, w * n_det),
                &mut part_mut(&mut xt, k * m2, w * m2),
                &mut part_mut(&mut at, k * m2, w * m2),
            ),
            (&mut *host, &mut *work),
            scratch,
            (
                |x: &Built<'_>,
                 bars: &mut EnergyBars<'_>,
                 lambda,
                 host: &mut Option<H>,
                 scratch| {
                    class_energies_adjoint(
                        gpu,
                        &counts,
                        &x.blocks(),
                        &x.inputs(),
                        batch,
                        bars,
                        lambda,
                        host,
                        scratch,
                    )
                },
                |x: &Built<'_>,
                 dot: &Built<'_>,
                 partner: Option<&Built<'_>>,
                 _: Part<'_, f64>,
                 bars: &mut EnergyBars<'_>,
                 lambda,
                 host: &mut Option<H>,
                 scratch| {
                    let partner = partner.map(|p| (p.blocks(), p.inputs()));
                    let direction = (dot.blocks(), dot.inputs());
                    let one;
                    let list: &[_] = match &partner {
                        Some((blocks, inputs)) => {
                            one = [(blocks, inputs)];
                            &one
                        }
                        None => &[],
                    };
                    class_energies_hvp_partnered(
                        gpu,
                        &counts,
                        &x.blocks(),
                        &x.inputs(),
                        (&direction.0, &direction.1),
                        list,
                        batch,
                        bars,
                        lambda,
                        host,
                        scratch,
                    )
                    .map(|(_, report)| report)
                },
            ),
        )?;
        reports.extend(got);
        first.get_or_insert((energies, phi));
        k += w;
        if k >= count {
            break;
        }
    }
    let (energies, phi) = first.ok_or_else(|| Error::config(format!("{WHO}: no chunk ran")))?;
    Ok(ScHessianProduct {
        energies,
        phi,
        reports,
    })
}

/// Directions `k .. k + w` of the stacked `d` (ḣ, Ḃ, ċ), each at its
/// `sizes`; an empty `d` stays empty.
fn stacked<'a>(
    d: &'a (Part<'a, f64>, Part<'a, f64>, Part<'a, f64>),
    (k, w): (usize, usize),
    (m2, bq, n_det): (usize, usize, usize),
) -> (Part<'a, f64>, Part<'a, f64>, Part<'a, f64>) {
    let take = |p: &'a Part<'a, f64>, l: usize| match p.is_empty() {
        true => part(p, 0, 0),
        false => part(p, k * l, w * l),
    };
    (take(&d.0, m2), take(&d.1, bq), take(&d.2, n_det))
}

/// [`sc_hessian_product`]'s name in its errors.
const WHO: &str = "nevpt2::sc_hessian_product";

/// One chunk of a product's directions, each with its partner where
/// `partners` is not empty, into the chunk's fields of the product, the
/// class walk backwards and its second order `walks`: the second given,
/// beside the value's and the direction's [`Built`], the partner's and
/// the direction's projected u. It returns the walk's energies, Φ and each
/// direction's report; `who` names the product in its errors.
#[allow(
    clippy::too_many_arguments,
    reason = "the products', the product's five fields apart, and the walks"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the projection, the partners' tangent, the adjoint's tangent, Φ's, X and A, and the sphere's terms, in order"
)]
#[allow(
    clippy::type_complexity,
    reason = "the directions and partners, the product's five fields and the walks' closures"
)]
#[track_caller]
fn chunk<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, R>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (vector, z, who): (Part<'_, f64>, Part<'_, f64>, &str),
    (directions, partners): (
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    ),
    (ht, lt, yt, xt, at): (
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
    ),
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut impl DeviceSliceMut<f64>,
    (walk, mut hvp): (
        impl FnOnce(
            &Built<'_>,
            &mut EnergyBars<'_>,
            (&mut PartMut<'_, f64>, usize),
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<ClassEnergies>,
        impl FnMut(
            &Built<'_>,
            &Built<'_>,
            Option<&Built<'_>>,
            Part<'_, f64>,
            &mut EnergyBars<'_>,
            (&mut PartMut<'_, f64>, usize),
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<R>,
    ),
) -> Result<(ClassEnergies, f64, Vec<R>)> {
    let (m, q, a) = (f.n_mo(), f.counts.aux, f.counts.act);
    let (m2, bq, n_det) = (m * m, q * m * m, vector.len());
    let count = directions.0.len() / m2;
    let partnered = !partners.0.is_empty();
    let n_p = usize::from(partnered) * count;
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let ni = i32::try_from(n_det).map_err(|_| {
        Error::config(format!(
            "{who}: {n_det} determinants are past the BLAS's 32-bit dispatch"
        ))
    })?;

    let (outputs, arrays) = (f.outputs_len(), f.arrays_len());
    let (mut value, mut rest) = split_at_mut(scratch, outputs);
    let (mut p_value, mut rest) = split_at_mut(&mut rest, outputs);
    let (mut tangents, mut rest) = split_at_mut(&mut rest, count * outputs);
    let (mut p_tangents, mut rest) = split_at_mut(&mut rest, n_p * outputs);
    let (mut bars, mut rest) = split_at_mut(&mut rest, arrays);
    let (mut bar_dot, mut rest) = split_at_mut(&mut rest, arrays);
    let (mut h_bar, mut rest) = split_at_mut(&mut rest, m2);
    let (mut lambda, mut rest) = split_at_mut(&mut rest, bq);
    let (mut y, mut rest) = split_at_mut(&mut rest, n_det);
    let (mut u, mut rest) = split_at_mut(&mut rest, count * n_det);
    let (mut p_u, mut rest) = split_at_mut(&mut rest, n_p * n_det);
    let (mut w_act, mut rest) = split_at_mut(&mut rest, a * a);
    let (mut dot, mut work_d) = split_at_mut(&mut rest, 1);
    // Not fb_recipes::dot: the BLAS's gemv sums in its own order, so it rounds otherwise.
    let mut inner = |x: &Part<'_, f64>, v: &Part<'_, f64>| -> Result<f64> {
        gpu.gemv(OP_T, ni, 1, 1.0, x, ni, v, 0.0, &mut dot)?;
        Ok(read(gpu, host, &dot)?[0])
    };

    // The unit root, and each u = ċ − (c·ċ) c, the partners' alike.
    let norm2 = inner(&vector, &vector)?;
    if (norm2 - 1.0).abs() > UNIT {
        return Err(Error::config(format!(
            "{who}: |c|² is {norm2:.17}: the vector must be a unit vector within {UNIT:e}"
        )));
    }
    let (h_dot, b_dot, c_dot) = directions;
    let one = Block::whole(&[n_det]);
    let mut project =
        |from: &Part<'_, f64>, to: &mut PartMut<'_, f64>, n: usize| -> Result<Vec<f64>> {
            #[allow(clippy::disallowed_methods, reason = "a double a direction")]
            let mut along = Vec::with_capacity(n);
            for k in 0..n {
                let cd = part(from, k * n_det, n_det);
                let ck = inner(&vector, &cd)?;
                let mut uk = part_mut(to, k * n_det, n_det);
                gpu.stream().copy_device(&mut uk, &cd)?;
                permute(gpu, -ck, (&vector, &one), 1.0, (&mut uk, &one))?;
                along.push(ck);
            }
            Ok(along)
        };
    let along = project(&c_dot, &mut u, count)?;
    project(&partners.2, &mut p_u, n_p)?;

    // The partners' builders' tangent, handed to the walk with their
    // directions, one a direction in order.
    let partner_outputs = match partnered {
        true => {
            builders_tangent(
                gpu,
                f,
                (h_mo, b_mo),
                strings,
                &vector,
                (partners.0, partners.1, part(&p_u, 0, n_p * n_det)),
                (&mut p_value, &mut p_tangents),
                host,
                &mut work_d,
            )?
            .1
        }
        false => Vec::new(),
    };
    let mut next = 0;

    // E_corr's adjoint and its tangent along (ḣ, Ḃ, u).
    let len_y = count * n_det;
    let (energies, reports) = adjoint_tangent(
        gpu,
        f,
        (h_mo, b_mo),
        strings,
        &vector,
        (h_dot, b_dot, part(&u, 0, len_y)),
        (
            walk,
            |x: &Built<'_>,
             dot: &Built<'_>,
             bars: &mut EnergyBars<'_>,
             lambda,
             host: &mut Option<H>,
             scratch| {
                let k = next;
                next += 1;
                let partner = partner_outputs.get(k).map(|p| &p.built);
                hvp(
                    x,
                    dot,
                    partner,
                    part(&u, k * n_det, n_det),
                    bars,
                    lambda,
                    host,
                    scratch,
                )
            },
        ),
        (&mut value, &mut tangents, &mut bars, &mut bar_dot),
        (&mut h_bar, &mut lambda, &mut y),
        (&mut *ht, &mut *lt, &mut *yt),
        host,
        &mut work_d,
    )?;

    // Φ's adjoint onto E_corr's, its tangent onto the product's, and X's
    // and A's tangents at the sums.
    let phi = zc::adjoint(
        gpu,
        f,
        (h_mo, b_mo),
        (&mut *sigma, strings),
        (&[1.0], vector),
        z,
        (&mut h_bar, &mut lambda, &mut y, &mut w_act),
        (&mut *host, &mut *work),
        &mut work_d,
    )?;
    phi_tangent(
        gpu,
        f,
        (h_mo, b_mo),
        (sigma, strings),
        vector,
        z,
        (b_dot, part(&u, 0, len_y)),
        (&mut *lt, &mut *yt),
        (&mut *host, &mut *work),
        &mut work_d,
    )?;
    source_tangent(
        gpu,
        f,
        (h_mo, b_mo),
        (part(&h_bar, 0, m2), part(&lambda, 0, bq)),
        (h_dot, b_dot),
        (part(&*ht, 0, count * m2), part(&*lt, 0, count * bq)),
        (&mut *xt, &mut *at),
    )?;

    // The sphere's terms: ẏ ← P ẏ − u (c·y) − c (u·y) − (c·ċ) P y.
    // Not fb_recipes::dot: the BLAS's gemv sums in its own order, so it rounds otherwise.
    let mut inner = |x: &Part<'_, f64>, v: &Part<'_, f64>| -> Result<f64> {
        gpu.gemv(OP_T, ni, 1, 1.0, x, ni, v, 0.0, &mut dot)?;
        Ok(read(gpu, host, &dot)?[0])
    };
    let yv = part(&y, 0, n_det);
    let cy = inner(&vector, &yv)?;
    for (k, &ck) in along.iter().enumerate() {
        let uk = part(&u, k * n_det, n_det);
        let uy = inner(&uk, &yv)?;
        let c_ydot = inner(&vector, &part(&*yt, k * n_det, n_det))?;
        let mut yk = part_mut(yt, k * n_det, n_det);
        let c_scale = -c_ydot - uy + ck * cy;
        permute(gpu, c_scale, (&vector, &one), 1.0, (&mut yk, &one))?;
        permute(gpu, -cy, (&uk, &one), 1.0, (&mut yk, &one))?;
        permute(gpu, -ck, (&yv, &one), 1.0, (&mut yk, &one))?;
    }
    Ok((energies, phi, reports))
}

/// What [`qd_sc_hessian_product`] returns beside the product.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct QdScHessianProduct {
    /// [`qd_adjoint()`]'s at the point: the pair walk's n² elements, ε_SA,
    /// γ̄_SA and the weights' bars.
    pub adjoint: QdAdjoint<Vec<ClassEnergies>>,
    /// Φ^SA = ⟨z, f^SA⟩ at the point.
    pub phi: f64,
    /// Per direction, the pair walk's report of its empty tuples.
    pub reports: Vec<QdEmptyReport>,
    /// ṗ_r of direction k at `k n + r`: the tangent of p_r =
    /// ∂(E\[W\] + Φ^SA)/∂w_r, the weights' explicit derivative, along the
    /// whole direction, its weight slot included (the module's "The QD
    /// product").
    pub p_dot: Vec<f64>,
}

/// [`qd_sc_hessian_product`]'s name in its errors.
const QD_SC_WHO: &str = "nevpt2::qd_sc_hessian_product";

/// The `(device, pinned, host work)` doubles of scratch
/// [`qd_sc_hessian_product`] takes at `f`'s shape over `roots` roots,
/// `count` sets, the sigma `sigma` lays out and the walk's `batch`, a
/// direction one set and a partnered direction two: the held head (the QD
/// builders' value twice, Ē and one direction's Ė, the base adjoint, the
/// moved ẏ, 𝒲 and the roots' overlaps, and a set's tangent and generator
/// u each) beside the more of [`qd_adjoint_tangent_scratch`]'s at SC's pair
/// walks (the transition dm3 bars held whole, n(n − 1) n_act⁶ twice among
/// them) and Φ^SA's at the roots, which take the rest in turn; the host end
/// the more of theirs; and the host work [`zc::adjoint`]'s at the roots. A
/// smaller scratch is taken in chunks of directions, as
/// [`sc_hessian_product`]'s, at least one direction's.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mcscf::nevpt2::hessian_product::{qd_sc_hessian_product_scratch, sc_hessian_product_scratch};
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::sc::Batch;
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let two = qd_sc_hessian_product_scratch(&f, &sigma, 2, 1, Batch::Width(0)).unwrap();
/// let more = qd_sc_hessian_product_scratch(&f, &sigma, 2, 3, Batch::Width(0)).unwrap();
/// let one = sc_hessian_product_scratch(&f, &sigma, 1, Batch::Width(0)).unwrap();
/// // Two roots hold every ordered pair's transition bars, more than one root's.
/// assert!(two.0 > one.0 + 2 * 4usize.pow(6));
/// assert!(more.0 > two.0);
/// ```
///
/// # Errors
/// The walks' scratch's and [`qd_adjoint_tangent_scratch`]'s.
pub fn qd_sc_hessian_product_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    roots: usize,
    count: usize,
    batch: Batch,
) -> Result<(usize, usize, usize)> {
    let n_det = sigma.dim(fb_ci::sigma::Layout::Full);
    let zc = zc::adjoint_scratch(f, roots, sigma);
    let (work, pinned) = qd_product_work(f, roots, n_det, batch, zc)?;
    Ok((
        qd_product_fixed(f, roots, n_det) + count * qd_product_set(f, roots, n_det) + work,
        pinned,
        zc.2,
    ))
}

/// The `(device, pinned)` doubles past the QD product's held head: the more
/// of [`qd_adjoint_tangent`]'s at SC's pair walks and Φ^SA's tangent's,
/// `zc` being [`zc::adjoint_scratch`]'s at the roots.
fn qd_product_work(
    f: &Functional,
    roots: usize,
    n_det: usize,
    batch: Batch,
    zc: (usize, usize, usize),
) -> Result<(usize, usize)> {
    let (ad, ap) = sc_effective_hamiltonian_adjoint_scratch(&f.counts, batch)?;
    let (hd, hp) = sc_effective_hamiltonian_hvp_scratch(&f.counts, batch)?;
    let (td, tp) = qd_adjoint_tangent_scratch(f, roots, n_det, (ad.max(hd), ap.max(hp)))?;
    Ok((td.max(phi_held(f, roots * n_det) + zc.0), tp.max(zc.1)))
}

/// The QD product's held head that no set takes: the builders' value and
/// the partners', Ē, Ė, the base adjoint, the moved ẏ, 𝒲 and four n × n
/// overlaps.
fn qd_product_fixed(f: &Functional, roots: usize, n_det: usize) -> usize {
    let (m, q, a) = (f.n_mo(), f.counts.aux, f.counts.act);
    let bars = qd_adjoint::arrays_len(f, roots).1;
    2 * qd_outputs_len(f, roots)
        + 2 * bars
        + m * m
        + q * m * m
        + 2 * roots * n_det
        + a * a
        + 4 * roots * roots
}

/// One set's share of the QD product's held head: its tangent and its u.
fn qd_product_set(f: &Functional, roots: usize, n_det: usize) -> usize {
    qd_outputs_len(f, roots) + roots * n_det
}

/// SC-QD-NEVPT2's Hessian-vector product of E\[W\] + Φ^SA in
/// (h, B, {c_r}) and, with a weight slot, in the weights, at the point
/// `(h_mo, b_mo, vectors)` and the weights `weights`, any symmetric `w` and
/// the fixed multipliers `z`
/// (the module's "The QD product"), all-electron, the pair walks SC's at
/// `batch`.
///
/// `vectors` are the roots over `strings` in the sigma's full layout,
/// stacked root r at `r n_det`, orthonormal; `sigma` the caller's over the
/// same strings (its integrals are left [`zc::adjoint`]'s). The directions
/// are stacked as [`qd_adjoint_tangent`] takes them, every ċ_r any vector:
/// direction k's ḣ at `k n_mo²`, Ḃ at `k n_aux n_mo²` and ċ_r at
/// `(k n + r) n_det`; the fourth entry is the weights' tangent ẇ, ẇ_r at
/// `k n + r`, or `None` at fixed weights. `partners` is empty, or one
/// partner a direction, its (ḣ, Ḃ, {ċ_r}) laid out and projected the same
/// way and no weight slot (the module's "The QD product"), handed to
/// [`sc_effective_hamiltonian_hvp_pooled`] with its direction, the pair
/// walks' rows and the base adjoint's perturbers lent from `pool`
/// ([`qd_sc_hessian_product_pool`]'s slabs at the roots) and back in it by
/// the return. Per
/// direction the product goes into `product`, [`product_len`] at
/// `n n_det` doubles a direction laid out field by field over the
/// directions: every ḣ̄ (`n_mo²` each), then every Λ̇, ẏ (every root's,
/// root r's at `r n_det`), Ẋ and Ȧ, ḣ̄ and Λ̇ in [`sc_adjoint`]'s layouts, ẏ
/// in the generators' image (the module's "The QD product"), Ẋ and Ȧ
/// [`source_tangent`]'s, and, where `product` holds `n n_det` doubles a
/// direction past them, every raw ẏ, laid as ẏ is (the module's "The raw
/// ẏ"). It returns [`qd_adjoint()`]'s result, Φ^SA, each
/// direction's [`QdEmptyReport`] and ṗ (the module's "The QD product").
/// The host end and `work` hold
/// [`qd_sc_hessian_product_scratch`]'s; the directions are taken in chunks
/// of the most `scratch` holds, all of them in one at
/// [`qd_sc_hessian_product_scratch`]'s over every set.
///
/// # Errors
/// `InvalidConfig`, before the adjoint runs, for a `partners` neither
/// empty nor one a direction, a scratch under one
/// direction's (two sets where partnered), an extent past the BLAS's
/// 32-bit dispatch, or two roots whose overlap is more than 1e-10 from
/// δ_rs; then [`qd_adjoint_tangent`]'s, the pair walks' (a partnered
/// pair past 1e-6 `Numerical`), [`qd_builders_tangent`]'s,
/// [`zc::adjoint`]'s, Φ^SA's and [`source_tangent`]'s; a gemm's, a read's,
/// a copy's or a permute's failure.
///
/// # Panics
/// [`qd_adjoint_tangent`]'s; if the host end is not home: an earlier read
/// failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the product is all-electron")]
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo()) && eq!(z.len(), f.n_mo() * f.n_mo()),
    "h and z are n_mo²"
)]
#[debug_requires(
    eq!(b_mo.len(), f.counts.aux * f.n_mo() * f.n_mo()),
    "B is n_aux n_mo²"
)]
#[debug_requires(
    eq!(vectors.len(), weights.len() * sigma.dim(fb_ci::sigma::Layout::Full))
        && eq!(w.len(), weights.len() * weights.len()),
    "a vector a weight, and W n × n"
)]
#[debug_requires(
    (0..weights.len()).all(|i| (0..i).all(|j| {
        w[i * weights.len() + j] == w[j * weights.len() + i]
    })),
    "W is symmetric"
)]
#[debug_requires(
    eq!(directions.0.len() % h_mo.len(), 0)
        && eq!(directions.1.len() * h_mo.len(), directions.0.len() * b_mo.len())
        && eq!(directions.2.len() * h_mo.len(), directions.0.len() * vectors.len()),
    "ḣ, Ḃ and every ċ_r are whole directions"
)]
#[debug_requires(
    eq!(
        directions.3.map_or(directions.0.len() * weights.len(), |w| w.len() * h_mo.len()),
        directions.0.len() * weights.len()
    ),
    "ẇ is one number a root and direction"
)]
#[debug_requires(
    directions.3.is_none_or(|w| w.chunks(weights.len().max(1)).all(|d| {
        d.iter().sum::<f64>().abs() <= 1e-12 * d.iter().map(|x| x.abs()).sum::<f64>()
    })),
    "each direction's ẇ sums to 0, so the weights stay an average"
)]
#[debug_requires(
    [0, directions.2.len()].map(|raw| {
        directions.0.len() / h_mo.len() * product_len(f, vectors.len()) + raw
    })
    .contains(&product.len()),
    "product holds every direction's fields, and every raw ẏ or none"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the integrals, the strings and sigma, the roots, W and z, the batch, the directions, the partners, the product and the three scratches"
)]
#[allow(
    clippy::type_complexity,
    reason = "the directions with their weight slot, as qd_adjoint_tangent takes them"
)]
#[track_caller]
pub fn qd_sc_hessian_product<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (weights, vectors): (&[f64], Part<'_, f64>),
    (w, z): (&[f64], Part<'_, f64>),
    batch: Batch,
    directions: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
    partners: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    product: &mut impl DeviceSliceMut<f64>,
    (host, work, pool): (&mut Option<H>, &mut [f64], &HeldPool),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<QdScHessianProduct> {
    let (h_dot, b_dot, c_dot, w_dot) = directions;
    let directions = (h_dot, b_dot, c_dot);
    let (m, q, n) = (f.n_mo(), f.counts.aux, weights.len());
    let ny = vectors.len();
    let n_det = ny / n.max(1);
    let (m2, bq) = (m * m, q * m * m);
    let count = directions.0.len() / m2;
    let partnered = !(partners.0.is_empty() && partners.1.is_empty() && partners.2.is_empty());
    let lens =
        |d: &(Part<'_, f64>, Part<'_, f64>, Part<'_, f64>)| (d.0.len(), d.1.len(), d.2.len());
    if partnered && lens(&partners) != lens(&directions) {
        return Err(Error::config(format!(
            "{QD_SC_WHO}: the partners are none or one a direction: {} doubles of ḣ, {} of Ḃ and \
             {} of ċ for {count} directions",
            partners.0.len(),
            partners.1.len(),
            partners.2.len()
        )));
    }
    let layout = fb_ci::sigma::Layout::Full;
    let zc = zc::lens(
        f,
        n,
        (
            sigma.dim(layout),
            sigma.scratch_len(layout),
            sigma.staging_len(),
        ),
    );
    let (need, _) = qd_product_work(f, n, n_det, batch, zc)?;
    let (fixed, per) = (
        qd_product_fixed(f, n, n_det),
        (1 + usize::from(partnered)) * qd_product_set(f, n, n_det),
    );
    let width = (scratch.len().saturating_sub(fixed + need) / per).min(count);
    if (count > 0 && width == 0) || scratch.len() < fixed + need {
        return Err(Error::config(format!(
            "{QD_SC_WHO}: the scratch is {} doubles, under the {} one direction takes",
            scratch.len(),
            fixed + need + per
        )));
    }

    let (mut ht, mut rest) = split_at_mut(product, count * m2);
    let (mut lt, mut rest) = split_at_mut(&mut rest, count * bq);
    let (mut yt, mut rest) = split_at_mut(&mut rest, count * ny);
    let (mut xt, mut rest) = split_at_mut(&mut rest, count * m2);
    let (mut at, mut raw) = split_at_mut(&mut rest, count * m2);
    let raws = !raw.is_empty();
    let sizes = (m2, bq, ny);
    #[allow(clippy::disallowed_methods, reason = "a report a direction")]
    let mut reports = Vec::with_capacity(count);
    #[allow(clippy::disallowed_methods, reason = "ṗ, n numbers a direction")]
    let mut p_dot = Vec::with_capacity(count * n);
    let mut first = None;
    let mut k = 0;
    loop {
        let width = width.min(count - k);
        let counts = f.counts;
        let (adjoint, phi, got, p_chunk) = qd_chunk(
            gpu,
            f,
            (h_mo, b_mo),
            (&mut *sigma, strings),
            (weights, vectors, z, QD_SC_WHO),
            (
                stacked(&directions, (k, width), sizes),
                w_dot.map(|w| &w[k * n..(k + width) * n]),
                stacked(&partners, (k, width), sizes),
            ),
            (
                &mut part_mut(&mut ht, k * m2, width * m2),
                &mut part_mut(&mut lt, k * bq, width * bq),
                &mut part_mut(&mut yt, k * ny, width * ny),
                &mut part_mut(&mut xt, k * m2, width * m2),
                &mut part_mut(&mut at, k * m2, width * m2),
            ),
            raws.then(|| part_mut(&mut raw, k * ny, width * ny))
                .as_mut(),
            (&mut *host, &mut *work),
            scratch,
            (
                |qd: &QdBuilt<'_>,
                 bars: &mut [EnergyBars<'_>],
                 lambda: (&mut PartMut<'_, f64>, usize),
                 transition: &mut Handoff<'_>,
                 host: &mut Option<H>,
                 scratch: &mut PartMut<'_, f64>| {
                    let mut lambda = lambda;
                    let len = sc_effective_hamiltonian_adjoint_seeds_host(&counts, n, 1);
                    let mut perturbers = Lender::lend(&pool, "the base adjoint's perturbers", len)?;
                    sc_effective_hamiltonian_adjoint_seeds(
                        gpu,
                        &counts,
                        &qd.blocks(),
                        &qd.pairs(),
                        &[w],
                        batch,
                        &mut [bars],
                        std::slice::from_mut(&mut lambda),
                        |_, bra, ket, rdms| transition(bra, ket, rdms),
                        &mut perturbers,
                        host,
                        scratch,
                    )
                },
                |x: &QdBuilt<'_>,
                 dot: &QdBuilt<'_>,
                 partner: Option<&QdBuilt<'_>>,
                 bars: &mut [EnergyBars<'_>],
                 (lambda, frozen): (&mut PartMut<'_, f64>, usize),
                 transition: &mut Handoff<'_>,
                 host: &mut Option<H>,
                 scratch: &mut PartMut<'_, f64>| {
                    let (blocks, pairs) = (dot.blocks(), dot.pairs());
                    let partner = partner.map(|p| (p.blocks(), p.pairs()));
                    let one;
                    let list: &[_] = match &partner {
                        Some((blocks, pairs)) => {
                            one = [(blocks, &pairs[..])];
                            &one
                        }
                        None => &[],
                    };
                    sc_effective_hamiltonian_hvp_pooled(
                        gpu,
                        &counts,
                        &x.blocks(),
                        &x.pairs(),
                        w,
                        batch,
                        &[(&blocks, &pairs[..])],
                        list,
                        bars,
                        (std::slice::from_mut(lambda), frozen),
                        |_, bra, ket, got| transition(bra, ket, got),
                        host,
                        scratch,
                        pool,
                    )
                    .and_then(|(_, reports)| {
                        reports.into_iter().next().ok_or_else(|| {
                            Error::config(format!("{QD_SC_WHO}: the walk reported no direction"))
                        })
                    })
                },
            ),
        )?;
        reports.extend(got);
        p_dot.extend(p_chunk);
        first.get_or_insert((adjoint, phi));
        k += width;
        if k >= count {
            break;
        }
    }
    let (adjoint, phi) =
        first.ok_or_else(|| Error::config(format!("{QD_SC_WHO}: no chunk ran")))?;
    Ok(QdScHessianProduct {
        adjoint,
        phi,
        reports,
        p_dot,
    })
}

/// `out = aᵀ x` over the `n` roots' stacked columns of `n_det` (`(n, n_det)`
/// as the BLAS takes them), `n × n` column-major, read back: element
/// `s + n r` is `a_s · x_r`.
fn overlaps<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    (a, x): (&Part<'_, f64>, &Part<'_, f64>),
    (n, n_det): (i32, i32),
    out: &mut PartMut<'_, f64>,
    host: &mut Option<H>,
) -> Result<Vec<f64>> {
    gpu.gemm(
        OP_T, OP_N, n, n, n_det, 1.0, a, n_det, x, n_det, 0.0, out, n,
    )?;
    read(gpu, host, &*out)
}

/// `a b` of two `n × n` column-major matrices.
#[allow(clippy::disallowed_macros, reason = "an n × n on the host")]
fn times(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for r in 0..n {
        for t in 0..n {
            out[t + n * r] = (0..n).map(|s| a[t + n * s] * b[s + n * r]).sum();
        }
    }
    out
}

/// `aᵀ` of an `n × n` column-major matrix.
fn transposed(a: &[f64], n: usize) -> Vec<f64> {
    (0..n * n).map(|k| a[k / n + n * (k % n)]).collect()
}

/// The root set's y terms' coefficients (the module's "The QD product"):
/// from the overlaps `S = Cᵀ C`, `Cᵀ Ẏ`, `Cᵀ Ȳ`, `Cᵀ U` and `Uᵀ Ȳ`, the
/// `n × n` matrices `[K_ẏ, K_ȳ, K_u, K_c]` of
/// `y = Ẏ K_ẏ + Ȳ K_ȳ + U K_u + C K_c`, each column-major.
fn root_set_terms(n: usize, [s, gd, gy, gu, py]: [&[f64]; 5]) -> [Vec<f64>; 4] {
    let mix = |terms: &[(f64, &[f64])]| -> Vec<f64> {
        (0..n * n)
            .map(|k| terms.iter().map(|(c, m)| c * m[k]).sum())
            .collect()
    };
    let (gut, gyt, gdt) = (transposed(gu, n), transposed(gy, n), transposed(gd, n));
    let alpha = mix(&[(-0.5, gy)]);
    let beta = mix(&[(0.5, py), (-0.5, &times(&gut, gy, n))]);
    let beta_s = times(&beta, s, n);
    let q = mix(&[
        (1.0, &times(gd, s, n)),
        (0.5, &times(gy, &gut, n)),
        (1.0, &times(&times(gu, &alpha, n), s, n)),
        (1.0, &times(s, &beta_s, n)),
    ]);
    let k_u = mix(&[(1.0, &times(&alpha, s, n)), (-0.5, &gyt)]);
    let k_c = mix(&[
        (1.0, &beta_s),
        (-1.0, &gdt),
        (-1.0, &times(&transposed(&alpha, n), &gut, n)),
        (-1.0, &times(&transposed(&beta, n), s, n)),
        (-0.5, &q),
        (0.5, &transposed(&q, n)),
    ]);
    [s.to_vec(), mix(&[(0.5, &gut)]), k_u, k_c]
}

/// One chunk of a QD product's directions, each with its partner where
/// `partners` is not empty (the directions' weight slot beside them), into
/// the chunk's fields of the product and `raw`, the raw ẏ where the caller
/// holds it, the pair walk backwards and its second order `walks`: the
/// second given, beside the value's and the direction's [`QdBuilt`], the partner's. It
/// returns [`qd_adjoint()`]'s result, Φ^SA and each direction's report.
#[allow(
    clippy::too_many_arguments,
    reason = "the products', the product's five fields apart, and the walks"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the overlaps, the projection, the partners' tangent, the adjoint's tangent, Φ^SA's, X and A, and the root set's terms, in order"
)]
#[allow(
    clippy::type_complexity,
    reason = "the directions and partners, the product's five fields and the walks' closures"
)]
#[track_caller]
fn qd_chunk<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, T, R>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (weights, vectors, z, who): (&[f64], Part<'_, f64>, Part<'_, f64>, &str),
    (directions, w_dot, partners): (
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        Option<&[f64]>,
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    ),
    (ht, lt, yt, xt, at): (
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
    ),
    raw: Option<&mut PartMut<'_, f64>>,
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut impl DeviceSliceMut<f64>,
    (walk, mut hvp): (
        impl FnOnce(
            &QdBuilt<'_>,
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Handoff<'_>,
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
        impl FnMut(
            &QdBuilt<'_>,
            &QdBuilt<'_>,
            Option<&QdBuilt<'_>>,
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Handoff<'_>,
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<R>,
    ),
) -> Result<(QdAdjoint<T>, f64, Vec<R>, Vec<f64>)> {
    let (m, q, a, n) = (f.n_mo(), f.counts.aux, f.counts.act, weights.len());
    let (m2, bq, ny) = (m * m, q * m * m, vectors.len());
    let n_det = ny / n;
    let count = directions.0.len() / m2;
    let partnered = !partners.0.is_empty();
    let n_p = usize::from(partnered) * count;
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let blas = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "{who}: {what} of {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let dims = (blas("n", n)?, blas("n_det", n_det)?);

    let (outputs, bars_len) = (qd_outputs_len(f, n), qd_adjoint::arrays_len(f, n).1);
    let (mut value, mut rest) = split_at_mut(scratch, outputs);
    let (mut p_value, mut rest) = split_at_mut(&mut rest, outputs);
    let (mut tangents, mut rest) = split_at_mut(&mut rest, count * outputs);
    let (mut p_tangents, mut rest) = split_at_mut(&mut rest, n_p * outputs);
    let (mut bars, mut rest) = split_at_mut(&mut rest, bars_len);
    let (mut bar_dot, mut rest) = split_at_mut(&mut rest, bars_len);
    let (mut h_bar, mut rest) = split_at_mut(&mut rest, m2);
    let (mut lambda, mut rest) = split_at_mut(&mut rest, bq);
    let (mut y, mut rest) = split_at_mut(&mut rest, ny);
    let (mut moved, mut rest) = split_at_mut(&mut rest, ny);
    let (mut u, mut rest) = split_at_mut(&mut rest, count * ny);
    let (mut p_u, mut rest) = split_at_mut(&mut rest, n_p * ny);
    let (mut w_act, mut rest) = split_at_mut(&mut rest, a * a);
    let (mut gram, mut work_d) = split_at_mut(&mut rest, 4 * n * n);

    let s = qd_orthonormal(gpu, &vectors, dims, &mut gram, host, who)?;
    // The partners' u alike.
    qd_generators(
        gpu,
        &vectors,
        dims,
        (&directions.2, &mut u),
        &mut gram,
        host,
    )?;
    qd_generators(
        gpu,
        &vectors,
        dims,
        (&partners.2, &mut p_u),
        &mut gram,
        host,
    )?;

    // The partners' QD builders' tangent at fixed weights, handed to the
    // walk with their directions, one a direction in order.
    let partner_outputs = match partnered {
        true => {
            qd_builders_tangent(
                gpu,
                f,
                weights,
                (h_mo, b_mo),
                strings,
                &vectors,
                (partners.0, partners.1, part(&p_u, 0, n_p * ny)),
                None,
                (&mut p_value, &mut p_tangents),
                host,
                &mut work_d,
            )?
            .1
        }
        false => Vec::new(),
    };
    let mut next = 0;

    // E[W]'s adjoint and its tangent along (ḣ, Ḃ, u).
    let (h_dot, b_dot, _) = directions;
    let len_y = count * ny;
    let (adjoint, reports, mut p_dot) = qd_adjoint_tangent(
        gpu,
        f,
        weights,
        (h_mo, b_mo),
        strings,
        &vectors,
        (h_dot, b_dot, part(&u, 0, len_y), w_dot),
        (
            walk,
            |x: &QdBuilt<'_>,
             dot: &QdBuilt<'_>,
             bars: &mut [EnergyBars<'_>],
             lambda: (&mut PartMut<'_, f64>, usize),
             transition: &mut Handoff<'_>,
             host: &mut Option<H>,
             scratch: &mut PartMut<'_, f64>| {
                let k = next;
                next += 1;
                let partner = partner_outputs.get(k).map(|p| &p.qd);
                hvp(x, dot, partner, bars, lambda, transition, host, scratch)
            },
        ),
        (&mut value, &mut tangents, &mut bars, &mut bar_dot),
        (&mut h_bar, &mut lambda, &mut y),
        (&mut *ht, &mut *lt, &mut *yt),
        host,
        &mut work_d,
    )?;

    let phi = qd_tail(
        gpu,
        f,
        (h_mo, b_mo),
        (sigma, strings),
        (weights, vectors, z),
        (h_dot, b_dot, part(&u, 0, len_y), w_dot),
        (&value, &tangents, outputs),
        (&mut h_bar, &mut lambda, &mut y),
        (&mut w_act, &mut moved, &mut gram),
        (ht, lt, yt, xt, at),
        raw,
        (&s, dims),
        &mut p_dot,
        (host, work),
        &mut work_d,
    )?;
    Ok((adjoint, phi, reports, p_dot))
}

/// The roots' overlaps `S = Cᵀ C` of `vectors` (`n × n` column-major),
/// each within 1e-10 of δ_rs.
///
/// # Errors
/// `InvalidConfig`, naming `who`, for two roots past it; a gemm's or a
/// read's failure.
pub(super) fn qd_orthonormal<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    vectors: &Part<'_, f64>,
    dims: (i32, i32),
    gram: &mut PartMut<'_, f64>,
    host: &mut Option<H>,
    who: &str,
) -> Result<Vec<f64>> {
    let n = usize::try_from(dims.0).unwrap_or(0);
    let s = overlaps(gpu, (vectors, vectors), dims, gram, host)?;
    for r in 0..n {
        for t in 0..n {
            let overlap = s[t + n * r];
            if (overlap - f64::from(u8::from(r == t))).abs() > UNIT {
                return Err(Error::config(format!(
                    "{who}: roots {t} and {r} overlap by {overlap:.17}: the vectors must \
                     be orthonormal within {UNIT:e}"
                )));
            }
        }
    }
    Ok(s)
}

/// Each of the raw directions `from`'s generator image into `to`, laid
/// alike: u_r = ċ_r − ½ Σ_s c_s (c_s·ċ_r + c_r·ċ_s) at the roots
/// `vectors` (the module's "The QD product").
///
/// # Errors
/// A gemm's, a read's, a copy's or a permute's failure.
fn qd_generators<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    vectors: &Part<'_, f64>,
    dims: (i32, i32),
    (from, to): (&Part<'_, f64>, &mut PartMut<'_, f64>),
    gram: &mut PartMut<'_, f64>,
    host: &mut Option<H>,
) -> Status {
    let ny = vectors.len();
    let n = usize::try_from(dims.0).unwrap_or(0);
    let n_det = ny / n.max(1);
    let one = Block::whole(&[n_det]);
    for k in 0..from.len() / ny.max(1) {
        let cd = part(from, k * ny, ny);
        let d = overlaps(gpu, (vectors, &cd), dims, gram, host)?;
        let mut uk = part_mut(to, k * ny, ny);
        gpu.stream().copy_device(&mut uk, &cd)?;
        for r in 0..n {
            let mut ur = part_mut(&mut uk, r * n_det, n_det);
            for t in 0..n {
                let coefficient = 0.5 * (d[t + n * r] + d[r + n * t]);
                permute(
                    gpu,
                    -coefficient,
                    (&part(vectors, t * n_det, n_det), &one),
                    1.0,
                    (&mut ur, &one),
                )?;
            }
        }
    }
    Ok(())
}

/// A QD chunk's tail past E\[W\]'s adjoint and its tangent (the module's
/// "The QD product"): Φ^SA's adjoint onto h̄, Λ and ȳ, its tangent onto
/// the product's Λ̇ and ẏ and its share of ṗ onto `p_dot`, the builders'
/// value and tangents read from `value` and `tangents` at `outputs`
/// doubles a set, X's and A's tangents at the sums, and every ẏ, copied to
/// `raw` where it is given, taken to the root set's terms over `u`, the
/// directions' generators, `s` the roots' overlaps. It returns Φ^SA.
///
/// # Errors
/// [`zc::adjoint`]'s, Φ^SA's tangent's and [`source_tangent`]'s; a gemm's,
/// a read's, a copy's or a permute's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[allow(
    clippy::too_many_arguments,
    reason = "qd_chunk's ends past the adjoint's tangent"
)]
#[allow(
    clippy::type_complexity,
    reason = "the directions, the held head's runs and the product's five fields"
)]
#[track_caller]
fn qd_tail<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (weights, vectors, z): (&[f64], Part<'_, f64>, Part<'_, f64>),
    (h_dot, b_dot, u, w_dot): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
    (value, tangents, outputs): (&PartMut<'_, f64>, &PartMut<'_, f64>, usize),
    (h_bar, lambda, y): (
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
    ),
    (w_act, moved, gram): (
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
    ),
    (ht, lt, yt, xt, at): (
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
    ),
    raw: Option<&mut PartMut<'_, f64>>,
    (s, dims): (&[f64], (i32, i32)),
    p_dot: &mut [f64],
    (host, work): (&mut Option<H>, &mut [f64]),
    work_d: &mut PartMut<'_, f64>,
) -> Result<f64> {
    let (m, q, a, n) = (f.n_mo(), f.counts.aux, f.counts.act, weights.len());
    let (m2, bq, ny) = (m * m, q * m * m, vectors.len());
    let n_det = ny / n;
    let count = h_dot.len() / m2;
    let one = Block::whole(&[n_det]);
    // Φ^SA's adjoint onto E[W]'s, its tangent onto the product's, and X's
    // and A's tangents at the sums.
    let phi = zc::adjoint(
        gpu,
        f,
        (h_mo, b_mo),
        (&mut *sigma, strings),
        (weights, vectors),
        z,
        (&mut *h_bar, &mut *lambda, &mut *y, &mut *w_act),
        (&mut *host, &mut *work),
        &mut *work_d,
    )?;
    let w_act_dot = phi_tangent_at(
        gpu,
        f,
        (h_mo, b_mo),
        (sigma, strings),
        (weights, vectors),
        z,
        (b_dot, part(&u, 0, u.len()), w_dot),
        (&mut *lt, &mut *yt),
        (&mut *host, &mut *work),
        &mut *work_d,
    )?;

    // Φ^SA's share of ṗ, p_r = ⟨𝒲, γ_r⟩ linear in γ_SA: ⟨𝒲̇, γ_r⟩ +
    // ⟨𝒲, γ̇_r⟩, the roots' dm1 and their tangents in the builders' value
    // and tangents.
    let w_now = read(gpu, host, &*w_act)?;
    let along = |p: &[f64], q: &[f64]| -> f64 { p.iter().zip(q).map(|(p, q)| p * q).sum() };
    let gammas = (0..n)
        .map(|r| read(gpu, host, &own_dm1(f, value, 0, r)))
        .collect::<Result<Vec<_>>>()?;
    for k in 0..count {
        for (r, gamma) in gammas.iter().enumerate() {
            let gamma_dot = read(gpu, host, &own_dm1(f, tangents, k * outputs, r))?;
            p_dot[k * n + r] +=
                along(&w_act_dot[k * a * a..(k + 1) * a * a], gamma) + along(&w_now, &gamma_dot);
        }
    }
    source_tangent(
        gpu,
        f,
        (h_mo, b_mo),
        (part(&*h_bar, 0, m2), part(&*lambda, 0, bq)),
        (h_dot, b_dot),
        (part(&*ht, 0, count * m2), part(&*lt, 0, count * bq)),
        (&mut *xt, &mut *at),
    )?;

    if let Some(raw) = raw {
        gpu.stream().copy_device(raw, &*yt)?;
    }
    // The root set's terms: y = K*(Σ_r ẏ_r c_rᵀ + ½ Σ_r [ȳ_r u_rᵀ −
    // (K_u ȳ_r) c_rᵀ]), as Ẏ K_ẏ + Ȳ K_ȳ + U K_u + C K_c.
    let yv = part(&*y, 0, ny);
    let gy = overlaps(gpu, (&vectors, &yv), dims, gram, host)?;
    for k in 0..count {
        let uk = part(&u, k * ny, ny);
        let gu = overlaps(gpu, (&vectors, &uk), dims, gram, host)?;
        let py = overlaps(gpu, (&uk, &yv), dims, gram, host)?;
        let mut yk = part_mut(yt, k * ny, ny);
        let gd = overlaps(gpu, (&vectors, &part(&yk, 0, ny)), dims, gram, host)?;
        let terms = root_set_terms(n, [s, &gd, &gy, &gu, &py]);
        gpu.stream().zero(moved)?;
        for (from, coefficients) in [
            (&part(&yk, 0, ny), &terms[0]),
            (&yv, &terms[1]),
            (&uk, &terms[2]),
            (&vectors, &terms[3]),
        ] {
            for r in 0..n {
                let mut to = part_mut(moved, r * n_det, n_det);
                for t in 0..n {
                    permute(
                        gpu,
                        coefficients[t + n * r],
                        (&part(from, t * n_det, n_det), &one),
                        1.0,
                        (&mut to, &one),
                    )?;
                }
            }
        }
        gpu.stream().copy_device(&mut yk, &*moved)?;
    }
    Ok(phi)
}

/// Root `r`'s own dm1 in one set of [`qd_builders_tangent`]'s outputs at
/// `at` of `of` ([`qd_outputs_len`]'s layout: the shared arrays, then each
/// root's own RDMs, dm1 first).
fn own_dm1<'a>(
    f: &Functional,
    of: &'a impl DeviceSlice<f64>,
    at: usize,
    r: usize,
) -> Part<'a, f64> {
    let a = f.counts.act;
    part(of, at + f.arrays_len() + r * own_len(a), a * a)
}

/// What [`qd_pc_hessian_product`] returns beside the product.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct QdPcHessianProduct {
    /// [`qd_adjoint()`]'s at the point: PC's pair walk's n² elements at the
    /// floor, ε_SA, γ̄_SA and the weights' bars.
    pub adjoint: QdAdjoint<Vec<pc::ClassEnergies>>,
    /// Φ^SA = ⟨z, f^SA⟩ at the point.
    pub phi: f64,
    /// Per direction, the Schur lifts on every model state: per ket and
    /// class its lift and t* in the direction's own units, and its null
    /// modes' overlap with each bra ([`PcQdLifts`]).
    pub lifts: Vec<PcQdLifts>,
    /// ṗ_r of direction k at `k n + r`, as [`QdScHessianProduct::p_dot`].
    pub p_dot: Vec<f64>,
}

/// [`qd_pc_hessian_product`]'s name in its errors.
const QD_PC_WHO: &str = "nevpt2::qd_pc_hessian_product";

/// The `(device, pinned)` doubles past the PC-QD product's held head: the
/// more of [`qd_adjoint_tangent`]'s at PC's pair walks (the walk
/// backwards', its second order's and the lifts') and Φ^SA's tangent's,
/// `zc` being [`zc::adjoint_scratch`]'s at the roots.
fn qd_pc_product_work(
    f: &Functional,
    roots: usize,
    n_det: usize,
    (batch, lwork): (Batch, usize),
    zc: (usize, usize, usize),
) -> Result<(usize, usize)> {
    let c = &f.counts;
    let (ad, ap) = pc_effective_hamiltonian_adjoint_scratch(c, roots, batch, lwork)?;
    let (hd, hp) = pc_effective_hamiltonian_hvp_scratch(c, roots, batch, lwork)?;
    let (ld, lp) = pc_effective_hamiltonian_lifts_scratch(c, n_det, roots, lwork)?;
    let (td, tp) =
        qd_adjoint_tangent_scratch(f, roots, n_det, (ad.max(hd).max(ld), ap.max(hp).max(lp)))?;
    Ok((td.max(phi_held(f, roots * n_det) + zc.0), tp.max(zc.1)))
}

/// The `(device, pinned, host work)` doubles of scratch
/// [`qd_pc_hessian_product`] takes at `f`'s shape over `roots` roots,
/// `count` sets, the sigma `sigma` lays out, the walk's `batch` and
/// `lwork` syevd's work at every order up to the largest basis: a
/// direction one set and a partnered one two, as
/// [`qd_sc_hessian_product_scratch`]'s; the held head that one's, every
/// root's base walks' S, K and S₁ and its bras' transition metrics beside
/// it (one store of them, ket after ket), and the more of [`qd_adjoint_tangent_scratch`]'s at PC's pair
/// walks and lifts and Φ^SA's. The caller adds one `i32` on the device and
/// one pinned.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mcscf::nevpt2::hessian_product::{pc_hessian_product_scratch, qd_pc_hessian_product_scratch};
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::sc::Batch;
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let two = qd_pc_hessian_product_scratch(&f, &sigma, 2, 1, (Batch::Width(0), 64)).unwrap();
/// let more = qd_pc_hessian_product_scratch(&f, &sigma, 2, 3, (Batch::Width(0), 64)).unwrap();
/// let one = pc_hessian_product_scratch(&f, &sigma, 1, (Batch::Width(0), 64)).unwrap();
/// // Two roots hold two kets' base walks and every ordered pair's bars.
/// assert!(two.0 > one.0 + 2 * 4usize.pow(6));
/// assert!(more.0 > two.0);
/// ```
///
/// # Errors
/// The walks' scratch's and [`qd_adjoint_tangent_scratch`]'s.
pub fn qd_pc_hessian_product_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    roots: usize,
    count: usize,
    (batch, lwork): (Batch, usize),
) -> Result<(usize, usize, usize)> {
    let n_det = sigma.dim(fb_ci::sigma::Layout::Full);
    let zc = zc::adjoint_scratch(f, roots, sigma);
    let (work, pinned) = qd_pc_product_work(f, roots, n_det, (batch, lwork), zc)?;
    Ok((
        qd_product_fixed(f, roots, n_det)
            + roots * store_len(&f.counts, roots)
            + count * qd_product_set(f, roots, n_det)
            + work,
        pinned,
        zc.2,
    ))
}

/// What PC-QD's walks hold between the walk backwards and the
/// directions': the store of every ket's base walks' matrices, ket after
/// ket and class after class, the base walks, per ket and class, and the
/// solver's flag.
struct PcQdWalks<'s, I> {
    store: PartMut<'s, f64>,
    bases: Vec<Held<Pooled>>,
    info: PartMut<'s, i32>,
    host_info: &'s mut Option<I>,
}

/// PC-QD's couplings backwards at H̄ = `w` over `qd`'s pairs at `floor`
/// onto `bars`, Λ and, through `transition`, each ordered pair's
/// transition bars, as `pc_adjoint`'s `pc_effective_hamiltonian_adjoint`
/// runs it, but each ket's classes with a solve through
/// `class_couplings_walk` with its report on `pool` and its S, K and S₁
/// and its bras' S^(J,I) and S₁^(J,I) kept in `store`, ket after ket: it
/// returns the n² elements and the base
/// walks, per ket and class (Sijrs's empty), as
/// [`pc_effective_hamiltonian_hvp`] takes them. With `held` an earlier
/// call's base walks (not empty), each ket's class is instead the fixed
/// walk at that held set and `store`'s matrices, and no base walk is
/// returned: every chunk of directions reads one set of matrices
/// (`docs/nevpt2_hessian.md`, "PC"). Sijrs is SC's at tr W.
#[allow(
    clippy::too_many_arguments,
    reason = "the QD walk's, the floor, the held walks and store, and PC's ends"
)]
#[allow(
    clippy::type_complexity,
    reason = "the held walks beside the store, the scratch and the flag they read"
)]
#[allow(
    clippy::disallowed_macros,
    reason = "the n² elements of eight classes, the forward's answer"
)]
#[track_caller]
pub(super) fn pc_qd_walk_back<H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    qd: &QdBuilt<'_>,
    (w, batch, floor): (&[f64], Batch, f64),
    bars: &mut [EnergyBars<'_>],
    (lambda, frozen): (&mut PartMut<'_, f64>, usize),
    transition: &mut Handoff<'_>,
    (host, host_info, pool): (&mut Option<H>, &mut Option<I>, &HeldPool),
    (held, store, scratch, info): (
        &[Held<Pooled>],
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, i32>,
    ),
) -> Result<(Vec<pc::ClassEnergies>, Vec<Held<Pooled>>)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (blocks, pairs) = (qd.blocks(), qd.pairs());
    let n = bars.len();
    if n == 0 || pairs.len() != n * n || w.len() != n * n {
        return Err(Error::config(format!(
            "{QD_PC_WHO}: {n} bar sets take {} pairs and a W of as many; given {} and {}",
            n * n,
            pairs.len(),
            w.len()
        )));
    }
    let act = counts.act;
    let (n2, n4, plen) = (act * act, act.pow(4), transition_len(act));
    let (mut pair_bars, mut work) = split_at_mut(scratch, (n - 1) * plen);
    let at = |i: usize, j: usize| i * n + j;
    let of_state = |j: usize| move |e: Error| e.with_context(format!("{QD_PC_WHO}: state {j}"));
    let none = || pc::ClassEnergy {
        energy: 0.0,
        dropped: 0,
        cut: 0.0,
        kept: 0.0,
        u: Vec::new(),
        g: Vec::new(),
    };
    let mut elements: Vec<Vec<pc::ClassEnergy>> = vec![Vec::new(); n * n];
    let fill = held.is_empty();
    if !fill && held.len() != n * Class::ALL.len() {
        return Err(Error::config(format!(
            "{QD_PC_WHO}: {} held walks for {n} kets of {} classes",
            held.len(),
            Class::ALL.len()
        )));
    }
    let mut bases = Vec::new();
    let (first, rest) = bars.split_at_mut(1);
    let shared = &mut first[0];
    let mut offset = 0;
    for j in 0..n {
        gpu.stream().zero(&mut pair_bars)?;
        let others: Vec<usize> = (0..n).filter(|&i| i != j).collect();
        // C_IJ reads the pair (J, I) and ket J.
        let bras: Vec<(&EnergyInputs<'_>, f64)> = others
            .iter()
            .map(|&i| (&pairs[at(j, i)], w[at(i, j)]))
            .collect();
        {
            let mut on = joined(&mut *shared, j.checked_sub(1).map(|r| &mut rest[r]));
            for &class in &Class::ALL {
                if class == Class::Sijrs {
                    for i in 0..n {
                        elements[at(i, j)].push(none());
                    }
                    if fill {
                        bases.push(Held::empty());
                    }
                    continue;
                }
                let len =
                    matrices_len(class, counts) + (n - 1) * transition_matrices_len(class, counts);
                let ket = (&pairs[at(j, j)], w[at(j, j)]);
                let (own, couplings) = if fill {
                    let (energy, couplings, base) = class_couplings_walk_pooled(
                        gpu,
                        class,
                        counts,
                        &blocks,
                        ket,
                        &bras,
                        (batch, floor),
                        None::<(&Held, _)>,
                        &mut on,
                        &mut pair_bars,
                        (&mut *lambda, frozen),
                        (Some(&mut part_mut(store, offset, len)), pool),
                        (&mut *host, &mut *host_info),
                        &mut work,
                        &mut *info,
                    )
                    .map_err(of_state(j))?;
                    bases.push(base);
                    (energy, couplings)
                } else {
                    let c = Class::ALL.iter().position(|&x| x == class).unwrap_or(0);
                    let (energy, couplings, _) = pc_adjoint::couplings_walk(
                        gpu,
                        class,
                        counts,
                        &blocks,
                        ket,
                        &bras,
                        (batch, floor),
                        (
                            Some((
                                &held[j * Class::ALL.len() + c],
                                Some(part(&*store, offset, len)),
                            )),
                            None,
                        ),
                        &mut on,
                        &mut pair_bars,
                        (&mut *lambda, frozen),
                        (None, false),
                        (&mut *host, &mut *host_info),
                        &mut work,
                        &mut *info,
                    )
                    .map_err(of_state(j))?;
                    (energy, couplings)
                };
                offset += len;
                for (&i, c) in others.iter().zip(couplings) {
                    elements[at(i, j)].push(pc::ClassEnergy {
                        energy: c,
                        u: Vec::new(),
                        g: Vec::new(),
                        ..own
                    });
                }
                elements[at(j, j)].push(pc::ClassEnergy {
                    u: Vec::new(),
                    g: Vec::new(),
                    ..own
                });
            }
        }
        for (b, &i) in others.iter().enumerate() {
            let base = b * plen;
            transition(
                j,
                i,
                [
                    part(&pair_bars, base, n2),
                    part(&pair_bars, base + n2, n4),
                    part(&pair_bars, base + n2 + n4, plen - n2 - n4),
                ],
            )?;
        }
    }
    // Sijrs once, at tr W, onto the shared bars.
    let trace: f64 = (0..n).map(|j| w[at(j, j)]).sum();
    let sijrs = sc_reverse(
        gpu,
        Class::Sijrs,
        counts,
        &blocks,
        &pairs[0],
        batch,
        Seed::Own {
            weight: trace,
            a: &[],
        },
        &mut joined(shared, None),
        (&mut *lambda, frozen),
        host,
        &mut work,
    )
    .map_err(of_state(0))?;
    let k = Class::ALL
        .iter()
        .position(|&c| c == Class::Sijrs)
        .unwrap_or(2);
    let elements = elements
        .into_iter()
        .enumerate()
        .map(|(e, mut classes)| {
            if e % (n + 1) == 0 {
                classes[k].energy = sijrs.energy;
            }
            let total = classes.iter().map(|c| c.energy).sum();
            let classes = <[pc::ClassEnergy; 8]>::try_from(classes)
                .map_err(|_| Error::config(format!("{QD_PC_WHO}: not eight classes")))?;
            Ok(pc::ClassEnergies { classes, total })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((elements, bases))
}

/// PC-QD-NEVPT2's Hessian-vector product of E\[W\] + Φ^SA in
/// (h, B, {c_r}) and, with a weight slot, in the weights (the module's
/// "PC-QD"; the port of `cpp-final:src/nevpt2/gradient/hessian_product.cpp`'s
/// `qd_pc_hessian_product`): [`qd_sc_hessian_product`] with PC's pair
/// walks in SC's places, every pair at the conditioning floor `floor`
/// (`[hessian] pc_floor`), `lwork` as [`qd_pc_hessian_product_scratch`]
/// takes it.
///
/// Its arguments are [`qd_sc_hessian_product`]'s, and the product, its
/// layout and ṗ the same. `partners` is empty or one a direction, laid out
/// as the directions but for ẇ, and pairs each direction with its partner
/// for the Schur lift's block refusal alone: PC has no empty perturbers,
/// so no walk reads it. It returns
/// [`qd_adjoint()`]'s result over PC's elements, Φ^SA, each direction's
/// [`PcQdLifts`] and ṗ. The host end and `work` hold
/// [`qd_pc_hessian_product_scratch`]'s, `info` and `host_info` one `i32`
/// each, and `pool` [`pc_hessian_product_pool`]'s slabs at the roots,
/// every one back in it by the return; the directions are taken in chunks
/// of the most `scratch` holds.
///
/// # Errors
/// `InvalidConfig`, before the adjoint runs, for a `partners` neither
/// empty nor one a direction, a scratch under one direction's (two sets
/// where partnered), an extent past the BLAS's 32-bit dispatch, or two
/// roots whose overlap is more than 1e-10 from δ_rs; then
/// [`qd_adjoint_tangent`]'s, the walks' (a class the energy refuses,
/// `InvalidConfig` for a `pool` with no free slab to hold a field, a ket
/// kept under 1e-10 of its metric's largest eigenvalue, `Numerical`
/// naming the state), the lifts', **`Numerical` for a direction whose
/// lifts and its partner's refuse a block** (`docs/nevpt2_hessian.md`,
/// "PC": a ket's null modes past 100 units of first-order overlap with
/// another state along both), naming every block with its coupling, class
/// and both t*, [`qd_builders_tangent`]'s, [`zc::adjoint`]'s, Φ^SA's and
/// [`source_tangent`]'s; a gemm's, a read's, a copy's or a permute's
/// failure.
///
/// # Panics
/// [`qd_adjoint_tangent`]'s; if the host end is not home: an earlier read
/// failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the product is all-electron")]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo()) && eq!(z.len(), f.n_mo() * f.n_mo()),
    "h and z are n_mo²"
)]
#[debug_requires(
    eq!(b_mo.len(), f.counts.aux * f.n_mo() * f.n_mo()),
    "B is n_aux n_mo²"
)]
#[debug_requires(
    eq!(vectors.len(), weights.len() * sigma.dim(fb_ci::sigma::Layout::Full))
        && eq!(w.len(), weights.len() * weights.len()),
    "a vector a weight, and W n × n"
)]
#[debug_requires(
    (0..weights.len()).all(|i| (0..i).all(|j| {
        w[i * weights.len() + j] == w[j * weights.len() + i]
    })),
    "W is symmetric"
)]
#[debug_requires(
    eq!(directions.0.len() % h_mo.len(), 0)
        && eq!(directions.1.len() * h_mo.len(), directions.0.len() * b_mo.len())
        && eq!(directions.2.len() * h_mo.len(), directions.0.len() * vectors.len()),
    "ḣ, Ḃ and every ċ_r are whole directions"
)]
#[debug_requires(
    eq!(
        directions.3.map_or(directions.0.len() * weights.len(), |w| w.len() * h_mo.len()),
        directions.0.len() * weights.len()
    ),
    "ẇ is one number a root and direction"
)]
#[debug_requires(
    directions.3.is_none_or(|w| w.chunks(weights.len().max(1)).all(|d| {
        d.iter().sum::<f64>().abs() <= 1e-12 * d.iter().map(|x| x.abs()).sum::<f64>()
    })),
    "each direction's ẇ sums to 0, so the weights stay an average"
)]
#[debug_requires(
    [0, directions.2.len()].map(|raw| {
        directions.0.len() / h_mo.len() * product_len(f, vectors.len()) + raw
    })
    .contains(&product.len()),
    "product holds every direction's fields, and every raw ẏ or none"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "qd_sc_hessian_product's, with the floor, lwork and PC's ends"
)]
#[allow(
    clippy::type_complexity,
    reason = "the directions with their weight slot, as qd_adjoint_tangent takes them"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the sizes, then each chunk's walk backwards, its lifts and its second order"
)]
#[track_caller]
pub fn qd_pc_hessian_product<H, I>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (weights, vectors): (&[f64], Part<'_, f64>),
    (w, z): (&[f64], Part<'_, f64>),
    (batch, floor, lwork): (Batch, f64, usize),
    directions: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
    partners: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    product: &mut impl DeviceSliceMut<f64>,
    (host, host_info, work, pool): (&mut Option<H>, &mut Option<I>, &mut [f64], &HeldPool),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<QdPcHessianProduct>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (h_dot, b_dot, c_dot, w_dot) = directions;
    let directions = (h_dot, b_dot, c_dot);
    let (m, q, n) = (f.n_mo(), f.counts.aux, weights.len());
    let ny = vectors.len();
    let n_det = ny / n.max(1);
    let (m2, bq) = (m * m, q * m * m);
    let count = directions.0.len() / m2;
    let partnered = !(partners.0.is_empty() && partners.1.is_empty() && partners.2.is_empty());
    let lens =
        |d: &(Part<'_, f64>, Part<'_, f64>, Part<'_, f64>)| (d.0.len(), d.1.len(), d.2.len());
    if partnered && lens(&partners) != lens(&directions) {
        return Err(Error::config(format!(
            "{QD_PC_WHO}: the partners are none or one a direction: {} doubles of ḣ, {} of Ḃ and \
             {} of ċ for {count} directions",
            partners.0.len(),
            partners.1.len(),
            partners.2.len()
        )));
    }
    let layout = fb_ci::sigma::Layout::Full;
    let zc = zc::lens(
        f,
        n,
        (
            sigma.dim(layout),
            sigma.scratch_len(layout),
            sigma.staging_len(),
        ),
    );
    let (need, _) = qd_pc_product_work(f, n, n_det, (batch, lwork), zc)?;
    let held = n * store_len(&f.counts, n);
    let (fixed, per) = (
        qd_product_fixed(f, n, n_det) + held,
        (1 + usize::from(partnered)) * qd_product_set(f, n, n_det),
    );
    let width = (scratch.len().saturating_sub(fixed + need) / per).min(count);
    if (count > 0 && width == 0) || scratch.len() < fixed + need {
        return Err(Error::config(format!(
            "{QD_PC_WHO}: the scratch is {} doubles, under the {} one direction takes",
            scratch.len(),
            fixed + need + per
        )));
    }

    let (store, mut scratch) = split_at_mut(scratch, held);
    let walks = RefCell::new(PcQdWalks {
        store,
        bases: Vec::new(),
        info: part_mut(info, 0, 1),
        host_info,
    });
    let (mut ht, mut rest) = split_at_mut(product, count * m2);
    let (mut lt, mut rest) = split_at_mut(&mut rest, count * bq);
    let (mut yt, mut rest) = split_at_mut(&mut rest, count * ny);
    let (mut xt, mut rest) = split_at_mut(&mut rest, count * m2);
    let (mut at, mut raw) = split_at_mut(&mut rest, count * m2);
    let raws = !raw.is_empty();
    let sizes = (m2, bq, ny);
    #[allow(clippy::disallowed_methods, reason = "a direction's lifts")]
    let mut lifts = Vec::with_capacity(count);
    #[allow(clippy::disallowed_methods, reason = "ṗ, n numbers a direction")]
    let mut p_dot = Vec::with_capacity(count * n);
    let mut first = None;
    let counts = f.counts;
    let mut k = 0;
    loop {
        let width = width.min(count - k);
        let mut next = k;
        let (adjoint, phi, got, p_chunk) = qd_chunk(
            gpu,
            f,
            (h_mo, b_mo),
            (&mut *sigma, strings),
            (weights, vectors, z, QD_PC_WHO),
            (
                stacked(&directions, (k, width), sizes),
                w_dot.map(|w| &w[k * n..(k + width) * n]),
                stacked(&partners, (k, width), sizes),
            ),
            (
                &mut part_mut(&mut ht, k * m2, width * m2),
                &mut part_mut(&mut lt, k * bq, width * bq),
                &mut part_mut(&mut yt, k * ny, width * ny),
                &mut part_mut(&mut xt, k * m2, width * m2),
                &mut part_mut(&mut at, k * m2, width * m2),
            ),
            raws.then(|| part_mut(&mut raw, k * ny, width * ny))
                .as_mut(),
            (&mut *host, &mut *work),
            &mut scratch,
            (
                |qd: &QdBuilt<'_>,
                 bars: &mut [EnergyBars<'_>],
                 lambda: (&mut PartMut<'_, f64>, usize),
                 transition: &mut Handoff<'_>,
                 host: &mut Option<H>,
                 scratch: &mut PartMut<'_, f64>| {
                    let mut held = walks.borrow_mut();
                    let PcQdWalks {
                        store,
                        bases,
                        info,
                        host_info,
                    } = &mut *held;
                    // The first chunk's base walks fill the store; every
                    // later chunk's are the fixed walks at them.
                    let (elements, walked) = pc_qd_walk_back(
                        gpu,
                        &counts,
                        qd,
                        (w, batch, floor),
                        bars,
                        lambda,
                        transition,
                        (host, &mut **host_info, pool),
                        (&*bases, store, scratch, info),
                    )?;
                    if bases.is_empty() {
                        *bases = walked;
                    }
                    Ok(elements)
                },
                |x: &QdBuilt<'_>,
                 dot: &QdBuilt<'_>,
                 partner: Option<&QdBuilt<'_>>,
                 bars: &mut [EnergyBars<'_>],
                 (lambda, frozen): (&mut PartMut<'_, f64>, usize),
                 transition: &mut Handoff<'_>,
                 host: &mut Option<H>,
                 scratch: &mut PartMut<'_, f64>| {
                    let at = next;
                    next += 1;
                    let mut held = walks.borrow_mut();
                    let PcQdWalks {
                        store,
                        bases,
                        info,
                        host_info,
                    } = &mut *held;
                    let pairs = x.pairs();
                    // The Schur lift on every model state, before the
                    // walk: along the direction and its partner (itself
                    // without one).
                    let mut lifts_of = |entries: &[EnergyInputs<'_>], raw: Part<'_, f64>| {
                        pc_effective_hamiltonian_lifts(
                            gpu,
                            (&counts, strings),
                            &pairs,
                            (bases, floor),
                            vectors,
                            &[(entries, raw)],
                            (&mut *host, &mut **host_info),
                            (&mut *scratch, &mut *info),
                        )?
                        .pop()
                        .ok_or_else(|| {
                            Error::config(format!("{QD_PC_WHO}: the lifts gave no direction"))
                        })
                    };
                    let raw = part(&directions.2, at * ny, ny);
                    let (own, other) = match partner {
                        Some(p) => {
                            let own = lifts_of(&dot.pairs(), raw)?;
                            (
                                own,
                                Some(lifts_of(&p.pairs(), part(&partners.2, at * ny, ny))?),
                            )
                        }
                        None => (lifts_of(&dot.pairs(), raw)?, None),
                    };
                    let blocks = own.refused(other.as_ref().unwrap_or(&own));
                    if !blocks.is_empty() {
                        let named: Vec<String> = blocks
                            .iter()
                            .map(|b| {
                                format!(
                                    "the coupling ({}, {})'s {:?}, ket {}'s null modes lifting \
                                     with t* {:.3e} along the direction and {:.3e} along its \
                                     partner",
                                    b.bra, b.ket, b.class, b.ket, b.steps[0], b.steps[1]
                                )
                            })
                            .collect();
                        return Err(Error::numerical(format!(
                            "{QD_PC_WHO}: direction {at} has no Hessian on {} block(s), each \
                             ket's null modes past {LIFT_OVERLAP} units of first-order overlap \
                             with the bra along both (Eq. qd-pcfail): {}",
                            blocks.len(),
                            named.join("; ")
                        )));
                    }
                    let len = store.len();
                    pc_effective_hamiltonian_hvp(
                        gpu,
                        &counts,
                        &x.blocks(),
                        &pairs,
                        w,
                        (batch, floor),
                        (bases, part(&*store, 0, len)),
                        &[(&dot.blocks(), &dot.pairs()[..])],
                        bars,
                        (std::slice::from_mut(lambda), frozen),
                        |_, j, i, got| transition(j, i, got),
                        (&mut *host, &mut **host_info),
                        (&mut *scratch, &mut *info),
                    )?;
                    Ok(own)
                },
            ),
        )?;
        lifts.extend(got);
        p_dot.extend(p_chunk);
        first.get_or_insert((adjoint, phi));
        k += width;
        if k >= count {
            break;
        }
    }
    let (adjoint, phi) =
        first.ok_or_else(|| Error::config(format!("{QD_PC_WHO}: no chunk ran")))?;
    Ok(QdPcHessianProduct {
        adjoint,
        phi,
        lifts,
        p_dot,
    })
}

/// What [`qd_pc_uniform_hessian_product`] returns beside the product.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct QdPcUniformHessianProduct {
    /// [`qd_adjoint()`]'s at the point: the uniform walk's n² elements at
    /// the floor, ε_SA, γ̄_SA and the weights' bars.
    pub adjoint: QdAdjoint<Vec<pc::ClassEnergies>>,
    /// Φ^SA = ⟨z, f^SA⟩ at the point.
    pub phi: f64,
    /// Per direction, each class's Schur lift of the stacked metric in
    /// [`Class::ALL`]'s order along the root set's path, ℓ and t* in the
    /// direction's own units (the module's "Uniform PC-QD").
    pub lifts: Vec<[Lift; 8]>,
    /// ṗ_r of direction k at `k n + r`, as [`QdScHessianProduct::p_dot`].
    pub p_dot: Vec<f64>,
}

/// [`qd_pc_uniform_hessian_product`]'s name in its errors.
const QD_PC_UNIFORM_WHO: &str = "nevpt2::qd_pc_uniform_hessian_product";

/// The `(device, pinned)` doubles past the uniform PC-QD product's held
/// head: the more of [`qd_uniform_adjoint_tangent_scratch`]'s at the
/// uniform walk backwards', its second order's and the lifts', and Φ^SA's
/// tangent's, `zc` being [`zc::adjoint_scratch`]'s at the roots.
fn qd_pc_uniform_product_work(
    f: &Functional,
    roots: usize,
    n_det: usize,
    (batch, lwork): (Batch, usize),
    zc: (usize, usize, usize),
) -> Result<(usize, usize)> {
    let c = &f.counts;
    let (ad, ap) = uniform_adjoint_scratch(c, roots, batch, lwork)?;
    let (hd, hp) = pc_effective_hamiltonian_uniform_hvp_scratch(c, roots, batch, lwork)?;
    let (ld, lp) = pc_effective_hamiltonian_uniform_lifts_scratch(c, n_det, roots, lwork)?;
    let walks = (ad.max(hd).max(ld), ap.max(hp).max(lp).max(c.act.pow(4)));
    let (td, tp) = qd_uniform_adjoint_tangent_scratch(f, roots, n_det, walks)?;
    Ok((td.max(phi_held(f, roots * n_det) + zc.0), tp.max(zc.1)))
}

/// The uniform QD product's held head that no set takes: the builders'
/// value, Ē, Ė, the base adjoint, the moved ẏ, 𝒲 and four n × n overlaps.
fn qd_uniform_product_fixed(f: &Functional, roots: usize, n_det: usize) -> usize {
    let (m, q, a) = (f.n_mo(), f.counts.aux, f.counts.act);
    let bars = qd_adjoint::arrays_len(f, roots).1;
    qd_uniform_outputs_len(f, roots)
        + 2 * bars
        + m * m
        + q * m * m
        + 2 * roots * n_det
        + a * a
        + 4 * roots * roots
}

/// One direction's share of the uniform QD product's held head: its
/// tangent and its u.
fn qd_uniform_product_set(f: &Functional, roots: usize, n_det: usize) -> usize {
    qd_uniform_outputs_len(f, roots) + roots * n_det
}

/// The `(device, pinned, host work)` doubles of scratch
/// [`qd_pc_uniform_hessian_product`] takes at `f`'s shape over `roots`
/// roots, `count` directions, the sigma `sigma` lays out, the walk's
/// `batch` and `lwork` syevd's work at every order up to the stacks': the
/// held head (the uniform builders' value, Ē and one direction's Ė, the
/// base adjoint, the moved ẏ, 𝒲 and the roots' overlaps, and a
/// direction's tangent and generator u each) beside the more of
/// [`qd_uniform_adjoint_tangent_scratch`]'s at the uniform walks and lifts
/// and Φ^SA's at the roots; the host end the more of theirs, `n_act⁴` at
/// least; and the host work [`zc::adjoint`]'s at the roots. The caller
/// adds one `i32` on the device and one pinned. A smaller scratch is taken
/// in chunks of directions, at least one direction's.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mcscf::nevpt2::hessian_product::{
///     qd_pc_hessian_product_scratch, qd_pc_uniform_hessian_product_scratch,
/// };
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::sc::Batch;
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let one = qd_pc_uniform_hessian_product_scratch(&f, &sigma, 2, 1, (Batch::Width(0), 64)).unwrap();
/// let more = qd_pc_uniform_hessian_product_scratch(&f, &sigma, 2, 3, (Batch::Width(0), 64)).unwrap();
/// // Each direction holds its tangent, the pairs' f3s among it.
/// assert!(more.0 >= one.0 + 2 * 2 * 2 * 4usize.pow(6));
/// ```
///
/// # Errors
/// The walks' scratch's and [`qd_uniform_adjoint_tangent_scratch`]'s.
pub fn qd_pc_uniform_hessian_product_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    roots: usize,
    count: usize,
    (batch, lwork): (Batch, usize),
) -> Result<(usize, usize, usize)> {
    let n_det = sigma.dim(fb_ci::sigma::Layout::Full);
    let zc = zc::adjoint_scratch(f, roots, sigma);
    let (work, pinned) = qd_pc_uniform_product_work(f, roots, n_det, (batch, lwork), zc)?;
    Ok((
        qd_uniform_product_fixed(f, roots, n_det)
            + count * qd_uniform_product_set(f, roots, n_det)
            + work,
        pinned,
        zc.2,
    ))
}

/// The slabs, in doubles, of the [`HeldPool`]
/// [`qd_pc_uniform_hessian_product`] holds its base walks' reports on and
/// lends its hvp's from, over `counts` at `roots` roots (the module's
/// "Uniform PC-QD"): [`pc_effective_hamiltonian_uniform_hvp_pool`]'s, then
/// every class with a solve and a tuple its base walk's seven, at `m` kept
/// modes of the stack's `roots · d`, charged at `m = roots · d`: U, V, M and
/// M_Δ `(roots d)²` each, its rows, y and ȳ, `roots · shares · tuples ·
/// roots d` each, and Δ `tuples`. A step's `mem_budget` makes each
/// through its `Budget`; the base walks are held across the call and
/// every slab is back by its return.
///
/// ```
/// use fb_mcscf::nevpt2::hessian_product::qd_pc_uniform_hessian_product_pool;
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::qd_hvp::pc_effective_hamiltonian_uniform_hvp_pool;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let hvp = pc_effective_hamiltonian_uniform_hvp_pool(&counts, 2).count();
/// // Seven classes with a solve, seven slabs each.
/// assert_eq!(qd_pc_uniform_hessian_product_pool(&counts, 2).count(), hvp + 7 * 7);
/// // Sr's stack is 2 · 27 on a side.
/// assert_eq!(qd_pc_uniform_hessian_product_pool(&counts, 2).max(), Some(54 * 54));
/// ```
pub fn qd_pc_uniform_hessian_product_pool(
    counts: &Counts,
    roots: usize,
) -> impl Iterator<Item = usize> {
    let hvp = pc_effective_hamiltonian_uniform_hvp_pool(counts, roots);
    let counts = *counts;
    let bases = (Class::ALL.into_iter())
        .filter(|&c| c != Class::Sijrs)
        .flat_map(move |c| {
            let (d, extent) = sizes(c, &counts);
            let count = tuples(c, &counts, extent);
            let big = roots * d;
            let rows = roots * shares(c) * count * big;
            std::iter::repeat_n(big * big, 4)
                .chain([rows, rows, count])
                .filter(move |&len| len > 0 && count > 0)
        });
    hvp.chain(bases)
}

/// What the uniform walks hold between the walk backwards and the
/// directions': the first chunk's base walks, a class each in
/// [`Class::ALL`]'s order, on the pool's slabs, the h̄ the last walk
/// backwards laid, and the solver's flag.
struct UniformWalks<'s, I> {
    bases: Vec<Held<Pooled>>,
    h_bar: Vec<f64>,
    info: PartMut<'s, i32>,
    host_info: &'s mut Option<I>,
}

/// The uniform couplings backwards at H̄ = `w` over `pairs` (n × n, as
/// [`qd_adjoint::pc_effective_hamiltonian_uniform_adjoint`] takes them)
/// at `floor` onto `bars` and Λ: each class by
/// `pc_adjoint::uniform_class_walk` at h = diag of
/// [`qd_adjoint::active_hamiltonian`]'s, the h
/// [`pc_effective_hamiltonian_uniform_hvp`] takes, its report on `pool`'s
/// slabs, then h̄ through h. It returns the n² elements, the base walks
/// (none with `held` given) and the h̄ the classes laid. With `held` an earlier
/// call's base walks, each class is the fixed walk at them, so every
/// chunk of directions reads one set of matrices (`docs/nevpt2_hessian.md`,
/// "PC").
#[allow(
    clippy::too_many_arguments,
    reason = "the uniform walk's, the held walks and PC's ends"
)]
#[allow(
    clippy::type_complexity,
    reason = "the elements, the pooled base walks and h̄"
)]
#[allow(
    clippy::disallowed_macros,
    reason = "h, h̄ and the n² elements of eight classes on the host"
)]
#[track_caller]
fn uniform_walk_back<H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    (qd, pairs): (&QdBuilt<'_>, &[EnergyInputs<'_>]),
    (w, batch, floor): (&[f64], Batch, f64),
    bars: &mut [EnergyBars<'_>],
    (lambda, frozen): (&mut PartMut<'_, f64>, usize),
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    (held, pool, scratch, info): (
        &[Held<Pooled>],
        &HeldPool,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, i32>,
    ),
) -> Result<(Vec<pc::ClassEnergies>, Vec<Held<Pooled>>, Vec<f64>)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let nn = pairs.len();
    let n = nn.isqrt();
    let fill = held.is_empty();
    if n == 0 || n * n != nn || w.len() != nn || bars.len() != nn {
        return Err(Error::config(format!(
            "{QD_PC_UNIFORM_WHO}: {nn} pairs take n × n of them, a W and a bar set each; given \
             W of {} and {} bar sets",
            w.len(),
            bars.len()
        )));
    }
    if !fill && held.len() != Class::ALL.len() {
        return Err(Error::config(format!(
            "{QD_PC_UNIFORM_WHO}: {} held walks for {} classes",
            held.len(),
            Class::ALL.len()
        )));
    }
    let whole = active_hamiltonian(gpu, pairs, host)?;
    let h: Vec<f64> = (0..nn)
        .map(|at| if at % (n + 1) == 0 { whole[at] } else { 0.0 })
        .collect();
    let refs: Vec<&EnergyInputs<'_>> = pairs.iter().collect();
    let blocks = qd.blocks();
    let mut h_bar = vec![0.0; nn];
    let mut columns = Vec::new();
    let mut bases = Vec::new();
    for (x, &class) in Class::ALL.iter().enumerate() {
        // Sijrs has no solve to hold.
        let at = (class != Class::Sijrs && !fill).then(|| &held[x]);
        let (column, base) = uniform_walk(
            gpu,
            class,
            counts,
            &blocks,
            &refs,
            (&h, w),
            (batch, floor),
            (at, None),
            fill.then_some(pool),
            bars,
            &mut h_bar,
            (&mut *lambda, frozen),
            (&mut *host, &mut *host_info),
            &mut *scratch,
            &mut *info,
        )?;
        columns.push(column);
        if fill {
            bases.push(base);
        }
    }
    uniform_through_h(gpu, pairs, &h_bar, bars, host)?;
    let elements = (0..nn)
        .map(|at| {
            let classes: Vec<pc::ClassEnergy> = columns.iter().map(|of| of[at].clone()).collect();
            let total = classes.iter().map(|c| c.energy).sum();
            let classes = <[pc::ClassEnergy; 8]>::try_from(classes)
                .map_err(|_| Error::config(format!("{QD_PC_UNIFORM_WHO}: not eight classes")))?;
            Ok(pc::ClassEnergies { classes, total })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((elements, bases, h_bar))
}

/// `h_bar` (n × n) through h_rs = ½ (a_rs + a_sr), a_rs = ⟨h1e − ½ K,
/// dm1_rs⟩ + ½ ⟨(tu|vw), dm2_rs⟩, `K_ps = Σ_k (pk|ks)`, onto `bars` as
/// [`qd_adjoint::pc_effective_hamiltonian_uniform_adjoint`] ends: onto
/// the first set's h1e and h2e bars from each pair's dm1 and dm2, and onto
/// pair (r, s)'s dm1 and dm2 bars from the shared h1e and h2e.
///
/// # Errors
/// A read's, a copy's or a permute's failure.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[allow(
    clippy::disallowed_macros,
    reason = "K and Σ h̄ dm1, n_act² doubles on the host"
)]
#[track_caller]
fn uniform_through_h<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    pairs: &[EnergyInputs<'_>],
    h_bar: &[f64],
    bars: &mut [EnergyBars<'_>],
    host: &mut Option<H>,
) -> Status {
    let n = pairs.len().isqrt();
    let fields = &pairs[0];
    let a = fields.h1e.len().isqrt();
    let h2e = read(gpu, host, &fields.h2e)?;
    // K_ps = Σ_k h2e[p, k, k, s].
    let k: Vec<f64> = (0..a * a)
        .map(|ps| {
            let (p, s) = (ps / a, ps % a);
            (0..a).map(|x| h2e[((p * a + x) * a + x) * a + s]).sum()
        })
        .collect();
    let square = Block::whole(&[a, a]);
    let four = Block::whole(&[a; 4]);
    let swapped = four.permuted(&[0, 2, 1, 3]);
    let mut dm1_sum = vec![0.0; a * a];
    for (at, pair) in pairs.iter().enumerate() {
        let e_bar = 0.5 * (h_bar[at] + h_bar[(at % n) * n + at / n]);
        let first = &mut bars[0];
        permute(
            gpu,
            e_bar,
            (&pair.dm1, &square),
            1.0,
            (&mut first.h1e, &square),
        )?;
        permute(
            gpu,
            0.5 * e_bar,
            (&pair.dm2, &swapped),
            1.0,
            (&mut first.h2e, &four),
        )?;
        let mine = &mut bars[at];
        permute(
            gpu,
            e_bar,
            (&fields.h1e, &square),
            1.0,
            (&mut mine.dm1, &square),
        )?;
        permute(
            gpu,
            0.5 * e_bar,
            (&fields.h2e, &swapped),
            1.0,
            (&mut mine.dm2, &four),
        )?;
        let dm1 = read(gpu, host, &pair.dm1)?;
        for (sum, d) in dm1_sum.iter_mut().zip(&dm1) {
            *sum += e_bar * d;
        }
        let mut bar = read(gpu, host, &mine.dm1)?;
        for (b, k) in bar.iter_mut().zip(&k) {
            *b -= 0.5 * e_bar * k;
        }
        put(gpu, host, &mut mine.dm1, bar.into_iter())?;
    }
    let first = &mut bars[0];
    let mut bar = read(gpu, host, &first.h2e)?;
    for (at, b) in bar.iter_mut().enumerate() {
        let (p, q, r, s) = (at / a.pow(3), (at / (a * a)) % a, (at / a) % a, at % a);
        if q == r {
            *b -= 0.5 * dm1_sum[p * a + s];
        }
    }
    put(gpu, host, &mut first.h2e, bar.into_iter())
}

/// Uniform PC-QD-NEVPT2's Hessian-vector product of E\[W\] + Φ^SA in
/// (h, B, {c_r}) and, with a weight slot, in the weights (the module's
/// "Uniform PC-QD"): [`qd_pc_hessian_product`] over
/// [`qd_uniform_adjoint_tangent`], the uniform walk in the pair walk's
/// place, every pair at the conditioning floor `floor` (`[hessian]
/// pc_floor`), `lwork` as [`qd_pc_uniform_hessian_product_scratch`] takes
/// it.
///
/// Its arguments are [`qd_pc_hessian_product`]'s but the partners, which it
/// takes none of, and the product, its layout and ṗ the same. It returns
/// [`qd_adjoint()`]'s result over the uniform elements, Φ^SA, each
/// direction's lifts and ṗ. The host end and `work` hold
/// [`qd_pc_uniform_hessian_product_scratch`]'s, `info` and `host_info` one
/// `i32` each, and `pool` [`qd_pc_uniform_hessian_product_pool`]'s slabs
/// at the roots (the base walks' reports and the hvp's), every one back in
/// it by the return; the directions are taken in chunks
/// of the most `scratch` holds.
///
/// # Errors
/// `InvalidConfig`, before the adjoint runs, for a scratch under one
/// direction's, an extent past the BLAS's 32-bit dispatch, or two roots
/// whose overlap is more than 1e-10 from δ_rs; then
/// [`qd_uniform_adjoint_tangent`]'s, the uniform walks' (a class the
/// energy refuses, a stack kept under 1e-10 of its metric's largest
/// eigenvalue, `Numerical` naming the class), the lifts',
/// [`zc::adjoint`]'s, Φ^SA's and [`source_tangent`]'s; a gemm's, a read's,
/// a copy's or a permute's failure.
///
/// # Panics
/// [`qd_uniform_adjoint_tangent`]'s; if the host end is not home: an
/// earlier read failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the product is all-electron")]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo()) && eq!(z.len(), f.n_mo() * f.n_mo()),
    "h and z are n_mo²"
)]
#[debug_requires(
    eq!(b_mo.len(), f.counts.aux * f.n_mo() * f.n_mo()),
    "B is n_aux n_mo²"
)]
#[debug_requires(
    eq!(vectors.len(), weights.len() * sigma.dim(fb_ci::sigma::Layout::Full))
        && eq!(w.len(), weights.len() * weights.len()),
    "a vector a weight, and W n × n"
)]
#[debug_requires(
    (0..weights.len()).all(|i| (0..i).all(|j| {
        w[i * weights.len() + j] == w[j * weights.len() + i]
    })),
    "W is symmetric"
)]
#[debug_requires(
    eq!(directions.0.len() % h_mo.len(), 0)
        && eq!(directions.1.len() * h_mo.len(), directions.0.len() * b_mo.len())
        && eq!(directions.2.len() * h_mo.len(), directions.0.len() * vectors.len()),
    "ḣ, Ḃ and every ċ_r are whole directions"
)]
#[debug_requires(
    eq!(
        directions.3.map_or(directions.0.len() * weights.len(), |w| w.len() * h_mo.len()),
        directions.0.len() * weights.len()
    ),
    "ẇ is one number a root and direction"
)]
#[debug_requires(
    directions.3.is_none_or(|w| w.chunks(weights.len().max(1)).all(|d| {
        d.iter().sum::<f64>().abs() <= 1e-12 * d.iter().map(|x| x.abs()).sum::<f64>()
    })),
    "each direction's ẇ sums to 0, so the weights stay an average"
)]
#[debug_requires(
    eq!(
        product.len(),
        directions.0.len() / h_mo.len() * product_len(f, vectors.len())
    ),
    "product holds every direction's"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "qd_pc_hessian_product's but the partners"
)]
#[allow(
    clippy::type_complexity,
    reason = "the directions with their weight slot, as qd_uniform_adjoint_tangent takes them"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the sizes, then each chunk's walk backwards, its lifts and its second order"
)]
#[track_caller]
pub fn qd_pc_uniform_hessian_product<H, I>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (weights, vectors): (&[f64], Part<'_, f64>),
    (w, z): (&[f64], Part<'_, f64>),
    (batch, floor, lwork): (Batch, f64, usize),
    directions: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
    product: &mut impl DeviceSliceMut<f64>,
    (host, host_info, work, pool): (&mut Option<H>, &mut Option<I>, &mut [f64], &HeldPool),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<QdPcUniformHessianProduct>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (h_dot, b_dot, c_dot, w_dot) = directions;
    let directions = (h_dot, b_dot, c_dot);
    let (m, q, n) = (f.n_mo(), f.counts.aux, weights.len());
    let ny = vectors.len();
    let n_det = ny / n.max(1);
    let (m2, bq) = (m * m, q * m * m);
    let count = directions.0.len() / m2;
    let layout = fb_ci::sigma::Layout::Full;
    let zc = zc::lens(
        f,
        n,
        (
            sigma.dim(layout),
            sigma.scratch_len(layout),
            sigma.staging_len(),
        ),
    );
    let (need, _) = qd_pc_uniform_product_work(f, n, n_det, (batch, lwork), zc)?;
    let (fixed, per) = (
        qd_uniform_product_fixed(f, n, n_det),
        qd_uniform_product_set(f, n, n_det),
    );
    let width = (scratch.len().saturating_sub(fixed + need) / per).min(count);
    if (count > 0 && width == 0) || scratch.len() < fixed + need {
        return Err(Error::config(format!(
            "{QD_PC_UNIFORM_WHO}: the scratch is {} doubles, under the {} one direction takes",
            scratch.len(),
            fixed + need + per
        )));
    }

    let walks = RefCell::new(UniformWalks {
        bases: Vec::new(),
        h_bar: Vec::new(),
        info: part_mut(info, 0, 1),
        host_info,
    });
    let (mut ht, mut rest) = split_at_mut(product, count * m2);
    let (mut lt, mut rest) = split_at_mut(&mut rest, count * bq);
    let (mut yt, mut rest) = split_at_mut(&mut rest, count * ny);
    let (mut xt, mut at) = split_at_mut(&mut rest, count * m2);
    let sizes = (m2, bq, ny);
    #[allow(clippy::disallowed_methods, reason = "a direction's lifts")]
    let mut lifts = Vec::with_capacity(count);
    #[allow(clippy::disallowed_methods, reason = "ṗ, n numbers a direction")]
    let mut p_dot = Vec::with_capacity(count * n);
    let mut first = None;
    let counts = f.counts;
    let mut k = 0;
    loop {
        let width = width.min(count - k);
        let mut next = k;
        let (adjoint, phi, got, p_chunk) = qd_uniform_chunk(
            gpu,
            f,
            (h_mo, b_mo),
            (&mut *sigma, strings),
            (weights, vectors, z),
            (
                stacked(&directions, (k, width), sizes),
                w_dot.map(|w| &w[k * n..(k + width) * n]),
            ),
            (
                &mut part_mut(&mut ht, k * m2, width * m2),
                &mut part_mut(&mut lt, k * bq, width * bq),
                &mut part_mut(&mut yt, k * ny, width * ny),
                &mut part_mut(&mut xt, k * m2, width * m2),
                &mut part_mut(&mut at, k * m2, width * m2),
            ),
            (&mut *host, &mut *work),
            scratch,
            (
                |qd: &QdBuilt<'_>,
                 pairs: &[EnergyInputs<'_>],
                 bars: &mut [EnergyBars<'_>],
                 lambda: (&mut PartMut<'_, f64>, usize),
                 host: &mut Option<H>,
                 scratch: &mut PartMut<'_, f64>| {
                    let mut held = walks.borrow_mut();
                    let UniformWalks {
                        bases,
                        h_bar,
                        info,
                        host_info,
                    } = &mut *held;
                    // The first chunk's base walks are kept; every later
                    // chunk's are the fixed walks at them.
                    let (elements, walked, laid) = uniform_walk_back(
                        gpu,
                        &counts,
                        (qd, pairs),
                        (w, batch, floor),
                        bars,
                        lambda,
                        (host, &mut **host_info),
                        (&*bases, pool, scratch, info),
                    )?;
                    if bases.is_empty() {
                        *bases = walked;
                    }
                    *h_bar = laid;
                    Ok(elements)
                },
                |(x, x_pairs): (&QdBuilt<'_>, &[EnergyInputs<'_>]),
                 (dot, dot_pairs): (&QdBuilt<'_>, &[EnergyInputs<'_>]),
                 bars: &mut [EnergyBars<'_>],
                 (lambda, frozen): (&mut PartMut<'_, f64>, usize),
                 host: &mut Option<H>,
                 scratch: &mut PartMut<'_, f64>| {
                    let at = next;
                    next += 1;
                    let mut held = walks.borrow_mut();
                    let UniformWalks {
                        bases,
                        h_bar,
                        info,
                        host_info,
                    } = &mut *held;
                    // The Schur lift of the stacked metric, before the
                    // walk: no bra overlaps a ket's null modes, so no block
                    // is refused here.
                    let raw = part(&directions.2, at * ny, ny);
                    let lift = pc_effective_hamiltonian_uniform_lifts(
                        gpu,
                        (&counts, strings),
                        x_pairs,
                        floor,
                        vectors,
                        &[(dot_pairs, raw)],
                        (&mut *host, &mut **host_info),
                        (&mut *scratch, &mut *info),
                    )?
                    .pop()
                    .ok_or_else(|| {
                        Error::config(format!("{QD_PC_UNIFORM_WHO}: the lifts gave no direction"))
                    })?;
                    pc_effective_hamiltonian_uniform_hvp(
                        gpu,
                        &counts,
                        &x.blocks(),
                        x_pairs,
                        w,
                        (batch, floor),
                        (bases, h_bar, pool),
                        &[(&dot.blocks(), dot_pairs)],
                        bars,
                        (std::slice::from_mut(lambda), frozen),
                        (&mut *host, &mut **host_info),
                        (&mut *scratch, &mut *info),
                    )?;
                    Ok(lift)
                },
            ),
        )?;
        lifts.extend(got);
        p_dot.extend(p_chunk);
        first.get_or_insert((adjoint, phi));
        k += width;
        if k >= count {
            break;
        }
    }
    let (adjoint, phi) =
        first.ok_or_else(|| Error::config(format!("{QD_PC_UNIFORM_WHO}: no chunk ran")))?;
    Ok(QdPcUniformHessianProduct {
        adjoint,
        phi,
        lifts,
        p_dot,
    })
}

/// One chunk of a uniform QD product's directions (their weight slot
/// beside them) into the chunk's fields of the product, the uniform walk
/// backwards and its second order `walks` as
/// [`qd_uniform_adjoint_tangent`] takes them: [`qd_chunk`] with that body
/// and no partners. It returns [`qd_adjoint()`]'s result, Φ^SA and each
/// direction's walk result.
#[allow(clippy::too_many_arguments, reason = "qd_chunk's but the partners")]
#[allow(
    clippy::type_complexity,
    reason = "the directions, the product's five fields and the walks' closures"
)]
#[track_caller]
fn qd_uniform_chunk<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, T, R>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (weights, vectors, z): (&[f64], Part<'_, f64>, Part<'_, f64>),
    (directions, w_dot): (
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        Option<&[f64]>,
    ),
    (ht, lt, yt, xt, at): (
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
    ),
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut impl DeviceSliceMut<f64>,
    walks: (
        impl FnOnce(
            &QdBuilt<'_>,
            &[EnergyInputs<'_>],
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
        impl FnMut(
            (&QdBuilt<'_>, &[EnergyInputs<'_>]),
            (&QdBuilt<'_>, &[EnergyInputs<'_>]),
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<R>,
    ),
) -> Result<(QdAdjoint<T>, f64, Vec<R>, Vec<f64>)> {
    let (m, q, a, n) = (f.n_mo(), f.counts.aux, f.counts.act, weights.len());
    let (m2, bq, ny) = (m * m, q * m * m, vectors.len());
    let n_det = ny / n;
    let count = directions.0.len() / m2;
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let blas = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "{QD_PC_UNIFORM_WHO}: {what} of {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let dims = (blas("n", n)?, blas("n_det", n_det)?);

    let (outputs, bars_len) = (qd_uniform_outputs_len(f, n), qd_adjoint::arrays_len(f, n).1);
    let (mut value, mut rest) = split_at_mut(scratch, outputs);
    let (mut tangents, mut rest) = split_at_mut(&mut rest, count * outputs);
    let (mut bars, mut rest) = split_at_mut(&mut rest, bars_len);
    let (mut bar_dot, mut rest) = split_at_mut(&mut rest, bars_len);
    let (mut h_bar, mut rest) = split_at_mut(&mut rest, m2);
    let (mut lambda, mut rest) = split_at_mut(&mut rest, bq);
    let (mut y, mut rest) = split_at_mut(&mut rest, ny);
    let (mut moved, mut rest) = split_at_mut(&mut rest, ny);
    let (mut u, mut rest) = split_at_mut(&mut rest, count * ny);
    let (mut w_act, mut rest) = split_at_mut(&mut rest, a * a);
    let (mut gram, mut work_d) = split_at_mut(&mut rest, 4 * n * n);

    let s = qd_orthonormal(gpu, &vectors, dims, &mut gram, host, QD_PC_UNIFORM_WHO)?;
    qd_generators(
        gpu,
        &vectors,
        dims,
        (&directions.2, &mut u),
        &mut gram,
        host,
    )?;

    // E[W]'s adjoint over the uniform pairs and its tangent along (ḣ, Ḃ, u).
    let (h_dot, b_dot, _) = directions;
    let (adjoint, reports, mut p_dot) = qd_uniform_adjoint_tangent(
        gpu,
        f,
        weights,
        (h_mo, b_mo),
        strings,
        &vectors,
        (h_dot, b_dot, part(&u, 0, count * ny), w_dot),
        walks,
        (&mut value, &mut tangents, &mut bars, &mut bar_dot),
        (&mut h_bar, &mut lambda, &mut y),
        (&mut *ht, &mut *lt, &mut *yt),
        host,
        &mut work_d,
    )?;
    let phi = qd_tail(
        gpu,
        f,
        (h_mo, b_mo),
        (sigma, strings),
        (weights, vectors, z),
        (h_dot, b_dot, part(&u, 0, count * ny), w_dot),
        (&value, &tangents, outputs),
        (&mut h_bar, &mut lambda, &mut y),
        (&mut w_act, &mut moved, &mut gram),
        (ht, lt, yt, xt, at),
        None,
        (&s, dims),
        &mut p_dot,
        (host, work),
        &mut work_d,
    )?;
    Ok((adjoint, phi, reports, p_dot))
}

/// What [`pc_hessian_product`] returns beside the product.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct PcHessianProduct {
    /// PC's class energies at the point, as `pc_adjoint`'s
    /// `class_energies_adjoint` returns them at the floor.
    pub energies: pc::ClassEnergies,
    /// Φ = ⟨z, f⟩ at the point.
    pub phi: f64,
    /// Per direction, each class's Schur lift in [`Class::ALL`]'s order
    /// along the direction's CI part (the module's "PC"), ℓ and t* in the
    /// direction's own units; Sijrs's, with no metric, lifts nothing.
    pub lifts: Vec<[Lift; 8]>,
}

/// What Sijrs and a class whose path moves no null mode lift: nothing.
const NO_LIFT: Lift = Lift {
    null: 0,
    lift: 0.0,
    step: f64::INFINITY,
};

/// A ket's base walks' S, K and S₁ over `roots` roots held one class after
/// another, every class with a solve in [`Class::ALL`]'s order
/// ([`matrices_len`] each), each with its `roots − 1` bras' S^(J,I) and
/// S₁^(J,I) after it ([`transition_matrices_len`] each).
pub(super) fn store_len(counts: &Counts, roots: usize) -> usize {
    Class::ALL
        .iter()
        .filter(|&&c| c != Class::Sijrs)
        .map(|&c| {
            matrices_len(c, counts) + roots.saturating_sub(1) * transition_matrices_len(c, counts)
        })
        .sum()
}

/// The `(device, pinned)` doubles PC's walks take over `n_det`
/// determinants: the most of the walk backwards', each class's second
/// order (Sijrs's SC's) and the lift's (u's norm and Γ(u, u) held before
/// the more of a lift's and a transition RDM's tile of one determinant).
pub(super) fn pc_walks(
    counts: &Counts,
    n_det: usize,
    batch: Batch,
    lwork: usize,
) -> Result<(usize, usize)> {
    let n = counts.act;
    let rdms = n.pow(2) + n.pow(4) + n.pow(6);
    let (mut device, mut pinned) =
        pc_adjoint::class_energies_adjoint_scratch(counts, batch, lwork)?;
    for &class in &Class::ALL {
        let (d, p) = match class {
            Class::Sijrs => sc_hvp::hvp_scratch(class, counts, batch)?,
            _ => {
                let (ld, lp) = lift_scratch(class, counts, lwork)?;
                let (hd, hp) = pc_hvp::hvp_scratch(class, counts, batch, lwork)?;
                let lift = 1 + rdms + ld.max(rdm3_scratch_len(n, n_det, 1, Parity::None));
                (hd.max(lift), hp.max(lp))
            }
        };
        device = device.max(d);
        pinned = pinned.max(p);
    }
    Ok((device, pinned))
}

/// The `(device, pinned)` doubles past [`pc_hessian_product`]'s held
/// head: the more of the adjoint's tangent's at PC's walks and Φ's
/// tangent's, `zc` being [`zc::adjoint_scratch`]'s at one root.
fn pc_product_work(
    f: &Functional,
    n_det: usize,
    (batch, lwork): (Batch, usize),
    zc: (usize, usize, usize),
) -> Result<(usize, usize)> {
    let walks = pc_walks(&f.counts, n_det, batch, lwork)?;
    let (td, tp) = f.adjoint_tangent_scratch(n_det, walks)?;
    Ok((td.max(phi_held(f, n_det) + zc.0), tp.max(zc.1)))
}

/// The `(device, pinned, host work)` doubles of scratch
/// [`pc_hessian_product`] takes at `f`'s shape over `count` directions,
/// the sigma `sigma` lays out, the walk's `batch` and `lwork` syevd's work
/// at every order up to the largest basis (as `pc_adjoint`'s
/// `class_energies_adjoint_scratch` takes it): [`sc_hessian_product_scratch`]'s
/// held head with no partners, the base walks' S, K and S₁ beside it (one
/// store of them, every class with a solve), and the more of
/// [`Functional::adjoint_tangent_scratch`]'s at PC's walks and
/// [`phi_tangent_scratch`]'s. A smaller scratch is taken in chunks of
/// directions (the module's "Batched from the budget"), at least one
/// direction's. The caller adds one `i32` on the device and one pinned.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mcscf::nevpt2::hessian_product::{pc_hessian_product_scratch, phi_tangent_scratch};
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::sc::Batch;
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let one = pc_hessian_product_scratch(&f, &sigma, 1, (Batch::Width(0), 64)).unwrap();
/// let two = pc_hessian_product_scratch(&f, &sigma, 2, (Batch::Width(0), 64)).unwrap();
/// assert_eq!(two.0 - one.0, f.outputs_len() + 36);
/// assert_eq!(one.2, phi_tangent_scratch(&f, &sigma).2);
/// ```
///
/// # Errors
/// The walks' scratch's and [`Functional::adjoint_tangent_scratch`]'s.
pub fn pc_hessian_product_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    count: usize,
    (batch, lwork): (Batch, usize),
) -> Result<(usize, usize, usize)> {
    let n_det = sigma.dim(fb_ci::sigma::Layout::Full);
    let zc = zc::adjoint_scratch(f, 1, sigma);
    let (work, pinned) = pc_product_work(f, n_det, (batch, lwork), zc)?;
    Ok((
        product_fixed(f, n_det) + store_len(&f.counts, 1) + count * product_set(f, n_det) + work,
        pinned,
        zc.2,
    ))
}

/// The slabs, in doubles, of the [`HeldPool`] [`qd_sc_hessian_product`]
/// lends its rows from over `counts` at `roots`: its pair walks',
/// [`sc_effective_hamiltonian_hvp_pool`]'s, then one for the base
/// adjoint's perturbers, [`sc_effective_hamiltonian_adjoint_seeds_host`]'s
/// at one seed, which the walks take in turn. A step's `mem_budget` makes
/// each through its `Budget`; every call hands them back by its return.
///
/// ```
/// use fb_mcscf::nevpt2::hessian_product::qd_sc_hessian_product_pool;
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::qd_hvp::sc_effective_hamiltonian_hvp_pool;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let walks = sc_effective_hamiltonian_hvp_pool(&counts, 2).count();
/// assert_eq!(qd_sc_hessian_product_pool(&counts, 2).count(), walks + 1);
/// // The adjoint's: (2 states (1 + 1) + 2) of the 66 perturbers' rows, and
/// // the largest class's 20 for its one seed.
/// assert_eq!(qd_sc_hessian_product_pool(&counts, 2).last(), Some(6 * 66 + 20));
/// ```
pub fn qd_sc_hessian_product_pool(counts: &Counts, roots: usize) -> impl Iterator<Item = usize> {
    sc_effective_hamiltonian_hvp_pool(counts, roots)
        .chain(std::iter::once(
            sc_effective_hamiltonian_adjoint_seeds_host(counts, roots, 1),
        ))
        .filter(|&len| len > 0)
}

/// The slabs, in doubles, of the [`HeldPool`] [`pc_hessian_product`]
/// (`roots` 1) or [`qd_pc_hessian_product`] (`roots` its roots) holds its
/// base walks' reports on over `counts` (the module's "PC"): every root's
/// every class with a solve four, U, V, M and M_Δ, each that class's `d²`
/// (U is `d × m` and M and M_Δ `m × m`, at `m ≤ d` kept modes), and its
/// rows, y and ȳ `shares · tuples · d` each, the bras' y and ȳ
/// `(roots − 1) · tuples · d` each (none at one root) and Δ `tuples`; then one for
/// the rows a class's product carries from one fixed walk to the next
/// (`docs/nevpt2_hessian.md`, "What it holds"), the largest class's
/// `(shares + bras) · tuples · d + tuples` at `roots − 1` bras, the
/// classes' products running one at a time. A step's `mem_budget` makes
/// each through its `Budget`; every call hands them back by its return,
/// so one pool serves the calls in turn.
///
/// ```
/// use fb_mcscf::nevpt2::hessian_product::pc_hessian_product_pool;
/// use fb_mcscf::nevpt2::integrals::Counts;
///
/// let counts = Counts { aux: 10, core: 2, act: 4, virt: 5 };
/// // Seven classes with a solve, per root four slabs and three of rows
/// // each (five with a bra), and the product's rows'.
/// assert_eq!(pc_hessian_product_pool(&counts, 1).count(), 7 * 7 + 1);
/// assert_eq!(pc_hessian_product_pool(&counts, 2).count(), 2 * 7 * 9 + 1);
/// // Sr's and Si's metrics are n_act³ on a side.
/// assert_eq!(pc_hessian_product_pool(&counts, 1).max(), Some(4usize.pow(6)));
/// // The rows': Srsi's two shares of its 50 tuples at d = 4, and Δ̇; with
/// // a bra, Srs's share and the bra's of its 25 at d = 16.
/// assert_eq!(pc_hessian_product_pool(&counts, 1).last(), Some(2 * 50 * 4 + 50));
/// assert_eq!(pc_hessian_product_pool(&counts, 2).last(), Some(2 * 25 * 16 + 25));
/// ```
pub fn pc_hessian_product_pool(counts: &Counts, roots: usize) -> impl Iterator<Item = usize> {
    let counts = *counts;
    let classes = Class::ALL.into_iter().filter(|&c| c != Class::Sijrs);
    let bras = roots.saturating_sub(1);
    let rows = classes
        .clone()
        .map(|c| pc_hvp::rows_len(c, &counts, bras, sizes(c, &counts).0))
        .max()
        .unwrap_or(0);
    (0..roots)
        .flat_map(move |_| {
            (classes.clone()).flat_map(move |c| {
                let (d, extent) = sizes(c, &counts);
                let count = tuples(c, &counts, extent);
                let (own, theirs) = (shares(c) * count * d, bras * count * d);
                std::iter::repeat_n(d * d, 4)
                    .chain([own, own, theirs, theirs, count])
                    .filter(|&len| len > 0)
            })
        })
        .chain(std::iter::once(rows))
}

/// [`pc_hessian_product`]'s name in its errors.
const PC_WHO: &str = "nevpt2::pc_hessian_product";

/// What PC's walks hold between the base walk and the directions': the
/// store of the base walks' matrices, each class's base walk, the first
/// chunk's energies and the solver's flag.
struct PcWalks<'s, I> {
    store: PartMut<'s, f64>,
    bases: Vec<Held<Pooled>>,
    energies: Option<pc::ClassEnergies>,
    info: PartMut<'s, i32>,
    host_info: &'s mut Option<I>,
}

/// PC-NEVPT2's Hessian-vector product of E_corr + Φ in (h, B, c) at the
/// point `(h_mo, b_mo, vector)` and the fixed multipliers `z` (the
/// module's "PC"), one root of weight 1, all-electron, the class walks
/// PC's at `batch` and the conditioning floor `floor` (`[hessian]
/// pc_floor`), `lwork` as [`pc_hessian_product_scratch`] takes it.
///
/// It is [`sc_hessian_product`] with PC's walks in SC's places and no
/// partners: `vector`, `sigma`, the directions and `product` are as there,
/// [`product_len`] doubles a direction field by field. It returns PC's
/// class energies, Φ and each direction's lifts. The host end and `work`
/// hold [`pc_hessian_product_scratch`]'s, `info` and `host_info` one
/// `i32` each, and `pool` [`pc_hessian_product_pool`]'s slabs at one
/// root, every one back in it by the return; the directions are taken in chunks of the most `scratch`
/// holds, all of them in one at [`pc_hessian_product_scratch`]'s over
/// every direction.
///
/// # Errors
/// `InvalidConfig`, before the adjoint runs, for a scratch under one
/// direction's, an extent past the BLAS's 32-bit dispatch, or a `vector`
/// whose |c|² is more than 1e-10 from 1; then [`adjoint_tangent`]'s, the
/// walks' (a class the energy refuses, `InvalidConfig` for a `pool` with
/// no free slab to hold a field, a base walk kept under 1e-10 of its
/// metric's largest eigenvalue, `Numerical`), [`builders_tangent`]'s,
/// [`zc::adjoint`]'s, [`phi_tangent`]'s and [`source_tangent`]'s; a
/// `trans_rdm3`'s, a gemv's, a read's, a copy's or a permute's failure.
///
/// # Panics
/// [`adjoint_tangent`]'s; if the host end is not home: an earlier read
/// failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the product is all-electron")]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo()) && eq!(z.len(), f.n_mo() * f.n_mo()),
    "h and z are n_mo²"
)]
#[debug_requires(
    eq!(b_mo.len(), f.counts.aux * f.n_mo() * f.n_mo()),
    "B is n_aux n_mo²"
)]
#[debug_requires(
    eq!(directions.0.len() % h_mo.len(), 0)
        && eq!(directions.1.len() * h_mo.len(), directions.0.len() * b_mo.len())
        && eq!(directions.2.len() * h_mo.len(), directions.0.len() * vector.len()),
    "ḣ, Ḃ and ċ are whole directions"
)]
#[debug_requires(
    eq!(
        product.len(),
        directions.0.len() / h_mo.len() * product_len(f, vector.len())
    ),
    "product holds every direction's"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "sc_hessian_product's but the partners, with the floor and the solver's flag"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the sizes, then each chunk's walks backwards and their second order"
)]
#[track_caller]
pub fn pc_hessian_product<H, I>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    vector: Part<'_, f64>,
    z: Part<'_, f64>,
    (batch, floor, lwork): (Batch, f64, usize),
    directions: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    product: &mut impl DeviceSliceMut<f64>,
    (host, host_info, work, pool): (&mut Option<H>, &mut Option<I>, &mut [f64], &HeldPool),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<PcHessianProduct>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (m, q) = (f.n_mo(), f.counts.aux);
    let (m2, bq, n_det) = (m * m, q * m * m, vector.len());
    let count = directions.0.len() / m2;
    let layout = fb_ci::sigma::Layout::Full;
    let zc = zc::lens(
        f,
        1,
        (
            sigma.dim(layout),
            sigma.scratch_len(layout),
            sigma.staging_len(),
        ),
    );
    let (need, _) = pc_product_work(f, n_det, (batch, lwork), zc)?;
    let held = store_len(&f.counts, 1);
    let (fixed, per) = (product_fixed(f, n_det) + held, product_set(f, n_det));
    let width = (scratch.len().saturating_sub(fixed + need) / per).min(count);
    if (count > 0 && width == 0) || scratch.len() < fixed + need {
        return Err(Error::config(format!(
            "{PC_WHO}: the scratch is {} doubles, under the {} one direction takes",
            scratch.len(),
            fixed + need + per
        )));
    }

    let (store, mut scratch) = split_at_mut(scratch, held);
    let walks = RefCell::new(PcWalks {
        store,
        bases: Vec::new(),
        energies: None,
        info: part_mut(info, 0, 1),
        host_info,
    });
    let (mut ht, mut rest) = split_at_mut(product, count * m2);
    let (mut lt, mut rest) = split_at_mut(&mut rest, count * bq);
    let (mut yt, mut rest) = split_at_mut(&mut rest, count * n_det);
    let (mut xt, mut at) = split_at_mut(&mut rest, count * m2);
    let sizes = (m2, bq, n_det);
    let none = (part(&h_mo, 0, 0), part(&h_mo, 0, 0), part(&h_mo, 0, 0));
    #[allow(clippy::disallowed_methods, reason = "a direction's lifts")]
    let mut lifts = Vec::with_capacity(count);
    let mut phi = None;
    let counts = f.counts;
    let mut k = 0;
    loop {
        let w = width.min(count - k);
        let (_, at_phi, got) = chunk(
            gpu,
            f,
            (h_mo, b_mo),
            (&mut *sigma, strings),
            (vector, z, PC_WHO),
            (stacked(&directions, (k, w), sizes), none),
            (
                &mut part_mut(&mut ht, k * m2, w * m2),
                &mut part_mut(&mut lt, k * bq, w * bq),
                &mut part_mut(&mut yt, k * n_det, w * n_det),
                &mut part_mut(&mut xt, k * m2, w * m2),
                &mut part_mut(&mut at, k * m2, w * m2),
            ),
            (&mut *host, &mut *work),
            &mut scratch,
            (
                |x: &Built<'_>,
                 bars: &mut EnergyBars<'_>,
                 (lambda, frozen): (&mut PartMut<'_, f64>, usize),
                 host: &mut Option<H>,
                 scratch: &mut PartMut<'_, f64>| {
                    let mut held = walks.borrow_mut();
                    let PcWalks {
                        store,
                        bases,
                        energies,
                        info,
                        host_info,
                    } = &mut *held;
                    let (blocks, inputs) = (x.blocks(), x.inputs());
                    // The first chunk's base walks fill the store; every
                    // later chunk's are the fixed walks at them.
                    let own = bases.is_empty();
                    #[allow(clippy::disallowed_methods, reason = "eight class energies")]
                    let mut classes = Vec::with_capacity(Class::ALL.len());
                    let mut at = 0;
                    for (c, &class) in Class::ALL.iter().enumerate() {
                        if class == Class::Sijrs {
                            classes.push(pc_adjoint::class_energy_adjoint(
                                gpu,
                                class,
                                &counts,
                                &blocks,
                                &inputs,
                                batch,
                                floor,
                                bars,
                                (&mut *lambda, frozen),
                                host,
                                host_info,
                                scratch,
                                info,
                            )?);
                            if own {
                                bases.push(Held::empty());
                            }
                            continue;
                        }
                        let len = matrices_len(class, &counts);
                        let (mut no_bras, mut scratch) = split_at_mut(scratch, 0);
                        let energy = if own {
                            let (energy, _, base) = class_couplings_walk_pooled(
                                gpu,
                                class,
                                &counts,
                                &blocks,
                                (&inputs, 1.0),
                                &[],
                                (batch, floor),
                                None::<(&Held, _)>,
                                bars,
                                &mut no_bras,
                                (&mut *lambda, frozen),
                                (Some(&mut part_mut(store, at, len)), pool),
                                (host, host_info),
                                &mut scratch,
                                info,
                            )?;
                            bases.push(base);
                            energy
                        } else {
                            pc_adjoint::couplings_walk(
                                gpu,
                                class,
                                &counts,
                                &blocks,
                                (&inputs, 1.0),
                                &[],
                                (batch, floor),
                                (Some((&bases[c], Some(part(&*store, at, len)))), None),
                                bars,
                                &mut no_bras,
                                (&mut *lambda, frozen),
                                (None, false),
                                (host, host_info),
                                &mut scratch,
                                info,
                            )?
                            .0
                        };
                        at += len;
                        classes.push(energy);
                    }
                    let total = classes.iter().map(|c| c.energy).sum();
                    let classes = <[pc::ClassEnergy; 8]>::try_from(classes)
                        .map_err(|_| Error::config(format!("{PC_WHO}: not eight classes")))?;
                    let sc = classes.clone().map(|c| ClassEnergy {
                        norm: 0.0,
                        energy: c.energy,
                        amplitudes: Vec::new(),
                    });
                    energies.get_or_insert(pc::ClassEnergies { classes, total });
                    Ok(ClassEnergies { classes: sc, total })
                },
                |x: &Built<'_>,
                 dot: &Built<'_>,
                 _: Option<&Built<'_>>,
                 u: Part<'_, f64>,
                 bars: &mut EnergyBars<'_>,
                 (lambda, frozen): (&mut PartMut<'_, f64>, usize),
                 host: &mut Option<H>,
                 scratch: &mut PartMut<'_, f64>| {
                    let mut held = walks.borrow_mut();
                    let PcWalks {
                        store,
                        bases,
                        info,
                        host_info,
                        ..
                    } = &mut *held;
                    let (blocks, inputs) = (x.blocks(), x.inputs());
                    let direction = (&dot.blocks(), &dot.inputs());
                    let mut at = 0;
                    for (&class, base) in Class::ALL.iter().zip(&*bases) {
                        if class == Class::Sijrs {
                            sc_hvp::class_energy_hvp(
                                gpu,
                                class,
                                &counts,
                                &blocks,
                                &inputs,
                                direction,
                                batch,
                                bars,
                                (&mut *lambda, frozen),
                                host,
                                scratch,
                            )?;
                            continue;
                        }
                        let len = matrices_len(class, &counts);
                        class_energy_hvp_at(
                            gpu,
                            class,
                            &counts,
                            &blocks,
                            &inputs,
                            direction,
                            (batch, floor, Rotation::In),
                            (base, part(&*store, at, len)),
                            bars,
                            (&mut *lambda, frozen),
                            (host, host_info),
                            scratch,
                            info,
                        )?;
                        at += len;
                    }
                    class_lifts(
                        gpu,
                        (&counts, strings),
                        (&inputs, direction.1, u),
                        (bases, floor),
                        (host, host_info),
                        scratch,
                        info,
                    )
                },
            ),
        )?;
        lifts.extend(got);
        phi.get_or_insert(at_phi);
        k += w;
        if k >= count {
            break;
        }
    }
    let energies = walks.into_inner().energies;
    match (energies, phi) {
        (Some(energies), Some(phi)) => Ok(PcHessianProduct {
            energies,
            phi,
            lifts,
        }),
        _ => Err(Error::config(format!("{PC_WHO}: no chunk ran"))),
    }
}

/// Every class's Schur lift along the path of the CI part `u` (u ⊥ c) of
/// one direction at the state `inputs` (the module's "PC"), whose RDMs'
/// first derivatives are the direction's tangent `dot`'s, Γ(c, u) +
/// Γ(u, c), and second 2 Γ(u, u) − 2 |u|² Γ(c, c), over each class's base
/// walk at `floor`. The scratch holds |u|² and Γ(u, u) before the lifts'.
#[allow(
    clippy::type_complexity,
    reason = "the point, the direction and u; the base walks; the host ends"
)]
#[track_caller]
pub(super) fn class_lifts<H, I>(
    gpu: &GpuResources,
    (counts, strings): (&Counts, (&DeviceStringSet, &DeviceStringSet)),
    (inputs, dot, u): (&EnergyInputs<'_>, &EnergyInputs<'_>, Part<'_, f64>),
    (bases, floor): (&[Held<Pooled>], f64),
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut PartMut<'_, f64>,
    info: &mut PartMut<'_, i32>,
) -> Result<[Lift; 8]>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let n = counts.act;
    let n_det = u.len();
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let ni = i32::try_from(n_det).map_err(|_| {
        Error::config(format!(
            "{PC_WHO}: {n_det} determinants are past the BLAS's 32-bit dispatch"
        ))
    })?;
    let (mut norm, mut rest) = split_at_mut(scratch, 1);
    let (mut g1, mut rest) = split_at_mut(&mut rest, n.pow(2));
    let (mut g2, mut rest) = split_at_mut(&mut rest, n.pow(4));
    let (mut g3, mut work) = split_at_mut(&mut rest, n.pow(6));
    // Not fb_recipes::dot: the BLAS's gemv sums in its own order, so it rounds otherwise.
    gpu.gemv(OP_T, ni, 1, 1.0, &u, ni, &u, 0.0, &mut norm)?;
    let norm2 = read(gpu, host, &norm)?[0];
    trans_rdm3(
        gpu,
        strings,
        (&u, &u),
        (Parity::None, Parity::None),
        (&mut g1, &mut g2, &mut g3),
        &mut work,
    )?;
    for (base, g) in [
        (&inputs.dm1, &mut g1),
        (&inputs.dm2, &mut g2),
        (&inputs.dm3, &mut g3),
    ] {
        let whole = Block::whole(&[base.len()]);
        permute(gpu, -2.0 * norm2, (base, &whole), 2.0, (g, &whole))?;
    }
    let mut lifts = [NO_LIFT; 8];
    for ((&class, base), lift) in Class::ALL.iter().zip(bases).zip(&mut lifts) {
        if class == Class::Sijrs {
            continue;
        }
        *lift = class_lift(
            gpu,
            class,
            counts,
            inputs,
            (
                (dot.dm1, dot.dm2, dot.dm3),
                (
                    part(&g1, 0, g1.len()),
                    part(&g2, 0, g2.len()),
                    part(&g3, 0, g3.len()),
                ),
            ),
            (base, floor),
            (host, host_info),
            &mut work,
            info,
        )?;
    }
    Ok(lifts)
}
