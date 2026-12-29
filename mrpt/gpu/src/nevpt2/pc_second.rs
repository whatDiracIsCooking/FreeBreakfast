//! Partially contracted NEVPT2's third order, class by class: the second
//! derivative Ë of a class's bars along a line of the class walk's inputs,
//! x(s) with x′(0) = ẋ and x″(0) = ẍ, forward over forward over the reverse
//! pass of [`super::pc_adjoint`], one order past [`super::pc_hvp`], for the
//! cubic (`docs/nevpt2_cubic.md`, "The second line tangent"). One class's is
//! [`class_energy_second`], over
//! [`hvp_scratch`](super::pc_hvp::hvp_scratch)'s scratch, for every class
//! with a solve (Sijr, Srsi, Srs, Sij, Sir, Sr and Si), at the caller's
//! floor, the kept span's rotation at second order taken or held as the
//! caller's [`Rotation`] says.
//!
//! # The three terms
//!
//! With U held a class's bars are B(x; μ), linear in the solve's
//! multipliers μ = (ȳ, M, M_Δ, R) ([`super::pc_hvp`], "The two terms"),
//! each a linear or bilinear map of g = A⁻¹ y, `A = K′ + Δ S′`, so along
//! the line
//!
//! ```text
//! Ë = B(x; μ̈) + 2 ∂_ẋ B(x; μ̇) + ∂²_ẋẋ B(x; μ) + ∂_ẍ B(x; μ)
//! ```
//!
//! - **The solve's second tangent**, through the base walk's one
//!   factorization (S′ = 1 and K′ = diag(λ) at the point):
//!
//!   ```text
//!   ġ = (ẏ − Ȧ g) / (λ + Δ),             Ȧ = K̇′ + Δ Ṡ′ + Δ̇ 1
//!   g̈ = (ÿ − Ä g − 2 Ȧ ġ) / (λ + Δ),     Ä = K̈′ + Δ S̈′ + 2 Δ̇ Ṡ′ + Δ̈ 1
//!   ```
//!
//!   ÿ = ∂²_ẋẋ y + ∂_ẍ y and the others alike, each read's second tangent
//!   along the curve. Then a, w and ȳ, linear in g, at (ġ, g̈), `M̈ = Σ (ä
//!   wᵀ + 2 ȧ ẇᵀ + a ẅᵀ)`, `M̈_Δ = Σ (Δ̈ a wᵀ + 2 Δ̇ (ȧ wᵀ + a ẇᵀ) + Δ (ä
//!   wᵀ + 2 ȧ ẇᵀ + a ẅᵀ))` and `R̈ = ä·w + 2 ȧ·ẇ + a·ẅ + 2 (ȧᵀ Ṡ′ w +
//!   aᵀ Ṡ′ ẇ) + aᵀ S̈′ w`, and Ṁ and Ṁ_Δ as [`super::pc_hvp`]'s. One fixed
//!   walk at the base inputs takes μ̈ onto every bar.
//! - **The bars at the multipliers' tangent**, 2 ∂_ẋ B(x; μ̇): six fixed
//!   walks along ẋ at 2μ̇ by the first-derivative weights.
//! - **The bars at fixed multipliers**, ∂²_ẋẋ B(x; μ) + ∂_ẍ B(x; μ): six
//!   fixed walks along ẋ at μ by the even stencil
//!
//!   ```text
//!   Σ_k w_k [A(k s) + A(−k s) − 2 A(0)] / (k s)²,   k = 1, 2, 3,   w = (3/2, −3/5, 1/10)
//!   ```
//!
//!   its −2 A(0) folded into the base walk's multipliers, and six along ẍ
//!   at μ by the first-derivative weights.
//!
//! # Exact by degree, not a difference
//!
//! At U and the multipliers held the bars are of degree at most five along
//! a straight line, y of degree at most four and Δ linear
//! ([`super::pc_hvp`], "Exact by degree"); the even stencil is exact
//! through degree seven and the odd one through six, so each derivative is
//! the derivative. The curve is never walked: its second tangent enters
//! as the straight line along ẍ. The rungs' reads give ẏ and Δ̇ (the odd
//! stencil along ẋ), ∂²_ẋẋ y (the even one, the same walks) and ∂_ẍ y and
//! ∂_ẍ Δ (the odd one along ẍ). The rungs leave R out, a constant ∂Δ/∂ε,
//! as [`super::pc_hvp`]'s do; R̈ is the base walk's.
//!
//! **Ṡ, K̇, S̈ and K̈** are the metrics' own central polarization at
//! [`super::pc_hvp`]'s metric step, S and K of degree at most two along a
//! line: `(A(+s_m) − A(−s_m)) / 2 s_m` along ẋ and along ẍ, and `(A(+s_m) +
//! A(−s_m) − 2 A(0)) / s_m²` along ẋ, A(0) the base walk's matrices. Then
//! `Ṡ′ = Uᵀ Ṡ U` and the others alike.
//!
//! Nineteen fixed walks and four builds of S, K and S₁ a line; thirteen
//! and two when ẍ is zero.
//!
//! # The kept span
//!
//! [`Rotation::In`] takes the kept span's rotation at second order, as
//! [`super::pc_hvp`]'s first order takes it ("The kept span's rotation"):
//! along the line U(s) = U + V_n X(s), `Ẋ = Θ′` and Ẍ below, so `U̇ = V_n
//! Θ′` and `Ü = V_n Ẍ`, and the three terms take U's motion:
//!
//! - **The solve**: the six even walks along ẋ walk U along `U + t U̇`
//!   too, so their reads give `ẏ = ∂_ẋ y + U̇ᵀ b` and `∂² y` with its `2 U̇ᵀ
//!   ḃ`, and two walks at `U ± h Ü` read `Üᵀ b` onto ÿ (y is linear in U);
//!   `K̇′ = Uᵀ K̇ U + U̇ᵀ K U + Uᵀ K U̇`, `K̈′ = Uᵀ K̈ U + 2 (U̇ᵀ K̇ U + Uᵀ K̇
//!   U̇) + 2 U̇ᵀ K U̇ + Üᵀ K U + Uᵀ K Ü`, and S′'s alike, `S̈′ ≠ 0` at the
//!   point though `Ṡ′`'s share `U̇ᵀ S U` is 0.
//! - **The bars at fixed multipliers**: those even walks give the bars'
//!   `∂²` along (ẋ, U̇) jointly, its cross term included (the bars of
//!   degree at most two in U, the joint line's at most seven, where the
//!   even stencil is exact), and the two walks at `U ± h Ü` give `∂_Ü B`;
//!   at 2μ̇, two walks at `U ± h U̇` beside the six along ẋ. Each symmetric
//!   difference in U is exact, h the power of two nearest `‖U‖ / ‖U̇‖`, as
//!   [`super::pc_hvp`]'s U tangent.
//! - **The span bar**: every fixed walk carries Y at the base walk's V and
//!   σ, so the walks give `Y[R̈]`; what V(s) and σ(s) add is
//!
//!   ```text
//!   span_bar_second(R) + 2 span_bar_dot(Vᵀ Ū̇) + V_n [(Ṙ′_nn Θ) ⊘ Γ] V_kᵀ,     Ṙ′_nn = (V_nᵀ Ū) Θ′ᵀ
//!   ```
//!
//!   at `Ṙ = Ū̇ Uᵀ + Ū U̇ᵀ`, `Vᵀ Ū̇ = Σ_rows (Vᵀ ḃ) ȳᵀ + Σ_rows (Vᵀ b)
//!   ȳ̇ᵀ + Vᵀ (K̇ U + K U̇)(M + Mᵀ) + Vᵀ K U (Ṁ + Ṁᵀ)`, the leak's by walks at
//!   U = V (one at the base, six along ẋ by the odd stencil, b of degree
//!   at most four). `span_bar_dot` reads Ṙ only on the kept columns, where
//!   Ū U̇ᵀ has none; the last term is its dropped columns' share, taken
//!   once: R′_nn stays 0 along the line, so the share `span_bar_second`
//!   leaves out at fixed R, the frame's turn of R′_nn, is minus it. The sum
//!   goes onto S̄ by the inject walk at U = 1, as the first order's.
//!
//! Twelve more walks a line where the cut drops a mode, and σ̈ is never
//! read. [`Rotation::Out`] holds U at the base walk's: exact where the
//! dropped modes stay null along the line, every structural null mode
//! along any line, every null mode along a line at the RDMs held, which
//! moves no metric, and every mode where the cut drops none, so holding U
//! is exact there and the drop check's and the held-span reference's. A
//! class kept below [`KEPT`] of its metric's largest eigenvalue has no
//! second derivative and is refused before the walk, as the Hessian's
//! product refuses it (`docs/nevpt2_hessian.md`, "PC").
//!
//! Its turn at second order, `span_turn_second`'s, is in the block frame.
//! Along S(s) = S + s Ṡ + ½ s² S̈, in S's eigenbasis `E = Vᵀ Ṡ V` and `F =
//! Vᵀ S̈ V`, the kept span of S(s) is that of `V_k + V_n Z(s)`, Z the
//! Riccati equation's root, `Ż = Θ` and
//!
//! ```text
//! Z̈ = (F_nk + 2 (E_nn Θ − Θ E_kk)) ⊘ Γ
//! ```
//!
//! so `U(s) = U + V_n X(s)`, `X = Z V_kᵀ U`, keeps U's gauge. The frame
//! `V(s) = V Q(s)` orthonormal and block-diagonalizing S(s) to second
//! order, with no turn within a block, has `Q̇ = [[0, Θ], [−Θᵀ, 0]]` and
//! `Q̈ = [[−Θ Θᵀ, Z̈], [−Z̈ᵀ, −Θᵀ Θ]]`, and its blocks' own second
//! derivatives have the diagonal `σ̈_l = F_ll + 2 Σ_n E_nl Θ_nl` (kept)
//! and `σ̈_n = F_nn − 2 Σ_l E_nl Θ_nl` (dropped). Every divisor is a gap
//! Γ across the cut, a pair within σ's round-off rotating nothing, as at
//! first order. An isolated eigenvalue's own second derivative adds its
//! side's `2 Σ_j E_ij² / (σ_i − σ_j)`, which divides within a side and is
//! not taken: a degenerate cluster's trace has none of its own pairs.
//!
//! The span bar's second derivative at fixed R, `span_bar_second`'s, is
//! the line derivative of [`super::pc_hvp`]'s first order Ẏ along `Ṡ(s) =
//! Ṡ + s S̈`, taken in the same frame. There Ψ solves the Sylvester
//! equation `Ψ B − A Ψ = R_nk` of the blocks A and B of S(s) in the
//! frame, and Ẏ's `(E_nn Ψ − Ψ E_kk − Θ R_kk) ⊘ Γ` is X of `X B − A X =
//! C`, so with `Ȧ = E_nn` and `Ḃ = E_kk` every divided difference is a
//! cross-cut one, R' = Vᵀ R V:
//!
//! ```text
//! Ψ̇ = (C + R'_nn Θ) ⊘ Γ,      C = E_nn Ψ − Ψ E_kk − Θ R'_kk,   X = C ⊘ Γ
//! Ẋ = (Ġ_nn Ψ + E_nn Ψ̇ − Ψ̇ E_kk − Ψ Ġ_kk − Z̈ R'_kk − Θ Ṙ'_kk + E_nn X − X E_kk) ⊘ Γ
//! Ġ_nn = F_nn − Θ E_nkᵀ − E_nk Θᵀ,   Ġ_kk = F_kk + Θᵀ E_nk + E_nkᵀ Θ,   Ṙ'_kk = Θᵀ R'_nk + R'_kn Θ
//! ```
//!
//! Θ's own tangent in the frame is Z̈, and the frame's turn Q̇ moves the
//! blocks of `[[Ψ Θᵀ, X], [0, −Θᵀ Ψ]]`, so
//!
//! ```text
//! Ÿ = V [[Ψ̇ Θᵀ + Ψ Z̈ᵀ + X Θᵀ,  Ẋ − Θ Θᵀ Ψ − Ψ Θᵀ Θ], [−2 Θᵀ Ψ Θᵀ,  −Z̈ᵀ Ψ − Θᵀ Ψ̇ − Θᵀ X]] Vᵀ
//! ```
//!
//! No pair within a side divides, nor needs σ̈ or Q̈'s blocks within a side.
//! It is Ẏ's derivative as Ẏ ships, which reads R only on the kept columns:
//! along a line that keeps R V_n = 0 the true one adds `V_n [(Ṙ'_nn Θ) ⊘
//! Γ] V_kᵀ` at the R tangent's `Ṙ'_nn = V_nᵀ Ṙ V_n`, which
//! [`class_energy_second`] adds.
//!
//! # PC-QD
//!
//! A ket J with its bras I ([`super::pc_hvp`], "PC-QD") is the same second
//! tangent over [`class_couplings_walk`](super::pc_adjoint::class_couplings_walk),
//! one body ([`class_couplings_second`]) whose no-bra, weight-1 case is
//! [`class_energy_second`]. Each bra's coupling reads J's one solve, so
//! its multipliers `g_I = A⁻¹ y_{I←J}` take the solve's two tangents
//! through J's factorization, ġ_I and g̈_I as ġ and g̈ at its rows' reads.
//! The ket's `ȳ` and each bra's, `−W̄_IJ w` on `y_{I←J}`, are linear in
//! the multipliers, so each walk takes them at its own order of them; M,
//! M_Δ and R take `a = W̄_JJ g + Σ_I W̄_IJ g_I` at each order, w the ket's
//! alone. Every rung and walk carries each bra's entry, moved along its
//! own two tangents, so the bras' T and t1 and their transition bars move
//! with it, and its reads give ẏ_{I←J} and ÿ_{I←J}.
//!
//! The kept span's rotation takes every bra's rows as the ket's: the walks
//! that turn U (`U + t U̇` along ẋ, `U ± h Ü`, `U ± h U̇` at 2μ̇) move each
//! bra's T with it, so their reads carry `U̇ᵀ b_{I←J}`, `2 U̇ᵀ ḃ_{I←J}`
//! and `Üᵀ b_{I←J}`; the leak walks at U = V read each bra's `Vᵀ
//! b_{I←J}`, at the base and by the odd stencil along ẋ, each bra's entry
//! moved along its own tangent; and `Vᵀ Ū` and `Vᵀ Ū̇` sum `(Vᵀ b) ȳᵀ`,
//! `(Vᵀ ḃ) ȳᵀ` and `(Vᵀ b) ȳ̇ᵀ` over every bra's rows beside the ket's,
//! `ȳ_I = −W̄_IJ w` and `ȳ̇_I = −W̄_IJ ẇ`, and the ket's ȳ̇ with the bras'
//! shares, as [`super::pc_hvp`]'s first order reads them. PC-QD always
//! takes the rotation: beside a bra [`Rotation::Out`] is refused, as
//! [`super::pc_hvp`] refuses it.
//!
//! # On the device, and what it holds
//!
//! The product's d² algebra is [`super::pc_hvp`]'s twenty-one slots: the
//! base walk's U, V, M and M_Δ, a walk's M and M_Δ, Ṡ′, K̇′, S̈′ and K̈′,
//! Ṁ, Ṁ_Δ, M̈ and M̈_Δ, and seven tiles, which hold the raw Ṡ, K̇, S̈ and K̈
//! and then the solve's and the multipliers' operands, a run of tuples at
//! a time. The rows one walk leaves for the next, (ẏ, Δ̇) then ġ in ẏ's
//! place, and (ÿ, Δ̈) then g̈, the ket's rows and then each bra's, are two
//! slabs of [`rows_len`](super::pc_hvp)'s doubles lent by the pool the base walk's
//! report is held on ([`HeldField::lend`]); a held set of another storage
//! has them on its own heap. ȳ̇ and ȳ̈ are formed from them a batch at a
//! time, as each walk takes its rows.
//!
//! [`KEPT`]: super::pc_lift::KEPT

use std::ops::{DerefMut, Range};

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};

use span::Leak;

use super::pc::{dispatch, relative_cut};
use super::pc_adjoint::{
    Held, HeldField, Rows, class_matrices, couplings_walk, matrices_len, transition_matrices_len,
};
use super::pc_hvp::{
    ENTRY, FAR, Pair, Rotation, Span, add, algebra_len, at_base, each_tuple, laid, norm, put,
    put_with, rows_len, runs, scale, span_bar_dot, with_read,
};
use super::pc_lift::kept_refusal;
use super::sc::EnergyInputs;
use super::sc_adjoint::EnergyBars;
use super::sc_hvp::{LINE, line_step, metric_step, moved, shift, shifted_lens};
use crate::class::{Batch, Class, shares, sizes, tuples};
use crate::integrals::{Counts, MoBlocks};
use fb_core_gpu::device::{OP_N, OP_T};

/// The second derivative of `class`'s bars at the state `inputs` over the MO
/// blocks `blocks` on gpu0 along the line whose first and second tangents
/// are `line`'s (each its blocks' and its inputs' tangents, δ's unread), the
/// module's three terms, the kept span's rotation as `rotation` says (the
/// module's "The kept span"): Ë of every bar
/// [`class_energy_adjoint`](super::pc_adjoint::class_energy_adjoint) gives
/// at `floor`, added onto `bars`, and of Λ's, added onto `lambda` (Λ's
/// layout, the frozen orbitals before the correlated frame). `base` is the
/// class's own walk at `inputs` at `floor`
/// ([`class_energy_walk`](super::pc_adjoint::class_energy_walk) with no
/// held set, its report on), and its matrices the S, K and S₁ it kept. Its
/// slabs are walked `batch` of the batch axis at a time; `scratch` and
/// `host` hold [`hvp_scratch`]'s doubles, `info` and `host_info` one `i32`
/// each. It synchronizes a few times a slab, nineteen walks and four builds
/// a call, thirteen and two when ẍ is zero, and twelve more walks where the
/// kept span's rotation is taken and the cut drops a mode. It is
/// [`class_couplings_second`] with no bra at weight 1.
///
/// [`hvp_scratch`]: super::pc_hvp::hvp_scratch
///
/// # Errors
/// [`class_couplings_second`]'s.
///
/// # Panics
/// [`class_couplings_second`]'s.
#[debug_requires(class != Class::Sijrs, "the class has a solve: Sijrs's is sc_second's")]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(
    [line.0, line.1].iter().all(|(b, d)| {
        d.e_core.len() == inputs.e_core.len()
            && d.e_virt.len() == inputs.e_virt.len()
            && d.h1e.len() == inputs.h1e.len()
            && d.h2e.len() == inputs.h2e.len()
            && d.h1e_v_sr.len() == inputs.h1e_v_sr.len()
            && d.h1e_v_si.len() == inputs.h1e_v_si.len()
            && d.h1e_v_sir.len() == inputs.h1e_v_sir.len()
            && d.dm1.len() == inputs.dm1.len()
            && d.dm2.len() == inputs.dm2.len()
            && d.dm3.len() == inputs.dm3.len()
            && d.f3ca.len() == inputs.f3ca.len()
            && d.f3ac.len() == inputs.f3ac.len()
            && b.aa.len() == blocks.aa.len()
            && b.ca.len() == blocks.ca.len()
            && b.va.len() == blocks.va.len()
            && b.cv.len() == blocks.cv.len()
            && b.vc.len() == blocks.vc.len()
    }),
    "each tangent's fields and blocks are their inputs' lengths"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "class_energy_hvp_at's, the line in the direction's place"
)]
#[allow(
    clippy::type_complexity,
    reason = "the line's two tangents, each as class_energy_hvp's direction"
)]
#[track_caller]
pub fn class_energy_second<B, D, H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    inputs: &EnergyInputs<'_>,
    line: (
        (&MoBlocks<D>, &EnergyInputs<'_>),
        (&MoBlocks<D>, &EnergyInputs<'_>),
    ),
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
    D: DeviceSlice<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let ((b1, i1), (b2, i2)) = line;
    let (mut no_bars, mut scratch) = split_at_mut(scratch, 0);
    class_couplings_second(
        gpu,
        class,
        counts,
        blocks,
        ((inputs, 1.0), &[]),
        ((b1, i1, &[]), (b2, i2, &[])),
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

/// [`class_energy_second`] of the ket `inputs` at its weight `W̄_JJ` with
/// its `bras` beside it, each the pair (J, I)'s transition entry and its
/// `W̄_IJ`, as [`class_couplings_walk`](super::pc_adjoint::class_couplings_walk)
/// takes them (the module's "PC-QD"): Ë along `line`, each tangent the
/// blocks', the ket's and each bra's entry's in `bras`' order, of every bar
/// that walk gives at `floor` at the weights held, added onto `bars`, Λ's
/// onto `lambda` and each bra's transition dm1, dm2 and dm3 bars' onto its
/// set of `pair_bars`, laid as that walk lays them. `base` is that walk's
/// own walk at `inputs` and `bras` at `floor`, its report on, and the S, K
/// and S₁ it kept with each bra's S^(J,I) and S₁^(J,I) after them
/// ([`transition_matrices_len`] each), which every walk at the base inputs
/// reads. A bra's shared fields are its entry's own, each moved along its
/// own tangents, so a caller gives every entry the same shared tangents.
/// `scratch` and `host` hold [`couplings_hvp_scratch`]'s doubles at the
/// bras' count, `info` and `host_info` one `i32` each. With no bra and
/// `W̄_JJ` 1 it is [`class_energy_second`]'s arithmetic.
///
/// [`couplings_hvp_scratch`]: super::pc_hvp::couplings_hvp_scratch
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under [`couplings_hvp_scratch`]'s,
/// a tangent's bra count that is not the bras', a `base` without its
/// report or each bra's `y_{I←J}` and `ȳ`, or whose kept count is not the
/// cut's at `floor`, matrices not the ket's and every bra's, and
/// [`Rotation::Out`] beside a bra (the module's "PC-QD"); `Numerical` for a `base` kept below [`KEPT`] of its metric's
/// largest eigenvalue; the fixed walk's errors.
///
/// [`KEPT`]: super::pc_lift::KEPT
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(class != Class::Sijrs, "the class has a solve: Sijrs's is sc_second's")]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(
    [line.0, line.1].iter().all(|(b, d, _)| {
        d.e_core.len() == ket.0.0.e_core.len()
            && d.e_virt.len() == ket.0.0.e_virt.len()
            && d.h1e.len() == ket.0.0.h1e.len()
            && d.h2e.len() == ket.0.0.h2e.len()
            && d.h1e_v_sr.len() == ket.0.0.h1e_v_sr.len()
            && d.h1e_v_si.len() == ket.0.0.h1e_v_si.len()
            && d.h1e_v_sir.len() == ket.0.0.h1e_v_sir.len()
            && d.dm1.len() == ket.0.0.dm1.len()
            && d.dm2.len() == ket.0.0.dm2.len()
            && d.dm3.len() == ket.0.0.dm3.len()
            && d.f3ca.len() == ket.0.0.f3ca.len()
            && d.f3ac.len() == ket.0.0.f3ac.len()
            && b.aa.len() == blocks.aa.len()
            && b.ca.len() == blocks.ca.len()
            && b.va.len() == blocks.va.len()
            && b.cv.len() == blocks.cv.len()
            && b.vc.len() == blocks.vc.len()
    }),
    "each tangent's fields and blocks are their inputs' lengths"
)]
#[debug_requires(
    [line.0, line.1].iter().all(|(_, _, dots)| {
        ket.1.iter().zip(*dots).all(|((b, _), d)| {
            d.dm1.len() == b.dm1.len() && d.dm2.len() == b.dm2.len() && d.dm3.len() == b.dm3.len()
        })
    }),
    "each bra's tangents' RDMs are its entry's lengths"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "class_couplings_hvp_at's, the line in the direction's place"
)]
#[allow(
    clippy::type_complexity,
    reason = "the ket and its bras, and the line's two tangents of each"
)]
#[allow(
    clippy::disallowed_macros,
    reason = "the rows the walks carry when the held set has no pool, as pc_hvp's"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the one body: the rungs, the builds, the solve and the multipliers' walks"
)]
#[track_caller]
pub fn class_couplings_second<B, D, H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    ket: ((&EnergyInputs<'_>, f64), &[(&EnergyInputs<'_>, f64)]),
    line: (
        (&MoBlocks<D>, &EnergyInputs<'_>, &[&EnergyInputs<'_>]),
        (&MoBlocks<D>, &EnergyInputs<'_>, &[&EnergyInputs<'_>]),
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
    D: DeviceSlice<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let ((inputs, weight), bras) = ket;
    let nbra = bras.len();
    let weights: Vec<f64> = bras.iter().map(|&(_, w)| w).collect();
    let what = format!("nevpt2 PC {class:?} second line tangent");
    if line.0.2.len() != nbra || line.1.2.len() != nbra {
        return Err(Error::config(format!(
            "{what}: its tangents carry {} and {} bras' tangents for {nbra} bras",
            line.0.2.len(),
            line.1.2.len()
        )));
    }
    if rotation == Rotation::Out && nbra > 0 {
        return Err(Error::config(format!(
            "{what}: Rotation::Out beside {nbra} bras, where PC-QD always takes the kept span's \
             rotation (Rotation::In)"
        )));
    }
    let (d, extent) = sizes(class, counts);
    let m = base.lambda.len();
    if base.sigma.len() != d || m == 0 || m > d {
        return Err(Error::config(format!(
            "{what}: its base walk holds {} of S's {d} eigenvalues and {m} kept modes",
            base.sigma.len()
        )));
    }
    let cut = relative_cut(d, floor) * base.sigma[d - 1];
    let dropped = base.sigma.iter().take_while(|&&e| e <= cut).count();
    if dropped != d - m {
        return Err(Error::config(format!(
            "{what}: its base walk keeps {m} of {d} modes, and the cut at the floor {floor:e} \
             keeps {}: it was walked at another floor",
            d - dropped
        )));
    }
    kept_refusal(class, base, None)?;
    let count = tuples(class, counts, extent);
    let rows = count * m;
    let sh = shares(class);
    if base.y.host().len() != sh * rows
        || base.delta.host().len() != count
        || base.y_bar.host().len() != sh * rows
    {
        return Err(Error::config(format!(
            "{what}: its base walk reports {} of y, {} of ȳ and {} Δ, not {} and {count}: it was \
             walked without its report",
            base.y.host().len(),
            base.y_bar.host().len(),
            base.delta.host().len(),
            sh * rows
        )));
    }
    if base.ys.host().len() != nbra * rows || base.ys_bar.host().len() != nbra * rows {
        return Err(Error::config(format!(
            "{what}: its base walk reports {} of the bras' y and {} of their ȳ, not {nbra} bras' \
             {rows}: it was walked without its bras",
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
    if let Some((name, got, want)) = fields.iter().find(|(_, got, want)| got != want) {
        return Err(Error::config(format!(
            "{what}: its base walk reports {got} doubles of {name}, not {want}: it was walked \
             without its report"
        )));
    }
    let lens = shifted_lens(counts);
    let entry_len: usize = lens[..ENTRY].iter().sum();
    let shifted_len = lens.iter().sum::<usize>() + nbra * entry_len;
    let mats_len = matrices_len(class, counts);
    let base_len = mats_len + nbra * transition_matrices_len(class, counts);
    if base_matrices.len() != base_len {
        return Err(Error::config(format!(
            "{what}: its base walk's matrices are {} doubles, not the ket's {mats_len} and {nbra} \
             bras' transition metrics, {base_len}",
            base_matrices.len()
        )));
    }
    let alg_len = algebra_len(d);
    let host_len = host.as_ref().map_or(0, |h| h.len());
    let d2 = d * d;
    // A run of tuples, its rows at most a tile and five of them the host
    // end.
    let run = d2.min(host_len / 5) / m;
    if scratch.len() < shifted_len + mats_len + alg_len + 8
        || host_len < mats_len.max(8)
        || run == 0
    {
        return Err(Error::config(format!(
            "{what}: its scratch is {} doubles and its host end {host_len}, under the {} and {} \
             it takes before the walks'",
            scratch.len(),
            shifted_len + mats_len + alg_len + 8,
            mats_len.max(8).max(5 * m)
        )));
    }
    let (first, second) = line;
    let (mut held, mut rest) = split_at_mut(scratch, shifted_len);
    let (mut mats, mut rest) = split_at_mut(&mut rest, mats_len);
    let (mut alg, mut work) = split_at_mut(&mut rest, alg_len);
    let (mut no_bars, mut work) = split_at_mut(&mut work, 0);
    // A tangent's step, the smallest over the ket's and every bra's.
    let mut step_of = |(b, dot, dots): (&MoBlocks<D>, &EnergyInputs<'_>, &[&EnergyInputs<'_>]),
                       host: &mut Option<H>|
     -> Result<Option<f64>> {
        let mut step = None;
        for (at, dot) in std::iter::once((inputs, dot))
            .chain(bras.iter().map(|&(e, _)| e).zip(dots.iter().copied()))
        {
            let s = line_step(gpu, (blocks, at), (b, dot), false, host, &mut work)?;
            step = match (step, s) {
                (Some(a), Some(b)) => Some(f64::min(a, b)),
                (a, b) => a.or(b),
            };
        }
        Ok(step)
    };
    let s1 = step_of(first, host)?;
    let s2 = step_of(second, host)?;
    if s1.is_none() && s2.is_none() {
        return Ok(());
    }

    // The d² algebra (the module's "On the device").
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
    let (mut s1p, mut rest) = split_at_mut(&mut rest, d2);
    let (mut k1p, mut rest) = split_at_mut(&mut rest, d2);
    let (mut s2p, mut rest) = split_at_mut(&mut rest, d2);
    let (mut k2p, mut rest) = split_at_mut(&mut rest, d2);
    let (mut m1, mut rest) = split_at_mut(&mut rest, d2);
    let (mut md1, mut rest) = split_at_mut(&mut rest, d2);
    let (mut m2, mut rest) = split_at_mut(&mut rest, d2);
    let (mut md2, mut tiles) = split_at_mut(&mut rest, d2);
    put_with(gpu, host, &mut one, |x| x[0] = 1.0)?;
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
    let mm = m * m;
    let on = gpu.stream();

    // The rows the walks carry (the module's "What it holds"): (ẏ, Δ̇) and
    // (ÿ, Δ̈), the ket's rows then each bra's then Δ's, ġ and g̈ in their
    // places once the solve forms them.
    let need = rows_len(class, counts, nbra, m);
    let (mut lent1, mut lent2) = (base.u.lend(need)?, base.u.lend(need)?);
    let mut own1;
    let mut own2;
    let dot: &mut [f64] = match lent1.as_deref_mut() {
        Some(x) => x,
        None => {
            own1 = vec![0.0; need];
            &mut own1
        }
    };
    let ddot: &mut [f64] = match lent2.as_deref_mut() {
        Some(x) => x,
        None => {
            own2 = vec![0.0; need];
            &mut own2
        }
    };
    dot.fill(0.0);
    ddot.fill(0.0);
    // The ket's rows, then the bras' up to Δ's.
    let (own, dl) = (sh * rows, (sh + nbra) * rows);

    // Ṡ, K̇, S̈ and K̈ by the metrics' central polarization (the module's
    // "Exact by degree"); the kept span's turn from them where it is
    // taken; then each sandwiched by U, turning with it.
    let turned = {
        let (mut sd, mut rest) = split_at_mut(&mut tiles, d2);
        let (mut kd, mut rest) = split_at_mut(&mut rest, d2);
        let (mut sdd, mut rest) = split_at_mut(&mut rest, d2);
        let (mut kdd, mut rest) = split_at_mut(&mut rest, d2);
        let (mut t4, mut rest) = split_at_mut(&mut rest, d2);
        let (mut t5, mut t6) = split_at_mut(&mut rest, d2);
        for x in [&mut sd, &mut kd, &mut sdd, &mut kdd] {
            on.zero(x)?;
        }
        // The metrics are the ket's: its tangents alone move them.
        for ((b, dot, _), even) in [(first, true), (second, false)] {
            let along = (b, dot);
            let Some(sm) = metric_step(gpu, (blocks, inputs), along, host, &mut work)? else {
                continue;
            };
            let along = [(along, 1.0)];
            for sign in [1.0, -1.0] {
                let t = sign * sm;
                let e_core = moved(inputs.e_core, &along, t, |d| d.e_core);
                let e_virt = moved(inputs.e_virt, &along, t, |d| d.e_virt);
                let (at_inputs, _) = shift(
                    gpu,
                    &lens,
                    (blocks, inputs),
                    &along,
                    t,
                    &mut held,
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
                let (s_at, k_at) = (part(&mats, 0, d2), part(&mats, d2, d2));
                let c = sign / (2.0 * sm);
                if even {
                    add(gpu, (c, &s_at, d2i), &one, &mut sd)?;
                    add(gpu, (c, &k_at, d2i), &one, &mut kd)?;
                    let c2 = 1.0 / (sm * sm);
                    add(gpu, (c2, &s_at, d2i), &one, &mut sdd)?;
                    add(gpu, (c2, &k_at, d2i), &one, &mut kdd)?;
                } else {
                    add(gpu, (c, &s_at, d2i), &one, &mut sdd)?;
                    add(gpu, (c, &k_at, d2i), &one, &mut kdd)?;
                }
            }
            if even {
                let c0 = -2.0 / (sm * sm);
                let (s0, k0) = (part(&base_matrices, 0, d2), part(&base_matrices, d2, d2));
                add(gpu, (c0, &s0, d2i), &one, &mut sdd)?;
                add(gpu, (c0, &k0, d2i), &one, &mut kdd)?;
            }
        }
        let (s0, k0) = (part(&base_matrices, 0, d2), part(&base_matrices, d2, d2));
        let turned = if rotation == Rotation::In && m < d {
            Some(span::turn(
                gpu,
                class,
                host,
                (part(&sd, 0, d2), part(&kd, 0, d2), part(&sdd, 0, d2)),
                (vb, ub, mb, k0),
                &base.sigma,
                [
                    &mut part_mut(&mut t4, 0, d2),
                    &mut part_mut(&mut t5, 0, d2),
                    &mut part_mut(&mut rm, 0, d2),
                    &mut part_mut(&mut rmd, 0, d2),
                ],
                (
                    &mut part_mut(&mut m1, 0, d2),
                    &mut part_mut(&mut md1, 0, d2),
                    &mut part_mut(&mut m2, 0, d2),
                ),
                (
                    &mut part_mut(&mut md2, 0, d2),
                    &mut part_mut(&mut t6, 0, d2),
                ),
            )?)
        } else {
            None
        };
        let moving = turned
            .is_some()
            .then(|| (part(&md2, 0, d * m), part(&t6, 0, d * m)));
        for (a0, a1, a2, to1, to2) in [
            (s0, part(&sd, 0, d2), part(&sdd, 0, d2), &mut s1p, &mut s2p),
            (k0, part(&kd, 0, d2), part(&kdd, 0, d2), &mut k1p, &mut k2p),
        ] {
            span::sandwich(
                gpu,
                (di, mi),
                (ub, moving),
                (a0, a1, a2),
                [
                    &mut part_mut(&mut t4, 0, d2),
                    &mut part_mut(&mut t5, 0, d2),
                    &mut part_mut(&mut rm, 0, d2),
                    &mut part_mut(&mut rmd, 0, d2),
                ],
                (&mut part_mut(to1, 0, d2), &mut part_mut(to2, 0, d2)),
            )?;
        }

        // The bars at fixed multipliers: six walks along ẋ by the even
        // stencil, U turning with them (`U + t U̇`), whose reads give ẏ, Δ̇
        // and ∂²y, and six along ẍ by the odd one at U, whose reads give
        // ∂_ẍ y and ∂_ẍ Δ.
        for (along, step, even) in [(first, s1, true), (second, s2, false)] {
            let Some(s) = step else { continue };
            for (k, w) in LINE {
                for sign in [1.0, -1.0] {
                    let t = sign * k * s;
                    let odd = sign * w / (2.0 * k * s);
                    let c = if even { w / (k * s).powi(2) } else { odd };
                    scale(gpu, (c, &mb, mi), &mut rm)?;
                    scale(gpu, (c, &mdb, mi), &mut rmd)?;
                    let u_at = match moving {
                        Some((u_dot, _)) if even => {
                            gpu.geam(OP_N, OP_N, di, mi, 1.0, &ub, di, t, &u_dot, di, &mut t4, di)?;
                            part(&t4, 0, d * m)
                        }
                        _ => ub,
                    };
                    let rung = at_base(
                        base,
                        counts,
                        (u_at, vb),
                        (part(&rm, 0, mm), part(&rmd, 0, mm), part(&rm, 0, 0)),
                    );
                    let reads = if even {
                        [(odd, Some(&mut *dot)), (c, Some(&mut *ddot))]
                    } else {
                        [(c, Some(&mut *ddot)), (0.0, None)]
                    };
                    let mut rows_of = Rung {
                        c,
                        bars: (base.y_bar.host(), base.ys_bar.host()),
                        m,
                        count,
                        reads,
                    };
                    walk_at(
                        gpu,
                        (class, counts, batch),
                        (blocks, ket),
                        (along, t),
                        (&lens, &mut held),
                        (&rung, &mut rows_of),
                        bars,
                        &mut *pair_bars,
                        (&mut *lambda, frozen),
                        (&mut *host, &mut *host_info),
                        &mut work,
                        info,
                    )?;
                }
            }
        }

        // U's second tangent at fixed inputs and multipliers: the bars
        // quadratic in U, the symmetric difference along Ü is exact, its
        // reads Üᵀ b.
        if let Some((_, u_ddot)) = moving {
            let u_norm = with_read(gpu, host, &ub, norm)?;
            let ddot_norm = with_read(gpu, host, &u_ddot, norm)?;
            if ddot_norm > 0.0 {
                let h = (u_norm / ddot_norm).log2().round().exp2();
                for sign in [1.0, -1.0] {
                    let c = sign / (2.0 * h);
                    gpu.geam(
                        OP_N,
                        OP_N,
                        di,
                        mi,
                        1.0,
                        &ub,
                        di,
                        sign * h,
                        &u_ddot,
                        di,
                        &mut t4,
                        di,
                    )?;
                    scale(gpu, (c, &mb, mi), &mut rm)?;
                    scale(gpu, (c, &mdb, mi), &mut rmd)?;
                    let at = at_base(
                        base,
                        counts,
                        (part(&t4, 0, d * m), vb),
                        (part(&rm, 0, mm), part(&rmd, 0, mm), part(&rm, 0, 0)),
                    );
                    let mut rows_of = Rung {
                        c,
                        bars: (base.y_bar.host(), base.ys_bar.host()),
                        m,
                        count,
                        reads: [(c, Some(&mut *ddot)), (0.0, None)],
                    };
                    couplings_walk(
                        gpu,
                        class,
                        counts,
                        blocks,
                        (inputs, weight),
                        bras,
                        (batch, 0.0),
                        (Some((&at, Some(base_matrices))), Some(&mut rows_of)),
                        bars,
                        &mut *pair_bars,
                        (&mut *lambda, frozen),
                        (None, false),
                        (&mut *host, &mut *host_info),
                        &mut work,
                        info,
                    )?;
                }
            }
        }
        turned
    };
    let centre = s1.map_or(0.0, |s| {
        LINE.iter()
            .map(|(k, w)| -2.0 * w / (k * s).powi(2))
            .sum::<f64>()
    });
    for (x, v) in ddot[..own].iter_mut().zip(base.y.host()) {
        *x += centre * v;
    }
    for (x, v) in ddot[own..dl].iter_mut().zip(base.ys.host()) {
        *x += centre * v;
    }
    for (x, v) in ddot[dl..].iter_mut().zip(base.delta.host()) {
        *x += centre * v;
    }
    let (s1q, k1q, s2q, k2q) = (
        part(&s1p, 0, mm),
        part(&k1p, 0, mm),
        part(&s2p, 0, mm),
        part(&k2p, 0, mm),
    );

    // The solve's first and second tangents through the base walk's
    // factorization, the ket's rows and then each bra's, a run of tuples at
    // a time: seven tiles of `p`, G, K̇′G, Ṡ′G, K̈′G and S̈′G, then Ġ in G's
    // place, K̇′Ġ and Ṡ′Ġ. g is a row's by its index in the rows' layout.
    let (y0, ys0, delta0, lam) = (
        base.y.host(),
        base.ys.host(),
        base.delta.host(),
        &base.lambda[..],
    );
    let g = |at: usize| {
        let y = if at < own { y0[at] } else { ys0[at - own] };
        y / (lam[at % m] + delta0[(at % rows) / m])
    };
    let p = run * m;
    for set in 0..sh + nbra {
        for t0 in (0..count).step_by(run) {
            let t1 = (t0 + run).min(count);
            let len = (t1 - t0) * m;
            let n = dispatch(class, t1 - t0)?;
            let r0 = set * rows + t0 * m;
            {
                let (mut x0, mut rest) = split_at_mut(&mut tiles, p);
                let (mut x1, mut rest) = split_at_mut(&mut rest, p);
                let (mut x2, mut rest) = split_at_mut(&mut rest, p);
                let (mut x3, mut rest) = split_at_mut(&mut rest, p);
                let (mut x4, _) = split_at_mut(&mut rest, p);
                put_with(gpu, host, &mut part_mut(&mut x0, 0, len), |x| {
                    for (i, v) in x[..len].iter_mut().enumerate() {
                        *v = g(r0 + i);
                    }
                })?;
                for (a, to) in [
                    (&k1q, &mut x1),
                    (&s1q, &mut x2),
                    (&k2q, &mut x3),
                    (&s2q, &mut x4),
                ] {
                    gpu.gemm(OP_N, OP_N, mi, n, mi, 1.0, a, mi, &x0, mi, 0.0, to, mi)?;
                }
            }
            with_read(gpu, host, &part(&tiles, p, 2 * p), |x| {
                for t in t0..t1 {
                    let (delta, delta_dot) = (delta0[t], dot[dl + t]);
                    for (k, l) in lam.iter().enumerate() {
                        let (here, at) = ((t - t0) * m + k, r0 + (t - t0) * m + k);
                        let a_g = x[here] + delta * x[p + here] + delta_dot * g(at);
                        dot[at] = (dot[at] - a_g) / (l + delta);
                    }
                }
            })?;
            {
                let (mut x0, mut rest) = split_at_mut(&mut tiles, p);
                let (_, mut rest) = split_at_mut(&mut rest, 4 * p);
                let (mut x5, mut rest) = split_at_mut(&mut rest, p);
                let (mut x6, _) = split_at_mut(&mut rest, p);
                put_with(gpu, host, &mut part_mut(&mut x0, 0, len), |x| {
                    x[..len].copy_from_slice(&dot[r0..r0 + len]);
                })?;
                gpu.gemm(
                    OP_N, OP_N, mi, n, mi, 1.0, &k1q, mi, &x0, mi, 0.0, &mut x5, mi,
                )?;
                gpu.gemm(
                    OP_N, OP_N, mi, n, mi, 1.0, &s1q, mi, &x0, mi, 0.0, &mut x6, mi,
                )?;
            }
            with_read(gpu, host, &part(&tiles, 2 * p, 5 * p), |x| {
                for t in t0..t1 {
                    let (delta, delta_dot, delta_ddot) = (delta0[t], dot[dl + t], ddot[dl + t]);
                    for (k, l) in lam.iter().enumerate() {
                        let (here, at) = ((t - t0) * m + k, r0 + (t - t0) * m + k);
                        let (sg, kkg, ssg, kgd, sgd) = (
                            x[here],
                            x[p + here],
                            x[2 * p + here],
                            x[3 * p + here],
                            x[4 * p + here],
                        );
                        let a2_g = kkg + delta * ssg + 2.0 * delta_dot * sg + delta_ddot * g(at);
                        let a1_gd = kgd + delta * sgd + delta_dot * dot[at];
                        ddot[at] = (ddot[at] - a2_g - 2.0 * a1_gd) / (l + delta);
                    }
                }
            })?;
        }
    }

    // The multipliers' tangents: W, Ẇ, Ẅ, A, Ȧ and Ä of a run of tuples in
    // six tiles (w the ket's, a over the ket's and every bra's at their
    // weights, the module's "PC-QD"), Ṁ and M̈ by gemm; then (Δ a, Δ̇ a + Δ ȧ, Δ̈ a + 2 Δ̇ ȧ + Δ ä)
    // in A's three, Ṁ_Δ and M̈_Δ; then Ṡ′ W, Ṡ′ Ẇ and S̈′ W there, and R̈ on
    // the host onto the orbital energies' bars.
    for x in [&mut m1, &mut md1, &mut m2, &mut md2] {
        on.zero(x)?;
    }
    let gs: [&dyn Fn(usize) -> f64; 3] = [&g, &|at| dot[at], &|at| ddot[at]];
    let wk = |o: usize, t: usize, pair: Pair, k: usize| w_of(gs[o], (t, pair, k), (m, rows));
    let ak = |o: usize, at: usize| {
        weight * gs[o](at)
            + weights
                .iter()
                .enumerate()
                .map(|(r, &wb)| wb * gs[o](own + r * rows + at))
                .sum::<f64>()
    };
    let (mut core_bar, mut virt_bar) = (vec![0.0; counts.core], vec![0.0; counts.virt]);
    for t0 in (0..count).step_by(run) {
        let t1 = (t0 + run).min(count);
        let len = (t1 - t0) * m;
        let n = dispatch(class, t1 - t0)?;
        {
            let (mut x0, mut rest) = split_at_mut(&mut tiles, p);
            let (mut x1, mut rest) = split_at_mut(&mut rest, p);
            let (mut x2, mut rest) = split_at_mut(&mut rest, p);
            let (mut x3, mut rest) = split_at_mut(&mut rest, p);
            let (mut x4, mut rest) = split_at_mut(&mut rest, p);
            let (mut x5, _) = split_at_mut(&mut rest, p);
            let delta_of = |t: usize| (delta0[t], dot[dl + t], ddot[dl + t]);
            for (o, to) in [&mut x0, &mut x1, &mut x2].into_iter().enumerate() {
                put_with(gpu, host, &mut part_mut(to, 0, len), |x| {
                    fill(class, counts, (t0..t1, m), x, &|t, pair, k| {
                        wk(o, t, pair, k)
                    })
                })?;
            }
            for (o, to) in [&mut x3, &mut x4, &mut x5].into_iter().enumerate() {
                put_with(gpu, host, &mut part_mut(to, 0, len), |x| {
                    fill(class, counts, (t0..t1, m), x, &|t, _, k| ak(o, t * m + k))
                })?;
            }
            let outer =
                |a: &Part<'_, f64>, b: &Part<'_, f64>, c: f64, to: &mut PartMut<'_, f64>| {
                    gpu.gemm(OP_N, OP_T, mi, mi, n, c, a, mi, b, mi, 1.0, to, mi)
                };
            {
                let (w, w1, w2) = (part(&x0, 0, len), part(&x1, 0, len), part(&x2, 0, len));
                let (a, a1, a2) = (part(&x3, 0, len), part(&x4, 0, len), part(&x5, 0, len));
                outer(&a1, &w, 1.0, &mut m1)?;
                outer(&a, &w1, 1.0, &mut m1)?;
                outer(&a2, &w, 1.0, &mut m2)?;
                outer(&a1, &w1, 2.0, &mut m2)?;
                outer(&a, &w2, 1.0, &mut m2)?;
            }
            let deltas: [&dyn Fn(usize, usize) -> f64; 3] = [
                &|t, k| delta_of(t).0 * ak(0, t * m + k),
                &|t, k| {
                    let (d0, d1, _) = delta_of(t);
                    d1 * ak(0, t * m + k) + d0 * ak(1, t * m + k)
                },
                &|t, k| {
                    let (d0, d1, d2) = delta_of(t);
                    let at = t * m + k;
                    d2 * ak(0, at) + 2.0 * d1 * ak(1, at) + d0 * ak(2, at)
                },
            ];
            for (o, to) in [&mut x3, &mut x4, &mut x5].into_iter().enumerate() {
                put_with(gpu, host, &mut part_mut(to, 0, len), |x| {
                    fill(class, counts, (t0..t1, m), x, &|t, _, k| deltas[o](t, k))
                })?;
            }
            {
                let (w, w1, w2) = (part(&x0, 0, len), part(&x1, 0, len), part(&x2, 0, len));
                let (a, a1, a2) = (part(&x3, 0, len), part(&x4, 0, len), part(&x5, 0, len));
                outer(&a1, &w, 1.0, &mut md1)?;
                outer(&a, &w1, 1.0, &mut md1)?;
                outer(&a2, &w, 1.0, &mut md2)?;
                outer(&a1, &w1, 2.0, &mut md2)?;
                outer(&a, &w2, 1.0, &mut md2)?;
            }
            for (s, from, to) in [
                (&s1q, &x0, &mut x3),
                (&s1q, &x1, &mut x4),
                (&s2q, &x0, &mut x5),
            ] {
                gpu.gemm(OP_N, OP_N, mi, n, mi, 1.0, s, mi, from, mi, 0.0, to, mi)?;
            }
        }
        let mut r_ddot = vec![0.0; t1 - t0];
        with_read(gpu, host, &part(&tiles, 3 * p, 3 * p), |x| {
            each_tuple(class, counts, t0..t1, |t, pair, _, _| {
                let mut r = 0.0;
                for k in 0..m {
                    let here = (t - t0) * m + k;
                    let [w, w1, w2] = [0, 1, 2].map(|o| wk(o, t, pair, k));
                    let [a, a1, a2] = [0, 1, 2].map(|o| ak(o, t * m + k));
                    let (z1, z2, z3) = (x[here], x[p + here], x[2 * p + here]);
                    r += a2 * w + 2.0 * a1 * w1 + a * w2 + 2.0 * (a1 * z1 + a * z2) + a * z3;
                }
                r_ddot[t - t0] = r;
            });
        })?;
        each_tuple(class, counts, t0..t1, |t, _, virt, core| {
            for &v in virt {
                virt_bar[v] += r_ddot[t - t0];
            }
            for &i in core {
                core_bar[i] -= r_ddot[t - t0];
            }
        });
    }

    // The bars at the multipliers' tangent: six walks along ẋ at 2μ̇.
    let (m1q, md1q) = (part(&m1, 0, mm), part(&md1, 0, mm));
    if let Some(s) = s1 {
        for (k, w) in LINE {
            for sign in [1.0, -1.0] {
                let t = sign * k * s;
                let c = 2.0 * sign * w / (2.0 * k * s);
                scale(gpu, (c, &m1q, mi), &mut rm)?;
                scale(gpu, (c, &md1q, mi), &mut rmd)?;
                let rung = at_base(
                    base,
                    counts,
                    (ub, vb),
                    (part(&rm, 0, mm), part(&rmd, 0, mm), part(&rm, 0, 0)),
                );
                let mut rows_of = Multiplied {
                    g: (c, &dot[..dl]),
                    base: (0.0, &[], &[]),
                    weights: (weight, &weights),
                    class,
                    counts,
                    m,
                };
                walk_at(
                    gpu,
                    (class, counts, batch),
                    (blocks, ket),
                    (first, t),
                    (&lens, &mut held),
                    (&rung, &mut rows_of),
                    bars,
                    &mut *pair_bars,
                    (&mut *lambda, frozen),
                    (&mut *host, &mut *host_info),
                    &mut work,
                    info,
                )?;
            }
        }
    }

    // U's tangent at 2μ̇: the symmetric difference along U̇ at the base
    // inputs, exact as at μ, U̇ = V_n Θ′ put back from Θ′.
    if let Some(tn) = &turned {
        let nd = tn.sp.nd;
        let ndi = dispatch(class, nd)?;
        let (mut ud, mut rest) = split_at_mut(&mut tiles, d2);
        let (mut th, mut rest) = split_at_mut(&mut rest, d2);
        let (mut at_u, _) = split_at_mut(&mut rest, d2);
        put(gpu, host, &mut th, &tn.theta_u)?;
        let v_n = part(&vb, 0, d * nd);
        gpu.gemm(
            OP_N, OP_N, di, mi, ndi, 1.0, &v_n, di, &th, ndi, 0.0, &mut ud, di,
        )?;
        let u_dot = part(&ud, 0, d * m);
        let u_norm = with_read(gpu, host, &ub, norm)?;
        let dot_norm = with_read(gpu, host, &u_dot, norm)?;
        if dot_norm > 0.0 {
            let h = (u_norm / dot_norm).log2().round().exp2();
            for sign in [1.0, -1.0] {
                let c = sign / h;
                gpu.geam(
                    OP_N,
                    OP_N,
                    di,
                    mi,
                    1.0,
                    &ub,
                    di,
                    sign * h,
                    &u_dot,
                    di,
                    &mut at_u,
                    di,
                )?;
                scale(gpu, (c, &m1q, mi), &mut rm)?;
                scale(gpu, (c, &md1q, mi), &mut rmd)?;
                let at = at_base(
                    base,
                    counts,
                    (part(&at_u, 0, d * m), vb),
                    (part(&rm, 0, mm), part(&rmd, 0, mm), part(&rm, 0, 0)),
                );
                let mut rows_of = Multiplied {
                    g: (c, &dot[..dl]),
                    base: (0.0, &[], &[]),
                    weights: (weight, &weights),
                    class,
                    counts,
                    m,
                };
                couplings_walk(
                    gpu,
                    class,
                    counts,
                    blocks,
                    (inputs, weight),
                    bras,
                    (batch, 0.0),
                    (Some((&at, Some(base_matrices))), Some(&mut rows_of)),
                    bars,
                    &mut *pair_bars,
                    (&mut *lambda, frozen),
                    (None, false),
                    (&mut *host, &mut *host_info),
                    &mut work,
                    info,
                )?;
            }
        }
    }

    // The base walk at μ̈ and the even stencil's centre at μ.
    let (m2q, md2q) = (part(&m2, 0, mm), part(&md2, 0, mm));
    gpu.geam(
        OP_N, OP_N, mi, mi, 1.0, &m2q, mi, centre, &mb, mi, &mut rm, mi,
    )?;
    gpu.geam(
        OP_N, OP_N, mi, mi, 1.0, &md2q, mi, centre, &mdb, mi, &mut rmd, mi,
    )?;
    let seeded = Held {
        core_bar,
        virt_bar,
        ..at_base(
            base,
            counts,
            (ub, vb),
            (part(&rm, 0, mm), part(&rmd, 0, mm), part(&rm, 0, 0)),
        )
    };
    let mut rows_of = Multiplied {
        g: (1.0, &ddot[..dl]),
        base: (centre, base.y_bar.host(), base.ys_bar.host()),
        weights: (weight, &weights),
        class,
        counts,
        m,
    };
    couplings_walk(
        gpu,
        class,
        counts,
        blocks,
        (inputs, weight),
        bras,
        (batch, 0.0),
        (Some((&seeded, Some(base_matrices))), Some(&mut rows_of)),
        bars,
        &mut *pair_bars,
        (&mut *lambda, frozen),
        (None, false),
        (&mut *host, &mut *host_info),
        &mut work,
        info,
    )?;
    drop(seeded);
    let Some(tn) = turned else {
        return Ok(());
    };

    // The span bar at second order (the module's "The kept span"): Ū's
    // rows at the base, `Vᵀ Ū = Vᵀ K U (M + Mᵀ) + Σ_rows (Vᵀ b) ȳᵀ`, into
    // s1p, and their tangent, `Vᵀ (K̇ U + K U̇)(M + Mᵀ) + Vᵀ K U (Ṁ + Ṁᵀ) +
    // Σ_rows (Vᵀ ḃ) ȳᵀ + Σ_rows (Vᵀ b) ȳ̇ᵀ`, into k1p, the leak's by the
    // walks at U = V, Vᵀ ḃ by the odd stencil along ẋ.
    let nd = tn.sp.nd;
    let ndi = dispatch(class, nd)?;
    let dm = d * m;
    let (mut t0, mut rest) = split_at_mut(&mut tiles, d2);
    let (mut t1, mut rest) = split_at_mut(&mut rest, d2);
    let (mut t2, mut rest) = split_at_mut(&mut rest, d2);
    let (mut t3, mut rest) = split_at_mut(&mut rest, d2);
    let (mut t4, mut rest) = split_at_mut(&mut rest, d2);
    let (mut t5, mut t6) = split_at_mut(&mut rest, d2);
    {
        let k0 = part(&base_matrices, d2, d2);
        gpu.gemm(
            OP_N, OP_N, di, mi, di, 1.0, &k0, di, &ub, di, 0.0, &mut t0, di,
        )?;
        gpu.gemm(
            OP_T, OP_N, di, mi, di, 1.0, &vb, di, &t0, di, 0.0, &mut t1, di,
        )?;
        gpu.geam(OP_N, OP_T, mi, mi, 1.0, &mb, mi, 1.0, &mb, mi, &mut t2, mi)?;
        gpu.gemm(
            OP_N, OP_N, di, mi, mi, 1.0, &t1, di, &t2, mi, 0.0, &mut s1p, di,
        )?;
        put(gpu, host, &mut k1p, &tn.early)?;
        gpu.geam(
            OP_N, OP_T, mi, mi, 1.0, &m1q, mi, 1.0, &m1q, mi, &mut t2, mi,
        )?;
        gpu.gemm(
            OP_N, OP_N, di, mi, mi, 1.0, &t1, di, &t2, mi, 1.0, &mut k1p, di,
        )?;
    }
    // ȳ̇ from ġ, the ket's and each bra's, in g̈'s place now its walk is
    // done.
    {
        let (ket_dot, bras_dot) = ddot[..dl].split_at_mut(own);
        <Multiplied<'_> as Rows<H>>::bars(
            &mut Multiplied {
                g: (1.0, &dot[..dl]),
                base: (0.0, &[], &[]),
                weights: (weight, &weights),
                class,
                counts,
                m,
            },
            0..count,
            ket_dot,
            bras_dot,
        );
    }
    let (y_bar_dot, ys_bar_dot) = ddot[..dl].split_at(own);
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
    let shifts = s1.map_or(&[][..], |_| &LINE[..]);
    for (k, w) in std::iter::once((0.0, 0.0)).chain(shifts.iter().copied()) {
        for sign in if k == 0.0 {
            &[1.0][..]
        } else {
            &[1.0, -1.0][..]
        } {
            let mut rows_of = Leak {
                class,
                dims: (d, m, count),
                sinks: [None, None],
                tile: &mut s2p,
            };
            if k == 0.0 {
                rows_of.sinks = [
                    Some((1.0, (base.y_bar.host(), base.ys_bar.host()), &mut s1p)),
                    Some((1.0, (y_bar_dot, ys_bar_dot), &mut k1p)),
                ];
                couplings_walk(
                    gpu,
                    class,
                    counts,
                    blocks,
                    (inputs, weight),
                    bras,
                    (batch, 0.0),
                    (Some((&probe, Some(base_matrices))), Some(&mut rows_of)),
                    bars,
                    &mut *pair_bars,
                    (&mut *lambda, frozen),
                    (None, false),
                    (&mut *host, &mut *host_info),
                    &mut work,
                    info,
                )?;
                continue;
            }
            let s = s1.unwrap_or(0.0);
            let t = sign * k * s;
            let c = sign * w / (2.0 * k * s);
            rows_of.sinks[0] = Some((c, (base.y_bar.host(), base.ys_bar.host()), &mut k1p));
            walk_at(
                gpu,
                (class, counts, batch),
                (blocks, ket),
                (first, t),
                (&lens, &mut held),
                (&probe, &mut rows_of),
                bars,
                &mut *pair_bars,
                (&mut *lambda, frozen),
                (&mut *host, &mut *host_info),
                &mut work,
                info,
            )?;
        }
    }
    drop(probe);

    // Ÿ at fixed R into rmd, twice `span_bar_dot` at Ṙ = Ū̇ Uᵀ + Ū U̇ᵀ,
    // which reads Ṙ's kept columns (Ū̇'s), and once `V_n [(Ṙ′_nn Θ) ⊘ Γ]
    // V_kᵀ`, Ṙ′_nn = (V_nᵀ Ū) Θ′ᵀ, which it does not (the module's "The
    // kept span").
    put(gpu, host, &mut m2, &tn.e)?;
    put(gpu, host, &mut md1, &tn.theta)?;
    put(gpu, host, &mut md2, &tn.s_ddot)?;
    put(gpu, host, &mut part_mut(&mut k2p, d * nd, dm), &tn.q_kept)?;
    let (e, theta) = (part(&m2, 0, d2), part(&md1, 0, nd * m));
    span_bar_second(
        gpu,
        class,
        host,
        &tn.sp,
        (&md2, vb, ub, part(&s1p, 0, dm)),
        (e, theta, part(&k2p, 0, d2)),
        [&mut t0, &mut t1, &mut t2, &mut t3, &mut t4, &mut t5],
        &mut rmd,
    )?;
    span_bar_dot(
        gpu,
        class,
        host,
        &tn.sp,
        (vb, ub, part(&k1p, 0, dm)),
        (e, theta),
        [&mut t0, &mut t1, &mut t2, &mut t3, &mut t4, &mut t5],
        &mut md2,
    )?;
    add(gpu, (2.0, &part(&md2, 0, d2), d2i), &one, &mut rmd)?;
    put(gpu, host, &mut t6, &tn.theta_u)?;
    gpu.gemm(
        OP_N, OP_T, ndi, ndi, mi, 1.0, &s1p, di, &t6, ndi, 0.0, &mut t0, ndi,
    )?;
    gpu.gemm(
        OP_N, OP_N, ndi, mi, ndi, 1.0, &t0, ndi, &theta, ndi, 0.0, &mut t1, ndi,
    )?;
    let mut divided = with_read(gpu, host, &part(&t1, 0, nd * m), <[f64]>::to_vec)?;
    tn.sp.by_gaps(&mut divided);
    put(gpu, host, &mut t1, &divided)?;
    let (v_n, v_k) = (part(&vb, 0, d * nd), part(&vb, d * nd, dm));
    gpu.gemm(
        OP_N, OP_N, di, mi, ndi, 1.0, &v_n, di, &t1, ndi, 0.0, &mut t2, di,
    )?;
    gpu.gemm(
        OP_N, OP_T, di, di, mi, 1.0, &t2, di, &v_k, di, 1.0, &mut rmd, di,
    )?;

    // Onto S̄ as U M_Δ Uᵀ of a walk at U = 1 with nothing else held,
    // symmetrized as the span bar is: no bra, its T̄ zero, so the ket's
    // matrices alone.
    put_with(gpu, host, &mut t0, |x| {
        x[..d2].fill(0.0);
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
            (part(&t0, 0, d2), vb),
            (part(&rm, 0, d2), part(&rmd, 0, d2), part(&rm, 0, 0)),
        )
    };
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
            Some(&mut Leak::<PartMut<'_, f64>, _> {
                class,
                dims: (d, d, count),
                sinks: [None, None],
                tile: &mut t1,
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

/// `x` over the tuples `ts`, `m` modes each, a tuple's mode `k` at `f` of
/// it, its pairing and `k`.
fn fill(
    class: Class,
    counts: &Counts,
    (ts, m): (Range<usize>, usize),
    x: &mut [f64],
    f: &dyn Fn(usize, Pair, usize) -> f64,
) {
    let t0 = ts.start;
    each_tuple(class, counts, ts, |t, pair, _, _| {
        for k in 0..m {
            x[(t - t0) * m + k] = f(t, pair, k);
        }
    });
}

/// Tuple `t`'s w at mode `k` over the multipliers `g` (a row's, by its
/// index in `y`'s layout), by its pairing, `m` modes and `rows` a share.
fn w_of(
    g: &dyn Fn(usize) -> f64,
    (t, pair, k): (usize, Pair, usize),
    (m, rows): (usize, usize),
) -> f64 {
    let at = t * m + k;
    match pair {
        Pair::Single(s) => s * g(at),
        Pair::Row(p) => 2.0 * g(at) - g(p * m + k),
        Pair::Exchange => 2.0 * g(at) - g(rows + at),
    }
}

/// A rung's rows: its `ȳ` the base walk's, the ket's and each bra's
/// (`bars`), scaled by `c`, and what it reads added onto each of `reads`'
/// slabs at its coefficient, laid as [`rows_len`](super::pc_hvp)'s rows,
/// `m` modes over `count` tuples.
struct Rung<'r> {
    c: f64,
    bars: (&'r [f64], &'r [f64]),
    m: usize,
    count: usize,
    reads: [(f64, Option<&'r mut [f64]>); 2],
}

impl<H> Rows<H> for Rung<'_> {
    fn bars(&mut self, ts: Range<usize>, y_bar: &mut [f64], ys_bar: &mut [f64]) {
        let (rows, nb) = (self.count * self.m, ts.len() * self.m);
        for (from, to) in [(self.bars.0, y_bar), (self.bars.1, ys_bar)] {
            if from.is_empty() || nb == 0 {
                to.fill(0.0);
                continue;
            }
            for (whole, here) in runs(to.len() / nb, rows, (&ts, self.m)) {
                for (x, v) in to[here].iter_mut().zip(&from[whole]) {
                    *x = self.c * v;
                }
            }
        }
    }

    fn read(&mut self, ts: Range<usize>, y: &[f64], ys: &[f64], delta: &[f64]) {
        let (rows, nb) = (self.count * self.m, ts.len() * self.m);
        if nb == 0 {
            return;
        }
        let (own, theirs) = (y.len() / nb, ys.len() / nb);
        for (c, slab) in &mut self.reads {
            let Some(slab) = slab.as_deref_mut() else {
                continue;
            };
            let (yd, rest) = slab.split_at_mut(own * rows);
            let (ysd, dd) = rest.split_at_mut(theirs * rows);
            for (from, to, n) in [(y, yd, own), (ys, ysd, theirs)] {
                for (whole, here) in runs(n, rows, (&ts, self.m)) {
                    for (x, v) in to[whole].iter_mut().zip(&from[here]) {
                        *x += *c * v;
                    }
                }
            }
            for (x, v) in dd[ts.clone()].iter_mut().zip(delta) {
                *x += *c * v;
            }
        }
    }
}

/// A walk's rows at the multipliers `g.1` (the ket's rows and then each
/// bra's, laid as [`rows_len`](super::pc_hvp)'s) scaled by `g.0`: the
/// ket's `ȳ` by the energy's pairing at its weight `weights.0` and each
/// bra's coupling's at its `weights.1`, each bra's `ȳ` `−W̄_IJ w` (the
/// module's "PC-QD"); plus `base.1`'s and `base.2`'s `ȳ`, the ket's and the
/// bras', scaled by `base.0`. It reads nothing.
struct Multiplied<'r> {
    g: (f64, &'r [f64]),
    base: (f64, &'r [f64], &'r [f64]),
    weights: (f64, &'r [f64]),
    class: Class,
    counts: &'r Counts,
    m: usize,
}

impl<H> Rows<H> for Multiplied<'_> {
    fn bars(&mut self, ts: Range<usize>, y_bar: &mut [f64], ys_bar: &mut [f64]) {
        let m = self.m;
        let (c, g) = self.g;
        let (weight, bras) = self.weights;
        let rows = tuples(self.class, self.counts, sizes(self.class, self.counts).1) * m;
        let own = shares(self.class) * rows;
        let (t0, nb) = (ts.start, ts.len() * m);
        y_bar.fill(0.0);
        ys_bar.fill(0.0);
        each_tuple(self.class, self.counts, ts.clone(), |t, pair, _, _| {
            for k in 0..m {
                let (at, here) = (t * m + k, (t - t0) * m + k);
                let cw = c * weight;
                match pair {
                    Pair::Single(s) => y_bar[here] -= cw * 2.0 * s * g[at],
                    Pair::Row(p) => y_bar[here] -= cw * (4.0 * g[at] - 2.0 * g[p * m + k]),
                    Pair::Exchange => {
                        y_bar[here] -= cw * (4.0 * g[at] - g[rows + at]);
                        y_bar[nb + here] += cw * g[at];
                    }
                }
                // Each bra's coupling −Σ y_I w: its ȳ on y_I, its share of
                // the ket's ȳ. A partner row is in the batch.
                let w = w_of(&|i| g[i], (t, pair, k), (m, rows));
                for (r, &wb) in bras.iter().enumerate() {
                    let gb = c * wb * g[own + r * rows + at];
                    ys_bar[r * nb + here] -= c * wb * w;
                    match pair {
                        Pair::Single(s) => y_bar[here] -= s * gb,
                        Pair::Row(p) => {
                            y_bar[here] -= 2.0 * gb;
                            y_bar[(p - t0) * m + k] += gb;
                        }
                        Pair::Exchange => {
                            y_bar[here] -= 2.0 * gb;
                            y_bar[nb + here] += gb;
                        }
                    }
                }
            }
        });
        let (c0, ket, theirs) = self.base;
        if c0 != 0.0 && nb > 0 {
            for (from, to) in [(ket, &mut *y_bar), (theirs, &mut *ys_bar)] {
                for (whole, here) in runs(to.len() / nb, rows, (&ts, m)) {
                    for (x, v) in to[here].iter_mut().zip(&from[whole]) {
                        *x += c0 * v;
                    }
                }
            }
        }
    }

    fn read(&mut self, _: Range<usize>, _: &[f64], _: &[f64], _: &[f64]) {}
}

/// One fixed walk of `class` at the held set `set` with its rows `rows`, at
/// the ket `ket` and its bras each moved by `t` along `tangent` (the
/// blocks', the ket's and each bra's entry's tangents), each entry shifted
/// into `held`, [`shift`]'s layout over `lens`, the ket's whole and each
/// bra's first [`ENTRY`] fields after it: the walk's bars onto `bars`,
/// `pair_bars` and Λ.
#[allow(
    clippy::too_many_arguments,
    reason = "couplings_walk's, the tangent and the shifted entries in the inputs' place"
)]
#[allow(
    clippy::type_complexity,
    reason = "the ket and its bras, and the tangent of each"
)]
#[allow(
    clippy::disallowed_macros,
    reason = "each bra's moved orbital energies and its entry, n_core and n_virt long a bra"
)]
#[track_caller]
fn walk_at<B, D, H, I>(
    gpu: &GpuResources,
    (class, counts, batch): (Class, &Counts, Batch),
    (blocks, ket): (
        &MoBlocks<impl DeviceSlice<f64>>,
        ((&EnergyInputs<'_>, f64), &[(&EnergyInputs<'_>, f64)]),
    ),
    ((dot_blocks, dot, dots), t): ((&MoBlocks<D>, &EnergyInputs<'_>, &[&EnergyInputs<'_>]), f64),
    (lens, held): (&[usize; 15], &mut PartMut<'_, f64>),
    (set, rows): (&Held<B>, &mut dyn Rows<H>),
    bars: &mut EnergyBars<'_>,
    pair_bars: &mut impl DeviceSliceMut<f64>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    work: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Status
where
    B: HeldField,
    D: DeviceSlice<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let ((inputs, weight), bras) = ket;
    let along = [((dot_blocks, dot), 1.0)];
    let mut entry_lens = *lens;
    entry_lens[ENTRY..].fill(0);
    let (ket_len, entry_len) = (lens.iter().sum(), entry_lens.iter().sum::<usize>());
    let e_core = moved(inputs.e_core, &along, t, |d| d.e_core);
    let e_virt = moved(inputs.e_virt, &along, t, |d| d.e_virt);
    let bra_along: Vec<[((&MoBlocks<D>, &EnergyInputs<'_>), f64); 1]> =
        dots.iter().map(|&d| [((dot_blocks, d), 1.0)]).collect();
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
    let (mut ket_held, mut bra_held) = split_at_mut(held, ket_len);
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
        lens,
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
        .map(|(r, (&(b, _), (ec, ev)))| laid((&bra_held, r * entry_len), &entry_lens, b, (ec, ev)))
        .collect();
    let at_bras: Vec<(&EnergyInputs<'_>, f64)> = at_bras
        .iter()
        .zip(bras)
        .map(|(b, &(_, w))| (b, w))
        .collect();
    couplings_walk(
        gpu,
        class,
        counts,
        &at_blocks,
        (&at_inputs, weight),
        &at_bras,
        (batch, 0.0),
        (Some((set, None)), Some(rows)),
        bars,
        pair_bars,
        (lambda, frozen),
        (None, false),
        (host, host_info),
        work,
        info,
    )?;
    Ok(())
}

/// The kept span's turn at second order along a line whose metric's second
/// tangent is `s_ddot` (the module's "The kept span"), over V, U and the
/// span `sp`, E and Θ [`span_turn`](super::pc_hvp::span_turn) left at them: Ẍ into `x_ddot` (`nd ×
/// m`), V̈'s blocks `Q̈ = Vᵀ V̈` into `q_ddot` (`d × d`), through the tiles
/// `t0` and `t1` of `d²`; it returns σ̈.
#[debug_requires(le!(1, sp.nd), "the cut drops a mode")]
#[allow(
    clippy::disallowed_macros,
    reason = "the divided differences and σ̈ on the host, nd × m and d"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "span_turn's, the span and its first order in its place"
)]
#[track_caller]
fn span_turn_second<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    host: &mut Option<H>,
    sp: &Span,
    (s_ddot, v, u): (&impl DeviceSlice<f64>, Part<'_, f64>, Part<'_, f64>),
    (e, theta): (Part<'_, f64>, Part<'_, f64>),
    (t0, t1): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (x_ddot, q_ddot): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
) -> Result<Vec<f64>> {
    let nd = sp.nd;
    let m = sp.gap.len() / nd;
    let d = nd + m;
    let (di, mi, ndi, d1) = (
        dispatch(class, d)?,
        dispatch(class, m)?,
        dispatch(class, nd)?,
        dispatch(class, d + 1)?,
    );
    let v_k = part(&v, d * nd, d * m);
    // F = Vᵀ S̈ V, and its diagonal, stride d + 1, into t1's head.
    gpu.gemm(OP_N, OP_N, di, di, di, 1.0, s_ddot, di, &v, di, 0.0, t1, di)?;
    gpu.gemm(OP_T, OP_N, di, di, di, 1.0, &v, di, &*t1, di, 0.0, t0, di)?;
    gpu.geam(OP_N, OP_N, 1, di, 1.0, &*t0, d1, 0.0, &*t0, d1, t1, 1)?;
    let f_diag = with_read(gpu, host, &part(&*t1, 0, d), <[f64]>::to_vec)?;
    // Z̈ = (F_nk + 2 (E_nn Θ − Θ E_kk)) ⊘ Γ, into t1's head.
    let e_kk = part(&e, nd + d * nd, d * m - nd);
    gpu.gemm(
        OP_N, OP_N, ndi, mi, ndi, 2.0, &e, di, &theta, ndi, 0.0, t1, ndi,
    )?;
    gpu.gemm(
        OP_N, OP_N, ndi, mi, mi, -2.0, &theta, ndi, &e_kk, di, 1.0, t1, ndi,
    )?;
    let f_nk = part(&*t0, d * nd, d * m);
    gpu.geam(
        OP_N, OP_N, ndi, mi, 1.0, &*t1, ndi, 1.0, &f_nk, di, x_ddot, ndi,
    )?;
    let mut z = with_read(gpu, host, &part(&*x_ddot, 0, nd * m), <[f64]>::to_vec)?;
    sp.by_gaps(&mut z);
    put(gpu, host, t1, &z)?;
    // σ̈ from E_nk Θ across the cut, Θ = E_nk ⊘ Γ.
    let mut sigma_ddot = f_diag;
    with_read(gpu, host, &part(&e, d * nd, d * m), |x| {
        for (l, (col, gaps)) in x.chunks(d).zip(sp.gap.chunks(nd)).enumerate() {
            for (n, (&e_nl, &g)) in col[..nd].iter().zip(gaps).enumerate() {
                let share = if g > 0.0 { 2.0 * e_nl * e_nl / g } else { 0.0 };
                sigma_ddot[nd + l] += share;
                sigma_ddot[n] -= share;
            }
        }
    })?;
    // Ẍ = Z̈ V_kᵀ U.
    gpu.gemm(OP_T, OP_N, mi, mi, di, 1.0, &v_k, di, &u, di, 0.0, t0, mi)?;
    gpu.gemm(
        OP_N, OP_N, ndi, mi, mi, 1.0, &*t1, ndi, &*t0, mi, 0.0, x_ddot, ndi,
    )?;
    // Q̈'s blocks at leading dimension d: −Θ Θᵀ, −Z̈ᵀ, Z̈ and −Θᵀ Θ.
    let block = |at: usize, rows: usize, cols: usize| (at, d * (cols - 1) + rows);
    let (nn, kn, nk, kk) = (
        block(0, nd, nd),
        block(nd, m, nd),
        block(d * nd, nd, m),
        block(nd + d * nd, m, m),
    );
    gpu.gemm(
        OP_N,
        OP_T,
        ndi,
        ndi,
        mi,
        -1.0,
        &theta,
        ndi,
        &theta,
        ndi,
        0.0,
        &mut part_mut(q_ddot, nn.0, nn.1),
        di,
    )?;
    gpu.geam(
        OP_T,
        OP_N,
        mi,
        ndi,
        -1.0,
        &*t1,
        ndi,
        0.0,
        &*t1,
        mi,
        &mut part_mut(q_ddot, kn.0, kn.1),
        di,
    )?;
    gpu.geam(
        OP_N,
        OP_N,
        ndi,
        mi,
        1.0,
        &*t1,
        ndi,
        0.0,
        &*t1,
        ndi,
        &mut part_mut(q_ddot, nk.0, nk.1),
        di,
    )?;
    gpu.gemm(
        OP_T,
        OP_N,
        mi,
        mi,
        ndi,
        -1.0,
        &theta,
        ndi,
        &theta,
        ndi,
        0.0,
        &mut part_mut(q_ddot, kk.0, kk.1),
        di,
    )?;
    Ok(sigma_ddot)
}

/// The span bar's second derivative in V and σ at fixed R = Ū Uᵀ along a
/// line whose metric's second tangent is `s_ddot` (the module's "The kept
/// span"), from `Vᵀ Ū` (`vu_bar`, `d × m`), V and U, E and Θ as
/// [`span_turn`](super::pc_hvp::span_turn) left them and Q̈ as
/// `span_turn_second` left it: Ÿ into `out` (`d × d`), through six tiles of
/// `d²`.
#[debug_requires(le!(1, sp.nd), "the cut drops a mode")]
#[debug_requires(le!(sp.nd, sp.gap.len()), "the cut keeps a mode")]
#[allow(
    clippy::disallowed_macros,
    reason = "Ψ, Ψ̇, X and Ẋ's divided differences on the host, nd × m each"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "span_bar_dot's, the line's second tangent and Q̈ beside it"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the one body: R′, Ġ, the four divided differences and Ÿ's blocks"
)]
#[track_caller]
fn span_bar_second<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, T: DeviceSliceMut<f64>>(
    gpu: &GpuResources,
    class: Class,
    host: &mut Option<H>,
    sp: &Span,
    (s_ddot, v, u, vu_bar): (
        &impl DeviceSlice<f64>,
        Part<'_, f64>,
        Part<'_, f64>,
        Part<'_, f64>,
    ),
    (e, theta, q_ddot): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    [ta, tb, tc, psi_t, x_t, psi_dot_t]: [&mut T; 6],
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
    // The blocks of a d × d at leading dimension d.
    let block = |at: usize, rows: usize, cols: usize| (at, d * (cols - 1) + rows);
    let (nn, kn, nk, kk) = (
        block(0, nd, nd),
        block(nd, m, nd),
        block(d * nd, nd, m),
        block(nd + d * nd, m, m),
    );
    // An nd × m block's host copy, from its d × m columns.
    let rows = |x: &[f64]| -> Vec<f64> { x.chunks(d).flat_map(|c| c[..nd].to_vec()).collect() };
    let (e_nk, e_kk, z_ddot) = (
        part(&e, nk.0, nk.1),
        part(&e, kk.0, kk.1),
        part(&q_ddot, nk.0, nk.1),
    );
    // R' = (Vᵀ Ū)(Uᵀ V) into tb, F = Vᵀ S̈ V into tc.
    gpu.gemm(OP_T, OP_N, mi, di, di, 1.0, &u, di, &v, di, 0.0, ta, mi)?;
    gpu.gemm(
        OP_N, OP_N, di, di, mi, 1.0, &vu_bar, di, &*ta, mi, 0.0, tb, di,
    )?;
    gpu.gemm(OP_N, OP_N, di, di, di, 1.0, s_ddot, di, &v, di, 0.0, ta, di)?;
    gpu.gemm(OP_T, OP_N, di, di, di, 1.0, &v, di, &*ta, di, 0.0, tc, di)?;
    let (r_nn, r_kn, r_nk, r_kk) = (
        part(&*tb, nn.0, nn.1),
        part(&*tb, kn.0, kn.1),
        part(&*tb, nk.0, nk.1),
        part(&*tb, kk.0, kk.1),
    );
    // Ψ = R'_nk ⊘ Γ.
    let mut psi = with_read(gpu, host, &part(&*tb, d * nd, d * m), rows)?;
    sp.by_gaps(&mut psi);
    put(gpu, host, psi_t, &psi)?;
    // C = E_nn Ψ − Ψ E_kk − Θ R'_kk, X = C ⊘ Γ and Ψ̇ = (C + R'_nn Θ) ⊘ Γ.
    gpu.gemm(
        OP_N, OP_N, ndi, mi, ndi, 1.0, &e, di, &*psi_t, ndi, 0.0, ta, ndi,
    )?;
    gpu.gemm(
        OP_N, OP_N, ndi, mi, mi, -1.0, &*psi_t, ndi, &e_kk, di, 1.0, ta, ndi,
    )?;
    gpu.gemm(
        OP_N, OP_N, ndi, mi, mi, -1.0, &theta, ndi, &r_kk, di, 1.0, ta, ndi,
    )?;
    let mut x = with_read(gpu, host, &part(&*ta, 0, nd * m), <[f64]>::to_vec)?;
    sp.by_gaps(&mut x);
    put(gpu, host, x_t, &x)?;
    gpu.gemm(
        OP_N, OP_N, ndi, mi, ndi, 1.0, &r_nn, di, &theta, ndi, 1.0, ta, ndi,
    )?;
    let mut psi_dot = with_read(gpu, host, &part(&*ta, 0, nd * m), <[f64]>::to_vec)?;
    sp.by_gaps(&mut psi_dot);
    put(gpu, host, psi_dot_t, &psi_dot)?;
    // Ġ's diagonal blocks onto F's: F_nn − Θ E_nkᵀ − E_nk Θᵀ and F_kk +
    // Θᵀ E_nk + E_nkᵀ Θ.
    gpu.gemm(
        OP_N,
        OP_T,
        ndi,
        ndi,
        mi,
        -1.0,
        &theta,
        ndi,
        &e_nk,
        di,
        1.0,
        &mut part_mut(tc, nn.0, nn.1),
        di,
    )?;
    gpu.gemm(
        OP_N,
        OP_T,
        ndi,
        ndi,
        mi,
        -1.0,
        &e_nk,
        di,
        &theta,
        ndi,
        1.0,
        &mut part_mut(tc, nn.0, nn.1),
        di,
    )?;
    gpu.gemm(
        OP_T,
        OP_N,
        mi,
        mi,
        ndi,
        1.0,
        &theta,
        ndi,
        &e_nk,
        di,
        1.0,
        &mut part_mut(tc, kk.0, kk.1),
        di,
    )?;
    gpu.gemm(
        OP_T,
        OP_N,
        mi,
        mi,
        ndi,
        1.0,
        &e_nk,
        di,
        &theta,
        ndi,
        1.0,
        &mut part_mut(tc, kk.0, kk.1),
        di,
    )?;
    // Ṙ'_kk = Θᵀ R'_nk + R'_kn Θ into ta.
    gpu.gemm(
        OP_T, OP_N, mi, mi, ndi, 1.0, &theta, ndi, &r_nk, di, 0.0, ta, mi,
    )?;
    gpu.gemm(
        OP_N, OP_N, mi, mi, ndi, 1.0, &r_kn, di, &theta, ndi, 1.0, ta, mi,
    )?;
    // Ẋ ⊙ Γ into out's head.
    let (g_nn, g_kk) = (part(&*tc, nn.0, nn.1), part(&*tc, kk.0, kk.1));
    let (psi_d, x_d, psi_dot_d) = (
        part(&*psi_t, 0, nd * m),
        part(&*x_t, 0, nd * m),
        part(&*psi_dot_t, 0, nd * m),
    );
    gpu.gemm(
        OP_N, OP_N, ndi, mi, ndi, 1.0, &g_nn, di, &psi_d, ndi, 0.0, out, ndi,
    )?;
    for right in [&psi_dot_d, &x_d] {
        gpu.gemm(
            OP_N, OP_N, ndi, mi, ndi, 1.0, &e, di, right, ndi, 1.0, out, ndi,
        )?;
    }
    for (left, right) in [(&psi_dot_d, &e_kk), (&psi_d, &g_kk), (&x_d, &e_kk)] {
        gpu.gemm(
            OP_N, OP_N, ndi, mi, mi, -1.0, left, ndi, right, di, 1.0, out, ndi,
        )?;
    }
    gpu.gemm(
        OP_N, OP_N, ndi, mi, mi, -1.0, &z_ddot, di, &r_kk, di, 1.0, out, ndi,
    )?;
    gpu.gemm(
        OP_N, OP_N, ndi, mi, mi, -1.0, &theta, ndi, &*ta, mi, 1.0, out, ndi,
    )?;
    let mut x_dot = with_read(gpu, host, &part(&*out, 0, nd * m), <[f64]>::to_vec)?;
    sp.by_gaps(&mut x_dot);
    // Ÿ's blocks in the frame into tc, ΘᵀΨ and ΨΘᵀ in ta.
    let mm = m * m;
    gpu.gemm(
        OP_T,
        OP_N,
        mi,
        mi,
        ndi,
        1.0,
        &theta,
        ndi,
        &psi_d,
        ndi,
        0.0,
        &mut part_mut(ta, 0, mm),
        mi,
    )?;
    gpu.gemm(
        OP_N,
        OP_T,
        ndi,
        ndi,
        mi,
        1.0,
        &psi_d,
        ndi,
        &theta,
        ndi,
        0.0,
        &mut part_mut(ta, mm, nd * nd),
        ndi,
    )?;
    let (th_psi, psi_th) = (part(&*ta, 0, mm), part(&*ta, mm, nd * nd));
    {
        let mut at = part_mut(tc, nn.0, nn.1);
        for (k, (left, right)) in [(&psi_dot_d, &theta), (&x_d, &theta)]
            .into_iter()
            .enumerate()
        {
            let beta = if k == 0 { 0.0 } else { 1.0 };
            gpu.gemm(
                OP_N, OP_T, ndi, ndi, mi, 1.0, left, ndi, right, ndi, beta, &mut at, di,
            )?;
        }
        gpu.gemm(
            OP_N, OP_T, ndi, ndi, mi, 1.0, &psi_d, ndi, &z_ddot, di, 1.0, &mut at, di,
        )?;
    }
    {
        put(gpu, host, tb, &x_dot)?;
        let mut at = part_mut(tc, nk.0, nk.1);
        gpu.geam(
            OP_N, OP_N, ndi, mi, 1.0, &*tb, ndi, 0.0, &*tb, ndi, &mut at, di,
        )?;
        gpu.gemm(
            OP_N, OP_N, ndi, mi, mi, -1.0, &theta, ndi, &th_psi, mi, 1.0, &mut at, di,
        )?;
        gpu.gemm(
            OP_N, OP_N, ndi, mi, ndi, -1.0, &psi_th, ndi, &theta, ndi, 1.0, &mut at, di,
        )?;
    }
    gpu.gemm(
        OP_N,
        OP_T,
        mi,
        ndi,
        mi,
        -2.0,
        &th_psi,
        mi,
        &theta,
        ndi,
        0.0,
        &mut part_mut(tc, kn.0, kn.1),
        di,
    )?;
    {
        let mut at = part_mut(tc, kk.0, kk.1);
        gpu.gemm(
            OP_T, OP_N, mi, mi, ndi, -1.0, &z_ddot, di, &psi_d, ndi, 0.0, &mut at, di,
        )?;
        for right in [&psi_dot_d, &x_d] {
            gpu.gemm(
                OP_T, OP_N, mi, mi, ndi, -1.0, &theta, ndi, right, ndi, 1.0, &mut at, di,
            )?;
        }
    }
    // Ÿ = V (the frame's blocks) Vᵀ.
    gpu.gemm(OP_N, OP_N, di, di, di, 1.0, &v, di, &*tc, di, 0.0, tb, di)?;
    gpu.gemm(OP_N, OP_T, di, di, di, 1.0, &*tb, di, &v, di, 0.0, out, di)?;
    Ok(())
}

mod span;

#[cfg(test)]
mod tests;
