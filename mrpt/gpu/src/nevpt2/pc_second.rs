//! Computes partially contracted NEVPT2's third order, class by class, for
//! the cubic (`docs/nevpt2_cubic.md`, "The second line tangent").
//!
//! It is the second derivative Ë of a class's bars along a line of the
//! class walk's inputs, x(s) with x′(0) = ẋ and x″(0) = ẍ, forward over
//! forward over the reverse pass of [`super::pc_adjoint`], one order past
//! [`super::pc_hvp`], for the cubic (`docs/nevpt2_cubic.md`, "The second
//! line tangent"). One class's is [`class_energy_second`], over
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

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::Status;
use fb_core::le;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, split_at_mut,
};

pub use self::couplings::class_couplings_second;
use super::pc_adjoint::{Held, HeldField};
use super::pc_hvp::Rotation;
use super::sc::EnergyInputs;
use super::sc_adjoint::EnergyBars;
use crate::class::{Batch, Class};
use crate::integrals::{Counts, MoBlocks};

/// Builds the second derivative of the bars of `class` at the state
/// `inputs` over the MO blocks `blocks` on gpu0, along the line whose
/// first and second tangents are `line`'s.
///
/// Each tangent is its blocks' and its inputs' (δ's unread). They are the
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
/// each. It synchronizes a few times a slab, nineteen walks and four
/// builds a call, thirteen and two when ẍ is zero, and twelve more walks
/// where the kept span's rotation is taken and the cut drops a mode. It is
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
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy_hvp_at's, the line in the direction's place"
)]
#[expect(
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

mod couplings;
mod frame;
mod rows;
mod span;

#[cfg(test)]
mod tests;
