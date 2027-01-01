//! Runs the uniform solve backwards: its plan, its scratch and its two entries.
//!
//! # The uniform solve backwards
//!
//! [`uniform_class_adjoint`] runs [`crate::nevpt2::pc`]'s "The uniform solve"
//! backwards at a symmetric W̄ on C, over [`uniform_adjoint_scratch`]'s.
//! In h′'s frame (`h′ = V e Vᵀ`) the multipliers on C′ are `C̄′ = Vᵀ W̄ V`,
//! and every ket N is a PC-QD ket of the one stacked pencil at
//! `λ = ω − e_N`, its bras every root's `y`: with `w_N` the ket's weight
//! row (`c g`, or `2 g − g′` of the pair forms), `Q_N = Σ_P C̄′_PN y_P` and
//! `a_N = Q_N / (ω + Δ − e_N)`,
//!
//! ```text
//! ȳ_P −= Σ_N C̄′_PN w_N     ȳ_N −= c a_N (−2 a_N, + a_N on the partner's or the exchange row)
//! M = Σ_N Σ_t a wᵀ          M_Δ = Σ_N Σ_t (Δ_t − e_N) a wᵀ          ∂/∂Δ_t = Σ_N a·w
//! ```
//!
//! and the frame's whole dependence on h′, e and V together, is
//! `h̄′ = V H̄′ Vᵀ`, `H̄′_KN = −Σ_tλ a_K w_N`, the resolvent `(z − h′)⁻¹`'s
//! derivative, with no eigenvector derivative. The stack's bars follow
//! the solve's (`walk_back`, "The solve backwards") at `n d`: `Ā = U M Uᵀ` and `S̄ = U M_Δ Uᵀ + Y`, each
//! symmetrized as the pencil read them, Y the kept span's rotation with
//! `Ū = Σ_r B_r T̄_r + S₁_r t̄1_r + A U (M + Mᵀ)`; `B̄_r = U T̄_rᵀ` and
//! `S̄₁_r = U t̄1_rᵀ`, unsymmetrized. Pair (a, b)'s K̄ is Ā's block, its S̄
//! `S̄_(a,b) + Σ_c h′_bc Ā_(a,c) + V_bc B̄_(a,c)` and its S̄₁
//! `Σ_c V_bc S̄₁_(c; a)`, each back through the regrouping and
//! `make_transition`'s reverse onto that pair's bars; h̄′ takes
//! `Σ_a ⟨Ā_(a,c), S_(a,b)⟩` beside the frame's, and h̄ is h̄′ symmetrized
//! less its mean diagonal. A mode the pole rule skips for ket N, its
//! numerator at round-off, still carries that ket's multipliers: its term
//! is nothing in C, but its first order, `a_N` onto `ȳ_N`, is not, since
//! a bra's numerator need not vanish with the ket's (a symmetry's zero,
//! the open-shell cation's). On a pole, `ω + Δ − e_N` at round-off of
//! its terms, it carries none. Sijrs is its SC energy's reverse at
//! `tr W̄`.
//!
//! The classes' homogeneity sums, which no consumer reads, are not formed.
//!
//! [`uniform_class_walk`] is its fixed walk ("The fixed walk" in `one_class`, over
//! the stack): U, ω, the stacked metric's V and σ, every root's ȳ, M,
//! M_Δ, the orbital energies' bars and H̄′ held, the stack its own
//! inputs', for [`crate::nevpt2::pc_hvp`]'s uniform product.

use std::ops::{DerefMut, Range};

use contracts::debug_requires;
use fb_ci::srsi;
use fb_core::error_handling::Result;
use fb_core::{eq, le};
use fb_core_gpu::device::{DeviceSliceMut, GpuResources, HostSliceMut};

use super::held::Held;
use super::plan::Plan;
use super::uniform_walk::uniform_walk;
use crate::class::{
    Batch, Class, n1, one_body, shares, sizes, slab_dims, t_dims, t1_dims, tuples, walked, y_dims,
};
use crate::class_solve::adjoint::{back_scratch, contraction_scratch};
use crate::class_solve::{ClassEnergy, matrices, regroup_scratch};
use crate::inputs::{EnergyBars, EnergyInputs};
use crate::integrals::{BlockSource, Counts, LambdaTarget};
use crate::intermediates::transition_derivative_scratch;
use crate::nevpt2::pc::h1e_v_dims;
use crate::nevpt2::sc_adjoint;

/// A class's uniform reverse walk over `roots` states (the module's "The
/// uniform solve backwards") at a batch of `width`, 0 the whole extent:
/// every root's T and t1 and their bars at up to `n d` kept modes, the
/// stacked S, A, B and S₁, U, M and M_Δ, then the largest of one pair's
/// build, the pencil's, the walk's and the bars after it.
pub(super) fn uniform_adjoint_plan(
    class: Class,
    counts: &Counts,
    roots: usize,
    width: usize,
    lwork: usize,
) -> Result<Plan> {
    let n = counts.act;
    let (d, extent) = sizes(class, counts);
    let step = if width == 0 {
        extent
    } else {
        width.min(extent)
    }
    .max(1);
    if class == Class::Sijrs || tuples(class, counts, extent) == 0 {
        return Ok(Plan {
            step,
            device: 0,
            pinned: 0,
        });
    }
    let n1 = n1(class, n);
    let big = roots * d;
    let made: usize = matrices(class).iter().map(|b| b.len(n)).sum();
    let mut build = 0;
    for &b in matrices(class) {
        build = build.max(b.scratch(n)?);
    }
    let pair = made + build.max(3 * d * d + d * n1 + regroup_scratch(class, n)?);
    let solve = 3 * big * big + 3 * big + lwork;
    let held = 2 * roots * (d + n1) * big + 6 * big * big + roots * big * n1;
    let count = tuples(class, counts, step);
    let rows = count * big;
    let sh = shares(class);
    let out = y_dims(class, counts, step, big);
    let td = t_dims(class, n, big);
    let (mut slabs_len, mut contract) = (0, 0);
    for &(block, spec, _, _) in walked(class) {
        let dims = slab_dims(block, counts, step);
        slabs_len += dims.iter().product::<usize>();
        contract = contract
            .max(block.scratch(counts, step))
            .max(contraction_scratch(spec, &dims, &td, &out)?);
    }
    let (h1e_dims, copy) = h1e_v_dims(class, counts, step);
    if let Some(spec) = one_body(class) {
        contract = contract.max(contraction_scratch(
            spec,
            &h1e_dims,
            &t1_dims(class, n, big),
            &out,
        )?);
    }
    // y and ȳ, every root's; a, w and (Δ − E_N) a, every ket's; and
    // Srsi's every ket's λ and the orbital energies, held for its poles on
    // the device, their kernel's scratch in the contractions'.
    let (on_card, kernels) = match class {
        Class::Srsi => (
            roots * big + counts.core + counts.virt,
            srsi::finish_workspace_len((counts.core, counts.virt), step)
                + roots * srsi::FINISH_FIELDS,
        ),
        _ => (0, 0),
    };
    let walk = 2 * (slabs_len + copy)
        + 2 * roots * sh * rows
        + 3 * roots * rows
        + contract.max(kernels)
        + on_card;
    let span = (2 * big * big).max(4 * big * big + big + lwork);
    let back = 2 * made
        + 3 * d * d
        + d * n1
        + build
            .max(back_scratch(class, n)?)
            .max(transition_derivative_scratch(matrices(class), n)?);
    let dots = 2 * d * d + roots * roots;
    let after = 3 * big * big + roots * big * n1 + span.max(back).max(dots);
    Ok(Plan {
        step,
        device: held + pair.max(solve).max(walk).max(after),
        pinned: (big * big).max(2 * roots * sh * rows + 3 * roots * rows),
    })
}

/// Returns the `(device, pinned)` doubles of scratch
/// [`uniform_class_adjoint`] takes over `counts` and `roots` states at
/// `batch`.
///
/// [`Batch::Budget`]'s least is a batch of one, and `lwork` is syevd's
/// work at every order up to `roots · max(n_act³, 2 n_act²)`: the most of
/// the eight classes', each taking the one scratch in turn. A class's is
/// every root's T, t1 and their bars at up to `roots · d` kept modes, the
/// stacked S, A, B (`(roots d)²` each) and S₁, U, M and M_Δ (`(roots d)²`
/// each), then the largest of one pair's intermediates and regrouping, the
/// pencil's (three `(roots d)²`, three vectors and the work), the walk's
/// (its slabs and their bars, every root's `y` and `ȳ`, every ket's
/// multipliers and their contractions) and the bars after it (the bars on
/// A, S and B, `(roots d)²` each, and on S₁, then the larger of the kept
/// span's rotation and a pair's intermediates, their bars and their
/// reverse); pinned, the larger of `(roots d)²` and a batch's host copies.
/// Sijrs's is [`sc_adjoint::adjoint_scratch`]'s.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc::uniform_scratch;
/// use fb_mrpt::nevpt2::pc_adjoint::uniform_adjoint_scratch;
/// use fb_mrpt::class::Batch;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let forward = uniform_scratch(&counts, 2, Batch::Width(0), 64).unwrap();
/// let reverse = uniform_adjoint_scratch(&counts, 2, Batch::Width(0), 64).unwrap();
/// assert!(forward.0 < reverse.0);
/// ```
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub fn uniform_adjoint_scratch(
    counts: &Counts,
    roots: usize,
    batch: Batch,
    lwork: usize,
) -> Result<(usize, usize)> {
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => 1,
    };
    Class::ALL.iter().try_fold((0, 0), |(d, p), &class| {
        let (cd, cp) = if class == Class::Sijrs {
            sc_adjoint::adjoint_scratch(class, counts, batch)?
        } else {
            let p = uniform_adjoint_plan(class, counts, roots, width, lwork)?;
            (p.device, p.pinned)
        };
        Ok((d.max(cd), p.max(cp)))
    })
}

/// Returns the uniform couplings of `class` over the n × n `pairs` and the
/// model-space Hamiltonian `h`, with the raw partial derivatives of `⟨W̄,
/// C⟩` (the module's "The uniform solve backwards").
///
/// `pairs[M n + N]` is bra M, ket N, and `h` is n × n symmetric; the
/// couplings are as [`crate::nevpt2::qd::pc_effective_hamiltonian_uniform`]'s
/// class gives them, and `⟨W̄, C⟩`'s raw partial derivatives added onto
/// each pair's `bars` (the orbital energies' and the `h1e_v`'s onto the
/// first's, as the solve reads them from it), onto Λ (`lambda`,
/// [`LambdaTarget`]) and onto `h_bar`, symmetrized, at `w_bar` (n × n
/// symmetric) on C (the module's "The uniform solve backwards"). Its slabs
/// are walked `batch` of the batch axis at a time, each read back through
/// the host end `host`; `scratch` and `host` hold
/// [`uniform_adjoint_scratch`]'s doubles at syevd's work over every order
/// up to `n d`, which this queries on `gpu`; `info` and `host_info` one
/// `i32` each. Sijrs's is its SC energy's reverse at the weight `tr W̄`.
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under the plan's, or a
/// contraction past the BLAS's 32-bit dispatch, before anything is
/// enqueued; the forward's `Numerical` refusals, naming the class and the
/// state, with the bars then unspecified; an intermediate's, a slab's, a
/// contraction's, a copy's or a gemm's failure.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(
    le!(1, pairs.len()) && eq!(pairs.len().isqrt().pow(2), pairs.len()),
    "pairs are n × n for some n ≥ 1"
)]
#[debug_requires(
    eq!(h.len(), pairs.len()) && eq!(w_bar.len(), pairs.len()),
    "h and W̄ are n × n"
)]
#[debug_requires(
    eq!(bars.len(), pairs.len()) && eq!(h_bar.len(), pairs.len()),
    "a bar set a pair, and h̄ n × n"
)]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[expect(
    clippy::too_many_arguments,
    reason = "the forward's, W̄, and the bars, h̄ and Λ"
)]
#[track_caller]
pub fn uniform_class_adjoint<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[&EnergyInputs<'_>],
    (h, w_bar): (&[f64], &[f64]),
    batch: Batch,
    floor: f64,
    bars: &mut [EnergyBars<'_>],
    h_bar: &mut [f64],
    lambda: impl LambdaTarget,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<Vec<ClassEnergy>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (out, _) = uniform_walk::<Vec<f64>, _, _, _>(
        gpu,
        class,
        counts,
        blocks,
        pairs,
        (h, w_bar),
        (batch, floor),
        (None, None),
        false,
        bars,
        h_bar,
        lambda,
        (host, host_info),
        scratch,
        info,
    )?;
    Ok(out)
}

/// Runs [`uniform_class_adjoint`] of `class` but Sijrs through the walk
/// the fixed walk shares (the module's "The fixed walk", over "The uniform
/// solve backwards").
///
/// With `held` none it is that adjoint at its own solve; with `held`, the
/// fixed walk at the held set: U, ω, S's V and σ, every root's ȳ, M, M_Δ,
/// the orbital energies' bars and H̄′ the held set's, and the stack its
/// own inputs'. It returns C at the multipliers it ran at, and, with
/// `report`, what it ran at and read, else an empty [`Held`]. A uniform
/// held set's U is `n d × m` column-major, ω its `lambda`, V and σ the
/// stacked metric's (empty where the cut drops nothing), `y` and `y_bar`
/// every root's rows, root by root and share by share over the whole
/// extent's tuples, `delta` each tuple's Δ, and `h_frame` H̄′. Its scratch
/// is [`uniform_adjoint_scratch`]'s.
///
/// # Errors
/// [`uniform_class_adjoint`]'s, but a fixed walk's poles, which it does
/// not check; `InvalidConfig` for Sijrs with a held set (SC's, with no
/// solve), or a held set of the wrong lengths.
///
/// # Panics
/// [`uniform_class_adjoint`]'s.
#[debug_requires(
    le!(1, pairs.len()) && eq!(pairs.len().isqrt().pow(2), pairs.len()),
    "pairs are n × n for some n ≥ 1"
)]
#[debug_requires(
    eq!(h.len(), pairs.len()) && eq!(w_bar.len(), pairs.len()),
    "h and W̄ are n × n"
)]
#[debug_requires(
    eq!(bars.len(), pairs.len()) && eq!(h_bar.len(), pairs.len()),
    "a bar set a pair, and h̄ n × n"
)]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[expect(
    clippy::too_many_arguments,
    reason = "uniform_class_adjoint's, and the held set and the report"
)]
#[track_caller]
pub fn uniform_class_walk<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[&EnergyInputs<'_>],
    (h, w_bar): (&[f64], &[f64]),
    (batch, floor): (Batch, f64),
    (held, report): (Option<&Held>, bool),
    bars: &mut [EnergyBars<'_>],
    h_bar: &mut [f64],
    lambda: impl LambdaTarget,
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(Vec<ClassEnergy>, Held)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    uniform_walk(
        gpu,
        class,
        counts,
        blocks,
        pairs,
        (h, w_bar),
        (batch, floor),
        (held, None),
        report,
        bars,
        h_bar,
        lambda,
        (host, host_info),
        scratch,
        info,
    )
}

/// A uniform fixed walk's rows a batch at a time, in place of its held
/// set's `ȳ`: given the batch's tuples and what it read, every root's y
/// laid as the batch's (root by root, share by share, `ts.len() · m`
/// each), it writes the batch's ȳ, laid alike.
pub(super) type UniformRows<'r> = &'r mut dyn FnMut(Range<usize>, &[f64], &mut [f64]);
