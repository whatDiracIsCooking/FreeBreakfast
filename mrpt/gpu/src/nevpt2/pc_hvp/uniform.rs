//! Runs the uniform perturber space's product over its one stacked pencil.
//!
//! # The uniform product
//!
//! [`uniform_class_hvp`] is the same product over the uniform space's one
//! stacked pencil ([`super::super::pc_adjoint`], "The uniform solve backwards"),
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
//! walk ([`uniform_class_walk`](super::super::pc_adjoint::uniform_class_walk))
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

use std::ops::{Deref, DerefMut};

use contracts::debug_requires;
use fb_core::error_handling::Status;
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, Part, PartMut, part,
    part_mut, split_at_mut,
};

use super::super::pc::dispatch;
use super::super::pc_adjoint::{Held, HeldPool};
use super::super::sc::EnergyInputs;
use super::super::sc_adjoint::EnergyBars;
use super::algebra::put;
use super::energy::Rotation;
use super::frame_turn::FrameTurn;
#[cfg(doc)]
use super::uniform_slabs::uniform_hvp_scratch;
mod given;
mod lends;
mod tangent;
mod walks;
use lends::Lends;

use crate::class::{Batch, Class};
use crate::integrals::{Counts, MoBlocks};

/// Builds the tangent along `direction` at the weights `w_bar` of every
/// bar [`uniform_class_walk`](super::super::pc_adjoint::uniform_class_walk) gives
/// (the module's "The uniform product").
///
/// `direction` is the blocks', every pair's and ḣ, each pair's in `pairs`'
/// order; the walk is at `floor` over the n × n `pairs`, h and W̄. The
/// tangent is added onto `bars`, Λ's onto `lambda` and h̄'s onto `h_bar`.
/// `base` is that walk's own walk at these inputs and `floor`, its report
/// on. A pair's shared fields (the integrals, the `h1e_v` and the orbital
/// energies) are its entry's own, each moved along its own direction, so a
/// caller gives every pair the same shared tangent. The kept span's
/// rotation is taken as `rotation` says. `scratch` and `host` hold
/// [`uniform_hvp_scratch`]'s doubles, `info` and `host_info` one `i32`
/// each, and `pool` the rows and held sets it lends (the module's "What it
/// holds"), every one back in it by the return.
///
/// # Errors
/// `Unsupported` for Sijrs (SC's, [`super::super::sc_hvp`]'s); `InvalidConfig`,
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
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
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
    let given = Given {
        gpu,
        class,
        counts,
        blocks,
        pairs,
        h,
        w_bar,
        dot_blocks,
        dot_pairs,
        h_dot,
        batch,
        floor,
        rotation,
        base,
        pool,
        what: format!("nevpt2 PC {class:?} uniform Hessian-vector product"),
    };
    let host_len = host.as_ref().map_or(0, HostSlice::len);
    let Some((n, turn)) = given.extents(host_len, scratch.len())? else {
        return Ok(());
    };
    let (big, m) = (n.big, n.m);
    let (held, mut rest) = split_at_mut(scratch, n.shifted_len);
    let (mut alg, mut work) = split_at_mut(&mut rest, n.alg_len);
    let (s, s_m) = given.steps(host, &mut work)?;

    let (bigi, mi) = (dispatch(class, big)?, dispatch(class, m)?);
    let big2 = big * big;
    let (mut one, mut rest) = split_at_mut(&mut alg, 1);
    let (mut ub, mut rest) = split_at_mut(&mut rest, big2);
    let (mut s_dot, mut rest) = split_at_mut(&mut rest, big2);
    let (mut a_dot, mut rest) = split_at_mut(&mut rest, big2);
    let (sym, mut rest) = split_at_mut(&mut rest, big2);
    let (s_prime, mut rest) = split_at_mut(&mut rest, big2);
    let (k_prime, mut rest) = split_at_mut(&mut rest, big2);
    let (m_dot, mut rest) = split_at_mut(&mut rest, big2);
    let (m_delta_dot, mut rest) = split_at_mut(&mut rest, big2);
    let (vb, mut rest) = split_at_mut(&mut rest, big2);
    let (e_turn, mut rest) = split_at_mut(&mut rest, big2);
    let (theta, mut rest) = split_at_mut(&mut rest, big2);
    let (theta_u, mut rest) = split_at_mut(&mut rest, big2);
    let (u_dot, mut rest) = split_at_mut(&mut rest, big2);
    let (avu, mut rest) = split_at_mut(&mut rest, big2);
    let (vu_bar, mut rest) = split_at_mut(&mut rest, big2);
    let (t1, t2) = split_at_mut(&mut rest, big2);
    put(gpu, host, &mut one, &[1.0])?;
    put(gpu, host, &mut part_mut(&mut ub, 0, big * m), &base.u)?;
    let (one, ub) = (part(&one, 0, 1), part(&ub, 0, big * m));
    let on = gpu.stream();
    on.zero(&mut s_dot)?;
    on.zero(&mut a_dot)?;

    let line = Line {
        g: &given,
        n,
        turn: &turn,
        lends: given.lends(&n),
        one,
        ub,
        bigi,
        mi,
    };
    let mut cv = Carved {
        held,
        s_dot,
        a_dot,
        sym,
        s_prime,
        k_prime,
        m_dot,
        m_delta_dot,
        vb,
        e_turn,
        theta,
        theta_u,
        u_dot,
        avu,
        vu_bar,
        t1,
        t2,
        work,
    };
    let mut io = Ends {
        bars,
        h_bar,
        lambda,
        frozen,
        host,
        host_info,
        info,
    };
    line.walks(s, s_m, &mut cv, &mut io)
}

/// The pairs, their weights, the direction and the base walk, as
/// [`uniform_class_hvp`] takes them, and the name its refusals open with.
struct Given<'a, X, Y, B> {
    gpu: &'a GpuResources,
    class: Class,
    counts: &'a Counts,
    blocks: &'a MoBlocks<X>,
    pairs: &'a [&'a EnergyInputs<'a>],
    h: &'a [f64],
    w_bar: &'a [f64],
    dot_blocks: &'a MoBlocks<Y>,
    dot_pairs: &'a [&'a EnergyInputs<'a>],
    h_dot: &'a [f64],
    batch: Batch,
    floor: f64,
    rotation: Rotation,
    base: &'a Held<B>,
    pool: &'a HeldPool,
    what: String,
}

/// The product along its line: what it was given, its sizes, h′'s frame
/// along ḣ, what its pool lends, the one and the base's U on the device,
/// and the stack's and the kept modes' BLAS extents.
struct Line<'a, 's, X, Y, B> {
    g: &'a Given<'a, X, Y, B>,
    n: Extents,
    turn: &'a FrameTurn,
    lends: Lends<'a, B>,
    one: Part<'s, f64>,
    ub: Part<'s, f64>,
    bigi: i32,
    mi: i32,
}

/// The scratch's tenants the walks write: the shifted inputs, the
/// algebra's slots after the one and U (the module's "The uniform
/// product"), and the walks' own scratch.
struct Carved<'s> {
    held: PartMut<'s, f64>,
    s_dot: PartMut<'s, f64>,
    a_dot: PartMut<'s, f64>,
    sym: PartMut<'s, f64>,
    s_prime: PartMut<'s, f64>,
    k_prime: PartMut<'s, f64>,
    m_dot: PartMut<'s, f64>,
    m_delta_dot: PartMut<'s, f64>,
    vb: PartMut<'s, f64>,
    e_turn: PartMut<'s, f64>,
    theta: PartMut<'s, f64>,
    theta_u: PartMut<'s, f64>,
    u_dot: PartMut<'s, f64>,
    avu: PartMut<'s, f64>,
    vu_bar: PartMut<'s, f64>,
    t1: PartMut<'s, f64>,
    t2: PartMut<'s, f64>,
    work: PartMut<'s, f64>,
}

/// What every fixed walk adds onto and reads through: the bars, h̄, Λ at
/// its frozen count, the host ends and the solver's status.
struct Ends<'r, 'e, L, H, I, N> {
    bars: &'r mut [EnergyBars<'e>],
    h_bar: &'r mut [f64],
    lambda: &'r mut L,
    frozen: usize,
    host: &'r mut Option<H>,
    host_info: &'r mut Option<I>,
    info: &'r mut N,
}

/// The stack's sizes at the base walk's kept span and the lengths of the
/// scratch's tenants.
#[derive(Clone, Copy)]
struct Extents {
    /// The roots, the stack's dimension, the tuples, the class's shares,
    /// the kept modes and every root's rows.
    roots: usize,
    big: usize,
    total: usize,
    sh: usize,
    m: usize,
    rows_len: usize,
    /// The shifted inputs' lengths, the first pair's whole and another's
    /// entry.
    lens: [usize; 15],
    entry_lens: [usize; 15],
    ket_len: usize,
    entry_len: usize,
    shifted_len: usize,
    /// The algebra's slots and the host end.
    alg_len: usize,
    host_len: usize,
}
