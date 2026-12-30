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

use std::ops::{Deref, DerefMut, Range};

use contracts::debug_requires;
use fb_core::error_handling::{Error, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T, PartMut, part,
    part_mut, split_at_mut,
};

use super::super::pc::{dispatch, frame, stack};
use super::super::pc_adjoint::{Held, HeldPool, uniform_walk};
use super::super::sc::EnergyInputs;
use super::super::sc_adjoint::EnergyBars;
use super::super::sc_hvp::{LINE, moved, shift};
use super::algebra::{add, norm, put, with_read};
use super::energy::{Rotation, laid};
use super::frame_turn::FrameTurn;
use super::span::{FAR, span_bar_dot, span_turn};
#[cfg(doc)]
use super::uniform_slabs::uniform_hvp_scratch;
use super::uniform_slabs::{Unheld, lend};
mod given;
mod lends;
mod tangent;
use lends::Lends;
use tangent::{Primed, Sums};

use crate::class::{Batch, Class, n1};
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
    reason = "uniform_class_walk's, the direction and the base walk"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the refusals, the rungs, the polarization, the kept span's rotation, the multipliers' tangent and the walks, in order"
)]
#[expect(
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
    let Extents {
        roots,
        big,
        total,
        sh,
        m,
        rows_len,
        lens,
        entry_lens,
        ket_len,
        entry_len,
        shifted_len,
        alg_len,
        ..
    } = n;
    let what = &given.what;
    let alongs: Vec<[((&MoBlocks<_>, &EnergyInputs<'_>), f64); 1]> = dot_pairs
        .iter()
        .map(|&x| [((dot_blocks, x), 1.0)])
        .collect();
    let (mut held, mut rest) = split_at_mut(scratch, shifted_len);
    let (mut alg, mut work) = split_at_mut(&mut rest, alg_len);
    let (s, s_m) = given.steps(host, &mut work)?;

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
    let lends = Lends {
        pool: given.pool,
        counts,
        base,
        roots,
        big,
        m,
        sh,
        total,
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
            let rung_held = lends.at_base(c)?;
            // The rung's frame V_t is the base's turned by R = Vᵀ V_t: its
            // ȳ is the base's turned into it, and what it read is turned
            // back, so the walk is the one at the base's frame.
            let r_t = turn.to(&h_t);
            let mut rows_of = |ts: Range<usize>, y: &[f64], y_bar: &mut [f64]| {
                lends.rung_rows(&r_t, c, &mut y_dot, ts, y, y_bar);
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
            lends.leak_rows(&theta_host, &mut y_dot, &mut leak, ts, y, y_bar);
        };
        let mut probe = lends.none_held(Unheld {
            u: big2,
            v: 0,
            m: big2,
            lambda: vec![FAR; big],
            sigma: Vec::new(),
        })?;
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
    let line = Line {
        g: &given,
        n,
        turn: &turn,
        mi,
    };
    let Sums {
        mut y_bar_dot,
        core_dot,
        virt_dot,
        mut h_frame_dot,
    } = line.tangent(
        &y_dot,
        Primed {
            s_prime: &s_prime,
            k_prime: &k_prime,
            m_dot: &mut m_dot,
            m_delta_dot: &mut m_delta_dot,
        },
        &mut work,
        host,
    )?;

    // The one fixed walk at the base inputs and the multipliers' tangent,
    // and the frame's turn at fixed multipliers: the walk at V R is the
    // walk at V with ȳ turned by R and H̄′ by R · Rᵀ, so V̇ = V Ω's share
    // is Ω ȳ and `Ω H̄′ + H̄′ Ωᵀ`.
    drop(y_dot);
    turn.turn_rows(-1.0, &base.y_bar, &mut y_bar_dot, sh * total * m);
    turn.turn_frame(&base.h_frame, &mut h_frame_dot);
    let mut tangent = lends.at_base(0.0)?;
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
            let mut at = lends.at_base(c)?;
            for (to, y) in at.u.iter_mut().zip(&*u_dot) {
                *to += sign * step * y;
            }
            let mut rows_of = |ts: Range<usize>, _: &[f64], y_bar: &mut [f64]| {
                lends.scaled_rows(c, ts, y_bar);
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
    let mut inject = lends.none_held(Unheld {
        u: big2,
        v: 0,
        m: big2,
        lambda: vec![FAR; big],
        sigma: Vec::new(),
    })?;
    inject.u.iter_mut().step_by(big + 1).for_each(|x| *x = 1.0);
    with_read(gpu, host, &m_delta_dot, |x| {
        inject.m_delta.copy_from_slice(x);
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
    floor: f64,
    rotation: Rotation,
    base: &'a Held<B>,
    pool: &'a HeldPool,
    what: String,
}

/// The product along its line: what it was given, its sizes, h′'s frame
/// along ḣ and the kept modes' BLAS extent.
struct Line<'a, X, Y, B> {
    g: &'a Given<'a, X, Y, B>,
    n: Extents,
    turn: &'a FrameTurn,
    mi: i32,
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
