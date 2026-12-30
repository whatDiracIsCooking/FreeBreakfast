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
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T, PartMut, part,
    part_mut, split_at_mut,
};

use super::super::pc::{Poles, dispatch, frame, relative_cut, stack};
use super::super::pc_adjoint::{Held, HeldPool, Pooled, uniform_walk};
use super::super::sc::EnergyInputs;
use super::super::sc_adjoint::EnergyBars;
use super::super::sc_hvp::{
    LINE, STEP_DIVISOR, line_step, metric_step, moved, shift, shifted_lens,
};
use super::algebra::{add, norm, put, with_read};
use super::energy::{ENTRY, Rotation, laid};
use super::frame_turn::FrameTurn;
use super::multipliers::{Pair, each_tuple, pair_closed};
use super::span::{FAR, span_bar_dot, span_turn};
#[cfg(doc)]
use super::uniform_slabs::uniform_hvp_scratch;
use super::uniform_slabs::{lend, lent, shifted_pairs_len, uniform_algebra_len};
use crate::class::{Batch, Class, n1, shares, sizes, tuples};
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
    let host_len = host.as_ref().map_or(0, HostSlice::len);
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
