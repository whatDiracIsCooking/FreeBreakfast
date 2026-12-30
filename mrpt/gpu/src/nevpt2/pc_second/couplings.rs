//! Runs partially contracted NEVPT2's second line tangent of a ket with
//! its bras, the one body of [`super::class_energy_second`] (its module's
//! "The three terms" and "PC-QD").

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T, Part, PartMut,
    part, part_mut, split_at_mut,
};

use super::super::pc::{dispatch, relative_cut};
use super::super::pc_adjoint::{
    Held, HeldField, Rows, class_matrices, couplings_walk, matrices_len, transition_matrices_len,
};
use super::super::pc_hvp::{
    ENTRY, FAR, Pair, Rotation, add, algebra_len, at_base, each_tuple, norm, put, put_with,
    rows_len, scale, span_bar_dot, with_read,
};
use super::super::pc_lift::kept_refusal;
use super::super::sc::EnergyInputs;
use super::super::sc_adjoint::EnergyBars;
use super::super::sc_hvp::{LINE, line_step, metric_step, moved, shift, shifted_lens};
use super::frame::{Bar, Frame, span_bar_second};
use super::rows::{Multiplied, Rung, fill, w_of, walk_at};
use super::span::{self, Leak};
use crate::class::{Batch, Class, shares, sizes, tuples};
use crate::integrals::{Counts, MoBlocks};

/// Runs [`class_energy_second`] of the ket `inputs` at its weight `W̄_JJ`
/// with its `bras` beside it (the module's "PC-QD").
///
/// Each bra is the pair (J, I)'s transition entry and its `W̄_IJ`, as
/// [`class_couplings_walk`](super::super::pc_adjoint::class_couplings_walk) takes
/// them. It is Ë along `line`, each tangent the blocks', the ket's and
/// each bra's entry's in `bras`' order, of every bar that walk gives at
/// `floor` at the weights held, added onto `bars`, Λ's onto `lambda` and
/// each bra's transition dm1, dm2 and dm3 bars' onto its set of
/// `pair_bars`, laid as that walk lays them. `base` is that walk's own
/// walk at `inputs` and `bras` at `floor`, its report on, and the S, K and
/// S₁ it kept with each bra's S^(J,I) and S₁^(J,I) after them
/// ([`transition_matrices_len`] each), which every walk at the base inputs
/// reads. A bra's shared fields are its entry's own, each moved along its
/// own tangents, so a caller gives every entry the same shared tangents.
/// `scratch` and `host` hold [`couplings_hvp_scratch`]'s doubles at the
/// bras' count, `info` and `host_info` one `i32` each. With no bra and
/// `W̄_JJ` 1 it is [`class_energy_second`]'s arithmetic.
///
/// [`couplings_hvp_scratch`]: super::super::pc_hvp::couplings_hvp_scratch
/// [`class_energy_second`]: super::class_energy_second
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under [`couplings_hvp_scratch`]'s,
/// a tangent's bra count that is not the bras', a `base` without its
/// report or each bra's `y_{I←J}` and `ȳ`, or whose kept count is not the
/// cut's at `floor`, matrices not the ket's and every bra's, and
/// [`Rotation::Out`] beside a bra (the module's "PC-QD"); `Numerical` for a `base` kept below [`KEPT`] of its metric's
/// largest eigenvalue; the fixed walk's errors.
///
/// [`KEPT`]: super::super::pc_lift::KEPT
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
#[expect(
    clippy::too_many_arguments,
    reason = "class_couplings_hvp_at's, the line in the direction's place"
)]
#[expect(
    clippy::type_complexity,
    reason = "the ket and its bras, and the line's two tangents of each"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "the rows the walks carry when the held set has no pool, as pc_hvp's"
)]
#[expect(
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
    let host_len = host.as_ref().map_or(0, HostSlice::len);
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
    let dot: &mut [f64] = if let Some(x) = lent1.as_deref_mut() {
        x
    } else {
        own1 = vec![0.0; need];
        &mut own1
    };
    let ddot: &mut [f64] = if let Some(x) = lent2.as_deref_mut() {
        x
    } else {
        own2 = vec![0.0; need];
        &mut own2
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
                    });
                })?;
            }
            for (o, to) in [&mut x3, &mut x4, &mut x5].into_iter().enumerate() {
                put_with(gpu, host, &mut part_mut(to, 0, len), |x| {
                    fill(class, counts, (t0..t1, m), x, &|t, _, k| ak(o, t * m + k));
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
                    fill(class, counts, (t0..t1, m), x, &|t, _, k| deltas[o](t, k));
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
        &Frame {
            sp: &tn.sp,
            s_ddot: &md2,
            v: vb,
            u: ub,
            e,
            theta,
        },
        &Bar {
            vu_bar: part(&s1p, 0, dm),
            q_ddot: part(&k2p, 0, d2),
        },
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
