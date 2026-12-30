//! Walks the uniform solve's stacked pencil backwards, as its own walk or its fixed walk.

mod bars;
mod batch;
mod checks;
mod frame;

use std::ops::DerefMut;

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::widest;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, PartMut, part, part_mut,
    split_at_mut, syevd_lwork,
};

use self::bars::{After, StackBars};
use self::batch::{Batches, Hooks, Sums, Tally};
use self::checks::check_held;
use self::frame::{energies_from_frame, h_from_frame};
use super::held::{Held, HeldField, Report};
use super::one_class::none;
use super::uniform::{UniformRows, uniform_adjoint_plan};
use crate::class::{Batch, Class, n1, shares, sizes, t_dims, t1_dims, tuples};
use crate::integrals::{BlockSource, Counts, LambdaTarget};
use crate::nevpt2::pc::{ClassEnergy, Poles, Solved, Walk, dispatch, frame, right_sides, stack};
use crate::nevpt2::sc::EnergyInputs;
use crate::nevpt2::sc_adjoint::{self, EnergyBars, Seed};

/// The walk's extents: the class's `d` and `n1`, `roots` states stacked
/// to `big`, the extent's `total` tuples, the orbital counts, `m` kept
/// modes (`mi` its BLAS extent), `sh` shares of a root's rows and
/// `t_len`, a block of T's length.
#[derive(Clone, Copy)]
struct Sizes {
    class: Class,
    roots: usize,
    d: usize,
    total: usize,
    n: usize,
    nc: usize,
    nv: usize,
    n1: usize,
    big: usize,
    m: usize,
    mi: i32,
    sh: usize,
    t_len: usize,
}

/// The top carve's tenants of the scratch, in its order: every root's T
/// and t1, their bars, the stacked S, A, B and S₁, U, M and M_Δ.
struct Stack<'s> {
    ts: PartMut<'s, f64>,
    t1s: PartMut<'s, f64>,
    t_bars: PartMut<'s, f64>,
    t1_bars: PartMut<'s, f64>,
    s_all: PartMut<'s, f64>,
    a_all: PartMut<'s, f64>,
    b_all: PartMut<'s, f64>,
    s1_all: PartMut<'s, f64>,
    u: PartMut<'s, f64>,
    mgg: PartMut<'s, f64>,
    mgg_delta: PartMut<'s, f64>,
}

/// [`uniform_class_walk`](super::uniform_class_walk)'s body, its held ȳ through `rows` when given,
/// its report where `rep` is on ([`Report`]: a `Vec` each field, or a
/// [`HeldPool`](super::HeldPool)'s slabs).
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the stack, the pencil, the walk backwards and the bars after it, in order"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "C, the frame's matrices, a batch's multipliers, h̄ and the report on the host, n² or a batch's rows"
)]
#[track_caller]
pub(in crate::nevpt2) fn uniform_walk<B, R, H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[&EnergyInputs<'_>],
    (h, w_bar): (&[f64], &[f64]),
    (batch, floor): (Batch, f64),
    (held, rows_of): (Option<&Held<B>>, Option<UniformRows<'_>>),
    rep: R,
    bars: &mut [EnergyBars<'_>],
    h_bar: &mut [f64],
    mut lambda: impl LambdaTarget,
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(Vec<ClassEnergy>, Held<R::Buf>)>
where
    B: HeldField,
    R: Report,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let report = rep.on();
    let roots = pairs.len().isqrt();
    let first = pairs[0];
    let none_all = || (0..roots * roots).map(|_| none()).collect::<Vec<_>>();
    if class == Class::Sijrs {
        if held.is_some() {
            return Err(Error::config(
                "nevpt2 PC Sijrs uniform fixed walk: Sijrs has no solve to hold",
            ));
        }
        let weight = (0..roots).map(|k| w_bar[k * (roots + 1)]).sum();
        let seed = Seed::Own { weight, a: &[] };
        let of_sc = sc_adjoint::reverse(
            gpu,
            class,
            counts,
            blocks,
            first,
            batch,
            seed,
            &mut bars[0],
            lambda,
            host,
            scratch,
        )?;
        let mut out = none_all();
        for k in 0..roots {
            out[k * (roots + 1)].energy = of_sc.energy;
        }
        return Ok((out, Held::empty()));
    }
    let (d, extent) = sizes(class, counts);
    let total = tuples(class, counts, extent);
    if total == 0 {
        return Ok((none_all(), Held::empty()));
    }
    let (n, nc, nv) = (counts.act, counts.core, counts.virt);
    let n1 = n1(class, n);
    let big = roots * d;
    if let Some(held) = held {
        check_held(class, counts, roots, big, total, held, rows_of.is_some())?;
    }
    let lwork = syevd_lwork(1..=big, |k| gpu.syevd_lwork(k))?;
    let host_len = host.as_ref().map_or(0, HostSlice::len);
    let plan_at = |w: usize| uniform_adjoint_plan(class, counts, roots, w, lwork);
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => {
            let widths: Vec<usize> = (1..=extent.max(1)).collect();
            let bytes = |x: usize| x.saturating_mul(size_of::<f64>());
            let room = (bytes(scratch.len()) as u64, bytes(host_len) as u64);
            widest(&widths, room, |w| {
                plan_at(w).map_or((usize::MAX, usize::MAX), |p| {
                    (bytes(p.device), bytes(p.pinned))
                })
            })
            .unwrap_or(1)
        }
    };
    let plan = plan_at(width)?;
    if scratch.len() < plan.device || host_len < plan.pinned {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} uniform reverse: its scratch is {} doubles and its host end {}, \
             under the {} and {} it takes",
            scratch.len(),
            host_len,
            plan.device,
            plan.pinned
        )));
    }
    let step = plan.step;
    let (bigi, di) = (dispatch(class, big)?, dispatch(class, d)?);
    let (hc, e, v) = frame(h, roots);
    // V_MN, column-major: column N the eigenvector of e_N.
    let vv = |m: usize, k: usize| v[k * roots + m];
    // C̄′ = Vᵀ W̄ V, the multipliers on the eigenframe's C′.
    let mut cb = vec![0.0; roots * roots];
    for p in 0..roots {
        for q in 0..roots {
            let mut sum = 0.0;
            for i in 0..roots {
                for j in 0..roots {
                    sum += vv(i, p) * w_bar[i * roots + j] * vv(j, q);
                }
            }
            cb[p * roots + q] = sum;
        }
    }
    let (ts, mut rest) = split_at_mut(scratch, roots * d * big);
    let (t1s, mut rest) = split_at_mut(&mut rest, roots * n1 * big);
    let (t_bars, mut rest) = split_at_mut(&mut rest, roots * d * big);
    let (t1_bars, mut rest) = split_at_mut(&mut rest, roots * n1 * big);
    let (s_all, mut rest) = split_at_mut(&mut rest, big * big);
    let (a_all, mut rest) = split_at_mut(&mut rest, big * big);
    let (b_all, mut rest) = split_at_mut(&mut rest, big * big);
    let (s1_all, mut rest) = split_at_mut(&mut rest, roots * big * n1);
    let (u, mut rest) = split_at_mut(&mut rest, big * big);
    let (mgg, mut rest) = split_at_mut(&mut rest, big * big);
    let (mgg_delta, mut region) = split_at_mut(&mut rest, big * big);
    let mut st = Stack {
        ts,
        t1s,
        t_bars,
        t1_bars,
        s_all,
        a_all,
        b_all,
        s1_all,
        u,
        mgg,
        mgg_delta,
    };
    let on = gpu.stream();
    stack(
        gpu,
        class,
        counts,
        pairs,
        (&hc, &v),
        (&mut st.s_all, &mut st.a_all, &mut st.b_all, &mut st.s1_all),
        &mut region,
        (&mut *host, &mut *host_info),
    )?;

    // The forward's pencil over every root's span, and every root's T and
    // t1 against it.
    let mut walk = Walk {
        gpu,
        counts,
        inputs: first,
        host: &mut *host,
        host_info: &mut *host_info,
    };
    let solved = if let Some(held) = held {
        let m = held.lambda.len();
        held.u
            .onto(gpu, &mut *walk.host, &mut part_mut(&mut st.u, 0, big * m))?;
        Solved {
            lambda: held.lambda.clone(),
            dropped: big - m,
            cut: 0.0,
            kept: 0.0,
            u: Vec::new(),
        }
    } else {
        let solved = walk
            .pencil(
                class,
                (&st.s_all, &st.a_all, (0, big)),
                big,
                floor,
                &mut region,
                info,
            )
            .map_err(|e| e.with_context(format!("states 0..{roots}")))?;
        let m = solved.lambda.len();
        on.copy_device(
            &mut part_mut(&mut st.u, 0, big * m),
            &part(&region, 0, big * m),
        )?;
        solved
    };
    let m = solved.lambda.len();
    let mi = dispatch(class, m)?;
    let u = part(&st.u, 0, big * m);
    right_sides(
        gpu,
        class,
        (d, roots),
        (u, 0, m),
        (&st.b_all, &st.s1_all),
        (&mut st.ts, &mut st.t1s),
    )?;
    for x in [
        &mut st.t_bars,
        &mut st.t1_bars,
        &mut st.mgg,
        &mut st.mgg_delta,
    ] {
        on.zero(x)?;
    }
    if let Some(held) = held {
        held.m
            .onto(gpu, &mut *walk.host, &mut part_mut(&mut st.mgg, 0, m * m))?;
        let mut to = part_mut(&mut st.mgg_delta, 0, m * m);
        held.m_delta.onto(gpu, &mut *walk.host, &mut to)?;
    }
    let lambdas: Vec<Vec<f64>> = (0..roots)
        .map(|k| solved.lambda.iter().map(|w| w - e[k]).collect())
        .collect();

    // The walk backwards: every root's y, the forward's C′ and poles, then
    // every ket's multipliers onto every root's ȳ, M and M_Δ.
    let sh = shares(class);
    let td = t_dims(class, n, m);
    let t1d = t1_dims(class, n, m);
    let t_len: usize = td.iter().product();
    let dead = Poles::uniform(big);
    let row_len = if report { roots * sh * total * m } else { 0 };
    let mut tally = Tally {
        c: vec![0.0; roots * roots],
        poles: (0..roots).map(|_| Poles::uniform(big)).collect(),
        h_frame: held.map_or_else(|| vec![0.0; roots * roots], |x| x.h_frame.clone()),
        core_bar: held.map_or_else(|| vec![0.0; nc], |x| x.core_bar.clone()),
        virt_bar: held.map_or_else(|| vec![0.0; nv], |x| x.virt_bar.clone()),
        rep_y: rep.lend("y", row_len)?,
        rep_y_bar: rep.lend("ȳ", row_len)?,
        rep_delta: rep.lend("Δ", if report { total } else { 0 })?,
        aw: vec![0.0; roots],
        ww: vec![0.0; roots],
    };
    // Srsi's ket poles on the device (`fb_ci::srsi::finish`): every ket's
    // λ and the orbital energies at the region's tail.
    let on_card = class == Class::Srsi;
    let held_len = if on_card { roots * m + nc + nv } else { 0 };
    let cut = region.len() - held_len;
    let (mut walk_region, mut held_srsi) = split_at_mut(&mut region, cut);
    let (mut lambdas_d, mut rest) =
        split_at_mut(&mut held_srsi, if on_card { roots * m } else { 0 });
    let (mut ec_d, mut ev_d) = split_at_mut(&mut rest, if on_card { nc } else { 0 });
    if on_card {
        walk.put(&mut lambdas_d, lambdas.iter().flatten().copied())?;
        walk.put(&mut ec_d, first.e_core.iter().copied())?;
        walk.put(&mut ev_d, first.e_virt.iter().copied())?;
    }
    let (ec_d, ev_d) = (part(&ec_d, 0, ec_d.len()), part(&ev_d, 0, ev_d.len()));
    let sizes = Sizes {
        class,
        roots,
        d,
        total,
        n,
        nc,
        nv,
        n1,
        big,
        m,
        mi,
        sh,
        t_len,
    };
    let of = Batches {
        gpu,
        counts,
        blocks,
        first,
        sizes,
        td: &td,
        t1d: &t1d,
        ts: &st.ts,
        t1s: &st.t1s,
        lambdas_d: &lambdas_d,
        ec_d,
        ev_d,
        held,
        report,
        cb: &cb,
        lambdas: &lambdas,
        e: &e,
        lambda: &solved.lambda,
        dead: &dead,
        step,
        extent,
    };
    let mut sums = Sums {
        t_bars: &mut st.t_bars,
        t1_bars: &mut st.t1_bars,
        mgg: &mut st.mgg,
        mgg_delta: &mut st.mgg_delta,
    };
    let mut hooks = Hooks {
        rows_of,
        bars: &mut bars[0],
        lambda: &mut lambda,
    };
    of.run(
        &mut walk_region,
        &mut walk,
        &mut tally,
        &mut sums,
        &mut hooks,
    )?;
    let Tally {
        c,
        poles,
        h_frame,
        core_bar,
        virt_bar,
        rep_y,
        rep_y_bar,
        rep_delta,
        ..
    } = tally;
    for (ket, poles) in poles.iter().enumerate().filter(|_| held.is_none()) {
        poles
            .check(class, big)
            .map_err(|e| e.with_context(format!("state {ket}")))?;
    }
    for (to, x) in bars[0].e_core.iter_mut().zip(&core_bar) {
        *to += x;
    }
    for (to, x) in bars[0].e_virt.iter_mut().zip(&virt_bar) {
        *to += x;
    }

    // The bars on the stacked A, S (symmetrized, as the pencil read them)
    // and B, and on S₁.
    let (a_bar, mut rest) = split_at_mut(&mut region, big * big);
    let (s_bar, mut rest) = split_at_mut(&mut rest, big * big);
    let (b_bar, mut rest) = split_at_mut(&mut rest, big * big);
    let (s1_bar, mut region) = split_at_mut(&mut rest, roots * big * n1);
    let mut to = StackBars {
        a_bar,
        s_bar,
        b_bar,
        s1_bar,
    };
    let after = After {
        gpu,
        sizes,
        bigi,
        di,
        dropped: solved.dropped,
        held,
        pairs,
        st: &st,
        u,
    };
    after.m_onto_bars(&mut to, &mut region)?;
    let (rep_v, rep_sigma) = after.span_bars(&mut walk, &rep, &mut to, &mut region, info)?;
    after.t_bars_onto(&mut to)?;
    let of_bars = after.views(&to);
    let mut h_dots = vec![0.0; roots * roots];
    after.h_dots(&mut walk, &of_bars, &mut region, &mut h_dots)?;
    h_from_frame(roots, &v, &h_frame, h_dots, h_bar);
    after.pairs_back(&hc, &v, &of_bars, &mut region, bars)?;

    let out = energies_from_frame(roots, &v, &c, &solved);
    let report = if report {
        Held {
            u: walk.read(&u, |x| rep.hold("U", x))??,
            lambda: solved.lambda,
            v: rep_v,
            sigma: rep_sigma,
            y: rep_y,
            delta: rep_delta,
            y_bar: rep_y_bar,
            m: walk.read(&part(&st.mgg, 0, m * m), |x| rep.hold("M", x))??,
            m_delta: walk.read(&part(&st.mgg_delta, 0, m * m), |x| rep.hold("M_Δ", x))??,
            core_bar,
            virt_bar,
            ys: R::Buf::default(),
            ys_bar: R::Buf::default(),
            h_frame,
        }
    } else {
        Held::empty()
    };
    Ok((out, report))
}
