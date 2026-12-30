//! Walks the uniform solve's stacked pencil backwards, as its own walk or its fixed walk.

mod batch;

use std::ops::DerefMut;

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::widest;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T, part, part_mut,
    split_at_mut, syevd_lwork,
};
use fb_core_gpu::turn_read;
use fb_recipes::einsum::{Block, permute};

use self::batch::{BatchTenants, Batches, Span, Sums, Tally};
use super::held::{Held, HeldField, Report};
use super::matrices::{dyall_back, metric_back};
use super::one_class::none;
use super::span::span_rotation;
use super::terms::up;
use super::uniform::{UniformRows, uniform_adjoint_plan};
use crate::class::{
    Batch, Class, n1, shares, sizes, slab_dims, t_dims, t1_dims, tuples, walked, y_dims,
};
use crate::integrals::{BlockSource, Counts, LambdaTarget};
use crate::intermediates::make_transition_adjoint;
use crate::nevpt2::pc::{
    ClassEnergy, Poles, Solved, Walk, dispatch, frame, h1e_v_dims, make_pair, matrices,
    right_sides, stack,
};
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

/// [`uniform_class_walk`](super::uniform_class_walk)'s body, its held ȳ through `rows` when given,
/// its report where `rep` is on ([`Report`]: a `Vec` each field, or a
/// [`HeldPool`](super::HeldPool)'s slabs).
#[expect(
    clippy::too_many_arguments,
    reason = "uniform_class_walk's, and the rows' hook"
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
    (held, mut rows_of): (Option<&Held<B>>, Option<UniformRows<'_>>),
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
        let m = held.lambda.len();
        let rows = if rows_of.is_some() {
            0
        } else {
            roots * shares(class) * total * m
        };
        let span = if m < big { (big * big, big) } else { (0, 0) };
        let want = [
            ("U", held.u.doubles(), big * m),
            ("V", held.v.doubles(), span.0),
            ("σ", held.sigma.len(), span.1),
            ("ȳ", held.y_bar.host().len(), rows),
            ("M", held.m.doubles(), m * m),
            ("M_Δ", held.m_delta.doubles(), m * m),
            ("the core bar", held.core_bar.len(), counts.core),
            ("the virtual bar", held.virt_bar.len(), counts.virt),
            ("H̄′", held.h_frame.len(), roots * roots),
        ];
        if m == 0 || m > big {
            return Err(Error::config(format!(
                "nevpt2 PC {class:?} uniform fixed walk: {m} kept modes of {big}"
            )));
        }
        if let Some((what, got, len)) = want.iter().find(|(_, got, len)| got != len) {
            return Err(Error::config(format!(
                "nevpt2 PC {class:?} uniform fixed walk: {what} is {got} doubles, not {len}"
            )));
        }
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
    let (mut ts, mut rest) = split_at_mut(scratch, roots * d * big);
    let (mut t1s, mut rest) = split_at_mut(&mut rest, roots * n1 * big);
    let (mut t_bars, mut rest) = split_at_mut(&mut rest, roots * d * big);
    let (mut t1_bars, mut rest) = split_at_mut(&mut rest, roots * n1 * big);
    let (mut s_all, mut rest) = split_at_mut(&mut rest, big * big);
    let (mut a_all, mut rest) = split_at_mut(&mut rest, big * big);
    let (mut b_all, mut rest) = split_at_mut(&mut rest, big * big);
    let (mut s1_all, mut rest) = split_at_mut(&mut rest, roots * big * n1);
    let (mut u, mut rest) = split_at_mut(&mut rest, big * big);
    let (mut mgg, mut rest) = split_at_mut(&mut rest, big * big);
    let (mut mgg_delta, mut region) = split_at_mut(&mut rest, big * big);
    let on = gpu.stream();
    stack(
        gpu,
        class,
        counts,
        pairs,
        (&hc, &v),
        (&mut s_all, &mut a_all, &mut b_all, &mut s1_all),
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
            .onto(gpu, &mut *walk.host, &mut part_mut(&mut u, 0, big * m))?;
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
                (&s_all, &a_all, (0, big)),
                big,
                floor,
                &mut region,
                info,
            )
            .map_err(|e| e.with_context(format!("states 0..{roots}")))?;
        let m = solved.lambda.len();
        on.copy_device(
            &mut part_mut(&mut u, 0, big * m),
            &part(&region, 0, big * m),
        )?;
        solved
    };
    let m = solved.lambda.len();
    let mi = dispatch(class, m)?;
    let u = part(&u, 0, big * m);
    right_sides(
        gpu,
        class,
        (d, roots),
        (u, 0, m),
        (&b_all, &s1_all),
        (&mut ts, &mut t1s),
    )?;
    for x in [&mut t_bars, &mut t1_bars, &mut mgg, &mut mgg_delta] {
        on.zero(x)?;
    }
    if let Some(held) = held {
        held.m
            .onto(gpu, &mut *walk.host, &mut part_mut(&mut mgg, 0, m * m))?;
        let mut to = part_mut(&mut mgg_delta, 0, m * m);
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
    let slabs_len = |nb: usize| -> usize {
        walked(class)
            .iter()
            .map(|w| slab_dims(w.0, counts, nb).iter().product::<usize>())
            .sum()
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
        ts: &ts,
        t1s: &t1s,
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
    };
    let mut sums = Sums {
        t_bars: &mut t_bars,
        t1_bars: &mut t1_bars,
        mgg: &mut mgg,
        mgg_delta: &mut mgg_delta,
    };
    let mut b0 = 0;
    while b0 < extent {
        let b1 = (b0 + step).min(extent);
        let nb = b1 - b0;
        let count = tuples(class, counts, nb);
        let rows = count * m;
        let out = y_dims(class, counts, nb, m);
        let (h1e_dims, copy) = h1e_v_dims(class, counts, nb);
        let dense = Block::whole(&[n, nb]);
        let (y, mut rest) = split_at_mut(&mut walk_region, roots * sh * rows);
        let (y_bar, mut rest) = split_at_mut(&mut rest, roots * sh * rows);
        let (a_rows, mut rest) = split_at_mut(&mut rest, roots * rows);
        let (w_rows, mut rest) = split_at_mut(&mut rest, roots * rows);
        let (ad_rows, mut rest) = split_at_mut(&mut rest, roots * rows);
        let (xs, mut rest) = split_at_mut(&mut rest, slabs_len(nb));
        let (x_bars, mut rest) = split_at_mut(&mut rest, slabs_len(nb));
        let (h1e_copy, mut rest) = split_at_mut(&mut rest, copy);
        let (h1e_bar, work) = split_at_mut(&mut rest, copy);
        let span = Span {
            b0,
            b1,
            nb,
            count,
            rows,
            out,
            h1e_dims,
            copy,
            dense,
        };
        let mut t = BatchTenants {
            y,
            y_bar,
            a_rows,
            w_rows,
            ad_rows,
            xs,
            x_bars,
            h1e_copy,
            h1e_bar,
            work,
        };
        of.forward(&span, &mut t)?;

        // The batch's y on the host, the forward's C′ and poles from it,
        // and the multipliers after it in the host end, each up in turn.
        let all = roots * sh * rows;
        let mut end = fb_mcscf::home(walk.host, "nevpt2 PC's");
        if on_card {
            end = of.srsi_poles(&span, &mut t, end, &mut tally.poles)?;
        }
        end = turn_read!(on.download(end, &part(&t.y, 0, all))?)?;
        of.host_terms(&span, &mut end, &mut tally, rows_of.as_mut());
        let ups = if held.is_some() { 1 } else { 4 };
        for (dst, from) in [
            (&mut t.y_bar, all),
            (&mut t.a_rows, 2 * all),
            (&mut t.w_rows, 2 * all + roots * rows),
            (&mut t.ad_rows, 2 * all + 2 * roots * rows),
        ]
        .into_iter()
        .take(ups)
        {
            end = up(on, dst, end, from)?;
        }
        *walk.host = Some(end);

        of.accumulate_m(&span, &t, &mut sums)?;
        of.one_body_back(&span, &mut t, &mut sums, &mut bars[0])?;
        of.slabs_back(&span, &mut t, &mut sums, &mut lambda)?;
        b0 = b1;
    }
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
    let (mut a_bar, mut rest) = split_at_mut(&mut region, big * big);
    let (mut s_bar, mut rest) = split_at_mut(&mut rest, big * big);
    let (mut b_bar, mut rest) = split_at_mut(&mut rest, big * big);
    let (mut s1_bar, mut region) = split_at_mut(&mut rest, roots * big * n1);
    {
        // U M Uᵀ, symmetrized, into Ā; U M_Δ Uᵀ and the span's Y into B̄,
        // symmetrized into S̄.
        let (mut z, mut rest) = split_at_mut(&mut region, big * m);
        let mut g = part_mut(&mut rest, 0, big * big);
        let mgg = part(&mgg, 0, m * m);
        let mgg_delta = part(&mgg_delta, 0, m * m);
        gpu.gemm(
            OP_N, OP_N, bigi, mi, mi, 1.0, &u, bigi, &mgg, mi, 0.0, &mut z, bigi,
        )?;
        gpu.gemm(
            OP_N, OP_T, bigi, bigi, mi, 1.0, &z, bigi, &u, bigi, 0.0, &mut g, bigi,
        )?;
        fb_recipes::symmetrize(
            gpu,
            big,
            (0.5, fb_recipes::Parity::Symmetric),
            &g,
            &mut a_bar,
        )?;
        gpu.gemm(
            OP_N, OP_N, bigi, mi, mi, 1.0, &u, bigi, &mgg_delta, mi, 0.0, &mut z, bigi,
        )?;
        gpu.gemm(
            OP_N, OP_T, bigi, bigi, mi, 1.0, &z, bigi, &u, bigi, 0.0, &mut b_bar, bigi,
        )?;
    }
    let (mut rep_v, mut rep_sigma) = (R::Buf::default(), Vec::new());
    if solved.dropped > 0 {
        // S = V σ Vᵀ again, the pencil's metric; Ū = Σ_r B_r T̄_r + S₁_r
        // t̄1_r + A U (M + Mᵀ), the last by `span_rotation`.
        let mgg = part(&mgg, 0, m * m);
        {
            let (mut vs, mut rest) = split_at_mut(&mut region, big * big);
            let (mut sigma, mut rest) = split_at_mut(&mut rest, big);
            let (mut x, mut rest) = split_at_mut(&mut rest, big * big);
            let (mut ub, mut rest) = split_at_mut(&mut rest, big * big);
            let (mut ku, mut work) = split_at_mut(&mut rest, big * big);
            let sigma = if let Some(held) = held {
                held.v.onto(gpu, &mut *walk.host, &mut vs)?;
                held.sigma.clone()
            } else {
                fb_recipes::symmetrize(
                    gpu,
                    big,
                    (0.5, fb_recipes::Parity::Symmetric),
                    &s_all,
                    &mut vs,
                )?;
                walk.eigensolve(class, big, &mut vs, &mut sigma, &mut work, info)?;
                walk.eigen(class, "stacked metric", &sigma, info)?
            };
            if report {
                rep_v = walk.read(&vs, |x| rep.hold("V", x))??;
                rep_sigma.clone_from(&sigma);
            }
            let mut ub_m = part_mut(&mut ub, 0, big * m);
            on.zero(&mut ub_m)?;
            for r in 0..roots {
                let b = part(&b_all, r * d, big * big - r * d);
                let t_bar = part(&t_bars, r * d * m, d * m);
                gpu.gemm(
                    OP_T, OP_T, bigi, mi, di, 1.0, &b, bigi, &t_bar, mi, 1.0, &mut ub_m, bigi,
                )?;
                if n1 > 0 {
                    let n1i = dispatch(class, n1)?;
                    let s1 = part(&s1_all, r * big * n1, big * n1);
                    let t1_bar = part(&t1_bars, r * n1 * m, n1 * m);
                    gpu.gemm(
                        OP_T, OP_T, bigi, mi, n1i, 1.0, &s1, n1i, &t1_bar, mi, 1.0, &mut ub_m, bigi,
                    )?;
                }
            }
            // A U, A symmetrized as the pencil read it.
            gpu.gemm(
                OP_N, OP_N, bigi, mi, bigi, 0.5, &a_all, bigi, &u, bigi, 0.0, &mut ku, bigi,
            )?;
            gpu.gemm(
                OP_T, OP_N, bigi, mi, bigi, 0.5, &a_all, bigi, &u, bigi, 1.0, &mut ku, bigi,
            )?;
            span_rotation(
                &mut walk,
                class,
                (u, mgg),
                (part(&vs, 0, big * big), &sigma),
                (&mut x, &mut ub, &mut ku),
                &mut b_bar,
            )?;
        }
    }
    fb_recipes::symmetrize(
        gpu,
        big,
        (0.5, fb_recipes::Parity::Symmetric),
        &b_bar,
        &mut s_bar,
    )?;
    // B̄ = U T̄_rᵀ over B's column block r (row-major B's column-major
    // view, rows r d on, is the block's transpose), and S₁'s slab r's
    // U t̄1_rᵀ.
    for r in 0..roots {
        let t_bar = part(&t_bars, r * d * m, d * m);
        let mut to = part_mut(&mut b_bar, r * d, big * big - r * d);
        gpu.gemm(
            OP_T, OP_T, di, bigi, mi, 1.0, &t_bar, mi, &u, bigi, 0.0, &mut to, bigi,
        )?;
        if n1 > 0 {
            let n1i = dispatch(class, n1)?;
            let t1_bar = part(&t1_bars, r * n1 * m, n1 * m);
            let mut to = part_mut(&mut s1_bar, r * big * n1, big * n1);
            gpu.gemm(
                OP_T, OP_T, n1i, bigi, mi, 1.0, &t1_bar, mi, &u, bigi, 0.0, &mut to, n1i,
            )?;
        }
    }
    let (a_bar, s_bar, b_bar, s1_bar) = (
        part(&a_bar, 0, big * big),
        part(&s_bar, 0, big * big),
        part(&b_bar, 0, big * big),
        part(&s1_bar, 0, roots * big * n1),
    );
    let at = |x: usize, y: usize| Block::of(&[big, big], &[x * d, y * d], &[d, d]);
    let whole = Block::whole(&[d, d]);

    // h̄′ through A = K + S (h′ ⊗ 1): Σ_a ⟨Ā_(a,c), S_(a,b)⟩ onto (b, c).
    let d2i = dispatch(class, d * d)?;
    let mut h_dots = vec![0.0; roots * roots];
    {
        let (mut x, mut rest) = split_at_mut(&mut region, d * d);
        let (mut y, mut rest) = split_at_mut(&mut rest, d * d);
        let mut dots = part_mut(&mut rest, 0, roots * roots);
        on.zero(&mut dots)?;
        for a in 0..roots {
            for c in 0..roots {
                permute(gpu, 1.0, (&a_bar, &at(a, c)), 0.0, (&mut x, &whole))?;
                for b in 0..roots {
                    permute(gpu, 1.0, (&s_all, &at(a, b)), 0.0, (&mut y, &whole))?;
                    let mut to = part_mut(&mut dots, b * roots + c, 1);
                    gpu.gemm(
                        OP_T, OP_N, 1, 1, d2i, 1.0, &x, d2i, &y, d2i, 1.0, &mut to, 1,
                    )?;
                }
            }
        }
        walk.read(&dots, |x| h_dots.copy_from_slice(x))?;
    }
    // h̄′ through the frame, V (−Σ a ⊗ w) Vᵀ, and h̄ symmetrized, less its
    // trace's share on the diagonal: h′ is h less its mean diagonal.
    let mut h_prime = h_dots;
    for i in 0..roots {
        for j in 0..roots {
            let mut sum = 0.0;
            for x in 0..roots {
                for y in 0..roots {
                    sum += vv(i, x) * h_frame[x * roots + y] * vv(j, y);
                }
            }
            h_prime[i * roots + j] += sum;
        }
    }
    let trace = (0..roots).map(|k| h_prime[k * (roots + 1)]).sum::<f64>() / roots as f64;
    for i in 0..roots {
        for j in 0..roots {
            let sym = 0.5 * (h_prime[i * roots + j] + h_prime[j * roots + i]);
            h_bar[i * roots + j] += sym - if i == j { trace } else { 0.0 };
        }
    }

    // Each pair's K̄ = Ā_(a,b), S̄ = S̄_(a,b) + Σ_c h′_bc Ā_(a,c) + V_bc
    // B̄_(a,c) and S̄₁ = Σ_c V_bc S̄₁_(c; a), back through its regrouping
    // and its intermediates onto its bars.
    let built = matrices(class);
    let lens: Vec<usize> = built.iter().map(|b| b.len(n)).collect();
    let made_len: usize = lens.iter().sum();
    for a in 0..roots {
        for b in 0..roots {
            let pair = pairs[a * roots + b];
            let overlap = if a == b { 1.0 } else { 0.0 };
            let (mut made, mut rest) = split_at_mut(&mut region, made_len);
            let (mut made_bar, mut rest) = split_at_mut(&mut rest, made_len);
            let (mut sb, mut rest) = split_at_mut(&mut rest, d * d);
            let (mut kb, mut rest) = split_at_mut(&mut rest, d * d);
            let (mut s1b, mut rest) = split_at_mut(&mut rest, d * n1);
            let (mut z, mut work) = split_at_mut(&mut rest, d * d);
            make_pair(gpu, n, class, (pair, overlap), &mut made, &mut work)?;
            let made = part(&made, 0, made_len);
            on.zero(&mut made_bar)?;
            permute(gpu, 1.0, (&a_bar, &at(a, b)), 0.0, (&mut kb, &whole))?;
            permute(gpu, 1.0, (&s_bar, &at(a, b)), 0.0, (&mut sb, &whole))?;
            if n1 > 0 {
                on.zero(&mut s1b)?;
            }
            for c in 0..roots {
                let (hbc, vbc) = (hc[b * roots + c], vv(b, c));
                if hbc != 0.0 {
                    permute(gpu, hbc, (&a_bar, &at(a, c)), 1.0, (&mut sb, &whole))?;
                }
                if vbc != 0.0 {
                    permute(gpu, vbc, (&b_bar, &at(a, c)), 1.0, (&mut sb, &whole))?;
                    if n1 > 0 {
                        let from = Block::of(&[roots, big, n1], &[c, a * d, 0], &[1, d, n1]);
                        let to = Block::whole(&[1, d, n1]);
                        permute(gpu, vbc, (&s1_bar, &from), 1.0, (&mut s1b, &to))?;
                    }
                }
            }
            let mut made_bar = part_mut(&mut made_bar, 0, made_len);
            dyall_back(
                gpu,
                class,
                n,
                part(&kb, 0, d * d),
                (built, &lens),
                &mut made_bar,
            )?;
            let of_pair = &mut bars[a * roots + b];
            metric_back(
                gpu,
                class,
                n,
                pair,
                (part(&sb, 0, d * d), part(&s1b, 0, d * n1)),
                (built, made, &lens),
                &mut made_bar,
                of_pair,
                (&mut z, &mut work),
            )?;
            make_transition_adjoint(gpu, n, pair, built, made, &mut made_bar, of_pair, &mut work)?;
        }
    }

    // C = V C′ Vᵀ, C′ the eigenframe's.
    let mut out = none_all();
    for i in 0..roots {
        for j in 0..roots {
            let mut sum = 0.0;
            for x in 0..roots {
                for y in 0..roots {
                    sum += vv(i, x) * c[x * roots + y] * vv(j, y);
                }
            }
            out[i * roots + j] = ClassEnergy {
                energy: sum,
                dropped: solved.dropped,
                cut: solved.cut,
                kept: solved.kept,
                ..none()
            };
        }
    }
    let report = if report {
        Held {
            u: walk.read(&u, |x| rep.hold("U", x))??,
            lambda: solved.lambda,
            v: rep_v,
            sigma: rep_sigma,
            y: rep_y,
            delta: rep_delta,
            y_bar: rep_y_bar,
            m: walk.read(&part(&mgg, 0, m * m), |x| rep.hold("M", x))??,
            m_delta: walk.read(&part(&mgg_delta, 0, m * m), |x| rep.hold("M_Δ", x))??,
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
