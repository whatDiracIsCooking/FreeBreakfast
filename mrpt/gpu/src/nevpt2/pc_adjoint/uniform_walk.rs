//! Walks the uniform solve's stacked pencil backwards, as its own walk or its fixed walk.

use std::ops::DerefMut;

use fb_ci::srsi;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::widest;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T, part, part_mut,
    split_at_mut, syevd_lwork,
};
use fb_core_gpu::turn_read;
use fb_recipes::einsum::{Block, permute};

use super::held::{Held, HeldField, Report};
use super::matrices::{dyall_back, metric_back};
use super::one_class::none;
use super::plan::swapped;
use super::span::span_rotation;
use super::terms::{Pair, each_tuple, up};
use super::uniform::{UniformRows, uniform_adjoint_plan};
use crate::class::{
    Batch, Class, n1, one_body, shares, sizes, slab_dims, t_dims, t1_dims, tuples, walked, y_dims,
};
use crate::integrals::{BlockSource, Counts, LambdaTarget, slab, slab_adjoint};
use crate::intermediates::{einsum, make_transition_adjoint};
use crate::nevpt2::pc::{
    ClassEnergy, Poles, Solved, Walk, dispatch, finish_over, frame, h1e_v_dims, make_pair,
    matrices, right_sides, stack,
};
use crate::nevpt2::sc::EnergyInputs;
use crate::nevpt2::sc_adjoint::{self, EnergyBars, Seed};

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
    let energies = (first.e_core, first.e_virt);
    let mut c = vec![0.0; roots * roots];
    let mut poles: Vec<Poles> = (0..roots).map(|_| Poles::uniform(big)).collect();
    let dead = Poles::uniform(big);
    let mut h_frame = held.map_or_else(|| vec![0.0; roots * roots], |x| x.h_frame.clone());
    let mut core_bar = held.map_or_else(|| vec![0.0; nc], |x| x.core_bar.clone());
    let mut virt_bar = held.map_or_else(|| vec![0.0; nv], |x| x.virt_bar.clone());
    let row_len = if report { roots * sh * total * m } else { 0 };
    let (mut rep_y, mut rep_y_bar) = (rep.lend("y", row_len)?, rep.lend("ȳ", row_len)?);
    let mut rep_delta = rep.lend("Δ", if report { total } else { 0 })?;
    let slabs_len = |nb: usize| -> usize {
        walked(class)
            .iter()
            .map(|w| slab_dims(w.0, counts, nb).iter().product::<usize>())
            .sum()
    };
    let block_si = |b0: usize, nb: usize| Block::of(&[n, nc], &[0, b0], &[n, nb]);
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
    let mut b0 = 0;
    while b0 < extent {
        let b1 = (b0 + step).min(extent);
        let nb = b1 - b0;
        let count = tuples(class, counts, nb);
        let rows = count * m;
        let out = y_dims(class, counts, nb, m);
        let (h1e_dims, copy) = h1e_v_dims(class, counts, nb);
        let dense = Block::whole(&[n, nb]);
        let (mut y, mut rest) = split_at_mut(&mut walk_region, roots * sh * rows);
        let (mut y_bar, mut rest) = split_at_mut(&mut rest, roots * sh * rows);
        let (mut a_rows, mut rest) = split_at_mut(&mut rest, roots * rows);
        let (mut w_rows, mut rest) = split_at_mut(&mut rest, roots * rows);
        let (mut ad_rows, mut rest) = split_at_mut(&mut rest, roots * rows);
        let (mut xs, mut rest) = split_at_mut(&mut rest, slabs_len(nb));
        let (mut x_bars, mut rest) = split_at_mut(&mut rest, slabs_len(nb));
        let (mut h1e_copy, mut rest) = split_at_mut(&mut rest, copy);
        let (mut h1e_bar, mut work) = split_at_mut(&mut rest, copy);
        on.zero(&mut y)?;
        let mut at = 0;
        for &(block, spec, share, tb) in walked(class) {
            let dims = slab_dims(block, counts, nb);
            let len = dims.iter().product::<usize>();
            let mut x = part_mut(&mut xs, at, len);
            slab(gpu, counts, blocks, block, b0..b1, &mut x, &mut work)?;
            let x = part(&x, 0, len);
            for r in 0..roots {
                let t = part(&ts, r * d * m + tb * (d / 2) * m, t_len);
                let ops = [(x, &dims[..]), (t, &td[..])];
                let mut yo = part_mut(&mut y, (r * sh + share) * rows, rows);
                einsum(gpu, spec, &ops, None, 1.0, (&mut yo, &out), &mut work)?;
            }
            at += len;
        }
        if class == Class::Si {
            let from = (&first.h1e_v_si, &block_si(b0, nb));
            permute(gpu, 1.0, from, 0.0, (&mut h1e_copy, &dense))?;
        }
        let one = one_body(class).map(|spec| {
            let h1e_v = match class {
                Class::Sr => part(&first.h1e_v_sr, b0 * n, nb * n),
                Class::Si => part(&h1e_copy, 0, copy),
                _ => part(&first.h1e_v_sir, b0 * nc, nb * nc),
            };
            (spec, h1e_v)
        });
        if let Some((spec, h1e_v)) = one {
            for r in 0..roots {
                let t1 = part(&t1s, r * n1 * m, n1 * m);
                let ops = [(h1e_v, &h1e_dims[..]), (t1, &t1d[..])];
                let mut yo = part_mut(&mut y, r * sh * rows, rows);
                einsum(gpu, spec, &ops, None, 1.0, (&mut yo, &out), &mut work)?;
            }
        }

        // The batch's y on the host, the forward's C′ and poles from it,
        // and the multipliers after it in the host end, each up in turn.
        let all = roots * sh * rows;
        let mut end = fb_mcscf::home(walk.host, "nevpt2 PC's");
        if on_card {
            // Every ket's poles: its fields a row each, down at once.
            let (mut partials, mut fields) =
                split_at_mut(&mut work, srsi::finish_workspace_len((nc, nv), nb));
            for (ket, of) in poles.iter().enumerate() {
                let own = part(&y, ket * sh * rows, sh * rows);
                let at = ket * srsi::FINISH_FIELDS;
                srsi::finish(
                    gpu,
                    (nc, nv),
                    (b0, b1),
                    &own,
                    &part(&lambdas_d, ket * m, m),
                    (&ec_d, &ev_d),
                    of.dead(),
                    &mut partials,
                    &mut part_mut(&mut fields, at, srsi::FINISH_FIELDS),
                )?;
            }
            let fields = part(&fields, 0, roots * srsi::FINISH_FIELDS);
            end = turn_read!(on.download(end, &fields)?)?;
            for (f, of) in end.chunks(srsi::FINISH_FIELDS).zip(poles.iter_mut()) {
                of.merge((f[3], f[4]), (f[5], f[6]), f[7]);
            }
        }
        end = turn_read!(on.download(end, &part(&y, 0, all))?)?;
        {
            let (yh, rest) = end.split_at_mut(all);
            for ket in 0..roots {
                let own = &yh[ket * sh * rows..(ket + 1) * sh * rows];
                let mut skip = 0.0;
                if !on_card {
                    finish_over(
                        counts,
                        energies,
                        class,
                        (b0, b1),
                        own,
                        &lambdas[ket],
                        &mut skip,
                        None,
                        None,
                        &mut poles[ket],
                    );
                }
                for bra in 0..roots {
                    let of = &yh[bra * sh * rows..bra * sh * rows + rows];
                    finish_over(
                        counts,
                        energies,
                        class,
                        (b0, b1),
                        own,
                        &lambdas[ket],
                        &mut skip,
                        None,
                        Some((of, &mut c[bra * roots + ket])),
                        &mut Poles::uniform(big),
                    );
                }
            }
            let (yb, rest) = rest.split_at_mut(all);
            let (ah, rest) = rest.split_at_mut(roots * rows);
            let (wh, rest) = rest.split_at_mut(roots * rows);
            let adh = &mut rest[..roots * rows];
            yb.fill(0.0);
            ah.fill(0.0);
            wh.fill(0.0);
            adh.fill(0.0);
            let yh = &*yh;
            let t0 = tuples(class, counts, b0);
            if report {
                each_tuple(
                    counts,
                    energies,
                    class,
                    (b0, b1),
                    &mut |t, _, delta, _, _| {
                        rep_delta[t0 + t] = delta;
                    },
                );
            }
            let (mut aw, mut ww) = (vec![0.0; roots], vec![0.0; roots]);
            let mut tuple = |t: usize, pair: Pair, delta: f64, virt: &[usize], core: &[usize]| {
                let o = t * m;
                let mut on_delta = 0.0;
                for k in 0..m {
                    for ket in 0..roots {
                        let yk = &yh[ket * sh * rows..];
                        let partner = match pair {
                            Pair::Single(_) => None,
                            Pair::Row(p) => Some(&yk[p * m..p * m + m]),
                            Pair::Exchange => Some(&yk[rows + o..rows + o + m]),
                        };
                        let own = &yk[o..o + m];
                        let scale = own
                            .iter()
                            .chain(partner.into_iter().flatten())
                            .fold(0.0_f64, |a, y| a.max(y.abs()));
                        (aw[ket], ww[ket]) = (0.0, 0.0);
                        let den = lambdas[ket][k] + delta;
                        // A round-off numerator's term carries nothing in
                        // C but its first order onto ȳ_N, a_N, whose bra
                        // numerators need not vanish with it; on a pole,
                        // λ + Δ − e_N at round-off of its terms, nothing.
                        let terms = solved.lambda[k].abs() + e[ket].abs() + delta.abs();
                        if !dead.live(own[k], partner.map(|p| p[k]), scale)
                            && !dead.live(den, None, terms)
                        {
                            continue;
                        }
                        let g = own[k] / den;
                        let w = match pair {
                            Pair::Single(c) => c * g,
                            Pair::Row(_) | Pair::Exchange => {
                                2.0 * g - partner.map_or(0.0, |p| p[k]) / den
                            }
                        };
                        let q: f64 = (0..roots)
                            .map(|bra| cb[bra * roots + ket] * yh[bra * sh * rows + o + k])
                            .sum();
                        let a = q / den;
                        (aw[ket], ww[ket]) = (a, w);
                        let at = ket * rows + o + k;
                        (ah[at], wh[at], adh[at]) = (a, w, (delta - e[ket]) * a);
                        for bra in 0..roots {
                            yb[bra * sh * rows + o + k] -= cb[bra * roots + ket] * w;
                        }
                        let own_at = ket * sh * rows + o + k;
                        match pair {
                            Pair::Single(c) => yb[own_at] -= c * a,
                            Pair::Row(p) => {
                                yb[own_at] -= 2.0 * a;
                                yb[ket * sh * rows + p * m + k] += a;
                            }
                            Pair::Exchange => {
                                yb[own_at] -= 2.0 * a;
                                yb[own_at + rows] += a;
                            }
                        }
                        on_delta += a * w;
                    }
                    for x in 0..roots {
                        for y in 0..roots {
                            h_frame[x * roots + y] -= aw[x] * ww[y];
                        }
                    }
                }
                for &i in virt {
                    virt_bar[i] += on_delta;
                }
                for &i in core {
                    core_bar[i] -= on_delta;
                }
            };
            match (held, rows_of.as_mut()) {
                (None, _) => each_tuple(counts, energies, class, (b0, b1), &mut tuple),
                (Some(_), Some(rows_of)) => rows_of(t0..t0 + count, yh, yb),
                (Some(held), None) => {
                    for (r, run) in yb.chunks_mut(rows).enumerate() {
                        let from = (r * total + t0) * m;
                        run.copy_from_slice(&held.y_bar.host()[from..from + rows]);
                    }
                }
            }
            if report {
                for (r, (got, bar)) in yh.chunks(rows).zip(yb.chunks(rows)).enumerate() {
                    let from = (r * total + t0) * m;
                    rep_y[from..from + rows].copy_from_slice(got);
                    rep_y_bar[from..from + rows].copy_from_slice(bar);
                }
            }
        }
        let ups = if held.is_some() { 1 } else { 4 };
        for (dst, from) in [
            (&mut y_bar, all),
            (&mut a_rows, 2 * all),
            (&mut w_rows, 2 * all + roots * rows),
            (&mut ad_rows, 2 * all + 2 * roots * rows),
        ]
        .into_iter()
        .take(ups)
        {
            end = up(on, dst, end, from)?;
        }
        *walk.host = Some(end);

        // M += Σ_N Σ_t a_t w_tᵀ and M_Δ += Σ_N Σ_t (Δ_t − E_N) a_t w_tᵀ,
        // every ket's rows one m × (n count) column-major run.
        if rows > 0 && held.is_none() {
            let ci = dispatch(class, roots * count)?;
            let w = part(&w_rows, 0, roots * rows);
            for (of, to) in [
                (part(&a_rows, 0, roots * rows), &mut mgg),
                (part(&ad_rows, 0, roots * rows), &mut mgg_delta),
            ] {
                gpu.gemm(OP_N, OP_T, mi, mi, ci, 1.0, &of, mi, &w, mi, 1.0, to, mi)?;
            }
        }
        // Every root's einsums backwards: its T̄ and t̄1, the slabs' bars
        // and h1e_v's (Si's on its dense copy, permuted back).
        if let Some((spec, h1e_v)) = one {
            let (rows_of, of_t1) = (swapped(spec, 0)?, swapped(spec, 1)?);
            if class == Class::Si {
                on.zero(&mut h1e_bar)?;
            }
            for r in 0..roots {
                let bar = (part(&y_bar, r * sh * rows, rows), &out[..]);
                let ops = [bar, (h1e_v, &h1e_dims[..])];
                let mut to = part_mut(&mut t1_bars, r * n1 * m, n1 * m);
                einsum(gpu, &of_t1, &ops, None, 1.0, (&mut to, &t1d), &mut work)?;
                let ops = [bar, (part(&t1s, r * n1 * m, n1 * m), &t1d[..])];
                match class {
                    Class::Sr => {
                        let mut to = part_mut(&mut bars[0].h1e_v_sr, b0 * n, nb * n);
                        einsum(
                            gpu,
                            &rows_of,
                            &ops,
                            None,
                            1.0,
                            (&mut to, &h1e_dims),
                            &mut work,
                        )?;
                    }
                    Class::Si => {
                        let to = (&mut h1e_bar, &h1e_dims[..]);
                        einsum(gpu, &rows_of, &ops, None, 1.0, to, &mut work)?;
                    }
                    _ => {
                        let mut to = part_mut(&mut bars[0].h1e_v_sir, b0 * nc, nb * nc);
                        einsum(
                            gpu,
                            &rows_of,
                            &ops,
                            None,
                            1.0,
                            (&mut to, &h1e_dims),
                            &mut work,
                        )?;
                    }
                }
            }
            if class == Class::Si {
                let from = (&h1e_bar, &dense);
                permute(
                    gpu,
                    1.0,
                    from,
                    1.0,
                    (&mut bars[0].h1e_v_si, &block_si(b0, nb)),
                )?;
            }
        }
        on.zero(&mut x_bars)?;
        let mut at = 0;
        for &(block, spec, share, tb) in walked(class) {
            let dims = slab_dims(block, counts, nb);
            let len = dims.iter().product::<usize>();
            let x = (part(&xs, at, len), &dims[..]);
            let mut x_bar = part_mut(&mut x_bars, at, len);
            for r in 0..roots {
                let bar = (part(&y_bar, (r * sh + share) * rows, rows), &out[..]);
                let block_at = r * d * m + tb * (d / 2) * m;
                let mut tb_bar = part_mut(&mut t_bars, block_at, t_len);
                einsum(
                    gpu,
                    &swapped(spec, 1)?,
                    &[bar, x],
                    None,
                    1.0,
                    (&mut tb_bar, &td),
                    &mut work,
                )?;
                let t = (part(&ts, block_at, t_len), &td[..]);
                einsum(
                    gpu,
                    &swapped(spec, 0)?,
                    &[bar, t],
                    None,
                    1.0,
                    (&mut x_bar, &dims),
                    &mut work,
                )?;
            }
            let x_bar = part(&x_bar, 0, len);
            slab_adjoint(
                gpu,
                counts,
                blocks,
                block,
                b0..b1,
                &x_bar,
                &mut lambda,
                &mut work,
            )?;
            at += len;
        }
        b0 = b1;
    }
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
