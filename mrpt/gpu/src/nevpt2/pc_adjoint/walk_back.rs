//! Walks one class's batches backwards: the body the own walk and the fixed walk share.
//!
//! # The solve backwards
//!
//! A tuple's energy is `−c bᵀ A⁺ b`, `A = K + Δ S`, `b = S x + S₁ h1`,
//! run by [`crate::nevpt2::pc`]'s solve in the eigenbasis U of K over S's kept
//! range: `y = Tᵀ x + t1ᵀ h1` with `T = S U` and `t1 = S₁ᵀ U`,
//! `g = y / (λ + Δ)` and `E = −c Σ_k y_k g_k`. With U held,
//! `dE = ⟨ȳ, dy⟩ + ⟨M, Uᵀ dA U⟩`, so **no eigenvalue or eigenvector
//! derivative appears**: exact where S's kept rank is locally constant and K
//! annihilates S's dropped modes; the kept span's rotation (`span`) is the
//! rest. Each tuple gives the host its multipliers, `ȳ = −2c g`, a weight
//! `w = c g` and `∂E/∂Δ = g·w`; Sijr's and Srsi's `2 direct − exchange`
//! `w = 2g − g′` and, on its own row, `ȳ = −(4g − 2g′)` (Sijr, the partner
//! `g′` a row of the same read) or `ȳ = −(4g − g_x)` and `x̄ = g` on the
//! exchange row (Srsi, `g_x` the SrsiT slab's). `M = Σ_t g_t w_tᵀ` and
//! `M_Δ = Σ_t Δ_t g_t w_tᵀ` accumulate on gpu0 by gemms over each read's
//! rows, `T̄ = Σ_t x_t ȳ_tᵀ` and `t̄1 = Σ_t h1_t ȳ_tᵀ` by each einsum's
//! adjoint, which also gives the slab's bar and so Λ's, and `h1e_v`'s
//! (Si's on the dense copy of its columns the forward reads, permuted back
//! into the strided block). After the walk
//!
//! ```text
//! ∂E/∂K = U M Uᵀ        ∂E/∂S = T̄ Uᵀ + U M_Δ Uᵀ + Y        ∂E/∂S₁ = U t̄1ᵀ
//! ```
//!
//! S's and K's each symmetrized, as the solve symmetrized S and K, and
//! `∂E/∂Δ` onto the orbital energies Δ reads, `+` a virtual's and `−` a
//! core's.
//!
//! **The conditioning floor** is the forward's, an argument: the cut drops
//! S's modes at or below `max(1e-13, 100 ε √d, floor)` of its largest
//! eigenvalue ([`crate::nevpt2::pc`], "The cut"), the one `solve_class` the energy
//! and its reverse both run, so each is the other's at any floor.
//!
//! **Refusals.** The solve is the forward's, and its poles the forward's,
//! checked after the walk: a class the energy refuses is refused here with
//! the energy's error, never summed in as zero, and on an error the bars
//! are unspecified. A fixed walk (`one_class`) meets none: its bars divide by no
//! λ + Δ. Sijrs is SC's ([`crate::nevpt2::sc_adjoint`]'s reverse, its
//! energy alone returned).

use std::ops::DerefMut;

use fb_ci::srsi;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::widest;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T, Part, PartMut,
    part, part_mut, split_at_mut, syevd_lwork,
};
use fb_core_gpu::turn_read;
use fb_recipes::einsum::{Block, permute};

use super::held::{Held, HeldField, Report, Rows, matrices_len, transition_matrices_len};
use super::matrices::{dyall_back, matrix_bars, metric_back, rebuilt};
use super::one_class::{Ket, build, none};
use super::plan::{reverse_plan, swapped};
use super::span::{span_at, span_bar, span_basis, span_len};
use super::terms::{Terms, deltas, up};
use crate::class::{
    Batch, Class, n1, one_body, shares, sizes, slab_dims, t_dims, t1_dims, tuples, walked, y_dims,
};
use crate::integrals::{BlockSource, Counts, LambdaTarget, slab, slab_adjoint};
use crate::intermediates::{Intermediate, einsum};
use crate::nevpt2::pc::{
    ClassEnergy, Poles, Solved, Walk, dispatch, finish, h1e_v_dims, matrices, transition_matrices,
    u_at,
};
use crate::nevpt2::sc_adjoint::{EnergyBars, builds_adjoint, offsets, whole_mut};

/// The walk [`reverse`](super::one_class::reverse) and [`class_energy_walk`](super::class_energy_walk) share: with `held` none,
/// [`reverse`](super::one_class::reverse)'s, at the multipliers its own solve gives; with `held`, the
/// fixed walk (the module's "The fixed walk"), each bra's `ȳ` the held
/// set's. Its
/// matrices go into `keep` (an own walk's, [`matrices_len`] doubles), and
/// with `report` what it ran at and read comes back filled; else the
/// returned [`Held`] is empty.
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy_adjoint's, the ket's bras and their bars, and the held set"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the class's intermediates, its solve, its bras' T, its walk backwards and the bars after it, in order"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "the couplings, the orbital energies' bars and a report's rows"
)]
#[expect(
    clippy::type_complexity,
    reason = "the ket's class energy, each seed's bras' couplings and the held set"
)]
#[track_caller]
pub(super) fn walk_back<B, R, H, I, L>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    ket: &Ket<'_, '_>,
    (batch, floor): (Batch, f64),
    fixed: Option<(&Held<B>, Option<Part<'_, f64>>)>,
    mut batched: Option<&mut dyn Rows<H>>,
    bars: &mut [EnergyBars<'_>],
    (pair_bars, plen): (&mut impl DeviceSliceMut<f64>, usize),
    lambdas: &mut [L],
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    (mut keep, rep): (Option<&mut PartMut<'_, f64>>, R),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(ClassEnergy, Vec<Vec<f64>>, Held<R::Buf>)>
where
    B: HeldField,
    R: Report,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    L: LambdaTarget,
{
    let report = rep.on();
    let inputs = ket.inputs;
    let nbra = ket.bras.len();
    let k = ket.weights.len();
    if k == 0
        || bars.len() != k
        || lambdas.len() != k
        || ket.bras.iter().any(|b| b.weights.len() != k)
        || (k > 1 && (fixed.is_some() || report))
        || (batched.is_some() && fixed.is_none())
    {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} reverse: {k} seeds take as many bar sets, Λ targets and weights \
             a bra, and are given {} and {}; a fixed or reported walk is one seed's, and rows a \
             batch at a time a fixed walk's",
            bars.len(),
            lambdas.len()
        )));
    }
    let (n, nc) = (counts.act, counts.core);
    let (d, extent) = sizes(class, counts);
    if tuples(class, counts, extent) == 0 {
        return Ok((none(), vec![vec![0.0; nbra]; k], Held::empty()));
    }
    if let Some((h, mats)) = &fixed {
        let given = batched.is_some();
        h.fits(
            class,
            counts,
            mats.as_ref().map(DeviceSlice::len),
            (nbra, given),
        )?;
        let rows = tuples(class, counts, extent) * h.lambda.len();
        if nbra > 0 && !given && h.ys_bar.host().len() != nbra * rows {
            return Err(Error::config(format!(
                "nevpt2 PC {class:?} fixed walk: the bras' ȳ is {} doubles, not {nbra} bras' {rows}",
                h.ys_bar.host().len()
            )));
        }
    }
    let lwork = syevd_lwork(1..=d, |k| gpu.syevd_lwork(k))?;
    let host_len = host.as_ref().map_or(0, HostSlice::len);
    // The widest batch whose plan fits the scratch and the host end.
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => {
            let least = reverse_plan(class, counts, 1, lwork, nbra, k)?;
            let widths: Vec<usize> = (1..=extent.max(1)).collect();
            let bytes = |x: usize| x.saturating_mul(size_of::<f64>());
            let room = (bytes(scratch.len()) as u64, bytes(host_len) as u64);
            widest(&widths, room, |w| {
                reverse_plan(class, counts, w, lwork, nbra, k)
                    .map_or((usize::MAX, usize::MAX), |p| {
                        (bytes(p.device), bytes(p.pinned))
                    })
            })
            .ok_or_else(|| {
                Error::config(format!(
                    "nevpt2 PC {class:?} reverse: a batch of one row takes {} doubles of scratch \
                     and {} of its host end, and the budget holds {} and {host_len}",
                    least.device,
                    least.pinned,
                    scratch.len()
                ))
            })?
        }
    };
    let plan = reverse_plan(class, counts, width, lwork, nbra, k)?;
    if scratch.len() < plan.device || host_len < plan.pinned {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} reverse: its scratch is {} doubles and its host end {}, under \
             the {} and {} it takes",
            scratch.len(),
            host_len,
            plan.device,
            plan.pinned
        )));
    }
    let step = plan.step;
    let n1 = n1(class, n);
    let di = dispatch(class, d)?;
    let built = matrices(class);
    let lens: Vec<usize> = built.iter().map(|b| b.len(n)).collect();
    let made_len: usize = lens.iter().sum();
    let tbuilt = transition_matrices(class);
    let tlens: Vec<usize> = tbuilt.iter().map(|b| b.len(n)).collect();
    let tmade_len: usize = tlens.iter().sum();
    let (mut made, mut rest) = split_at_mut(scratch, made_len);
    // Each seed's bars past the one walk's: the intermediates', T̄, t̄1,
    // M and M_Δ, a seed's at `s` times its length.
    let (mut made_bar, mut rest) = split_at_mut(&mut rest, k * made_len);
    let (mut t, mut rest) = split_at_mut(&mut rest, d * d);
    let (mut t1, mut rest) = split_at_mut(&mut rest, d * n1);
    let (mut u, mut rest) = split_at_mut(&mut rest, d * d);
    let (mut t_bars, mut rest) = split_at_mut(&mut rest, k * d * d);
    let (mut t1_bars, mut rest) = split_at_mut(&mut rest, k * d * n1);
    let (mut mggs, mut rest) = split_at_mut(&mut rest, k * d * d);
    let (mut mgg_deltas, mut rest) = split_at_mut(&mut rest, k * d * d);
    // Each bra's intermediates, T and t1, and each seed's bars on them.
    let (mut b_made, mut rest) = split_at_mut(&mut rest, nbra * tmade_len);
    let (mut b_made_bar, mut rest) = split_at_mut(&mut rest, k * nbra * tmade_len);
    let (mut b_t, mut rest) = split_at_mut(&mut rest, nbra * d * d);
    let (mut b_t1, mut rest) = split_at_mut(&mut rest, nbra * d * n1);
    let (mut b_t_bar, mut rest) = split_at_mut(&mut rest, k * nbra * d * d);
    let (mut b_t1_bar, mut region) = split_at_mut(&mut rest, k * nbra * d * n1);

    // The intermediates, each after those it reads, as the forward's.
    build(
        gpu,
        n,
        inputs,
        (built, &lens, false),
        &mut made,
        &mut region,
    )?;
    let made = part(&made, 0, made_len);
    let offs = offsets(&lens);
    let get = |which: Intermediate| -> Part<'_, f64> {
        let j = built.iter().position(|&b| b == which).unwrap_or(0);
        part(&made, offs[j], lens[j])
    };

    // The forward's solve: T and t1, and λ, the cut and U on the host.
    let mut walk = Walk {
        gpu,
        counts,
        inputs,
        host,
        host_info,
    };
    let mut seen = Held::empty();
    let d2 = d * d;
    let solved = match &fixed {
        None => {
            // U stays on the device, read into the report from its
            // tenant below: d·m doubles, past the allocation record at
            // n_act = 8.
            let solved = walk.solve_class(
                class,
                &get,
                d,
                floor,
                (&mut t, &mut t1),
                &mut region,
                false,
                info,
            )?;
            // The solve's S, K and S₁, V and σ, where `solve_class` left
            // them in its region: S and K symmetrized at 0 and d², V at
            // 2d², σ at 7d², S₁ at 7d² + 3d.
            if let Some(keep) = keep.as_deref_mut() {
                let on = gpu.stream();
                let s1_at = 7 * d2 + 3 * d;
                for (to, from, len) in [(0, 0, d2), (d2, d2, d2), (2 * d2, s1_at, d * n1)] {
                    let mut to = part_mut(keep, to, len);
                    on.copy_device(&mut to, &part(&region, from, len))?;
                }
            }
            if report {
                seen.v = walk.read(&part(&region, 2 * d2, d2), |x| rep.hold("V", x))??;
                seen.sigma = walk.read(&part(&region, 7 * d2, d), <[f64]>::to_vec)?;
            }
            solved
        }
        Some((h, _)) => {
            let m = h.lambda.len();
            let dropped = d - m;
            let s_max = h.sigma[d - 1];
            Solved {
                lambda: h.lambda.clone(),
                dropped,
                cut: if dropped > 0 {
                    h.sigma[dropped - 1] / s_max
                } else {
                    0.0
                },
                kept: h.sigma[dropped] / s_max,
                u: Vec::new(),
            }
        }
    };
    let m = solved.lambda.len();
    let mi = dispatch(class, m)?;
    let mut u = part_mut(&mut u, 0, d * m);
    match &fixed {
        Some((h, _)) => h.u.onto(gpu, walk.host, &mut u)?,
        None => gpu
            .stream()
            .copy_device(&mut u, &part(&region, u_at(d), d * m))?,
    }
    let u = part(&u, 0, d * m);
    if report && fixed.is_none() {
        seen.u = walk.read(&u, |x| rep.hold("U", x))??;
    }
    // A fixed walk's T = S U and t1 = S₁ᵀ U over the held matrices, or
    // its own inputs' (the module's "The fixed walk").
    if let Some((_, mats)) = &fixed {
        let (mut s_own, mut rest) = split_at_mut(&mut region, d2);
        let (mut k_own, mut rest) = split_at_mut(&mut rest, d2);
        let (mut s1_own, mut rest) = split_at_mut(&mut rest, d * n1);
        let (mut raw_s, mut rest) = split_at_mut(&mut rest, d2);
        let (mut raw_k, mut work) = split_at_mut(&mut rest, d2);
        let (s, s1) = if let Some(x) = mats {
            (part(x, 0, d2), part(x, 2 * d2, d * n1))
        } else {
            rebuilt(
                &walk,
                class,
                &get,
                (&mut s_own, &mut k_own, &mut s1_own),
                (&mut raw_s, &mut raw_k),
                &mut work,
            )?;
            (part(&s_own, 0, d2), part(&s1_own, 0, d * n1))
        };
        let mut t = part_mut(&mut t, 0, d * m);
        gpu.gemm(OP_T, OP_N, mi, di, di, 1.0, &u, di, &s, di, 0.0, &mut t, mi)?;
        if n1 > 0 {
            let n1i = dispatch(class, n1)?;
            let mut t1 = part_mut(&mut t1, 0, n1 * m);
            gpu.gemm(
                OP_T, OP_T, mi, n1i, di, 1.0, &u, di, &s1, n1i, 0.0, &mut t1, mi,
            )?;
        }
    }
    let rows_all = tuples(class, counts, extent) * m;
    let sh_all = shares(class);
    if report {
        seen.y = rep.lend("y", sh_all * rows_all)?;
        seen.ys = rep.lend("the bras' y", nbra * rows_all)?;
        seen.delta = rep.lend("Δ", tuples(class, counts, extent))?;
        // A fixed walk ran at the held set's ȳ: its report leaves them
        // empty, not a row-long copy.
        if fixed.is_none() {
            seen.y_bar = rep.lend("ȳ", sh_all * rows_all)?;
            seen.ys_bar = rep.lend("the bras' ȳ", nbra * rows_all)?;
        }
    }
    let on = gpu.stream();
    on.zero(&mut made_bar)?;
    on.zero(&mut t_bars)?;
    on.zero(&mut t1_bars)?;
    on.zero(&mut mggs)?;
    on.zero(&mut mgg_deltas)?;

    // Each bra's T = Sᵀ U and t1 = S₁ᵀ U over its transition metrics, as
    // the forward's transition entry (`super::pc`, "A transition entry").
    let toffs = offsets(&tlens);
    on.zero(&mut b_made_bar)?;
    on.zero(&mut b_t_bar)?;
    on.zero(&mut b_t1_bar)?;
    // Each bra's S^(J,I) and S₁^(J,I) after the ket's matrices: read from
    // the held matrices when they hold them (a walk at the base inputs),
    // else built and, into `keep` when it holds them, kept.
    let (own_len, bra_len) = (
        matrices_len(class, counts),
        transition_matrices_len(class, counts),
    );
    let held_bras = match &fixed {
        Some((_, Some(x))) if x.len() == own_len + nbra * bra_len => Some(x),
        _ => None,
    };
    let mut keep_bras = keep.filter(|k| fixed.is_none() && k.len() >= own_len + nbra * bra_len);
    for (b, bra) in ket.bras.iter().enumerate() {
        let mut tmade = part_mut(&mut b_made, b * tmade_len, tmade_len);
        build(
            gpu,
            n,
            bra.inputs,
            (tbuilt, &tlens, true),
            &mut tmade,
            &mut region,
        )?;
        let tmade = part(&tmade, 0, tmade_len);
        let tget = |which: Intermediate| -> Part<'_, f64> {
            let j = tbuilt.iter().position(|&x| x == which).unwrap_or(0);
            part(&tmade, toffs[j], tlens[j])
        };
        let (mut s, mut rest) = split_at_mut(&mut region, d * d);
        let (mut no_k, mut rest) = split_at_mut(&mut rest, 0);
        let (mut tmp, mut rest) = split_at_mut(&mut rest, d * d);
        let (mut s1, mut work) = split_at_mut(&mut rest, d * n1);
        let of_bra = Walk {
            gpu,
            counts,
            inputs: bra.inputs,
            host: &mut *walk.host,
            host_info: &mut *walk.host_info,
        };
        let at = own_len + b * bra_len;
        let (s, s1) = if let Some(x) = held_bras {
            (part(x, at, d * d), part(x, at + d * d, d * n1))
        } else {
            of_bra.regroup(
                class,
                &tget,
                false,
                (&mut s, &mut no_k, &mut s1),
                &mut tmp,
                &mut work,
            )?;
            if let Some(k) = keep_bras.as_deref_mut() {
                let on = gpu.stream();
                on.copy_device(&mut part_mut(k, at, d * d), &part(&s, 0, d * d))?;
                on.copy_device(&mut part_mut(k, at + d * d, d * n1), &part(&s1, 0, d * n1))?;
            }
            (part(&s, 0, d * d), part(&s1, 0, d * n1))
        };
        let mut tb = part_mut(&mut b_t, b * d * d, d * m);
        gpu.gemm(
            OP_T, OP_T, mi, di, di, 1.0, &u, di, &s, di, 0.0, &mut tb, mi,
        )?;
        if n1 > 0 {
            let n1i = dispatch(class, n1)?;
            let mut t1b = part_mut(&mut b_t1, b * d * n1, n1 * m);
            gpu.gemm(
                OP_T, OP_T, mi, n1i, di, 1.0, &u, di, &s1, n1i, 0.0, &mut t1b, mi,
            )?;
        }
    }
    let b_t = part(&b_t, 0, nbra * d * d);
    let b_t1 = part(&b_t1, 0, nbra * d * n1);

    // The walk backwards. Sir's second slab reads T's second block.
    let td = t_dims(class, n, m);
    let t_len: usize = td.iter().product();
    let t = part(&t, 0, d * m);
    let t_block = |b: usize| part(&t, b * (d / 2) * m, t_len);
    let bra_block = |r: usize, b: usize| part(&b_t, r * d * d + b * (d / 2) * m, t_len);
    let t1d = t1_dims(class, n, m);
    let t1p = part(&t1, 0, n1 * m);
    let bra_t1 = |r: usize| part(&b_t1, r * d * n1, n1 * m);
    // Each seed's bras' weights, couplings and orbital energies' bars.
    let weights: Vec<Vec<f64>> = (0..k)
        .map(|s| ket.bras.iter().map(|b| b.weights[s]).collect())
        .collect();
    let mut energy = 0.0;
    let mut couplings = vec![vec![0.0; nbra]; k];
    // An own walk's seed-free sums (the module's "PC-QD"): the bras'
    // couplings, and the orbital energies' bars a term at a time, the
    // ket's own then each bra's, each seed's their sum at its weights.
    let terms = 1 + nbra;
    let mut shared_couplings = vec![0.0; nbra];
    let mut core_terms = vec![0.0; terms * nc];
    let mut virt_terms = vec![0.0; terms * counts.virt];
    let mut poles = Poles::new();
    let (mut core_bars, mut virt_bars) = match &fixed {
        None => (
            vec![vec![0.0; counts.core]; k],
            vec![vec![0.0; counts.virt]; k],
        ),
        Some((h, _)) => (vec![h.core_bar.clone()], vec![h.virt_bar.clone()]),
    };
    let slabs_len = |nb: usize| -> usize {
        walked(class)
            .iter()
            .map(|w| slab_dims(w.0, counts, nb).iter().product::<usize>())
            .sum()
    };
    // Srsi's finish and terms run on the device (`fb_ci::srsi`), so y
    // stays there but for a report or a caller's rows: λ, the orbital
    // energies and the terms' running sums at the region's tail.
    let (nv, on_card) = (counts.virt, class == Class::Srsi);
    let held_len = match on_card {
        true => m + nc + nv + srsi::sums_len((nc, nv), nbra),
        false => 0,
    };
    let cut = region.len() - held_len;
    let (mut walk_region, mut held_srsi) = split_at_mut(&mut region, cut);
    let (mut lambda_d, mut rest) = split_at_mut(&mut held_srsi, if on_card { m } else { 0 });
    let (mut ec_d, mut rest) = split_at_mut(&mut rest, if on_card { nc } else { 0 });
    let (mut ev_d, mut sums) = split_at_mut(&mut rest, if on_card { nv } else { 0 });
    if on_card {
        walk.put(&mut lambda_d, solved.lambda.iter().copied())?;
        walk.put(&mut ec_d, inputs.e_core.iter().copied())?;
        walk.put(&mut ev_d, inputs.e_virt.iter().copied())?;
        on.zero(&mut sums)?;
    }
    let (lambda_d, ec_d, ev_d) = (
        part(&lambda_d, 0, lambda_d.len()),
        part(&ec_d, 0, ec_d.len()),
        part(&ev_d, 0, ev_d.len()),
    );
    let mut b0 = 0;
    while b0 < extent {
        let b1 = (b0 + step).min(extent);
        let nb = b1 - b0;
        let count = tuples(class, counts, nb);
        let rows = count * m;
        let sh = shares(class);
        let ci = dispatch(class, count)?;
        let out = y_dims(class, counts, nb, m);
        let (h1e_dims, copy) = h1e_v_dims(class, counts, nb);
        let (mut y, mut rest) = split_at_mut(&mut walk_region, sh * rows);
        let (mut y_bar, mut rest) = split_at_mut(&mut rest, sh * rows);
        let (mut gs, mut rest) = split_at_mut(&mut rest, rows);
        let (mut gd, mut rest) = split_at_mut(&mut rest, rows);
        let (mut ws, mut rest) = split_at_mut(&mut rest, rows);
        let (mut xs, mut rest) = split_at_mut(&mut rest, slabs_len(nb));
        let (mut x_bars, mut rest) = split_at_mut(&mut rest, slabs_len(nb));
        let (mut h1e_copy, mut rest) = split_at_mut(&mut rest, copy);
        let (mut h1e_bar, mut rest) = split_at_mut(&mut rest, copy);
        let (mut ys, mut rest) = split_at_mut(&mut rest, nbra * rows);
        let (mut ys_bar, mut rest) = split_at_mut(&mut rest, nbra * rows);
        // The seed-free terms of a and of ȳ's own rows, the ket's then
        // each bra's, Δ, and a seed's weights on them.
        let (mut a_terms, mut rest) = split_at_mut(&mut rest, terms * rows);
        let (mut y_terms, mut rest) = split_at_mut(&mut rest, terms * rows);
        let (mut delta, mut rest) = split_at_mut(&mut rest, count);
        let (mut seed_weights, mut work) = split_at_mut(&mut rest, terms);
        on.zero(&mut y)?;
        on.zero(&mut ys)?;
        let mut at = 0;
        for &(block, spec, share, tb) in walked(class) {
            let dims = slab_dims(block, counts, nb);
            let len = dims.iter().product::<usize>();
            let mut x = part_mut(&mut xs, at, len);
            slab(gpu, counts, blocks, block, b0..b1, &mut x, &mut work)?;
            let x = part(&x, 0, len);
            let ops = [(x, &dims[..]), (t_block(tb), &td[..])];
            let mut yo = part_mut(&mut y, share * rows, rows);
            einsum(gpu, spec, &ops, None, 1.0, (&mut yo, &out), &mut work)?;
            // A bra's walk reads no exchange rows.
            if share == 0 {
                for r in 0..nbra {
                    let ops = [(x, &dims[..]), (bra_block(r, tb), &td[..])];
                    let mut yo = part_mut(&mut ys, r * rows, rows);
                    einsum(gpu, spec, &ops, None, 1.0, (&mut yo, &out), &mut work)?;
                }
            }
            at += len;
        }
        // The batch's h1e_v, Si's columns laid dense, and its share of y.
        let block_si = || Block::of(&[n, nc], &[0, b0], &[n, nb]);
        let dense = Block::whole(&[n, nb]);
        if class == Class::Si {
            let from = (&inputs.h1e_v_si, &block_si());
            permute(gpu, 1.0, from, 0.0, (&mut h1e_copy, &dense))?;
        }
        let one = one_body(class).map(|spec| {
            let h1e_v = match class {
                Class::Sr => part(&inputs.h1e_v_sr, b0 * n, nb * n),
                Class::Si => part(&h1e_copy, 0, copy),
                _ => part(&inputs.h1e_v_sir, b0 * nc, nb * nc),
            };
            (spec, h1e_v)
        });
        if let Some((spec, h1e_v)) = one {
            let ops = [(h1e_v, &h1e_dims[..]), (t1p, &t1d[..])];
            let mut yo = part_mut(&mut y, 0, rows);
            einsum(gpu, spec, &ops, None, 1.0, (&mut yo, &out), &mut work)?;
            for r in 0..nbra {
                let ops = [(h1e_v, &h1e_dims[..]), (bra_t1(r), &t1d[..])];
                let mut yo = part_mut(&mut ys, r * rows, rows);
                einsum(gpu, spec, &ops, None, 1.0, (&mut yo, &out), &mut work)?;
            }
        }
        // The batch's host copies in the walk's host end (`reverse_plan`'s
        // pinned): y and each bra's y, read once for every seed, then the
        // multipliers' seed-free terms (a's, ȳ's own rows', w and Δ) and a
        // seed's weights, each uploaded from where it lies. A download
        // lands at the end's head, so the bras' y go down first and step
        // aside for y.
        let read = (sh + nbra) * rows;
        let (y_at, w_at) = (read + terms * rows, read + 2 * terms * rows);
        let (delta_at, weights_at) = (w_at + rows, w_at + rows + count);
        let mut end = fb_mcscf::home(walk.host, "nevpt2 PC's");
        if on_card {
            // The batch's energy and poles: the kernel's fields down.
            let (mut partials, mut fields) =
                split_at_mut(&mut work, srsi::finish_workspace_len((nc, nv), nb));
            let mut fields = part_mut(&mut fields, 0, srsi::FINISH_FIELDS);
            let of_y = part(&y, 0, sh * rows);
            let energies = (&ec_d, &ev_d);
            srsi::finish(
                gpu,
                (nc, nv),
                (b0, b1),
                &of_y,
                &lambda_d,
                energies,
                None,
                &mut partials,
                &mut fields,
            )?;
            end = turn_read!(on.download(end, &part(&fields, 0, srsi::FINISH_FIELDS))?)?;
            let f = &end[..srsi::FINISH_FIELDS];
            energy -= f[0];
            poles.merge((f[3], f[4]), (f[5], f[6]), f[7]);
        }
        if !on_card || report || batched.is_some() {
            if nbra > 0 {
                end = turn_read!(on.download(end, &part(&ys, 0, nbra * rows))?)?;
                end.copy_within(..nbra * rows, sh * rows);
            }
            end = turn_read!(on.download(end, &part(&y, 0, sh * rows))?)?;
            // Δ in its place in the end, read there by the report,
            // `batched` and the multipliers' upload.
            deltas(
                (inputs.e_core, inputs.e_virt),
                class,
                (b0, b1),
                &mut end[delta_at..delta_at + count],
            );
        }
        let (yh, rest) = end.split_at_mut(sh * rows);
        let ysh = &rest[..nbra * rows];
        let delta_h = &rest[delta_at - sh * rows..][..count];
        if !on_card {
            finish(
                counts,
                inputs,
                class,
                (b0, b1),
                yh,
                &solved.lambda,
                &mut energy,
                None,
                &mut poles,
            );
        }
        // The batch's rows in the whole extent's, share by share.
        let first = tuples(class, counts, b0) * m;
        let whole = |s: usize| s * rows_all + first..s * rows_all + first + rows;
        let ts = tuples(class, counts, b0)..tuples(class, counts, b0) + count;
        if report {
            for s in 0..sh {
                seen.y[whole(s)].copy_from_slice(&yh[s * rows..(s + 1) * rows]);
            }
            seen.delta[ts.clone()].copy_from_slice(delta_h);
            for r in 0..nbra {
                seen.ys[whole(r)].copy_from_slice(&ysh[r * rows..(r + 1) * rows]);
            }
        }
        if let Some(to) = batched.as_deref_mut() {
            to.read(ts.clone(), yh, ysh, delta_h);
        }
        if fixed.is_none() && on_card {
            // The terms written where the seeds' gemms read them, their
            // sums onto the walk's running totals.
            let mut dots = part_mut(&mut work, 0, srsi::dots_len(count, nbra));
            let read = (part(&y, 0, sh * rows), part(&ys, 0, nbra * rows));
            srsi::terms(
                gpu,
                (nc, nv),
                (b0, b1),
                nbra,
                (&read.0, &read.1),
                &lambda_d,
                (&ec_d, &ev_d),
                (&mut a_terms, &mut y_terms),
                (&mut ws, &mut delta),
                &mut dots,
                &mut sums,
            )?;
        } else if fixed.is_none() {
            let (yh, rest) = end.split_at_mut(sh * rows);
            let (ysh, rest) = rest.split_at_mut(nbra * rows);
            let (g_h, rest) = rest.split_at_mut(rows);
            let (gb_h, rest) = rest.split_at_mut(nbra * rows);
            let (p_h, rest) = rest.split_at_mut(rows);
            let (q_h, rest) = rest.split_at_mut(nbra * rows);
            let (w_h, _) = rest.split_at_mut(rows);
            // Sijr's bras' terms add onto a partner's rows.
            if class == Class::Sijr {
                q_h.fill(0.0);
            }
            Terms {
                g: g_h,
                gb: gb_h,
                p: p_h,
                q: q_h,
                w: w_h,
                ys: ysh,
                couplings: &mut shared_couplings,
                core_bar: &mut core_terms,
                virt_bar: &mut virt_terms,
            }
            .walk(
                counts,
                (inputs.e_core, inputs.e_virt),
                class,
                (b0, b1),
                yh,
                &solved.lambda,
            );
            for (dst, from) in [
                (&mut a_terms, read),
                (&mut y_terms, y_at),
                (&mut ws, w_at),
                (&mut delta, delta_at),
            ] {
                end = up(on, dst, end, from)?;
            }
        }
        *walk.host = Some(end);
        if let Some(to) = batched.as_deref_mut() {
            let device = (part(&y, 0, sh * rows), part(&ys, 0, nbra * rows));
            to.on_device(gpu, walk.host, ts.clone(), device)?;
        }
        // Each seed in turn over the batch's one read: its multipliers, M
        // and M_Δ, and its walk backwards onto its own bars and Λ.
        for (s, (bars, lambda)) in bars.iter_mut().zip(lambdas.iter_mut()).enumerate() {
            let mut mgg = part_mut(&mut mggs, s * d * d, m * m);
            let mut mgg_delta = part_mut(&mut mgg_deltas, s * d * d, m * m);
            if let Some(given) = batched.as_deref_mut() {
                // The batch's ȳ and each bra's from the caller, in the
                // host end's head, each up from it in turn.
                let (own, theirs) = (sh * rows, nbra * rows);
                let mut end = fb_mcscf::home(walk.host, "nevpt2 PC's");
                {
                    let (y_bar_h, rest) = end.split_at_mut(own);
                    given.bars(ts.clone(), y_bar_h, &mut rest[..theirs]);
                }
                end = turn_read!(on.upload(&mut part_mut(&mut y_bar, 0, own), end)?)?;
                if theirs > 0 {
                    end.copy_within(own..own + theirs, 0);
                    end = turn_read!(on.upload(&mut part_mut(&mut ys_bar, 0, theirs), end)?)?;
                }
                *walk.host = Some(end);
            } else if let Some((h, _)) = &fixed {
                let y_bar_of = (0..sh).flat_map(|s| h.y_bar.host()[whole(s)].iter().copied());
                walk.put(&mut y_bar, y_bar_of)?;
                if nbra > 0 {
                    let ys_bar_of =
                        (0..nbra).flat_map(|r| h.ys_bar.host()[whole(r)].iter().copied());
                    walk.put(&mut ys_bar, ys_bar_of)?;
                }
            } else {
                // The seed's multipliers from the batch's terms at its
                // weights: a and ȳ's own rows a gemm each over the terms,
                // Srsi's exchange rows a itself, Δ a, and each bra's ȳ
                // −W̄_IJ w.
                let mut end = fb_mcscf::home(walk.host, "nevpt2 PC's");
                end[weights_at] = ket.weights[s];
                end[weights_at + 1..weights_at + terms].copy_from_slice(&weights[s]);
                end = up(on, &mut seed_weights, end, weights_at)?;
                *walk.host = Some(end);
                if rows > 0 {
                    let (ri, ti) = (dispatch(class, rows)?, dispatch(class, terms)?);
                    let of = part(&seed_weights, 0, terms);
                    let from = part(&a_terms, 0, terms * rows);
                    gpu.gemm(
                        OP_N, OP_N, ri, 1, ti, 1.0, &from, ri, &of, ti, 0.0, &mut gs, ri,
                    )?;
                    let from = part(&y_terms, 0, terms * rows);
                    let mut own = part_mut(&mut y_bar, 0, rows);
                    gpu.gemm(
                        OP_N, OP_N, ri, 1, ti, 1.0, &from, ri, &of, ti, 0.0, &mut own, ri,
                    )?;
                    let a = part(&gs, 0, rows);
                    if sh == 2 {
                        on.copy_device(&mut part_mut(&mut y_bar, rows, rows), &a)?;
                    }
                    let delta = part(&delta, 0, count);
                    gpu.dgmm(
                        fb_core_gpu::device::RIGHT,
                        mi,
                        ci,
                        &a,
                        mi,
                        &delta,
                        &mut gd,
                        mi,
                    )?;
                    let w_rows = part(&ws, 0, rows);
                    for (r, &wb) in weights[s].iter().enumerate() {
                        let mut to = part_mut(&mut ys_bar, r * rows, rows);
                        gpu.geam(
                            OP_N, OP_N, mi, ci, -wb, &w_rows, mi, 0.0, &w_rows, mi, &mut to, mi,
                        )?;
                    }
                }
                if report {
                    for x in 0..sh {
                        let from = part(&y_bar, x * rows, rows);
                        walk.read(&from, |v| seen.y_bar[whole(x)].copy_from_slice(v))?;
                    }
                    for r in 0..nbra {
                        let from = part(&ys_bar, r * rows, rows);
                        walk.read(&from, |v| seen.ys_bar[whole(r)].copy_from_slice(v))?;
                    }
                }
                // M += Σ_t a_t w_tᵀ and M_Δ += Σ_t Δ_t a_t w_tᵀ, each
                // row-major count × m read column-major as its m × count
                // transpose.
                let w_rows = part(&ws, 0, rows);
                for (of, to) in [
                    (part(&gs, 0, rows), &mut mgg),
                    (part(&gd, 0, rows), &mut mgg_delta),
                ] {
                    gpu.gemm(
                        OP_N, OP_T, mi, mi, ci, 1.0, &of, mi, &w_rows, mi, 1.0, to, mi,
                    )?;
                }
            }
            let mut t_bar = part_mut(&mut t_bars, s * d * d, d * m);
            let mut t1_bar = part_mut(&mut t1_bars, s * d * n1, n1 * m);
            // This seed's bras' T̄ and t̄1, bra r's at r.
            let mut bt_bar = part_mut(&mut b_t_bar, s * nbra * d * d, nbra * d * d);
            let mut bt1_bar = part_mut(&mut b_t1_bar, s * nbra * d * n1, nbra * d * n1);
            // The one-body einsum backwards: t̄1, and h1e_v's bar (Si's on
            // its dense copy, permuted back into the strided block); each
            // bra's t̄1 and its share of h1e_v's.
            if let Some((spec, h1e_v)) = one {
                let rows_of = swapped(spec, 0)?;
                let of_t1 = swapped(spec, 1)?;
                // (ȳ, t1, t̄1) of the ket, then of each bra.
                let sources = std::iter::once((part(&y_bar, 0, rows), t1p, None))
                    .chain((0..nbra).map(|r| (part(&ys_bar, r * rows, rows), bra_t1(r), Some(r))));
                if class == Class::Si {
                    on.zero(&mut h1e_bar)?;
                }
                for (bar, t1_of, which) in sources {
                    let bar = (bar, &out[..]);
                    let ops = [bar, (h1e_v, &h1e_dims[..])];
                    match which {
                        None => {
                            let to = (&mut t1_bar, &t1d[..]);
                            einsum(gpu, &of_t1, &ops, None, 1.0, to, &mut work)?;
                        }
                        Some(r) => {
                            let mut to = part_mut(&mut bt1_bar, r * d * n1, n1 * m);
                            einsum(gpu, &of_t1, &ops, None, 1.0, (&mut to, &t1d), &mut work)?;
                        }
                    }
                    let ops = [bar, (t1_of, &t1d[..])];
                    match class {
                        Class::Sr => {
                            let mut to = part_mut(&mut bars.h1e_v_sr, b0 * n, nb * n);
                            let to = (&mut to, &h1e_dims[..]);
                            einsum(gpu, &rows_of, &ops, None, 1.0, to, &mut work)?;
                        }
                        Class::Si => {
                            let to = (&mut h1e_bar, &h1e_dims[..]);
                            einsum(gpu, &rows_of, &ops, None, 1.0, to, &mut work)?;
                        }
                        _ => {
                            let mut to = part_mut(&mut bars.h1e_v_sir, b0 * nc, nb * nc);
                            let to = (&mut to, &h1e_dims[..]);
                            einsum(gpu, &rows_of, &ops, None, 1.0, to, &mut work)?;
                        }
                    }
                }
                if class == Class::Si {
                    let from = (&h1e_bar, &dense);
                    permute(gpu, 1.0, from, 1.0, (&mut bars.h1e_v_si, &block_si()))?;
                }
            }
            // Each slab einsum backwards: T̄ and the slab's bar, and each
            // bra's T̄ and share of it, onto Λ.
            on.zero(&mut x_bars)?;
            let mut at = 0;
            for &(block, spec, share, tb) in walked(class) {
                let dims = slab_dims(block, counts, nb);
                let len = dims.iter().product::<usize>();
                let bar = (part(&y_bar, share * rows, rows), &out[..]);
                let x = (part(&xs, at, len), &dims[..]);
                let mut x_bar = part_mut(&mut x_bars, at, len);
                let mut tb_bar = part_mut(&mut t_bar, tb * (d / 2) * m, t_len);
                einsum(
                    gpu,
                    &swapped(spec, 1)?,
                    &[bar, x],
                    None,
                    1.0,
                    (&mut tb_bar, &td),
                    &mut work,
                )?;
                einsum(
                    gpu,
                    &swapped(spec, 0)?,
                    &[bar, (t_block(tb), &td[..])],
                    None,
                    1.0,
                    (&mut x_bar, &dims),
                    &mut work,
                )?;
                if share == 0 {
                    for r in 0..nbra {
                        let bar = (part(&ys_bar, r * rows, rows), &out[..]);
                        let mut tb_bar = part_mut(&mut bt_bar, r * d * d + tb * (d / 2) * m, t_len);
                        einsum(
                            gpu,
                            &swapped(spec, 1)?,
                            &[bar, x],
                            None,
                            1.0,
                            (&mut tb_bar, &td),
                            &mut work,
                        )?;
                        einsum(
                            gpu,
                            &swapped(spec, 0)?,
                            &[bar, (bra_block(r, tb), &td[..])],
                            None,
                            1.0,
                            (&mut x_bar, &dims),
                            &mut work,
                        )?;
                    }
                }
                slab_adjoint(
                    gpu,
                    counts,
                    blocks,
                    block,
                    b0..b1,
                    &part(&x_bar, 0, len),
                    &mut *lambda,
                    &mut work,
                )?;
                at += len;
            }
        }
        b0 = b1;
    }
    if on_card && fixed.is_none() {
        // The walk's sums down once: the ket's then each bra's core and
        // virtual bars' terms, then each bra's coupling.
        let (core_at, virt_at) = (terms * nc, terms * (nc + nv));
        let half = srsi::sums_len((nc, nv), nbra) / 2;
        walk.read(&part(&sums, 0, half), |x| {
            core_terms.copy_from_slice(&x[..core_at]);
            virt_terms.copy_from_slice(&x[core_at..virt_at]);
            shared_couplings.copy_from_slice(&x[virt_at..half]);
        })?;
    }
    if fixed.is_none() {
        for s in 0..k {
            let at = std::iter::once(ket.weights[s]).chain(weights[s].iter().copied());
            for (j, c) in at.enumerate() {
                let (core, virt) = (&core_terms[j * nc..][..nc], &virt_terms[j * counts.virt..]);
                for (to, v) in core_bars[s].iter_mut().zip(core) {
                    *to += c * v;
                }
                for (to, v) in virt_bars[s].iter_mut().zip(&virt[..counts.virt]) {
                    *to += c * v;
                }
            }
            couplings[s].copy_from_slice(&shared_couplings);
        }
    }
    // A fixed walk's bars divide by no λ + Δ: only a solve meets a pole.
    if fixed.is_none() {
        poles.check(class, d)?;
    }
    if let Some((h, _)) = &fixed {
        h.m.onto(gpu, walk.host, &mut part_mut(&mut mggs, 0, m * m))?;
        h.m_delta
            .onto(gpu, walk.host, &mut part_mut(&mut mgg_deltas, 0, m * m))?;
    }
    if report && fixed.is_none() {
        seen.m = walk.read(&part(&mggs, 0, m * m), |x| rep.hold("M", x))??;
        seen.m_delta = walk.read(&part(&mgg_deltas, 0, m * m), |x| rep.hold("M_Δ", x))??;
    }
    let b_made = part(&b_made, 0, nbra * tmade_len);
    let made = part(&made, 0, made_len);

    // The kept span's basis where the cut drops a mode, S, K, V, S₁ and
    // σ, once for every seed (the module's "The kept span's rotation").
    let spans = fixed.is_none() && solved.dropped > 0;
    let (mut basis, mut region) =
        split_at_mut(&mut region, if spans { span_len(class, counts) } else { 0 });
    let sigma = match spans {
        true => span_basis(&mut walk, class, &get, &mut basis, &mut region, info)?,
        false => Vec::new(),
    };
    let basis = part(&basis, 0, basis.len());
    let (n4, n6) = (n.pow(4), n.pow(6));
    let n2 = n * n;
    for (s, bars) in bars.iter_mut().enumerate() {
        let (t_bar, t1_bar, mgg, mgg_delta) = (
            part(&t_bars, s * d * d, d * m),
            part(&t1_bars, s * d * n1, n1 * m),
            part(&mggs, s * d * d, m * m),
            part(&mgg_deltas, s * d * d, m * m),
        );
        let b_t_bar = part(&b_t_bar, s * nbra * d * d, nbra * d * d);
        let b_t1_bar = part(&b_t1_bar, s * nbra * d * n1, nbra * d * n1);
        let mut made_bar = part_mut(&mut made_bar, s * made_len, made_len);

        // The bras' share of Ū for the kept span's rotation:
        // Σ_I S^(J,I) T̄_I + S₁^(J,I) t̄1_I, d × m column-major (S row-major
        // the column-major Sᵀ, T̄ row-major d × m the column-major T̄ᵀ).
        let held = if nbra > 0 && solved.dropped > 0 {
            d * m
        } else {
            0
        };
        let (mut u_bar, mut region) = split_at_mut(&mut region, held);
        if held > 0 {
            for (b, bra) in ket.bras.iter().enumerate() {
                let tmade = part(&b_made, b * tmade_len, tmade_len);
                let tget = |which: Intermediate| -> Part<'_, f64> {
                    let j = tbuilt.iter().position(|&x| x == which).unwrap_or(0);
                    part(&tmade, toffs[j], tlens[j])
                };
                let (mut s, mut rest) = split_at_mut(&mut region, d * d);
                let (mut no_k, mut rest) = split_at_mut(&mut rest, 0);
                let (mut tmp, mut rest) = split_at_mut(&mut rest, d * d);
                let (mut s1, mut work) = split_at_mut(&mut rest, d * n1);
                let of_bra = Walk {
                    gpu,
                    counts,
                    inputs: bra.inputs,
                    host: &mut *walk.host,
                    host_info: &mut *walk.host_info,
                };
                let at = own_len + b * bra_len;
                let (s, s1) = if let Some(x) = held_bras {
                    (part(x, at, d * d), part(x, at + d * d, d * n1))
                } else {
                    of_bra.regroup(
                        class,
                        &tget,
                        false,
                        (&mut s, &mut no_k, &mut s1),
                        &mut tmp,
                        &mut work,
                    )?;
                    (part(&s, 0, d * d), part(&s1, 0, d * n1))
                };
                let beta = if b == 0 { 0.0 } else { 1.0 };
                let tb_bar = part(&b_t_bar, b * d * d, d * m);
                gpu.gemm(
                    OP_T, OP_T, di, mi, di, 1.0, &s, di, &tb_bar, mi, beta, &mut u_bar, di,
                )?;
                if n1 > 0 {
                    let n1i = dispatch(class, n1)?;
                    let t1b_bar = part(&b_t1_bar, b * d * n1, n1 * m);
                    gpu.gemm(
                        OP_T, OP_T, di, mi, n1i, 1.0, &s1, n1i, &t1b_bar, mi, 1.0, &mut u_bar, di,
                    )?;
                }
            }
        }
        let u_bar = (held > 0).then(|| part(&u_bar, 0, held));

        // ∂E/∂K = U M Uᵀ and ∂E/∂S = T̄ Uᵀ + U M_Δ Uᵀ (T̄ row-major d × m,
        // the column-major m × d T̄ᵀ), and ∂E/∂S₁ = U t̄1ᵀ, row-major
        // d × n1 (t̄1 row-major n1 × m, the column-major m × n1 t̄1ᵀ).
        let (mut z, mut rest) = split_at_mut(&mut region, d * d);
        let (mut k_bar, mut rest) = split_at_mut(&mut rest, d * d);
        let (mut s_bar, mut rest) = split_at_mut(&mut rest, d * d);
        let (mut sym, mut rest) = split_at_mut(&mut rest, d * d);
        let (mut s1_bar, mut work) = split_at_mut(&mut rest, d * n1);
        // A fixed walk's span bar, at the held V and σ, into `sym` while z
        // and K̄ are free.
        let held_span = match &fixed {
            Some((h, mats)) if solved.dropped > 0 => {
                span_at(
                    &mut walk,
                    class,
                    &get,
                    (u, m),
                    (t_bar, t1_bar, mgg),
                    u_bar,
                    (h, mats.as_ref()),
                    &mut sym,
                    (&mut z, &mut k_bar),
                    &mut work,
                )?;
                true
            }
            _ => false,
        };
        gpu.gemm(
            OP_N, OP_N, di, mi, mi, 1.0, &u, di, &mgg, mi, 0.0, &mut z, di,
        )?;
        gpu.gemm(
            OP_N, OP_T, di, di, mi, 1.0, &z, di, &u, di, 0.0, &mut k_bar, di,
        )?;
        matrix_bars(
            gpu,
            class,
            (u, d, m, n1),
            (t_bar, t1_bar),
            &mut s_bar,
            &mut s1_bar,
        )?;
        gpu.gemm(
            OP_N, OP_N, di, mi, mi, 1.0, &u, di, &mgg_delta, mi, 0.0, &mut z, di,
        )?;
        gpu.gemm(
            OP_N, OP_T, di, di, mi, 1.0, &z, di, &u, di, 1.0, &mut s_bar, di,
        )?;
        if held_span {
            gpu.geam(
                OP_N, OP_N, di, di, 1.0, &s_bar, di, 1.0, &sym, di, &mut z, di,
            )?;
            gpu.stream().copy_device(&mut s_bar, &z)?;
        } else if spans {
            span_bar(
                &mut walk,
                class,
                (u, m),
                (t_bar, t1_bar, mgg),
                u_bar,
                (basis, &sigma),
                &mut s_bar,
                &mut work,
            )?;
        }

        // K̄ and S̄ symmetrized, and S̄₁, back through the regrouping onto
        // the blocks' bars.
        fb_recipes::symmetrize(
            gpu,
            d,
            (0.5, fb_recipes::Parity::Symmetric),
            &k_bar,
            &mut sym,
        )?;
        dyall_back(
            gpu,
            class,
            n,
            part(&sym, 0, d * d),
            (built, &lens),
            &mut made_bar,
        )?;
        fb_recipes::symmetrize(
            gpu,
            d,
            (0.5, fb_recipes::Parity::Symmetric),
            &s_bar,
            &mut sym,
        )?;
        metric_back(
            gpu,
            class,
            n,
            inputs,
            (part(&sym, 0, d * d), part(&s1_bar, 0, d * n1)),
            (built, made, &lens),
            &mut made_bar,
            bars,
            (&mut z, &mut work),
        )?;
        builds_adjoint(
            gpu,
            n,
            inputs,
            built,
            made,
            &lens,
            &mut made_bar,
            bars,
            &mut work,
        )?;

        // Each bra's S̄ = T̄_I Uᵀ, unsymmetrized (column-major, the
        // row-major buffer's own bar), and S̄₁ = U t̄1_Iᵀ, back through its
        // regrouping and its intermediates onto this seed's transition
        // RDMs' bars for it.
        for (b, bra) in ket.bras.iter().enumerate() {
            let tb_bar = part(&b_t_bar, b * d * d, d * m);
            let t1b_bar = part(&b_t1_bar, b * d * n1, n1 * m);
            matrix_bars(
                gpu,
                class,
                (u, d, m, n1),
                (tb_bar, t1b_bar),
                &mut s_bar,
                &mut s1_bar,
            )?;
            let tmade = part(&b_made, b * tmade_len, tmade_len);
            let sb = s * nbra + b;
            let mut tmade_bar = part_mut(&mut b_made_bar, sb * tmade_len, tmade_len);
            let (mut dm1, mut rest) = split_at_mut(pair_bars, sb * plen + n2);
            let mut dm1 = part_mut(&mut dm1, sb * plen, n2);
            let (mut dm2, mut rest) = split_at_mut(&mut rest, n4);
            let mut dm3 = part_mut(&mut rest, 0, n6);
            let mut of_pair = EnergyBars {
                h1e: whole_mut(&mut bars.h1e),
                h2e: whole_mut(&mut bars.h2e),
                h1e_v_sr: whole_mut(&mut bars.h1e_v_sr),
                h1e_v_si: whole_mut(&mut bars.h1e_v_si),
                h1e_v_sir: whole_mut(&mut bars.h1e_v_sir),
                dm1: whole_mut(&mut dm1),
                dm2: whole_mut(&mut dm2),
                dm3: whole_mut(&mut dm3),
                f3ca: whole_mut(&mut bars.f3ca),
                f3ac: whole_mut(&mut bars.f3ac),
                e_core: &mut *bars.e_core,
                e_virt: &mut *bars.e_virt,
            };
            metric_back(
                gpu,
                class,
                n,
                bra.inputs,
                (part(&s_bar, 0, d * d), part(&s1_bar, 0, d * n1)),
                (tbuilt, tmade, &tlens),
                &mut tmade_bar,
                &mut of_pair,
                (&mut z, &mut work),
            )?;
            builds_adjoint(
                gpu,
                n,
                bra.inputs,
                tbuilt,
                tmade,
                &tlens,
                &mut tmade_bar,
                &mut of_pair,
                &mut work,
            )?;
        }
        for (to, v) in bars.e_core.iter_mut().zip(&core_bars[s]) {
            *to += v;
        }
        for (to, v) in bars.e_virt.iter_mut().zip(&virt_bars[s]) {
            *to += v;
        }
    }
    if report {
        seen.lambda.clone_from(&solved.lambda);
        seen.core_bar = core_bars.swap_remove(0);
        seen.virt_bar = virt_bars.swap_remove(0);
        if let Some((h, _)) = &fixed {
            seen.sigma.clone_from(&h.sigma);
        }
    }
    Ok((
        ClassEnergy {
            energy,
            dropped: solved.dropped,
            cut: solved.cut,
            kept: solved.kept,
            u: Vec::new(),
            g: Vec::new(),
        },
        couplings,
        seen,
    ))
}
