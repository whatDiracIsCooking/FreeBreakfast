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

mod bars;
mod batches;
mod bras;
mod checks;
mod solve;
mod totals;

use std::ops::DerefMut;

use fb_ci::srsi;
use fb_core::error_handling::Result;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, Part, PartMut, part,
    part_mut, split_at_mut,
};

use self::bars::{After, Scratch, SeedBars};
use self::batches::{Batches, Carried, Seeds};
use self::bras::BrasT;
use self::checks::{batch_plan, refuse_held, refuse_walk};
use self::solve::{FixedT, held_solve, keep_matrices, lend_rows, report_solve, u_onto};
use self::totals::{Totals, held_sums, kept_span, report_sums, srsi_tail};
use super::held::{Held, HeldField, Report, Rows, matrices_len, transition_matrices_len};
use super::one_class::{Ket, build, none};
use crate::class::{Batch, Class, n1, shares, sizes, t_dims, t1_dims, tuples};
use crate::integrals::{BlockSource, Counts, LambdaTarget};
use crate::intermediates::Intermediate;
use crate::nevpt2::pc::{ClassEnergy, Walk, dispatch, matrices, transition_matrices};
use crate::nevpt2::sc_adjoint::{EnergyBars, offsets};

/// The class a walk runs and how: its counts, its blocks and its ket
/// with its bras, the batch asked for and the conditioning floor.
pub(super) struct Of<'a, 'k, 'i, BL> {
    pub(super) class: Class,
    pub(super) counts: &'a Counts,
    pub(super) blocks: &'a BL,
    pub(super) ket: &'a Ket<'k, 'i>,
    pub(super) batch: Batch,
    pub(super) floor: f64,
}

/// What a fixed walk runs at: the held set and, when given, the held
/// matrices at the base inputs.
pub(super) struct Fixed<'a, B> {
    pub(super) held: &'a Held<B>,
    pub(super) mats: Option<Part<'a, f64>>,
}

/// Where a walk's bars land: each seed's bars and Λ target, and the
/// pairs' transition bars, `plen` doubles a bra.
pub(super) struct Out<'a, 'e, P, L> {
    pub(super) bars: &'a mut [EnergyBars<'e>],
    pub(super) pair_bars: &'a mut P,
    pub(super) plen: usize,
    pub(super) lambdas: &'a mut [L],
}

/// What a walk hands back beside its bars: its matrices into `keep`
/// (an own walk's, [`matrices_len`] doubles), and its report.
pub(super) struct Kept<'a, 'p, R> {
    pub(super) keep: Option<&'a mut PartMut<'p, f64>>,
    pub(super) rep: R,
}

/// A walk's room: its two host ends, its device scratch and the
/// eigensolves' flag.
pub(super) struct Room<'a, H, I, S, N> {
    pub(super) host: &'a mut Option<H>,
    pub(super) host_info: &'a mut Option<I>,
    pub(super) scratch: &'a mut S,
    pub(super) info: &'a mut N,
}

/// What a walk gives back: the ket's class energy, each seed's bras'
/// couplings, and what it ran at and read, empty without a report.
pub(super) struct Back<S> {
    pub(super) own: ClassEnergy,
    pub(super) couplings: Vec<Vec<f64>>,
    pub(super) held: Held<S>,
}

/// The walk [`reverse`](super::one_class::reverse) and [`class_energy_walk`](super::class_energy_walk) share.
///
/// With `fixed` none it is [`reverse`](super::one_class::reverse)'s, at
/// the multipliers its own solve gives; with `fixed`, the fixed walk (the
/// module's "The fixed walk"), each bra's `ȳ` the held set's. With
/// `keep`'s report what it ran at and read comes back filled; else the
/// returned [`Held`] is empty.
#[expect(
    clippy::too_many_lines,
    reason = "the class's intermediates, its solve, its bras' T, its walk backwards and the bars after it, in order"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "the couplings, the orbital energies' bars and a report's rows"
)]
#[track_caller]
pub(super) fn walk_back<BL, B, R, H, I, L, P, S, N>(
    gpu: &GpuResources,
    of: &Of<'_, '_, '_, BL>,
    fixed: Option<Fixed<'_, B>>,
    batched: Option<&mut dyn Rows<H>>,
    out: Out<'_, '_, P, L>,
    keep: Kept<'_, '_, R>,
    room: Room<'_, H, I, S, N>,
) -> Result<Back<R::Buf>>
where
    BL: BlockSource,
    B: HeldField,
    R: Report,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    L: LambdaTarget,
    P: DeviceSliceMut<f64>,
    S: DeviceSliceMut<f64>,
    N: DeviceSliceMut<i32>,
{
    let &Of {
        class,
        counts,
        blocks,
        ket,
        batch,
        floor,
    } = of;
    let fixed = fixed.map(|f| (f.held, f.mats));
    let Out {
        bars,
        pair_bars,
        plen,
        lambdas,
    } = out;
    let Kept { mut keep, rep } = keep;
    let Room {
        host,
        host_info,
        scratch,
        info,
    } = room;
    let report = rep.on();
    let inputs = ket.inputs;
    let nbra = ket.bras.len();
    let k = ket.weights.len();
    refuse_walk(
        class,
        ket,
        bars.len(),
        lambdas.len(),
        fixed.is_some(),
        report,
        batched.is_some(),
    )?;
    let (n, nc) = (counts.act, counts.core);
    let (d, extent) = sizes(class, counts);
    if tuples(class, counts, extent) == 0 {
        return Ok(Back {
            own: none(),
            couplings: vec![vec![0.0; nbra]; k],
            held: Held::empty(),
        });
    }
    if let Some((h, mats)) = &fixed {
        let mats = mats.as_ref().map(DeviceSlice::len);
        refuse_held(class, counts, h, mats, nbra, batched.is_some())?;
    }
    let host_len = host.as_ref().map_or(0, HostSlice::len);
    let plan = batch_plan(gpu, class, counts, ket, batch, scratch.len(), host_len)?;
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
            if let Some(keep) = keep.as_deref_mut() {
                keep_matrices(gpu, keep, &region, d, n1)?;
            }
            if report {
                report_solve(&mut walk, &rep, &region, d, &mut seen)?;
            }
            solved
        }
        Some((h, _)) => held_solve(h, d),
    };
    let m = solved.lambda.len();
    let mi = dispatch(class, m)?;
    let mut u = part_mut(&mut u, 0, d * m);
    let held_set = fixed.as_ref().map(|(h, _)| *h);
    u_onto(gpu, held_set, walk.host, &mut u, &region, d, m)?;
    let u = part(&u, 0, d * m);
    if report && fixed.is_none() {
        seen.u = walk.read(&u, |x| rep.hold("U", x))??;
    }
    if let Some((_, mats)) = &fixed {
        FixedT {
            class,
            get: &get,
            mats: mats.as_ref(),
            u,
            d,
            n1,
            m,
            di,
            mi,
        }
        .form_fixed(&walk, &mut t, &mut t1, &mut region)?;
    }
    let rows_all = tuples(class, counts, extent) * m;
    let sh_all = shares(class);
    if report {
        let count = tuples(class, counts, extent);
        let own = fixed.is_none();
        lend_rows(&rep, sh_all, nbra, rows_all, count, own, &mut seen)?;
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
    let keep_bras = keep.filter(|k| fixed.is_none() && k.len() >= own_len + nbra * bra_len);
    BrasT {
        gpu,
        class,
        counts,
        ket,
        tbuilt,
        tlens: &tlens,
        toffs: &toffs,
        own_len,
        bra_len,
        held_bras,
        u,
        m,
        di,
        mi,
    }
    .form(
        &mut walk,
        keep_bras,
        &mut b_made,
        &mut b_t,
        &mut b_t1,
        &mut region,
    )?;
    let b_t = part(&b_t, 0, nbra * d * d);
    let b_t1 = part(&b_t1, 0, nbra * d * n1);

    // The walk backwards. Sir's second slab reads T's second block.
    let td = t_dims(class, n, m);
    let t_len: usize = td.iter().product();
    let t = part(&t, 0, d * m);
    let t1d = t1_dims(class, n, m);
    let t1p = part(&t1, 0, n1 * m);
    // Each seed's bras' weights, couplings and orbital energies' bars.
    let weights: Vec<Vec<f64>> = (0..k)
        .map(|s| ket.bras.iter().map(|b| b.weights[s]).collect())
        .collect();
    let mut totals = Totals::start(counts, nbra, k, held_set);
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
        srsi_tail(
            &mut walk,
            &solved,
            &mut lambda_d,
            &mut ec_d,
            &mut ev_d,
            &mut sums,
        )?;
    }
    let (lambda_d, ec_d, ev_d) = (
        part(&lambda_d, 0, lambda_d.len()),
        part(&ec_d, 0, ec_d.len()),
        part(&ev_d, 0, ev_d.len()),
    );
    let batches = Batches {
        gpu,
        class,
        counts,
        blocks,
        ket,
        held: held_set,
        report,
        solved: &solved,
        d,
        n1,
        m,
        mi,
        t,
        t1p,
        b_t,
        b_t1,
        td,
        t_len,
        t1d,
        weights: &weights,
        lambda_d,
        ec_d,
        ev_d,
        rows_all,
    };
    let mut carried = Carried {
        walk: &mut walk,
        totals: &mut totals,
        seen: &mut seen,
        batched,
        sums: &mut sums,
    };
    let mut seeds = Seeds {
        mggs: &mut mggs,
        mgg_deltas: &mut mgg_deltas,
        t_bars: &mut t_bars,
        t1_bars: &mut t1_bars,
        b_t_bar: &mut b_t_bar,
        b_t1_bar: &mut b_t1_bar,
        bars: &mut *bars,
        lambdas: &mut *lambdas,
    };
    batches.run(step, extent, &mut walk_region, &mut carried, &mut seeds)?;
    if on_card && fixed.is_none() {
        totals.down(&mut walk, &sums, nbra)?;
    }
    if fixed.is_none() {
        totals.weigh(counts, ket, &weights);
    }
    // A fixed walk's bars divide by no λ + Δ: only a solve meets a pole.
    if fixed.is_none() {
        totals.poles.check(class, d)?;
    }
    if let Some((h, _)) = &fixed {
        held_sums(gpu, h, walk.host, &mut mggs, &mut mgg_deltas, m)?;
    }
    if report && fixed.is_none() {
        report_sums(&mut walk, &rep, &mggs, &mgg_deltas, m, &mut seen)?;
    }
    let b_made = part(&b_made, 0, nbra * tmade_len);
    let made = part(&made, 0, made_len);

    let spans = fixed.is_none() && solved.dropped > 0;
    let (basis, mut region, sigma) = kept_span(&mut walk, class, &get, spans, &mut region, info)?;
    let basis = part(&basis, 0, basis.len());
    let (held_set, held_mats) = match &fixed {
        Some((h, mats)) => (Some(*h), mats.as_ref()),
        None => (None, None),
    };
    let after = After {
        gpu,
        class,
        counts,
        ket,
        held: held_set,
        mats: held_mats,
        get: &get,
        u,
        m,
        di,
        mi,
        dropped: solved.dropped,
        built,
        made,
        lens: &lens,
        tbuilt,
        b_made,
        tlens: &tlens,
        toffs: &toffs,
        own_len,
        bra_len,
        held_bras,
        spans,
        basis,
        sigma: &sigma,
        plen,
    };
    for (s, bars) in bars.iter_mut().enumerate() {
        let of = SeedBars {
            t_bar: part(&t_bars, s * d * d, d * m),
            t1_bar: part(&t1_bars, s * d * n1, n1 * m),
            mgg: part(&mggs, s * d * d, m * m),
            mgg_delta: part(&mgg_deltas, s * d * d, m * m),
            b_t_bar: part(&b_t_bar, s * nbra * d * d, nbra * d * d),
            b_t1_bar: part(&b_t1_bar, s * nbra * d * n1, nbra * d * n1),
        };
        let mut room = Scratch {
            region: &mut region,
            made_bar: &mut made_bar,
            b_made_bar: &mut b_made_bar,
            pair_bars: &mut *pair_bars,
        };
        after.seed(s, &of, &mut walk, &mut room, bars)?;
        for (to, v) in bars.e_core.iter_mut().zip(&totals.core_bars[s]) {
            *to += v;
        }
        for (to, v) in bars.e_virt.iter_mut().zip(&totals.virt_bars[s]) {
            *to += v;
        }
    }
    let held_sigma = fixed.as_ref().map(|(h, _)| &h.sigma);
    let (own, couplings) = totals.close(&solved, held_sigma, report, &mut seen);
    Ok(Back {
        own,
        couplings,
        held: seen,
    })
}
