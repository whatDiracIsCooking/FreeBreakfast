//! Runs a ket's product with its bras: the one body of the one-root product
//! and PC-QD's.
//!
//! # Exact by degree, not a difference
//!
//! Along a line of the inputs ([`EnergyInputs`] and the five B blocks) at
//! U and the multipliers held, the slabs are quadratic in B, S, K and the
//! intermediates they are regrouped from of degree at most two, y = Uᵀ S x
//! of degree at most four and the bars of degree at most five, and Δ is
//! linear in the orbital energies. So the derivative along ẋ of each of
//! them is
//!
//! ```text
//! Σ_k w_k (A(x + k s ẋ) − A(x − k s ẋ)) / 2ks,   k = 1, 2, 3,   w = (3/2, −3/5, 1/10)
//! ```
//!
//! **exactly**, [`super::super::sc_hvp`]'s weights, its line and its step: a derivative, not a
//! finite-difference approximation, with no truncation and no generated
//! reference; `s` is chosen for rounding alone, the power of two nearest an
//! eighth of the smallest ‖x‖ / ‖ẋ‖ over the groups ẋ moves (B; `h1e`,
//! `h2e` and the `h1e_v`; the RDMs and f3; the orbital energies). The six
//! fixed walks at the shifted inputs, each at its rung's share of the base
//! multipliers (the bars are linear in them), give the bars' term and,
//! from what each read, ẏ and Δ̇. Each shifted walk builds its own S, K
//! and S₁; the walk at the base inputs reads the base walk's ("One set of
//! matrices at the base inputs", the energy README's). It does **not**
//! hold for the multipliers, which is why their tangent is written
//! analytically.
//!
//! **Ṡ and K̇ are not the rungs'** but their own central polarization,
//! `(A(x + s_m ẋ) − A(x − s_m ẋ)) / 2 s_m`, exact since S and K are of
//! degree at most two along the line, at `s_m` the power of two nearest
//! the smallest ‖x‖ / ‖ẋ‖ over the integrals and the RDMs (`cpp-final`'s
//! `pc_solve_tangent`, `tangent_steps` and `polarization_step`). The two
//! carry different rounding into `Ṡ′ = Uᵀ Ṡ U`, whose thin modes amplify
//! it by 1 / kept: the six rungs at an eighth of the ratio carry about
//! Σ |w_k| / k · 8 ≈ 15 times a build's rounding over the tangent's
//! scale, the polarization about one. At a class kept near 1e-8 rungs at a 64th,
//! 117 times, left the product asymmetric by 1e-11 of its largest term,
//! `h2co_skew_ccpvdz_sa3_weighted`'s state 1 Hessian by 6e-9 of its
//! largest element against the page's 1e-9; the polarization's by 6e-11.
//! Then `Ṡ′ = Uᵀ Ṡ U` and `K̇′`.
//!
//! Seven fixed walks a direction, and two builds of S, K and S₁ (and the
//! kept span's rotation's four, below).

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T, Part, part,
    part_mut, split_at_mut,
};

use super::super::pc::{dispatch, relative_cut};
use super::super::pc_adjoint::{
    Held, HeldField, class_matrices, couplings_walk, matrices_len, transition_matrices_len,
};
use super::super::sc::EnergyInputs;
use super::super::sc_adjoint::EnergyBars;
use super::super::sc_hvp::{LINE, line_step, metric_step, moved, shift, shifted_lens};
use super::algebra::{add, algebra_len, at_base, norm, put, put_with, scale, with_read};
use super::energy::{ENTRY, Rotation, TAKEN, laid};
#[cfg(doc)]
use super::energy::{class_energy_hvp_at, couplings_hvp_scratch};
use super::multipliers::{Solved, multipliers_tangent};
use super::rows::{Mults, Probe, Scaled, Tangent, rows_len};
use super::span::{FAR, span_bar_dot, span_turn};
use crate::class::{Batch, Class, shares, sizes, tuples};
use crate::integrals::{Counts, MoBlocks};

/// Runs [`class_energy_hvp_at`] of the ket `inputs` at its weight `W̄_JJ`
/// with its `bras` beside it (the module's "PC-QD").
///
/// Each bra is the pair (J, I)'s transition entry and its `W̄_IJ`, as
/// [`class_couplings_walk`](super::super::pc_adjoint::class_couplings_walk) takes
/// them. It is the tangent along `direction`, the blocks', the ket's and
/// each bra's entry's tangents in `bras`' order, of every bar that walk
/// gives at `floor` at the weights held, added onto `bars`, Λ's onto
/// `lambda` and each bra's transition dm1, dm2 and dm3 bars' onto its set
/// of `pair_bars`, laid as that walk lays them. `base` is that walk's own
/// walk at `inputs` and `bras` at `floor`, its report on, and the S, K and
/// S₁ it kept with each bra's S^(J,I) and S₁^(J,I) after them
/// ([`transition_matrices_len`] each), which every walk at the base inputs
/// reads. A bra's shared fields (the integrals, the `h1e_v` and the
/// orbital energies) are its entry's own, each moved along its own
/// direction, so a caller gives every entry the same shared tangent.
/// `scratch` and `host` hold [`couplings_hvp_scratch`]'s doubles at the
/// bras' count, `info` and `host_info` one `i32` each. With no bra and
/// `W̄_JJ` 1 it is [`class_energy_hvp_at`]'s arithmetic.
///
/// # Errors
/// [`class_energy_hvp_at`]'s; `InvalidConfig` for a direction count that
/// is not the bras', a `base` without each bra's `y_{I←J}` and `ȳ`, base
/// matrices not the ket's and every bra's, or
/// [`Rotation::Out`] beside a bra (PC-QD always takes the kept span's
/// rotation).
///
/// # Panics
/// [`class_energy_hvp_at`]'s.
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(eq!(ket.0.0.e_core.len(), counts.core), "e_core is n_core long")]
#[debug_requires(eq!(ket.0.0.e_virt.len(), counts.virt), "e_virt is n_virt long")]
#[debug_requires(
    direction.1.e_core.len() == counts.core && direction.1.e_virt.len() == counts.virt,
    "the direction's orbital energies are n_core and n_virt long"
)]
#[debug_requires(
    direction.1.h1e.len() == ket.0.0.h1e.len()
        && direction.1.h2e.len() == ket.0.0.h2e.len()
        && direction.1.h1e_v_sr.len() == ket.0.0.h1e_v_sr.len()
        && direction.1.h1e_v_si.len() == ket.0.0.h1e_v_si.len()
        && direction.1.h1e_v_sir.len() == ket.0.0.h1e_v_sir.len()
        && direction.1.dm1.len() == ket.0.0.dm1.len()
        && direction.1.dm2.len() == ket.0.0.dm2.len()
        && direction.1.dm3.len() == ket.0.0.dm3.len()
        && direction.1.f3ca.len() == ket.0.0.f3ca.len()
        && direction.1.f3ac.len() == ket.0.0.f3ac.len(),
    "each of the direction's fields is its input's length"
)]
#[debug_requires(
    ket.1.iter().zip(direction.2).all(|((b, _), d)| {
        d.dm1.len() == b.dm1.len() && d.dm2.len() == b.dm2.len() && d.dm3.len() == b.dm3.len()
    }),
    "each bra's direction's RDMs are its entry's lengths"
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
    reason = "class_couplings_walk's, the direction and the base walk"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "the rungs' reads and the multipliers' tangent on the host, a double a tuple and mode"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the one body: the rungs, the kept span's rotation and the multipliers' walk"
)]
#[track_caller]
pub fn class_couplings_hvp_at<B, H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    ket: ((&EnergyInputs<'_>, f64), &[(&EnergyInputs<'_>, f64)]),
    direction: (
        &MoBlocks<impl DeviceSlice<f64>>,
        &EnergyInputs<'_>,
        &[&EnergyInputs<'_>],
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
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let ((inputs, weight), bras) = ket;
    let (dot_blocks, dot_inputs, dot_bras) = direction;
    let nbra = bras.len();
    if !TAKEN.contains(&class) {
        return Err(Error::unsupported(format!(
            "nevpt2 PC {class:?} Hessian-vector product: only the classes with a solve are \
             PC's (Sijrs's is sc_hvp's)"
        )));
    }
    if dot_bras.len() != nbra {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} Hessian-vector product: {} bras' directions for {nbra} bras",
            dot_bras.len()
        )));
    }
    if rotation == Rotation::Out && nbra > 0 {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} Hessian-vector product: Rotation::Out beside {nbra} bras, where \
             PC-QD always takes the kept span's rotation (Rotation::In)"
        )));
    }
    let (d, extent) = sizes(class, counts);
    let m = base.lambda.len();
    if base.sigma.len() != d || m == 0 || m > d {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} Hessian-vector product: its base walk holds {} of S's {d} \
             eigenvalues and {m} kept modes",
            base.sigma.len()
        )));
    }
    let cut = relative_cut(d, floor) * base.sigma[d - 1];
    let dropped = base.sigma.iter().take_while(|&&e| e <= cut).count();
    if dropped != d - m {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} Hessian-vector product: its base walk keeps {m} of {d} modes, \
             and the cut at the floor {floor:e} keeps {}: it was walked at another floor",
            d - dropped
        )));
    }
    let count = tuples(class, counts, extent);
    let rows = count * m;
    let sh = shares(class);
    if base.y.host().len() != sh * rows || base.delta.host().len() != count {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} Hessian-vector product: its base walk reports {} of y and {} Δ, \
             not {} and {count}: it was walked without its report",
            base.y.host().len(),
            base.delta.host().len(),
            sh * rows
        )));
    }
    if base.ys.host().len() != nbra * rows || base.ys_bar.host().len() != nbra * rows {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} Hessian-vector product: its base walk reports {} of the bras' y \
             and {} of their ȳ, not {nbra} bras' {rows}: it was walked without its bras",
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
    if let Some((what, got, want)) = fields.iter().find(|(_, got, want)| got != want) {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} Hessian-vector product: its base walk reports {got} doubles of \
             {what}, not {want}: it was walked without its report"
        )));
    }
    let lens = shifted_lens(counts);
    let mut entry_lens = lens;
    entry_lens[ENTRY..].fill(0);
    let entry_len: usize = entry_lens.iter().sum();
    let ket_len: usize = lens.iter().sum();
    let shifted_len = ket_len + nbra * entry_len;
    let mats_len = matrices_len(class, counts);
    // The base walk's S, K and S₁ and every bra's S^(J,I) and S₁^(J,I),
    // which each walk at the base inputs reads.
    let base_len = mats_len + nbra * transition_matrices_len(class, counts);
    if base_matrices.len() != base_len {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} Hessian-vector product: its base walk's matrices are {} \
             doubles, not the ket's {mats_len} and {nbra} bras' transition metrics, {base_len}",
            base_matrices.len()
        )));
    }
    let alg_len = algebra_len(d);
    let host_len = host.as_ref().map_or(0, HostSlice::len);
    if scratch.len() < shifted_len + mats_len + alg_len + 8 || host_len < mats_len.max(8) {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} Hessian-vector product: its scratch is {} doubles and its host \
             end {host_len}, under the {} and {} it takes before the walks'",
            scratch.len(),
            shifted_len + mats_len + alg_len + 8,
            mats_len.max(8)
        )));
    }
    let weights: Vec<f64> = bras.iter().map(|&(_, w)| w).collect();
    // The line is the one direction at coefficient one, each entry along
    // its own.
    let along = [((dot_blocks, dot_inputs), 1.0)];
    let bra_along: Vec<[((&MoBlocks<_>, &EnergyInputs<'_>), f64); 1]> =
        dot_bras.iter().map(|&d| [((dot_blocks, d), 1.0)]).collect();
    let (mut held, mut rest) = split_at_mut(scratch, shifted_len);
    let (mut mats, mut rest) = split_at_mut(&mut rest, mats_len);
    let (mut alg, mut work) = split_at_mut(&mut rest, alg_len);
    let mut step = None;
    for (at, dot) in std::iter::once((inputs, dot_inputs))
        .chain(bras.iter().map(|&(b, _)| b).zip(dot_bras.iter().copied()))
    {
        let s = line_step(gpu, (blocks, at), (dot_blocks, dot), false, host, &mut work)?;
        step = match (step, s) {
            (Some(a), Some(b)) => Some(f64::min(a, b)),
            (a, b) => a.or(b),
        };
    }
    let Some(s) = step else {
        return Ok(());
    };

    // The product's d² algebra on the device (the module's "On the
    // device"): the base walk's U, V, M and M_Δ, the held sets' M and M_Δ,
    // Ṡ and K̇, then Ṡ′ and K̇′, the kept span's matrices and
    // seven tiles, all `d²`, and the one a sum by gemm reads.
    let d2 = d * d;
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
    let (mut s_prime, mut rest) = split_at_mut(&mut rest, d2);
    let (mut k_prime, mut rest) = split_at_mut(&mut rest, d2);
    let (mut e, mut rest) = split_at_mut(&mut rest, d2);
    let (mut theta, mut rest) = split_at_mut(&mut rest, d2);
    let (mut theta_u, mut rest) = split_at_mut(&mut rest, d2);
    let (mut u_dot, mut rest) = split_at_mut(&mut rest, d2);
    let (mut kvu, mut rest) = split_at_mut(&mut rest, d2);
    let (mut vu_bar, mut tiles) = split_at_mut(&mut rest, d2);
    put(gpu, host, &mut one, &[1.0])?;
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
    let on = gpu.stream();

    // The six fixed walks at the shifted inputs, each at its rung's share
    // of the base multipliers, and the rungs' y and Δ; then S's and K's
    // polarization.
    // The rows the walks carry from one to the next (the module's "What
    // it holds"): ẏ of the ket's rows, then of each bra's, then Δ̇, on a
    // slab of the pool the base walk's report is held on, ġ taking ẏ's
    // place once the multipliers' tangent forms it.
    let need = rows_len(class, counts, nbra, m);
    let mut lent = base.u.lend(need)?;
    let mut unpooled;
    let slab: &mut [f64] = if let Some(x) = lent.as_deref_mut() {
        x
    } else {
        unpooled = vec![0.0; need];
        &mut unpooled
    };
    slab.fill(0.0);
    {
        let (mut s_dot, mut rest) = split_at_mut(&mut tiles, d2);
        let (mut k_dot, _) = split_at_mut(&mut rest, d2);
        on.zero(&mut s_dot)?;
        on.zero(&mut k_dot)?;
        for (k, w) in LINE {
            for sign in [1.0, -1.0] {
                let t = sign * k * s;
                let c = sign * w / (2.0 * k * s);
                scale(gpu, (c, &mb, mi), &mut rm)?;
                scale(gpu, (c, &mdb, mi), &mut rmd)?;
                let rung = at_base(
                    base,
                    counts,
                    (ub, vb),
                    (part(&rm, 0, m * m), part(&rmd, 0, m * m), part(&rm, 0, 0)),
                );
                let mut rows_of = Scaled {
                    c,
                    bars: (base.y_bar.host(), base.ys_bar.host()),
                    m,
                    count,
                    dots: Some(&mut *slab),
                };
                let e_core = moved(inputs.e_core, &along, t, |d| d.e_core);
                let e_virt = moved(inputs.e_virt, &along, t, |d| d.e_virt);
                let bra_e: Vec<(Vec<f64>, Vec<f64>)> = bras
                    .iter()
                    .zip(&bra_along)
                    .map(|(&(b, _), a)| {
                        (
                            moved(b.e_core, a, t, |d| d.e_core),
                            moved(b.e_virt, a, t, |d| d.e_virt),
                        )
                    })
                    .collect();
                let (mut ket_held, mut bra_held) = split_at_mut(&mut held, ket_len);
                for (r, (&(b, _), a)) in bras.iter().zip(&bra_along).enumerate() {
                    let mut to = part_mut(&mut bra_held, r * entry_len, entry_len);
                    shift(
                        gpu,
                        &entry_lens,
                        (blocks, b),
                        a,
                        t,
                        &mut to,
                        (&bra_e[r].0, &bra_e[r].1),
                    )?;
                }
                let (at_inputs, at_blocks) = shift(
                    gpu,
                    &lens,
                    (blocks, inputs),
                    &along,
                    t,
                    &mut ket_held,
                    (&e_core, &e_virt),
                )?;
                let at_bras: Vec<EnergyInputs<'_>> = bras
                    .iter()
                    .zip(&bra_e)
                    .enumerate()
                    .map(|(r, (&(b, _), (ec, ev)))| {
                        laid((&bra_held, r * entry_len), &entry_lens, b, (ec, ev))
                    })
                    .collect();
                let at_bras: Vec<(&EnergyInputs<'_>, f64)> =
                    at_bras.iter().zip(&weights).map(|(b, &w)| (b, w)).collect();
                couplings_walk(
                    gpu,
                    class,
                    counts,
                    &at_blocks,
                    (&at_inputs, weight),
                    &at_bras,
                    (batch, 0.0),
                    (Some((&rung, None)), Some(&mut rows_of)),
                    bars,
                    pair_bars,
                    (&mut *lambda, frozen),
                    (None, false),
                    (&mut *host, &mut *host_info),
                    &mut work,
                    info,
                )?;
            }
        }
        // Ṡ and K̇ by their central polarization at the metric step (the
        // module's "Exact by degree"): S and K are of degree at most two
        // along the line, so one pair of builds at ± s_m is exact, and s_m
        // the power of two nearest the smallest ‖x‖ / ‖ẋ‖ over the groups
        // they read keeps the difference's rounding at the tangent's own
        // scale, where the line's six rungs at an eighth of it carry about
        // fifteen times that into Ṡ′ = Uᵀ Ṡ U, whose thin modes amplify it
        // by 1 / kept.
        if let Some(sm) = metric_step(
            gpu,
            (blocks, inputs),
            (dot_blocks, dot_inputs),
            host,
            &mut work,
        )? {
            for sign in [1.0, -1.0] {
                let t = sign * sm;
                let c = sign / (2.0 * sm);
                let e_core = moved(inputs.e_core, &along, t, |d| d.e_core);
                let e_virt = moved(inputs.e_virt, &along, t, |d| d.e_virt);
                let (mut ket_held, _) = split_at_mut(&mut held, ket_len);
                let (at_inputs, _) = shift(
                    gpu,
                    &lens,
                    (blocks, inputs),
                    &along,
                    t,
                    &mut ket_held,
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
                add(gpu, (c, &part(&mats, 0, d2), d2i), &one, &mut s_dot)?;
                add(gpu, (c, &part(&mats, d2, d2), d2i), &one, &mut k_dot)?;
            }
        }
    }

    // The kept span's rotation, where it is taken: Θ from Ṡ before it is
    // sandwiched, the rows' leak V_nᵀ b (the ket's and each bra's) by one
    // walk at U = V, and the span's shares of ẏ and K̇′.
    let span = if rotation == Rotation::In && m < d {
        let nd = d - m;
        let (s_dot, mut rest) = split_at_mut(&mut tiles, d2);
        let (_, mut rest) = split_at_mut(&mut rest, d2);
        let (mut t1, mut rest) = split_at_mut(&mut rest, d2);
        let (mut t2, _) = split_at_mut(&mut rest, d2);
        let (sp, theta_host) = span_turn(
            gpu,
            class,
            host,
            (&s_dot, vb, ub),
            &base.sigma,
            (&mut t1, &mut t2),
            (&mut e, &mut theta, &mut theta_u, &mut u_dot),
        )?;
        // Vᵀ K U over the base walk's K.
        let k_base = part(&base_matrices, d2, d2);
        gpu.gemm(
            OP_N, OP_N, di, mi, di, 1.0, &k_base, di, &ub, di, 0.0, &mut t1, di,
        )?;
        gpu.gemm(
            OP_T, OP_N, di, mi, di, 1.0, &vb, di, &t1, di, 0.0, &mut kvu, di,
        )?;
        // Ū's rows' first term, `Vᵀ K U (M + Mᵀ)`; the probe adds the
        // leak's, `Σ_rows (Vᵀ b) ȳᵀ`, a batch at a time.
        fb_recipes::symmetrize(gpu, m, (1.0, fb_recipes::Parity::Symmetric), &mb, &mut t1)?;
        gpu.gemm(
            OP_N,
            OP_N,
            di,
            mi,
            mi,
            1.0,
            &kvu,
            di,
            &t1,
            mi,
            0.0,
            &mut vu_bar,
            di,
        )?;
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
        let mut rows_of = Probe {
            class,
            dims: (d, m, count, nd),
            theta_u: &theta_host,
            dots: (&mut *slab, sh * rows),
            bars: (base.y_bar.host(), base.ys_bar.host()),
            vu_bar: &mut vu_bar,
            tile: &mut t2,
        };
        couplings_walk(
            gpu,
            class,
            counts,
            blocks,
            (inputs, weight),
            bras,
            (batch, 0.0),
            (
                Some((&probe, Some(part(&base_matrices, 0, base_len)))),
                Some(&mut rows_of),
            ),
            bars,
            pair_bars,
            (&mut *lambda, frozen),
            (None, false),
            (&mut *host, &mut *host_info),
            &mut work,
            info,
        )?;
        Some(sp)
    } else {
        None
    };
    // Ṡ′ = Uᵀ Ṡ U and K̇′ = Uᵀ K̇ U (U̇ adds nothing to Ṡ′: U̇ᵀ S U = 0),
    // then the span's shares of ẏ and K̇′, the multipliers' tangent, and
    // one fixed walk at it over the base walk's matrices.
    {
        let (s_dot, mut rest) = split_at_mut(&mut tiles, d2);
        let (k_dot, mut rest) = split_at_mut(&mut rest, d2);
        let (_, mut rest) = split_at_mut(&mut rest, d2);
        let (mut t2, _) = split_at_mut(&mut rest, d2);
        for (raw, to) in [(&s_dot, &mut s_prime), (&k_dot, &mut k_prime)] {
            gpu.gemm(
                OP_N, OP_N, di, mi, di, 1.0, raw, di, &ub, di, 0.0, &mut t2, di,
            )?;
            gpu.gemm(OP_T, OP_N, mi, mi, di, 1.0, &ub, di, &t2, di, 0.0, to, mi)?;
        }
    }
    if let Some(sp) = &span {
        // X + Xᵀ, X = Θ′ᵀ V_nᵀ K U, onto K̇′.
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
            &kvu,
            di,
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
            &kvu,
            di,
            &theta_u,
            ndi,
            1.0,
            &mut k_prime,
            mi,
        )?;
    }
    let solved = Solved {
        class,
        counts,
        base,
        s_dot: part(&s_prime, 0, m * m),
        k_dot: part(&k_prime, 0, m * m),
        weight,
        bras: &weights,
        tile: d2,
    };
    let (core_bar, virt_bar) = multipliers_tangent(
        gpu, &solved, &mut *slab, &mut rm, &mut rmd, &mut tiles, host,
    )?;
    let tangent = Held {
        core_bar,
        virt_bar,
        ..at_base(
            base,
            counts,
            (ub, vb),
            (part(&rm, 0, m * m), part(&rmd, 0, m * m), part(&rm, 0, 0)),
        )
    };
    let mut rows_of = Tangent {
        of: Mults::of(base, &*slab, (weight, &weights)),
        class,
        counts,
    };
    couplings_walk(
        gpu,
        class,
        counts,
        blocks,
        (inputs, weight),
        bras,
        (batch, 0.0),
        (
            Some((&tangent, Some(part(&base_matrices, 0, base_len)))),
            Some(&mut rows_of),
        ),
        bars,
        pair_bars,
        (&mut *lambda, frozen),
        (None, false),
        (&mut *host, &mut *host_info),
        &mut work,
        info,
    )?;
    drop(tangent);
    // The rows are spent: the slab goes back to its pool.
    drop(lent);
    let Some(sp) = span else {
        return Ok(());
    };
    let nd = sp.nd;

    // U's tangent: the bars at the base multipliers are quadratic in U, so
    // the symmetric difference along U̇ is exact; every bra's T moves with
    // U.
    let u_dot = part(&u_dot, 0, d * m);
    let u_norm = with_read(gpu, host, &ub, norm)?;
    let dot_norm = with_read(gpu, host, &u_dot, norm)?;
    if dot_norm > 0.0 {
        let step = (u_norm / dot_norm).log2().round().exp2();
        let (mut at_u, _) = split_at_mut(&mut tiles, d * m);
        for sign in [1.0, -1.0] {
            let c = sign / (2.0 * step);
            gpu.geam(
                OP_N,
                OP_N,
                di,
                mi,
                1.0,
                &ub,
                di,
                sign * step,
                &u_dot,
                di,
                &mut at_u,
                di,
            )?;
            scale(gpu, (c, &mb, mi), &mut rm)?;
            scale(gpu, (c, &mdb, mi), &mut rmd)?;
            let at = at_base(
                base,
                counts,
                (part(&at_u, 0, d * m), vb),
                (part(&rm, 0, m * m), part(&rmd, 0, m * m), part(&rm, 0, 0)),
            );
            let mut rows_of = Scaled {
                c,
                bars: (base.y_bar.host(), base.ys_bar.host()),
                m,
                count,
                dots: None,
            };
            couplings_walk(
                gpu,
                class,
                counts,
                blocks,
                (inputs, weight),
                bras,
                (batch, 0.0),
                (
                    Some((&at, Some(part(&base_matrices, 0, base_len)))),
                    Some(&mut rows_of),
                ),
                bars,
                pair_bars,
                (&mut *lambda, frozen),
                (None, false),
                (&mut *host, &mut *host_info),
                &mut work,
                info,
            )?;
        }
    }

    // The span bar's derivative in V and σ at fixed R = Ū Uᵀ (the module's
    // "The kept span's rotation"), at the base walk's multipliers: Ū's
    // rows `Vᵀ Ū = Vᵀ K U (M + Mᵀ) + Σ_rows (Vᵀ b) ȳᵀ` over the ket's rows
    // and each bra's, then `Ẏ = V_n [(E_nn Ψ − Ψ E_kk − Θ R_kk) ⊘ Γ] V_kᵀ +
    // V_n Ψ Θᵀ V_nᵀ − V_k Θᵀ Ψ V_kᵀ`, onto S̄ as U M_Δ Uᵀ of a walk at U =
    // 1 with nothing else held (no bra: its T̄ is zero).
    {
        let (mut t0, mut rest) = split_at_mut(&mut tiles, d2);
        let (_, mut rest) = split_at_mut(&mut rest, d2);
        let (mut t2, mut rest) = split_at_mut(&mut rest, d2);
        let (mut t3, mut rest) = split_at_mut(&mut rest, d2);
        let (mut dk, mut rest) = split_at_mut(&mut rest, d2);
        let (mut dd, mut rest) = split_at_mut(&mut rest, d2);
        let (mut kk, _) = split_at_mut(&mut rest, d2);
        span_bar_dot(
            gpu,
            class,
            host,
            &sp,
            (vb, ub, part(&vu_bar, 0, d * m)),
            (part(&e, 0, d2), part(&theta, 0, nd * m)),
            [&mut t0, &mut t2, &mut t3, &mut dk, &mut dd, &mut kk],
            &mut rmd,
        )?;
    }
    put_with(gpu, host, &mut vu_bar, |x| {
        x.fill(0.0);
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
            (part(&vu_bar, 0, d2), vb),
            (part(&rm, 0, d2), part(&rmd, 0, d2), part(&rm, 0, 0)),
        )
    };
    let (mut no_bars, mut work) = split_at_mut(&mut work, 0);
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
            Some(&mut Scaled {
                c: 0.0,
                bars: (&[], &[]),
                m: d,
                count,
                dots: None,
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
