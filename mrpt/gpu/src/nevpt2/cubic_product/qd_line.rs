//! Holds a QD state's second line tangent: one body over SC-QD's or
//! PC-QD's pair walks, its scratch and the root sets' kept bars.

use std::ops::DerefMut;

use fb_ci::rdm::Parity;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::line::{WEIGHTS, inner_product};
use super::qd_sc::QD_WHO;
#[cfg(doc)]
use super::qd_sc::qd_sc_cubic_product;
use crate::nevpt2::adjoint::{Functional, read, symmetrize};
use crate::nevpt2::hessian_product::{
    qd_adjoint_tangent, qd_adjoint_tangent_scratch, qd_orthonormal, source_tangent,
};
use crate::nevpt2::qd_adjoint::{self, Handoff, QdAdjoint, QdBuilt, off_diagonal};
use crate::nevpt2::sc_adjoint::{EnergyBars, transition_len};
use crate::nevpt2::tangent::{qd_builders_second, qd_builders_tangent, qd_outputs_len};
use crate::nevpt2::zc;

/// The odd five-point stencil's rungs and weights, exact through degree
/// four: f′(0) = Σ_k w_k [f(k t) − f(−k t)] / t.
const ODD: [(f64, f64); 2] = [(1.0, 2.0 / 3.0), (2.0, -1.0 / 12.0)];

/// [`qd_sc_cubic_product`]'s held head over `n` roots of `n_det`: the
/// builders' value and two tangents, the base adjoint's bars and its
/// tangent's, the adjoint and its first tangent, the bars' Taylor line
/// (Ē, Ė and Ë, each with every ordered pair's transition bars) and one
/// pair's combination, the shifted inputs, one pass's adjoint, z's rung,
/// two sinks and the roots' overlaps.
fn qd_held_len(f: &Functional, n: usize, n_det: usize) -> usize {
    let (m, q, a) = (f.n_mo(), f.counts.aux, f.counts.act);
    let (m2, bq, ny) = (m * m, q * m * m, n * n_det);
    let bars = qd_adjoint::arrays_len(f, n).1;
    let pairs = n * n.saturating_sub(1) * transition_len(a);
    3 * qd_outputs_len(f, n)
        + 5 * bars
        + 3 * pairs
        + transition_len(a)
        + 4 * (m2 + bq + ny)
        + 3 * m2
        + a * a
        + 4 * n * n
        + 1
}

/// The `(device, pinned, host work)` doubles of the QD line's scratch at
/// `f`'s shape over `roots` roots and the sigma `sigma` lays out: its held
/// head beside the most of [`qd_adjoint_tangent_scratch`]'s at the pair
/// walks' `walks`, the bars' second tangent's `second`, the builders'
/// second tangent's ([`Functional::tangent_scratch`]), a seeded pass's and
/// Φ^SA's at the roots ([`zc::adjoint_scratch`]), which take the rest in
/// turn; the host end the most of theirs, and the host work Φ^SA's.
pub(super) fn qd_line_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    roots: usize,
    walks: (usize, usize),
    (sd, sp): (usize, usize),
) -> Result<(usize, usize, usize)> {
    let n_det = sigma.dim(fb_ci::sigma::Layout::Full);
    let (td, tp) = qd_adjoint_tangent_scratch(f, roots, n_det, walks)?;
    let (bd, bp) = f.tangent_scratch(n_det)?;
    let (pd, pp) = qd_adjoint::adjoint_scratch(f, n_det, (0, 0))?;
    let zc = zc::adjoint_scratch(f, roots, sigma);
    Ok((
        qd_held_len(f, roots, n_det) + td.max(sd).max(bd).max(pd).max(zc.0),
        tp.max(sp).max(bp).max(pp).max(zc.1),
        zc.2,
    ))
}

/// What a pair walk writes: the root sets' bars, Λ and its frozen offset,
/// every ordered pair's transition bars' hand-off, the host end and the
/// scratch.
pub(super) struct QdRoom<'r, 'b, 'l, 't, 's, H> {
    pub(super) sets: &'r mut [EnergyBars<'b>],
    pub(super) lambda: &'r mut PartMut<'l, f64>,
    pub(super) frozen: usize,
    pub(super) transition: &'r mut Handoff<'t>,
    pub(super) host: &'r mut Option<H>,
    pub(super) scratch: &'r mut PartMut<'s, f64>,
}

/// The QD second line tangent's one body over the pair walks `walks` (the
/// module's "A QD state"): the pair walk backwards, its second order along
/// the line and the bars' second tangent along the builders' first and
/// second tangents onto zeroed sets and Λ̈, each handed every ordered
/// pair's transition bars' hand-off, which keeps them. It returns
/// [`qd_adjoint()`](crate::nevpt2::qd_adjoint::qd_adjoint)'s result, Φ^SA, the
/// second order's along the line and the bars' second tangent's; `who`
/// names the product in its errors.
#[expect(
    clippy::too_many_arguments,
    reason = "the public products', and the walks"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the first tangents with the bars kept, Φ^SA's, the bars' second tangent, the passes, and X and A, in order"
)]
#[expect(
    clippy::type_complexity,
    reason = "the three walks' closures, their arguments spelled out once"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "the bars' sets' lengths and orbital energies' bars, a few doubles a set and orbital"
)]
#[track_caller]
pub(super) fn qd_line_product<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, T, R, S>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (weights, vectors): (&[f64], Part<'_, f64>),
    (z, who): (Part<'_, f64>, &str),
    line: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
    product: &mut impl DeviceSliceMut<f64>,
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut impl DeviceSliceMut<f64>,
    (walk, mut hvp, second): (
        impl FnOnce(
            &QdBuilt<'_>,
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Handoff<'_>,
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
        impl FnMut(
            &QdBuilt<'_>,
            &QdBuilt<'_>,
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Handoff<'_>,
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<R>,
        impl FnOnce(
            &QdBuilt<'_>,
            (&QdBuilt<'_>, &QdBuilt<'_>),
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Handoff<'_>,
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<S>,
    ),
) -> Result<(QdAdjoint<T>, f64, Vec<f64>, R, S)> {
    let (m, q, a, n) = (f.n_mo(), f.counts.aux, f.counts.act, weights.len());
    let (m2, bq, ny) = (m * m, q * m * m, vectors.len());
    let n_det = ny / n;
    let held = qd_held_len(f, n, n_det);
    if scratch.len() < held {
        return Err(Error::config(format!(
            "{who}: the scratch is {} doubles, under the {held} its head holds",
            scratch.len()
        )));
    }
    let (h_dot, b_dot, c_dot, w_dot) = line;
    // ẇ = 0 is no weight slot: the fixed-weight path, bitwise.
    let w_dot = w_dot.filter(|d| d.iter().any(|&x| x != 0.0));
    // How far the line moves each weight, max_r |ẇ_r| / w_r, so every
    // stencil point's weights stay an average (ẇ sums to 0).
    let moved = w_dot.map_or(&[][..], |d| d).iter().zip(weights).try_fold(
        0.0_f64,
        |most, (&d, &w)| match d {
            0.0 => Ok(most),
            _ if w > 0.0 => Ok(most.max(d.abs() / w)),
            _ => Err(Error::config(format!(
                "{who}: the weight slot moves a weight of {w}, which the line would take \
                 negative"
            ))),
        },
    )?;
    // The weights at s along the line, w + s ẇ.
    let weights_at = |at: f64| -> Vec<f64> {
        match w_dot {
            Some(d) => weights.iter().zip(d).map(|(w, d)| w + at * d).collect(),
            None => weights.to_vec(),
        }
    };
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let blas = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "{who}: {what} of {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let (n32, d32, y32, mi, bqi) = (
        blas("n", n)?,
        blas("n_det", n_det)?,
        blas("n n_det", ny)?,
        blas("n_mo²", m2)?,
        blas("n_aux n_mo²", bq)?,
    );
    let stream = gpu.stream();
    let (outputs, (arrays, bars_len)) = (qd_outputs_len(f, n), qd_adjoint::arrays_len(f, n));
    let (tl, pairs) = (transition_len(a), n * (n - 1));

    let (mut value, mut rest) = split_at_mut(scratch, outputs);
    let (mut tangents, mut rest) = split_at_mut(&mut rest, 2 * outputs);
    let (mut bars, mut rest) = split_at_mut(&mut rest, bars_len);
    let (mut bar_dot, mut rest) = split_at_mut(&mut rest, bars_len);
    let (mut h_bar, mut rest) = split_at_mut(&mut rest, m2);
    let (mut lambda, mut rest) = split_at_mut(&mut rest, bq);
    let (mut y, mut rest) = split_at_mut(&mut rest, ny);
    let (mut h_t, mut rest) = split_at_mut(&mut rest, m2);
    let (mut lambda_t, mut rest) = split_at_mut(&mut rest, bq);
    let (mut y_t, mut rest) = split_at_mut(&mut rest, ny);
    let (mut e0, mut rest) = split_at_mut(&mut rest, bars_len);
    let (mut e1, mut rest) = split_at_mut(&mut rest, bars_len);
    let (mut e2, mut rest) = split_at_mut(&mut rest, bars_len);
    let (mut p0, mut rest) = split_at_mut(&mut rest, pairs * tl);
    let (mut p1, mut rest) = split_at_mut(&mut rest, pairs * tl);
    let (mut p2, mut rest) = split_at_mut(&mut rest, pairs * tl);
    let (mut one_pair, mut rest) = split_at_mut(&mut rest, tl);
    let (mut h_s, mut rest) = split_at_mut(&mut rest, m2);
    let (mut b_s, mut rest) = split_at_mut(&mut rest, bq);
    let (mut c_s, mut rest) = split_at_mut(&mut rest, ny);
    let (mut h_p, mut rest) = split_at_mut(&mut rest, m2);
    let (mut lambda_p, mut rest) = split_at_mut(&mut rest, bq);
    let (mut y_p, mut rest) = split_at_mut(&mut rest, ny);
    let (mut z_s, mut rest) = split_at_mut(&mut rest, m2);
    let (mut sink, mut rest) = split_at_mut(&mut rest, m2);
    let (mut w_act, mut rest) = split_at_mut(&mut rest, a * a);
    let (mut gram, mut rest) = split_at_mut(&mut rest, 4 * n * n);
    let (mut dot, mut work_d) = split_at_mut(&mut rest, 1);
    let mut inner = |x: &Part<'_, f64>, v: &Part<'_, f64>, len: i32, host: &mut Option<H>| {
        inner_product(gpu, (x, v, len), &mut dot, host)
    };

    qd_orthonormal(gpu, &vectors, (n32, d32), &mut gram, host, who)?;
    let (whole_m, whole_b, whole_c) = (
        Block::whole(&[m2]),
        Block::whole(&[bq]),
        Block::whole(&[ny]),
    );

    // E[W]'s adjoint and its first tangent along the line, the walk's bars
    // Ē and the line's Ė, and every ordered pair's transition bars of
    // each, kept as they are handed over.
    let mut lens: Vec<[usize; 12]> = Vec::new();
    let (mut host0, mut host1) = (Vec::new(), Vec::new());
    let (adjoint, mut reports, _) = qd_adjoint_tangent(
        gpu,
        f,
        weights,
        (h_mo, b_mo),
        strings,
        &vectors,
        (h_dot, b_dot, c_dot, w_dot),
        (
            |qd: &QdBuilt<'_>,
             sets: &mut [EnergyBars<'_>],
             lambda: (&mut PartMut<'_, f64>, usize),
             transition: &mut Handoff<'_>,
             host: &mut Option<H>,
             scratch: &mut PartMut<'_, f64>| {
                let mut kept = |bra: usize, ket: usize, got: [Part<'_, f64>; 3]| -> Status {
                    keep_transition(gpu, (n, bra, ket), got, &mut p0)?;
                    transition(bra, ket, got)
                };
                let walked = walk(qd, sets, lambda, &mut kept, host, scratch)?;
                lens = keep_sets(gpu, sets, &mut e0, &mut host0)?;
                Ok(walked)
            },
            |x: &QdBuilt<'_>,
             along: &QdBuilt<'_>,
             sets: &mut [EnergyBars<'_>],
             lambda: (&mut PartMut<'_, f64>, usize),
             transition: &mut Handoff<'_>,
             host: &mut Option<H>,
             scratch: &mut PartMut<'_, f64>| {
                let mut kept = |bra: usize, ket: usize, got: [Part<'_, f64>; 3]| -> Status {
                    keep_transition(gpu, (n, bra, ket), got, &mut p1)?;
                    transition(bra, ket, got)
                };
                let got = hvp(x, along, sets, lambda, &mut kept, host, scratch)?;
                keep_sets(gpu, sets, &mut e1, &mut host1)?;
                Ok(got)
            },
        ),
        (
            &mut value,
            &mut part_mut(&mut tangents, 0, outputs),
            &mut bars,
            &mut bar_dot,
        ),
        (&mut h_bar, &mut lambda, &mut y),
        (&mut h_t, &mut lambda_t, &mut y_t),
        host,
        &mut work_d,
    )?;
    let report = reports
        .pop()
        .ok_or_else(|| Error::config(format!("{who}: the line took no walk")))?;

    // The step: the power of two nearest an eighth of the smallest of
    // ‖h‖ / ‖ḣ‖, ‖B‖ / ‖Ḃ‖, ‖C‖ / ‖Ċ‖ and w_r / |ẇ_r|.
    let step = {
        let mut ratio = |d: &Part<'_, f64>, x: &Part<'_, f64>, len: i32| -> Result<f64> {
            let dd = inner(d, d, len, host)?;
            Ok(match dd {
                0.0 => 0.0,
                _ => (dd / inner(x, x, len, host)?).sqrt(),
            })
        };
        let r = ratio(&h_dot, &h_mo, mi)?
            .max(ratio(&b_dot, &b_mo, bqi)?)
            .max(ratio(&c_dot, &vectors, y32)?)
            .max(moved);
        (r > 0.0).then(|| (1.0 / (8.0 * r)).log2().round().exp2())
    };
    // The inputs at s along the line.
    let shift = |at: f64, to: [&mut PartMut<'_, f64>; 3]| -> Status {
        let [h, b, c] = to;
        moved_onto(gpu, at, (&h_mo, &h_dot), h)?;
        moved_onto(gpu, at, (&b_mo, &b_dot), b)?;
        moved_onto(gpu, at, (&vectors, &c_dot), c)
    };

    // Φ^SA's adjoint onto E[W]'s, and its first tangent onto theirs by the
    // odd stencil over the rungs, z at each rung's weight.
    let phi = zc::adjoint(
        gpu,
        f,
        (h_mo, b_mo),
        (&mut *sigma, strings),
        (weights, vectors),
        z,
        (&mut h_bar, &mut lambda, &mut y, &mut w_act),
        (&mut *host, &mut *work),
        &mut work_d,
    )?;
    if let Some(t) = step {
        for (k, weight) in ODD {
            for sign in [1.0, -1.0] {
                let at = sign * k * t;
                shift(at, [&mut h_s, &mut b_s, &mut c_s])?;
                stream.zero(&mut z_s)?;
                permute(
                    gpu,
                    sign * weight / t,
                    (&z, &whole_m),
                    0.0,
                    (&mut z_s, &whole_m),
                )?;
                zc::adjoint(
                    gpu,
                    f,
                    (h_mo, part(&b_s, 0, bq)),
                    (&mut *sigma, strings),
                    (&weights_at(at), part(&c_s, 0, ny)),
                    part(&z_s, 0, m2),
                    (&mut sink, &mut lambda_t, &mut y_t, &mut w_act),
                    (&mut *host, &mut *work),
                    &mut work_d,
                )?;
            }
        }
    }

    // Ë along the line: the builders' first and second tangents, then the
    // pair walks' bars' second tangent onto a zeroed set laid as Ē's, its
    // blocks' onto Λ̈ symmetrized, each pair's transition bars kept.
    let (mut h_out, mut rest) = split_at_mut(product, m2);
    let (mut lambda_out, mut rest) = split_at_mut(&mut rest, bq);
    let (mut y_out, mut rest) = split_at_mut(&mut rest, ny);
    let (mut x_out, mut a_out) = split_at_mut(&mut rest, m2);
    stream.zero(&mut lambda_out)?;
    stream.zero(&mut e2)?;
    let mut host2: EnergyHost = lens
        .iter()
        .map(|l| (vec![0.0; l[10]], vec![0.0; l[11]]))
        .collect();
    let empty = {
        let (mut first_set, mut second_set) = split_at_mut(&mut tangents, outputs);
        let (v, firsts) = qd_builders_tangent(
            gpu,
            f,
            weights,
            (h_mo, b_mo),
            strings,
            &vectors,
            (h_dot, b_dot, c_dot),
            w_dot,
            (&mut value, &mut first_set),
            host,
            &mut work_d,
        )?;
        let seconds = qd_builders_second(
            gpu,
            f,
            weights,
            b_mo,
            strings,
            &vectors,
            (b_dot, c_dot),
            w_dot,
            (&v, &firsts),
            &mut second_set,
            host,
            &mut work_d,
        )?;
        let runs: Vec<usize> = lens.iter().flat_map(|l| l[..10].to_vec()).collect();
        let mut hosts = host2.iter_mut();
        fb_mcscf::cut(
            part_mut(&mut e2, 0, bars_len),
            &runs,
            Vec::new(),
            |runs: &mut [PartMut<'_, f64>]| {
                let mut sets: Vec<EnergyBars<'_>> = runs
                    .chunks_mut(10)
                    .zip(&mut hosts)
                    .map(|(r, (core, virt))| {
                        let [h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac] =
                            <&mut [PartMut<'_, f64>; 10]>::try_from(r)
                                .map_err(|_| {
                                    Error::config(format!("{who}: a set is not ten fields"))
                                })?
                                .each_mut()
                                .map(|x| {
                                    let len = x.len();
                                    part_mut(x, 0, len)
                                });
                        Ok(EnergyBars {
                            h1e,
                            h2e,
                            h1e_v_sr: sr,
                            h1e_v_si: si,
                            h1e_v_sir: sir,
                            dm1,
                            dm2,
                            dm3,
                            f3ca,
                            f3ac,
                            e_core: core,
                            e_virt: virt,
                        })
                    })
                    .collect::<Result<_>>()?;
                let mut kept = |bra: usize, ket: usize, got: [Part<'_, f64>; 3]| -> Status {
                    keep_transition(gpu, (n, bra, ket), got, &mut p2)
                };
                second(
                    &v.qd,
                    (&firsts[0].qd, &seconds[0].qd),
                    &mut sets,
                    (&mut lambda_out, 0),
                    &mut kept,
                    host,
                    &mut work_d,
                )
            },
        )?
    };
    symmetrize(gpu, &mut lambda_out, (m, q), &mut work_d, f.tile_bytes)?;

    // The passes along the line at the bars' Taylor line, each pair's
    // transition bars handed over at it, and Φ^SA's at z by the rung's
    // weight, onto ḧ̄, Λ̈ and Ÿ, at the weights there; p̈ the same stencil
    // over p_r = ⟨γ̄_SA + 𝒲, γ_r⟩, γ_r the pass's own at the rung.
    stream.zero(&mut h_out)?;
    stream.zero(&mut y_out)?;
    let mut p_ddot = vec![0.0; n];
    if let Some(t) = step {
        let rungs = WEIGHTS.iter().enumerate().flat_map(|(k, &w)| {
            let at = (k + 1) as f64 * t;
            [(at, w / (at * at)), (-at, w / (at * at))]
        });
        let centre: f64 = WEIGHTS
            .iter()
            .enumerate()
            .map(|(k, &w)| -2.0 * w / ((k + 1) as f64 * t).powi(2))
            .sum();
        for (at, weight) in std::iter::once((0.0, centre)).chain(rungs) {
            shift(at, [&mut h_s, &mut b_s, &mut c_s])?;
            let scales = [1.0, at, 0.5 * at * at];
            let (stores, kept, hosts) =
                ([&e0, &e1, &e2], [&p0, &p1, &p2], [&host0, &host1, &host2]);
            let one = &mut one_pair;
            let weights_s = weights_at(at);
            let mut gammas = Vec::new();
            let pass = qd_adjoint::qd_adjoint(
                gpu,
                f,
                &weights_s,
                (part(&h_s, 0, m2), part(&b_s, 0, bq)),
                strings,
                (&c_s, Parity::None),
                |qd: &QdBuilt<'_>,
                 sets: &mut [EnergyBars<'_>],
                 _: (&mut PartMut<'_, f64>, usize),
                 transition: &mut Handoff<'_>,
                 host: &mut Option<H>,
                 _: &mut PartMut<'_, f64>| {
                    let pairs = qd.pairs();
                    gammas = (0..n)
                        .map(|r| read(gpu, host, &pairs[r * n + r].dm1))
                        .collect::<Result<_>>()?;
                    seed_sets(gpu, (stores, scales, hosts), sets)?;
                    for (k, (bra, ket)) in off_diagonal(n).enumerate() {
                        let whole = Block::whole(&[tl]);
                        let mut beta = 0.0;
                        for (from, &scale) in kept.iter().zip(&scales) {
                            if scale != 0.0 {
                                permute(
                                    gpu,
                                    scale,
                                    (&part(*from, k * tl, tl), &whole),
                                    beta,
                                    (&mut *one, &whole),
                                )?;
                                beta = 1.0;
                            }
                        }
                        transition(
                            bra,
                            ket,
                            [
                                part(&*one, 0, a * a),
                                part(&*one, a * a, a.pow(4)),
                                part(&*one, a * a + a.pow(4), a.pow(6)),
                            ],
                        )?;
                    }
                    Ok(())
                },
                (&mut part_mut(&mut value, 0, arrays), &mut bars),
                (&mut h_p, &mut lambda_p, &mut y_p),
                host,
                &mut work_d,
            )?;
            permute(gpu, weight, (&h_p, &whole_m), 1.0, (&mut h_out, &whole_m))?;
            permute(
                gpu,
                weight,
                (&lambda_p, &whole_b),
                1.0,
                (&mut lambda_out, &whole_b),
            )?;
            permute(gpu, weight, (&y_p, &whole_c), 1.0, (&mut y_out, &whole_c))?;
            stream.zero(&mut z_s)?;
            permute(gpu, weight, (&z, &whole_m), 0.0, (&mut z_s, &whole_m))?;
            zc::adjoint(
                gpu,
                f,
                (h_mo, part(&b_s, 0, bq)),
                (&mut *sigma, strings),
                (&weights_s, part(&c_s, 0, ny)),
                part(&z_s, 0, m2),
                (&mut sink, &mut lambda_out, &mut y_out, &mut w_act),
                (&mut *host, &mut *work),
                &mut work_d,
            )?;
            // 𝒲 at z by the rung's weight: its share of p̈ is weighted.
            let w_now = read(gpu, host, &w_act)?;
            for ((p, bar), gamma) in p_ddot.iter_mut().zip(&pass.weight_bars).zip(&gammas) {
                let along: f64 = w_now.iter().zip(gamma).map(|(x, g)| x * g).sum();
                *p += weight * bar + along;
            }
        }
    }

    // Ẍ and Ä: the source tangent at the first tangents doubled.
    permute(gpu, 2.0, (&h_t, &whole_m), 0.0, (&mut h_p, &whole_m))?;
    permute(
        gpu,
        2.0,
        (&lambda_t, &whole_b),
        0.0,
        (&mut lambda_p, &whole_b),
    )?;
    source_tangent(
        gpu,
        f,
        (h_mo, b_mo),
        (part(&h_p, 0, m2), part(&lambda_p, 0, bq)),
        (h_dot, b_dot),
        (part(&h_out, 0, m2), part(&lambda_out, 0, bq)),
        (&mut x_out, &mut a_out),
    )?;
    Ok((adjoint, phi, p_ddot, report, empty))
}

/// One ordered pair's transition bars `got` (dm1, dm2, dm3) of `n` roots
/// into its run of `store`, the pairs in [`off_diagonal`]'s order.
fn keep_transition(
    gpu: &GpuResources,
    (n, bra, ket): (usize, usize, usize),
    got: [Part<'_, f64>; 3],
    store: &mut PartMut<'_, f64>,
) -> Status {
    let len: usize = got.iter().map(DeviceSlice::len).sum();
    let mut at = (bra * (n - 1) + ket - usize::from(ket > bra)) * len;
    for g in got {
        gpu.stream()
            .copy_device(&mut part_mut(store, at, g.len()), &g)?;
        at += g.len();
    }
    Ok(())
}

/// A set's ten device fields, in [`EnergyBars`]' order.
fn fields<'s>(b: &'s EnergyBars<'_>) -> [&'s PartMut<'s, f64>; 10] {
    [
        &b.h1e,
        &b.h2e,
        &b.h1e_v_sr,
        &b.h1e_v_si,
        &b.h1e_v_sir,
        &b.dm1,
        &b.dm2,
        &b.dm3,
        &b.f3ca,
        &b.f3ac,
    ]
}

/// Each kept set's orbital energies' bars, ε_core's and ε_virt's.
type EnergyHost = Vec<(Vec<f64>, Vec<f64>)>;

/// The walk's bars `sets` into `store`, set after set and field after
/// field, their orbital energies' into `host`; it returns each set's
/// field lengths and its orbital energies' two.
///
/// # Errors
/// `InvalidConfig` for sets past `store`; a copy's failure.
fn keep_sets(
    gpu: &GpuResources,
    sets: &[EnergyBars<'_>],
    store: &mut PartMut<'_, f64>,
    host: &mut EnergyHost,
) -> Result<Vec<[usize; 12]>> {
    host.clear();
    let mut at = 0;
    #[expect(
        clippy::disallowed_methods,
        reason = "twelve lengths and the orbital energies' bars a set"
    )]
    let mut lens = Vec::with_capacity(sets.len());
    for set in sets {
        let mut len = [0; 12];
        for (k, from) in fields(set).into_iter().enumerate() {
            len[k] = from.len();
            if at + from.len() > store.len() {
                return Err(Error::config(format!(
                    "{QD_WHO}: the walk's bars are past the {} doubles held for them",
                    store.len()
                )));
            }
            if !from.is_empty() {
                gpu.stream().copy_device(
                    &mut part_mut(store, at, from.len()),
                    &part(from, 0, from.len()),
                )?;
            }
            at += from.len();
        }
        (len[10], len[11]) = (set.e_core.len(), set.e_virt.len());
        host.push((set.e_core.to_vec(), set.e_virt.to_vec()));
        lens.push(len);
    }
    Ok(lens)
}

/// The walk's bars `sets` seeded with Σ_k c_k E_k over the stores
/// [`keep_sets`] wrote, their scales and orbital energies' bars, a store of
/// zero scale skipped.
fn seed_sets(
    gpu: &GpuResources,
    (stores, scales, hosts): ([&PartMut<'_, f64>; 3], [f64; 3], [&EnergyHost; 3]),
    sets: &mut [EnergyBars<'_>],
) -> Status {
    let mut at = 0;
    for (r, set) in sets.iter_mut().enumerate() {
        let into = [
            &mut set.h1e,
            &mut set.h2e,
            &mut set.h1e_v_sr,
            &mut set.h1e_v_si,
            &mut set.h1e_v_sir,
            &mut set.dm1,
            &mut set.dm2,
            &mut set.dm3,
            &mut set.f3ca,
            &mut set.f3ac,
        ];
        for into in into {
            let len = into.len();
            if len == 0 {
                continue;
            }
            let whole = Block::whole(&[len]);
            let mut beta = 0.0;
            for (store, &scale) in stores.iter().zip(&scales) {
                if scale != 0.0 {
                    permute(
                        gpu,
                        scale,
                        (&part(*store, at, len), &whole),
                        beta,
                        (&mut *into, &whole),
                    )?;
                    beta = 1.0;
                }
            }
            at += len;
        }
        for (i, e) in set.e_core.iter_mut().enumerate() {
            *e = (0..3).map(|k| scales[k] * hosts[k][r].0[i]).sum();
        }
        for (i, e) in set.e_virt.iter_mut().enumerate() {
            *e = (0..3).map(|k| scales[k] * hosts[k][r].1[i]).sum();
        }
    }
    Ok(())
}

/// `to = from + at along`, all of `from`'s length.
fn moved_onto(
    gpu: &GpuResources,
    at: f64,
    (from, along): (&Part<'_, f64>, &Part<'_, f64>),
    to: &mut PartMut<'_, f64>,
) -> Status {
    let whole = Block::whole(&[from.len()]);
    gpu.stream().copy_device(to, from)?;
    permute(gpu, at, (along, &whole), 1.0, (to, &whole))
}
