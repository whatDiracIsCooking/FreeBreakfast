//! Builds the second tangent of the state average's outputs along a line.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm::{Parity, rdm3_scratch_len, trans_rdm3};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Result;
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, part, part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::first::{Ci, Dual, Point, Rdms, epsilon_down};
use super::qd::{QdOutputs, qd_outputs, qd_outputs_len};
use super::scratch::{Spare, check};
use super::second::{f_second, integrals_second, own_second, table_second};
use super::terms::{axpby, vv_out};
use crate::nevpt2::adjoint::{Field as F, Field, Functional, Shape, cut, tile_of};
use crate::nevpt2::qd_adjoint::{self, off_diagonal, own_len, traces};
use crate::nevpt2::sc_adjoint::transition_len;

/// Runs [`builders_second`] over a state average (the module's "Over a
/// state average" and "The second tangent along a line").
///
/// `value` and `tangents` are [`qd_builders_tangent`]'s at `weights` over
/// the unit CI vectors `vectors` along its directions, whose Ḃ, every
/// root's ċ_r and, with `w_dot`, ẇ, `b_dot`, `c_dot` and `w_dot` stack as
/// it stacks them. Direction k's second tangent goes into `seconds` at `k`
/// [`qd_outputs_len`], in [`QdOutputs`]' layout ([`QdOutputs::f3s`]
/// `None`), with `scratch` of [`Functional::tangent_scratch`]'s doubles at
/// one root's `n_det` and a host end of its pinned ones. It waits on the
/// stream for each ε, and returns each direction's views.
///
/// # Errors
/// [`builders_second`]'s, and `trans_rdm3`'s and the reversal's.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the tangent is all-electron")]
#[debug_requires(
    eq!(b_dot.len(), tangents.len() * f.counts.aux * f.n_mo() * f.n_mo()),
    "Ḃ is n_aux n_mo² a direction of the tangents'"
)]
#[debug_requires(
    eq!(c_dot.len(), tangents.len() * vectors.len()),
    "ċ is every root's vector a direction of the tangents'"
)]
#[debug_requires(
    eq!(
        w_dot.map_or(tangents.len() * weights.len(), <[f64]>::len),
        tangents.len() * weights.len()
    ),
    "ẇ is one number a root and direction"
)]
#[debug_requires(
    le!(tangents.len() * qd_outputs_len(f, weights.len()), seconds.len()),
    "seconds holds the outputs of every direction"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the point, the directions, the value and its tangents, and the output"
)]
#[expect(
    clippy::too_many_lines,
    reason = "per direction the integrals, the roots', the pairs', γ_SA, the table, f and ε, in order"
)]
#[track_caller]
pub fn qd_builders_second<'s, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    b_mo: Part<'_, f64>,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    vectors: &impl DeviceSlice<f64>,
    (b_dot, c_dot): (Part<'_, f64>, Part<'_, f64>),
    w_dot: Option<&[f64]>,
    (value, tangents): (&QdOutputs<'_>, &[QdOutputs<'_>]),
    seconds: &'s mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<QdOutputs<'s>>> {
    let s = Shape::of(f);
    let (m, q, a, v) = (s.m(), s.q, s.a, s.v);
    let n = weights.len();
    let n_det = alpha.strings().len() * beta.strings().len();
    let n_det32 = check(f, n_det, scratch.len(), host)?;
    let (bq, a2, a4, a6) = (m * m * q, a * a, a.pow(4), a.pow(6));
    let total = f.arrays_len();
    let all = qd_adjoint::arrays_len(f, n).0;
    let f_len = s.cw * s.cw + v * v;
    let len = qd_outputs_len(f, n);
    let (own, pair) = (own_len(a), transition_len(a));
    let per_electron = 1.0 / f.electrons as f64;
    let sets = (alpha, beta);
    let ci = Ci {
        alpha,
        beta,
        act: a,
        n_det32,
        tile_bytes: f.tile_bytes,
    };
    let c = |r: usize| part(vectors, r * n_det, n_det);
    // (I, J)'s place among the ordered pairs, I < J: (J, I)'s mirror.
    let mirror = |bra: usize, ket: usize| ket * (n - 1) + bra - 1;

    let (mut vv, mut rest) = split_at_mut(scratch, q * v * v);
    let (mut vv_dot, mut rest) = split_at_mut(&mut rest, q * v * v);
    let (more, mut rest) = split_at_mut(&mut rest, 3 * a6);
    let (junk, mut rest) = split_at_mut(&mut rest, a2 + a4);
    let (moved, mut rest) = split_at_mut(&mut rest, n_det);
    let (norm, work) = split_at_mut(&mut rest, 1);
    let mut spare = Spare {
        more,
        junk,
        moved,
        norm,
        work,
    };
    vv_out(gpu, &s, &b_mo, &mut vv)?;
    let get = |field: Field| value.shared.built.get(field);
    let point = Point {
        s: &s,
        f,
        get: &get,
        vv: &vv,
    };

    #[expect(
        clippy::disallowed_methods,
        reason = "each direction's ε, a double an inactive orbital"
    )]
    let mut epsilons = Vec::with_capacity(tangents.len());
    for (k, first) in tangents.iter().enumerate() {
        let along = |field: Field| first.shared.built.get(field);
        let rdms_t = first.qd.rdms;
        let bd = part(&b_dot, k * bq, bq);
        let cd = |r: usize| part(&c_dot, (k * n + r) * n_det, n_det);
        let mut chunk = part_mut(seconds, k * len, len);
        let (mut shared_s, mut rest) = split_at_mut(&mut chunk, total);
        let (mut rdms_s, mut rest) = split_at_mut(&mut rest, all - total);
        let mut f_s = part_mut(&mut rest, 0, f_len);
        let mut lens = s.lens().into_iter();
        let mut rest = part_mut(&mut shared_s, 0, total);
        cut!(rest, lens;
            aa, ca, va, cv, vc, cc, ccd, vvd, delta_a, delta_c, h2e_out, eri, dm3, f3ca,
            f3ac, dm2, dm1, d, g, h1e, sr, si_w, sir_w, eps_c, eps_v, si, sir);
        let mut runs = [
            aa, ca, va, cv, vc, cc, ccd, vvd, delta_a, delta_c, h2e_out, eri, dm3, f3ca, f3ac, dm2,
            dm1, d, g, h1e, sr, si_w, sir_w, eps_c, eps_v, si, sir,
        ];

        integrals_second(gpu, &s, along(F::Aa), &mut runs, &mut spare.work)?;
        let eri_s = &runs[F::Eri as usize];
        let eri_s = part(eri_s, 0, eri_s.len());
        // Each root's own RDMs, dm2 and dm1 dm3's traces.
        for r in 0..n {
            let mut block = part_mut(&mut rdms_s, r * own, own);
            let (mut dm12, mut rest) = split_at_mut(&mut block, a2 + a4);
            let (mut dm3, mut rest) = split_at_mut(&mut rest, a6);
            let (mut f3ca, mut f3ac) = split_at_mut(&mut rest, a6);
            own_second(
                gpu,
                ci,
                Dual {
                    value: c(r),
                    dot: cd(r),
                },
                Dual {
                    value: get(F::Eri),
                    dot: along(F::Eri),
                },
                eri_s,
                Rdms {
                    dm3: &mut dm3,
                    f3ca: &mut f3ca,
                    f3ac: &mut f3ac,
                },
                &mut spare,
            )?;
            traces(
                gpu,
                (a, per_electron),
                get(F::DeltaA),
                part(&dm3, 0, a6),
                &mut dm12,
                &mut spare.work,
            )?;
        }
        // Each ordered pair's transition RDMs: (I, J), I < J, twice the
        // bra/ket build at (ċ_I, ċ_J); (J, I) its reversal; the traces of
        // either.
        for (p, (bra, ket)) in off_diagonal(n).enumerate() {
            let (before, mut from_p) = split_at_mut(&mut rdms_s, n * own + p * pair);
            let mut block = part_mut(&mut from_p, 0, pair);
            let (mut dm12, mut dm3) = split_at_mut(&mut block, a2 + a4);
            let mut dm3 = part_mut(&mut dm3, 0, a6);
            if bra > ket {
                let from = part(&before, n * own + mirror(bra, ket) * pair + a2 + a4, a6);
                let mut tmp = part_mut(&mut spare.more, 0, a6);
                qd_adjoint::reversed(gpu, a, &from, &mut tmp, &mut dm3)?;
            } else {
                let (mut e1, _) = split_at_mut(&mut spare.more, a6);
                let (mut j1, mut j2) = split_at_mut(&mut spare.junk, a2);
                trans_rdm3(
                    gpu,
                    sets,
                    (&cd(bra), &cd(ket)),
                    (Parity::None, Parity::None),
                    (&mut j1, &mut j2, &mut e1),
                    &mut tile_of(f.tile_bytes, &mut spare.work, n_det, |w| {
                        rdm3_scratch_len(a, n_det, w, Parity::None)
                    }),
                )?;
                axpby(gpu, 2.0, &e1, 0.0, &mut dm3)?;
            }
            traces(
                gpu,
                (a, per_electron),
                get(F::DeltaA),
                part(&dm3, 0, a6),
                &mut dm12,
                &mut spare.work,
            )?;
        }
        // The shared RDMs: zero, as the value's, and γ̈_SA in dm1.
        {
            let stream = gpu.stream();
            for field in [F::Dm2, F::Dm3, F::F3ca, F::F3ac] {
                stream.zero(&mut runs[field as usize])?;
            }
            let square = Block::whole(&[a, a]);
            let gamma = &mut runs[F::Dm1 as usize];
            stream.zero(gamma)?;
            for (r, &w) in weights.iter().enumerate() {
                let at = part(&rdms_s, r * own, a2);
                permute(gpu, w, (&at, &square), 1.0, (gamma, &square))?;
                if let Some(w_dot) = w_dot {
                    let dot = part(&rdms_t, r * own, a2);
                    let twice = 2.0 * w_dot[k * n + r];
                    permute(gpu, twice, (&dot, &square), 1.0, (gamma, &square))?;
                }
            }
        }
        table_second(gpu, point, &along, &mut runs, false, &mut spare.work)?;
        vv_out(gpu, &s, &bd, &mut vv_dot)?;
        f_second(
            gpu,
            point,
            &along,
            &vv_dot,
            &runs,
            &mut f_s,
            &mut spare.work,
        )?;
        epsilons.push(epsilon_down(gpu, &s, &runs, host)?);
    }

    let seconds: &'s _ = seconds;
    Ok(epsilons
        .into_iter()
        .enumerate()
        .map(|(k, epsilon)| qd_outputs(&s, f, (seconds, k * len, n, false), epsilon))
        .collect())
}
