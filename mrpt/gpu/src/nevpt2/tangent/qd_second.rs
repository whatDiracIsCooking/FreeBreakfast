//! Builds the second tangent of the state average's outputs along a line.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm::{Parity, rdm3_scratch_len, trans_rdm3};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::first::{Ci, Dual, Point, Rdms, epsilon_down};
use super::qd::{Along, QdOutputs, Stage, qd_outputs, qd_outputs_len};
use super::scratch::{Spare, check};
use super::second::{f_second, integrals_second, own_second, table_second};
use super::terms::{axpby, vv_out};
use crate::functional::Functional;
use crate::integrals::tile_of;
use crate::nevpt2::adjoint::{Field as F, Field, Shape, cut};
use crate::nevpt2::qd_adjoint::{self, off_diagonal, own_len, traces};
use crate::nevpt2::sc_adjoint::transition_len;

/// Each root's own RDMs' second tangents into its block of `rdms_s`, dm2
/// and dm1 dm3's traces, (tu|vw)'s second tangent `eri_s`.
fn roots_second(
    gpu: &GpuResources,
    st: &Stage<'_, '_>,
    dir: &Along<'_>,
    eri_s: Part<'_, f64>,
    rdms_s: &mut PartMut<'_, f64>,
    spare: &mut Spare<'_>,
) -> Status {
    let (a, n, ci) = (st.ci.act, st.n(), st.ci);
    let (a2, a4, a6) = (a * a, a.pow(4), a.pow(6));
    let own = own_len(a);
    let per_electron = st.per_electron();
    for r in 0..n {
        let mut block = part_mut(rdms_s, r * own, own);
        let (mut dm12, mut rest) = split_at_mut(&mut block, a2 + a4);
        let (mut dm3, mut rest) = split_at_mut(&mut rest, a6);
        let (mut f3ca, mut f3ac) = split_at_mut(&mut rest, a6);
        own_second(
            gpu,
            ci,
            Dual {
                value: st.c(r),
                dot: dir.c(r),
            },
            Dual {
                value: st.eri,
                dot: dir.eri_t,
            },
            eri_s,
            Rdms {
                dm3: &mut dm3,
                f3ca: &mut f3ca,
                f3ac: &mut f3ac,
            },
            spare,
        )?;
        traces(
            gpu,
            (a, per_electron),
            st.delta,
            part(&dm3, 0, a6),
            &mut dm12,
            &mut spare.work,
        )?;
    }
    Ok(())
}

/// Each ordered pair's transition RDMs' second tangents into its block of
/// `rdms_s`.
fn pairs_second(
    gpu: &GpuResources,
    st: &Stage<'_, '_>,
    dir: &Along<'_>,
    rdms_s: &mut PartMut<'_, f64>,
    spare: &mut Spare<'_>,
) -> Status {
    let (a, n, n_det) = (st.ci.act, st.n(), st.n_det);
    let (a2, a4, a6) = (a * a, a.pow(4), a.pow(6));
    let (own, pair) = (own_len(a), transition_len(a));
    let sets = st.ci.sets();
    let per_electron = st.per_electron();
    // Each ordered pair's transition RDMs: (I, J), I < J, twice the
    // bra/ket build at (ċ_I, ċ_J); (J, I) its reversal; the traces of
    // either.
    for (p, (bra, ket)) in off_diagonal(n).enumerate() {
        let (before, mut from_p) = split_at_mut(rdms_s, n * own + p * pair);
        let mut block = part_mut(&mut from_p, 0, pair);
        let (mut dm12, mut dm3) = split_at_mut(&mut block, a2 + a4);
        let mut dm3 = part_mut(&mut dm3, 0, a6);
        if bra > ket {
            let from = part(&before, n * own + st.mirror(bra, ket) * pair + a2 + a4, a6);
            let mut tmp = part_mut(&mut spare.more, 0, a6);
            qd_adjoint::reversed(gpu, a, &from, &mut tmp, &mut dm3)?;
        } else {
            let (mut e1, _) = split_at_mut(&mut spare.more, a6);
            let (mut j1, mut j2) = split_at_mut(&mut spare.junk, a2);
            trans_rdm3(
                gpu,
                sets,
                (&dir.c(bra), &dir.c(ket)),
                (Parity::None, Parity::None),
                (&mut j1, &mut j2, &mut e1),
                &mut tile_of(st.f.tile_bytes, &mut spare.work, n_det, |w| {
                    rdm3_scratch_len(a, n_det, w, Parity::None)
                }),
            )?;
            axpby(gpu, 2.0, &e1, 0.0, &mut dm3)?;
        }
        traces(
            gpu,
            (a, per_electron),
            st.delta,
            part(&dm3, 0, a6),
            &mut dm12,
            &mut spare.work,
        )?;
    }
    Ok(())
}

/// The shared RDMs' second tangents into their runs of `runs`: zero, as
/// the value's, and γ̈_SA in dm1, from the roots' dm1 second tangents in
/// `rdms_s` and, with `w_dot`, the direction's ẇ over their first.
fn gamma_second(
    gpu: &GpuResources,
    st: &Stage<'_, '_>,
    w_dot: Option<&[f64]>,
    rdms_s: &PartMut<'_, f64>,
    runs: &mut [PartMut<'_, f64>],
) -> Status {
    let a = st.ci.act;
    let (a2, own) = (a * a, own_len(a));
    let stream = gpu.stream();
    for field in [F::Dm2, F::Dm3, F::F3ca, F::F3ac] {
        stream.zero(&mut runs[field as usize])?;
    }
    let square = Block::whole(&[a, a]);
    let gamma = &mut runs[F::Dm1 as usize];
    stream.zero(gamma)?;
    for (r, &w) in st.weights.iter().enumerate() {
        let at = part(rdms_s, r * own, a2);
        permute(gpu, w, (&at, &square), 1.0, (gamma, &square))?;
        if let Some(w_dot) = w_dot {
            let dot = part(&st.rdms, r * own, a2);
            let twice = 2.0 * w_dot[r];
            permute(gpu, twice, (&dot, &square), 1.0, (gamma, &square))?;
        }
    }
    Ok(())
}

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
    reason = "its callers are outside this file group"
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
    let ci = Ci {
        alpha,
        beta,
        act: a,
        n_det32,
        tile_bytes: f.tile_bytes,
    };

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
        let st = Stage {
            f,
            weights,
            vectors: part(vectors, 0, vectors.len()),
            n_det,
            ci,
            uniform: false,
            eri: get(F::Eri),
            delta: get(F::DeltaA),
            rdms: first.qd.rdms,
        };
        let bd = part(&b_dot, k * bq, bq);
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
        let dir = Along {
            c_dot: part(&c_dot, k * n * n_det, n * n_det),
            n_det,
            eri_t: along(F::Eri),
        };
        roots_second(gpu, &st, &dir, eri_s, &mut rdms_s, &mut spare)?;
        pairs_second(gpu, &st, &dir, &mut rdms_s, &mut spare)?;
        let w_dot = w_dot.map(|w| &w[k * n..]);
        gamma_second(gpu, &st, w_dot, &rdms_s, &mut runs)?;
        table_second(gpu, point, &along, &mut runs, false, &mut spare.work)?;
        vv_out(gpu, &s, &bd, &mut vv_dot)?;
        let work = &mut spare.work;
        f_second(gpu, point, &along, &vv_dot, &runs, &mut f_s, work)?;
        epsilons.push(epsilon_down(gpu, &s, &runs, host)?);
    }

    let seconds: &'s _ = seconds;
    Ok(epsilons
        .into_iter()
        .enumerate()
        .map(|(k, epsilon)| qd_outputs(&s, f, seconds, k * len, n, false, epsilon))
        .collect())
}
