//! Builds the builders' value and forward tangent over a state average.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm::{Parity, rdm3_scratch_len, trans_rdm3_f3};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Result;
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, part, part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::Outputs;
use super::first::{
    Ci, Dual, Point, Rdms, dm3_tangent, epsilon_down, f_tangent, f_value, integrals_tangent,
    own_tangent, pair_tangent, table_tangent,
};
use super::scratch::{Spare, check};
use super::terms::vv_out;
use crate::intermediates::reversed_f3;
use crate::nevpt2::adjoint::{Built, Field as F, Field, Functional, Shape, cut, tile_of};
use crate::nevpt2::qd_adjoint::{self, QdBuilt, off_diagonal, own_len, traces};
use crate::nevpt2::sc_adjoint::transition_len;

/// Returns the doubles of one set of [`qd_builders_tangent`]'s outputs
/// over `roots` roots, the value's or a direction's.
///
/// They are [`qd_adjoint::arrays_len`]'s arrays (the shared ones, each
/// root's own RDMs, each ordered pair's transition ones), then f^SA's core
/// block, `n_core²`, and its virtual block, `n_virt²`.
///
/// ```
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::qd_adjoint::arrays_len;
/// use fb_mrpt::nevpt2::tangent::qd_outputs_len;
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
///     frozen: 0,
///     electrons: 4,
///     tile_bytes: TILE_BYTES,
/// };
/// assert_eq!(qd_outputs_len(&f, 2), arrays_len(&f, 2).0 + 2 * 2 + 5 * 5);
/// assert_eq!(qd_outputs_len(&f, 1) - f.outputs_len(), arrays_len(&f, 1).0 - f.arrays_len());
/// ```
#[must_use]
pub fn qd_outputs_len(f: &Functional, roots: usize) -> usize {
    let s = Shape::of(f);
    qd_adjoint::arrays_len(f, roots).0 + s.cw * s.cw + s.v * s.v
}

/// The doubles of one set of [`qd_builders_tangent_uniform`]'s outputs
/// over `roots` roots: [`qd_outputs_len`]'s, then each ordered pair's
/// transition f3ca and f3ac, `2 n_act⁶` a pair.
///
/// ```
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::tangent::{qd_outputs_len, qd_uniform_outputs_len};
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
///     frozen: 0,
///     electrons: 4,
///     tile_bytes: TILE_BYTES,
/// };
/// assert_eq!(qd_uniform_outputs_len(&f, 3), qd_outputs_len(&f, 3) + 6 * 2 * 4usize.pow(6));
/// assert_eq!(qd_uniform_outputs_len(&f, 1), qd_outputs_len(&f, 1));
/// ```
#[must_use]
pub fn qd_uniform_outputs_len(f: &Functional, roots: usize) -> usize {
    qd_outputs_len(f, roots) + pairs_f3s_len(f, roots)
}

/// Every ordered pair's f3ca and f3ac over `roots` roots.
pub(super) fn pairs_f3s_len(f: &Functional, roots: usize) -> usize {
    roots * roots.saturating_sub(1) * 2 * f.counts.act.pow(6)
}

/// One set of [`qd_builders_tangent`]'s outputs, the value's or a
/// direction's: the shared arrays with f^SA's blocks, and the roots' and
/// the pairs' RDMs.
pub struct QdOutputs<'a> {
    /// The shared arrays, γ_SA in dm1 and ε_SA, f^SA's two blocks, or
    /// their tangents; dm2, dm3, f3ca and f3ac zero, which no walk
    /// reads.
    pub shared: Outputs<'a>,
    /// The same arrays with every root's own RDMs and every ordered pair's
    /// transition ones, [`QdBuilt::pairs`] the walk's inputs, or their
    /// tangents.
    pub qd: QdBuilt<'a>,
    /// The uniform space's every ordered pair's transition f3ca and f3ac,
    /// `n_act⁶` each, pair after pair in [`QdBuilt::pairs`]' order without
    /// its diagonal, or their tangents; `None` from
    /// [`qd_builders_tangent`].
    pub f3s: Option<Part<'a, f64>>,
}

/// The QD views of one set of outputs at `at` of `of` over `roots` roots,
/// with its ε: [`qd_uniform_outputs_len`]'s doubles when `uniform`, else
/// [`qd_outputs_len`]'s.
pub(super) fn qd_outputs<'a>(
    s: &Shape,
    f: &Functional,
    (of, at, roots, uniform): (&'a impl DeviceSlice<f64>, usize, usize, bool),
    epsilon: Vec<f64>,
) -> QdOutputs<'a> {
    let total = f.arrays_len();
    let all = qd_adjoint::arrays_len(f, roots).0;
    let core = s.cw * s.cw;
    QdOutputs {
        shared: Outputs {
            built: Built {
                shape: *s,
                arrays: part(of, at, total),
                epsilon: epsilon.clone(),
            },
            f_core: part(of, at + all, core),
            f_virt: part(of, at + all + core, s.v * s.v),
        },
        qd: QdBuilt {
            built: Built {
                shape: *s,
                arrays: part(of, at, total),
                epsilon,
            },
            rdms: part(of, at + total, all - total),
            roots,
        },
        f3s: uniform.then(|| part(of, at + qd_outputs_len(f, roots), pairs_f3s_len(f, roots))),
    }
}

/// Runs [`builders_tangent`] over a state average (the module's "Over a
/// state average").
///
/// It gives the value of [`qd_adjoint::builders`] at `weights` over the
/// unit CI vectors `vectors` (root r at `[r n_det, (r + 1) n_det)`), with
/// f^SA's blocks, and its tangent along each direction, ḣ and Ḃ as
/// [`builders_tangent`] stacks them, every root's ċ_r at `c_dot + (k n +
/// r) n_det` (the vectors' layout a direction) and, with `w_dot`, the
/// weights' tangent ẇ_r at `w_dot[k n + r]`; with none, the fixed-weight
/// tangent. The value goes into `value` and direction k's tangent into
/// `tangents` at `k` [`qd_outputs_len`], each in [`QdOutputs`]' layout,
/// with `scratch` of [`Functional::tangent_scratch`]'s doubles at one
/// root's `n_det` and a host end of its pinned ones. It waits on the
/// stream for each ε and each ‖ċ_r‖, and returns the value's views and
/// each direction's.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a `scratch` or a host
/// end under [`Functional::tangent_scratch`]'s at one determinant past its
/// held head, or an einsum the lowering refuses; [`qd_adjoint::builders`]',
/// `rdm3`'s and `trans_rdm3`'s; a permute's, a gemm's, a gemv's or a
/// copy's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the tangent is all-electron")]
#[debug_requires(
    eq!(h_dot.len() % (f.n_mo() * f.n_mo()), 0),
    "ḣ is whole n_mo² directions"
)]
#[debug_requires(
    eq!(b_dot.len(), h_dot.len() * f.counts.aux),
    "Ḃ is n_aux n_mo² a direction"
)]
#[debug_requires(
    eq!(c_dot.len() * f.n_mo() * f.n_mo(), h_dot.len() * vectors.len()),
    "ċ is every root's vector a direction"
)]
#[debug_requires(
    eq!(
        w_dot.map_or(h_dot.len() * weights.len(), |w| w.len() * f.n_mo() * f.n_mo()),
        h_dot.len() * weights.len()
    ),
    "ẇ is one number a root and direction"
)]
#[debug_requires(
    le!(qd_outputs_len(f, weights.len()), value.len()),
    "value holds the outputs"
)]
#[debug_requires(
    le!(
        h_dot.len() / (f.n_mo() * f.n_mo()) * qd_outputs_len(f, weights.len()),
        tangents.len()
    ),
    "tangents holds the outputs of every direction"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the QD builders' arguments, the directions and the two outputs"
)]
#[track_caller]
pub fn qd_builders_tangent<'v, 't, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    vectors: &impl DeviceSlice<f64>,
    (h_dot, b_dot, c_dot): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    w_dot: Option<&[f64]>,
    (value, tangents): (
        &'v mut impl DeviceSliceMut<f64>,
        &'t mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(QdOutputs<'v>, Vec<QdOutputs<'t>>)> {
    qd_tangent(
        gpu,
        (f, weights, false),
        (h_mo, b_mo),
        (alpha, beta),
        vectors,
        (h_dot, b_dot, c_dot),
        w_dot,
        (value, tangents),
        host,
        scratch,
    )
}

/// Runs [`qd_builders_tangent`] under the uniform perturber space (the
/// module's "The uniform perturber space").
///
/// It gives its outputs, then every ordered pair's transition f3ca and
/// f3ac, value and tangents, in [`QdOutputs::f3s`], each set of outputs
/// [`qd_uniform_outputs_len`] doubles; direction k's at `k` of them in
/// `tangents`.
///
/// # Errors
/// [`qd_builders_tangent`]'s, and `trans_rdm3_f3`'s and the f3 reversal's.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the tangent is all-electron")]
#[debug_requires(
    eq!(h_dot.len() % (f.n_mo() * f.n_mo()), 0),
    "ḣ is whole n_mo² directions"
)]
#[debug_requires(
    eq!(b_dot.len(), h_dot.len() * f.counts.aux),
    "Ḃ is n_aux n_mo² a direction"
)]
#[debug_requires(
    eq!(c_dot.len() * f.n_mo() * f.n_mo(), h_dot.len() * vectors.len()),
    "ċ is every root's vector a direction"
)]
#[debug_requires(
    eq!(
        w_dot.map_or(h_dot.len() * weights.len(), |w| w.len() * f.n_mo() * f.n_mo()),
        h_dot.len() * weights.len()
    ),
    "ẇ is one number a root and direction"
)]
#[debug_requires(
    le!(qd_uniform_outputs_len(f, weights.len()), value.len()),
    "value holds the outputs"
)]
#[debug_requires(
    le!(
        h_dot.len() / (f.n_mo() * f.n_mo()) * qd_uniform_outputs_len(f, weights.len()),
        tangents.len()
    ),
    "tangents holds the outputs of every direction"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the QD builders' arguments, the directions and the two outputs"
)]
#[track_caller]
pub fn qd_builders_tangent_uniform<'v, 't, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    vectors: &impl DeviceSlice<f64>,
    (h_dot, b_dot, c_dot): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    w_dot: Option<&[f64]>,
    (value, tangents): (
        &'v mut impl DeviceSliceMut<f64>,
        &'t mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(QdOutputs<'v>, Vec<QdOutputs<'t>>)> {
    qd_tangent(
        gpu,
        (f, weights, true),
        (h_mo, b_mo),
        (alpha, beta),
        vectors,
        (h_dot, b_dot, c_dot),
        w_dot,
        (value, tangents),
        host,
        scratch,
    )
}

/// The body of [`qd_builders_tangent`], and with `uniform` of
/// [`qd_builders_tangent_uniform`]: the state-specific outputs by the same
/// calls either way, the pairs' f3s besides when `uniform`.
#[expect(
    clippy::too_many_arguments,
    reason = "the QD builders' arguments, the directions and the two outputs"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the value, then per direction the integrals, the roots', the pairs', γ_SA, the table, f and ε, in order"
)]
#[track_caller]
fn qd_tangent<'v, 't, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    (f, weights, uniform): (&Functional, &[f64], bool),
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    vectors: &impl DeviceSlice<f64>,
    (h_dot, b_dot, c_dot): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    w_dot: Option<&[f64]>,
    (value, tangents): (
        &'v mut impl DeviceSliceMut<f64>,
        &'t mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(QdOutputs<'v>, Vec<QdOutputs<'t>>)> {
    let s = Shape::of(f);
    let (m, q, a, v) = (s.m(), s.q, s.a, s.v);
    let n = weights.len();
    let n_det = alpha.strings().len() * beta.strings().len();
    let n_det32 = check(f, n_det, scratch.len(), host)?;
    let (m2, bq, a2, a4, a6) = (m * m, m * m * q, a * a, a.pow(4), a.pow(6));
    let count = h_dot.len() / m2;
    let total = f.arrays_len();
    let all = qd_adjoint::arrays_len(f, n).0;
    let f_len = s.cw * s.cw + v * v;
    let len = match uniform {
        true => qd_uniform_outputs_len(f, n),
        false => qd_outputs_len(f, n),
    };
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
    let none = (Parity::None, Parity::None);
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

    // The value: the QD builders, then f^SA's blocks over the shared
    // arrays, γ_SA in their dm1; under the uniform space the pairs' f3s.
    let epsilon = {
        let (mut arrays, mut f_out) = split_at_mut(&mut *value, all);
        let epsilon = qd_adjoint::builders(
            gpu,
            f,
            weights,
            (h_mo, b_mo),
            sets,
            // The Hessian's callers do not carry the roots' parity yet: none.
            (vectors, Parity::None),
            &mut arrays,
            host,
            &mut spare.work,
        )?
        .epsilon()
        .to_vec();
        let shared = part_mut(&mut arrays, 0, total);
        f_value(gpu, &s, &h_mo, &shared, &vv, &mut f_out, &mut spare.work)?;
        if uniform {
            let (_, mut f3s) = split_at_mut(&mut f_out, f_len);
            let run = |field| {
                let (at, l) = s.run(field);
                part(&arrays, at, l)
            };
            let (eri, delta) = (run(F::Eri), run(F::DeltaA));
            for (p, (bra, ket)) in off_diagonal(n).enumerate() {
                let (before, mut from_p) = split_at_mut(&mut f3s, 2 * p * a6);
                let (mut ca, mut rest) = split_at_mut(&mut from_p, a6);
                let mut ac = part_mut(&mut rest, 0, a6);
                if bra > ket {
                    let at = mirror(bra, ket);
                    let dm3 = part(&arrays, total + n * own + at * pair + a2 + a4, a6);
                    let from = (
                        dm3,
                        part(&before, 2 * at * a6, a6),
                        part(&before, (2 * at + 1) * a6, a6),
                    );
                    reversed_f3(
                        gpu,
                        a,
                        (eri, delta),
                        from,
                        (&mut ca, &mut ac),
                        &mut spare.work,
                    )?;
                } else {
                    let (mut j1, mut j2) = split_at_mut(&mut spare.junk, a2);
                    let mut e1 = part_mut(&mut spare.more, 0, a6);
                    trans_rdm3_f3(
                        gpu,
                        sets,
                        (&c(bra), &c(ket)),
                        none,
                        &eri,
                        (&mut j1, &mut j2, &mut e1),
                        (&mut ca, &mut ac),
                        &mut tile_of(f.tile_bytes, &mut spare.work, n_det, |w| {
                            rdm3_scratch_len(a, n_det, w, Parity::None)
                        }),
                    )?;
                }
            }
        }
        epsilon
    };

    // Each direction's tangent.
    #[expect(
        clippy::disallowed_methods,
        reason = "each direction's ε, a double an inactive orbital"
    )]
    let mut epsilons = Vec::with_capacity(count);
    for k in 0..count {
        let values = part(&*value, 0, total);
        let rdms = part(&*value, total, all - total);
        let get = |field: Field| {
            let (at, l) = s.run(field);
            part(&values, at, l)
        };
        let point = Point {
            s: &s,
            f,
            get: &get,
            vv: &vv,
        };
        let hd = part(&h_dot, k * m2, m2);
        let bd = part(&b_dot, k * bq, bq);
        let cd = |r: usize| part(&c_dot, (k * n + r) * n_det, n_det);
        let mut chunk = part_mut(tangents, k * len, len);
        let (mut shared_t, mut rest) = split_at_mut(&mut chunk, total);
        let (mut rdms_t, mut rest) = split_at_mut(&mut rest, all - total);
        let (mut f_t, mut f3s_t) = split_at_mut(&mut rest, f_len);
        let mut lens = s.lens().into_iter();
        let mut rest = part_mut(&mut shared_t, 0, total);
        cut!(rest, lens;
            aa, ca, va, cv, vc, cc, ccd, vvd, delta_a, delta_c, h2e_out, eri, dm3, f3ca,
            f3ac, dm2, dm1, d, g, h1e, sr, si_w, sir_w, eps_c, eps_v, si, sir);
        let mut runs = [
            aa, ca, va, cv, vc, cc, ccd, vvd, delta_a, delta_c, h2e_out, eri, dm3, f3ca, f3ac, dm2,
            dm1, d, g, h1e, sr, si_w, sir_w, eps_c, eps_v, si, sir,
        ];

        integrals_tangent(gpu, &s, get(F::Aa), &bd, &mut runs, &mut spare.work)?;
        let eri_t = &runs[F::Eri as usize];
        let eri_t = part(eri_t, 0, eri_t.len());
        // Each root's own RDMs, dm2 and dm1 dm3's traces.
        for r in 0..n {
            let mut block = part_mut(&mut rdms_t, r * own, own);
            let (mut dm12, mut rest) = split_at_mut(&mut block, a2 + a4);
            let (mut dm3, mut rest) = split_at_mut(&mut rest, a6);
            let (mut f3ca, mut f3ac) = split_at_mut(&mut rest, a6);
            own_tangent(
                gpu,
                ci,
                Dual {
                    value: c(r),
                    dot: cd(r),
                },
                Dual {
                    value: get(F::Eri),
                    dot: eri_t,
                },
                Rdms {
                    dm3: &mut dm3,
                    f3ca: &mut f3ca,
                    f3ac: &mut f3ac,
                },
                &mut spare,
                host,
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
        // Each ordered pair's transition RDMs: a pair (J, I) with J > I
        // its (I, J)'s dm3 tangent reversed, the tangent of the
        // reversal [`qd_adjoint::reversed`] carries, through the spare's
        // a⁶; the traces of either. Under the uniform space the pair's
        // f3s besides, (I, J)'s dm3 with them.
        for (p, (bra, ket)) in off_diagonal(n).enumerate() {
            let (before, mut from_p) = split_at_mut(&mut rdms_t, n * own + p * pair);
            let mut block = part_mut(&mut from_p, 0, pair);
            let (mut dm12, mut dm3) = split_at_mut(&mut block, a2 + a4);
            let mut dm3 = part_mut(&mut dm3, 0, a6);
            if bra > ket {
                let at = mirror(bra, ket);
                let from_at = n * own + at * pair + a2 + a4;
                let from = part(&before, from_at, a6);
                let mut tmp = part_mut(&mut spare.more, 0, a6);
                qd_adjoint::reversed(gpu, a, &from, &mut tmp, &mut dm3)?;
                if uniform {
                    let (f3s_before, mut from_p) = split_at_mut(&mut f3s_t, 2 * p * a6);
                    let (mut ca, mut rest) = split_at_mut(&mut from_p, a6);
                    let mut ac = part_mut(&mut rest, 0, a6);
                    let dot = (
                        eri_t,
                        part(&before, from_at, a6),
                        part(&f3s_before, 2 * at * a6, a6),
                        part(&f3s_before, (2 * at + 1) * a6, a6),
                    );
                    qd_adjoint::reversed_f3_tangent(
                        gpu,
                        a,
                        (get(F::Eri), get(F::DeltaA)),
                        part(&rdms, from_at, a6),
                        dot,
                        (&mut ca, &mut ac),
                        &mut spare.work,
                    )?;
                }
            } else if uniform {
                let mut from_p = part_mut(&mut f3s_t, 2 * p * a6, 2 * a6);
                let (mut ca, mut ac) = split_at_mut(&mut from_p, a6);
                pair_tangent(
                    gpu,
                    ci,
                    Dual {
                        value: c(bra),
                        dot: cd(bra),
                    },
                    Dual {
                        value: c(ket),
                        dot: cd(ket),
                    },
                    Dual {
                        value: get(F::Eri),
                        dot: eri_t,
                    },
                    Rdms {
                        dm3: &mut dm3,
                        f3ca: &mut ca,
                        f3ac: &mut ac,
                    },
                    &mut spare,
                )?;
            } else {
                dm3_tangent(
                    gpu,
                    ci,
                    Dual {
                        value: c(bra),
                        dot: cd(bra),
                    },
                    Dual {
                        value: c(ket),
                        dot: cd(ket),
                    },
                    &mut dm3,
                    &mut spare,
                )?;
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
        // The shared RDMs: zero, as the value's, and γ̇_SA in dm1.
        {
            let stream = gpu.stream();
            for field in [F::Dm2, F::Dm3, F::F3ca, F::F3ac] {
                stream.zero(&mut runs[field as usize])?;
            }
            let square = Block::whole(&[a, a]);
            let gamma = &mut runs[F::Dm1 as usize];
            stream.zero(gamma)?;
            for (r, &w) in weights.iter().enumerate() {
                let dot = part(&rdms_t, r * own, a2);
                permute(gpu, w, (&dot, &square), 1.0, (gamma, &square))?;
                if let Some(w_dot) = w_dot {
                    let at = part(&rdms, r * own, a2);
                    permute(gpu, w_dot[k * n + r], (&at, &square), 1.0, (gamma, &square))?;
                }
            }
        }
        table_tangent(gpu, point, &hd, &mut runs, false, &mut spare.work)?;
        vv_out(gpu, &s, &bd, &mut vv_dot)?;
        f_tangent(gpu, point, &hd, &runs, &vv_dot, &mut f_t, &mut spare.work)?;
        epsilons.push(epsilon_down(gpu, &s, &runs, host)?);
    }

    let value: &'v _ = value;
    let tangents: &'t _ = tangents;
    let first = qd_outputs(&s, f, (value, 0, n, uniform), epsilon);
    let rest = epsilons
        .into_iter()
        .enumerate()
        .map(|(k, epsilon)| qd_outputs(&s, f, (tangents, k * len, n, uniform), epsilon))
        .collect();
    Ok((first, rest))
}
