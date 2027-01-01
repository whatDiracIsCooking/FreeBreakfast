//! Builds the builders' value and forward tangent over a state average.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm::{Parity, rdm3_scratch_len, trans_rdm3_f3};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::Outputs;
use super::first::{
    Ci, Dual, Point, Rdms, dm3_tangent, epsilon_down, f_tangent, f_value, integrals_tangent,
    own_tangent, pair_tangent, table_tangent,
};
use super::scratch::{Spare, check};
use super::terms::vv_out;
use crate::functional::Functional;
use crate::integrals::tile_of;
use crate::intermediates::reversed_f3;
use crate::nevpt2::adjoint::{Built, Field as F, Field, Shape, cut};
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
/// use fb_mrpt::functional::Functional;
/// use fb_mrpt::integrals::{Counts, TILE_BYTES};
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
/// use fb_mrpt::functional::Functional;
/// use fb_mrpt::integrals::{Counts, TILE_BYTES};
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
    of: &'a impl DeviceSlice<f64>,
    at: usize,
    roots: usize,
    uniform: bool,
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
    reason = "its callers are outside this file group"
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
    let at = QdPoint {
        f,
        weights,
        h_mo,
        b_mo,
        alpha,
        beta,
        vectors: part(vectors, 0, vectors.len()),
        uniform: false,
    };
    let along = Directions {
        h_dot,
        b_dot,
        c_dot,
        w_dot,
    };
    qd_tangent(gpu, &at, &along, value, tangents, host, scratch)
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
    reason = "its callers are outside this file group"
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
    let at = QdPoint {
        f,
        weights,
        h_mo,
        b_mo,
        alpha,
        beta,
        vectors: part(vectors, 0, vectors.len()),
        uniform: true,
    };
    let along = Directions {
        h_dot,
        b_dot,
        c_dot,
        w_dot,
    };
    qd_tangent(gpu, &at, &along, value, tangents, host, scratch)
}

/// Names a QD call's point: the functional and the weights, h and B in the
/// MO basis, the string sets and the roots' vectors.
struct QdPoint<'a> {
    f: &'a Functional,
    weights: &'a [f64],
    h_mo: Part<'a, f64>,
    b_mo: Part<'a, f64>,
    alpha: &'a DeviceStringSet<'a>,
    beta: &'a DeviceStringSet<'a>,
    /// Every root's vector, root after root.
    vectors: Part<'a, f64>,
    /// Whether the pairs' f3s are built besides.
    uniform: bool,
}

impl<'a> QdPoint<'a> {
    /// The CI side of the point, over `n_det32` determinants a root.
    fn ci(&self, n_det32: i32) -> Ci<'a> {
        Ci {
            alpha: self.alpha,
            beta: self.beta,
            act: self.f.counts.act,
            n_det32,
            tile_bytes: self.f.tile_bytes,
        }
    }

    /// What a stage reads at the point, over the value's `eri`, `delta`
    /// and `rdms`.
    fn stage<'p>(
        &self,
        ci: Ci<'a>,
        n_det: usize,
        eri: Part<'p, f64>,
        delta: Part<'p, f64>,
        rdms: Part<'p, f64>,
    ) -> Stage<'a, 'p> {
        Stage {
            f: self.f,
            weights: self.weights,
            vectors: self.vectors,
            n_det,
            ci,
            uniform: self.uniform,
            eri,
            delta,
            rdms,
        }
    }
}

/// Names a QD call's directions, stacked.
struct Directions<'a> {
    h_dot: Part<'a, f64>,
    b_dot: Part<'a, f64>,
    c_dot: Part<'a, f64>,
    w_dot: Option<&'a [f64]>,
}

/// Names what a stage over the roots or the pairs reads at the point.
#[derive(Clone, Copy)]
pub(super) struct Stage<'a, 'p> {
    pub(super) f: &'a Functional,
    pub(super) weights: &'a [f64],
    /// Every root's vector, root after root.
    pub(super) vectors: Part<'a, f64>,
    /// One root's determinants.
    pub(super) n_det: usize,
    pub(super) ci: Ci<'a>,
    /// Whether the pairs' f3s are built besides.
    pub(super) uniform: bool,
    /// The value's (tu|vw).
    pub(super) eri: Part<'p, f64>,
    /// The value's δ over the active orbitals.
    pub(super) delta: Part<'p, f64>,
    /// The roots' and the pairs' RDMs at the point: the value's, or along
    /// a second tangent's line its first tangents'.
    pub(super) rdms: Part<'p, f64>,
}

impl Stage<'_, '_> {
    /// The roots.
    pub(super) fn n(&self) -> usize {
        self.weights.len()
    }

    /// Root `r`'s vector.
    pub(super) fn c(&self, r: usize) -> Part<'_, f64> {
        part(&self.vectors, r * self.n_det, self.n_det)
    }

    /// (I, J)'s place among the ordered pairs, I < J: (J, I)'s mirror.
    pub(super) fn mirror(&self, bra: usize, ket: usize) -> usize {
        ket * (self.n() - 1) + bra - 1
    }

    /// The traces' scale, one over the active electrons.
    pub(super) fn per_electron(&self) -> f64 {
        1.0 / self.f.electrons as f64
    }
}

/// Names what a stage reads of one direction.
#[derive(Clone, Copy)]
pub(super) struct Along<'p> {
    /// Every root's ċ, root after root.
    pub(super) c_dot: Part<'p, f64>,
    /// One root's determinants.
    pub(super) n_det: usize,
    /// (tu|vw)'s tangent.
    pub(super) eri_t: Part<'p, f64>,
}

impl Along<'_> {
    /// Root `r`'s ċ.
    pub(super) fn c(&self, r: usize) -> Part<'_, f64> {
        part(&self.c_dot, r * self.n_det, self.n_det)
    }
}

/// The value into `value` (the QD builders, then f^SA's blocks over the
/// shared arrays, γ_SA in their dm1; under the uniform space the pairs'
/// f3s), and its ε.
fn qd_value<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    at: &QdPoint<'_>,
    ci: Ci<'_>,
    value: &mut impl DeviceSliceMut<f64>,
    vv: &PartMut<'_, f64>,
    spare: &mut Spare<'_>,
    host: &mut Option<H>,
) -> Result<Vec<f64>> {
    let f = at.f;
    let s = Shape::of(f);
    let total = f.arrays_len();
    let all = qd_adjoint::arrays_len(f, at.weights.len()).0;
    let f_len = s.cw * s.cw + s.v * s.v;
    let n_det = at.alpha.strings().len() * at.beta.strings().len();
    let (mut arrays, mut f_out) = split_at_mut(&mut *value, all);
    let epsilon = qd_adjoint::builders(
        gpu,
        f,
        at.weights,
        (at.h_mo, at.b_mo),
        (at.alpha, at.beta),
        // The Hessian's callers do not carry the roots' parity yet: none.
        (&at.vectors, Parity::None),
        &mut arrays,
        host,
        &mut spare.work,
    )?
    .epsilon()
    .to_vec();
    let shared = part_mut(&mut arrays, 0, total);
    f_value(gpu, &s, &at.h_mo, &shared, vv, &mut f_out, &mut spare.work)?;
    if at.uniform {
        let (_, mut f3s) = split_at_mut(&mut f_out, f_len);
        let run = |field| {
            let (at, l) = s.run(field);
            part(&arrays, at, l)
        };
        let rdms = part(&arrays, total, all - total);
        let st = at.stage(ci, n_det, run(F::Eri), run(F::DeltaA), rdms);
        pairs_f3s(gpu, &st, &mut f3s, spare)?;
    }
    Ok(epsilon)
}

/// Every ordered pair's transition f3ca and f3ac of the value into `f3s`:
/// (I, J), I < J, by `trans_rdm3_f3`, (J, I) by the reversal from them.
fn pairs_f3s(
    gpu: &GpuResources,
    st: &Stage<'_, '_>,
    f3s: &mut PartMut<'_, f64>,
    spare: &mut Spare<'_>,
) -> Status {
    let (a, n, n_det) = (st.ci.act, st.n(), st.n_det);
    let (a2, a4, a6) = (a * a, a.pow(4), a.pow(6));
    let (own, pair) = (own_len(a), transition_len(a));
    let sets = st.ci.sets();
    let none = (Parity::None, Parity::None);
    let (eri, delta) = (st.eri, st.delta);
    for (p, (bra, ket)) in off_diagonal(n).enumerate() {
        let (before, mut from_p) = split_at_mut(f3s, 2 * p * a6);
        let (mut ca, mut rest) = split_at_mut(&mut from_p, a6);
        let mut ac = part_mut(&mut rest, 0, a6);
        if bra > ket {
            let at = st.mirror(bra, ket);
            let dm3 = part(&st.rdms, n * own + at * pair + a2 + a4, a6);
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
                (&st.c(bra), &st.c(ket)),
                none,
                &eri,
                (&mut j1, &mut j2, &mut e1),
                (&mut ca, &mut ac),
                &mut tile_of(st.f.tile_bytes, &mut spare.work, n_det, |w| {
                    rdm3_scratch_len(a, n_det, w, Parity::None)
                }),
            )?;
        }
    }
    Ok(())
}

/// Each root's own RDMs' tangents into its block of `rdms_t`, dm2 and dm1
/// dm3's traces.
fn roots_tangent<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    st: &Stage<'_, '_>,
    dir: &Along<'_>,
    rdms_t: &mut PartMut<'_, f64>,
    spare: &mut Spare<'_>,
    host: &mut Option<H>,
) -> Status {
    let (a, n, ci) = (st.ci.act, st.n(), st.ci);
    let (a2, a4, a6) = (a * a, a.pow(4), a.pow(6));
    let own = own_len(a);
    let per_electron = st.per_electron();
    for r in 0..n {
        let mut block = part_mut(rdms_t, r * own, own);
        let (mut dm12, mut rest) = split_at_mut(&mut block, a2 + a4);
        let (mut dm3, mut rest) = split_at_mut(&mut rest, a6);
        let (mut f3ca, mut f3ac) = split_at_mut(&mut rest, a6);
        own_tangent(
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
            Rdms {
                dm3: &mut dm3,
                f3ca: &mut f3ca,
                f3ac: &mut f3ac,
            },
            spare,
            host,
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

/// Each ordered pair's transition RDMs' tangents into its block of
/// `rdms_t`, and under the uniform space its f3s' into `f3s_t`.
fn pairs_tangent(
    gpu: &GpuResources,
    st: &Stage<'_, '_>,
    dir: &Along<'_>,
    rdms_t: &mut PartMut<'_, f64>,
    f3s_t: &mut PartMut<'_, f64>,
    spare: &mut Spare<'_>,
) -> Status {
    let (a, n, ci) = (st.ci.act, st.n(), st.ci);
    let (a2, a4, a6) = (a * a, a.pow(4), a.pow(6));
    let (own, pair) = (own_len(a), transition_len(a));
    let per_electron = st.per_electron();
    // Each ordered pair's transition RDMs: a pair (J, I) with J > I
    // its (I, J)'s dm3 tangent reversed, the tangent of the
    // reversal [`qd_adjoint::reversed`] carries, through the spare's
    // a⁶; the traces of either. Under the uniform space the pair's
    // f3s besides, (I, J)'s dm3 with them.
    for (p, (bra, ket)) in off_diagonal(n).enumerate() {
        let (before, mut from_p) = split_at_mut(rdms_t, n * own + p * pair);
        let mut block = part_mut(&mut from_p, 0, pair);
        let (mut dm12, mut dm3) = split_at_mut(&mut block, a2 + a4);
        let mut dm3 = part_mut(&mut dm3, 0, a6);
        if bra > ket {
            let at = st.mirror(bra, ket);
            let from_at = n * own + at * pair + a2 + a4;
            let from = part(&before, from_at, a6);
            let mut tmp = part_mut(&mut spare.more, 0, a6);
            qd_adjoint::reversed(gpu, a, &from, &mut tmp, &mut dm3)?;
            if st.uniform {
                let (f3s_before, mut from_p) = split_at_mut(f3s_t, 2 * p * a6);
                let (mut ca, mut rest) = split_at_mut(&mut from_p, a6);
                let mut ac = part_mut(&mut rest, 0, a6);
                let dot = (
                    dir.eri_t,
                    part(&before, from_at, a6),
                    part(&f3s_before, 2 * at * a6, a6),
                    part(&f3s_before, (2 * at + 1) * a6, a6),
                );
                qd_adjoint::reversed_f3_tangent(
                    gpu,
                    a,
                    (st.eri, st.delta),
                    part(&st.rdms, from_at, a6),
                    dot,
                    (&mut ca, &mut ac),
                    &mut spare.work,
                )?;
            }
        } else if st.uniform {
            let mut from_p = part_mut(f3s_t, 2 * p * a6, 2 * a6);
            let (mut ca, mut ac) = split_at_mut(&mut from_p, a6);
            pair_tangent(
                gpu,
                ci,
                Dual {
                    value: st.c(bra),
                    dot: dir.c(bra),
                },
                Dual {
                    value: st.c(ket),
                    dot: dir.c(ket),
                },
                Dual {
                    value: st.eri,
                    dot: dir.eri_t,
                },
                Rdms {
                    dm3: &mut dm3,
                    f3ca: &mut ca,
                    f3ac: &mut ac,
                },
                spare,
            )?;
        } else {
            dm3_tangent(
                gpu,
                ci,
                Dual {
                    value: st.c(bra),
                    dot: dir.c(bra),
                },
                Dual {
                    value: st.c(ket),
                    dot: dir.c(ket),
                },
                &mut dm3,
                spare,
            )?;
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

/// The shared RDMs' tangents into their runs of `runs`: zero, as the
/// value's, and γ̇_SA in dm1, from the roots' dm1 tangents in `rdms_t` and,
/// with `w_dot`, the direction's ẇ over their values.
fn gamma_tangent(
    gpu: &GpuResources,
    st: &Stage<'_, '_>,
    w_dot: Option<&[f64]>,
    rdms_t: &PartMut<'_, f64>,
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
        let dot = part(rdms_t, r * own, a2);
        permute(gpu, w, (&dot, &square), 1.0, (gamma, &square))?;
        if let Some(w_dot) = w_dot {
            let at = part(&st.rdms, r * own, a2);
            permute(gpu, w_dot[r], (&at, &square), 1.0, (gamma, &square))?;
        }
    }
    Ok(())
}

/// The body of [`qd_builders_tangent`], and with `uniform` of
/// [`qd_builders_tangent_uniform`]: the state-specific outputs by the same
/// calls either way, the pairs' f3s besides when `uniform`.
#[track_caller]
fn qd_tangent<'v, 't, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    at: &QdPoint<'_>,
    along: &Directions<'_>,
    value: &'v mut impl DeviceSliceMut<f64>,
    tangents: &'t mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(QdOutputs<'v>, Vec<QdOutputs<'t>>)> {
    let (f, uniform) = (at.f, at.uniform);
    let s = Shape::of(f);
    let (m, q, a, v) = (s.m(), s.q, s.a, s.v);
    let n = at.weights.len();
    let n_det = at.alpha.strings().len() * at.beta.strings().len();
    let n_det32 = check(f, n_det, scratch.len(), host)?;
    let (m2, bq, a2, a4, a6) = (m * m, m * m * q, a * a, a.pow(4), a.pow(6));
    let count = along.h_dot.len() / m2;
    let total = f.arrays_len();
    let all = qd_adjoint::arrays_len(f, n).0;
    let f_len = s.cw * s.cw + v * v;
    let len = match uniform {
        true => qd_uniform_outputs_len(f, n),
        false => qd_outputs_len(f, n),
    };
    let ci = at.ci(n_det32);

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
    vv_out(gpu, &s, &at.b_mo, &mut vv)?;

    let epsilon = qd_value(gpu, at, ci, &mut *value, &vv, &mut spare, host)?;

    // Each direction's tangent.
    #[expect(
        clippy::disallowed_methods,
        reason = "each direction's ε, a double an inactive orbital"
    )]
    let mut epsilons = Vec::with_capacity(count);
    for k in 0..count {
        let values = part(&*value, 0, total);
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
        let rdms = part(&*value, total, all - total);
        let st = at.stage(ci, n_det, get(F::Eri), get(F::DeltaA), rdms);
        let hd = part(&along.h_dot, k * m2, m2);
        let bd = part(&along.b_dot, k * bq, bq);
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
        let dir = Along {
            c_dot: part(&along.c_dot, k * n * n_det, n * n_det),
            n_det,
            eri_t: part(eri_t, 0, eri_t.len()),
        };
        roots_tangent(gpu, &st, &dir, &mut rdms_t, &mut spare, host)?;
        pairs_tangent(gpu, &st, &dir, &mut rdms_t, &mut f3s_t, &mut spare)?;
        let w_dot = along.w_dot.map(|w| &w[k * n..]);
        gamma_tangent(gpu, &st, w_dot, &rdms_t, &mut runs)?;
        table_tangent(gpu, point, &hd, &mut runs, false, &mut spare.work)?;
        vv_out(gpu, &s, &bd, &mut vv_dot)?;
        f_tangent(gpu, point, &hd, &runs, &vv_dot, &mut f_t, &mut spare.work)?;
        epsilons.push(epsilon_down(gpu, &s, &runs, host)?);
    }

    let value: &'v _ = value;
    let tangents: &'t _ = tangents;
    let first = qd_outputs(&s, f, value, 0, n, uniform, epsilon);
    let rest = epsilons
        .into_iter()
        .enumerate()
        .map(|(k, epsilon)| qd_outputs(&s, f, tangents, k * len, n, uniform, epsilon))
        .collect();
    Ok((first, rest))
}
