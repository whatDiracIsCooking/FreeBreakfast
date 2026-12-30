//! Runs a state average's adjoint backwards along directions of its integrals
//! over the uniform perturber space's pairs.
//!
//! It is the uniform pairs' part of the module's "The QD body", whose rest is
//! `qd_body`'s header.
//!
//! **The uniform pairs** (`docs/nevpt2.md`, "The uniform perturber
//! space") read each ordered pair's f3ca and f3ac besides, (J, I)'s by the
//! f3 reversal from (I, J)'s, so the gradient's fold of an unordered pair,
//! [`qd_adjoint::uniform_pair_fold`], is not linear in the pair's
//! inputs: [`uniform_pair_fold_tangent`] is its tangent along (ċ_I, ċ_J),
//! (tu|vw)'s and dm3's tangents and the bars' Ė, the traces' adjoint
//! before it a linear map, its tangent itself at Ė. **Jᵀ Ė** is the fold
//! at the point over Ė. **J̇ᵀ Ē** is three products at the point's folded
//! bars: the f3 reversal's adjoint, bilinear in (tu|vw) and dm3, at their
//! tangents onto (tu|vw)'s and dm3's bars, its f3 rows' constant share
//! dropped; `trans_rdm3_f3_adjoint`, bilinear in (bra, ket), at (ċ_I, c_J)
//! for ẏ_J and (c_I, ċ_J) for ẏ_I, each with its (tu|vw) bar, which is
//! bilinear in them too; and at (tu|vw)'s tangent with dm3's bar zero, the
//! vectors' bars linear in (tu|vw) through the f3s alone, its own (tu|vw)
//! bar, blind to (tu|vw), dropped. [`qd_uniform_adjoint_tangent`] is the
//! body over them: the uniform walk and its second order on n² bar sets,
//! each pair's five transition bars kept, every unordered pair through the
//! fold at the point and its tangent along each direction, the roots' own
//! steps and the integrals as [`qd_adjoint_tangent`]'s.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm::Parity;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_T, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::back::{Frame, Slot};
use super::body::{Spares, spares_len};
use super::qd_body::add_onto;
#[cfg(doc)]
use super::qd_body::qd_adjoint_tangent;
use super::qd_sweep::{QdBars, QdPoint, QdScratch, qd_bars_lens, qd_roots_back, root_bar_sets};
use super::uniform_fold::uniform_pair_fold_tangent;
use crate::nevpt2::adjoint::{Built, Field, Field as F, Functional, Shape, read, whole};
use crate::nevpt2::qd_adjoint::{
    self, Handoff, QdAdjoint, QdBuilt, off_diagonal, own_len, qd_adjoint, traces_adjoint,
};
use crate::nevpt2::sc::EnergyInputs;
use crate::nevpt2::sc_adjoint::EnergyBars;
use crate::nevpt2::tangent::{qd_builders_tangent_uniform, qd_uniform_outputs_len};

/// The doubles of the uniform walk's pair bars over `a` active orbitals
/// and `roots` roots, [`uniform_bars_lens`]' runs.
fn uniform_bars_len(a: usize, roots: usize) -> usize {
    uniform_bars_lens(a, roots).iter().sum()
}

/// The runs of the uniform walk's pair bars, laid as
/// [`qd_adjoint::qd_adjoint_uniform_streamed`] lays them: each ordered
/// pair's h1eff, h2e, three empty `h1e_v` runs (a pair's are root 0's),
/// dm1, dm2, dm3, f3ca and f3ac, the pairs in [`off_diagonal`]'s order,
/// then every root's but the first's h1eff and h2e, which a root's own
/// set does not hold.
fn uniform_bars_lens(a: usize, roots: usize) -> Vec<usize> {
    let (a2, a4, a6) = (a * a, a.pow(4), a.pow(6));
    (0..roots * roots.saturating_sub(1))
        .flat_map(|_| [a2, a4, 0, 0, 0, a2, a4, a6, a6, a6])
        .chain((1..roots).flat_map(|_| [a2, a4]))
        .collect()
}

/// The held head of [`qd_uniform_adjoint_tangent`]: every ordered pair's
/// f3s at the point, two sets of the uniform pair bars (Ē's, kept, and a
/// direction's Ė), the pairs' share of ȳ, (tu|vw)'s bar, and
/// [`Functional::adjoint_tangent_scratch`]'s spares.
fn qd_uniform_held_len(s: &Shape, roots: usize, n_det: usize) -> usize {
    let a = s.a;
    2 * roots * roots.saturating_sub(1) * a.pow(6)
        + 2 * uniform_bars_len(a, roots)
        + roots * n_det
        + a.pow(4)
        + spares_len(s, n_det)
}

/// The uniform walk's n × n bar sets over each root's own `own` (root 0's
/// with the shared fields') and the pair bars `runs`
/// ([`uniform_bars_lens`]'): set (r, r) root r's own, its h1eff and h2e
/// past root 0 the runs' tail's; set (r, s) the pair's runs.
fn uniform_sets<'s>(
    own: &'s mut [EnergyBars<'_>],
    runs: &'s mut [PartMut<'_, f64>],
) -> Result<Vec<EnergyBars<'s>>> {
    let n = own.len();
    let laid = || Error::config(format!("{UNIFORM_WHO}: the pairs' bars are not laid out"));
    let (pairs, extra) = runs.split_at_mut(n * n.saturating_sub(1) * 10);
    let mut chunks = pairs.chunks_mut(10);
    let mut extras = extra.chunks_mut(2);
    let mut own = own.iter_mut();
    #[expect(clippy::disallowed_methods, reason = "a bar set a pair, n² of them")]
    let mut sets = Vec::with_capacity(n * n);
    for at in 0..n * n {
        if at % (n + 1) == 0 {
            let b = own.next().ok_or_else(laid)?;
            let (h1e, h2e) = if at == 0 {
                (whole(&mut b.h1e), whole(&mut b.h2e))
            } else {
                let [h1e, h2e] =
                    <&mut [PartMut<'_, f64>; 2]>::try_from(extras.next().ok_or_else(laid)?)
                        .map_err(|_| laid())?;
                (whole(h1e), whole(h2e))
            };
            sets.push(EnergyBars {
                h1e,
                h2e,
                h1e_v_sr: whole(&mut b.h1e_v_sr),
                h1e_v_si: whole(&mut b.h1e_v_si),
                h1e_v_sir: whole(&mut b.h1e_v_sir),
                dm1: whole(&mut b.dm1),
                dm2: whole(&mut b.dm2),
                dm3: whole(&mut b.dm3),
                f3ca: whole(&mut b.f3ca),
                f3ac: whole(&mut b.f3ac),
                e_core: &mut b.e_core[..],
                e_virt: &mut b.e_virt[..],
            });
        } else {
            let [h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac] =
                <&mut [PartMut<'_, f64>; 10]>::try_from(chunks.next().ok_or_else(laid)?)
                    .map_err(|_| laid())?;
            sets.push(EnergyBars {
                h1e: whole(h1e),
                h2e: whole(h2e),
                h1e_v_sr: whole(sr),
                h1e_v_si: whole(si),
                h1e_v_sir: whole(sir),
                dm1: whole(dm1),
                dm2: whole(dm2),
                dm3: whole(dm3),
                f3ca: whole(f3ca),
                f3ac: whole(f3ac),
                e_core: &mut [],
                e_virt: &mut [],
            });
        }
    }
    Ok(sets)
}

/// The shared h1eff and h2e bars a uniform walk's pair bars gather onto.
struct EffectiveBars<'r, 'a> {
    h1e: &'r mut PartMut<'a, f64>,
    h2e: &'r mut PartMut<'a, f64>,
}

/// The ordered pairs' runs (dm3, f3ca, f3ac) of one unordered pair (bra,
/// ket), bra < ket: (bra, ket)'s, `mine`, and (ket, bra)'s, `theirs`.
struct PairRuns<'r, 'x> {
    mine: [&'r mut PartMut<'x, f64>; 3],
    theirs: [&'r mut PartMut<'x, f64>; 3],
}

/// The pair bars `runs` of the roots after a uniform walk: every pair's
/// and every other root's h1eff and h2e bars added onto `onto`, then each
/// pair's dm1 and dm2 bars folded into its dm3's by the traces' adjoint at
/// the pair's `values`, δ and n_act `x`'s.
fn uniform_gathered(
    gpu: &GpuResources,
    f: &Functional,
    x: &QdBuilt<'_>,
    values: &[EnergyInputs<'_>],
    runs: &mut [PartMut<'_, f64>],
    onto: EffectiveBars<'_, '_>,
    work: &mut PartMut<'_, f64>,
) -> Status {
    let (a, electrons) = (x.built.shape.a, f.electrons);
    let delta = x.built.get(F::DeltaA);
    let n = values.len().isqrt();
    let EffectiveBars { h1e, h2e } = onto;
    let (pairs, extra) = runs.split_at_mut(n * n.saturating_sub(1) * 10);
    for (one, two) in
        (pairs.chunks(10).map(|c| (&c[0], &c[1]))).chain(extra.chunks(2).map(|c| (&c[0], &c[1])))
    {
        add_onto(gpu, one, h1e)?;
        add_onto(gpu, two, h2e)?;
    }
    for ((bra, ket), chunk) in off_diagonal(n).zip(pairs.chunks_mut(10)) {
        let [.., dm1, dm2, dm3, _, _] = <&mut [PartMut<'_, f64>; 10]>::try_from(chunk)
            .map_err(|_| Error::config(format!("{UNIFORM_WHO}: a pair's bars are not laid out")))?;
        let at = &values[bra * n + ket];
        traces_adjoint(
            gpu,
            (a, 1.0 / electrons as f64),
            delta,
            (at.dm2, at.dm3),
            part(dm1, 0, a * a),
            dm2,
            dm3,
            work,
        )?;
    }
    Ok(())
}

/// The ordered pairs' runs (dm3, f3ca, f3ac) of the unordered pair
/// (bra, ket), bra < ket, of `n` roots in `runs`: (bra, ket)'s then
/// (ket, bra)'s.
fn uniform_pair_runs<'r, 'x>(
    runs: &'r mut [PartMut<'x, f64>],
    n: usize,
    bra: usize,
    ket: usize,
) -> Result<PairRuns<'r, 'x>> {
    let index = |i: usize, j: usize| i * (n - 1) + j - usize::from(j > i);
    let (lo, hi) = (index(bra, ket), index(ket, bra));
    let laid = || Error::config(format!("{UNIFORM_WHO}: a pair's bars are not laid out"));
    let (front, back) = runs.split_at_mut(hi * 10);
    let [.., m3, mca, mac] =
        <&mut [PartMut<'_, f64>; 10]>::try_from(&mut front[lo * 10..lo * 10 + 10])
            .map_err(|_| laid())?;
    let [.., o3, oca, oac] =
        <&mut [PartMut<'_, f64>; 10]>::try_from(&mut back[..10]).map_err(|_| laid())?;
    Ok(PairRuns {
        mine: [m3, mca, mac],
        theirs: [o3, oca, oac],
    })
}

/// [`qd_uniform_adjoint_tangent`]'s name in its errors.
const UNIFORM_WHO: &str = "nevpt2::qd_uniform_adjoint_tangent";

/// Returns the `(device, pinned)` doubles of scratch
/// [`qd_uniform_adjoint_tangent`] takes over `roots` roots of `n_det`
/// determinants each.
///
/// `walks` is the more of the uniform walk backwards' and of its second
/// order's. They are a held head (every ordered pair's f3s at the point,
/// the uniform pair bars of Ē and of a direction's Ė, the pairs' share of
/// ȳ and the integrals' bar they collect, and
/// [`Functional::adjoint_tangent_scratch`]'s spares) and the most of
/// [`Functional::tangent_scratch`]'s, of [`qd_adjoint::adjoint_scratch`]'s
/// at the walks' with the pairs' f3s and fold beside them, and of
/// [`uniform_pair_fold_tangent`]'s; pinned, the more of theirs.
///
/// ```
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::nevpt2::hessian_product::qd_uniform_adjoint_tangent_scratch;
/// use fb_mrpt::integrals::Counts;
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
///     frozen: 0,
///     electrons: 4,
///     tile_bytes: TILE_BYTES,
/// };
/// let one = qd_uniform_adjoint_tangent_scratch(&f, 1, 36, (1 << 20, 64)).unwrap();
/// let two = qd_uniform_adjoint_tangent_scratch(&f, 2, 36, (1 << 20, 64)).unwrap();
/// // Two roots hold two ordered pairs' f3s and their bars twice, root 1's
/// // h1eff and h2e bars twice and its share of ȳ.
/// let (a2, a4, a6) = (16, 256, 4usize.pow(6));
/// assert_eq!(two.0 - one.0, 4 * a6 + 2 * (2 * (2 * (a2 + a4) + 3 * a6) + a2 + a4) + 36);
/// ```
///
/// # Errors
/// [`Functional::tangent_scratch`]'s, [`qd_adjoint::adjoint_scratch`]'s and
/// [`qd_adjoint::uniform_pair_fold_scratch`]'s.
pub fn qd_uniform_adjoint_tangent_scratch(
    f: &Functional,
    roots: usize,
    n_det: usize,
    walks: (usize, usize),
) -> Result<(usize, usize)> {
    let a6 = f.counts.act.pow(6);
    let (td, tp) = f.tangent_scratch(n_det)?;
    let fold = qd_adjoint::uniform_pair_fold_scratch(f, n_det, Parity::None)?;
    let room = walks.0.max(4 * a6 + fold).max(td);
    let (ad, ap) = qd_adjoint::adjoint_scratch(f, n_det, (room, walks.1))?;
    Ok((
        qd_uniform_held_len(&Shape::of(f), roots, n_det) + td.max(ad).max(5 * a6 + fold),
        tp.max(ap),
    ))
}

/// Runs [`qd_adjoint_tangent`] under the uniform perturber space (the
/// module's "The QD body", the uniform pairs).
///
/// It is the tangent of [`qd_adjoint::qd_adjoint_uniform_streamed`]'s h̄,
/// Λ and every root's ȳ, E\[W\]'s adjoint at `weights` over the uniform
/// pairs, along each direction at the point, its arguments, layouts and
/// result [`qd_adjoint_tangent`]'s but the walks', `value` and `tangents`
/// holding [`qd_uniform_outputs_len`] doubles a set.
///
/// First [`qd_adjoint()`] runs, its walk every ordered pair's f3s by
/// [`qd_adjoint::uniform_f3s`] and then `walks.0` over the n × n
/// [`QdBuilt::uniform_pairs`] and one [`EnergyBars`] a pair, laid as
/// [`qd_adjoint::qd_adjoint_uniform_streamed`] lays them, Ē's pair bars
/// kept, each pair's dm1 and dm2 bars in its dm3's, and each unordered
/// pair folded by [`qd_adjoint::uniform_pair_fold`]; then
/// [`qd_builders_tangent_uniform`] fills `value` and `tangents`; then per
/// direction `walks.1` takes the value's [`QdBuilt`] and uniform pairs and
/// the direction's and adds Ė onto n² sets laid the same way and Λ's
/// tangent onto Λ, and each unordered pair's Ė and Ē are taken through
/// [`uniform_pair_fold_tangent`] onto ẏ and (tu|vw)'s bar; the roots' own
/// steps and the integrals are [`qd_adjoint_tangent`]'s. The uniform walk
/// is [`qd_adjoint::pc_effective_hamiltonian_uniform_adjoint`], its second
/// order [`crate::nevpt2::qd_hvp::pc_effective_hamiltonian_uniform_hvp`] over
/// `pc_adjoint::uniform_class_walk`'s base walks at the same point.
/// `scratch` and the host end hold [`qd_uniform_adjoint_tangent_scratch`]'s
/// at the walks'.
///
/// # Errors
/// [`qd_adjoint_tangent`]'s; [`qd_adjoint::uniform_f3s`]',
/// [`qd_builders_tangent_uniform`]'s, the folds' and their tangents'.
///
/// # Panics
/// [`qd_adjoint_tangent`]'s.
#[debug_requires(eq!(f.frozen, 0), "the tangent is all-electron")]
#[debug_requires(
    eq!(directions.0.len() % (f.n_mo() * f.n_mo()), 0),
    "ḣ is whole n_mo² directions"
)]
#[debug_requires(
    eq!(directions.1.len(), directions.0.len() * f.counts.aux),
    "Ḃ is n_aux n_mo² a direction"
)]
#[debug_requires(
    eq!(directions.2.len() * f.n_mo() * f.n_mo(), directions.0.len() * vectors.len()),
    "ċ is every root's vector a direction"
)]
#[debug_requires(
    eq!(
        directions.3.map_or(directions.0.len() * weights.len(), |w| w.len() * f.n_mo() * f.n_mo()),
        directions.0.len() * weights.len()
    ),
    "ẇ is one number a root and direction"
)]
#[debug_requires(
    le!(qd_uniform_outputs_len(f, weights.len()), buffers.0.len())
        && le!(
            directions.0.len() / (f.n_mo() * f.n_mo()) * qd_uniform_outputs_len(f, weights.len()),
            buffers.1.len()
        ),
    "value and tangents hold the outputs"
)]
#[debug_requires(
    le!(qd_adjoint::arrays_len(f, weights.len()).1, buffers.2.len())
        && le!(qd_adjoint::arrays_len(f, weights.len()).1, buffers.3.len()),
    "bars and bar_dot hold every bar"
)]
#[debug_requires(
    eq!(adjoint.0.len(), f.n_mo() * f.n_mo())
        && eq!(adjoint.1.len(), f.n_mo() * f.n_mo() * f.counts.aux),
    "h̄ is n_mo² and Λ n_aux n_mo²"
)]
#[debug_requires(
    eq!(product.0.len(), directions.0.len()) && eq!(product.1.len(), directions.1.len()),
    "the product's ḣ̄ and Λ̇ are a direction's ḣ and Ḃ"
)]
#[expect(clippy::too_many_arguments, reason = "qd_adjoint_tangent's")]
#[expect(
    clippy::too_many_lines,
    reason = "the checks, the held head, the base adjoint with its pairs folded, the tangent and the sweeps, in order"
)]
#[expect(
    clippy::type_complexity,
    reason = "the two walks' closures, their arguments spelled out once"
)]
#[track_caller]
pub fn qd_uniform_adjoint_tangent<H, T, R>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    integrals: (Part<'_, f64>, Part<'_, f64>),
    strings: (&DeviceStringSet, &DeviceStringSet),
    vectors: &impl DeviceSlice<f64>,
    directions: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
    (walk, mut hvp): (
        impl FnOnce(
            &QdBuilt<'_>,
            &[EnergyInputs<'_>],
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
        impl FnMut(
            (&QdBuilt<'_>, &[EnergyInputs<'_>]),
            (&QdBuilt<'_>, &[EnergyInputs<'_>]),
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<R>,
    ),
    buffers: (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    adjoint: (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    product: (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(QdAdjoint<T>, Vec<R>, Vec<f64>)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let (h_dot, b_dot, c_dot, w_dot) = directions;
    let s = Shape::of(f);
    let (m, q, a) = (s.m(), s.q, s.a);
    let n = weights.len();
    let n_det = strings.0.strings().len() * strings.1.strings().len();
    let (m2, bq, ny) = (m * m, m * m * q, n * n_det);
    let count = h_dot.len() / m2;
    let (value, tangents, bars, bar_dot) = buffers;
    let (h_t, lambda_t, y_t) = product;
    let (h_bar, lambda, y) = adjoint;
    let held = qd_uniform_held_len(&s, n, n_det);
    if n == 0
        || vectors.len() != ny
        || y.len() != ny
        || y_t.len() != count * ny
        || scratch.len() < held
    {
        return Err(Error::config(format!(
            "{UNIFORM_WHO}: {n} roots of {n_det} determinants take vectors and ȳ of {ny} \
             doubles, ẏ of {} for {count} directions and a scratch of at least {held}; given \
             {}, {}, {} and {}",
            count * ny,
            vectors.len(),
            y.len(),
            y_t.len(),
            scratch.len()
        )));
    }
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let n_det32 = i32::try_from(n_det).map_err(|_| {
        Error::config(format!(
            "{UNIFORM_WHO}: {n_det} determinants are past the BLAS's 32-bit dispatch"
        ))
    })?;
    let (a4, a6) = (a.pow(4), a.pow(6));
    let pairs = n * (n - 1);
    let ub = uniform_bars_len(a, n);

    let (mut head, mut work) = split_at_mut(scratch, held);
    let (mut f3s, mut rest) = split_at_mut(&mut head, 2 * pairs * a6);
    let (mut fixed_pairs, mut rest) = split_at_mut(&mut rest, ub);
    let (mut pairs_dot, mut rest) = split_at_mut(&mut rest, ub);
    let (mut y_pairs, mut rest) = split_at_mut(&mut rest, ny);
    let (mut eri_bar, mut rest) = split_at_mut(&mut rest, a4);
    let (zero_dm3, mut rest) = split_at_mut(&mut rest, a6);
    let (y0, mut rest) = split_at_mut(&mut rest, n_det);
    let (y1, mut rest) = split_at_mut(&mut rest, n_det);
    let (moved, mut rest) = split_at_mut(&mut rest, n_det);
    let (eri0, mut rest) = split_at_mut(&mut rest, a4);
    let (eri1, mut norm) = split_at_mut(&mut rest, a4);

    // Each ċ_r's polarization step, 1 / ‖ċ_r‖, none where ċ_r is zero.
    #[expect(clippy::disallowed_methods, reason = "a step a root and direction")]
    let mut steps = Vec::with_capacity(count * n);
    for k in 0..count * n {
        let cd = part(&c_dot, k * n_det, n_det);
        // Not fb_recipes::dot: the BLAS's gemv sums in its own order, so it rounds otherwise.
        gpu.gemv(OP_T, n_det32, 1, 1.0, &cd, n_det32, &cd, 0.0, &mut norm)?;
        let squared = read(gpu, host, &norm)?[0];
        steps.push((squared > 0.0).then(|| 1.0 / squared.sqrt()));
    }
    let mut spares = Spares {
        zero_dm3,
        y: [y0, y1],
        eri: [eri0, eri1],
        moved,
    };

    // The base point's adjoint over the uniform pairs: their f3s, the walk
    // onto n² bar sets, Ē's pair bars kept with their traces folded, and
    // each unordered pair's fold onto its roots' ȳ and (tu|vw)'s bar.
    let (arrays, _) = qd_adjoint::arrays_len(f, n);
    let lens = uniform_bars_lens(a, n);
    let base = qd_adjoint(
        gpu,
        f,
        weights,
        integrals,
        strings,
        // The Hessian's callers do not carry the roots' parity yet: none.
        (vectors, Parity::None),
        |qd: &QdBuilt<'_>,
         bars: &mut [EnergyBars<'_>],
         lambda: (&mut PartMut<'_, f64>, usize),
         _: &mut Handoff<'_>,
         host: &mut Option<H>,
         scratch: &mut PartMut<'_, f64>| {
            qd_adjoint::uniform_f3s(
                gpu,
                f,
                qd,
                strings,
                (vectors, Parity::None),
                &mut f3s,
                scratch,
            )?;
            let stream = gpu.stream();
            for run in [&mut fixed_pairs, &mut y_pairs, &mut eri_bar] {
                stream.zero(run)?;
            }
            let pairs = qd.uniform_pairs(&f3s);
            fb_mcscf::cut(
                part_mut(&mut fixed_pairs, 0, ub),
                &lens,
                Vec::new(),
                |runs: &mut [PartMut<'_, f64>]| {
                    let walked = {
                        let mut sets = uniform_sets(bars, runs)?;
                        walk(qd, &pairs, &mut sets, lambda, host, scratch)?
                    };
                    let delta = qd.built.get(F::DeltaA);
                    let first = bars
                        .first_mut()
                        .ok_or_else(|| Error::config(format!("{UNIFORM_WHO}: no root's bars")))?;
                    let onto = EffectiveBars {
                        h1e: &mut first.h1e,
                        h2e: &mut first.h2e,
                    };
                    uniform_gathered(gpu, f, qd, &pairs, runs, onto, scratch)?;
                    let eri = qd.built.get(F::Eri);
                    let c = |r: usize| part(vectors, r * n_det, n_det);
                    for (bra, ket) in off_diagonal(n).filter(|(i, j)| i < j) {
                        let PairRuns { mine, theirs } = uniform_pair_runs(runs, n, bra, ket)?;
                        // The fold consumes its dm3s' and f3 bars: it runs
                        // on copies, and Ē's stay for the directions.
                        let (mut t3, mut rest) = split_at_mut(scratch, a6);
                        let (mut tca, mut rest) = split_at_mut(&mut rest, a6);
                        let (mut tac, mut rest) = split_at_mut(&mut rest, a6);
                        let (mut o3, mut work) = split_at_mut(&mut rest, a6);
                        for (to, from) in [
                            (&mut t3, &*mine[0]),
                            (&mut tca, &*mine[1]),
                            (&mut tac, &*mine[2]),
                            (&mut o3, &*theirs[0]),
                        ] {
                            stream.copy_device(to, &part(from, 0, a6))?;
                        }
                        let (mut y_lo, mut y_hi) = split_at_mut(&mut y_pairs, ket * n_det);
                        qd_adjoint::uniform_pair_fold(
                            gpu,
                            f,
                            strings,
                            ((c(bra), c(ket)), Parity::None),
                            (eri, delta, pairs[bra * n + ket].dm3),
                            [&mut t3, &mut tca, &mut tac],
                            (&mut o3, part(&*theirs[1], 0, a6), part(&*theirs[2], 0, a6)),
                            (
                                &mut part_mut(&mut y_lo, bra * n_det, n_det),
                                &mut part_mut(&mut y_hi, 0, n_det),
                                &mut eri_bar,
                            ),
                            &mut work,
                        )?;
                    }
                    // (tu|vw)'s bar onto h2e's, h2e[t, u, v, w] = (tv|uw).
                    let swapped = Block::whole(&[a; 4]).permuted(&[0, 2, 1, 3]);
                    permute(
                        gpu,
                        1.0,
                        (&eri_bar, &swapped),
                        1.0,
                        (&mut first.h2e, &Block::whole(&[a; 4])),
                    )?;
                    Ok(walked)
                },
            )
        },
        (&mut part_mut(value, 0, arrays), &mut *bars),
        (&mut *h_bar, &mut *lambda, &mut *y),
        host,
        &mut work,
    )?;
    add_onto(gpu, &y_pairs, y)?;

    // The builders' value and every direction's tangent, the pairs' f3s
    // among them.
    let (x, dots) = qd_builders_tangent_uniform(
        gpu,
        f,
        weights,
        integrals,
        strings,
        vectors,
        (h_dot, b_dot, c_dot),
        w_dot,
        (value, tangents),
        host,
        &mut work,
    )?;
    let no_f3s = || Error::config(format!("{UNIFORM_WHO}: the uniform tangent gave no f3s"));
    let x_f3s = x.f3s.ok_or_else(no_f3s)?;
    let x_pairs = x.qd.uniform_pairs(&x_f3s);
    let gammas = (0..n)
        .map(|r| read(gpu, host, &x_pairs[r * n + r].dm1))
        .collect::<Result<Vec<_>>>()?;
    let total = f.arrays_len();
    let fixed = Built {
        shape: s,
        arrays: part(&*bars, 0, total),
        epsilon: Vec::new(),
    };
    let fixed_own = part(&*bars, total, n * own_len(a));
    gpu.stream().zero(&mut spares.zero_dm3)?;

    #[expect(clippy::disallowed_methods, reason = "a report a direction")]
    let mut reports = Vec::with_capacity(count);
    #[expect(clippy::disallowed_methods, reason = "ṗ, n numbers a direction")]
    let mut p_dot = Vec::with_capacity(count * n);
    for (k, dot) in dots.iter().enumerate() {
        let dot_f3s = dot.f3s.ok_or_else(no_f3s)?;
        let dot_pairs = dot.qd.uniform_pairs(&dot_f3s);
        let mut h_k = part_mut(h_t, k * m2, m2);
        let mut lambda_k = part_mut(lambda_t, k * bq, bq);
        let mut y_k = part_mut(y_t, k * ny, ny);
        let at = QdPoint {
            f,
            weights,
            w_dot: w_dot.map(|w| &w[k * n..(k + 1) * n]),
            gamma_bar: &base.gamma_bar,
            gammas: &gammas,
            strings,
            vectors,
            c_dot: part(&c_dot, k * ny, ny),
            steps: &steps[k * n..(k + 1) * n],
            x: &x.qd,
            dot: &dot.qd,
            fixed: &fixed,
            fixed_own,
            fixed_pairs: part(&fixed_pairs, 0, ub),
        };
        let pairs = UniformPairs {
            x: &x_pairs,
            dot: &dot_pairs,
        };
        let slot = Slot {
            h: &mut h_k,
            lambda: &mut lambda_k,
            y: &mut y_k,
        };
        let mut room = QdScratch {
            pairs_dot: &mut pairs_dot,
            spares: &mut spares,
            host: &mut *host,
            work: &mut work,
        };
        let (report, p_k) =
            qd_uniform_sweep(gpu, &at, pairs, &mut hvp, &mut *bar_dot, slot, &mut room)?;
        reports.push(report);
        p_dot.extend(p_k);
    }
    Ok((base, reports, p_dot))
}

/// The uniform pairs' inputs at the value and along one direction, n² each.
#[derive(Clone, Copy)]
struct UniformPairs<'r> {
    x: &'r [EnergyInputs<'r>],
    dot: &'r [EnergyInputs<'r>],
}

/// One direction's uniform QD sweep (the module's "The QD body", the
/// uniform pairs): the uniform walk's second order onto Ė's n² sets, the
/// shared fields' and each root's own in `bar_dot`, the pairs' in the
/// room's `pairs_dot`, and onto Λ̇; every pair's and other root's h1eff and
/// h2e Ė onto the shared ones and each pair's traces folded; each
/// unordered pair's Ė and Ē through [`uniform_pair_fold_tangent`] onto ẏ
/// and (tu|vw)'s bar; then [`qd_roots_back`].
fn qd_uniform_sweep<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, R>(
    gpu: &GpuResources,
    at: &QdPoint<'_, impl DeviceSlice<f64>>,
    pairs: UniformPairs<'_>,
    hvp: &mut impl FnMut(
        (&QdBuilt<'_>, &[EnergyInputs<'_>]),
        (&QdBuilt<'_>, &[EnergyInputs<'_>]),
        &mut [EnergyBars<'_>],
        (&mut PartMut<'_, f64>, usize),
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<R>,
    bar_dot: &mut impl DeviceSliceMut<f64>,
    slot: Slot<'_, '_>,
    room: &mut QdScratch<'_, '_, '_, '_, H>,
) -> Result<(R, Vec<f64>)> {
    let s = at.x.built.shape;
    let n = at.weights.len();
    let ub = uniform_bars_len(s.a, n);
    let stream = gpu.stream();
    stream.zero(&mut *slot.h)?;
    stream.zero(&mut *slot.lambda)?;
    stream.zero(&mut *slot.y)?;
    let (_, bars_len) = qd_adjoint::arrays_len(at.f, n);
    let mut bars = part_mut(bar_dot, 0, bars_len);
    stream.zero(&mut bars)?;
    let mut pair_bars = part_mut(room.pairs_dot, 0, ub);
    stream.zero(&mut pair_bars)?;
    let lens = qd_bars_lens(&s, n);
    let pair_lens = uniform_bars_lens(s.a, n);
    fb_mcscf::cut(
        bars,
        &lens,
        Vec::new(),
        |runs: &mut [PartMut<'_, f64>]| {
            let (shared, owns) = runs.split_at_mut(Field::ALL.len());
            #[expect(
                clippy::disallowed_macros,
                reason = "the orbital energies' bars' tangents, a double an orbital"
            )]
            let frame = Frame {
                e_core: vec![0.0; s.c],
                e_virt: vec![0.0; s.v],
                traces: false,
            };
            let mut bars = QdBars {
                shared,
                owns,
                frame,
            };
            let report = fb_mcscf::cut(
                pair_bars,
                &pair_lens,
                Vec::new(),
                |pair_runs: &mut [PartMut<'_, f64>]| -> Result<R> {
                    // The walk's second order onto Ė: each root's own RDMs'
                    // on its set and the shared fields' on root 0's, the
                    // pairs' on theirs.
                    let report = {
                        let mut own = root_bar_sets(UNIFORM_WHO, &mut bars)?;
                        let mut sets = uniform_sets(&mut own, pair_runs)?;
                        hvp(
                            (at.x, pairs.x),
                            (at.dot, pairs.dot),
                            &mut sets,
                            (&mut *slot.lambda, 0),
                            room.host,
                            room.work,
                        )?
                    };

                    // The pairs' and other roots' h1eff and h2e Ė onto the
                    // shared ones, each pair's traces folded.
                    {
                        let (low, high) = bars.shared.split_at_mut(Field::H1e as usize);
                        let onto = EffectiveBars {
                            h1e: &mut high[0],
                            h2e: &mut low[Field::H2e as usize],
                        };
                        uniform_gathered(gpu, at.f, at.x, pairs.x, pair_runs, onto, room.work)?;
                    }

                    // Each unordered pair: Ė and Ē through the fold's
                    // tangent onto ẏ_I, ẏ_J and (tu|vw)'s bar.
                    let eri_bar = &mut bars.shared[Field::Eri as usize];
                    let y_k = &mut *slot.y;
                    uniform_folds_back(gpu, at, pairs, pair_runs, eri_bar, y_k, room.work)?;
                    Ok(report)
                },
            )?;
            let p_dot = qd_roots_back(gpu, at, bars, slot, room.spares, room.host, room.work)?;
            Ok((report, p_dot))
        },
    )
}

/// Each unordered pair of a uniform sweep: its Ė in `pair_runs` and Ē's
/// pair bars through [`uniform_pair_fold_tangent`] onto ẏ_I and ẏ_J in
/// `y_k` and (tu|vw)'s bar `eri_bar`.
fn uniform_folds_back(
    gpu: &GpuResources,
    at: &QdPoint<'_, impl DeviceSlice<f64>>,
    pairs: UniformPairs<'_>,
    pair_runs: &mut [PartMut<'_, f64>],
    eri_bar: &mut PartMut<'_, f64>,
    y_k: &mut PartMut<'_, f64>,
    work: &mut PartMut<'_, f64>,
) -> Status {
    let (x, dot) = (at.x, at.dot);
    let a = x.built.shape.a;
    let (a2, a4, a6) = (a * a, a.pow(4), a.pow(6));
    let n = at.weights.len();
    let n_det = at.vectors.len() / n;
    let c = |r: usize| part(at.vectors, r * n_det, n_det);
    let u = |r: usize| part(&at.c_dot, r * n_det, n_det);
    // A point pair's run k of the unordered pair's order: dm3, f3ca, f3ac.
    let point_run = |ordered: usize, k: usize| {
        let per = 2 * (a2 + a4) + 3 * a6;
        part(&at.fixed_pairs, ordered * per + 2 * (a2 + a4) + k * a6, a6)
    };
    let index = |i: usize, j: usize| i * (n - 1) + j - usize::from(j > i);
    let (eri, delta) = (x.built.get(F::Eri), x.built.get(F::DeltaA));
    let eri_dot = dot.built.get(F::Eri);
    for (bra, ket) in off_diagonal(n).filter(|(i, j)| i < j) {
        let (lo, hi) = (index(bra, ket), index(ket, bra));
        let PairRuns {
            mine: [d3, dca, dac],
            theirs: [o3, oca, oac],
        } = uniform_pair_runs(pair_runs, n, bra, ket)?;
        let (mut y_lo, mut y_hi) = split_at_mut(y_k, ket * n_det);
        uniform_pair_fold_tangent(
            gpu,
            at.f,
            at.strings,
            ((c(bra), c(ket)), (u(bra), u(ket)), Parity::None),
            (eri, delta, pairs.x[bra * n + ket].dm3),
            (eri_dot, pairs.dot[bra * n + ket].dm3),
            [
                point_run(lo, 0),
                point_run(lo, 1),
                point_run(lo, 2),
                point_run(hi, 0),
                point_run(hi, 1),
                point_run(hi, 2),
            ],
            ([d3, dca, dac], (o3, part(&*oca, 0, a6), part(&*oac, 0, a6))),
            (
                &mut part_mut(&mut y_lo, bra * n_det, n_det),
                &mut part_mut(&mut y_hi, 0, n_det),
                &mut *eri_bar,
            ),
            work,
        )?;
    }
    Ok(())
}
