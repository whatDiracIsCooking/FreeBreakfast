//! Runs a state average's adjoint backwards along directions of its integrals,
//! the pair walk and its second order passed in.
//!
//! # The QD body
//!
//! [`qd_adjoint_tangent`] is [`adjoint_tangent`] over a state average
//! (`docs/nevpt2_hessian.md`, "The Hessian-vector product"; the README's
//! "The SC-QD Hessian-vector product in (h, B, {c_r})"): the tangent of
//! [`qd_adjoint()`]'s h̄, Λ and every root's raw ȳ_r, E\[W\]'s adjoint at
//! any W, along (ḣ, Ḃ, {ċ_r}) and the weight slot, the pair walk backwards
//! and its second order passed in, so SC-QD's walk and PC-QD's
//! feed the one body. The kept pass is [`qd_adjoint()`]'s bars (the shared
//! ones and each root's own RDMs', folded) and each ordered pair's
//! transition bars, kept as the walk hands them over and folded into dm3's
//! by the traces' adjoint. Per direction:
//!
//! - **Jᵀ Ė**: the pair walk's second order along [`qd_builders_tangent`]'s
//!   tangent onto the shared bars, each root's own and Λ̇, each pair's
//!   transition bars' tangent folded and through `trans_rdm3_adjoint` at
//!   (c_M, c_N) onto ẏ_M and ẏ_N; the frame and the table backwards but the
//!   traces, γ̄_SA's tangent collecting in the shared dm1 bar; each root's
//!   own step, w_r γ̄_SA's tangent onto its dm1 bar, the traces' adjoint
//!   and `rdm3_adjoint` at c_r onto ẏ_r; then the integrals, as one root's.
//! - **J̇ᵀ Ē**: the table's one-slot terms at the shared Ē; each root's
//!   (tu|vw) tangent and its bra/ket share at c_r ± s ċ_r by polarization,
//!   at its own Ē, as one root's; and each pair's at its fixed dm3 bar: the
//!   transition dm3 is bilinear in (bra, ket), so one `trans_rdm3_adjoint`
//!   at (ċ_M, ċ_N) is both roots' share.
//!
//! **The weight slot** is the direction's fourth entry, the weights'
//! tangent ẇ as [`qd_builders_tangent`] takes it (`docs/nevpt2_hessian.md`,
//! "Dynamic weights"): γ_SA = Σ_r w_r γ_r is where E\[W\] reads a weight,
//! so ẇ moves γ_SA, ε and f^SA in the builders' tangent, whose Ė runs back
//! as any direction's, and its one-slot term is ẇ_r γ̄_SA onto each root's
//! dm1 bar beside w_r γ̄_SA's tangent. With none, or ẇ = 0, it is the
//! fixed-weight path. Beside h̄, Λ and ȳ's tangents the body returns
//! E\[W\]'s share of **ṗ**, the tangent of the explicit weight derivative
//! p_r = ∂E\[W\]/∂w_r = ⟨γ̄_SA, γ_r⟩:
//!
//! ```text
//! ṗ_r = ⟨γ̄̇_SA, γ_r⟩ + ⟨γ̄_SA, γ̇_r⟩
//! ```
//!
//! γ̄̇_SA the shared dm1 bar once the table has run back, γ̇_r the root's
//! own dm1 tangent, along the whole direction, ẇ inside it. At one root of
//! weight 1 and W = \[1\] it is [`adjoint_tangent`]'s arithmetic.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm::{Parity, rdm3_adjoint, rdm3_adjoint_scratch_len, trans_rdm3_adjoint};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_T, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::back::{Arrays, Frame, Line, RdmBars, RdmOnto, integrals_back, polarized, table_back};
#[cfg(doc)]
use super::body::adjoint_tangent;
use super::body::{Spares, spares_len};
use crate::nevpt2::adjoint::{Built, Field, Field as F, Functional, Shape, read, tile_of, whole};
use crate::nevpt2::qd_adjoint::{
    self, Handoff, QdAdjoint, QdBuilt, off_diagonal, own_len, qd_adjoint, traces_adjoint,
};
use crate::nevpt2::sc::EnergyInputs;
use crate::nevpt2::sc_adjoint::{EnergyBars, transition_len};
use crate::nevpt2::tangent::{qd_builders_tangent, qd_outputs_len};

/// [`qd_adjoint_tangent`]'s name in its errors.
const QD_WHO: &str = "nevpt2::qd_adjoint_tangent";

/// The head [`qd_adjoint_tangent`] holds over `roots` roots: each ordered
/// pair's transition bars twice (Ē's, folded, and one direction's Ė, as
/// the walk hands them over; dm1, dm2 and dm3 each), then
/// [`adjoint_tangent`]'s spares.
fn qd_held_len(s: &Shape, roots: usize, n_det: usize) -> usize {
    2 * roots * roots.saturating_sub(1) * transition_len(s.a) + spares_len(s, n_det)
}

/// Returns the `(device, pinned)` doubles of scratch
/// [`qd_adjoint_tangent`] takes over `roots` roots of `n_det` determinants
/// each.
///
/// `walks` is the more of the QD walk backwards' and of its second
/// order's. They are a held head (each ordered pair's transition bars, Ē's
/// and a direction's Ė, held whole, and
/// [`Functional::adjoint_tangent_scratch`]'s spares) and the more of
/// [`Functional::tangent_scratch`]'s and [`qd_adjoint::adjoint_scratch`]'s
/// at the walks', which take the rest in turn; pinned, the more of theirs.
///
/// ```
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::nevpt2::hessian_product::qd_adjoint_tangent_scratch;
/// use fb_mrpt::integrals::Counts;
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
///     frozen: 0,
///     electrons: 4,
///     tile_bytes: TILE_BYTES,
/// };
/// let one = qd_adjoint_tangent_scratch(&f, 1, 36, (1 << 20, 64)).unwrap();
/// let two = qd_adjoint_tangent_scratch(&f, 2, 36, (1 << 20, 64)).unwrap();
/// // Two roots hold two ordered pairs' transition bars twice.
/// assert_eq!(two.0 - one.0, 2 * 2 * (16 + 4usize.pow(4) + 4usize.pow(6)));
/// ```
///
/// # Errors
/// [`Functional::tangent_scratch`]'s and [`qd_adjoint::adjoint_scratch`]'s.
pub fn qd_adjoint_tangent_scratch(
    f: &Functional,
    roots: usize,
    n_det: usize,
    walks: (usize, usize),
) -> Result<(usize, usize)> {
    let (td, tp) = f.tangent_scratch(n_det)?;
    let (ad, ap) = qd_adjoint::adjoint_scratch(f, n_det, walks)?;
    Ok((
        qd_held_len(&Shape::of(f), roots, n_det) + td.max(ad),
        tp.max(ap),
    ))
}

/// Builds the tangent of [`qd_adjoint()`]'s h̄, Λ and every root's ȳ along
/// each direction (ḣ, Ḃ, {ċ_r}) at the point `(h_mo, b_mo, vectors)` (the
/// module's "The QD body").
///
/// They are E\[W\]'s adjoint at `weights`. The QD walk backwards and its
/// second order are passed in as `walks`.
///
/// The roots are stacked as [`qd_adjoint()`] takes them, root r at
/// `r n_det`. Direction k's ḣ is at `h_dot + k n_mo²`, its Ḃ at
/// `b_dot + k n_aux n_mo²` and every root's ċ_r at
/// `c_dot + (k n + r) n_det`, raw, as [`qd_builders_tangent`] takes them;
/// the fourth entry is the weights' tangent ẇ, direction k's ẇ_r at
/// `k n + r`, or `None` at fixed weights (the module's "The QD body").
/// First [`qd_adjoint()`] runs with `walks.0`, its
/// arrays in `value`'s head, its bars Ē kept in `bars` and each ordered
/// pair's transition bars kept as the walk hands them over, its adjoints
/// written to `adjoint`, `(h̄, Λ, ȳ)`; then [`qd_builders_tangent`] fills
/// `value` and `tangents`; then per direction `walks.1` takes the
/// value's and the direction's [`QdBuilt`] and adds Ė onto bars laid as
/// [`qd_adjoint()`] lays them (zeroed, one [`EnergyBars`] a root), Λ's
/// tangent onto Λ (zeroed) and hands each ordered pair's transition bars'
/// tangent over, returning the walk's report for that direction; the
/// sweep writes direction k's ḣ̄, Λ̇ and every root's ẏ_r at `k n_mo²`,
/// `k n_aux n_mo²` and `(k n + r) n_det` of `product`, in [`qd_adjoint()`]'s
/// layouts, ḣ̄ and each Λ̇_L symmetrized and ẏ raw. It returns
/// [`qd_adjoint()`]'s result, each direction's report and E\[W\]'s ṗ,
/// direction k's ṗ_r at `k n + r`.
///
/// `value` holds [`qd_outputs_len`] doubles, `tangents` that a direction,
/// `bars` and `bar_dot` [`qd_adjoint::arrays_len`]'s second count each;
/// `scratch` and the host end hold [`qd_adjoint_tangent_scratch`]'s at the
/// walks'.
///
/// SC's walks are
/// [`sc_effective_hamiltonian_adjoint`]
/// and [`sc_effective_hamiltonian_hvp_partnered`](crate::nevpt2::qd_hvp::sc_effective_hamiltonian_hvp_partnered), whose
/// [`QdEmptyReport`] is the report:
///
/// ```no_run
/// # use fb_core::error_handling::Result;
/// # use fb_core_gpu::budget::PinnedBuf;
/// # use fb_core_gpu::device::{GpuResources, Part, PartMut};
/// # use fb_ci::strings::DeviceStringSet;
/// # use fb_mrpt::nevpt2::adjoint::Functional;
/// # use fb_mrpt::nevpt2::hessian_product::qd_adjoint_tangent;
/// # use fb_mrpt::nevpt2::qd_adjoint::QdAdjoint;
/// # use fb_mrpt::nevpt2::qd_hvp::{QdEmptyReport, sc_effective_hamiltonian_hvp_partnered};
/// # use fb_mrpt::class::Batch;
/// # use fb_mrpt::nevpt2::sc::ClassEnergies;
/// # use fb_mrpt::nevpt2::sc_adjoint::sc_effective_hamiltonian_adjoint;
/// # #[expect(clippy::too_many_arguments)]
/// # fn run(
/// #     gpu: &GpuResources,
/// #     f: &Functional,
/// #     integrals: (Part<'_, f64>, Part<'_, f64>),
/// #     strings: (&DeviceStringSet, &DeviceStringSet),
/// #     vectors: Part<'_, f64>,
/// #     directions: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
/// #     buffers: [PartMut<'_, f64>; 4],
/// #     adjoint: [PartMut<'_, f64>; 3],
/// #     product: [PartMut<'_, f64>; 3],
/// #     host: &mut Option<PinnedBuf<f64>>,
/// #     scratch: &mut PartMut<'_, f64>,
/// # ) -> Result<(QdAdjoint<Vec<ClassEnergies>>, Vec<QdEmptyReport>, Vec<f64>)> {
/// // Two roots at weights (0.6, 0.4), W a state's R Rᵀ.
/// let (weights, w) = ([0.6, 0.4], [0.64, 0.48, 0.48, 0.36]);
/// let [mut value, mut tangents, mut bars, mut bar_dot] = buffers;
/// let [mut h_bar, mut lambda, mut y] = adjoint;
/// let [mut h_dot, mut lambda_dot, mut y_dot] = product;
/// let (h, b, c) = directions;
/// qd_adjoint_tangent(
///     gpu,
///     f,
///     &weights,
///     integrals,
///     strings,
///     &vectors,
///     (h, b, c, None),
///     (
///         |qd, bars, lambda, transition, host, scratch| {
///             sc_effective_hamiltonian_adjoint(
///                 gpu, &f.counts, &qd.blocks(), &qd.pairs(), &w, Batch::Budget, bars,
///                 lambda, transition, host, scratch,
///             )
///         },
///         |x, dot, bars, (lambda, frozen), transition, host, scratch| {
///             let (blocks, pairs) = (dot.blocks(), dot.pairs());
///             sc_effective_hamiltonian_hvp_partnered(
///                 gpu, &f.counts, &x.blocks(), &x.pairs(), &w, Batch::Budget,
///                 &[(&blocks, &pairs[..])], &[], bars,
///                 (std::slice::from_mut(lambda), frozen),
///                 |_, bra, ket, got| transition(bra, ket, got), host, scratch,
///             )
///             .map(|(_, mut reports)| reports.remove(0))
///         },
///     ),
///     (&mut value, &mut tangents, &mut bars, &mut bar_dot),
///     (&mut h_bar, &mut lambda, &mut y),
///     (&mut h_dot, &mut lambda_dot, &mut y_dot),
///     host,
///     scratch,
/// )
/// # }
/// ```
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a
/// `vectors`, a `y` or a `product`'s ẏ not one vector a root (and a
/// direction), a `scratch` under its held head, or `n_det` past the
/// BLAS's 32-bit dispatch; [`qd_adjoint()`]'s, [`qd_builders_tangent`]'s and
/// the walks'; `rdm3_adjoint`'s, `trans_rdm3_adjoint`'s, [`h2e_adjoint`]'s,
/// and an einsum's, a permute's, a gemv's or a copy's failure.
///
/// # Panics
/// [`qd_adjoint()`]'s and [`qd_builders_tangent`]'s; if the host end is not
/// home: an earlier read failed and took it.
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
    le!(qd_outputs_len(f, weights.len()), buffers.0.len())
        && le!(
            directions.0.len() / (f.n_mo() * f.n_mo()) * qd_outputs_len(f, weights.len()),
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
#[expect(
    clippy::too_many_arguments,
    reason = "qd_adjoint's, the directions, the second walk and the product"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the checks, the held head, the base adjoint with its pairs kept, the tangent and the sweeps, in order"
)]
#[expect(
    clippy::type_complexity,
    reason = "the two walks' closures, their arguments spelled out once"
)]
#[track_caller]
pub fn qd_adjoint_tangent<H, T, R>(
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
    let held = qd_held_len(&s, n, n_det);
    if n == 0
        || vectors.len() != ny
        || adjoint.2.len() != ny
        || y_t.len() != count * ny
        || scratch.len() < held
    {
        return Err(Error::config(format!(
            "{QD_WHO}: {n} roots of {n_det} determinants take vectors and ȳ of {ny} doubles, ẏ \
             of {} for {count} directions and a scratch of at least {held}; given {}, {}, {} and \
             {}",
            count * ny,
            vectors.len(),
            adjoint.2.len(),
            y_t.len(),
            scratch.len()
        )));
    }
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let n_det32 = i32::try_from(n_det).map_err(|_| {
        Error::config(format!(
            "{QD_WHO}: {n_det} determinants are past the BLAS's 32-bit dispatch"
        ))
    })?;
    let (pairs, tl) = (n * (n - 1), transition_len(a));

    let (mut head, mut work) = split_at_mut(scratch, held);
    let (mut fixed_pairs, mut rest) = split_at_mut(&mut head, pairs * tl);
    let (mut pairs_dot, mut rest) = split_at_mut(&mut rest, pairs * tl);
    let (zero_dm3, mut rest) = split_at_mut(&mut rest, a.pow(6));
    let (y0, mut rest) = split_at_mut(&mut rest, n_det);
    let (y1, mut rest) = split_at_mut(&mut rest, n_det);
    let (moved, mut rest) = split_at_mut(&mut rest, n_det);
    let (eri0, mut rest) = split_at_mut(&mut rest, a.pow(4));
    let (eri1, mut norm) = split_at_mut(&mut rest, a.pow(4));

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

    // The base point's adjoint, its bars Ē kept, and each ordered pair's
    // transition bars as the walk hands them over.
    let (arrays, _) = qd_adjoint::arrays_len(f, n);
    let base = {
        let kept = &mut fixed_pairs;
        qd_adjoint(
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
             transition: &mut Handoff<'_>,
             host: &mut Option<H>,
             scratch: &mut PartMut<'_, f64>| {
                let mut keep = |bra: usize, ket: usize, got: [Part<'_, f64>; 3]| -> Status {
                    keep_pair(gpu, (n, bra, ket), got, &mut *kept)?;
                    transition(bra, ket, got)
                };
                walk(qd, bars, lambda, &mut keep, host, scratch)
            },
            (&mut part_mut(value, 0, arrays), &mut *bars),
            adjoint,
            host,
            &mut work,
        )?
    };

    // The builders' value and every direction's tangent, and Ē's
    // transition bars folded by the traces' adjoint.
    let (x, dots) = qd_builders_tangent(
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
    let values = x.qd.pairs();
    let gammas = (0..n)
        .map(|r| read(gpu, host, &values[r * n + r].dm1))
        .collect::<Result<Vec<_>>>()?;
    let delta = x.qd.built.get(F::DeltaA);
    for (k, (bra, ket)) in off_diagonal(n).enumerate() {
        fold(
            gpu,
            (a, f.electrons),
            delta,
            &values[bra * n + ket],
            &mut part_mut(&mut fixed_pairs, k * tl, tl),
            &mut work,
        )?;
    }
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
        let mut h_k = part_mut(h_t, k * m2, m2);
        let mut lambda_k = part_mut(lambda_t, k * bq, bq);
        let mut y_k = part_mut(y_t, k * ny, ny);
        let (report, p_k) = qd_sweep(
            gpu,
            f,
            (weights, w_dot.map(|w| &w[k * n..(k + 1) * n])),
            (&base.gamma_bar, &gammas),
            (strings, vectors),
            (&x.qd, &dot.qd),
            (&fixed, fixed_own, part(&fixed_pairs, 0, pairs * tl)),
            &mut hvp,
            (bar_dot, &mut pairs_dot),
            (&mut h_k, &mut lambda_k, &mut y_k),
            (
                &mut spares,
                &steps[k * n..(k + 1) * n],
                part(&c_dot, k * ny, ny),
            ),
            host,
            &mut work,
        )?;
        reports.push(report);
        p_dot.extend(p_k);
    }
    Ok((base, reports, p_dot))
}

/// The transition bars `got` (dm1, dm2 and dm3) of the ordered pair
/// `(bra, ket)` of `n` roots copied into its run of `store`, the pairs in
/// [`off_diagonal`]'s order, [`transition_len`] doubles each.
fn keep_pair(
    gpu: &GpuResources,
    (n, bra, ket): (usize, usize, usize),
    got: [Part<'_, f64>; 3],
    store: &mut PartMut<'_, f64>,
) -> Status {
    let len: usize = got.iter().map(DeviceSlice::len).sum();
    let k = bra * (n - 1) + ket - usize::from(ket > bra);
    let mut at = k * len;
    for g in got {
        gpu.stream()
            .copy_device(&mut part_mut(store, at, g.len()), &g)?;
        at += g.len();
    }
    Ok(())
}

/// One ordered pair's transition bars in `slot` (dm1, dm2, dm3) folded
/// into its dm3 bar by the traces' adjoint over the pair's inputs
/// `values`, as [`qd_adjoint()`]'s hand-off folds them.
pub(super) fn fold(
    gpu: &GpuResources,
    (a, electrons): (usize, usize),
    delta: Part<'_, f64>,
    values: &EnergyInputs<'_>,
    slot: &mut PartMut<'_, f64>,
    work: &mut PartMut<'_, f64>,
) -> Status {
    let (dm1, mut rest) = split_at_mut(slot, a * a);
    let (mut dm2, mut dm3) = split_at_mut(&mut rest, a.pow(4));
    traces_adjoint(
        gpu,
        (a, 1.0 / electrons as f64),
        delta,
        (values.dm2, values.dm3),
        part(&dm1, 0, a * a),
        &mut dm2,
        &mut dm3,
        work,
    )
}

/// `onto += from`, both `from.len()` long.
pub(super) fn add_onto(
    gpu: &GpuResources,
    from: &impl DeviceSlice<f64>,
    onto: &mut impl DeviceSliceMut<f64>,
) -> Status {
    fb_recipes::axpy(gpu, 1.0, from, &mut part_mut(onto, 0, from.len()))
}

/// One direction's QD sweep (the module's "The QD body"): the pair walk's
/// second order onto Ė in `bar_dot` and Λ̇, each pair's transition bars'
/// tangent kept in `pairs_dot`; each pair's Ė folded and onto ẏ_bra and
/// ẏ_ket at the roots, and Ē's at the direction's (ċ_bra, ċ_ket); the
/// frame and the table but the traces backwards; each root's own RDM
/// step, as [`sweep`]'s at its root with w_r γ̄_SA's tangent onto its dm1
/// bar first; then the integrals, into `(h_k, lambda_k, y_k)`.
#[expect(
    clippy::too_many_arguments,
    reason = "the weights, the strings and the roots, the arrays, Ē, the walk, Ė, the product, the spares, the host end and the work"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the walk, the pairs, the frame and the table, the roots' own, then the integrals, in order"
)]
pub(super) fn qd_sweep<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, R>(
    gpu: &GpuResources,
    f: &Functional,
    (weights, w_dot): (&[f64], Option<&[f64]>),
    (gamma_bar, gammas): (&[f64], &[Vec<f64>]),
    (strings, vectors): ((&DeviceStringSet, &DeviceStringSet), &impl DeviceSlice<f64>),
    (x, dot): (&QdBuilt<'_>, &QdBuilt<'_>),
    (fixed, fixed_own, fixed_pairs): (&Built<'_>, Part<'_, f64>, Part<'_, f64>),
    hvp: &mut impl FnMut(
        &QdBuilt<'_>,
        &QdBuilt<'_>,
        &mut [EnergyBars<'_>],
        (&mut PartMut<'_, f64>, usize),
        &mut Handoff<'_>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<R>,
    (bar_dot, pairs_dot): (&mut impl DeviceSliceMut<f64>, &mut PartMut<'_, f64>),
    (h_k, lambda_k, y_k): (
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
    ),
    (spares, steps, cd): (&mut Spares<'_>, &[Option<f64>], Part<'_, f64>),
    host: &mut Option<H>,
    work: &mut PartMut<'_, f64>,
) -> Result<(R, Vec<f64>)> {
    let s = x.built.shape;
    let a = s.a;
    let (a2, a4, a6) = (a * a, a.pow(4), a.pow(6));
    let n = weights.len();
    let n_det = vectors.len() / n;
    let tl = transition_len(a);
    let stream = gpu.stream();
    stream.zero(h_k)?;
    stream.zero(lambda_k)?;
    stream.zero(y_k)?;
    let (_, bars_len) = qd_adjoint::arrays_len(f, n);
    let mut bars = part_mut(bar_dot, 0, bars_len);
    stream.zero(&mut bars)?;
    let c = |r: usize| part(vectors, r * n_det, n_det);
    let u = |r: usize| part(&cd, r * n_det, n_det);
    let x_pairs = x.pairs();
    let delta = x.built.get(F::DeltaA);
    let lens: Vec<usize> = s
        .lens()
        .into_iter()
        .chain((0..n).flat_map(|_| [a2, a4, a6, a6, a6, 0, 0, 0, 0, 0]))
        .collect();
    fb_mcscf::cut(
        bars,
        &lens,
        Vec::new(),
        |runs: &mut [PartMut<'_, f64>]| {
            let (shared, owns) = runs.split_at_mut(Field::ALL.len());

            // The pair walk's second order onto Ė, each root's own RDMs' on
            // its set and the shared fields' on root 0's, onto Λ̇, and each
            // pair's transition bars' tangent kept.
            #[expect(
                clippy::disallowed_macros,
                reason = "the orbital energies' bars' tangents, a double an orbital"
            )]
            let (mut e_core, mut e_virt) = (vec![0.0; s.c], vec![0.0; s.v]);
            let report = {
                let [
                    ..,
                    h2e_b,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    h1e_b,
                    sr_b,
                    _,
                    _,
                    _,
                    _,
                    si_b,
                    sir_b,
                ] = <&mut [PartMut<'_, f64>; 27]>::try_from(&mut *shared).map_err(|_| {
                    Error::config(format!("{QD_WHO}: the shared bars are not laid out"))
                })?;
                let mut first = Some([h1e_b, h2e_b, sr_b, si_b, sir_b].map(|b| whole(b)));
                let mut energies = Some((&mut e_core[..], &mut e_virt[..]));
                let mut energy_bars = owns
                    .chunks_mut(10)
                    .map(|chunk| {
                        let [dm1, dm2, dm3, f3ca, f3ac, x1, x2, x3, x4, x5] =
                            <&mut [PartMut<'_, f64>; 10]>::try_from(chunk).map_err(|_| {
                                Error::config(format!("{QD_WHO}: a root's bars are not laid out"))
                            })?;
                        let [h1e, h2e, h1e_v_sr, h1e_v_si, h1e_v_sir] = first
                            .take()
                            .unwrap_or_else(|| [x1, x2, x3, x4, x5].map(|b| whole(b)));
                        let (e_core, e_virt): (&mut [f64], &mut [f64]) =
                            energies.take().unwrap_or((&mut [], &mut []));
                        Ok(EnergyBars {
                            h1e,
                            h2e,
                            h1e_v_sr,
                            h1e_v_si,
                            h1e_v_sir,
                            dm1: whole(dm1),
                            dm2: whole(dm2),
                            dm3: whole(dm3),
                            f3ca: whole(f3ca),
                            f3ac: whole(f3ac),
                            e_core,
                            e_virt,
                        })
                    })
                    .collect::<Result<Vec<EnergyBars<'_>>>>()?;
                let mut keep = |bra: usize, ket: usize, got: [Part<'_, f64>; 3]| -> Status {
                    keep_pair(gpu, (n, bra, ket), got, &mut *pairs_dot)
                };
                hvp(
                    x,
                    dot,
                    &mut energy_bars,
                    (lambda_k, 0),
                    &mut keep,
                    host,
                    work,
                )?
            };

            // Each pair: Ė folded and through the bra/ket adjoint at the roots
            // onto ẏ_bra and ẏ_ket, Jᵀ Ė; and Ē's at the direction's
            // (ċ_bra, ċ_ket), J̇ᵀ Ē, bilinear in (bra, ket), so one call is
            // both roots' tangent.
            let Spares { y: [y0, y1], .. } = &mut *spares;
            let moves = steps.iter().any(Option::is_some);
            for (k, (bra, ket)) in off_diagonal(n).enumerate() {
                let mut slot = part_mut(pairs_dot, k * tl, tl);
                fold(
                    gpu,
                    (a, f.electrons),
                    delta,
                    &x_pairs[bra * n + ket],
                    &mut slot,
                    work,
                )?;
                let tile = |w| rdm3_adjoint_scratch_len(a, n_det, w, Parity::None, false);
                let at = [
                    Some((c(bra), c(ket), part(&slot, a2 + a4, a6))),
                    moves.then(|| (u(bra), u(ket), part(&fixed_pairs, k * tl + a2 + a4, a6))),
                ];
                for (bra_v, ket_v, dm3_bar) in at.into_iter().flatten() {
                    trans_rdm3_adjoint(
                        gpu,
                        strings,
                        (&bra_v, &ket_v),
                        (Parity::None, Parity::None),
                        &dm3_bar,
                        (&mut *y0, &mut *y1),
                        &mut tile_of(f.tile_bytes, work, n_det, tile),
                    )?;
                    add_onto(gpu, &*y0, &mut part_mut(y_k, bra * n_det, n_det))?;
                    add_onto(gpu, &*y1, &mut part_mut(y_k, ket * n_det, n_det))?;
                }
            }

            let p_dot = qd_roots_back(
                gpu,
                f,
                (weights, w_dot),
                (gamma_bar, gammas),
                (strings, vectors, cd),
                (x, dot),
                (fixed, fixed_own),
                (shared, owns),
                (e_core, e_virt),
                (h_k, lambda_k, y_k),
                (&mut *spares, steps),
                host,
                work,
            )?;
            Ok((report, p_dot))
        },
    )
}

/// ṗ_r = ⟨γ̄̇_SA, γ_r⟩ + ⟨γ̄_SA, γ̇_r⟩ a root, E[W]'s weight row: γ̄̇_SA read
/// from `gamma_bar_dot` and each γ̇_r from `dot`'s diagonal pair.
fn weight_row<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    host: &mut Option<H>,
    gamma_bar_dot: &Part<'_, f64>,
    dot: &QdBuilt<'_>,
    gamma_bar: &[f64],
    gammas: &[Vec<f64>],
) -> Result<Vec<f64>> {
    let n = gammas.len();
    let gamma_bar_dot = read(gpu, host, gamma_bar_dot)?;
    let dot_pairs = dot.pairs();
    (0..n)
        .map(|r| {
            let gamma_dot = read(gpu, host, &dot_pairs[r * n + r].dm1)?;
            let along = |p: &[f64], q: &[f64]| -> f64 { p.iter().zip(q).map(|(p, q)| p * q).sum() };
            Ok(along(&gamma_bar_dot, &gammas[r]) + along(gamma_bar, &gamma_dot))
        })
        .collect()
}

/// A root's dm1 bar's tangent: `weight` γ̄_SA's tangent `gamma` onto
/// `dm1_b`, and the weight slot's one-slot term, `rate` γ̄_SA at Ē's bar,
/// where the weight moves.
fn own_dm1_bar(
    gpu: &GpuResources,
    a: usize,
    weight: f64,
    rate: Option<f64>,
    gamma: &Part<'_, f64>,
    fixed: &Built<'_>,
    dm1_b: &mut PartMut<'_, f64>,
) -> Status {
    let square = Block::whole(&[a, a]);
    permute(gpu, weight, (gamma, &square), 1.0, (&mut *dm1_b, &square))?;
    // The weight slot's one-slot term: ẇ_r γ̄_SA at Ē's bar.
    if let Some(rate) = rate.filter(|&w| w != 0.0) {
        let bar = fixed.get(F::Dm1);
        let gamma = part(&bar, 0, a * a);
        permute(gpu, rate, (&gamma, &square), 1.0, (dm1_b, &square))?;
    }
    Ok(())
}

/// A QD sweep's rest once its pairs are folded (the module's "The QD
/// body"): the frame and the table but the traces backwards over the
/// shared bars `shared`, ṗ, each root's own RDM step over `owns` and the
/// integrals, into `(h_k, lambda_k, y_k)`; it returns ṗ. [`qd_sweep`]'s and
/// [`qd_uniform_sweep`]'s, whose pairs differ.
#[expect(
    clippy::too_many_arguments,
    reason = "the weights, γ, the roots, the arrays, the bars, ε's bars, the product, the spares, the host end and the work"
)]
pub(super) fn qd_roots_back<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (weights, w_dot): (&[f64], Option<&[f64]>),
    (gamma_bar, gammas): (&[f64], &[Vec<f64>]),
    (strings, vectors, cd): (
        (&DeviceStringSet, &DeviceStringSet),
        &impl DeviceSlice<f64>,
        Part<'_, f64>,
    ),
    (x, dot): (&QdBuilt<'_>, &QdBuilt<'_>),
    (fixed, fixed_own): (&Built<'_>, Part<'_, f64>),
    (shared, owns): (&mut [PartMut<'_, f64>], &mut [PartMut<'_, f64>]),
    (e_core, e_virt): (Vec<f64>, Vec<f64>),
    (h_k, lambda_k, y_k): (
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
    ),
    (spares, steps): (&mut Spares<'_>, &[Option<f64>]),
    host: &mut Option<H>,
    work: &mut PartMut<'_, f64>,
) -> Result<Vec<f64>> {
    let a = x.built.shape.a;
    let (a2, a4, a6) = (a * a, a.pow(4), a.pow(6));
    let n = weights.len();
    let n_det = vectors.len() / n;
    let own = own_len(a);
    let c = |r: usize| part(vectors, r * n_det, n_det);
    let u = |r: usize| part(&cd, r * n_det, n_det);
    let xs = Arrays {
        f,
        x: &x.built,
        dot: &dot.built,
        fixed,
    };
    let x_pairs = x.pairs();
    let delta = x.built.get(F::DeltaA);
    // 1. to 3. The frame and the table but the traces backwards, and
    // B_cc's diagonal: γ̄_SA's tangent collects in the shared dm1 bar.
    let frame = Frame {
        e_core,
        e_virt,
        traces: false,
    };
    table_back(gpu, xs, shared, frame, h_k, host, work)?;

    // ṗ_r = ⟨γ̄̇_SA, γ_r⟩ + ⟨γ̄_SA, γ̇_r⟩, E[W]'s weight row.
    let gamma_bar_dot = part(&shared[Field::Dm1 as usize], 0, a2);
    let p_dot = weight_row(gpu, host, &gamma_bar_dot, dot, gamma_bar, gammas)?;

    // 4. Each root's own: w_r γ̄_SA's tangent onto its dm1 bar, the
    // traces backwards, its RDMs' Ė onto ẏ_r and (tu|vw)'s bar; then
    // (tu|vw)'s tangent at Ē's f3 bars, dm3's zero, and Ē's bra/ket
    // share at c_r ± s ċ_r by polarization.
    let len = |w| rdm3_adjoint_scratch_len(a, n_det, w, Parity::None, true);
    for (r, chunk) in owns.chunks_mut(10).enumerate() {
        let [dm1_b, dm2_b, dm3_b, f3ca_b, f3ac_b, ..] =
            <&mut [PartMut<'_, f64>; 10]>::try_from(chunk)
                .map_err(|_| Error::config(format!("{QD_WHO}: a root's bars are not laid out")))?;
        let gamma = part(&shared[Field::Dm1 as usize], 0, a2);
        let rate = w_dot.map(|w| w[r]);
        own_dm1_bar(gpu, a, weights[r], rate, &gamma, fixed, dm1_b)?;
        let at = &x_pairs[r * n + r];
        traces_adjoint(
            gpu,
            (a, 1.0 / f.electrons as f64),
            delta,
            (at.dm2, at.dm3),
            part(dm1_b, 0, a2),
            dm2_b,
            dm3_b,
            work,
        )?;
        let mut y_r = part_mut(y_k, r * n_det, n_det);
        let Spares {
            zero_dm3,
            y: [y0, _],
            eri: [eri0, _],
            ..
        } = &mut *spares;
        rdm3_adjoint(
            gpu,
            strings,
            (&c(r), Parity::None),
            &x.built.get(F::Eri),
            &part(dm3_b, 0, a6),
            Some((part(f3ca_b, 0, a6), part(f3ac_b, 0, a6), None)),
            &mut *y0,
            &mut *eri0,
            &mut tile_of(f.tile_bytes, work, n_det, len),
        )?;
        add_onto(gpu, &*y0, &mut y_r)?;
        add_onto(gpu, &*eri0, &mut shared[Field::Eri as usize])?;
        let fixed_at = |k: usize| part(&fixed_own, r * own + a2 + a4 + k * a6, a6);
        let fixed_f3 = || Some((fixed_at(1), fixed_at(2), None));
        rdm3_adjoint(
            gpu,
            strings,
            (&c(r), Parity::None),
            &dot.built.get(F::Eri),
            &*zero_dm3,
            fixed_f3(),
            &mut *y0,
            &mut *eri0,
            &mut tile_of(f.tile_bytes, work, n_det, len),
        )?;
        add_onto(gpu, &*y0, &mut y_r)?;
        let line = Line {
            strings,
            vector: &c(r),
            c_dot: u(r),
            step: steps[r],
        };
        let bars = RdmBars {
            eri: x.built.get(F::Eri),
            dm3: fixed_at(0),
            f3ca: fixed_at(1),
            f3ac: fixed_at(2),
        };
        let onto = RdmOnto {
            y: &mut y_r,
            eri: &mut shared[Field::Eri as usize],
        };
        polarized(gpu, &line, &bars, spares, onto, work, f.tile_bytes)?;
    }

    // 5. and 6. (tu|vw)'s bar onto h2e's, the integrals backwards, and
    // the symmetrization.
    integrals_back(gpu, xs, shared, h_k, lambda_k, work)?;
    Ok(p_dot)
}
