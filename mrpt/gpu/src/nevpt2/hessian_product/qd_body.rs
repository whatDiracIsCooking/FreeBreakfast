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
use fb_ci::rdm::Parity;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};

use super::back::Slot;
#[cfg(doc)]
use super::body::adjoint_tangent;
use super::body::{Spares, polarization_steps, spares_len};
use super::qd_sweep::{QdFolded, QdScratch, QdTriple, QdWhole, qd_sweep};
use crate::functional::{Functional, traces_adjoint};
use crate::inputs::{EnergyBars, EnergyInputs};
use crate::nevpt2::adjoint::{Built, Field as F, Shape, read};
use crate::nevpt2::qd_adjoint::{
    self, Handoff, QdAdjoint, QdBuilt, off_diagonal, own_len, qd_adjoint,
};
use crate::nevpt2::sc_adjoint::transition_len;
use crate::nevpt2::tangent::{qd_builders_tangent, qd_outputs_len};

/// [`qd_adjoint_tangent`]'s name in its errors.
pub(super) const QD_WHO: &str = "nevpt2::qd_adjoint_tangent";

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
/// use fb_mrpt::functional::Functional;
/// use fb_mrpt::integrals::{Counts, TILE_BYTES};
/// use fb_mrpt::nevpt2::hessian_product::qd_adjoint_tangent_scratch;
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
/// # use fb_mrpt::class::Batch;
/// # use fb_mrpt::functional::Functional;
/// # use fb_mrpt::nevpt2::hessian_product::qd_adjoint_tangent;
/// # use fb_mrpt::nevpt2::qd_adjoint::QdAdjoint;
/// # use fb_mrpt::nevpt2::qd_hvp::{QdEmptyReport, sc_effective_hamiltonian_hvp_partnered};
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
    reason = "qd_adjoint's, the directions, the second walk and the product; its callers are outside this file group"
)]
#[expect(
    clippy::type_complexity,
    reason = "the two walks' closures, their arguments spelled out once; its callers are outside this file group"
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
    let a = s.a;
    let n = weights.len();
    let n_det = strings.0.strings().len() * strings.1.strings().len();
    let ny = n * n_det;
    let count = h_dot.len() / (s.m() * s.m());
    let (value, tangents, bars, bar_dot) = buffers;
    let held = qd_held_len(&s, n, n_det);
    if n == 0
        || vectors.len() != ny
        || adjoint.2.len() != ny
        || product.2.len() != count * ny
        || scratch.len() < held
    {
        return Err(Error::config(format!(
            "{QD_WHO}: {n} roots of {n_det} determinants take vectors and ȳ of {ny} doubles, ẏ \
             of {} for {count} directions and a scratch of at least {held}; given {}, {}, {} and \
             {}",
            count * ny,
            vectors.len(),
            adjoint.2.len(),
            product.2.len(),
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

    let (mut head, work) = split_at_mut(scratch, held);
    let (fixed_pairs, mut rest) = split_at_mut(&mut head, pairs * tl);
    let (pairs_dot, mut rest) = split_at_mut(&mut rest, pairs * tl);
    let (zero_dm3, mut rest) = split_at_mut(&mut rest, a.pow(6));
    let (y0, mut rest) = split_at_mut(&mut rest, n_det);
    let (y1, mut rest) = split_at_mut(&mut rest, n_det);
    let (moved, mut rest) = split_at_mut(&mut rest, n_det);
    let (eri0, mut rest) = split_at_mut(&mut rest, a.pow(4));
    let (eri1, mut norm) = split_at_mut(&mut rest, a.pow(4));

    // Each ċ_r's polarization step, 1 / ‖ċ_r‖, none where ċ_r is zero.
    let steps = polarization_steps(gpu, &c_dot, count * n, n_det, n_det32, &mut norm, host)?;
    let spares = Spares {
        zero_dm3,
        y: [y0, y1],
        eri: [eri0, eri1],
        moved,
    };
    let mut held = QdHeld {
        fixed_pairs,
        pairs_dot,
        spares,
        host,
        work,
    };
    let at = QdWhole {
        f,
        weights,
        integrals,
        strings,
        vectors,
        h_dot,
        b_dot,
        c_dot,
        w_dot,
        steps: &steps,
    };

    let base = qd_kept_base(gpu, &at, walk, value, bars, adjoint.into(), &mut held)?;
    let folded = qd_folded(
        gpu,
        &at,
        &base.gamma_bar,
        value,
        tangents,
        &*bars,
        &mut held,
    )?;
    let (reports, p_dot) = qd_sweeps(
        gpu,
        &at,
        &folded,
        &mut hvp,
        bar_dot,
        product.into(),
        &mut held,
    )?;
    Ok((base, reports, p_dot))
}

/// [`qd_adjoint_tangent`]'s scratch, carved: the held head's pair bars and
/// spares, the host end and the work past the head.
struct QdHeld<'s, 'h, H> {
    /// Ē's pair bars, kept as the walk hands them over and then folded.
    fixed_pairs: PartMut<'s, f64>,
    /// One direction's Ė's pair bars.
    pairs_dot: PartMut<'s, f64>,
    spares: Spares<'s>,
    host: &'h mut Option<H>,
    work: PartMut<'s, f64>,
}

/// The base point's adjoint through `walk`, its arrays in `value`'s head,
/// its bars Ē kept in `bars`, and each ordered pair's transition bars kept
/// in the held pair bars as the walk hands them over.
#[track_caller]
fn qd_kept_base<H, T>(
    gpu: &GpuResources,
    at: &QdWhole<'_, impl DeviceSlice<f64>>,
    walk: impl FnOnce(
        &QdBuilt<'_>,
        &mut [EnergyBars<'_>],
        (&mut PartMut<'_, f64>, usize),
        &mut Handoff<'_>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<T>,
    value: &mut impl DeviceSliceMut<f64>,
    bars: &mut impl DeviceSliceMut<f64>,
    adjoint: QdTriple<
        '_,
        impl DeviceSliceMut<f64>,
        impl DeviceSliceMut<f64>,
        impl DeviceSliceMut<f64>,
    >,
    held: &mut QdHeld<'_, '_, H>,
) -> Result<QdAdjoint<T>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let n = at.weights.len();
    let (arrays, _) = qd_adjoint::arrays_len(at.f, n);
    let kept = &mut held.fixed_pairs;
    qd_adjoint(
        gpu,
        at.f,
        at.weights,
        at.integrals,
        at.strings,
        // The Hessian's callers do not carry the roots' parity yet: none.
        (at.vectors, Parity::None),
        |qd: &QdBuilt<'_>,
         bars: &mut [EnergyBars<'_>],
         lambda: (&mut PartMut<'_, f64>, usize),
         transition: &mut Handoff<'_>,
         host: &mut Option<H>,
         scratch: &mut PartMut<'_, f64>| {
            let mut keep = |bra: usize, ket: usize, got: [Part<'_, f64>; 3]| -> Status {
                keep_pair(gpu, n, bra, ket, got, &mut *kept)?;
                transition(bra, ket, got)
            };
            walk(qd, bars, lambda, &mut keep, host, scratch)
        },
        (&mut part_mut(value, 0, arrays), &mut *bars),
        (adjoint.h, adjoint.lambda, adjoint.y),
        held.host,
        &mut held.work,
    )
}

/// The builders' value and every direction's tangent in `value` and
/// `tangents`, each root's γ_r read, and Ē's kept pair bars folded by the
/// traces' adjoint: with γ̄_SA `gamma_bar` and Ē's bars `bars`, what the
/// sweeps read at the point.
#[track_caller]
fn qd_folded<'r, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    at: &QdWhole<'_, impl DeviceSlice<f64>>,
    gamma_bar: &'r [f64],
    value: &'r mut impl DeviceSliceMut<f64>,
    tangents: &'r mut impl DeviceSliceMut<f64>,
    bars: &'r impl DeviceSlice<f64>,
    held: &mut QdHeld<'_, '_, H>,
) -> Result<QdFolded<'r>> {
    let (f, n) = (at.f, at.weights.len());
    let s = Shape::of(f);
    let (a, tl) = (s.a, transition_len(s.a));
    let (x, dots) = qd_builders_tangent(
        gpu,
        f,
        at.weights,
        at.integrals,
        at.strings,
        at.vectors,
        (at.h_dot, at.b_dot, at.c_dot),
        at.w_dot,
        (value, tangents),
        held.host,
        &mut held.work,
    )?;
    let gammas = {
        let values = x.qd.pairs();
        let gammas = (0..n)
            .map(|r| read(gpu, held.host, &values[r * n + r].dm1))
            .collect::<Result<Vec<_>>>()?;
        let delta = x.qd.built.get(F::DeltaA);
        for (k, (bra, ket)) in off_diagonal(n).enumerate() {
            fold(
                gpu,
                a,
                f.electrons,
                delta,
                &values[bra * n + ket],
                &mut part_mut(&mut held.fixed_pairs, k * tl, tl),
                &mut held.work,
            )?;
        }
        gammas
    };
    let total = f.arrays_len();
    let fixed = Built {
        shape: s,
        arrays: part(bars, 0, total),
        epsilon: Vec::new(),
    };
    Ok(QdFolded {
        gamma_bar,
        gammas,
        x,
        dots,
        fixed,
        fixed_own: part(bars, total, n * own_len(a)),
    })
}

/// Every direction's sweep at the point `folded`, direction k's ḣ̄, Λ̇ and
/// ẏ into its runs of `product`: each direction's report, and ṗ, n numbers
/// a direction.
#[track_caller]
fn qd_sweeps<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, R>(
    gpu: &GpuResources,
    at: &QdWhole<'_, impl DeviceSlice<f64>>,
    folded: &QdFolded<'_>,
    hvp: &mut impl FnMut(
        &QdBuilt<'_>,
        &QdBuilt<'_>,
        &mut [EnergyBars<'_>],
        (&mut PartMut<'_, f64>, usize),
        &mut Handoff<'_>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<R>,
    bar_dot: &mut impl DeviceSliceMut<f64>,
    mut product: QdTriple<
        '_,
        impl DeviceSliceMut<f64>,
        impl DeviceSliceMut<f64>,
        impl DeviceSliceMut<f64>,
    >,
    held: &mut QdHeld<'_, '_, H>,
) -> Result<(Vec<R>, Vec<f64>)> {
    let s = folded.fixed.shape;
    let (m2, n) = (s.m() * s.m(), at.weights.len());
    let lens = [m2, m2 * s.q, at.vectors.len()];
    let kept = n * (n - 1) * transition_len(s.a);
    let count = folded.dots.len();
    gpu.stream().zero(&mut held.spares.zero_dm3)?;

    #[expect(clippy::disallowed_methods, reason = "a report a direction")]
    let mut reports = Vec::with_capacity(count);
    #[expect(clippy::disallowed_methods, reason = "ṗ, n numbers a direction")]
    let mut p_dot = Vec::with_capacity(count * n);
    for k in 0..count {
        let [mut h_k, mut lambda_k, mut y_k] = product.direction(k, lens);
        let at_k = at.direction(k, folded, part(&held.fixed_pairs, 0, kept));
        let slot = Slot {
            h: &mut h_k,
            lambda: &mut lambda_k,
            y: &mut y_k,
        };
        let mut room = QdScratch {
            pairs_dot: &mut held.pairs_dot,
            spares: &mut held.spares,
            host: &mut *held.host,
            work: &mut held.work,
        };
        let (report, p_k) = qd_sweep(gpu, &at_k, &mut *hvp, &mut *bar_dot, slot, &mut room)?;
        reports.push(report);
        p_dot.extend(p_k);
    }
    Ok((reports, p_dot))
}

/// The transition bars `got` (dm1, dm2 and dm3) of the ordered pair
/// `(bra, ket)` of `n` roots copied into its run of `store`, the pairs in
/// [`off_diagonal`]'s order, [`transition_len`] doubles each.
pub(super) fn keep_pair(
    gpu: &GpuResources,
    n: usize,
    bra: usize,
    ket: usize,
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
    a: usize,
    electrons: usize,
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
