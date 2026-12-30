//! Runs one state's adjoint backwards along directions of its integrals, the class
//! walk and its second order passed in.
//!
//! # Forward over reverse
//!
//! [`sc_adjoint`]'s (h̄, Λ, y) is Jᵀ Ē: Ē the class walk's bars on the
//! builders' outputs I(h, B, c), J the builders' Jacobian. Along a
//! direction (ḣ, Ḃ) its tangent has two kinds of term, run in one sweep,
//! the builds the last first as [`sc_adjoint`] runs them:
//!
//! - **Jᵀ Ė**: the walk's second order takes Ē to its tangent Ė along the
//!   builders' tangent ([`builders_tangent`]'s outputs, the walk's blocks
//!   among them), and Ė runs back through the same reverse pass: the
//!   frame, the table, B_cc's diagonal, `rdm3_adjoint`, (tu|vw)'s permute,
//!   [`h2e_adjoint`], the blocks onto Λ, and the symmetrization.
//! - **J̇ᵀ Ē, the one-slot terms**: every table term's adjoint at the fixed
//!   bar of its output with one other operand at its tangent, the same
//!   einsum with that operand swapped (the product rule of an adjoint
//!   linear in each operand), so no derivative is written by hand; the δs
//!   are constants. [`h2e_adjoint`] is linear in B, so it runs once more
//!   over Ḃ's blocks at Ē's h2e bar. `rdm3_adjoint` is linear in (tu|vw)
//!   through f3 alone, so its share is the adjoint at (tu|vw)'s tangent
//!   with Ē's f3 bars and dm3's bar zero, onto y; the (tu|vw) bar that
//!   call gives does not move with (tu|vw), and is dropped. Every
//!   one-slot term lands on a bar of Ė before that bar runs back.
//!
//! The walk's blocks' bars go onto Λ in the walk, as in [`sc_adjoint`].
//!
//! # The CI slot
//!
//! A direction's ċ = u moves the RDMs, whose tangents [`builders_tangent`]
//! gives, so the table's one-slot terms at dm1's and dm2's tangents are
//! the ones above. What is left is `rdm3_adjoint`'s own share at Ē: its y
//! is ∂/∂c ⟨Ē, R(c)⟩ with R = (dm3, f3ca, f3ac) quadratic in c, so y is
//! linear in c and its tangent is the bra/ket adjoint at (c, u) plus
//! (u, c), and its (tu|vw) bar is quadratic in c. Both are taken by
//! polarization, exactly:
//!
//! ```text
//! ẏ += (y(c + s u) − y(c − s u)) / 2s,   (tu|vw)̄̇ += ((tu|vw)̄(c + s u) − (tu|vw)̄(c − s u)) / 2s
//! ```
//!
//! at Ē's dm3 and f3 bars, s = 1 / ‖u‖ so that ‖s u‖ = ‖c‖ = 1 and the
//! rounding is a few ulps of y, as [`builders_tangent`] takes f3's share.
//! The (tu|vw) bar's tangent runs back with Ė's. The functional is the raw
//! one, c unnormalized: the sphere's terms are `sc_hessian_product`'s.
//! A direction with u = 0 takes no polarization.
//!
//! # What it holds
//!
//! All-electron, as [`builders_tangent`] is: [`adjoint_tangent`]'s buffers
//! and [`Functional::adjoint_tangent_scratch`]'s scratch.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm::{Parity, rdm3_adjoint, rdm3_adjoint_scratch_len};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_T, Part, PartMut, part,
    part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use crate::integrals::{Counts, MoBlocks, h2e_adjoint, mo_blocks_adjoint};
use crate::nevpt2::adjoint::{
    BUILDS, Built, Dims, Field, Field as F, From, Functional, Shape, Term, cut, put, read,
    read_write, sc_adjoint, symmetrize, tile_of, whole,
};
use crate::nevpt2::sc::ClassEnergies;
use crate::nevpt2::sc_adjoint::{EnergyBars, einsum_adjoint, term_adjoint};
use crate::nevpt2::tangent::builders_tangent;

/// The scratch's head [`adjoint_tangent`] holds across a direction: dm3's
/// zero bar, `n_act⁶`; two spare bars of y and the moved vector, `n_det`
/// each; two of (tu|vw), `n_act⁴` each; and ‖ċ‖².
pub(super) fn spares_len(s: &Shape, n_det: usize) -> usize {
    s.a.pow(6) + 3 * n_det + 2 * s.a.pow(4) + 1
}

/// The held head, carved: dm3's zero bar, the two spare bars of y and of
/// (tu|vw), and the moved vector.
pub(super) struct Spares<'a> {
    pub(super) zero_dm3: PartMut<'a, f64>,
    pub(super) y: [PartMut<'a, f64>; 2],
    pub(super) eri: [PartMut<'a, f64>; 2],
    pub(super) moved: PartMut<'a, f64>,
}

impl Functional {
    /// The `(device, pinned)` doubles of scratch [`adjoint_tangent`] takes
    /// over a CI vector of `n_det` determinants beside its walks', `walks`
    /// the more of the class walk's backwards and of its second order's
    /// `(device, pinned)`: a held head (dm3's zero bar, two spare bars of y
    /// and of (tu|vw), the moved vector, ‖ċ‖²) and the most of [`Self::tangent_scratch`]'s,
    /// [`Self::adjoint_scratch`]'s and the walks', which take the rest in
    /// turn; and the host end, the most of theirs.
    ///
    /// ```
    /// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
    /// use fb_mrpt::integrals::Counts;
    ///
    /// let f = Functional {
    ///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
    ///     frozen: 0,
    ///     electrons: 4,
    ///     tile_bytes: TILE_BYTES,
    /// };
    /// let (device, pinned) = f.adjoint_tangent_scratch(36, (1 << 20, 64)).unwrap();
    /// assert!(device > (1 << 20) + 4usize.pow(6));
    /// assert!(device > f.adjoint_scratch(36).unwrap().0);
    /// assert!(pinned >= 64);
    /// ```
    ///
    /// # Errors
    /// [`Self::tangent_scratch`]'s and [`Self::adjoint_scratch`]'s.
    pub fn adjoint_tangent_scratch(
        &self,
        n_det: usize,
        walks: (usize, usize),
    ) -> Result<(usize, usize)> {
        let (td, tp) = self.tangent_scratch(n_det)?;
        let (ad, ap) = self.adjoint_scratch(n_det)?;
        Ok((
            spares_len(&Shape::of(self), n_det) + td.max(ad).max(walks.0),
            tp.max(ap).max(walks.1),
        ))
    }
}

/// Builds the tangent of [`sc_adjoint`]'s h̄, Λ and y along each direction
/// (ḣ, Ḃ, ċ) at the point `(h_mo, b_mo, vector)` (the module's "Forward
/// over reverse").
///
/// The class walk backwards and its second order are passed in as `walks`.
///
/// The point and the directions are as [`builders_tangent`] takes them:
/// direction k's ḣ at `h_dot + k n_mo²`, Ḃ at `b_dot + k n_aux n_mo²` in
/// `b_mo`'s layout, and ċ at `c_dot + k n_det`, raw (the module's "The
/// CI slot"); as many directions as ḣ holds. First
/// [`sc_adjoint`] runs with `walks.0`, its arrays in `value`'s head, its
/// bars Ē kept in `bars` and its adjoints written to `adjoint`, `(h̄, Λ,
/// y)`; then [`builders_tangent`] fills `value` and `tangents`; then per
/// direction `walks.1` takes the value's and the direction's [`Built`]
/// and adds Ė onto bars in `bar_dot` (zeroed, the frame's, each
/// [`EnergyBars`] field a run of it) and Λ's tangent onto Λ (zeroed, at its
/// corner `(lambda, 0)`), returning the walk's report for that direction,
/// and the sweep writes direction k's ḣ̄, Λ̇ and ẏ at `k n_mo²`,
/// `k n_aux n_mo²` and `k n_det` of `product`, in [`sc_adjoint`]'s layouts,
/// ḣ̄ and each Λ̇_L symmetrized and ẏ raw. It returns `walks.0`'s energies
/// and each direction's report.
///
/// `value` holds [`Functional::outputs_len`] doubles, `tangents` that a
/// direction, `bars` and `bar_dot` [`Functional::arrays_len`] each;
/// `scratch` and the host end hold
/// [`Functional::adjoint_tangent_scratch`]'s at the walks'.
///
/// SC's walks are [`class_energies_adjoint`] and
/// [`class_energies_hvp_partnered`], whose [`EmptyReport`] is the report:
///
/// ```no_run
/// # use fb_core::error_handling::Result;
/// # use fb_core_gpu::budget::PinnedBuf;
/// # use fb_core_gpu::device::{GpuResources, Part, PartMut};
/// # use fb_ci::strings::DeviceStringSet;
/// # use fb_mrpt::nevpt2::adjoint::Functional;
/// # use fb_mrpt::nevpt2::hessian_product::adjoint_tangent;
/// # use fb_mrpt::class::Batch;
/// # use fb_mrpt::nevpt2::sc::ClassEnergies;
/// # use fb_mrpt::nevpt2::sc_adjoint::class_energies_adjoint;
/// # use fb_mrpt::nevpt2::sc_hvp::{EmptyReport, class_energies_hvp_partnered};
/// # #[expect(clippy::too_many_arguments)]
/// # fn run(
/// #     gpu: &GpuResources,
/// #     f: &Functional,
/// #     integrals: (Part<'_, f64>, Part<'_, f64>),
/// #     strings: (&DeviceStringSet, &DeviceStringSet),
/// #     vector: Part<'_, f64>,
/// #     directions: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
/// #     buffers: [PartMut<'_, f64>; 4],
/// #     adjoint: [PartMut<'_, f64>; 3],
/// #     product: [PartMut<'_, f64>; 3],
/// #     host: &mut Option<PinnedBuf<f64>>,
/// #     scratch: &mut PartMut<'_, f64>,
/// # ) -> Result<(ClassEnergies, Vec<EmptyReport>)> {
/// let [mut value, mut tangents, mut bars, mut bar_dot] = buffers;
/// let [mut h_bar, mut lambda, mut y] = adjoint;
/// let [mut h_dot, mut lambda_dot, mut y_dot] = product;
/// adjoint_tangent(
///     gpu,
///     f,
///     integrals,
///     strings,
///     &vector,
///     directions,
///     (
///         |x, bars, lambda, host, scratch| {
///             let (blocks, inputs) = (x.blocks(), x.inputs());
///             class_energies_adjoint(
///                 gpu, &f.counts, &blocks, &inputs, Batch::Budget, bars, lambda, host, scratch,
///             )
///         },
///         |x, dot, bars, lambda, host, scratch| {
///             let (blocks, inputs) = (x.blocks(), x.inputs());
///             let direction = (&dot.blocks(), &dot.inputs());
///             class_energies_hvp_partnered(
///                 gpu, &f.counts, &blocks, &inputs, direction, &[], Batch::Budget, bars,
///                 lambda, host, scratch,
///             )
///             .map(|(_, report)| report)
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
/// `InvalidConfig`, before anything is enqueued, for a `scratch` or a
/// host end under [`Functional::adjoint_tangent_scratch`]'s at one
/// determinant and no walk, or `n_det` past the BLAS's 32-bit dispatch;
/// [`sc_adjoint`]'s, [`builders_tangent`]'s and the walks';
/// `rdm3_adjoint`'s, [`h2e_adjoint`]'s, and a permute's, a gemv's or a
/// copy's failure.
///
/// # Panics
/// [`sc_adjoint`]'s and [`builders_tangent`]'s; if the host end is not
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
    eq!(directions.2.len() * f.n_mo() * f.n_mo(), directions.0.len() * vector.len()),
    "ċ is the vector's length a direction"
)]
#[debug_requires(
    le!(f.outputs_len(), buffers.0.len())
        && le!(directions.0.len() / (f.n_mo() * f.n_mo()) * f.outputs_len(), buffers.1.len()),
    "value and tangents hold the outputs"
)]
#[debug_requires(
    le!(f.arrays_len(), buffers.2.len()) && le!(f.arrays_len(), buffers.3.len()),
    "bars and bar_dot hold every array's bar"
)]
#[debug_requires(
    eq!(adjoint.0.len(), f.n_mo() * f.n_mo())
        && eq!(adjoint.1.len(), f.n_mo() * f.n_mo() * f.counts.aux)
        && eq!(adjoint.2.len(), vector.len()),
    "the adjoint is h̄, Λ and y"
)]
#[debug_requires(
    eq!(product.0.len(), directions.0.len())
        && eq!(product.1.len(), directions.1.len())
        && eq!(product.2.len(), directions.2.len()),
    "the product is ḣ̄, Λ̇ and ẏ a direction"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "sc_adjoint's, the directions, the second walk and the product"
)]
#[track_caller]
pub fn adjoint_tangent<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, R>(
    gpu: &GpuResources,
    f: &Functional,
    integrals: (Part<'_, f64>, Part<'_, f64>),
    strings: (&DeviceStringSet, &DeviceStringSet),
    vector: &impl DeviceSlice<f64>,
    directions: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    (walk, mut hvp): (
        impl FnOnce(
            &Built<'_>,
            &mut EnergyBars<'_>,
            (&mut PartMut<'_, f64>, usize),
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<ClassEnergies>,
        impl FnMut(
            &Built<'_>,
            &Built<'_>,
            &mut EnergyBars<'_>,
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
) -> Result<(ClassEnergies, Vec<R>)> {
    let s = Shape::of(f);
    let (m, q) = (s.m(), s.q);
    let n_det = vector.len();
    let (need, pinned) = f.adjoint_tangent_scratch(1, (0, 0))?;
    let room = host.as_ref().map_or(0, HostSlice::len);
    if scratch.len() < need || room < pinned {
        return Err(Error::config(format!(
            "nevpt2 adjoint tangent: the scratch is {} doubles and the host end {room}, under \
             the {need} and {pinned} a tile of one determinant takes",
            scratch.len()
        )));
    }
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let n_det32 = i32::try_from(n_det).map_err(|_| {
        Error::config(format!(
            "nevpt2 adjoint tangent: {n_det} determinants are past the BLAS's 32-bit dispatch"
        ))
    })?;
    let (m2, bq) = (m * m, m * m * q);
    let (h_dot, b_dot, c_dot) = directions;
    let count = h_dot.len() / m2;
    let (value, tangents, bars, bar_dot) = buffers;
    let (h_t, lambda_t, y_t) = product;

    let (mut held, mut work) = split_at_mut(scratch, spares_len(&s, n_det));
    let (zero_dm3, mut rest) = split_at_mut(&mut held, s.a.pow(6));
    let (y0, mut rest) = split_at_mut(&mut rest, n_det);
    let (y1, mut rest) = split_at_mut(&mut rest, n_det);
    let (moved, mut rest) = split_at_mut(&mut rest, n_det);
    let (eri0, mut rest) = split_at_mut(&mut rest, s.a.pow(4));
    let (eri1, mut norm) = split_at_mut(&mut rest, s.a.pow(4));

    // Each ċ's polarization step, 1 / ‖ċ‖, none where ċ is zero.
    #[expect(clippy::disallowed_methods, reason = "a step a direction")]
    let mut steps = Vec::with_capacity(count);
    for k in 0..count {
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

    // The base point's adjoint, its bars Ē kept.
    let energies = sc_adjoint(
        gpu,
        f,
        integrals,
        strings,
        // The Hessian's callers do not carry the roots' parity yet: none.
        (vector, Parity::None),
        walk,
        (&mut part_mut(value, 0, f.arrays_len()), bars),
        adjoint,
        host,
        &mut work,
    )?;
    let (energies, _) = energies;

    // The builders' value and every direction's tangent.
    let (x, dots) = builders_tangent(
        gpu,
        f,
        integrals,
        strings,
        vector,
        (h_dot, b_dot, c_dot),
        (value, tangents),
        host,
        &mut work,
    )?;
    let fixed = Built {
        shape: s,
        arrays: part(bars, 0, f.arrays_len()),
        epsilon: Vec::new(),
    };
    gpu.stream().zero(&mut spares.zero_dm3)?;

    #[expect(clippy::disallowed_methods, reason = "a report a direction")]
    let mut reports = Vec::with_capacity(count);
    for (k, dot) in dots.iter().enumerate() {
        let mut h_k = part_mut(h_t, k * m2, m2);
        let mut lambda_k = part_mut(lambda_t, k * bq, bq);
        let mut y_k = part_mut(y_t, k * n_det, n_det);
        let report = sweep(
            gpu,
            f,
            (strings, vector),
            (&x.built, &dot.built, &fixed),
            &mut hvp,
            bar_dot,
            (&mut h_k, &mut lambda_k, &mut y_k),
            (&mut spares, steps[k], part(&c_dot, k * n_det, n_det)),
            host,
            &mut work,
        )?;
        reports.push(report);
    }
    Ok((energies, reports))
}

/// `to += scale ∂/∂A_k ⟨out_bar, t(A)⟩` for the table term `t` over
/// `operands`: [`term_adjoint`] for a batched dot, [`einsum_adjoint`]
/// otherwise.
#[expect(
    clippy::too_many_arguments,
    reason = "the term, its operands and slot, the bar, the output's bar, δ, the scale and the work"
)]
fn term_back(
    gpu: &GpuResources,
    t: &Term,
    operands: &[(Part<'_, f64>, &[usize])],
    k: usize,
    to: &mut PartMut<'_, f64>,
    (out_bar, out_dims): (Part<'_, f64>, &[usize]),
    delta: Part<'_, f64>,
    scale: f64,
    work: &mut PartMut<'_, f64>,
) -> Status {
    match t.batched {
        true => term_adjoint(gpu, t.spec, operands, k, to, (out_bar, delta), scale, work),
        false => einsum_adjoint(
            gpu,
            t.spec,
            operands,
            k,
            to,
            (out_bar, out_dims),
            delta,
            scale,
            work,
        ),
    }
}

/// One direction's sweep (the module's "Forward over reverse"): the walk's
/// second order onto Ė in `bar_dot` and Λ̇, then the reverse pass at Ė
/// with the one-slot terms at Ē (`fixed`), into `(h_k, lambda_k, y_k)`.
#[expect(
    clippy::too_many_arguments,
    reason = "the strings and the vector, the three arrays, the walk, Ė, the product, the held spares, the host end and the work"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the walk, the frame and the table, the RDMs, then the integrals, in order"
)]
fn sweep<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, R>(
    gpu: &GpuResources,
    f: &Functional,
    (strings, vector): ((&DeviceStringSet, &DeviceStringSet), &impl DeviceSlice<f64>),
    (x, dot, fixed): (&Built<'_>, &Built<'_>, &Built<'_>),
    hvp: &mut impl FnMut(
        &Built<'_>,
        &Built<'_>,
        &mut EnergyBars<'_>,
        (&mut PartMut<'_, f64>, usize),
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<R>,
    bar_dot: &mut impl DeviceSliceMut<f64>,
    (h_k, lambda_k, y_k): (
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
    ),
    (spares, step, cd): (&mut Spares<'_>, Option<f64>, Part<'_, f64>),
    host: &mut Option<H>,
    work: &mut PartMut<'_, f64>,
) -> Result<R> {
    let s = x.shape;
    let total = f.arrays_len();
    let stream = gpu.stream();
    stream.zero(h_k)?;
    stream.zero(lambda_k)?;
    let mut bars = part_mut(bar_dot, 0, total);
    stream.zero(&mut bars)?;
    let mut lens = s.lens().into_iter();
    let mut rest = part_mut(&mut bars, 0, total);
    cut!(rest, lens;
        aa, ca, va, cv, vc, cc, ccd, vvd, delta_a, delta_c, h2e_out, eri, dm3, f3ca,
        f3ac, dm2, dm1, d, g, h1e, sr, si_w, sir_w, eps_c, eps_v, si, sir);
    let mut runs = [
        aa, ca, va, cv, vc, cc, ccd, vvd, delta_a, delta_c, h2e_out, eri, dm3, f3ca, f3ac, dm2,
        dm1, d, g, h1e, sr, si_w, sir_w, eps_c, eps_v, si, sir,
    ];

    // The walk's second order onto Ė, the frame's bars, and onto Λ̇.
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
            dm3_b,
            f3ca_b,
            f3ac_b,
            dm2_b,
            dm1_b,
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
        ] = &mut runs;
        let mut energy_bars = EnergyBars {
            h1e: whole(h1e_b),
            h2e: whole(h2e_b),
            h1e_v_sr: whole(sr_b),
            h1e_v_si: whole(si_b),
            h1e_v_sir: whole(sir_b),
            dm1: whole(dm1_b),
            dm2: whole(dm2_b),
            dm3: whole(dm3_b),
            f3ca: whole(f3ca_b),
            f3ac: whole(f3ac_b),
            e_core: &mut e_core,
            e_virt: &mut e_virt,
        };
        hvp(x, dot, &mut energy_bars, (lambda_k, 0), host, work)?
    };

    // 1. to 3. The frame, the table and B_cc's diagonal backwards.
    table_back(
        gpu,
        f,
        (x, dot, fixed),
        &mut runs,
        (e_core, e_virt),
        true,
        h_k,
        host,
        work,
    )?;

    // 4. The RDMs: Ė's bars onto ẏ and (tu|vw)'s, then (tu|vw)'s tangent
    // at Ē's f3 bars, dm3's zero, onto ẏ.
    {
        let [
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            eri_b,
            dm3_b,
            f3ca_b,
            f3ac_b,
            ..,
        ] = &mut runs;
        let len = |w| rdm3_adjoint_scratch_len(s.a, vector.len(), w, Parity::None, true);
        let f3 = (
            part(&*f3ca_b, 0, f3ca_b.len()),
            part(&*f3ac_b, 0, f3ac_b.len()),
            None,
        );
        rdm3_adjoint(
            gpu,
            strings,
            (vector, Parity::None),
            &x.get(F::Eri),
            &part(&*dm3_b, 0, dm3_b.len()),
            Some(f3),
            y_k,
            eri_b,
            &mut tile_of(f.tile_bytes, work, vector.len(), len),
        )?;
        let fixed_f3 = || Some((fixed.get(F::F3ca), fixed.get(F::F3ac), None));
        let Spares {
            zero_dm3,
            y: [y0, y1],
            eri: [eri0, eri1],
            moved,
        } = spares;
        rdm3_adjoint(
            gpu,
            strings,
            (vector, Parity::None),
            &dot.get(F::Eri),
            &*zero_dm3,
            fixed_f3(),
            y0,
            eri0,
            &mut tile_of(f.tile_bytes, work, vector.len(), len),
        )?;
        let along = Block::whole(&[vector.len()]);
        permute(gpu, 1.0, (&*y0, &along), 1.0, (y_k, &along))?;
        // The CI slot (the module's "The CI slot"): y's and (tu|vw)'s bars
        // at c ± s u, Ē's dm3 and f3 bars, by polarization.
        if let Some(step) = step {
            polarized(
                gpu,
                strings,
                (vector, cd, step),
                (&x.get(F::Eri), &fixed.get(F::Dm3), fixed_f3()),
                ([y0, y1], [eri0, eri1], moved),
                (y_k, eri_b),
                (work, f.tile_bytes),
            )?;
        }
    }

    // 5. and 6. (tu|vw)'s bar onto h2e's, the integrals backwards, and
    // the symmetrization.
    integrals_back(gpu, f, (x, dot, fixed), &mut runs, (h_k, lambda_k), work)?;
    Ok(report)
}

/// The bra/ket share of `rdm3_adjoint` at Ē's dm3 and f3 bars (the
/// module's "The CI slot"): y's and (tu|vw)'s bars at `c ± step u`, their
/// difference over `2 step` onto `y_k` and `eri_b`, the spares' two bars
/// of each and the moved vector its room.
#[expect(
    clippy::type_complexity,
    reason = "the point and the line, the bars, the spares and the two outputs"
)]
pub(super) fn polarized(
    gpu: &GpuResources,
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vector, cd, step): (&impl DeviceSlice<f64>, Part<'_, f64>, f64),
    (eri, dm3, f3): (
        &Part<'_, f64>,
        &Part<'_, f64>,
        Option<(Part<'_, f64>, Part<'_, f64>, Option<Part<'_, f64>>)>,
    ),
    ([y0, y1], [eri0, eri1], moved): (
        [&mut PartMut<'_, f64>; 2],
        [&mut PartMut<'_, f64>; 2],
        &mut PartMut<'_, f64>,
    ),
    (y_k, eri_b): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (work, cap): (&mut PartMut<'_, f64>, usize),
) -> Status {
    let (n_det, a, a4) = (vector.len(), strings.0.n_orbitals(), eri0.len());
    let len = |w| rdm3_adjoint_scratch_len(a, n_det, w, Parity::None, true);
    let along = Block::whole(&[n_det]);
    for (sign, y, e) in [(1.0, &mut *y0, &mut *eri0), (-1.0, &mut *y1, &mut *eri1)] {
        gpu.stream().copy_device(moved, &part(vector, 0, n_det))?;
        permute(gpu, sign * step, (&cd, &along), 1.0, (&mut *moved, &along))?;
        rdm3_adjoint(
            gpu,
            strings,
            (&*moved, Parity::None),
            eri,
            dm3,
            f3,
            y,
            e,
            &mut tile_of(cap, work, n_det, len),
        )?;
    }
    let half = 0.5 / step;
    let whole4 = Block::whole(&[a4]);
    for (scale, y, e) in [(half, &*y0, &*eri0), (-half, &*y1, &*eri1)] {
        permute(gpu, scale, (y, &along), 1.0, (&mut *y_k, &along))?;
        permute(gpu, scale, (e, &whole4), 1.0, (&mut *eri_b, &whole4))?;
    }
    Ok(())
}

/// Steps 1 to 3 of a sweep over the shared bars `runs` (the module's
/// "Forward over reverse"): the frame backwards, ε's bars' tangents up,
/// the table backwards (each term's Jᵀ Ė at Ė's output bar and its J̇ᵀ Ē,
/// one other operand at its tangent, at Ē's), the traces among them where
/// `traces` (a QD sweep takes them each root's own), its h blocks onto
/// `h_k`, and B_cc's diagonal's bar onto B_cc's.
#[expect(
    clippy::too_many_arguments,
    reason = "the three arrays, the bars, ε's, the traces, ḣ̄, the host end and the work"
)]
pub(super) fn table_back<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (x, dot, fixed): (&Built<'_>, &Built<'_>, &Built<'_>),
    runs: &mut [PartMut<'_, f64>],
    (e_core, e_virt): (Vec<f64>, Vec<f64>),
    traces: bool,
    h_k: &mut PartMut<'_, f64>,
    host: &mut Option<H>,
    work: &mut PartMut<'_, f64>,
) -> Status {
    let s = x.shape;
    let (m, q, cw) = (s.m(), s.q, s.cw);

    // 1. The frame backwards.
    for (field, whole_core, rows) in [(F::Si, F::SiW, s.a), (F::Sir, F::SirW, s.v)] {
        let (bar, to) = read_write(runs, field, whole_core)?;
        let at = Block::of(&[rows, cw], &[0, s.f], &[rows, s.c]);
        permute(
            gpu,
            1.0,
            (&bar, &Block::whole(&[rows, s.c])),
            1.0,
            (to, &at),
        )?;
    }
    put(gpu, host, &mut runs[F::EpsC as usize], e_core.into_iter())?;
    put(gpu, host, &mut runs[F::EpsV as usize], e_virt.into_iter())?;

    // 2. The table backwards: each term's Jᵀ Ė at Ė's output bar, and its
    // J̇ᵀ Ē, one other operand at its tangent, at Ē's.
    let per_electron = 1.0 / f.electrons as f64;
    let delta_a = x.get(F::DeltaA);
    for build in BUILDS
        .iter()
        .rev()
        .filter(|b| traces || !matches!(b.out, F::Dm1 | F::Dm2))
    {
        let out_dims = s.dims(build.out);
        for t in build.terms {
            let dims: Vec<Dims> = t.ops.iter().map(|&o| s.dims(o)).collect();
            let values: Vec<(Part<'_, f64>, &[usize])> = t
                .ops
                .iter()
                .zip(&dims)
                .map(|(&o, d)| (x.get(o), d.s()))
                .collect();
            let scale = match t.per_electron {
                true => t.scale * per_electron,
                false => t.scale,
            };
            let delta = t.delta.map_or(delta_a, |d| x.get(d));
            for (k, &op) in t.ops.iter().enumerate() {
                {
                    let (out_bar, to) = read_write(runs, build.out, op)?;
                    term_back(
                        gpu,
                        t,
                        &values,
                        k,
                        to,
                        (out_bar, out_dims.s()),
                        delta,
                        scale,
                        work,
                    )?;
                }
                for (j, &other) in t.ops.iter().enumerate() {
                    if j == k {
                        continue;
                    }
                    let mut swapped = values.clone();
                    swapped[j].0 = dot.get(other);
                    term_back(
                        gpu,
                        t,
                        &swapped,
                        k,
                        &mut runs[op as usize],
                        (fixed.get(build.out), out_dims.s()),
                        delta,
                        scale,
                        work,
                    )?;
                }
            }
        }
        let bar = &runs[build.out as usize];
        let bar = part(bar, 0, bar.len());
        match build.from {
            From::Zero => {}
            From::H(rows, cols) => {
                let ((r0, nr), (k0, nk)) = (s.space(rows), s.space(cols));
                let at = Block::of(&[m, m], &[r0, k0], &[nr, nk]);
                permute(gpu, 1.0, (&bar, &Block::whole(&[nr, nk])), 1.0, (h_k, &at))?;
            }
            From::Diagonal(space) => {
                let (p0, n) = s.space(space);
                let at = Block::of(&[m, m + 1], &[p0, 0], &[n, 1]);
                permute(gpu, 1.0, (&bar, &Block::whole(&[n, 1])), 1.0, (h_k, &at))?;
            }
        }
    }

    // 3. B_cc's diagonal's bar onto B_cc's diagonal.
    let (bar, to) = read_write(runs, F::Ccd, F::Cc)?;
    let at = Block::of(&[cw, (cw + 1) * q], &[0, 0], &[cw, q]);
    permute(gpu, 1.0, (&bar, &Block::whole(&[cw, q])), 1.0, (to, &at))
}

/// Steps 5 and 6 of a sweep over the shared bars `runs`: (tu|vw)'s bar
/// onto h2e's, [`h2e_adjoint`] at Ė's h2e bar and at Ḃ's blocks with Ē's,
/// the builders' blocks onto Λ̇ over the whole core, and ḣ̄ and each Λ̇_L
/// symmetrized.
pub(super) fn integrals_back(
    gpu: &GpuResources,
    f: &Functional,
    (x, dot, fixed): (&Built<'_>, &Built<'_>, &Built<'_>),
    runs: &mut [PartMut<'_, f64>],
    (h_k, lambda_k): (&mut PartMut<'_, f64>, &mut PartMut<'_, f64>),
    work: &mut PartMut<'_, f64>,
) -> Status {
    let s = x.shape;
    let (m, q, cw) = (s.m(), s.q, s.cw);
    {
        let (eri_b, h2e_b) = read_write(runs, F::Eri, F::H2e)?;
        let from = Block::whole(&[s.a; 4]).permuted(&[0, 2, 1, 3]);
        permute(
            gpu,
            1.0,
            (&eri_b, &from),
            1.0,
            (h2e_b, &Block::whole(&[s.a; 4])),
        )?;
    }
    {
        let mut lambda = part_mut(lambda_k, 0, m * m * q);
        let h2e_b = &runs[F::H2e as usize];
        h2e_adjoint(
            gpu,
            &f.counts,
            &x.blocks(),
            &part(h2e_b, 0, h2e_b.len()),
            (&mut lambda, 0),
            work,
        )?;
        h2e_adjoint(
            gpu,
            &f.counts,
            &dot.blocks(),
            &fixed.get(F::H2e),
            (&mut lambda, 0),
            work,
        )?;
    }

    // The builders' blocks onto Λ̇ over the whole core.
    {
        let whole_core = Counts {
            core: cw,
            ..f.counts
        };
        let read_bar = |field: Field| {
            let r = &runs[field as usize];
            part(r, 0, r.len())
        };
        let block_bars = MoBlocks {
            aa: read_bar(F::Aa),
            ca: read_bar(F::Ca),
            va: read_bar(F::Va),
            cv: read_bar(F::Cv),
            vc: part(&runs[F::Vc as usize], 0, 0),
        };
        mo_blocks_adjoint(
            gpu,
            &whole_core,
            &block_bars,
            &read_bar(F::Cc),
            &read_bar(F::Vvd),
            (lambda_k, 0),
        )?;
    }

    // ḣ̄ and each Λ̇_L symmetrized.
    symmetrize(gpu, h_k, (m, 1), work, f.tile_bytes)?;
    symmetrize(gpu, lambda_k, (m, q), work, f.tile_bytes)
}
