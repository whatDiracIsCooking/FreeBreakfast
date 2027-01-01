//! Computes SC-QD's second line tangent, [`qd_sc_cubic_product`], over
//! [`qd_sc_cubic_product_scratch`]'s scratch.
//!
//! # A QD state
//!
//! [`qd_sc_cubic_product`] is SC-QD's, of E\[W\] + Φ^SA at the weights
//! and any symmetric W, over [`qd_sc_cubic_product_scratch`]'s scratch,
//! along a straight line of the raw inputs (h, B, {c_r}): no generator and
//! no exponential, the root set's jets being the cubic's rotation terms'
//! (`docs/nevpt2_cubic.md`, eqs. nabc and rot3). The body is SC's line
//! for line over the QD pieces: [`qd_adjoint_tangent`] at the pair walks
//! with Ē, Ė and each ordered pair's transition bars of each kept as the
//! walks hand them over, Ë by [`sc_effective_hamiltonian_second`] along
//! [`qd_builders_tangent`]'s and [`qd_builders_second`]'s outputs, and the
//! seven passes [`qd_adjoint::qd_adjoint`]'s reverse at the shifted inputs
//! seeded with the bars' Taylor line, every pair's transition bars handed
//! over at it. Φ^SA's share is the same stencil over [`zc::adjoint`] at the
//! weights and every root, and its first tangent, which Ẍ reads, the odd
//! five-point stencil, exact on Φ^SA's cubic adjoint. The roots are
//! orthonormal within 1e-10. The call reports the pair walk's
//! [`QdEmptyReport`] along the line and the bars' second tangent's
//! [`QdSecondEmpty`].
//!
//! **The weight slot** is the line's fourth entry ẇ, summing to 0, as
//! [`qd_sc_hessian_product`](crate::nevpt2::hessian_product::qd_sc_hessian_product)
//! takes a direction's: the line is (h + s ḣ, B + s Ḃ, c + s ċ, w + s ẇ), so
//! γ_SA moves in the builders' first and second tangents, whose Ė and Ë
//! run back as any line's, and every pass and Φ^SA's stencils run at the
//! weights at their rung, the step under an eighth of min_r w_r / |ẇ_r|
//! too. Beside the product the call returns **p̈**, the second line tangent
//! of
//!
//! ```text
//! p_r = ⟨γ̄_SA + 𝒲, γ_r⟩
//! ```
//!
//! by the same even stencil over each pass's ⟨γ̄_SA, γ_r⟩ and ⟨𝒲, γ_r⟩ at
//! its rung, 𝒲 = ∂Φ/∂γ_SA [`zc::adjoint`]'s and γ_r the pass's own. With
//! no ẇ, or ẇ = 0, it is the fixed-weight line bitwise.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, le};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part};

use super::qd_line::{QdInputs, QdLineWalks, QdRoom, qd_line_product, qd_line_scratch};
use crate::class::Batch;
use crate::functional::Functional;
use crate::integrals::Counts;
use crate::nevpt2::hessian_product::product_len;
#[cfg(doc)]
use crate::nevpt2::hessian_product::{qd_adjoint_tangent, qd_adjoint_tangent_scratch};
#[cfg(doc)]
use crate::nevpt2::qd_adjoint;
use crate::nevpt2::qd_adjoint::{QdAdjoint, QdBuilt};
use crate::nevpt2::qd_hvp::{
    QdEmptyReport, sc_effective_hamiltonian_hvp_partnered, sc_effective_hamiltonian_hvp_scratch,
};
use crate::nevpt2::qd_second::{
    QdSecondEmpty, sc_effective_hamiltonian_second, sc_effective_hamiltonian_second_scratch,
};
use crate::nevpt2::sc::ClassEnergies;
use crate::nevpt2::sc_adjoint::{
    sc_effective_hamiltonian_adjoint, sc_effective_hamiltonian_adjoint_scratch,
};
#[cfg(doc)]
use crate::nevpt2::tangent::{qd_builders_second, qd_builders_tangent};
#[cfg(doc)]
use crate::zc;

/// What [`qd_sc_cubic_product`] returns beside the product.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct QdScCubicProduct {
    /// [`qd_adjoint()`](crate::nevpt2::qd_adjoint::qd_adjoint)'s at the point: the
    /// pair walk's n² elements, ε_SA, γ̄_SA and the weights' bars.
    pub adjoint: QdAdjoint<Vec<ClassEnergies>>,
    /// Φ^SA = ⟨z, f^SA⟩ at the point.
    pub phi: f64,
    /// p̈_r a root, the second line tangent of p_r = ⟨γ̄_SA + 𝒲, γ_r⟩.
    pub p_ddot: Vec<f64>,
    /// The pair walk's report of its empty tuples along the line.
    pub report: QdEmptyReport,
    /// The bars' second tangent's empty perturbers along the line.
    pub empty: QdSecondEmpty,
}

/// [`qd_sc_cubic_product`]'s name in its errors.
pub(super) const QD_WHO: &str = "nevpt2::qd_sc_cubic_product";

/// Returns the `(device, pinned, host work)` doubles of scratch
/// [`qd_sc_cubic_product`] takes at `f`'s shape over `roots` roots, the
/// sigma `sigma` lays out and the walks' `batch`.
///
/// They are its held head beside the more of
/// [`qd_adjoint_tangent_scratch`]'s at SC's pair walks, the bars' second
/// tangent's ([`sc_effective_hamiltonian_second_scratch`]), the builders'
/// second tangent's ([`Functional::tangent_scratch`]), a seeded pass's and
/// Φ^SA's at the roots ([`zc::adjoint_scratch`]), which take the rest in
/// turn; the host end the more of theirs, and the host work Φ^SA's.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mrpt::class::Batch;
/// use fb_mrpt::functional::Functional;
/// use fb_mrpt::integrals::{Counts, TILE_BYTES};
/// use fb_mrpt::nevpt2::cubic_product::qd_sc_cubic_product_scratch;
/// use fb_mrpt::nevpt2::hessian_product::qd_sc_hessian_product_scratch;
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let cubic = qd_sc_cubic_product_scratch(&f, &sigma, 2, Batch::Width(0)).unwrap();
/// let hessian = qd_sc_hessian_product_scratch(&f, &sigma, 2, 1, Batch::Width(0)).unwrap();
/// // The bars' Taylor line holds every ordered pair's transition bars three times.
/// assert!(cubic.0 > hessian.0 + 3 * 2 * 4usize.pow(6));
/// assert_eq!(cubic.2, hessian.2);
/// ```
///
/// # Errors
/// The walks' scratch's, [`qd_adjoint_tangent_scratch`]'s,
/// [`sc_effective_hamiltonian_second_scratch`]'s,
/// [`Functional::tangent_scratch`]'s and
/// [`qd_adjoint::adjoint_scratch`]'s.
pub fn qd_sc_cubic_product_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    roots: usize,
    batch: Batch,
) -> Result<(usize, usize, usize)> {
    let (ad, ap) = sc_effective_hamiltonian_adjoint_scratch(&f.counts, batch)?;
    let (hd, hp) = sc_effective_hamiltonian_hvp_scratch(&f.counts, batch)?;
    let (sd, sp) = sc_effective_hamiltonian_second_scratch(&f.counts, batch, 0)?;
    qd_line_scratch(f, sigma, roots, ad.max(hd), ap.max(hp), sd, sp)
}

/// Returns SC-QD-NEVPT2's second line tangent of E\[W\] + Φ^SA's adjoint
/// at the fixed multipliers `z`.
///
/// It is taken along the straight line (ḣ, Ḃ, {ċ_r}, ẇ) of the raw inputs
/// at the point `(h_mo, b_mo, vectors)` and the weights `weights`, any
/// symmetric `w` (trace 0 included), all-electron, the pair walks SC's at
/// `batch` (the module's "A QD state").
///
/// `vectors` are the roots over `strings` in the sigma's full layout,
/// stacked root r at `r n_det`, orthonormal; `sigma` the caller's over the
/// same strings (its integrals are left [`zc::adjoint`]'s). The line's ċ_r
/// is at `r n_det` of its third entry, raw: no generator, no exponential,
/// the root set's jets being the cubic's rotation terms'
/// (`docs/nevpt2_cubic.md`, eqs. nabc and rot3); its fourth is the
/// weights' tangent ẇ, or none (the module's "A QD state"). The product
/// goes into `product`, [`product_len`] at `n n_det`: ḧ̄, Λ̈, every root's
/// raw Ÿ_r, Ẍ and Ä, in [`qd_sc_hessian_product`](crate::nevpt2::hessian_product::qd_sc_hessian_product)'s
/// layouts, and p̈ is returned. The host end and `work` hold
/// [`qd_sc_cubic_product_scratch`]'s, and so does `scratch`.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a scratch under its
/// held head, a weight slot moving a weight of 0 or an extent past the
/// BLAS's 32-bit dispatch, and before the adjoint runs for two roots whose
/// overlap is more than 1e-10 from δ_rs;
/// then [`qd_adjoint_tangent`]'s, the pair walks', the builders' first and
/// second tangents', [`sc_effective_hamiltonian_second`]'s, the seeded
/// passes', [`zc::adjoint`]'s and [`source_tangent`]'s; a gemm's, a read's,
/// a copy's or a permute's failure.
///
/// # Panics
/// [`qd_adjoint_tangent`]'s; if the host end is not home: an earlier read
/// failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the product is all-electron")]
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo()) && eq!(z.len(), f.n_mo() * f.n_mo()),
    "h and z are n_mo²"
)]
#[debug_requires(
    eq!(b_mo.len(), f.counts.aux * f.n_mo() * f.n_mo()),
    "B is n_aux n_mo²"
)]
#[debug_requires(
    le!(1, weights.len())
        && eq!(vectors.len(), weights.len() * sigma.dim(fb_ci::sigma::Layout::Full))
        && eq!(w.len(), weights.len() * weights.len()),
    "a vector a weight, and W n × n"
)]
#[debug_requires(
    (0..weights.len()).all(|i| (0..i).all(|j| {
        w[i * weights.len() + j] == w[j * weights.len() + i]
    })),
    "W is symmetric"
)]
#[debug_requires(
    eq!(line.0.len(), h_mo.len()) && eq!(line.1.len(), b_mo.len()) && eq!(line.2.len(), vectors.len()),
    "ḣ, Ḃ and every ċ_r are h's, B's and the roots' lengths"
)]
#[debug_requires(
    eq!(line.3.map_or(weights.len(), <[f64]>::len), weights.len()),
    "ẇ is one number a root"
)]
#[debug_requires(
    line.3.is_none_or(|d| {
        d.iter().sum::<f64>().abs() <= 1e-12 * d.iter().map(|x| x.abs()).sum::<f64>()
    }),
    "ẇ sums to 0, so the weights stay an average"
)]
#[debug_requires(
    eq!(product.len(), product_len(f, vectors.len())),
    "product is one direction's"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[expect(
    clippy::type_complexity,
    reason = "its callers are outside this file group"
)]
#[track_caller]
#[expect(
    clippy::float_cmp,
    reason = "the contract asks the exact symmetry its caller builds, element copied to element"
)]
pub fn qd_sc_cubic_product<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (weights, vectors): (&[f64], Part<'_, f64>),
    (w, z): (&[f64], Part<'_, f64>),
    batch: Batch,
    line: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
    product: &mut impl DeviceSliceMut<f64>,
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<QdScCubicProduct> {
    let mut walks = ScQdLineWalks {
        gpu,
        counts: f.counts,
        w,
        batch,
    };
    let (h_dot, b_dot, c_dot, w_dot) = line;
    let inputs = QdInputs {
        gpu,
        f,
        h_mo,
        b_mo,
        strings,
        weights,
        vectors,
        z,
        h_dot,
        b_dot,
        c_dot,
        w_dot,
        who: QD_WHO,
    };
    let (adjoint, phi, p_ddot, report, empty) =
        qd_line_product(inputs, sigma, product, host, work, scratch, &mut walks)?;
    Ok(QdScCubicProduct {
        adjoint,
        phi,
        p_ddot,
        report,
        empty,
    })
}

/// What SC-QD's pair walks read.
struct ScQdLineWalks<'r> {
    gpu: &'r GpuResources,
    counts: Counts,
    /// H̄ = W.
    w: &'r [f64],
    batch: Batch,
}

impl<H: HostSliceMut<f64> + DerefMut<Target = [f64]>> QdLineWalks<H> for ScQdLineWalks<'_> {
    type Walked = Vec<ClassEnergies>;
    type Report = QdEmptyReport;
    type Second = QdSecondEmpty;

    /// SC's pair walk backwards at the value `qd`; it returns the n²
    /// elements.
    #[track_caller]
    fn walk_back(
        &mut self,
        qd: &QdBuilt<'_>,
        room: QdRoom<'_, '_, '_, '_, '_, H>,
    ) -> Result<Vec<ClassEnergies>> {
        let transition = room.transition;
        sc_effective_hamiltonian_adjoint(
            self.gpu,
            &self.counts,
            &qd.blocks(),
            &qd.pairs(),
            self.w,
            self.batch,
            room.sets,
            (room.lambda, room.frozen),
            |bra: usize, ket: usize, got: [Part<'_, f64>; 3]| transition(bra, ket, got),
            room.host,
            room.scratch,
        )
    }

    /// The pair walks' second order along `along`, with no partner; it
    /// returns the walk's report of its empty tuples.
    #[track_caller]
    fn second_order(
        &mut self,
        x: &QdBuilt<'_>,
        along: &QdBuilt<'_>,
        room: QdRoom<'_, '_, '_, '_, '_, H>,
    ) -> Result<QdEmptyReport> {
        let (blocks, pairs) = (along.blocks(), along.pairs());
        let transition = room.transition;
        let (_, mut got) = sc_effective_hamiltonian_hvp_partnered(
            self.gpu,
            &self.counts,
            &x.blocks(),
            &x.pairs(),
            self.w,
            self.batch,
            &[(&blocks, &pairs[..])],
            &[],
            room.sets,
            (std::slice::from_mut(room.lambda), room.frozen),
            |_, bra, ket, got| transition(bra, ket, got),
            room.host,
            room.scratch,
        )?;
        got.pop()
            .ok_or_else(|| Error::config(format!("{QD_WHO}: the walk reported no line")))
    }

    /// The pair walks' bars' second tangent at the value `v` along `first`
    /// and `second`; it returns its empty perturbers.
    #[track_caller]
    fn bars_second(
        &mut self,
        v: &QdBuilt<'_>,
        first: &QdBuilt<'_>,
        second: &QdBuilt<'_>,
        room: QdRoom<'_, '_, '_, '_, '_, H>,
    ) -> Result<QdSecondEmpty> {
        let (dot_blocks, dot_pairs) = (first.blocks(), first.pairs());
        let (ddot_blocks, ddot_pairs) = (second.blocks(), second.pairs());
        sc_effective_hamiltonian_second(
            self.gpu,
            &self.counts,
            &v.blocks(),
            &v.pairs(),
            self.w,
            self.batch,
            ((&dot_blocks, &dot_pairs), (&ddot_blocks, &ddot_pairs)),
            room.sets,
            (room.lambda, room.frozen),
            room.transition,
            room.host,
            room.scratch,
        )
        .map(|(_, empty)| empty)
    }
}
