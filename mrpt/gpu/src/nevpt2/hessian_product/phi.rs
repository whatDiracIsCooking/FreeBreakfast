//! Adds Φ's share of a product, its adjoint's tangent by an exact five-point stencil.
//!
//! # Φ's share
//!
//! Φ = ⟨z, f⟩ at fixed z adds its own adjoint ([`zc::adjoint`]'s h̄^Φ = z,
//! Λ^Φ and y^c), whose tangent [`phi_tangent`] adds onto the product's.
//! h̄^Φ does not move. Λ^Φ = z g_L + D w_L − ½ (z B^L D + D B^L z) is
//! bilinear in (B, D), and D's active block γ is quadratic in c; y^c =
//! σ(𝒲 + 𝒲ᵀ) c with 𝒲 quadratic in B. Neither reads h. So along a line
//! (B + t Ḃ, c + t u) both are polynomials of degree three in t, and the
//! five-point stencil
//!
//! ```text
//! A' = (8 (A(s) − A(−s)) − (A(2s) − A(−2s))) / 12 s
//! ```
//!
//! over [`zc::adjoint`] at the shifted points is their tangent **exactly**:
//! it is exact through degree four, so it is the closed form Λ^Φ(Ḃ, D) +
//! Λ^Φ(B, Ḋ) and σ(𝒲̇ + 𝒲̇ᵀ) c + σ(𝒲 + 𝒲ᵀ) u summed by the stencil, not a
//! finite-difference approximation. `s` is chosen for rounding alone: the
//! power of two nearest an eighth of the smaller of ‖B‖ / ‖Ḃ‖ and
//! ‖c‖ / ‖u‖.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::stencil::FIRST_5;
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_T, Part, part, part_mut,
    split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use crate::nevpt2::adjoint::{Functional, read};
use crate::nevpt2::zc;

/// Returns the `(device, host end, host work)` doubles [`phi_tangent`]
/// takes at `f`'s shape over the sigma `sigma` lays out.
///
/// They are a held head (the shifted B and c, Λ^Φ and y^c there, h̄^Φ and
/// 𝒲 dropped, a dot) beside [`zc::adjoint_scratch`]'s at one root, and its
/// host end and work.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::nevpt2::hessian_product::phi_tangent_scratch;
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::zc::adjoint_scratch;
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let (device, host, work) = phi_tangent_scratch(&f, &sigma);
/// let zc = adjoint_scratch(&f, 1, &sigma);
/// assert!(device > zc.0 + 2 * 10 * 11 * 11);
/// assert_eq!((host, work), (zc.1, zc.2));
/// ```
#[must_use]
pub fn phi_tangent_scratch(f: &Functional, sigma: &SigmaSpans) -> (usize, usize, usize) {
    let (device, host, work) = zc::adjoint_scratch(f, 1, sigma);
    let n_det = sigma.dim(fb_ci::sigma::Layout::Full);
    (phi_held(f, n_det) + device, host, work)
}

/// [`phi_tangent`]'s held head over `n_det` determinants.
pub(super) fn phi_held(f: &Functional, n_det: usize) -> usize {
    let (m, q, a) = (f.n_mo(), f.counts.aux, f.counts.act);
    2 * q * m * m + 2 * n_det + m * m + a * a + 1
}

/// Adds Φ's share of the product onto `product` (the module's "Φ's
/// share").
///
/// It is taken along each direction (Ḃ, u), stacked as [`adjoint_tangent`]
/// takes them (Ḃ at `k n_aux n_mo²`, u at `k n_det`, raw), the tangent of
/// [`zc::adjoint`]'s Λ^Φ and y^c at the point `(h_mo, b_mo, vector)` and
/// the fixed multipliers `z`, one root of weight 1, added onto direction
/// k's Λ̇ and ẏ in `product`; h̄^Φ = z does not move, and Φ reads no ḣ.
/// Four [`zc::adjoint`] calls a direction, none where Ḃ and u are both
/// zero. Everything is on gpu0, enqueued on `gpu`'s stream with three
/// reads a direction; `scratch`, the host end and `work` hold
/// [`phi_tangent_scratch`]'s.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a `scratch` under
/// the held head of [`phi_tangent_scratch`]'s or an extent past the BLAS's
/// 32-bit dispatch; [`zc::adjoint`]'s; a gemv's, a read's, a copy's or a
/// permute's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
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
    eq!(directions.0.len() % b_mo.len(), 0)
        && eq!(directions.1.len() * b_mo.len(), directions.0.len() * vector.len()),
    "Ḃ and u are whole directions"
)]
#[debug_requires(
    eq!(product.0.len(), directions.0.len()) && eq!(product.1.len(), directions.1.len()),
    "Λ̇ and ẏ are a direction's each"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "zc::adjoint's, the directions and the product"
)]
#[track_caller]
pub fn phi_tangent<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    vector: Part<'_, f64>,
    z: Part<'_, f64>,
    directions: (Part<'_, f64>, Part<'_, f64>),
    product: (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    qd_phi_tangent(
        gpu,
        f,
        (h_mo, b_mo),
        (sigma, strings),
        (&[1.0], vector),
        z,
        (directions.0, directions.1, None),
        product,
        (host, work),
        scratch,
    )
    .map(drop)
}

/// Returns the `(device, host end, host work)` doubles [`qd_phi_tangent`]
/// takes over `roots` roots of the sigma `sigma` lays out.
///
/// They are [`phi_tangent`]'s held head over every root's determinants
/// beside [`zc::adjoint_scratch`]'s at the roots.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::nevpt2::hessian_product::{phi_tangent_scratch, qd_phi_tangent_scratch};
/// use fb_mrpt::integrals::Counts;
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// assert_eq!(qd_phi_tangent_scratch(&f, &sigma, 1), phi_tangent_scratch(&f, &sigma));
/// assert!(qd_phi_tangent_scratch(&f, &sigma, 3).0 > phi_tangent_scratch(&f, &sigma).0);
/// ```
#[must_use]
pub fn qd_phi_tangent_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    roots: usize,
) -> (usize, usize, usize) {
    let (device, host, work) = zc::adjoint_scratch(f, roots, sigma);
    let n_det = sigma.dim(fb_ci::sigma::Layout::Full);
    (phi_held(f, roots * n_det) + device, host, work)
}

/// Adds Φ^SA's share of the QD product onto `product` (the module's "The
/// QD product").
///
/// It is [`phi_tangent`] at `weights` over the roots `vector`, each root's
/// `n_det` side by side, each direction's u every root's (`k n n_det`,
/// raw) and its third entry the weights' tangent ẇ (`k n`), the line's
/// weights w + t ẇ, or `None` at fixed weights, added onto direction k's
/// Λ̇ and ẏ in `product`; returns each direction's 𝒲̇ (`k n_act²`,
/// [`zc::adjoint`]'s layout), the stencil over 𝒲, quadratic in B and so
/// exact. `scratch`, the host end and `work` hold
/// [`qd_phi_tangent_scratch`]'s.
///
/// # Errors
/// [`phi_tangent`]'s; `InvalidConfig` for a weight slot moving a weight of
/// 0.
///
/// # Panics
/// [`phi_tangent`]'s.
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
    le!(1, weights.len()) && eq!(vector.len() % weights.len(), 0),
    "every root is one length"
)]
#[debug_requires(
    eq!(directions.0.len() % b_mo.len(), 0)
        && eq!(directions.1.len() * b_mo.len(), directions.0.len() * vector.len()),
    "Ḃ and u are whole directions"
)]
#[debug_requires(
    eq!(product.0.len(), directions.0.len()) && eq!(product.1.len(), directions.1.len()),
    "Λ̇ and ẏ are a direction's each"
)]
#[debug_requires(
    eq!(
        directions.2.map_or(directions.0.len() * weights.len(), |w| w.len() * b_mo.len()),
        directions.0.len() * weights.len()
    ),
    "ẇ is one number a root and direction"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "zc::adjoint's, the directions and the product"
)]
#[track_caller]
#[expect(
    clippy::too_many_lines,
    reason = "the roots' tangents and the weights' term in one walk, over the same slots"
)]
pub fn qd_phi_tangent<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (weights, vector): (&[f64], Part<'_, f64>),
    z: Part<'_, f64>,
    directions: (Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
    product: (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<f64>> {
    let (m, q, a) = (f.n_mo(), f.counts.aux, f.counts.act);
    let (n_det, bq) = (vector.len(), q * m * m);
    let held = phi_held(f, n_det);
    if scratch.len() < held {
        return Err(Error::config(format!(
            "nevpt2 Φ's tangent: the scratch is {} doubles, under the {held} its head holds",
            scratch.len()
        )));
    }
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let blas = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "nevpt2 Φ's tangent: {what} of {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let (bqi, ni) = (blas("n_aux n_mo²", bq)?, blas("n_det", n_det)?);
    let (b_dot, c_dot, w_dot) = directions;
    let (lambda_t, y_t) = product;
    let count = b_dot.len() / bq;
    let n = weights.len();
    let rate = |k: usize| w_dot.map_or(&[][..], |w| &w[k * n..(k + 1) * n]);
    // How far the line moves each weight: max_r |ẇ_r| / w_r, so every
    // stencil point's weights stay an average (ẇ sums to 0).
    let moved =
        |k: usize| -> Result<f64> {
            rate(k).iter().zip(weights).try_fold(0.0_f64, |most, (&d, &w)| match d {
            0.0 => Ok(most),
            _ if w > 0.0 => Ok(most.max(d.abs() / w)),
            _ => Err(Error::config(format!(
                "nevpt2 Φ's tangent: direction {k}'s weight slot moves a weight of {w}, which \
                 the line would take negative"
            ))),
        })
        };

    let (mut b_s, mut rest) = split_at_mut(scratch, bq);
    let (mut c_s, mut rest) = split_at_mut(&mut rest, n_det);
    let (mut lambda_s, mut rest) = split_at_mut(&mut rest, bq);
    let (mut y_s, mut rest) = split_at_mut(&mut rest, n_det);
    let (mut h_s, mut rest) = split_at_mut(&mut rest, m * m);
    let (mut w_s, mut rest) = split_at_mut(&mut rest, a * a);
    let (mut dot, mut work_d) = split_at_mut(&mut rest, 1);
    // Not fb_recipes::dot: the BLAS's gemv sums in its own order, so it rounds otherwise.
    let mut norm = |v: &Part<'_, f64>, n: i32| -> Result<f64> {
        gpu.gemv(OP_T, n, 1, 1.0, v, n, v, 0.0, &mut dot)?;
        Ok(read(gpu, host, &dot)?[0].sqrt())
    };
    let (b_norm, c_norm) = (norm(&b_mo, bqi)?, norm(&vector, ni)?);
    #[expect(clippy::disallowed_methods, reason = "a step a direction")]
    let mut steps = Vec::with_capacity(count);
    for k in 0..count {
        let r = (norm(&part(&b_dot, k * bq, bq), bqi)? / b_norm)
            .max(norm(&part(&c_dot, k * n_det, n_det), ni)? / c_norm)
            .max(moved(k)?);
        steps.push((r > 0.0).then(|| (1.0 / (8.0 * r)).log2().round().exp2()));
    }

    let (whole_b, whole_c) = (Block::whole(&[bq]), Block::whole(&[n_det]));
    #[expect(clippy::disallowed_macros, reason = "𝒲̇, n_act² a direction")]
    let mut w_dot_act = vec![0.0; count * a * a];
    for (k, step) in steps.into_iter().enumerate() {
        let Some(s) = step else { continue };
        let (bd, cd) = (part(&b_dot, k * bq, bq), part(&c_dot, k * n_det, n_det));
        let mut lambda_k = part_mut(lambda_t, k * bq, bq);
        let mut y_k = part_mut(y_t, k * n_det, n_det);
        for &(o, weight) in FIRST_5.points() {
            let (o, weight) = (f64::from(o), f64::from(weight));
            let at: Vec<f64> = match rate(k) {
                [] => weights.to_vec(),
                wd => weights.iter().zip(wd).map(|(w, d)| w + o * s * d).collect(),
            };
            let stream = gpu.stream();
            stream.copy_device(&mut b_s, &b_mo)?;
            permute(gpu, o * s, (&bd, &whole_b), 1.0, (&mut b_s, &whole_b))?;
            stream.copy_device(&mut c_s, &vector)?;
            permute(gpu, o * s, (&cd, &whole_c), 1.0, (&mut c_s, &whole_c))?;
            stream.zero(&mut lambda_s)?;
            stream.zero(&mut y_s)?;
            stream.zero(&mut h_s)?;
            zc::adjoint(
                gpu,
                f,
                (h_mo, part(&b_s, 0, bq)),
                (&mut *sigma, strings),
                (&at, part(&c_s, 0, n_det)),
                z,
                (&mut h_s, &mut lambda_s, &mut y_s, &mut w_s),
                (&mut *host, &mut *work),
                &mut work_d,
            )?;
            let scale = weight / (f64::from(FIRST_5.denominator()) * s);
            let w_at = read(gpu, host, &w_s)?;
            for (d, w) in w_dot_act[k * a * a..(k + 1) * a * a].iter_mut().zip(w_at) {
                *d += scale * w;
            }
            permute(
                gpu,
                scale,
                (&lambda_s, &whole_b),
                1.0,
                (&mut lambda_k, &whole_b),
            )?;
            permute(gpu, scale, (&y_s, &whole_c), 1.0, (&mut y_k, &whole_c))?;
        }
    }
    Ok(w_dot_act)
}
