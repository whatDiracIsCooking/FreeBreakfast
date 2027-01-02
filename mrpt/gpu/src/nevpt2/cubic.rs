//! Builds the NEVPT2 cubic's own parts, for the steps to assemble
//! (`docs/nevpt2_cubic.md`, "The correlation energy's third derivative",
//! "One root, assembled").
//!
//! Each is `(3 n_atom)³` in the coordinates the caller's stacks are in, at
//! `(A n + B) n + C`, symmetric in (A, B, C) by its sum over the six
//! orderings.
//!
//! - [`rotation`]: eq. rot3, t's parts with κ and no second- or
//!   third-derivative integral, at N's adjoint and at each coordinate's
//!   first-order adjoint, and the CI vectors' jets.
//! - [`koo`]: eq. koo3, the κ_oo rows, what κ_oo adds to Ψ's third path
//!   derivative and the multiplier term past their parts along (κ_nr, c).
//! - [`eigenvalue`]: eq. qd3, a QD state's eigenvalue terms past term (i)
//!   from the couplings and the gaps, with its gap and mixing refusals.
//! - [`product`]: N‴ over every triple, `product_terms`, by polarization
//!   of a caller's second line tangent along t_A and t_A ± t_B, with SC's
//!   refusal of a coordinate that populates an empty perturber.
//! - [`skeleton_second`]: k = 2 of N, `adjoint_xy`'s build at each
//!   coordinate's first-order adjoint and its one-index term.
//! - [`dynamic`]: eq. dw3, the dynamic weights' W′, W″ and W‴ products
//!   and μ^C's, from per-root scalars.
//! - [`multiplier_z`]: the multiplier term over a run of C from each
//!   coordinate's block: its g_cas share at the Hessian's Z terms at λ^C,
//!   its f share at [`phi_parts`] at z^c,C.
//! - [`phi_parts`]: Φ's Hessian parts at one z, the product's share and
//!   the rotation cross terms, leaving Φ's adjoint for the skeleton
//!   ([`skeleton_second`] at it, with no κ).
//! - [`n_parts`]: N's parts at one root, `skeleton_second`, `rotation`
//!   and `product` over every coordinate.
//! - [`accumulate`]: the parts' sum, symmetrized, its asymmetry and its
//!   sum rule.
//! - [`cas_parts`]: one root's CASSCF parts along (κ_nr, c), E_cas's k =
//!   2, 1 and 0 and the Z terms, in the CASSCF cubic's global form.
//! - [`one_root`]: the one-root body, by its sides.
//! - [`qd_body`]: a QD state's body at one symmetric W, by its sides, the
//!   functional one along a weight slot too.
//! - [`qd_dynamic`]: that body at dynamic weights, and its CASSCF side
//!   there.
//! - [`response`]: `nevpt2_cubic_response`'s body, b^A, the multiplier
//!   responses along the Hessian's kept tangents and the parts past k = 3
//!   over [`one_root`].

pub mod cas_parts;
pub mod dynamic;
pub mod eigenvalue;
pub mod koo;
pub mod n_parts;
pub mod one_root;
pub mod product;
pub mod qd_body;
pub mod qd_dynamic;
pub mod qd_response;
pub mod response;
pub mod rotation;
pub mod skeleton_second;

use std::ops::{DerefMut, Range};

use contracts::debug_requires;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, part, part_mut,
    split_at_mut,
};
use fb_recipes::harmonic::cubic::{sum_rule, symmetrize};

use crate::functional::Functional;
use crate::nevpt2::adjoint::read;
use crate::nevpt2::hessian::{RotationTerms, rotation_scratch, rotation_terms, rotation_x};
use crate::nevpt2::hessian_product::{phi_tangent, phi_tangent_scratch};
use crate::zc;

/// Sums one root's cubic from its parts into `total` and symmetrizes it
/// (`docs/nevpt2_cubic.md`, "One root, assembled").
///
/// Each part is `x³` at `(A x + B) x + C` over the x = 3 n_atom
/// coordinates: their sum into `total`, symmetrized by [`symmetrize`];
/// returns the sum's largest asymmetry before it and the symmetrized
/// form's [`sum_rule`].
///
/// ```
/// use fb_mrpt::nevpt2::cubic::accumulate;
///
/// // One atom: a part and its transpose in (B, C), whose sum is
/// // symmetric in (B, C) alone until symmetrized.
/// let first: Vec<f64> = (0..27).map(f64::from).collect();
/// let second: Vec<f64> = (0..27).map(|i| f64::from(i / 9 * 9 + i % 3 * 3 + i / 3 % 3)).collect();
/// let mut total = vec![0.0; 27];
/// let (asymmetry, sum_rule) = accumulate(&[&first, &second], &mut total, 3);
/// assert_eq!(total[1], total[3]);
/// assert_eq!(asymmetry, 28.0);
/// assert_eq!(sum_rule, total[26]);
/// ```
#[debug_requires(eq!(x % 3, 0) && eq!(total.len(), x * x * x), "total is (3 n_atom)³")]
#[debug_requires(
    parts.iter().all(|p| p.len() == total.len()),
    "every part is total's size"
)]
pub fn accumulate(parts: &[&[f64]], total: &mut [f64], x: usize) -> (f64, f64) {
    total.fill(0.0);
    for part in parts {
        total.iter_mut().zip(*part).for_each(|(t, p)| *t += p);
    }
    (symmetrize(total, x), sum_rule(total, x))
}

/// Adds the multiplier term Σ_(AB|C) λ^C·D_AB g over the coordinates C of
/// `run` onto `into` (`docs/nevpt2_cubic.md`, "The 2n+1 form").
///
/// `into` is `n³` at `(A n + B) n + C` (`docs/nevpt2_cubic.md`, "The 2n+1
/// form", "One root, assembled"'s `multiplier_z` and `multiplier_zc`).
/// `z_terms` writes coordinate C's λ^C·D_AB g into `block`, `n²` at `A n +
/// B`: for g_cas the Hessian's Z terms at λ^C
/// ([`sa_terms::Tenants::z_terms`](fb_mcscf::sa_terms::Tenants::z_terms),
/// the operator built at λ^C), run at eq. koo3's λ̂^C = (Z^C + [κ_oo^C,
/// Z], z^C) for the term along (κ_nr, c); for f, [`phi_parts`] at z^c,C,
/// whose skeleton [`skeleton_second`] adds at Φ's adjoint.
///
/// ```
/// use fb_mrpt::nevpt2::cubic::multiplier_z;
///
/// // One coordinate's block lands in each of its three splits.
/// let n = 2;
/// let mut into = vec![0.0; n * n * n];
/// let mut block = vec![0.0; n * n];
/// multiplier_z(1..2, &mut block, |_, b| { b.fill(1.0); Ok(()) }, &mut into)?;
/// assert_eq!(into, [0.0, 1.0, 1.0, 2.0, 1.0, 2.0, 2.0, 3.0]);
/// # Ok::<(), fb_core::error_handling::Error>(())
/// ```
///
/// # Errors
/// `z_terms`' first failure, with `into` holding the coordinates before it.
#[debug_requires(
    eq!(into.len(), block.len() * block.len().isqrt()),
    "the block is n² and into n³"
)]
#[debug_requires(
    le!(run.end, block.len().isqrt()),
    "the run is of the n coordinates"
)]
pub fn multiplier_z<F>(
    run: Range<usize>,
    block: &mut [f64],
    mut z_terms: F,
    into: &mut [f64],
) -> Status
where
    F: FnMut(usize, &mut [f64]) -> Status,
{
    let n = block.len().isqrt();
    for c in run {
        z_terms(c, block)?;
        for a in 0..n {
            for b in 0..n {
                let v = block[a * n + b];
                into[(a * n + b) * n + c] += v;
                into[(c * n + a) * n + b] += v;
                into[(a * n + c) * n + b] += v;
            }
        }
    }
    Ok(())
}

/// Returns the `(device, host end, host work)` doubles [`phi_parts`] takes
/// over `n` coordinates at `f`'s shape over the sigma `sigma` lays out.
///
/// They are the largest of [`zc::adjoint_scratch`]'s at one root,
/// [`phi_tangent_scratch`]'s and [`rotation_scratch`]'s beside the
/// coordinates' X(t), `n n_mo²`, and the product's `n²` pairing and c·y^c.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mrpt::functional::Functional;
/// use fb_mrpt::integrals::{Counts, TILE_BYTES};
/// use fb_mrpt::nevpt2::cubic::phi_parts_scratch;
/// use fb_mrpt::nevpt2::hessian_product::phi_tangent_scratch;
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let (device, host, work) = phi_parts_scratch(&f, &sigma, 3);
/// let phi = phi_tangent_scratch(&f, &sigma);
/// assert!(device >= phi.0 && host >= phi.1 && work >= phi.2);
/// ```
#[must_use]
pub fn phi_parts_scratch(f: &Functional, sigma: &SigmaSpans, n: usize) -> (usize, usize, usize) {
    let adjoint = zc::adjoint_scratch(f, 1, sigma);
    let tangent = phi_tangent_scratch(f, sigma);
    let rotation = rotation_scratch(f, n);
    let x_t = n * f.n_mo() * f.n_mo();
    (
        adjoint
            .0
            .max(tangent.0)
            .max(x_t + rotation.0)
            .max(n * n + 1),
        adjoint.1.max(tangent.1).max(rotation.1).max(n * n),
        adjoint.2.max(tangent.2),
    )
}

/// Writes Φ's Hessian parts at the inactive multipliers `z` over the n
/// coordinates into `block`, `n²` at `A n + B`.
///
/// `z` is `n_mo²` on gpu0. The parts are (`docs/nevpt2_cubic.md`, "The
/// 2n+1 form"'s ⟨z^c,C, D_AB f⟩; `docs/nevpt2_hessian.md`, "The
/// Hessian-vector product", "The rotation cross terms and the κ_oo rows")
/// the product's Φ share ⟨t_A, H_Φ t_B⟩, [`phi_tangent`] along each t_B
/// paired with t_A's Ḃ and ċ, less the sphere's (ċ_A·ċ_B)(c·y^c) of the
/// Rayleigh-normalized functional (the Hessian's product's "The product on
/// the sphere"), and τκ and κκ by [`rotation_terms`] at Φ's adjoint. Φ's
/// adjoint at z, [`zc::adjoint`] at one root of weight 1 and nothing else,
/// is left in `adjoint` (h̄^Φ, Λ^Φ, y^c, 𝒲) for the skeleton, ⟨I^AB, a^Φ⟩,
/// which this leaves to [`skeleton_second`] there with no κ. The κ_oo
/// rows' z share is not Φ's and is not added (eq. koo3 carries it). The
/// point is `(h_mo, b_mo)` and the root `vector`; `tangents` are the
/// coordinates' ḣ, Ḃ, ċ (off the root), κ (the total) and κ_nr, stacked a
/// coordinate each as the Hessian's product takes them; `product` holds Λ̇
/// and ẏ along every t_B, written here. All on gpu0, on `gpu`'s stream;
/// `scratch`, the host end and `work` hold [`phi_parts_scratch`]'s.
///
/// # Errors
/// `InvalidConfig` for an extent past the BLAS's 32-bit dispatch, before
/// anything is enqueued; [`zc::adjoint`]'s, [`rotation_terms`]',
/// [`phi_tangent`]'s, a zero's, a gemm's or a read's.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the product is all-electron")]
#[debug_requires(
    eq!(point.0.len(), f.n_mo() * f.n_mo())
        && eq!(z.len(), point.0.len())
        && eq!(point.1.len(), f.counts.aux * point.0.len()),
    "h and z are n_mo² and B n_aux n_mo²"
)]
#[debug_requires(
    eq!(tangents.0.len(), block.len().isqrt() * point.0.len())
        && eq!(tangents.1.len(), block.len().isqrt() * point.1.len())
        && eq!(tangents.2.len(), block.len().isqrt() * vector.len())
        && eq!(tangents.3.len(), tangents.0.len())
        && eq!(tangents.4.len(), tangents.0.len()),
    "a tangent a coordinate, block n²"
)]
#[debug_requires(
    eq!(product.0.len(), tangents.1.len()) && eq!(product.1.len(), tangents.2.len()),
    "Λ̇ and ẏ a coordinate each"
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
pub fn phi_parts<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    point: (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    vector: Part<'_, f64>,
    z: Part<'_, f64>,
    tangents: (
        Part<'_, f64>,
        Part<'_, f64>,
        Part<'_, f64>,
        Part<'_, f64>,
        Part<'_, f64>,
    ),
    (h_bar, lambda, y, w_act): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    product: (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut impl DeviceSliceMut<f64>,
    block: &mut [f64],
) -> Status {
    let n = block.len().isqrt();
    let x = Extents::new(n, point.1.len(), vector.len())?;
    let (h_dot, b_dot, c_dot, kappa, kappa_nr) = tangents;
    let line = Line {
        x,
        gpu,
        f,
        point,
        strings,
        vector,
        z,
        h_dot,
        b_dot,
        c_dot,
        kappa,
        kappa_nr,
    };
    let mut ends = Ends {
        host,
        work,
        scratch,
    };
    line.phi_adjoint(sigma, h_bar, lambda, y, w_act, &mut ends)?;
    let rotation = line.rotation_cross(&*h_bar, &*lambda, &mut ends)?;
    let (lambda_dot, y_dot) = product;
    line.phi_tangents(sigma, lambda_dot, y_dot, &mut ends)?;
    let gram = line.sphere_gram(&*y, &*lambda_dot, &*y_dot, &mut ends)?;
    line.sum_parts(&gram, &rotation, block);
    Ok(())
}

/// The extents [`phi_parts`]' stages take, each gemm's within the BLAS's
/// 32-bit dispatch.
#[derive(Clone, Copy)]
struct Extents {
    /// The coordinates.
    n: usize,
    /// The CI space.
    dim: usize,
    /// `n`.
    ni: i32,
    /// `n_aux n_mo²`.
    bi: i32,
    /// `dim`.
    di: i32,
}

impl Extents {
    /// The extents over `n` coordinates, B's `bq` doubles and a CI vector's
    /// `dim`.
    ///
    /// # Errors
    /// `InvalidConfig` naming the first extent past the BLAS's 32-bit
    /// dispatch.
    fn new(n: usize, bq: usize, dim: usize) -> Result<Self> {
        // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
        let blas = |what: &str, extent: usize| {
            i32::try_from(extent).map_err(|_| {
                Error::config(format!(
                    "nevpt2 cubic Φ parts: {what} of {extent} is past the BLAS's 32-bit dispatch"
                ))
            })
        };
        let (ni, bi, di) = (
            blas("n", n)?,
            blas("n_aux n_mo²", bq)?,
            blas("the CI space", dim)?,
        );
        Ok(Self { n, dim, ni, bi, di })
    }
}

/// What [`phi_parts`]' stages read, all on gpu0: the point, the root, z
/// and the coordinates' tangents.
struct Line<'a> {
    x: Extents,
    gpu: &'a GpuResources,
    f: &'a Functional,
    /// The point's `(h_mo, b_mo)`.
    point: (Part<'a, f64>, Part<'a, f64>),
    /// The sigma's string sets.
    strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    /// The root.
    vector: Part<'a, f64>,
    /// The inactive multipliers, `n_mo²`.
    z: Part<'a, f64>,
    /// The coordinates' ḣ, a coordinate each.
    h_dot: Part<'a, f64>,
    /// Their Ḃ.
    b_dot: Part<'a, f64>,
    /// Their ċ, off the root.
    c_dot: Part<'a, f64>,
    /// Their κ, the total.
    kappa: Part<'a, f64>,
    /// Their κ_nr.
    kappa_nr: Part<'a, f64>,
}

/// The scratch [`phi_parts`]' stages share: the host end, the host's work
/// and the device's doubles.
struct Ends<'a, H, S> {
    host: &'a mut Option<H>,
    work: &'a mut [f64],
    scratch: &'a mut S,
}

impl Line<'_> {
    /// Φ's adjoint at z into `(h_bar, lambda, y, w_act)`, each zeroed
    /// first: [`zc::adjoint`] at one root of weight 1.
    #[track_caller]
    fn phi_adjoint<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        sigma: &mut Sigma<'_>,
        h_bar: &mut impl DeviceSliceMut<f64>,
        lambda: &mut impl DeviceSliceMut<f64>,
        y: &mut impl DeviceSliceMut<f64>,
        w_act: &mut impl DeviceSliceMut<f64>,
        ends: &mut Ends<'_, H, impl DeviceSliceMut<f64>>,
    ) -> Status {
        let Self {
            gpu,
            f,
            point,
            strings,
            vector,
            z,
            ..
        } = *self;
        let (m2, ml, yl) = (h_bar.len(), lambda.len(), y.len());
        gpu.stream().zero(&mut part_mut(h_bar, 0, m2))?;
        gpu.stream().zero(&mut part_mut(lambda, 0, ml))?;
        gpu.stream().zero(&mut part_mut(y, 0, yl))?;
        zc::adjoint(
            gpu,
            f,
            point,
            (&mut *sigma, strings),
            (&[1.0], vector),
            z,
            (&mut *h_bar, &mut *lambda, &mut *y, &mut *w_act),
            (&mut *ends.host, &mut *ends.work),
            &mut *ends.scratch,
        )?;
        Ok(())
    }

    /// τκ and κκ over the coordinates, [`rotation_terms`] at Φ's adjoint
    /// `(h_bar, lambda)`, their X(t) by [`rotation_x`] at the scratch's
    /// start.
    #[track_caller]
    fn rotation_cross<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        h_bar: &impl DeviceSlice<f64>,
        lambda: &impl DeviceSlice<f64>,
        ends: &mut Ends<'_, H, impl DeviceSliceMut<f64>>,
    ) -> Result<RotationTerms> {
        let Self {
            gpu,
            f,
            point,
            h_dot,
            b_dot,
            kappa,
            kappa_nr,
            ..
        } = *self;
        let (m2, ml) = (h_bar.len(), lambda.len());
        let adjoint = (part(h_bar, 0, m2), part(lambda, 0, ml));
        let (mut x_t, mut rest) = split_at_mut(&mut *ends.scratch, h_dot.len());
        rotation_x(gpu, f, adjoint.0, adjoint.1, h_dot, b_dot, &mut x_t)?;
        rotation_terms(
            gpu,
            f,
            point,
            adjoint,
            (part(&x_t, 0, h_dot.len()), kappa, kappa_nr),
            &mut *ends.host,
            &mut rest,
        )
    }

    /// Λ̇ and ẏ along every coordinate's tangent into `lambda_dot` and
    /// `y_dot`, each zeroed first: [`phi_tangent`] along (Ḃ, ċ).
    #[track_caller]
    fn phi_tangents<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        sigma: &mut Sigma<'_>,
        lambda_dot: &mut impl DeviceSliceMut<f64>,
        y_dot: &mut impl DeviceSliceMut<f64>,
        ends: &mut Ends<'_, H, impl DeviceSliceMut<f64>>,
    ) -> Status {
        let Self {
            gpu,
            f,
            point,
            strings,
            vector,
            z,
            b_dot,
            c_dot,
            ..
        } = *self;
        let (ll, yl) = (lambda_dot.len(), y_dot.len());
        gpu.stream().zero(&mut part_mut(lambda_dot, 0, ll))?;
        gpu.stream().zero(&mut part_mut(y_dot, 0, yl))?;
        phi_tangent(
            gpu,
            f,
            point,
            (sigma, strings),
            vector,
            z,
            (b_dot, c_dot),
            (&mut *lambda_dot, &mut *y_dot),
            (&mut *ends.host, &mut *ends.work),
            &mut *ends.scratch,
        )
    }

    /// The product's Φ share ⟨t_A, H_Φ t_B⟩ on the sphere, `n²`
    /// column-major at `A + n B`, read from the device.
    #[track_caller]
    fn sphere_gram<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        y: &impl DeviceSlice<f64>,
        lambda_dot: &impl DeviceSlice<f64>,
        y_dot: &impl DeviceSlice<f64>,
        ends: &mut Ends<'_, H, impl DeviceSliceMut<f64>>,
    ) -> Result<Vec<f64>> {
        let Self {
            gpu,
            vector,
            b_dot,
            c_dot,
            ..
        } = *self;
        let Extents { n, dim, ni, bi, di } = self.x;
        // ⟨t_A, H_Φ t_B⟩ = Ḃ_A·Λ̇_B + ċ_A·(ẏ_B − ċ_B (c·y^c)), the sphere's
        // term the Rayleigh normalization's, column-major at A + n B.
        let (mut gram, mut rest) = split_at_mut(&mut *ends.scratch, n * n);
        let (mut cy, _) = split_at_mut(&mut rest, 1);
        gpu.gemm(
            OP_T,
            OP_N,
            1,
            1,
            di,
            1.0,
            &vector,
            di,
            &part(y, 0, dim),
            di,
            0.0,
            &mut cy,
            1,
        )?;
        let c_y = read(gpu, ends.host, &cy)?[0];
        gpu.gemm(
            OP_T, OP_N, ni, ni, bi, 1.0, &b_dot, bi, lambda_dot, bi, 0.0, &mut gram, ni,
        )?;
        gpu.gemm(
            OP_T, OP_N, ni, ni, di, 1.0, &c_dot, di, y_dot, di, 1.0, &mut gram, ni,
        )?;
        gpu.gemm(
            OP_T, OP_N, ni, ni, di, -c_y, &c_dot, di, &c_dot, di, 1.0, &mut gram, ni,
        )?;
        read(gpu, ends.host, &gram)
    }

    /// `gram`'s share, τκ and κκ summed into `block`, `n²` at `A n + B`.
    fn sum_parts(&self, gram: &[f64], rotation: &RotationTerms, block: &mut [f64]) {
        let n = self.x.n;
        for a in 0..n {
            for b in 0..n {
                let at = a + n * b;
                block[a * n + b] = gram[at] + rotation.tau[at] + rotation.kappa[at];
            }
        }
    }
}
