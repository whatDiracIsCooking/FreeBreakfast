//! Computes the QD body's E^corr\[W\] + Φ^SA side at a fixed symmetric W,
//! at fixed weights or along a weight slot (`docs/nevpt2_cubic.md`, "A QD
//! state", "One root, assembled").
//!
//! It is the QD sibling of
//! [`one_root::functional`](super::super::one_root::functional). Its parts
//! are N's parts, `skeleton_second` at the QD first-order adjoints 𝔞^C,
//! `rotation` (eq. rot3 over the roots) and `product` (N‴ through the QD
//! product), and `multiplier_zc`, Σ_(AB|C) ⟨z^c,C, D_AB f^SA⟩: Φ^SA's
//! Hessian parts at each z^c,C, then [`skeleton_second`] at the Φ adjoint
//! they leave, with no κ, its own call. Each `(3 n_atom)³` over the
//! caller's coordinates, unsummed; linear in W, one call a W.
//!
//! **The CI lines.** Every stack's ċ is the tangent's raw ċ^A_r, every
//! root's side by side: [`product_terms`] runs straight lines of the raw
//! inputs, [`rotation_terms`] reads the roots' generator 𝒦^A from them by
//! the QD product's rule, and Φ^SA's parts take the generator tangent u^A
//! = 𝒦^A C = ċ^A − C D^A_sym, D^A = Cᵀ ċ^A (`rotation`'s "The CI line").
//!
//! **Φ^SA's Hessian parts** at one z, the one-root's `phi_parts` over the
//! roots: Φ^SA's adjoint by [`zc::adjoint`] at the weights, τκ and κκ by
//! the Hessian's [`hessian::rotation_terms`] at it, and the product's
//! share Ḃ_A·Λ̇_B + u_A·ẏ_B along each t_B by [`qd_phi_tangent`], plus the
//! path's second order ⟨Y, ½ (𝒦^A 𝒦^B + 𝒦^B 𝒦^A) C⟩, with Ξ^A = ċ^A − C
//! D^A, Θ^A = ½ (D^A − D^Aᵀ) and G^AB = Ξ^Aᵀ Ξ^B,
//!
//! ```text
//! ⟨Y, 𝒦^A 𝒦^B C⟩ = ⟨CᵀY, Θ^A Θ^B − G^AB⟩ + ⟨Ξ^AᵀY, Θ^B⟩
//! ```
//!
//! from the Grams CᵀY, ċᵀY, Cᵀċ and ċᵀċ; at one root it is the
//! sphere's −(c·y) (u_A·u_B).
//!
//! **The weight slot** (`docs/nevpt2_cubic.md`, "Dynamic weights", eq.
//! dw3): with ẇ^A = W′ D_A E beside the tangents the weights are inputs
//! linear along the path, so the parts are D_ABC (E^corr\[W\] + Φ^SA) and
//! Σ_(AB|C) ⟨z^c,C, D_AB f^SA⟩ with it in every direction. N‴'s lines carry
//! it and pair its row p̈ ([`product_terms`]); the first-order adjoints are
//! the caller's, taken along it; and Φ^SA, linear in the weights at p^Φ_r =
//! ⟨𝒲, γ_r⟩, gains ẇ_B·ṗ^Φ_A through ẇ_B's Λ̇ and ẏ and ẇ_A·ṗ^Φ_B, ṗ^Φ the
//! tangent at fixed weights. No RDM is formed for it: y_r is 2 w_r times a
//! one-body operator on c_r, so c_r·y_r = 2 w_r p^Φ_r and
//!
//! ```text
//! ṗ^Φ_B,r = (u^B_r·y_r + c_r·ẏ_B,r − ẇ^B_r (c_r·y_r) / w_r) / (2 w_r)
//! ```
//!
//! **One coordinate set**, as the one-root side's: the skeletons' first
//! two indices are the integrals' own, the nuclear Cartesians, the rest
//! the caller's.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, Span};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, HostSliceMut, Part, PartMut, part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_integrals_host::v_potential_en::PointCharge;

use super::super::multiplier_z;
use super::super::product::{line_len, product_terms};
use super::super::rotation::{rotation_scratch, rotation_terms};
use super::super::skeleton_second::{skeleton_second, skeleton_second_scratch};
use crate::nevpt2::adjoint::{Functional, put, read};
use crate::nevpt2::hessian::{self, rotation_scratch as hessian_rotation_scratch};
use crate::nevpt2::hessian_product::{qd_phi_tangent, qd_phi_tangent_scratch};
use crate::nevpt2::sc_hvp::EmptyReport;
use crate::nevpt2::zc;
use fb_core_gpu::device::{OP_N, OP_T};
use fb_mcscf::adjoint_xy::{self, Skeleton};

/// The GPU the parts run on, the build's.
const GPU0: usize = 0;

/// The CI Grams' doubles over `n` coordinates of `roots` roots: Cᵀċ,
/// ċᵀċ, ċᵀY and CᵀY, and D_sym, u's coefficients.
fn grams_len(n: usize, roots: usize) -> usize {
    let nr = n * roots;
    2 * roots * nr + nr * nr + nr * roots + roots * roots
}

/// Holds [`functional`]'s tenants of the caller's step scratch.
///
/// They are `adjoint_xy`'s from the region's start, as it lays them, and
/// on gpu0 past the caller's layout the parts' scratch, the product's
/// chunk, Φ^SA's adjoint (h̄, Λ, y, 𝒲), the product's Λ̇ and ẏ along every
/// t_B, a zero κ, the generator tangents u and the CI Grams.
pub struct Spans {
    skeleton: adjoint_xy::Spans,
    scratch: Span<f64>,
    chunk: Span<f64>,
    phi: [Span<f64>; 4],
    product: [Span<f64>; 2],
    kappa: Span<f64>,
    u: Span<f64>,
    grams: Span<f64>,
    host: (usize, usize, usize),
}

impl Spans {
    /// The layout over `n` coordinates at `f`'s shape, `roots` roots of the
    /// sigma `sigma` lays out, for the manager of `dims` and `n_atom`
    /// atoms, the product's chunk holding `lines` lines: `skeleton`'s
    /// bytes are the region's start of `device` and `pinned`, which the
    /// caller reserves first, and the rest is laid past what `device`
    /// holds.
    #[debug_requires(eq!(n, 3 * n_atom), "the coordinates are 3 n_atom")]
    #[debug_requires(le!(1, roots), "a root at least")]
    #[must_use]
    pub fn new(
        device: &mut Layout,
        (dims, n_atom): (&EriDims, usize),
        (f, sigma, roots): (&Functional, &SigmaSpans, usize),
        n: usize,
        lines: usize,
    ) -> Spans {
        let (m, q, act) = (f.n_mo(), f.counts.aux, f.counts.act);
        let (m2, qm2) = (m * m, q * m * m);
        let ny = roots * sigma.dim(CiLayout::Full);
        let second = skeleton_second_scratch(f);
        let rotation = rotation_scratch(f, n, roots);
        let adjoint = zc::adjoint_scratch(f, roots, sigma);
        let tangent = qd_phi_tangent_scratch(f, sigma, roots);
        let cross = hessian_rotation_scratch(f, n);
        let device_len = [second.0, rotation.0, adjoint.0, tangent.0, cross.0, n * n]
            .into_iter()
            .fold(0, usize::max);
        let grams = grams_len(n, roots);
        let pinned = [
            second.1,
            rotation.1,
            adjoint.1,
            tangent.1,
            cross.1,
            n * n,
            grams,
            ny,
        ]
        .into_iter()
        .fold(0, usize::max);
        Spans {
            skeleton: adjoint_xy::Spans::new(dims, n_atom, m, 1),
            scratch: device.span(device_len),
            chunk: device.span(lines.max(1) * line_len(f, ny, n)),
            phi: [m2, qm2, ny, act * act].map(|l| device.span(l)),
            product: [n * qm2, n * ny].map(|l| device.span(l)),
            kappa: device.span(m2),
            u: device.span(n * ny),
            grams: device.span(grams),
            host: (pinned, lines.max(1) * n, adjoint.2.max(tangent.2)),
        }
    }

    /// The skeleton's layout, the region's start on every GPU.
    #[must_use]
    pub fn skeleton(&self) -> &adjoint_xy::Spans {
        &self.skeleton
    }

    /// The host ends [`functional`] takes, doubles: the pinned one, the
    /// product's chunk's, and the heap work.
    #[must_use]
    pub fn host(&self) -> (usize, usize, usize) {
        self.host
    }

    /// The tenants on `lease`.
    #[must_use]
    pub fn carve<'a>(self, lease: &'a Lease<'_>) -> Tenants<'a> {
        let dev = |span| lease.device(GPU0, span);
        Tenants {
            skeleton: self.skeleton.carve(lease),
            scratch: dev(self.scratch),
            chunk: dev(self.chunk),
            phi: self.phi.map(dev),
            product: self.product.map(dev),
            kappa: dev(self.kappa),
            u: dev(self.u),
            grams: dev(self.grams),
        }
    }
}

/// [`Spans`] carved.
pub struct Tenants<'a> {
    skeleton: adjoint_xy::Tenants<'a>,
    scratch: DeviceScratch<'a, f64>,
    chunk: DeviceScratch<'a, f64>,
    phi: [DeviceScratch<'a, f64>; 4],
    product: [DeviceScratch<'a, f64>; 2],
    kappa: DeviceScratch<'a, f64>,
    u: DeviceScratch<'a, f64>,
    grams: DeviceScratch<'a, f64>,
}

/// The roots' first-order data over `n` coordinates of `r` roots from Cᵀċ
/// (`p`, R × nR column-major) and ċᵀċ (`q`, nR × nR): D^A, Θ^A and
/// G^AB, each R × R at `s + R t`.
struct Generator {
    n: usize,
    r: usize,
    d: Vec<f64>,
    q: Vec<f64>,
}

impl Generator {
    /// D^A_st = c_s·ċ^A_t.
    fn d(&self, a: usize, s: usize, t: usize) -> f64 {
        self.d[s + self.r * (a * self.r + t)]
    }

    /// Θ^A_st = ½ (D^A_st − D^A_ts).
    fn theta(&self, a: usize, s: usize, t: usize) -> f64 {
        0.5 * (self.d(a, s, t) - self.d(a, t, s))
    }

    /// G^AB_st = Ξ^A_s·Ξ^B_t = ċ^A_s·ċ^B_t − Σ_u D^A_us D^B_ut.
    fn g(&self, (a, b): (usize, usize), s: usize, t: usize) -> f64 {
        let nr = self.n * self.r;
        let q = self.q[(a * self.r + s) + nr * (b * self.r + t)];
        q - (0..self.r)
            .map(|u| self.d(a, u, s) * self.d(b, u, t))
            .sum::<f64>()
    }

    /// ⟨Y, 𝒦^A 𝒦^B C⟩ (the module's), from E = CᵀY (`e`, R × R) and
    /// V = ċᵀY (`v`, nR × R).
    fn second(&self, (a, b): (usize, usize), e: &[f64], v: &[f64]) -> f64 {
        let (r, nr) = (self.r, self.n * self.r);
        let mut sum = 0.0;
        for s in 0..r {
            for t in 0..r {
                let tt = (0..r)
                    .map(|u| self.theta(a, s, u) * self.theta(b, u, t))
                    .sum::<f64>();
                sum += e[s + r * t] * (tt - self.g((a, b), s, t));
                // (Ξ^AᵀY)_st = ċ^A_s·y_t − Σ_u D^A_us E_ut.
                let xi_y = v[(a * r + s) + nr * t]
                    - (0..r).map(|u| self.d(a, u, s) * e[u + r * t]).sum::<f64>();
                sum += xi_y * self.theta(b, s, t);
            }
        }
        sum
    }
}

impl Generator {
    /// ṗ^Φ_b, a number a root (the module's "The weight slot"), from E =
    /// CᵀY (`e`), V = ċᵀY (`v`) and Cᵀẏ (`c_y_dot`, R × nR), ẏ along `b`'s
    /// slot `w_dot` too; zero at a weight of 0, which no slot moves.
    fn weight_tangent(
        &self,
        b: usize,
        (weights, w_dot): (&[f64], &[f64]),
        (e, v, c_y_dot): (&[f64], &[f64], &[f64]),
    ) -> Vec<f64> {
        let (r, nr) = (self.r, self.n * self.r);
        (0..r)
            .map(|t| {
                if weights[t] == 0.0 {
                    return 0.0;
                }
                let sym: f64 = (0..r)
                    .map(|s| 0.5 * (self.d(b, s, t) + self.d(b, t, s)) * e[s + r * t])
                    .sum();
                let u_y = v[(b * r + t) + nr * t] - sym;
                let slot = w_dot[t] * e[t + r * t] / weights[t];
                (u_y + c_y_dot[t + r * (b * r + t)] - slot) / (2.0 * weights[t])
            })
            .collect()
    }
}

/// `C = alpha Aᵀ B` on gpu0, A `k × m` and B `k × n` column-major, C `m ×
/// n`, each extent checked against the BLAS's 32-bit dispatch.
///
/// # Errors
/// `InvalidConfig` for an extent past it; the gemm's failure.
fn gram(
    gpu: &GpuResources,
    (m, n, k): (usize, usize, usize),
    (a, b): (&Part<'_, f64>, &Part<'_, f64>),
    alpha: f64,
    c: &mut PartMut<'_, f64>,
) -> Status {
    let blas = |extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "nevpt2 cubic QD functional: an extent of {extent} is past the BLAS's 32-bit \
                 dispatch"
            ))
        })
    };
    let (mi, ni, ki) = (blas(m)?, blas(n)?, blas(k)?);
    gpu.gemm(OP_T, OP_N, mi, ni, ki, alpha, a, ki, b, ki, 0.0, c, mi)
}

/// N's parts and `multiplier_zc` (the module's) added onto `into`'s
/// `skeleton_second`, `rotation`, `product` and `multiplier_zc`, each
/// `(3 n_atom)³`; returns the product's raw asymmetry, which `raw` holds.
///
/// The build's arguments come first, as [`skeleton_second`] takes them.
/// Then on gpu0 the point `(h_MO, B_MO, C)`, C the orthonormal roots side
/// by side at the state average's `weights`, with a sigma and strings;
/// N's adjoint `(h̄, Λ, y)`, E^corr\[W\]'s and Φ^SA's at the point's z^c,
/// y every root's; every coordinate's first-order adjoint 𝔞^C `(h̄^C,
/// Λ^C, ẏ^C)`, N″ t_C over the raw inputs at W, ẏ^C the raw y's tangent
/// (not the QD Hessian product's, the generators' image); the tangents
/// `(ḣ, Ḃ, ċ, κ, κ_nr, ẇ)`, ċ raw (the module's "The CI lines"), κ the
/// total and ẇ the weight slot, a number a root and coordinate summing to 0
/// over the roots, or `None` at fixed weights, the first-order adjoints
/// taken along it too; and z^c,C, `n_mo²` a coordinate. `product` writes one
/// line's g″ of E^corr\[W\] + Φ^SA (the QD product's) and its p̈ as
/// [`product_terms`]' closure does, handed the sigma and the heap work, and `empty` is its reports
/// under SC. The host ends hold [`Spans::host`]'s.
///
/// # Errors
/// `InvalidConfig` for an extent past the BLAS's 32-bit dispatch or a slot
/// moving a weight of 0; [`product_terms`]', [`skeleton_second`]'s, [`rotation_terms`]',
/// [`zc::adjoint`]'s, [`hessian::rotation_terms`]', [`qd_phi_tangent`]'s,
/// a gemm's, a copy's, a zero's or a read's, each part's accumulator
/// holding what came before.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(le!(1, weights.len()), "a root at least")]
#[debug_requires(
    eq!(point.0.len(), f.n_mo() * f.n_mo())
        && eq!(point.1.len(), f.counts.aux * point.0.len())
        && eq!(point.2.len() % weights.len(), 0),
    "h is n_mo², B n_aux n_mo² and C every root's"
)]
#[debug_requires(
    eq!(adjoint.0.len(), point.0.len())
        && eq!(adjoint.1.len(), point.1.len())
        && eq!(adjoint.2.len(), point.2.len()),
    "N's adjoint is the point's shape"
)]
#[debug_requires(
    eq!(stacks.0.len() % point.0.len(), 0)
        && eq!(stacks.1.len() * point.0.len(), stacks.0.len() * point.1.len())
        && eq!(stacks.2.len() * point.0.len(), stacks.0.len() * point.2.len())
        && eq!(stacks.3.len(), stacks.0.len())
        && eq!(stacks.4.len(), stacks.0.len())
        && eq!(zc.len(), stacks.0.len()),
    "the stacks and z^c are whole coordinates"
)]
#[debug_requires(
    eq!(
        stacks.5.map_or(stacks.0.len() * weights.len(), |w| w.len() * point.0.len()),
        stacks.0.len() * weights.len()
    ),
    "ẇ is a number a root and coordinate"
)]
#[debug_requires(
    eq!(first_order.0.len(), stacks.0.len())
        && eq!(first_order.1.len(), stacks.1.len())
        && eq!(first_order.2.len(), stacks.2.len()),
    "a first-order adjoint a coordinate"
)]
#[debug_requires(
    eq!(into.0.len(), into.1.len())
        && eq!(into.2.len(), into.1.len())
        && eq!(into.3.len(), into.1.len()),
    "the parts are one size"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the build's arguments, then the point, the adjoints, the stacks, z^c and the ends, each once"
)]
#[expect(
    clippy::type_complexity,
    reason = "the stacks and the parts, spelled out once"
)]
#[expect(
    clippy::too_many_lines,
    reason = "N's three parts, then Φ^SA's parts a coordinate at a time, in order"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "the Grams and a coordinate's n² block on the host"
)]
#[track_caller]
pub fn functional<P, H, G>(
    tenants: &mut Tenants<'_>,
    f: &Functional,
    manager: &EriManager,
    eri: (&EriDims, (&BasisSet, &BasisSet)),
    held: &mut Held<'_>,
    build: (
        (Part<'_, f64>, Part<'_, f64>),
        (Part<'_, f64>, Part<'_, f64>),
        ((&[f64], &[f64]), &[PointCharge]),
    ),
    (point, (weights, root)): (
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (
            &[f64],
            (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
        ),
    ),
    adjoint: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    first_order: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    stacks: (
        Part<'_, f64>,
        Part<'_, f64>,
        Part<'_, f64>,
        Part<'_, f64>,
        Part<'_, f64>,
        Option<&[f64]>,
    ),
    zc: Part<'_, f64>,
    (empty, mut product): (&[EmptyReport], P),
    (host, chunk_host, work): (&mut Option<H>, &mut Option<G>, &mut [f64]),
    pieces: Skeleton<'_>,
    raw: &mut [f64],
    into: (&mut [f64], &mut [f64], &mut [f64], &mut [f64]),
) -> Result<f64>
where
    P: FnMut(
        &GpuResources,
        (&mut Sigma<'_>, &mut [f64]),
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
        &mut PartMut<'_, f64>,
        &mut [f64],
    ) -> Status,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    G: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let (m2, bq) = (f.n_mo() * f.n_mo(), point.1.len());
    let n = stacks.0.len() / m2;
    let (r, ny) = (weights.len(), point.2.len());
    let l = ny / r;
    let (sigma, strings) = root;
    let (skeleton, rotation, products, zc_into) = into;
    let Tenants {
        skeleton: build_tenants,
        scratch,
        chunk,
        phi,
        product: tangents_out,
        kappa,
        u,
        grams,
    } = tenants;
    let (h_dot, b_dot, c_dot, kappa_total, kappa_nr, w_dot) = stacks;

    // N's parts: N‴ along the raw lines, k = 2 at 𝔞^C, eq. rot3 over the
    // roots.
    let asymmetry = {
        let gpu = held.gpu(GPU0);
        product_terms(
            gpu,
            f,
            (h_dot, b_dot, c_dot, w_dot),
            empty,
            |line, out, p_ddot| product(gpu, (&mut *sigma, &mut *work), line, out, p_ddot),
            (&mut *chunk, chunk_host),
            (raw, products),
        )?
    };
    let (cs, fit, ao) = build;
    skeleton_second(
        build_tenants,
        f,
        manager,
        eri,
        held,
        cs,
        fit,
        ao,
        (point.0, point.1),
        (adjoint.0, adjoint.1),
        0..n,
        (first_order.0, first_order.1),
        kappa_total,
        (&mut *host, &mut *scratch),
        Skeleton {
            phi: &mut *pieces.phi,
            density: &mut *pieces.density,
            weight: &mut *pieces.weight,
            w: &mut *pieces.w,
        },
        skeleton,
    )?;
    let terms = rotation_terms(
        held.gpu(GPU0),
        f,
        r,
        point,
        adjoint,
        first_order,
        (h_dot, b_dot, c_dot, kappa_total),
        (&mut *host, &mut *scratch),
    )?;
    rotation.iter_mut().zip(&terms).for_each(|(o, v)| *o += v);

    // The roots' generator: D = Cᵀċ and ċᵀċ, then u = ċ − C D_sym.
    let nr = n * r;
    let (mut d_dev, mut rest) = split_at_mut(grams, r * nr);
    let (mut q_dev, mut rest) = split_at_mut(&mut rest, nr * nr);
    let (mut v_dev, mut rest) = split_at_mut(&mut rest, nr * r);
    let (mut e_dev, mut sym_dev) = split_at_mut(&mut rest, r * r);
    let generator = {
        let gpu = held.gpu(GPU0);
        gram(gpu, (r, nr, l), (&point.2, &c_dot), 1.0, &mut d_dev)?;
        gram(gpu, (nr, nr, l), (&c_dot, &c_dot), 1.0, &mut q_dev)?;
        Generator {
            n,
            r,
            d: read(gpu, host, &d_dev)?,
            q: read(gpu, host, &q_dev)?,
        }
    };
    {
        let gpu = held.gpu(GPU0);
        let sym = (0..nr).flat_map(|col| {
            let (a, t) = (col / r, col % r);
            let g = &generator;
            (0..r).map(move |s| 0.5 * (g.d(a, s, t) + g.d(a, t, s)))
        });
        let len = sym_dev.len();
        put(gpu, host, &mut part_mut(&mut sym_dev, 0, len), sym)?;
        gpu.stream()
            .copy_device(&mut part_mut(u, 0, n * ny), &c_dot)?;
        let blas = |extent: usize| {
            i32::try_from(extent).map_err(|_| {
                Error::config(format!(
                    "nevpt2 cubic QD functional: an extent of {extent} is past the BLAS's 32-bit \
                     dispatch"
                ))
            })
        };
        let (li, ri, nri) = (blas(l)?, blas(r)?, blas(nr)?);
        gpu.gemm(
            OP_N,
            OP_N,
            li,
            nri,
            ri,
            -1.0,
            &point.2,
            li,
            &part(&sym_dev, 0, r * nr),
            ri,
            1.0,
            &mut part_mut(u, 0, n * ny),
            li,
        )?;
    }
    let u_stack = part(&*u, 0, n * ny);

    // multiplier_zc, one C at a time: Φ^SA's parts at z^c,C, then the
    // skeleton at the Φ adjoint they leave, with no κ.
    held.gpu(GPU0).stream().zero(&mut part_mut(kappa, 0, m2))?;
    let [h_bar, lambda, y, w_act] = phi;
    let [lambda_dot, y_dot] = tangents_out;
    let (ml, mb, yl) = (h_bar.len(), lambda.len(), y.len());
    let mut block = vec![0.0; n * n];
    for c in 0..n {
        let z = part(&zc, c * m2, m2);
        multiplier_z(
            c..c + 1,
            &mut block,
            |_, b| {
                let gpu = held.gpu(GPU0);
                let stream = gpu.stream();
                stream.zero(&mut part_mut(&mut *h_bar, 0, ml))?;
                stream.zero(&mut part_mut(&mut *lambda, 0, mb))?;
                stream.zero(&mut part_mut(&mut *y, 0, yl))?;
                zc::adjoint(
                    gpu,
                    f,
                    (point.0, point.1),
                    (&mut *sigma, strings),
                    (weights, point.2),
                    z,
                    (&mut *h_bar, &mut *lambda, &mut *y, &mut *w_act),
                    (&mut *host, &mut *work),
                    &mut *scratch,
                )?;
                let cross = hessian::rotation_terms(
                    gpu,
                    f,
                    (point.0, point.1),
                    (part(&*h_bar, 0, ml), part(&*lambda, 0, mb)),
                    (h_dot, b_dot, kappa_total, kappa_nr),
                    &mut *host,
                    &mut *scratch,
                )?;
                let (ll, dl) = (lambda_dot.len(), y_dot.len());
                stream.zero(&mut part_mut(&mut *lambda_dot, 0, ll))?;
                stream.zero(&mut part_mut(&mut *y_dot, 0, dl))?;
                qd_phi_tangent(
                    gpu,
                    f,
                    (point.0, point.1),
                    (&mut *sigma, strings),
                    (weights, point.2),
                    z,
                    (b_dot, u_stack, w_dot),
                    (&mut *lambda_dot, &mut *y_dot),
                    (&mut *host, &mut *work),
                    &mut *scratch,
                )?;
                // Ḃ_A·Λ̇_B + u_A·ẏ_B, column-major at A + n B.
                let (mut pair, _) = split_at_mut(&mut *scratch, n * n);
                gram(
                    gpu,
                    (n, n, bq),
                    (&b_dot, &part(&*lambda_dot, 0, n * bq)),
                    1.0,
                    &mut pair,
                )?;
                let paired = read(gpu, host, &pair)?;
                gram(
                    gpu,
                    (n, n, ny),
                    (&u_stack, &part(&*y_dot, 0, n * ny)),
                    1.0,
                    &mut pair,
                )?;
                let paired_c = read(gpu, host, &pair)?;
                // The path's second order, from CᵀY and ċᵀY.
                let y_at = part(&*y, 0, ny);
                gram(gpu, (r, r, l), (&point.2, &y_at), 1.0, &mut e_dev)?;
                gram(gpu, (nr, r, l), (&c_dot, &y_at), 1.0, &mut v_dev)?;
                let (e, v) = (read(gpu, host, &e_dev)?, read(gpu, host, &v_dev)?);
                for a in 0..n {
                    for bb in 0..n {
                        let at = a + n * bb;
                        let second = 0.5
                            * (generator.second((a, bb), &e, &v)
                                + generator.second((bb, a), &e, &v));
                        b[a * n + bb] =
                            paired[at] + paired_c[at] + second + cross.tau[at] + cross.kappa[at];
                    }
                }
                // ẇ_A·ṗ^Φ_B, the weight slot's row.
                if let Some(slot) = w_dot {
                    gram(
                        gpu,
                        (r, nr, l),
                        (&point.2, &part(&*y_dot, 0, n * ny)),
                        1.0,
                        &mut d_dev,
                    )?;
                    let c_y_dot = read(gpu, host, &d_dev)?;
                    let of = |x: usize| &slot[x * r..(x + 1) * r];
                    for bb in 0..n {
                        let p_dot =
                            generator.weight_tangent(bb, (weights, of(bb)), (&e, &v, &c_y_dot));
                        for a in 0..n {
                            b[a * n + bb] +=
                                of(a).iter().zip(&p_dot).map(|(w, p)| w * p).sum::<f64>();
                        }
                    }
                }
                Ok(())
            },
            &mut *zc_into,
        )?;
        let phi_adjoint = (part(&*h_bar, 0, ml), part(&*lambda, 0, mb));
        skeleton_second(
            build_tenants,
            f,
            manager,
            eri,
            held,
            cs,
            fit,
            ao,
            (point.0, point.1),
            phi_adjoint,
            c..c + 1,
            phi_adjoint,
            part(&*kappa, 0, m2),
            (&mut *host, &mut *scratch),
            Skeleton {
                phi: &mut *pieces.phi,
                density: &mut *pieces.density,
                weight: &mut *pieces.weight,
                w: &mut *pieces.w,
            },
            &mut *zc_into,
        )?;
    }
    Ok(asymmetry)
}

#[cfg(test)]
#[expect(clippy::disallowed_macros, reason = "a test's small host arrays")]
mod tests {
    use super::*;

    /// At one root the path's second order is the sphere's −(c·y)
    /// (u_A·u_B), u_A off the root.
    #[test]
    fn at_one_root_the_second_order_is_the_spheres() {
        // Two coordinates, one root: D^A = c·ċ^A, ċᵀċ.
        let (d, q) = (vec![0.3, -0.2], vec![1.0, 0.4, 0.4, 2.0]);
        let g = Generator { n: 2, r: 1, d, q };
        let (cy, v) = (0.7, [0.5, -0.1]);
        let uu = 0.4 - 0.3 * -0.2;
        assert!((g.second((0, 1), &[cy], &v) + cy * uu).abs() < 1e-15);
    }

    /// ṗ^Φ of a one-body form: y_r = 2 w_r M c_r along (M + t N, c_r + t
    /// ċ_r, w + t ẇ) gives ṗ_r = c_r·N c_r + 2 ċ_r·M c_r, whatever ẇ is.
    #[test]
    fn the_weight_tangent_is_the_forms_at_fixed_weights() {
        let (m, k) = ([[0.7, 0.2], [0.2, -0.4]], [[0.1, -0.3], [-0.3, 0.5]]);
        let (weights, w_dot) = ([0.7, 0.3], [0.05, -0.05]);
        // The roots the unit vectors, ċ a rotation by θ: u = ċ.
        let theta = 0.3;
        let (c, c_dot) = ([[1.0, 0.0], [0.0, 1.0]], [[0.0, theta], [-theta, 0.0]]);
        let of = |m: [[f64; 2]; 2], x: [f64; 2]| -> [f64; 2] {
            [0, 1].map(|i| m[i][0] * x[0] + m[i][1] * x[1])
        };
        let dot = |a: [f64; 2], b: [f64; 2]| a[0] * b[0] + a[1] * b[1];
        let y = [0, 1].map(|r| of(m, c[r]).map(|x| 2.0 * weights[r] * x));
        let y_dot = [0, 1].map(|r| {
            let (mc, nc, md) = (of(m, c[r]), of(k, c[r]), of(m, c_dot[r]));
            [0, 1].map(|i| 2.0 * (w_dot[r] * mc[i] + weights[r] * (nc[i] + md[i])))
        });
        let gram = |a: [[f64; 2]; 2], b: [[f64; 2]; 2]| -> Vec<f64> {
            (0..4).map(|i| dot(a[i % 2], b[i / 2])).collect()
        };
        let g = Generator {
            n: 1,
            r: 2,
            d: gram(c, c_dot),
            q: gram(c_dot, c_dot),
        };
        let got = g.weight_tangent(
            0,
            (&weights, &w_dot),
            (&gram(c, y), &gram(c_dot, y), &gram(c, y_dot)),
        );
        for r in 0..2 {
            let want = dot(c[r], of(k, c[r])) + 2.0 * dot(c_dot[r], of(m, c[r]));
            assert!((got[r] - want).abs() < 1e-15, "{r}: {} {want}", got[r]);
        }
    }

    /// Two roots rotated into each other along A alone: 𝒦^A 𝒦^A C = −C
    /// Θ^Aᵀ Θ^A, so ⟨Y, ·⟩ is −θ² tr(CᵀY).
    #[test]
    fn a_pure_rotation_turns_the_roots_through_minus_theta_squared() {
        // ċ_0 = θ c_1, ċ_1 = −θ c_0: D_10 = θ, D_01 = −θ, Ξ = 0.
        let theta = 0.25;
        let d = vec![0.0, theta, -theta, 0.0];
        let q = vec![theta * theta, 0.0, 0.0, theta * theta];
        let g = Generator { n: 1, r: 2, d, q };
        let e = [0.6, 0.1, -0.2, 0.9];
        // ċᵀY = Dᵀ CᵀY for ċ in the roots' span.
        let v = [theta * e[1], -theta * e[0], theta * e[3], -theta * e[2]];
        let want = -theta * theta * (e[0] + e[3]);
        assert!((g.second((0, 0), &e, &v) - want).abs() < 1e-15);
    }
}
