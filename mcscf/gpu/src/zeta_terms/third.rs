//! Computes ζ's third share of eq. `cubic` along the path columns x^A, and
//! the covector (∂²T/∂λ∂λ)·x^A that b^A reads as ζ's Hessian share, on gpu0.
//!
//! The third share is T's full third path derivative
//! (`docs/nevpt2_cubic.md`, "A QD state": ζ's term T is its full third path
//! derivative), and the covector is ζ's Hessian share. The share is the sum
//! of its four groups, each a sibling's, each dropping the core energy; this
//! module adds and places them:
//!
//! | k | Group | Built | Placed |
//! |---|---|---|---|
//! | 3 | ∂³T/∂R∂R∂R | [`Share::lxyz`] | written |
//! | 2 | `Σ_(xy\|z) ∂³T/∂R_x∂R_y∂λ · x^z` | [`Share::lxxl`] over every coordinate | added |
//! | 1 | `Σ_(x\|yz) x^yᵀ ∂_x(∂²T/∂λ∂λ) x^z` | [`xx_r::Tenants::blocks`]' sum over the path columns | each coordinate's block added at its three splits, [`k2::split`] |
//! | 0 | ∇³_λ T(x^x, x^y, x^z) | [`k0::Tenants::lll`] | added |
//!
//! **Past k3.** [`Share::lxyz`] is [`Share::k3`], eq. exyz less the moved
//! term, plus [`Share::moved`], that term, which counts with k = 2 wherever
//! k = 3 is `df_cubic::k3`'s at a density holding T's. So
//! [`Tenants::lower`], the share for such a caller, is the moved term and
//! the groups k = 2, 1 and 0.
//!
//! **The covector** ([`Tenants::covector`]) is in 𝒵's eigenbasis, as
//! [`xx_r`] and [`k0`] take it: with `xx_r::eigenbasis`' V, shifted
//! weights w and σ, and x′ a column's image (its pairs, D V and Vᵀ A V's
//! slots),
//!
//! ```text
//! (∂²T/∂λ∂λ) x = Pᵀ σ (𝒜[w] − 𝒜[1/n]) x′,    𝒜[w] = Σ_k w_k ∇²_λ E_k at u = C V
//! ```
//!
//! Pᵀ the image's transpose, which is its inverse (the pairs as they are,
//! D′ Vᵀ and V A′ Vᵀ's slots): the image is orthogonal in the plain dot
//! product, Θ's packed one being half the Frobenius product of an
//! antisymmetric A. Each 𝒜\[w\] x′ is
//! [`ThirdDerivative::apply_integrals`] of the operator made at x′, at
//! the point's own integrals in its derivative's place: E less V_nn is
//! linear and homogeneous in (h, (pq|rs)), so its Hessian at the integrals
//! is its derivative along them, at `h^x = ½ Cᵀ h C`, `τ = ¼ 1` and `B^x =
//! 0`, which make h̃ = Cᵀ h C and W̃ = ½ L, so (pq|rs)~ = (pq|rs). Its CI
//! rows are in the energy's convention, off every root, as the operator
//! writes them. At 𝒵 = 0 it is zero and nothing is launched.
//!
//! **Its scratch is the caller's step scratch**, laid out by
//! [`Spans::new`] in `mem_budget` and carved once a body
//! ([`Spans::carve`]): on gpu0 u, the columns' images, h C, ½ Cᵀ h C,
//! ¼ 1, a zero B^x (`n_aux n_mo²`) and one covector; pinned the copies'
//! host end, the roots, 𝒵, V and Vᵀ, the two averages, the images'
//! covectors and the k = 1 group's four blocks (`3 n_atom k²` each). Its
//! manager calls are [`EriManager::transform`]'s, one an operator, and the
//! groups'.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::v_potential_en::PointCharge;

use super::xx::Blocks;
use super::xx_r::{Eigen, Extents, eigenbasis, image};
use super::{GPU0, Polarized, Tenants as Share, k0, xx_r, xxl, xyz};
use crate::cubic::k2;
use crate::derivative::{self, Point};
use crate::df_cubic::K3Spans;
use crate::df_hessian::FirstDerivatives;
use crate::orbital_pairs::Pairs;
use crate::third_derivative::{self, Rotations, ThirdDerivative};
use crate::{OP_N, OP_T, exy, hessian_explicit, home};

/// What a layout is for: `n_ao`, `n_mo`, `n_aux`, a CI vector's length,
/// the roots, the packed pairs, a column's doubles, the columns and the
/// atoms.
#[derive(Clone, Copy)]
struct Shape {
    n: usize,
    m: usize,
    q: usize,
    dim: usize,
    roots: usize,
    count: usize,
    size: usize,
    k: usize,
    n_atom: usize,
}

/// The module's tenants of the caller's step scratch on gpu0 (the
/// module's "Its scratch").
pub struct Spans {
    shape: Shape,
    u: Span<f64>,
    columns: Span<f64>,
    hc: Span<f64>,
    h_mo: Span<f64>,
    quarter: Span<f64>,
    zero: Span<f64>,
    y: Span<f64>,
    h_io: Span<f64>,
    h_roots: Span<f64>,
    h_small: Span<f64>,
    h_images: Span<f64>,
    h_blocks: Span<f64>,
}

/// [`Spans`]' tenants carved for one body ([`Spans::carve`]).
pub struct Tenants<'a> {
    shape: Shape,
    u: DeviceScratch<'a, f64>,
    columns: DeviceScratch<'a, f64>,
    hc: DeviceScratch<'a, f64>,
    h_mo: DeviceScratch<'a, f64>,
    quarter: DeviceScratch<'a, f64>,
    zero: DeviceScratch<'a, f64>,
    y: DeviceScratch<'a, f64>,
    h_io: Option<PinnedScratch<'a, f64>>,
    h_roots: PinnedScratch<'a, f64>,
    h_small: PinnedScratch<'a, f64>,
    h_images: PinnedScratch<'a, f64>,
    h_blocks: PinnedScratch<'a, f64>,
}

impl Spans {
    /// The layout at `(n_mo, n_core, n_act)` orbitals of the manager of
    /// `dims`, for `n_roots` roots of `dim` determinants each in the full
    /// layout, `k` columns at every pair's rotation and `n_atom` atoms, the
    /// next tenants of `device` and `pinned`.
    ///
    /// # Errors
    /// [`Pairs::new`]'s, for spaces past `n_mo` or pairs past a 32-bit
    /// index.
    #[debug_requires(le!(2, n_roots) && le!(1, k), "two roots and a column")]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        dims: &EriDims,
        (n_mo, n_core, n_act): (usize, usize, usize),
        (dim, n_roots): (usize, usize),
        k: usize,
        n_atom: usize,
    ) -> Result<Self> {
        let count = Pairs::new(n_mo, n_core, n_act)?.count();
        let (n, m, q) = (dims.n_ao, n_mo, dims.n_aux);
        let (lr, r2) = (dim * n_roots, n_roots * n_roots);
        let size = count + lr + n_roots * (n_roots - 1) / 2;
        Ok(Self {
            shape: Shape {
                n,
                m,
                q,
                dim,
                roots: n_roots,
                count,
                size,
                k,
                n_atom,
            },
            u: device.span(lr),
            columns: device.span(k * size),
            hc: device.span(n * m),
            h_mo: device.span(m * m),
            quarter: device.span(m * m),
            zero: device.span(q * m * m),
            y: device.span(size),
            h_io: pinned.span([lr, k * size, m * m].into_iter().max().unwrap_or(1)),
            h_roots: pinned.span(lr),
            h_small: pinned.span(3 * r2 + 2 * n_roots),
            h_images: pinned.span(k * size),
            h_blocks: pinned.span(4 * 3 * n_atom * k * k),
        })
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        let (device, pin) = (
            |span| scratch.device(GPU0, span),
            |span| scratch.pinned(GPU0, span),
        );
        Tenants {
            shape: self.shape,
            u: device(self.u),
            columns: device(self.columns),
            hc: device(self.hc),
            h_mo: device(self.h_mo),
            quarter: device(self.quarter),
            zero: device(self.zero),
            y: device(self.y),
            h_io: Some(pin(self.h_io)),
            h_roots: pin(self.h_roots),
            h_small: pin(self.h_small),
            h_images: pin(self.h_images),
            h_blocks: pin(self.h_blocks),
        }
    }
}

impl Tenants<'_> {
    /// ζ's third share (the module's table) into `into`, `(3 n_atom)³` at
    /// `(x 3 n_atom + y) 3 n_atom + z`, hartree/bohr³, which it
    /// overwrites, along `columns`, a column a coordinate in
    /// [`Share::lxl`]'s layout on the host. It reads what [`Share::lxy`]
    /// leaves at the same ζ, point and manager, as [`Share::lxyz`] does:
    /// `polarized`, the share's tenants, and `(w_pq, densities)`. The
    /// groups' tenants `(moved, along, turned, triple)` are laid out for
    /// these orbitals, roots and every atom, `turned` for the spans' k
    /// columns; `walk` with its rotation for the share's, `along`'s and
    /// `turned`'s runs, `operator` for the roots, `explicit` with its
    /// rotation and `connection` for every atom. The rest are the groups'
    /// own: `(k3, scratch)` and `(pool, first)` [`Share::lxyz`]'s,
    /// `(walk, sigma, sets)`, `(s_x, h_x, charges)`, `fit`, `point` and
    /// `active` [`Share::lxxl`]'s, the roots, C and h `point`'s. The
    /// manager is made at a least holding each group's.
    ///
    /// # Errors
    /// The groups' (`Unsupported` for a basis past the cubic or the
    /// derivative kernels, before anything is launched), an enqueue's and
    /// a read's.
    ///
    /// # Panics
    /// As the groups'. If an earlier read through the tenants failed,
    /// which took its host end with it.
    #[debug_requires(
        eq!(self.shape.k, 3 * self.shape.n_atom)
            && eq!(self.shape.n_atom, bases.0.natoms() as usize),
        "the spans were laid out for a column a coordinate of this molecule"
    )]
    #[debug_requires(
        eq!(columns.len(), self.shape.k * self.shape.size)
            && eq!(into.len(), self.shape.k.pow(3)),
        "a column a coordinate at every pair's rotation, and into (3 n_atom)³"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the four groups' tenants and inputs, the columns and the share"
    )]
    #[track_caller]
    pub fn third(
        &mut self,
        share: &mut Share<'_>,
        manager: &EriManager,
        (dims, bases, molecule): (&EriDims, (&BasisSet, &BasisSet), &Molecule),
        held: &mut Held<'_>,
        (k3, scratch): (K3Spans, &Lease<'_>),
        (pool, first): (&HostPool, &dyn FirstDerivatives),
        (walk, sigma, sets, operator): (
            &mut derivative::Tenants<'_>,
            &mut Sigma<'_>,
            (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
            &mut third_derivative::Tenants<'_>,
        ),
        (explicit, connection): (&mut hessian_explicit::Tenants<'_>, &mut exy::Tenants<'_>),
        (moved, along, turned, triple): (
            &mut xyz::Tenants<'_>,
            &mut xxl::Tenants<'_>,
            &mut xx_r::Tenants<'_>,
            &mut k0::Tenants<'_>,
        ),
        (s_x, h_x, charges): (&[f64], &[f64], &[PointCharge]),
        fit: (Part<'_, f64>, Part<'_, f64>),
        (point, active): (&Point<'_>, (f64, &ActiveSpaceInto<'_>)),
        (zeta, polarized, lxy): (&[f64], &Polarized<'_>, (&[f64], &[f64])),
        columns: &[f64],
        into: &mut [f64],
    ) -> Status {
        share.k3(
            manager,
            (dims, bases, molecule),
            held,
            (k3, scratch),
            (pool, first),
            (point.h, point.c),
            fit.0,
            polarized,
            lxy,
            into,
        )?;
        self.lower(
            share,
            manager,
            (dims, bases),
            held,
            (walk, sigma, sets, operator),
            (explicit, connection),
            (moved, along, turned, triple),
            (s_x, h_x, charges),
            fit,
            (point, active),
            zeta,
            columns,
            into,
        )
    }

    /// The share less [`Share::k3`] (the module's "Past k3") added onto
    /// `into`, for a caller whose k = 3 is [`df_cubic::k3`](crate::df_cubic::k3())'s
    /// at the Lagrangian's relaxed density. Its inputs are
    /// [`Self::third`]'s less [`Share::k3`]'s, and it reads what
    /// [`Share::lxy`] leaves at the same ζ, point and manager.
    ///
    /// # Errors
    /// The groups' (`Unsupported` for a basis past the derivative kernels,
    /// before anything is launched), an enqueue's and a read's.
    ///
    /// # Panics
    /// As the groups'. If an earlier read through the tenants failed,
    /// which took its host end with it.
    #[debug_requires(
        eq!(self.shape.k, 3 * self.shape.n_atom)
            && eq!(self.shape.n_atom, bases.0.natoms() as usize),
        "the spans were laid out for a column a coordinate of this molecule"
    )]
    #[debug_requires(
        eq!(columns.len(), self.shape.k * self.shape.size)
            && eq!(into.len(), self.shape.k.pow(3)),
        "a column a coordinate at every pair's rotation, and into (3 n_atom)³"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the groups' tenants and inputs, the columns and the share"
    )]
    #[track_caller]
    pub fn lower(
        &mut self,
        share: &mut Share<'_>,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (walk, sigma, sets, operator): (
            &mut derivative::Tenants<'_>,
            &mut Sigma<'_>,
            (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
            &mut third_derivative::Tenants<'_>,
        ),
        (explicit, connection): (&mut hessian_explicit::Tenants<'_>, &mut exy::Tenants<'_>),
        (moved, along, turned, triple): (
            &mut xyz::Tenants<'_>,
            &mut xxl::Tenants<'_>,
            &mut xx_r::Tenants<'_>,
            &mut k0::Tenants<'_>,
        ),
        (s_x, h_x, charges): (&[f64], &[f64], &[PointCharge]),
        fit: (Part<'_, f64>, Part<'_, f64>),
        (point, active): (&Point<'_>, (f64, &ActiveSpaceInto<'_>)),
        zeta: &[f64],
        columns: &[f64],
        into: &mut [f64],
    ) -> Status {
        let k = self.shape.k;
        share.moved(
            manager,
            (dims, bases),
            held,
            (&mut *explicit, &mut *connection, moved),
            (point.h, point.c),
            fit,
            (s_x, charges),
            into,
        )?;
        share.lxxl(
            manager,
            (dims, bases),
            held,
            (&mut *walk, &mut *sigma, sets),
            (&mut *explicit, &mut *connection, along),
            (s_x, h_x, charges),
            fit,
            point,
            active,
            (columns, 0..k),
            into,
        )?;
        let len = k.pow(3);
        let (orbital, rest) = self.h_blocks[..4 * len].split_at_mut(len);
        let (ci, rest) = rest.split_at_mut(len);
        let (orbital_ci, total) = rest.split_at_mut(len);
        turned.blocks(
            manager,
            (dims, bases),
            held,
            (walk, operator),
            (point.c, point.h),
            (sets, point.roots),
            ((s_x, h_x), fit.1),
            (zeta, columns),
            &mut Blocks {
                orbital,
                ci,
                orbital_ci,
                total: &mut *total,
            },
        )?;
        for (z, block) in total.chunks_exact(k * k).enumerate() {
            k2::split(z, block, into);
        }
        triple.lll(
            manager,
            (dims, bases.0),
            held,
            (point.c, point.h),
            sets,
            (point.roots, zeta),
            columns,
            into,
        )
    }

    /// (∂²T/∂λ∂λ)·x^A (the module's "The covector") into `out`, a covector
    /// a column of `columns` (the spans' k, side by side on the host in
    /// [`Share::lxl`]'s layout), at the orbitals `c` and the AO core
    /// Hamiltonian `h` on gpu0, the roots `roots` (on gpu0, root r at `r L`
    /// in the full layout over `sets`) and `zeta`, a value a pair r < s.
    /// `operator` is laid out for the roots. The manager is made at a least
    /// holding [`EriManager::transform_least`]'s at `(n_mo, n_mo)`, over
    /// every GPU with the GPU guards and the manager's in `held`; `basis`
    /// is the orbital set it was built for.
    ///
    /// # Errors
    /// The operator's, a gemm's, an enqueue's and a read's.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If an earlier read through the tenants failed,
    /// which took its host end with it.
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao) && eq!(self.shape.q, dims.n_aux)
            && eq!(c.len(), self.shape.n * self.shape.m)
            && eq!(h.len(), self.shape.n * self.shape.n),
        "the spans were laid out for this manager, C n_ao × n_mo and h n_ao × n_ao"
    )]
    #[debug_requires(
        eq!(roots.len(), self.shape.dim * self.shape.roots)
            && eq!(zeta.len(), self.shape.roots * (self.shape.roots - 1) / 2),
        "the roots are the spans', and ζ a value a pair of them"
    )]
    #[debug_requires(
        eq!(columns.len(), self.shape.k * self.shape.size) && eq!(out.len(), columns.len()),
        "the spans' k columns at every pair's rotation, and a covector each"
    )]
    #[debug_requires(
        fits_i32!(dims.n_ao.checked_mul(dims.n_ao))
            && fits_i32!(dims.n_ao.checked_mul(self.shape.m)),
        "n_ao² and n_ao n_mo are 32-bit extents"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's transform, the operator, the point, the CI's sets and roots, ζ, the columns and the covectors"
    )]
    #[track_caller]
    pub fn covector(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        operator: &mut third_derivative::Tenants<'_>,
        (c, h): (Part<'_, f64>, Part<'_, f64>),
        sets: (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
        (roots, zeta): (Part<'_, f64>, &[f64]),
        columns: &[f64],
        out: &mut [f64],
    ) -> Status {
        let nr = self.shape.roots;
        let Small {
            z,
            v,
            vt,
            weights,
            uniform,
        } = small(&mut self.h_small, nr);
        let eigen = Eigen {
            z,
            vectors: &mut *v,
            weights,
            uniform,
        };
        let sigma = eigenbasis(zeta, eigen);
        if sigma == 0.0 {
            out.fill(0.0);
            return Ok(());
        }
        for i in 0..nr {
            for j in 0..nr {
                vt[i + nr * j] = v[j + nr * i];
            }
        }
        let from = Operands {
            manager,
            dims,
            basis,
            c,
            h,
            sets,
        };
        self.turned(&from, held, roots, columns)?;
        self.averaged(&from, held, operator, sigma)?;
        self.pulled_back(out);
        Ok(())
    }

    /// The roots, `columns` and integrals turned into 𝒵's eigenbasis on
    /// gpu0: u_k = Σ_r V_rk c_r, the columns' images, ½ Cᵀ h C, ¼ 1 and
    /// B^x = 0.
    fn turned(
        &mut self,
        operands: &Operands<'_>,
        held: &mut Held<'_>,
        roots: Part<'_, f64>,
        columns: &[f64],
    ) -> Status {
        let Shape {
            n,
            m,
            q,
            dim,
            roots: nr,
            count,
            size,
            k,
            ..
        } = self.shape;
        let (lr, m2) = (dim * nr, m * m);
        let Tenants {
            u,
            columns: images,
            hc,
            h_mo,
            quarter,
            zero,
            h_io,
            h_roots,
            h_small,
            ..
        } = self;
        let Small { v, .. } = small(h_small, nr);
        let (c, h) = (operands.c, operands.h);
        let extents = Extents {
            count,
            dim,
            roots: nr,
        };
        // u_k = Σ_r V_rk c_r; the columns' images; ½ Cᵀ h C, ¼ 1 and B^x = 0.
        let gpu = held.gpu(GPU0);
        let io = home(h_io, "roots' read");
        let mut io = turn_read!(gpu.stream().download(io, &roots)?)?;
        h_roots[..lr].copy_from_slice(&io[..lr]);
        for j in 0..nr {
            let to = &mut io[j * dim..][..dim];
            to.fill(0.0);
            for r in 0..nr {
                let weight = v[r + nr * j];
                for (t, x) in to.iter_mut().zip(&h_roots[r * dim..][..dim]) {
                    *t += weight * x;
                }
            }
        }
        let mut io = turn_read!(gpu.stream().upload(&mut part_mut(&mut *u, 0, lr), io)?)?;
        let turned = &mut io[..k * size];
        turned.fill(0.0);
        for (to, from) in turned.chunks_mut(size).zip(columns.chunks(size)) {
            to[..count].copy_from_slice(&from[..count]);
            image(v, extents, from, to);
        }
        let mut io = turn_read!(
            gpu.stream()
                .upload(&mut part_mut(&mut *images, 0, k * size), io)?
        )?;
        io[..m2].fill(0.0);
        for i in 0..m {
            io[i + m * i] = 0.25;
        }
        *h_io = Some(turn_read!(
            gpu.stream()
                .upload(&mut part_mut(&mut *quarter, 0, m2), io)?
        )?);
        gpu.stream().zero(&mut part_mut(&mut *zero, 0, q * m2))?;
        fb_recipes::congruence(
            gpu,
            (m, n, n, m),
            (OP_T, &c),
            &h,
            (OP_N, &c),
            (0.5, 0.0),
            &mut part_mut(&mut *hc, 0, n * m),
            &mut part_mut(&mut *h_mo, 0, m2),
        )?;
        Ok(())
    }

    /// σ (𝒜\[w\] − 𝒜\[1/n\]) on each turned column, a covector a column
    /// into the host's images.
    fn averaged(
        &mut self,
        from: &Operands<'_>,
        held: &mut Held<'_>,
        operator: &mut third_derivative::Tenants<'_>,
        sigma: f64,
    ) -> Status {
        let Shape {
            m,
            q,
            dim,
            roots: nr,
            size,
            k,
            ..
        } = self.shape;
        let (lr, m2) = (dim * nr, m * m);
        let Tenants {
            u,
            columns: images,
            h_mo,
            quarter,
            zero,
            y,
            h_io,
            h_small,
            h_images,
            ..
        } = self;
        let Small {
            weights, uniform, ..
        } = small(h_small, nr);
        let Operands {
            manager,
            dims,
            basis,
            c,
            h,
            sets,
        } = *from;
        // σ (𝒜[w] − 𝒜[1/n]) x′, a column at a time.
        let image_covectors = &mut h_images[..k * size];
        image_covectors.fill(0.0);
        for (w, scale) in [(&*weights, sigma), (&*uniform, -sigma)] {
            for (a, to) in image_covectors.chunks_exact_mut(size).enumerate() {
                let mut op = ThirdDerivative::with_rotations(
                    manager,
                    (dims, basis),
                    held,
                    (c, h),
                    sets,
                    (part(&*u, 0, lr), w),
                    part(&*images, a * size, size),
                    operator,
                    Rotations::Every,
                )?;
                op.apply_integrals(
                    held,
                    1,
                    (
                        &part(&*h_mo, 0, m2),
                        &part(&*quarter, 0, m2),
                        &part(&*zero, 0, q * m2),
                    ),
                    &mut part_mut(&mut *y, 0, size),
                )?;
                let io = home(h_io, "covector's read");
                let io = turn_read!(held.gpu(GPU0).stream().download(io, &part(&*y, 0, size))?)?;
                for (t, x) in to.iter_mut().zip(&io[..size]) {
                    *t += scale * x;
                }
                *h_io = Some(io);
            }
        }
        Ok(())
    }

    /// The image's transpose of the host's covectors into `out`: the pairs
    /// as they are, D′ Vᵀ and V A′ Vᵀ.
    fn pulled_back(&mut self, out: &mut [f64]) {
        let Shape {
            dim,
            roots: nr,
            count,
            size,
            k,
            ..
        } = self.shape;
        let Small { vt, .. } = small(&mut self.h_small, nr);
        let image_covectors = &self.h_images[..k * size];
        let extents = Extents {
            count,
            dim,
            roots: nr,
        };
        // The image's transpose: the pairs as they are, D′ Vᵀ and V A′ Vᵀ.
        out.fill(0.0);
        for (to, from) in out
            .chunks_exact_mut(size)
            .zip(image_covectors.chunks_exact(size))
        {
            to[..count].copy_from_slice(&from[..count]);
            image(vt, extents, from, to);
        }
    }
}

/// What [`Tenants::covector`]'s stages read of its caller, as it names
/// them.
#[derive(Clone, Copy)]
struct Operands<'a> {
    manager: &'a EriManager,
    dims: &'a EriDims,
    basis: &'a BasisSet,
    c: Part<'a, f64>,
    h: Part<'a, f64>,
    /// The CI's two string sets, as the operator takes them.
    sets: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
}

/// The pinned small tenant's parts: 𝒵, V and Vᵀ, `n × n` each, then the
/// shifted and the uniform weights, n each.
struct Small<'a> {
    z: &'a mut [f64],
    v: &'a mut [f64],
    vt: &'a mut [f64],
    weights: &'a mut [f64],
    uniform: &'a mut [f64],
}

/// `h_small` cut into its parts at `nr` roots.
fn small(h_small: &mut [f64], nr: usize) -> Small<'_> {
    let r2 = nr * nr;
    let (z, rest) = h_small.split_at_mut(r2);
    let (v, rest) = rest.split_at_mut(r2);
    let (vt, rest) = rest.split_at_mut(r2);
    let (weights, uniform) = rest[..2 * nr].split_at_mut(nr);
    Small {
        z,
        v,
        vt,
        weights,
        uniform,
    }
}
