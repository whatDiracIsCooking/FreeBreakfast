//! Computes ζ's parameter third share ∇³_λ T, the group k = 0 of T's third
//! path derivative (`docs/nevpt2_cubic.md`, "A QD state": ζ's term T is its
//! full third path derivative).
//!
//! It is contracted with three of a caller's columns in
//! [`Tenants::lxl`](super::Tenants::lxl)'s layout, every pair's rotation a
//! parameter, on gpu0.
//!
//! **𝒵's eigenbasis**, [`xx_r`](super::xx_r)'s: with 𝒵 = V λ Vᵀ and the
//! roots u = C V, T = ½ Σ_k λ_k ⟨u_k|H|u_k⟩, the same generator over u
//! at a column's image (its pairs, D V and Vᵀ A V's slots), and with
//! `xx_r::eigenbasis`' shifted weights w and σ
//!
//! ```text
//! ∇³_λ T = σ (𝒯[w] − 𝒯[1/n])
//! ```
//!
//! two of [`k0::Tenants::triple`]'s sums at u, both averages, the core
//! cancelled. Neither's roots are eigenvectors of H, which
//! [`ThirdDerivative::new`](crate::third_derivative::ThirdDerivative::new)'s
//! doc asks of them: the share's third-difference check is what holds that
//! its sum uses no eigenvalue property of H. At 𝒵 = 0 the share runs
//! nothing.
//!
//! **Its scratch is the caller's step scratch**, laid out by
//! [`Spans::new`] in `mem_budget` and carved once a body
//! ([`Spans::carve`]): [`k0::Spans`] at every pair's rotation; on gpu0 u
//! and the columns over it; pinned the copies' host end, the roots, the
//! columns, 𝒵 and V, the two averages and one average's `n³`.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager};

use super::GPU0;
use super::xx_r::{Eigen, Extents, eigenbasis, image};
use crate::cubic::k0;
use crate::home;
use crate::orbital_pairs::Pairs;
use crate::third_derivative::Rotations;

/// What a layout is for: a CI vector's length, the roots, the packed
/// pairs, a column's doubles and the columns.
#[derive(Clone, Copy)]
struct Shape {
    dim: usize,
    roots: usize,
    count: usize,
    size: usize,
    n: usize,
}

/// The share's tenants of the caller's step scratch on gpu0 (the module's
/// "Its scratch").
pub struct Spans {
    shape: Shape,
    group: k0::Spans,
    roots: Span<f64>,
    columns: Span<f64>,
    h_io: Span<f64>,
    h_roots: Span<f64>,
    h_columns: Span<f64>,
    h_small: Span<f64>,
    h_tensor: Span<f64>,
}

/// [`Spans`]' tenants carved for one body ([`Spans::carve`]).
pub struct Tenants<'a> {
    shape: Shape,
    group: k0::Tenants<'a>,
    roots: DeviceScratch<'a, f64>,
    columns: DeviceScratch<'a, f64>,
    h_io: Option<PinnedScratch<'a, f64>>,
    h_roots: PinnedScratch<'a, f64>,
    h_columns: PinnedScratch<'a, f64>,
    h_small: PinnedScratch<'a, f64>,
    h_tensor: PinnedScratch<'a, f64>,
}

impl Spans {
    /// The layout for `n` columns of `n_roots` roots over the strings
    /// `alpha` and `beta` at `(n_mo, n_core, n_act)` orbitals of the
    /// manager of `dims`, the next tenants of `device` and `pinned`.
    ///
    /// # Errors
    /// [`k0::Spans::new`]'s and [`Pairs::new`]'s.
    #[debug_requires(le!(2, n_roots) && le!(1, n), "two roots and a column")]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        dims: &EriDims,
        (alpha, beta): (&StringSet, &StringSet),
        (n_mo, n_core, n_act): (usize, usize, usize),
        n_roots: usize,
        n: usize,
    ) -> Result<Self> {
        let slots = n_roots * (n_roots - 1) / 2;
        let group = k0::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            (alpha, beta),
            (n_mo, n_core, n_act),
            (n_roots, slots),
            n,
        )?;
        let count = Pairs::new(n_mo, n_core, n_act)?.count();
        let dim = alpha.count() * beta.count();
        let (lr, r2) = (dim * n_roots, n_roots * n_roots);
        let size = count + lr + slots;
        Ok(Self {
            shape: Shape {
                dim,
                roots: n_roots,
                count,
                size,
                n,
            },
            group,
            roots: device.span(lr),
            columns: device.span(n * size),
            h_io: pinned.span(lr.max(n * size)),
            h_roots: pinned.span(lr),
            h_columns: pinned.span(n * size),
            h_small: pinned.span(2 * r2 + 2 * n_roots),
            h_tensor: pinned.span(n.pow(3)),
        })
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        let pin = |span| scratch.pinned(GPU0, span);
        Tenants {
            shape: self.shape,
            group: self.group.carve(scratch),
            roots: scratch.device(GPU0, self.roots),
            columns: scratch.device(GPU0, self.columns),
            h_io: Some(pin(self.h_io)),
            h_roots: pin(self.h_roots),
            h_columns: pin(self.h_columns),
            h_small: pin(self.h_small),
            h_tensor: pin(self.h_tensor),
        }
    }
}

impl Tenants<'_> {
    /// ∇³_λ T(λ^x, λ^y, λ^z) (the module's) added into `into`, `n³` at
    /// `(x n + y) n + z`, at the orbitals `c` and the core Hamiltonian `h`
    /// on gpu0, the roots `roots` (on gpu0, root r at `r L` in the full
    /// layout over `alpha` and `beta`) and `zeta` (a value a pair r < s, the
    /// share's layout); `lambda` the n columns on the host, side by side.
    /// The manager is made at a least holding
    /// [`EriManager::transform_least`]'s at `(n_mo, n_mo)`, over every GPU
    /// with the GPU guards and the manager's in `held`; `basis` is the
    /// orbital set it was built for.
    ///
    /// # Errors
    /// [`k0::Tenants::triple`]'s, an enqueue's and a read's.
    ///
    /// # Panics
    /// As [`k0::Tenants::triple`]'s. If an earlier read through the
    /// tenants failed, which took its host end with it.
    #[debug_requires(
        eq!(roots.len(), self.shape.dim * self.shape.roots)
            && eq!(zeta.len(), self.shape.roots * (self.shape.roots - 1) / 2),
        "the roots are the spans', and ζ a value a pair of them"
    )]
    #[debug_requires(
        eq!(lambda.len(), self.shape.n * self.shape.size) && eq!(into.len(), self.shape.n.pow(3)),
        "n columns at every pair's rotation, and into n³"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's transform, the point, the CI's sets and roots, ζ, the columns and the tensor"
    )]
    #[track_caller]
    pub fn lll(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h): (Part<'_, f64>, Part<'_, f64>),
        sets: (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
        (roots, zeta): (Part<'_, f64>, &[f64]),
        lambda: &[f64],
        into: &mut [f64],
    ) -> Status {
        let Shape {
            dim,
            roots: nr,
            count,
            size,
            n,
        } = self.shape;
        let (lr, r2) = (dim * nr, nr * nr);
        let Tenants {
            group,
            roots: u,
            columns,
            h_io,
            h_roots,
            h_columns,
            h_small,
            h_tensor,
            ..
        } = self;
        let (z, rest) = h_small.split_at_mut(r2);
        let (v, rest) = rest.split_at_mut(r2);
        let (weights, uniform) = rest[..2 * nr].split_at_mut(nr);
        let eigen = Eigen {
            z,
            vectors: &mut *v,
            weights: &mut *weights,
            uniform: &mut *uniform,
        };
        let sigma = eigenbasis(zeta, eigen);
        if sigma == 0.0 {
            return Ok(());
        }
        // u_k = Σ_r V_rk c_r, then each column in the image.
        {
            let gpu = held.gpu(GPU0);
            let io = home(h_io, "roots' read");
            let mut io = turn_read!(gpu.stream().download(io, &roots)?)?;
            h_roots[..lr].copy_from_slice(&io[..lr]);
            let c = &h_roots[..lr];
            for k in 0..nr {
                let to = &mut io[k * dim..][..dim];
                to.fill(0.0);
                for r in 0..nr {
                    let weight = v[r + nr * k];
                    for (t, x) in to.iter_mut().zip(&c[r * dim..][..dim]) {
                        *t += weight * x;
                    }
                }
            }
            *h_io = Some(turn_read!(
                gpu.stream().upload(&mut part_mut(&mut *u, 0, lr), io)?
            )?);
        }
        let extents = Extents {
            count,
            dim,
            roots: nr,
        };
        let turned = &mut h_columns[..n * size];
        turned.fill(0.0);
        for (to, from) in turned.chunks_mut(size).zip(lambda.chunks(size)) {
            to[..count].copy_from_slice(&from[..count]);
            image(v, extents, from, to);
        }
        {
            let gpu = held.gpu(GPU0);
            let mut io = home(h_io, "columns' upload");
            io[..n * size].copy_from_slice(&h_columns[..n * size]);
            *h_io = Some(turn_read!(
                gpu.stream()
                    .upload(&mut part_mut(&mut *columns, 0, n * size), io)?
            )?);
        }
        // σ (𝒯[w] − 𝒯[1/n]).
        for (w, sign) in [(&*weights, sigma), (&*uniform, -sigma)] {
            let tensor = &mut h_tensor[..n.pow(3)];
            tensor.fill(0.0);
            group.triple(
                manager,
                (dims, basis),
                held,
                (c, h),
                sets,
                (part(&*u, 0, lr), w, Rotations::Every),
                part(&*columns, 0, n * size),
                0..n,
                tensor,
            )?;
            for (to, from) in into.iter_mut().zip(tensor.iter()) {
                *to += sign * from;
            }
        }
        Ok(())
    }
}
