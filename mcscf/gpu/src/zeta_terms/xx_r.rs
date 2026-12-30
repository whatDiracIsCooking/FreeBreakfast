//! Computes ζ's group k = 1 of T's third path derivative, on gpu0
//! (`docs/nevpt2_cubic.md`, "A QD state": ζ's term T is its full third path
//! derivative).
//!
//! It is x^Aᵀ ∂_C(∂²T/∂λ∂λ) x^B, [`xx`](super::xx)'s three blocks at the
//! derivative integrals Ĩ^C of every coordinate C, the connection folded in.
//!
//! **In 𝒵's eigenbasis.** With 𝒵 = V Λ Vᵀ the roots c′ = C V are
//! orthonormal and T = ½ Σ_k λ_k ⟨c′_k|H|c′_k⟩, an average over c′ at the
//! weights ½ λ_k. The root set's generator is the same in either basis at
//!
//! ```text
//! κ′ = κ      D′ = D V      A′ = Vᵀ A V,  Θ′_sr = A′_sr for r < s
//! ```
//!
//! so a column's image pairs with an image's covector as the column with
//! its own, and the blocks are [`k1::Tenants::products`]' at c′, the
//! operator at [`Rotations::Every`]. The operator takes an average, so the
//! weights are a shift, `w = 1/n + (λ − λ̄)/(2σ)`, `σ = (n/2) max |λ|`,
//! each non-negative and summing to one, and
//!
//! ```text
//! P_T = σ (P[w] − P[1/n])
//! ```
//!
//! the core energy, which multiplies Σ w = 1 in both, cancelled; λ̄ is the
//! trace's round-off. At 𝒵 = 0 the blocks are zero and nothing is launched.
//!
//! **The blocks.** Each of [`xx`](super::xx)'s blocks reads its own parts of a column
//! alone, the orbital block κ, the CI block D and Θ, the orbital–CI block
//! one of each, so each column is split into its orbital part and its CI
//! part and the products run over the 2k halves on both sides: the
//! orbital block is (κ_u, κ_v), the CI block (CI_u, CI_v) and the
//! orbital–CI block (κ_u, CI_v) + (CI_u, κ_v).
//!
//! **Its scratch is the caller's step scratch**, laid out by [`Spans::new`]
//! in `mem_budget` and carved once a body ([`Spans::carve`]): on gpu0 V
//! and c′, and [`k1::Spans`] at `Every`; pinned the eigensolve's two `n²`
//! (V's upload's end), the weights, the 2k halves in the image and the
//! two weights' products (`3 n_atom (2k)²` each). Its manager calls are
//! [`k1::Tenants::products`]', whose least a plan holding the share
//! declares.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::strings::DeviceStringSet;
use fb_core::dense::jacobi;
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::strict_index;
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager};

use super::GPU0;
use super::xx::Blocks;
use crate::cubic::k1;
use crate::orbital_pairs::Pairs;
use crate::third_derivative::{self, Rotations};
use crate::{OP_N, as_i32, derivative, home};

/// What a layout is for: the packed pairs, a CI vector's length in the
/// full layout, the roots, the columns and the atoms.
#[derive(Clone, Copy)]
struct Shape {
    count: usize,
    dim: usize,
    roots: usize,
    k: usize,
    n_atom: usize,
}

impl Shape {
    /// A column's doubles at `Every`.
    fn size(self) -> usize {
        self.count + self.dim * self.roots + self.roots * (self.roots - 1) / 2
    }
}

/// The share's tenants of the caller's step scratch on gpu0 (the module's
/// "Its scratch").
pub struct Spans {
    shape: Shape,
    products: k1::Spans,
    v: Span<f64>,
    turned: Span<f64>,
    h_v: Span<f64>,
    h_z: Span<f64>,
    h_weights: Span<f64>,
    h_halves: Span<f64>,
    h_products: Span<f64>,
}

/// [`Spans`]' tenants carved for one body ([`Spans::carve`]).
pub struct Tenants<'a> {
    shape: Shape,
    products: k1::Tenants<'a>,
    v: DeviceScratch<'a, f64>,
    turned: DeviceScratch<'a, f64>,
    h_v: Option<PinnedScratch<'a, f64>>,
    h_z: PinnedScratch<'a, f64>,
    h_weights: PinnedScratch<'a, f64>,
    h_halves: PinnedScratch<'a, f64>,
    h_products: PinnedScratch<'a, f64>,
}

impl Spans {
    /// The layout at `(n_mo, n_core, n_act)` orbitals of the manager of
    /// `dims`, for `weights.len()` roots of `dim` determinants each in the
    /// full layout (the state average's weights, of which only the count is
    /// read: the shares' own are ζ's), `k` columns, `n_atom` atoms and the
    /// products' runs of `own` atoms, the next tenants of `device` and
    /// `pinned`.
    ///
    /// # Errors
    /// [`Pairs::new`]'s, for spaces past `n_mo` or pairs past a 32-bit
    /// index.
    #[debug_requires(
        le!(2, weights.len()) && le!(1, k) && le!(1, own) && le!(own, n_atom),
        "two roots, a column and a run's atom within the molecule's"
    )]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        dims: &EriDims,
        (n_mo, n_core, n_act): (usize, usize, usize),
        (dim, weights): (usize, &[f64]),
        k: usize,
        (own, n_atom): (usize, usize),
    ) -> Result<Self> {
        let n_roots = weights.len();
        let count = Pairs::new(n_mo, n_core, n_act)?.count();
        let shape = Shape {
            count,
            dim,
            roots: n_roots,
            k,
            n_atom,
        };
        let products = k1::Spans::with_rotations(
            (&mut *device, &mut *pinned),
            dims,
            (n_mo, n_core, n_act),
            (dim, weights),
            own,
            Rotations::Every,
        )?;
        let (r2, halves) = (n_roots * n_roots, 2 * k);
        Ok(Self {
            shape,
            products,
            v: device.span(r2),
            turned: device.span(dim * n_roots),
            h_v: pinned.span(r2),
            h_z: pinned.span(r2),
            h_weights: pinned.span(2 * n_roots),
            h_halves: pinned.span(halves * shape.size()),
            h_products: pinned.span(2 * 3 * n_atom * halves * halves),
        })
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        Tenants {
            shape: self.shape,
            products: self.products.carve(scratch),
            v: scratch.device(GPU0, self.v),
            turned: scratch.device(GPU0, self.turned),
            h_v: Some(scratch.pinned(GPU0, self.h_v)),
            h_z: scratch.pinned(GPU0, self.h_z),
            h_weights: scratch.pinned(GPU0, self.h_weights),
            h_halves: scratch.pinned(GPU0, self.h_halves),
            h_products: scratch.pinned(GPU0, self.h_products),
        }
    }
}

impl Tenants<'_> {
    /// The three blocks and their sum at every coordinate's Ĩ^z into
    /// `into`, each `3 n_atom k²` at `z k² + u + k v`, hartree/bohr, over
    /// the spans' k `columns` on the host, side by side in the operator's
    /// layout at `Every` (the energy's convention, as [`xx::Tenants::blocks`](super::xx::Tenants::blocks)
    /// takes them), at `zeta`, a value a pair r < s (the parent module's
    /// "ζ's layout"). `(c, h)` are the orbitals and the AO core Hamiltonian
    /// on gpu0, `roots` the orthonormal roots on gpu0 over `sets`; `walk`
    /// and `operator` are [`k1::Tenants::products`]' tenants, laid out for
    /// the spans' roots and runs, and `(ao, m1)` its every coordinate's AO
    /// S^z and h^z on the host and the metric's derivative on gpu0. The
    /// manager is made at a least holding [`EriManager::transform_least`]
    /// and [`EriManager::transform_derivative_least`] at `(n_mo, n_mo)`;
    /// its passes are over every GPU with the GPU guards and the manager's
    /// in `held`.
    ///
    /// # Errors
    /// [`k1::Tenants::products`]' (`Unsupported` for a basis past the
    /// derivative kernels), an enqueue's and a read's.
    ///
    /// # Panics
    /// As [`k1::Tenants::products`]'. If an earlier read through the
    /// tenants failed, which took its host end with it.
    #[debug_requires(
        eq!(self.shape.n_atom, bases.0.natoms() as usize)
            && eq!(roots.len(), self.shape.dim * self.shape.roots),
        "the spans were laid out for this molecule and these roots"
    )]
    #[debug_requires(
        eq!(zeta.len(), self.shape.roots * (self.shape.roots - 1) / 2)
            && eq!(columns.len(), self.shape.k * self.shape.size()),
        "ζ is a value a pair and the columns the spans' k"
    )]
    #[debug_requires(
        eq!(into.orbital.len(), 3 * self.shape.n_atom * self.shape.k * self.shape.k)
            && eq!(into.ci.len(), into.orbital.len())
            && eq!(into.orbital_ci.len(), into.orbital.len())
            && eq!(into.total.len(), into.orbital.len()),
        "each block and the sum are 3 n_atom k²"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's passes, k1's tenants, the point, the roots, the integrals, ζ and the columns, and where the blocks go"
    )]
    #[track_caller]
    pub fn blocks(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (walk, operator): (
            &mut derivative::Tenants<'_>,
            &mut third_derivative::Tenants<'_>,
        ),
        (c, h): (Part<'_, f64>, Part<'_, f64>),
        (sets, roots): ((&DeviceStringSet<'_>, &DeviceStringSet<'_>), Part<'_, f64>),
        (ao, m1): ((&[f64], &[f64]), Part<'_, f64>),
        (zeta, columns): (&[f64], &[f64]),
        into: &mut Blocks<'_>,
    ) -> Status {
        let shape = self.shape;
        let Shape {
            dim,
            roots: nr,
            k,
            n_atom,
            ..
        } = shape;
        let size = shape.size();
        let mut vectors = home(&mut self.h_v, "V's upload");
        let (weights, uniform) = self.h_weights[..2 * nr].split_at_mut(nr);
        let eigen = Eigen {
            z: &mut self.h_z[..],
            vectors: &mut vectors[..],
            weights,
            uniform,
        };
        let sigma = eigenbasis(zeta, eigen);
        if sigma == 0.0 {
            for block in [
                &mut *into.orbital,
                &mut *into.ci,
                &mut *into.orbital_ci,
                &mut *into.total,
            ] {
                block.fill(0.0);
            }
            self.h_v = Some(vectors);
            return Ok(());
        }
        self.column_halves(&vectors[..nr * nr], columns);
        self.turned_roots(held, vectors, &roots)?;
        let Tenants {
            products,
            turned,
            h_weights,
            h_halves,
            h_products,
            ..
        } = self;
        let (weights, uniform) = h_weights[..2 * nr].split_at(nr);
        let both = 2 * k;
        let len = 3 * n_atom * both * both;
        let (at_w, at_u) = h_products[..2 * len].split_at_mut(len);
        for (weights, out) in [(weights, at_w), (uniform, at_u)] {
            products.products(
                manager,
                (dims, bases),
                held,
                (&mut *walk, &mut *operator),
                (c, h),
                (sets, part(&*turned, 0, dim * nr), weights),
                (ao, m1),
                (&h_halves[..both * size], &h_halves[..both * size], None),
                out,
            )?;
        }
        combined(sigma, shape, &h_products[..2 * len], into);
        Ok(())
    }
}

impl<'a> Tenants<'a> {
    /// Each of `columns`' orbital half, then its CI half in the image under
    /// `vs`, into the host's halves.
    fn column_halves(&mut self, vs: &[f64], columns: &[f64]) {
        let shape = self.shape;
        let Shape {
            count,
            dim,
            roots,
            k,
            ..
        } = shape;
        let size = shape.size();
        let extents = Extents { count, dim, roots };
        // Each column's orbital half, then its CI half, in the image.
        let halves = &mut self.h_halves[..2 * k * size];
        halves.fill(0.0);
        let (orbital_halves, ci_halves) = halves.split_at_mut(k * size);
        for (u, column) in columns.chunks_exact(size).enumerate() {
            orbital_halves[u * size..][..count].copy_from_slice(&column[..count]);
            image(vs, extents, column, &mut ci_halves[u * size..][..size]);
        }
    }

    /// c′ = C V on gpu0 from `roots` and the host's `vectors`, whose end
    /// goes home.
    fn turned_roots(
        &mut self,
        held: &mut Held<'_>,
        vectors: PinnedScratch<'a, f64>,
        roots: &Part<'_, f64>,
    ) -> Status {
        let Shape { dim, roots: nr, .. } = self.shape;
        let Tenants {
            v: v_device,
            turned,
            h_v,
            ..
        } = self;
        // c′ = C V on gpu0. The extents are within a 32-bit index: the
        // sigma's and the operator's own contracts hold dim.
        let gpu = held.gpu(GPU0);
        let io = turn_read!(
            gpu.stream()
                .upload(&mut part_mut(&mut *v_device, 0, nr * nr), vectors)?
        )?;
        *h_v = Some(io);
        let (di, ri) = (as_i32(dim)?, as_i32(nr)?);
        gpu.gemm(
            OP_N,
            OP_N,
            di,
            ri,
            ri,
            1.0,
            roots,
            di,
            &part(&*v_device, 0, nr * nr),
            ri,
            0.0,
            &mut part_mut(&mut *turned, 0, dim * nr),
            di,
        )
    }
}

/// The three blocks and their sum into `into` from the two products side
/// by side in `products`, σ times the shifted weights' less the uniform's.
fn combined(sigma: f64, shape: Shape, products: &[f64], into: &mut Blocks<'_>) {
    let Shape { k, n_atom, .. } = shape;
    let both = 2 * k;
    let len = 3 * n_atom * both * both;
    let (at_w, at_u) = products.split_at(len);
    let p = |z: usize, i: usize, j: usize| {
        let at = (z * both + i) * both + j;
        sigma * (at_w[at] - at_u[at])
    };
    for z in 0..3 * n_atom {
        for v in 0..k {
            for u in 0..k {
                let at = z * k * k + u + k * v;
                into.orbital[at] = p(z, u, v);
                into.ci[at] = p(z, k + u, k + v);
                into.orbital_ci[at] = p(z, u, k + v) + p(z, k + u, v);
                into.total[at] = into.orbital[at] + into.ci[at] + into.orbital_ci[at];
            }
        }
    }
}

/// Where [`eigenbasis`] works: 𝒵 and its eigenvectors V, `n × n` each, and
/// the shifted and the uniform weights, n each.
pub(super) struct Eigen<'a> {
    pub z: &'a mut [f64],
    pub vectors: &'a mut [f64],
    pub weights: &'a mut [f64],
    pub uniform: &'a mut [f64],
}

/// A column's extents at `Every`: the packed pairs, a CI vector's length
/// and the roots.
#[derive(Clone, Copy)]
pub(super) struct Extents {
    pub count: usize,
    pub dim: usize,
    pub roots: usize,
}

/// 𝒵 from `zeta` (a value a pair r < s) into `into.z`, `n × n` with `(p,
/// q)` at `p + n q`, then its eigenbasis by [`jacobi`] in place, its
/// eigenvalues λ on the diagonal and V's column j their vectors in
/// `into.vectors`; then, at a nonzero σ, the shifted weights `1/n + (λ −
/// λ̄)/(2σ)` and the uniform `1/n` (the module's "In 𝒵's eigenbasis"). σ,
/// 0 at 𝒵 = 0, when the weights are not written.
pub(super) fn eigenbasis(zeta: &[f64], into: Eigen<'_>) -> f64 {
    let Eigen {
        z: h_z,
        vectors,
        weights,
        uniform,
    } = into;
    let nr = weights.len();
    // 𝒵, (p, q) at p + n q, then its eigenbasis.
    h_z[..nr * nr].fill(0.0);
    let pairs = (0..nr).flat_map(|r| (r + 1..nr).map(move |s| (r, s)));
    for ((r, s), value) in pairs.zip(zeta) {
        h_z[r + nr * s] = *value;
        h_z[s + nr * r] = *value;
    }
    jacobi(&mut h_z[..nr * nr], &mut vectors[..nr * nr], nr);
    #[expect(clippy::cast_precision_loss, reason = "a few roots")]
    let n = nr as f64;
    let lambda = |j: usize| h_z[j + nr * j];
    let mean = (0..nr).map(lambda).sum::<f64>() / n;
    let sigma = 0.5 * n * (0..nr).fold(0.0_f64, |l, j| l.max(lambda(j).abs()));
    if sigma == 0.0 {
        return sigma;
    }
    for (j, w) in weights.iter_mut().enumerate() {
        *w = (1.0 / n + 0.5 * (lambda(j) - mean) / sigma).max(0.0);
    }
    uniform.fill(1.0 / n);
    sigma
}

/// A column's CI part in 𝒵's eigenbasis `vs` (V, `n × n`) into `ci`, a
/// column long and zero in its CI part: D V into its CI rows, then
/// Vᵀ A V's slots into its Θ (the module's "In 𝒵's eigenbasis"), at
/// `extents`.
pub(super) fn image(vs: &[f64], extents: Extents, column: &[f64], ci: &mut [f64]) {
    let Extents {
        count,
        dim,
        roots: nr,
    } = extents;
    let theta = nr * (nr - 1) / 2;
    let (d, a) = (
        &column[count..count + dim * nr],
        &column[count + dim * nr..],
    );
    for j in 0..nr {
        for (r, row) in d.chunks_exact(dim).enumerate() {
            let weight = vs[r + nr * j];
            for (to, x) in ci[count + j * dim..][..dim].iter_mut().zip(row) {
                *to += weight * x;
            }
        }
    }
    // A, (s, r) at s + n r: Θ_sr for r < s, −Θ_sr at (r, s).
    let whole = |s: usize, r: usize| -> f64 {
        let (low, high) = (s.min(r), s.max(r));
        if low == high {
            return 0.0;
        }
        let at = strict_index(nr, low, high);
        if s > r { a[at] } else { -a[at] }
    };
    let pairs = (0..nr).flat_map(|r| (r + 1..nr).map(move |s| (r, s)));
    for (slot, (r, s)) in ci[count + dim * nr..][..theta].iter_mut().zip(pairs) {
        *slot = (0..nr)
            .flat_map(|p| (0..nr).map(move |q| (p, q)))
            .map(|(p, q)| vs[p + nr * s] * whole(p, q) * vs[q + nr * r])
            .sum();
    }
}
