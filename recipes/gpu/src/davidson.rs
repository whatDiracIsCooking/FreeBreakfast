//! A block Davidson on gpu0: the lowest k eigenpairs of a symmetric operator known only as
//! the caller's function, its preconditioner a diagonal on the device.
//!
//! The stability check's eigensolver, over the orbital Hessian's product.
//!
//! From a start block of k vectors ([`Start`]: unit vectors with an
//! optional dense one, or the caller's own, orthonormalized in the solve),
//! the subspace V (orthonormal, `n × m`) and its products `AV`, an
//! iteration:
//!
//! 1. appends the new block, if the last iteration made one: uploads its
//!    transform Z and appends `T Z` to V and `(A T) Z` to AV; then forms
//!    `G = Vᵀ A V` (`m × m`) and diagonalizes it there, on gpu0, the
//!    eigenvalues ascending, and takes its lowest k pairs `(λ, y)`, the
//!    leading k values and columns;
//! 2. forms the Ritz vectors `X = V Y`, their products `AX = AV Y`, the
//!    residuals `r = AX − X diag(λ)` and their norms, the corrections
//!    `t = P r` (`P` the preconditioner's diagonal, a [`Preconditioner`]:
//!    the caller's fixed one, or the operator's diagonal shifted by each
//!    pair's Ritz value, `(d − θ_j)⁻¹`, Davidson's own form), projected off
//!    V twice, and their Gram matrix `S = Tᵀ T`; reads the norms, S and the
//!    k Ritz values (the shifted one's corrections after the read, from
//!    the θ it brings, and their norms and S in a turn of their own). A
//!    pair whose `‖r‖` is at or under the tolerance has converged; when
//!    all k have, or the lowest Ritz value is under the caller's bar, X is
//!    the caller's;
//! 3. orthonormalizes the unconverged corrections on the host from S
//!    (`S̃ = D^(-1/2) S D^(-1/2) = U σ Uᵀ`, `D = diag(S)`, the directions of
//!    σ above `KEEP` kept, so the new block is orthonormal to round-off
//!    over σ's smallest), dropping a correction the projection left under
//!    `KEEP` of its norm (it lies in V already), into Z. When every open
//!    pair's correction is dropped, the open residuals take their place,
//!    in a turn of their own: projected off V twice, their Gram matrix
//!    read and orthonormalized the same way. A correction's kept share is
//!    only bounded below by `rᵀ P r / (‖r‖ ‖P r‖)`, since `Vᵀ r = 0`: by
//!    `1 / cond(P)` for a definite P, by nothing for an indefinite one
//!    (a signed `1 / diag(H)` at negative curvature, and the shifted one
//!    while θ is above some of the diagonal), so the
//!    preconditioner alone can map r into V, where whether the share
//!    clears `KEEP` is rounding's choice. The residual itself is
//!    orthogonal to V but for G's asymmetry, the operator's products'
//!    disagreement, so for an operator symmetric to its rounding and a
//!    residual above the tolerance it extends V. Collapses V to X first
//!    when the subspace is full; and applies the operator to the kept
//!    vectors T, which the next iteration's Z combines.
//!
//! **The projected problem is diagonalized on the device**, by one of two
//! solvers the layout's subspace picks, never the iteration's `m`: at a
//! subspace of at most [`JACOBI_MAX_ORDER`] the recipes' one-warp cyclic
//! Jacobi (the crate's device [`jacobi`](crate::jacobi)), which reads G as
//! `½ (G + Gᵀ)`, leaves it and reports nothing; above it the vendor's
//! `syevd` ([`GpuResources::syevd`]) over a copy of G, its lower triangle,
//! whose work buffer and flag are tenants of the layout only there. The
//! flag comes down in the iteration's read, and a nonzero one ends the
//! solve. The large path trusts the vendor solver at the operator's own
//! scale: G is not rescaled (the retired C++ recipe scaled by a power of
//! two for rocSOLVER on matrices of tiny absolute scale,
//! `cpp-final:src/recipes/davidson/README.md`; the orbital Hessian is of
//! order one).
//!
//! **One turn an iteration**, two in one whose corrections all lie in V
//! (step 3) and in an unconverged one of a shifted preconditioner (step 2,
//! its corrections' turn reading their norms and S joined with the
//! preconditioner's upload), each ending in one host read after its last
//! enqueue (`turn_read!`, `docs/gpu_layer.md`, "The runtime"): the residuals'
//! and the corrections' squared norms, S, the k Ritz values and, on the
//! large path, the solver's flag, joined with Z's upload (the second
//! turn's, the projected residuals' Gram matrix alone). An
//! upload is ordered before the BLAS calls that read it by the stream,
//! and its `Pending` stays open across them, since a BLAS call takes
//! gpu0's resources shared; so no upload is a wait of its own. The
//! operator, which takes the guards mutably, runs between the turns,
//! never between an upload and its read: that is why it is applied to T,
//! before Z goes up, and not to `T Z`. The device 1.0 the start is cut
//! from goes up once a run. Every scalar a BLAS call takes is a host
//! value; λ reaches the residual as a device diagonal. The host keeps
//! what it decides by: convergence, the kept corrections and so the
//! operator's column count.
//!
//! **Its vectors are the caller's step scratch**, laid out by
//! [`Davidson::new`] in `mem_budget` and again in the body, and carved once a
//! run ([`Davidson::carve`]); the [`Eigensolver`] it gets solves as often
//! as the caller asks, in them. The Ritz vectors are the caller's buffer.
//! The operator, a function, may be any symmetric one: the orbital
//! Hessian's product, or an augmented Hessian over it.
//!
//! **The projected problem stays on gpu0** after a solve: G of its last
//! iteration. The hook for a search of a level shift inside the subspace,
//! `fb-scf`'s TRAH's, reads it, symmetrized, with V's head row, its first
//! entry of each vector, in a read of its own
//! ([`Eigensolver::read_projected`], then [`Eigensolver::projected`]); and
//! [`Eigensolver::combine`] forms `V y` for the caller's coefficients y,
//! host scalars, while V is still the last solve's. The host's own
//! pieces of the projected problem are public for such a caller too:
//! [`fb_core::dense::jacobi`], the cyclic Jacobi on the host (not the
//! device recipe of the crate's root), and [`fb_core::dense::ascending`],
//! the order of its eigenvalues.
//!
//! **The nonsymmetric solve** is the same iteration over an operator that
//! need not be symmetric, in a layout of its own
//! ([`Davidson::nonsymmetric`], then [`Eigensolver::solve_nonsymmetric`]):
//! the lowest k real eigenvalues by right vectors, EOM-CCSD's
//! (`docs/eom_ccsd.md`, "The solver"). Its projected problem is solved on
//! gpu0 by the crate's [`hessenberg_qr`](crate::hessenberg_qr), its order
//! capped by the kernel's; its residuals are `AX − V (G Y)`, so a complex
//! pair's are its own; and its collapse orthonormalizes the Ritz vectors,
//! which a nonsymmetric operator's are not. The submodule's doc has the
//! iteration.

#![forbid(unsafe_code)]

use contracts::requires;
use fb_core::dense::{ascending, jacobi};
use fb_core::error_handling::{Result, Status};
use fb_core::{fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, OP_T, Part, part, part_mut,
};

use crate::JACOBI_MAX_ORDER;
use crate::pcg::dots;

mod nonsymmetric;
mod shifted;
mod solve;
mod within;

pub use within::{Keep, Within};

/// The GPU the solver runs on: the privileged one.
const GPU0: usize = 0;

/// The kept share: an eigenvalue of the corrections' normalized Gram
/// matrix at or under it is dropped, and so is a correction whose norm
/// the projection off V cut under it. At 1e-3 the new block is
/// orthonormal to `ε / 1e-3`, about 2e-13, so the Rayleigh–Ritz step's
/// `VᵀV = 1` holds to round-off.
const KEEP: f64 = 1e-3;

/// The block a solve starts from ([`Eigensolver::solve`]).
pub enum Start<'s> {
    /// The unit vectors at the indices given, distinct, and with
    /// `Some(scale)` one more, `scale` times the preconditioner's diagonal
    /// with the unit vectors' entries zeroed (the caller's `scale` makes it
    /// unit norm): nonzero on every index, it overlaps every symmetry block
    /// of the operator, which unit vectors alone need not.
    Units(&'s [usize], Option<f64>),
    /// The unit vectors at the indices given, distinct, and one more,
    /// `scale` times the caller's `column` on gpu0, `n` long, with the unit
    /// vectors' entries zeroed: `Units`' dense start from a column of the
    /// caller's own, for a preconditioner with no diagonal on gpu0
    /// ([`Preconditioner::Shifted`]). `fb-ci`'s solver passes its fixed
    /// `(H̃_ii − σ)⁻¹`, the shifted one's at θ the lowest diagonal.
    Dense(&'s [usize], f64, Part<'s, f64>),
    /// The caller's vectors on gpu0, `n` each side by side: a warm start
    /// from a nearby operator's eigenvectors, or this one's. They are
    /// orthonormalized in the solve from their Gram matrix, read once, as
    /// a new block's corrections are: a direction whose share is at or
    /// under 1e-3, one nearly in the span of the others, is dropped, and
    /// the block is the directions kept, at least the pairs asked for.
    /// Applying the operator to the vectors is the solve's first product,
    /// so a start of its own converged eigenvectors returns after one
    /// iteration with no other.
    Vectors(Part<'s, f64>),
}

impl Start<'_> {
    /// The indices of the `k` lowest entries of `diagonal`, all of them
    /// when it is shorter, ascending in value, the earlier index first
    /// among equals: a [`Start::Units`] or [`Start::Dense`] block's unit
    /// vectors from the operator's diagonal.
    ///
    /// ```
    /// use fb_recipes::davidson::Start;
    /// let diagonal = [3.0, 1.0, 2.0, 1.0, 5.0, 0.5];
    /// assert_eq!(Start::lowest(&diagonal, 3), [5, 1, 3]);
    /// assert_eq!(Start::lowest(&diagonal, 9), [5, 1, 3, 2, 0, 4]);
    /// ```
    #[must_use]
    pub fn lowest(diagonal: &[f64], k: usize) -> Vec<usize> {
        let mut kept: Vec<usize> = Vec::new();
        for (i, &value) in diagonal.iter().enumerate() {
            let at = kept.partition_point(|&j| diagonal[j] <= value);
            if at < k {
                kept.insert(at, i);
                kept.truncate(k);
            }
        }
        kept
    }

    /// The block's width before a vector start drops any: at most the
    /// solve's k.
    fn width(&self, n: usize) -> usize {
        match self {
            Start::Units(units, dense) => units.len() + usize::from(dense.is_some()),
            Start::Dense(units, _, _) => units.len() + 1,
            Start::Vectors(block) => block.len() / n.max(1),
        }
    }

    /// Whether the start lies within an operator of order n: distinct unit
    /// indices under n, a dense column of at least n, or whole vectors of
    /// n.
    fn fits(&self, n: usize) -> bool {
        let distinct = |units: &[usize]| {
            units.iter().all(|&i| i < n)
                && units
                    .iter()
                    .enumerate()
                    .all(|(j, i)| !units[..j].contains(i))
        };
        match self {
            Start::Units(units, _) => distinct(units),
            Start::Dense(units, _, column) => distinct(units) && column.len() >= n,
            Start::Vectors(block) => n > 0 && !block.is_empty() && block.len() % n == 0,
        }
    }

    /// A start of unit vectors into V's first columns ([`Start::Units`],
    /// [`Start::Dense`]), through the device 1.0, its dense column, if it
    /// has one, `scale` times its column (the fixed preconditioner's
    /// diagonal for `Units`) with the units' entries zeroed; its width k.
    /// `None` for a start of vectors, which V does not take.
    fn units_into(
        &self,
        gpu: &GpuResources,
        n: usize,
        diagonal: Preconditioner<'_>,
        one: &impl DeviceSlice<f64>,
        v: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Option<usize>> {
        let (units, dense) = match (self, diagonal) {
            (Start::Units(units, Some(scale)), Preconditioner::Fixed(diagonal)) => {
                (*units, Some((*scale, diagonal)))
            }
            (Start::Units(units, _), _) => (*units, None),
            (Start::Dense(units, scale, column), _) => (*units, Some((*scale, *column))),
            (Start::Vectors(_), _) => return Ok(None),
        };
        let k = self.width(n);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "Davidson::new's contracts, or Davidson::nonsymmetric's"
        )]
        let ni = n as i32;
        gpu.stream().zero(&mut part_mut(v, 0, n * k))?;
        for (j, &i) in units.iter().enumerate() {
            gpu.stream()
                .copy_device(&mut part_mut(v, i + n * j, 1), &part(one, 0, 1))?;
        }
        if let Some((scale, column)) = dense {
            // The all-pairs start: the column off the unit vectors'
            // indices, scaled to unit norm by the caller.
            let d = part(&column, 0, n);
            let to = &mut part_mut(v, n * (k - 1), n);
            gpu.geam(OP_N, OP_N, ni, 1, scale, &d, ni, 0.0, &d, ni, to, ni)?;
            for &i in units {
                gpu.stream().zero(&mut part_mut(v, n * (k - 1) + i, 1))?;
            }
        }
        Ok(Some(k))
    }
}

/// The subspace of a solve of `roots` pairs at order `order` whose caller sets no bound of its own.
///
/// Eight vectors a root and at least 24, at most the order (`docs/measured/scf.md`, "The Davidson's
/// subspace").
///
/// ```
/// use fb_recipes::davidson::default_subspace;
/// assert_eq!(default_subspace(1, 95), 24);
/// assert_eq!(default_subspace(5, 95), 40);
/// assert_eq!(default_subspace(1, 10), 10);
/// ```
#[must_use]
pub fn default_subspace(roots: usize, order: usize) -> usize {
    roots.saturating_mul(8).max(24).min(order)
}

/// The corrections' preconditioner ([`Eigensolver::solve`]'s step 2). A
/// reference to a diagonal on gpu0 converts to the fixed one, so a
/// caller passes `&diagonal`.
#[derive(Clone, Copy)]
pub enum Preconditioner<'p> {
    /// The diagonal P on gpu0, `n` long: `t = P r`, the same at every
    /// iteration.
    Fixed(Part<'p, f64>),
    /// The operator's diagonal `d` on the host, `n` long, and a floor:
    /// pair j's correction is `(d − θ_j)⁻¹ r_j` at its Ritz value θ_j of
    /// the iteration (Davidson's own form), each denominator held off zero
    /// at the floor with its sign kept. Formed on the host once θ is read,
    /// so an unconverged iteration takes a second turn (the module doc's
    /// "One turn an iteration"); the layout needs [`Davidson::shifted`]'s
    /// tenants.
    Shifted(&'p [f64], f64),
}

impl Preconditioner<'_> {
    /// The diagonal's length.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Preconditioner::Fixed(p) => p.len(),
            Preconditioner::Shifted(d, _) => d.len(),
        }
    }

    /// Whether the diagonal is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<'p, T: DeviceSlice<f64>> From<&'p T> for Preconditioner<'p> {
    fn from(diagonal: &'p T) -> Self {
        Preconditioner::Fixed(part(diagonal, 0, diagonal.len()))
    }
}

/// The solve's tenants of the caller's scratch, for k pairs of an
/// operator of order n in a subspace of at most `subspace` vectors: the
/// one layout `mem_budget` declares and the body carves.
pub struct Davidson {
    n: usize,
    k: usize,
    subspace: usize,
    v: Span<f64>,
    av: Span<f64>,
    ax: Span<f64>,
    w: Span<f64>,
    t: Span<f64>,
    projection: Span<f64>,
    g: Span<f64>,
    y: Span<f64>,
    scalars: Span<f64>,
    z: Span<f64>,
    one: Span<f64>,
    /// `syevd`'s work buffer, its flag and the flag's host end: above
    /// [`JACOBI_MAX_ORDER`] only.
    vendor: Option<(Span<f64>, Span<i32>, Span<i32>)>,
    /// [`hessenberg_qr`](crate::hessenberg_qr)'s workspace, its flag and
    /// the flag's host end: [`Davidson::nonsymmetric`]'s only.
    hessenberg: Option<(Span<f64>, Span<i32>, Span<i32>)>,
    /// The shifted preconditioner, `n × k`, and its host end:
    /// [`Davidson::shifted`]'s.
    shift: Option<(Span<f64>, Span<f64>)>,
    h_scalars: Span<f64>,
    h_z: Span<f64>,
    h_one: Span<f64>,
}

/// The solve's tenants carved from a lease for one body
/// ([`Davidson::carve`]): it solves as often as asked in them.
pub struct Eigensolver<'a> {
    n: usize,
    k: usize,
    subspace: usize,
    v: DeviceScratch<'a, f64>,
    av: DeviceScratch<'a, f64>,
    ax: DeviceScratch<'a, f64>,
    w: DeviceScratch<'a, f64>,
    t: DeviceScratch<'a, f64>,
    projection: DeviceScratch<'a, f64>,
    /// G, `m × m` packed, and after it V's head row
    /// ([`Eigensolver::read_projected`]).
    g: DeviceScratch<'a, f64>,
    /// G's eigenvectors, `m × m` packed, column j that of the j-th lowest.
    y: DeviceScratch<'a, f64>,
    scalars: DeviceScratch<'a, f64>,
    z: DeviceScratch<'a, f64>,
    one: DeviceScratch<'a, f64>,
    /// `syevd`'s work buffer and flag: the large path's, and what says a
    /// solve takes it.
    vendor: Option<(DeviceScratch<'a, f64>, DeviceScratch<'a, i32>)>,
    /// [`hessenberg_qr`](crate::hessenberg_qr)'s workspace and flag: the
    /// nonsymmetric layout's, and what says it is one.
    hessenberg: Option<(DeviceScratch<'a, f64>, DeviceScratch<'a, i32>)>,
    /// The shifted preconditioner, `n × k`: [`Davidson::shifted`]'s.
    shift: Option<DeviceScratch<'a, f64>>,
    /// Its host end, home between turns.
    h_shift: Option<PinnedScratch<'a, f64>>,
    /// The host ends, home between turns; `None` once a read has failed,
    /// which ends the solver.
    h: Option<PinnedScratch<'a, f64>>,
    h_z: Option<PinnedScratch<'a, f64>>,
    /// The flag's host end, the large path's or the nonsymmetric one's.
    h_info: Option<PinnedScratch<'a, i32>>,
    /// The 1.0's host end, until the run's first solve uploads it.
    h_one: Option<PinnedScratch<'a, f64>>,
    /// The last solve's projected problem as last read: G, `m × m` and
    /// symmetrized, then V's head row, `m` long
    /// ([`Eigensolver::projected`]).
    projected: Vec<f64>,
    /// The subspace's vectors at the last solve's last iteration.
    m: usize,
}

impl Davidson {
    /// The solve's tenants, after what `device` and `pinned` already hold:
    /// on gpu0 V and AV, `n × subspace` each, X's products, the residuals
    /// and the corrections, `n × k` each, the projection's coefficients,
    /// `subspace × k`, G with V's head row after it, G's eigenvectors,
    /// `subspace²`, the scalars (the norms, S and G's eigenvalues), Z and
    /// a device 1.0; pinned, the scalars' host end, which holds the
    /// iteration's read or G and the head row, Z's and the 1.0's; on the
    /// host, the projected problem's copy. A subspace above
    /// [`JACOBI_MAX_ORDER`] adds `syevd`'s work buffer,
    /// `lwork(subspace)` doubles (gpu0's size query, or a dry budget's),
    /// its flag and the flag's pinned end; `lwork` is asked for nothing at
    /// or under it.
    ///
    /// # Errors
    /// `lwork`'s failure.
    #[requires(fits_i32!(n.checked_mul(subspace)), "the subspace's vectors fit a 32-bit index")]
    #[requires(
        le!(1, k) && le!(k, subspace) && le!(subspace, n),
        "a pair, a subspace that holds k, an operator that holds the subspace"
    )]
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        n: usize,
        k: usize,
        subspace: usize,
        lwork: impl FnOnce(usize) -> Result<usize>,
    ) -> Result<Self> {
        let s = subspace;
        // The read: the norms, S and the k Ritz values.
        let read = 2 * k + k * k + k;
        let (v, av) = (device.span(n * s), device.span(n * s));
        let (ax, w, t) = (device.span(n * k), device.span(n * k), device.span(n * k));
        let projection = device.span(s * k);
        let (g, y) = (device.span(s * s + s), device.span(s * s));
        let scalars = device.span(2 * k + k * k + s);
        let (z, one) = (device.span(k * k), device.span(1));
        let vendor = match s > JACOBI_MAX_ORDER {
            true => Some((device.span(lwork(s)?), device.span(1), pinned.span(1))),
            false => None,
        };
        Ok(Self {
            n,
            k,
            subspace,
            v,
            av,
            ax,
            w,
            t,
            projection,
            g,
            y,
            scalars,
            z,
            one,
            vendor,
            hessenberg: None,
            shift: None,
            h_scalars: pinned.span(read.max(s * s + s)),
            h_z: pinned.span(k * k),
            h_one: pinned.span(1),
        })
    }

    /// The layout with the tenants a [`Preconditioner::Shifted`] solve
    /// needs, after what `device` and `pinned` already hold: the
    /// preconditioner on gpu0, `n × k`, a column a pair, and its pinned
    /// host end, where it is formed each iteration.
    #[must_use]
    pub fn shifted(mut self, device: &mut Layout, pinned: &mut Layout) -> Self {
        let nk = self.n * self.k;
        self.shift = Some((device.span(nk), pinned.span(nk)));
        self
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Eigensolver<'a> {
        let dev = |span| scratch.device(GPU0, span);
        let (vendor, h_info) = match self.vendor {
            Some((work, info, h_info)) => (
                Some((dev(work), scratch.device(GPU0, info))),
                Some(scratch.pinned(GPU0, h_info)),
            ),
            None => (None, None),
        };
        let (hessenberg, h_info) = match self.hessenberg {
            Some((work, info, h_flag)) => (
                Some((dev(work), scratch.device(GPU0, info))),
                Some(scratch.pinned(GPU0, h_flag)),
            ),
            None => (None, h_info),
        };
        let (shift, h_shift) = match self.shift {
            Some((p, h_p)) => (Some(dev(p)), Some(scratch.pinned(GPU0, h_p))),
            None => (None, None),
        };
        Eigensolver {
            n: self.n,
            k: self.k,
            subspace: self.subspace,
            v: dev(self.v),
            av: dev(self.av),
            ax: dev(self.ax),
            w: dev(self.w),
            t: dev(self.t),
            projection: dev(self.projection),
            g: dev(self.g),
            y: dev(self.y),
            scalars: dev(self.scalars),
            z: dev(self.z),
            one: dev(self.one),
            vendor,
            hessenberg,
            shift,
            h_shift,
            h: Some(scratch.pinned(GPU0, self.h_scalars)),
            h_z: Some(scratch.pinned(GPU0, self.h_z)),
            h_info,
            h_one: Some(scratch.pinned(GPU0, self.h_one)),
            projected: {
                let projected = vec![0.0; self.subspace * (self.subspace + 1)];
                projected
            },
            m: 0,
        }
    }
}

/// A solve's problem as its stages read it: what stops it, its
/// preconditioner and the name its errors carry.
#[derive(Clone, Copy)]
struct Problem<'s> {
    step: &'s str,
    diagonal: Preconditioner<'s>,
    start: &'s Start<'s>,
    tolerance: f64,
    max_iterations: usize,
    /// The bar on the lowest Ritz value, `f64::NEG_INFINITY` for none.
    below: f64,
    /// The pairs reported, at most the block.
    want: usize,
    /// What puts new directions back in the caller's subspace
    /// ([`Eigensolver::solve_within`]).
    keep: Option<&'s Keep<'s>>,
}

/// The host ends a solve holds while it runs, each handed to a read and
/// taken back from it; home in the [`Eigensolver`] between solves.
struct Ends<'a> {
    scalars: PinnedScratch<'a, f64>,
    z: PinnedScratch<'a, f64>,
    /// The flag's, where the layout has one.
    info: Option<PinnedScratch<'a, i32>>,
}

/// What a solve's stages pass along on the host: the block's counts, the
/// scalars' layout and the last read's copies.
struct Turn {
    /// The block's width, and the subspace's vectors.
    k: usize,
    m: usize,
    /// The candidates gathered in T, and the new block's width.
    c: usize,
    b: usize,
    /// The nonsymmetric collapse's directions, its transform waiting
    /// after Z's k² for the next upload; 0 when none waits.
    collapsed: usize,
    iterations: usize,
    /// The reported pairs above the tolerance at the last read.
    open: usize,
    /// The scalars' layout: the corrections' squared norms, S, the Ritz
    /// values (the nonsymmetric solve's real parts, then their imaginary
    /// ones) and the nonsymmetric solve's `YᵀY`; the residuals' squared
    /// norms lead.
    at_t: usize,
    at_s: usize,
    at_l: usize,
    at_y: usize,
    /// S, and the space [`new_block`] diagonalizes it in.
    gram: Vec<f64>,
    basis: Vec<f64>,
    /// The Ritz values and, of the nonsymmetric solve, their imaginary
    /// parts.
    lambda: Vec<f64>,
    eta: Vec<f64>,
    /// The residuals' and the corrections' squared norms, and the
    /// residuals' norms.
    r2: Vec<f64>,
    t2: Vec<f64>,
    norms: Vec<f64>,
    /// The nonsymmetric solve's `YᵀY` and its collapse's transform.
    ritz: Vec<f64>,
    transform: Vec<f64>,
    /// The new block's candidates and directions, and whether they are
    /// the residuals in the corrections' place.
    candidates: Vec<usize>,
    kept: usize,
    residual: bool,
}

/// The vectors a new block is cut from, by their Gram matrix:
/// [`new_block`]'s inputs.
struct Directions<'s> {
    /// The Gram matrix after the projection off V, `k × k`.
    gram: &'s [f64],
    /// Each vector's squared norm before the projection.
    before: &'s [f64],
    /// Each pair's residual norm.
    residuals: &'s [f64],
    k: usize,
}

/// The candidates and the new block's width `b`, its transform over
/// them into `z`, `c × b` column-major, `c` the candidates: the
/// corrections of the pairs whose residual is above
/// `tolerance` and whose projection off V kept more than [`KEEP`] of its
/// norm (`gram`'s diagonal, `S`, against `before`, its squared norm before),
/// ascending, normalized, then orthonormalized through the eigenvectors
/// of their normalized Gram matrix above [`KEEP`], into `basis`'s space.
fn new_block(
    directions: &Directions<'_>,
    tolerance: f64,
    basis: &mut [f64],
    z: &mut [f64],
) -> (Vec<usize>, usize) {
    let Directions {
        gram,
        before: t2,
        residuals,
        k,
    } = *directions;
    let mut candidates = Vec::new();
    for j in 0..k {
        let open = residuals[j] > tolerance || residuals[j].is_nan();
        let s = gram[j + k * j];
        if open && s > KEEP * KEEP * t2[j] && s > 0.0 {
            candidates.push(j);
        }
    }
    let c = candidates.len();
    if c == 0 {
        return (candidates, 0);
    }
    let mut normalized = vec![0.0; c * c];
    for (q, &jq) in candidates.iter().enumerate() {
        for (p, &jp) in candidates.iter().enumerate() {
            let scale = (gram[jp + k * jp] * gram[jq + k * jq]).sqrt();
            normalized[p + c * q] = 0.5 * (gram[jp + k * jq] + gram[jq + k * jp]) / scale;
        }
    }
    jacobi(&mut normalized, &mut basis[..c * c], c);
    let mut b = 0;
    for l in ascending(&normalized, c).into_iter().rev() {
        let sigma = normalized[l + c * l];
        if sigma <= KEEP {
            continue;
        }
        for (p, &jp) in candidates.iter().enumerate() {
            z[p + c * b] = basis[p + c * l] / (gram[jp + k * jp] * sigma).sqrt();
        }
        b += 1;
    }
    (candidates, b)
}

impl Eigensolver<'_> {
    /// The corrections `w = P r` (`n × k`, P applied) projected off V (`n × m`)
    /// twice, their squared norms before the projection into the scalars at
    /// `at_t` and their Gram matrix after it at `at_s`: step 2's tail, for
    /// either preconditioner.
    fn corrections(&mut self, gpu: &GpuResources, turn: &Turn) -> Status {
        let (n, m, k) = (self.n, turn.m, turn.k);
        let v_m = &part(&self.v, 0, n * m);
        let w = &mut self.w;
        let (projection, scalars) = (&mut self.projection, &mut self.scalars);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "Davidson::new's contracts, or Davidson::nonsymmetric's: k and m are within the subspace"
        )]
        let (ni, mi, ki) = (n as i32, m as i32, k as i32);
        let nk = n * k;
        dots(gpu, n, k, (&*w, &*w), &mut part_mut(scalars, turn.at_t, k))?;
        for _ in 0..2 {
            gpu.gemm(
                OP_T,
                OP_N,
                mi,
                ki,
                ni,
                1.0,
                v_m,
                ni,
                &part(&*w, 0, nk),
                ni,
                0.0,
                &mut part_mut(projection, 0, m * k),
                mi,
            )?;
            gpu.gemm(
                OP_N,
                OP_N,
                ni,
                ki,
                mi,
                -1.0,
                v_m,
                ni,
                &part(&*projection, 0, m * k),
                mi,
                1.0,
                &mut part_mut(w, 0, nk),
                ni,
            )?;
        }
        gpu.gemm(
            OP_T,
            OP_N,
            ki,
            ki,
            ni,
            1.0,
            &part(&*w, 0, nk),
            ni,
            &part(&*w, 0, nk),
            ni,
            0.0,
            &mut part_mut(scalars, turn.at_s, k * k),
            ki,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tie takes the earlier index, also where it straddles the k-th
    /// place, and the indices are ascending in value; k past the length
    /// takes every index, and k of 0 none.
    #[test]
    fn the_lowest_entries_break_ties_by_index() {
        let diagonal = [2.0, 1.0, 2.0, 1.0, 2.0, 0.5, 1.0];
        assert_eq!(Start::lowest(&diagonal, 3), [5, 1, 3]);
        assert_eq!(Start::lowest(&diagonal, 5), [5, 1, 3, 6, 0]);
        assert_eq!(Start::lowest(&diagonal, 9), [5, 1, 3, 6, 0, 2, 4]);
        assert_eq!(Start::lowest(&diagonal, 0), [] as [usize; 0]);
        assert_eq!(Start::lowest(&[], 2), [] as [usize; 0]);
    }

    /// The new block keeps the unconverged pairs' corrections, normalized
    /// and orthonormal in their Gram metric, and drops a converged pair's,
    /// one the projection emptied, and the dependent one of a near pair.
    /// With every pair converged the new block is empty: no candidate,
    /// width 0, the transform untouched.
    #[test]
    fn a_converged_block_adds_nothing() {
        let (gram, t2) = ([1.0, 0.0, 0.0, 1.0], [1.0, 1.0]);
        let (mut basis, mut z) = ([0.0; 4], [7.0; 4]);
        let directions = Directions {
            gram: &gram,
            before: &t2,
            residuals: &[1e-9, 0.0],
            k: 2,
        };
        let (candidates, b) = new_block(&directions, 1e-6, &mut basis, &mut z);
        assert_eq!(candidates, [] as [usize; 0]);
        assert_eq!(b, 0);
        assert_eq!(z, [7.0; 4]);
    }

    #[test]
    fn the_new_block_is_orthonormal_and_drops_what_it_should() {
        let k = 4;
        // Corrections 0 and 1 independent, 2 nearly 1, 3 converged.
        let gram = [
            4.0,
            0.2,
            0.2,
            0.0, //
            0.2,
            1.0,
            1.0,
            0.0, //
            0.2,
            1.0,
            1.0 + 1e-12,
            0.0, //
            0.0,
            0.0,
            0.0,
            1.0,
        ];
        let t2 = [4.0, 1.0, 1.0, 1.0];
        let residuals = [1.0, 1.0, 1.0, 1e-9];
        let (mut basis, mut z) = ([0.0; 16], [0.0; 16]);
        let directions = Directions {
            gram: &gram,
            before: &t2,
            residuals: &residuals,
            k,
        };
        let (candidates, b) = new_block(&directions, 1e-6, &mut basis, &mut z);
        assert_eq!(
            candidates,
            [0, 1, 2],
            "the converged pair is not a candidate"
        );
        assert_eq!(b, 2, "the near-dependent pair gives one direction");
        let c = candidates.len();
        for p in 0..b {
            for q in 0..b {
                let zsz: f64 = (0..c)
                    .flat_map(|i| (0..c).map(move |j| (i, j)))
                    .map(|(i, j)| {
                        let (ci, cj) = (candidates[i], candidates[j]);
                        z[i + c * p] * gram[ci + k * cj] * z[j + c * q]
                    })
                    .sum();
                let want = f64::from(u8::from(p == q));
                assert!((zsz - want).abs() < 1e-9, "({p}, {q}): {zsz}");
            }
        }
    }
}
