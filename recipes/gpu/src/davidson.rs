//! A block Davidson on gpu0: the lowest k eigenpairs of a symmetric
//! operator known only as the caller's function, its preconditioner a
//! diagonal on the device. The stability check's eigensolver, over the
//! orbital Hessian's product.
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
//! [`jacobi`], the cyclic Jacobi on the host (not the device recipe of
//! the crate's root), and [`ascending`], the order of its eigenvalues.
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

use contracts::{debug_requires, requires};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part, part_mut, split_at_mut,
    wwr_blas_operation, wwr_blas_side_mode,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;

use crate::JACOBI_MAX_ORDER;

mod nonsymmetric;

/// The GPU the solver runs on: the privileged one.
const GPU0: usize = 0;

/// BLAS's untransposed operand.
const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
/// BLAS's transposed operand.
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
/// `dgmm`'s diagonal on the left: `diag(x) A`.
const LEFT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT;
/// `dgmm`'s diagonal on the right: `A diag(x)`.
const RIGHT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_RIGHT;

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
        // In range: `new` refused an n × subspace past i32.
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
    #[debug_requires(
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
    ) -> Result<Davidson> {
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
        Ok(Davidson {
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
    pub fn shifted(mut self, device: &mut Layout, pinned: &mut Layout) -> Davidson {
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
                #[allow(
                    clippy::disallowed_macros,
                    reason = "the projected problem's host copy, subspace² + subspace doubles"
                )]
                let projected = vec![0.0; self.subspace * (self.subspace + 1)];
                projected
            },
            m: 0,
        }
    }
}

impl Eigensolver<'_> {
    /// The lowest `values.len()` eigenpairs of the operator: the
    /// eigenvalues ascending into `values`, each pair's residual norm
    /// `‖A x − λ x‖` into `residuals`, the eigenvectors (orthonormal) into
    /// `vectors`, `n` each side by side; and the iterations run. It starts
    /// from the block [`Start`] names. The block, at
    /// most the layout's k and at least the pairs reported, is carried
    /// whole (its Ritz vectors in `vectors`, each expanded while above the
    /// tolerance), and only the reported pairs must converge. It stops
    /// when every reported residual is at
    /// or below `tolerance`, or when the lowest Ritz value is below `below`
    /// (`f64::NEG_INFINITY` never): by Cauchy interlacing a Ritz value
    /// bounds the lowest eigenvalue from above, so the operator has an
    /// eigenvalue below `below` too. A converged eigenvalue is within
    /// `‖r‖² / gap` of the operator's, `gap` its distance to the rest of
    /// the spectrum.
    ///
    /// `op(held, input, output)` is `output = A input`, both `n × m` on
    /// gpu0 side by side, `m` at most k; `diagonal` the [`Preconditioner`],
    /// `n` long: a reference to a fixed diagonal on gpu0, or the shifted
    /// one. Everything is on gpu0's stream; the operator orders
    /// whatever else it runs before its output's last write there.
    ///
    /// # Errors
    /// `MaxIterationsExceeded`, naming `step`, when a pair is still above
    /// the tolerance after `max_iterations` iterations; `Numerical`, naming
    /// `step`, when every correction of an unconverged pair, and then
    /// every residual, lies in the subspace already (it has stagnated: the
    /// operator's products disagree with each other past the tolerance),
    /// when a start of vectors spans
    /// fewer directions than the pairs asked for, or when the large path's
    /// `syevd` of the projected problem reports a nonzero flag; or the
    /// operator's, an enqueue's or a read's failure.
    ///
    /// # Panics
    /// If an earlier solve's read failed, which took a host end with it.
    #[debug_requires(
        le!(1, values.len())
            && le!(values.len(), start.width(self.n))
            && le!(start.width(self.n), self.k)
            && eq!(values.len(), residuals.len())
            && le!(self.n * start.width(self.n), vectors.len())
            && le!(self.n, diagonal.into().len()),
        "a pair and at most the block, a block of at most k, a residual a pair, vectors and \
         diagonal hold them"
    )]
    #[debug_requires(start.fits(self.n), "the start lies within the operator")]
    #[debug_requires(
        matches!(diagonal.into(), Preconditioner::Fixed(_))
            || (self.shift.is_some() && !matches!(start, Start::Units(_, Some(_)))),
        "a shifted preconditioner has the layout's shifted tenants, and a dense start only from the \
         caller's column"
    )]
    #[debug_requires(self.hessenberg.is_none(), "the layout is Davidson::new's")]
    #[allow(
        clippy::too_many_arguments,
        reason = "the problem, its start, its stop, its results and its operator"
    )]
    #[allow(clippy::too_many_lines, reason = "the iteration, turn for turn")]
    pub fn solve<'p>(
        &mut self,
        held: &mut Held<'_>,
        step: &str,
        diagonal: impl Into<Preconditioner<'p>> + Copy,
        start: Start<'_>,
        (tolerance, max_iterations, below): (f64, usize, f64),
        (values, residuals): (&mut [f64], &mut [f64]),
        vectors: &mut impl DeviceSliceMut<f64>,
        mut op: impl FnMut(&mut Held<'_>, &Part<'_, f64>, &mut PartMut<'_, f64>) -> Status,
    ) -> Result<usize> {
        let Eigensolver {
            n,
            k: layout_k,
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
            hessenberg: _,
            shift,
            h_shift: home_shift,
            h: home,
            h_z: home_z,
            h_info: home_info,
            h_one: home_one,
            projected: _,
            m: kept_m,
        } = self;
        let (n, s, want, lk) = (*n, *subspace, values.len(), *layout_k);
        let diagonal = diagonal.into();
        // The scalars' layout: the residuals' and corrections' squared
        // norms, `lk` each, S, `lk × lk`, and G's eigenvalues, ascending,
        // whose first k the read takes with them.
        let (at_t, at_s, at_l) = (lk, 2 * lk, 2 * lk + lk * lk);
        let mut h = home
            .take()
            .expect("the scalars' host end is home: no earlier read failed");
        let mut h_z = home_z
            .take()
            .expect("Z's host end is home: no earlier read failed");
        let mut h_info = vendor.as_ref().map(|_| {
            home_info
                .take()
                .expect("the flag's host end is home: no earlier read failed")
        });
        // In range: `new` refused an n × subspace past i32, and k, m and the
        // new block are at most the subspace.
        let ni = n as i32;
        #[allow(
            clippy::disallowed_macros,
            reason = "the corrections' Gram matrix and its transform, at most k² doubles each"
        )]
        let (mut gram, mut basis) = (vec![0.0; lk * lk], vec![0.0; lk * lk]);

        // The 1.0 goes up at the run's first solve from a tenant nothing
        // rewrites, so its `Pending` is dropped (the bytes stay carved to
        // the step-end sync) and the device 1.0 serves every later solve.
        let gpu = &*held.gpu(GPU0);
        if let Some(mut h_one) = home_one.take() {
            h_one[0] = 1.0;
            drop(gpu.stream().upload(one, h_one)?);
        }
        // The start's block, k wide: V and AV filled, m of it; or, for a
        // start of vectors, none yet and its kept columns waiting as a new
        // block, Z in h_z over the first c columns of T, whose products
        // are AX's first c.
        let (k, mut m, mut c, mut b) = match start {
            Start::Units(..) | Start::Dense(..) => {
                // V = the unit vectors and the dense column; their
                // products.
                let k = start
                    .units_into(gpu, n, diagonal, &*one, v)?
                    .expect("a start of unit vectors");
                let nk = n * k;
                op(held, &part(&*v, 0, nk), &mut part_mut(av, 0, nk))?;
                (k, k, 0, 0)
            }
            Start::Vectors(block) => {
                // The vectors into T and their Gram matrix read, in the
                // read's S; on the host, orthonormalized as a new block's
                // corrections are, a nearly dependent one dropped; the
                // kept ones' products, so the loop's first step appends
                // them to the empty V.
                let k0 = block.len() / n;
                let (ki0, nk0) = (k0 as i32, n * k0);
                gpu.stream()
                    .copy_device(&mut part_mut(t, 0, nk0), &part(&block, 0, nk0))?;
                let tk = part(&*t, 0, nk0);
                gpu.gemm(
                    OP_T,
                    OP_N,
                    ki0,
                    ki0,
                    ni,
                    1.0,
                    &tk,
                    ni,
                    &tk,
                    ni,
                    0.0,
                    &mut part_mut(scalars, at_s, k0 * k0),
                    ki0,
                )?;
                let read = gpu
                    .stream()
                    .download(h, &part(&*scalars, 0, at_s + k0 * k0))?;
                h = turn_read!(read)?;
                gram[..k0 * k0].copy_from_slice(&h[at_s..at_s + k0 * k0]);
                let diagonal: Vec<f64> = (0..k0).map(|j| gram[j + k0 * j]).collect();
                #[allow(
                    clippy::disallowed_macros,
                    reason = "the start's open residuals, k doubles"
                )]
                let open = vec![f64::INFINITY; k0];
                let (candidates, kept) = new_block(
                    (&gram[..k0 * k0], &diagonal, &open),
                    (tolerance, k0),
                    &mut basis,
                    &mut h_z[..k0 * k0],
                );
                if kept < want {
                    *home = Some(h);
                    *home_z = Some(h_z);
                    *home_info = h_info;
                    return Err(Error::numerical(format!(
                        "{step}: the Davidson's {k0} starting vectors span {kept} directions, \
                         fewer than the {want} pairs asked for"
                    )));
                }
                for (p, &j) in candidates.iter().enumerate() {
                    if p != j {
                        // p < j: the column moves down into one already
                        // moved or dropped.
                        let (mut head, tail) = split_at_mut(t, n * j);
                        gpu.stream()
                            .copy_device(&mut part_mut(&mut head, n * p, n), &part(&tail, 0, n))?;
                    }
                }
                let c = candidates.len();
                op(held, &part(&*t, 0, n * c), &mut part_mut(ax, 0, n * c))?;
                (kept, 0, c, kept)
            }
        };
        let (ki, nk) = (k as i32, n * k);
        #[allow(
            clippy::disallowed_macros,
            reason = "per pair, its λ, ‖r‖² and ‖t‖²: 3 k doubles"
        )]
        let (mut lambda, mut r2, mut t2, mut norms) =
            (vec![0.0; k], vec![0.0; k], vec![0.0; k], vec![0.0; k]);

        let mut iterations = 0;
        loop {
            // 1. Z up and the new block appended, V's next columns T Z and
            // AV's (A T) Z; G = Vᵀ AV, diagonalized on gpu0, its
            // eigenvalues ascending.
            let gpu = &*held.gpu(GPU0);
            let staged = gpu.stream().upload(&mut part_mut(z, 0, c * b), h_z)?;
            if b > 0 {
                let (bi, ci, nb) = (b as i32, c as i32, n * b);
                let z_dev = part(&*z, 0, c * b);
                for (from, to) in [(&*t, &mut *v), (&*ax, &mut *av)] {
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        ni,
                        bi,
                        ci,
                        1.0,
                        &part(from, 0, n * c),
                        ni,
                        &z_dev,
                        ci,
                        0.0,
                        &mut part_mut(to, n * m, nb),
                        ni,
                    )?;
                }
                m += b;
            }
            let (mi, mm) = (m as i32, m * m);
            gpu.gemm(
                OP_T,
                OP_N,
                mi,
                mi,
                ni,
                1.0,
                &part(&*v, 0, n * m),
                ni,
                &part(&*av, 0, n * m),
                ni,
                0.0,
                &mut part_mut(g, 0, mm),
                mi,
            )?;
            *kept_m = m;
            let all = &mut part_mut(scalars, at_l, m);
            let eigenvectors = &mut part_mut(y, 0, mm);
            match vendor.as_mut() {
                Some((work, info)) => {
                    // syevd works in place: over a copy, so G stays.
                    gpu.stream().copy_device(eigenvectors, &part(&*g, 0, mm))?;
                    gpu.syevd(m, eigenvectors, all, work, info)?;
                }
                None => crate::jacobi(gpu, mi, &part(&*g, 0, mm), mi, all, eigenvectors, mi)?,
            }
            iterations += 1;

            // 2. The lowest k pairs, the leading ones: X, AX, the
            // residuals, the corrections projected off V, and their norms
            // and Gram matrix, read with the Ritz values, the large path's
            // flag and Z's upload.
            let y_dev = part(&*y, 0, m * k);
            let (v_m, av_m) = (part(&*v, 0, n * m), part(&*av, 0, n * m));
            let x = &mut part_mut(vectors, 0, nk);
            gpu.gemm(
                OP_N, OP_N, ni, ki, mi, 1.0, &v_m, ni, &y_dev, mi, 0.0, x, ni,
            )?;
            gpu.gemm(
                OP_N,
                OP_N,
                ni,
                ki,
                mi,
                1.0,
                &av_m,
                ni,
                &y_dev,
                mi,
                0.0,
                &mut part_mut(ax, 0, nk),
                ni,
            )?;
            gpu.dgmm(
                RIGHT,
                ni,
                ki,
                &*x,
                ni,
                &part(&*scalars, at_l, k),
                &mut part_mut(w, 0, nk),
                ni,
            )?;
            gpu.geam(
                OP_N,
                OP_N,
                ni,
                ki,
                1.0,
                &part(&*ax, 0, nk),
                ni,
                -1.0,
                &part(&*w, 0, nk),
                ni,
                &mut part_mut(t, 0, nk),
                ni,
            )?;
            dots(gpu, n, k, &*t, &mut part_mut(scalars, 0, k))?;
            // A shifted preconditioner waits for θ: its corrections are
            // formed after the read, in a turn of their own.
            if let Preconditioner::Fixed(diagonal) = diagonal {
                gpu.dgmm(
                    LEFT,
                    ni,
                    ki,
                    &part(&*t, 0, nk),
                    ni,
                    &diagonal,
                    &mut part_mut(w, 0, nk),
                    ni,
                )?;
                corrections(gpu, (n, m, k), &v_m, w, projection, scalars, (at_t, at_s))?;
            }
            let read = gpu
                .stream()
                .download(h, &part(&*scalars, 0, at_l + k))?
                .join(staged)?;
            let flag = match (vendor.as_ref(), h_info) {
                (Some((_, info)), Some(host)) => {
                    let flag = gpu.stream().download(host, &part(info, 0, 1))?;
                    let host;
                    ((h, h_z), host) = turn_read!(read.join(flag)?)?;
                    let flag = host[0];
                    h_info = Some(host);
                    flag
                }
                _ => {
                    (h, h_z) = turn_read!(read)?;
                    h_info = None;
                    0
                }
            };
            if flag != 0 {
                *home = Some(h);
                *home_z = Some(h_z);
                *home_info = h_info;
                return Err(Error::numerical(format!(
                    "{step}: the Davidson's syevd of its projected problem, of order {m}, at \
                     iteration {iterations}: info = {flag}"
                )));
            }
            for j in 0..k {
                (r2[j], t2[j], lambda[j]) = (h[j], h[at_t + j], h[at_l + j]);
                norms[j] = r2[j].max(0.0).sqrt();
            }
            residuals.copy_from_slice(&norms[..want]);
            values.copy_from_slice(&lambda[..want]);
            for q in 0..k {
                gram[k * q..k * (q + 1)].copy_from_slice(&h[at_s + k * q..at_s + k * (q + 1)]);
            }
            // A NaN residual is not at or below the tolerance: its pair
            // stays unconverged, and stagnates.
            let open: usize = residuals
                .iter()
                .filter(|&&r| r > tolerance || r.is_nan())
                .count();
            if open == 0 || lambda[0] < below {
                *home = Some(h);
                *home_z = Some(h_z);
                *home_info = h_info;
                return Ok(iterations);
            }
            if iterations == max_iterations {
                let largest = residuals.iter().fold(0.0_f64, |l, &r| l.max(r));
                *home = Some(h);
                *home_z = Some(h_z);
                *home_info = h_info;
                return Err(Error::max_iterations_exceeded(format!(
                    "{step}: {open} of {want} eigenpairs above the tolerance {tolerance:.1e} after \
                     {max_iterations} iterations, the largest |r| {largest:.3e}"
                )));
            }

            // 2'. The shifted preconditioner's corrections, at this
            // iteration's θ: `(d − θ_j)⁻¹` formed on the host, uploaded and
            // applied a column a pair, and the corrections' norms and Gram
            // matrix read with the upload.
            if let Preconditioner::Shifted(d, floor) = diagonal {
                let gpu = &*held.gpu(GPU0);
                let p = shift
                    .as_mut()
                    .expect("a shifted solve has the layout's shifted tenants");
                let mut h_p = home_shift
                    .take()
                    .expect("the shift's host end is home: no earlier read failed");
                for j in 0..k {
                    for (to, &di) in h_p[n * j..n * (j + 1)].iter_mut().zip(&d[..n]) {
                        let e = di - lambda[j];
                        *to = 1.0 / e.abs().max(floor).copysign(e);
                    }
                }
                let up = gpu.stream().upload(&mut part_mut(p, 0, nk), h_p)?;
                for j in 0..k {
                    gpu.dgmm(
                        LEFT,
                        ni,
                        1,
                        &part(&*t, n * j, n),
                        ni,
                        &part(&*p, n * j, n),
                        &mut part_mut(w, n * j, n),
                        ni,
                    )?;
                }
                let v_m = part(&*v, 0, n * m);
                corrections(gpu, (n, m, k), &v_m, w, projection, scalars, (at_t, at_s))?;
                let read = gpu
                    .stream()
                    .download(h, &part(&*scalars, 0, at_l))?
                    .join(up)?;
                let h_p;
                (h, h_p) = turn_read!(read)?;
                *home_shift = Some(h_p);
                t2.copy_from_slice(&h[at_t..at_t + k]);
                for q in 0..k {
                    gram[k * q..k * (q + 1)].copy_from_slice(&h[at_s + k * q..at_s + k * (q + 1)]);
                }
            }

            // 3. The new block: the unconverged corrections orthonormalized
            // on the host into Z, kept in h_z for the next iteration's
            // upload; the candidates' corrections gathered into T's first
            // c columns and the operator applied to them, so AX's first c
            // hold A T and V's next columns' products are (A T) Z, with no
            // operator between Z's upload and its read.
            let (mut candidates, mut kept) = new_block(
                (&gram, &t2, &norms),
                (tolerance, k),
                &mut basis,
                &mut h_z[..k * k],
            );
            let gpu = &*held.gpu(GPU0);
            // Every open pair's correction lies in V: the residuals in its
            // place, projected off V and their Gram matrix read in a turn
            // of its own (the module doc's step 3).
            let residual = kept == 0;
            if residual {
                let v_m = part(&*v, 0, n * m);
                for _ in 0..2 {
                    gpu.gemm(
                        OP_T,
                        OP_N,
                        mi,
                        ki,
                        ni,
                        1.0,
                        &v_m,
                        ni,
                        &part(&*t, 0, nk),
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
                        &v_m,
                        ni,
                        &part(&*projection, 0, m * k),
                        mi,
                        1.0,
                        &mut part_mut(t, 0, nk),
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
                    &part(&*t, 0, nk),
                    ni,
                    &part(&*t, 0, nk),
                    ni,
                    0.0,
                    &mut part_mut(scalars, at_s, k * k),
                    ki,
                )?;
                let read = gpu
                    .stream()
                    .download(h, &part(&*scalars, 0, at_s + k * k))?;
                h = turn_read!(read)?;
                for q in 0..k {
                    gram[k * q..k * (q + 1)].copy_from_slice(&h[at_s + k * q..at_s + k * (q + 1)]);
                }
                (candidates, kept) = new_block(
                    (&gram, &r2, &norms),
                    (tolerance, k),
                    &mut basis,
                    &mut h_z[..k * k],
                );
            }
            if m + kept > s {
                // The subspace is full: collapse it to X and AX.
                gpu.stream()
                    .copy_device(&mut part_mut(v, 0, nk), &part(&*vectors, 0, nk))?;
                gpu.stream()
                    .copy_device(&mut part_mut(av, 0, nk), &part(&*ax, 0, nk))?;
                m = k;
            }
            (c, b) = (candidates.len(), kept.min(s - m));
            if b == 0 {
                *home = Some(h);
                *home_z = Some(h_z);
                *home_info = h_info;
                return Err(Error::numerical(format!(
                    "{step}: the Davidson stagnated at iteration {iterations}: {open} of {k} \
                     eigenpairs above the tolerance {tolerance:.1e} and neither a correction nor \
                     a residual outside the subspace"
                )));
            }
            for (p, &j) in candidates.iter().enumerate() {
                if !residual {
                    gpu.stream()
                        .copy_device(&mut part_mut(t, n * p, n), &part(&*w, n * j, n))?;
                } else if p != j {
                    // p < j: the residual moves down into one already
                    // moved or dropped.
                    let (mut head, tail) = split_at_mut(t, n * j);
                    gpu.stream()
                        .copy_device(&mut part_mut(&mut head, n * p, n), &part(&tail, 0, n))?;
                }
            }
            op(held, &part(&*t, 0, n * c), &mut part_mut(ax, 0, n * c))?;
        }
    }

    /// Read the last solve's projected problem for
    /// [`Eigensolver::projected`]: V's head row formed after G on gpu0,
    /// and both brought down in one host read of its own, G symmetrized.
    /// On gpu0's stream, after the solve, while V and G are still its
    /// last iteration's: before the next solve, and not after a solve
    /// that stagnated, which may have collapsed V.
    ///
    /// # Errors
    /// An enqueue's or the read's failure, which takes the scalars' host
    /// end with it and so ends the solver.
    ///
    /// # Panics
    /// If an earlier read failed, which took the host end with it.
    #[debug_requires(le!(1, self.m), "a solve has run")]
    pub fn read_projected(&mut self, gpu: &GpuResources) -> Status {
        let (n, m) = (self.n, self.m);
        let mm = m * m;
        // In range: `new` refused an n × subspace past i32.
        let (ni, mi) = (n as i32, m as i32);
        let h = self
            .h
            .take()
            .expect("the scalars' host end is home: no earlier read failed");
        let v_m = part(&self.v, 0, n * m);
        gpu.geam(
            OP_N,
            OP_N,
            1,
            mi,
            1.0,
            &v_m,
            ni,
            0.0,
            &v_m,
            ni,
            &mut part_mut(&mut self.g, mm, m),
            1,
        )?;
        let read = gpu.stream().download(h, &part(&self.g, 0, mm + m))?;
        let h = turn_read!(read)?;
        for c in 0..m {
            for r in 0..m {
                self.projected[r + m * c] = 0.5 * (h[r + m * c] + h[c + m * r]);
            }
        }
        self.projected[mm..mm + m].copy_from_slice(&h[mm..mm + m]);
        self.h = Some(h);
        Ok(())
    }

    /// The last solve's projected problem, as
    /// [`Eigensolver::read_projected`] last read it: its order m, G
    /// (`m × m`, column-major, symmetrized) and V's head row, each
    /// vector's first entry, at its last iteration, whose lowest pairs are
    /// the solve's Ritz pairs. With V's first column the unit vector of
    /// index 0 and no collapse, `Vᵀ A e₀ = G h`, h the head row: the
    /// operator's first column, projected.
    #[must_use]
    pub fn projected(&self) -> (usize, &[f64], &[f64]) {
        let (m, mm) = (self.m, self.m * self.m);
        (m, &self.projected[..mm], &self.projected[mm..mm + m])
    }

    /// `out = V y`: the last solve's subspace combined by the host
    /// coefficients `y`, one per vector of it, each a BLAS scalar on the
    /// device 1.0, so nothing is uploaded. On gpu0's stream, after the
    /// solve.
    ///
    /// # Errors
    /// An enqueue's failure.
    #[debug_requires(
        le!(y.len(), self.m) && le!(self.n, out.len()),
        "a coefficient a vector of the last subspace, out holds one vector"
    )]
    pub fn combine(
        &self,
        gpu: &GpuResources,
        y: &[f64],
        out: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let n = self.n;
        // In range: `new` refused an n × subspace past i32.
        let ni = n as i32;
        let out = &mut part_mut(out, 0, n);
        gpu.stream().zero(out)?;
        for (j, &c) in y.iter().enumerate() {
            gpu.gemm(
                OP_N,
                OP_N,
                ni,
                1,
                1,
                c,
                &part(&self.v, n * j, n),
                ni,
                &part(&self.one, 0, 1),
                1,
                1.0,
                out,
                ni,
            )?;
        }
        Ok(())
    }
}

/// The candidates and the new block's width `b`, its transform over
/// them into `z`, `c × b` column-major, `c` the candidates: the
/// corrections of the pairs whose residual `residuals` is above
/// `tolerance` and whose projection off V kept more than [`KEEP`] of its
/// norm (`gram`'s diagonal, `S`, against `t2`, its squared norm before),
/// ascending, normalized, then orthonormalized through the eigenvectors
/// of their normalized Gram matrix above [`KEEP`], into `basis`'s space.
fn new_block(
    (gram, t2, residuals): (&[f64], &[f64], &[f64]),
    (tolerance, k): (f64, usize),
    basis: &mut [f64],
    z: &mut [f64],
) -> (Vec<usize>, usize) {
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
    #[allow(
        clippy::disallowed_macros,
        reason = "the candidates' Gram matrix, at most k²"
    )]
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

/// The indices of the diagonal of the `n × n` `a` in ascending order of
/// value, a stable sort.
#[debug_requires(eq!(a.len(), n * n), "a is n × n")]
#[must_use]
pub fn ascending(a: &[f64], n: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&p, &q| a[p + n * p].total_cmp(&a[q + n * q]));
    order
}

/// The eigendecomposition of the symmetric `n × n` column-major `a` in
/// place by cyclic Jacobi, to round-off: its diagonal the eigenvalues,
/// unordered, and `vectors`' column j the eigenvector of `a[j + n j]`.
/// The projected problem is a few tens of vectors, where Jacobi needs no
/// LAPACK; the rotations are `fb-stamps`' atomic SCF's.
#[debug_requires(eq!(a.len(), n * n) && eq!(vectors.len(), n * n), "a and vectors are n × n")]
pub fn jacobi(a: &mut [f64], vectors: &mut [f64], n: usize) {
    vectors.fill(0.0);
    for i in 0..n {
        vectors[i + n * i] = 1.0;
    }
    let scale: f64 = a.iter().map(|e| e * e).sum::<f64>().max(f64::MIN_POSITIVE);
    for _sweep in 0..100 {
        let mut off = 0.0;
        for j in 0..n {
            for i in 0..j {
                off += a[i + n * j] * a[i + n * j];
            }
        }
        if off <= 1e-32 * scale {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p + n * q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q + n * q] - a[p + n * p]) / (2.0 * apq);
                let t = 1.0_f64.copysign(theta) / (theta.abs() + theta.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                for r in 0..n {
                    let (arp, arq) = (a[r + n * p], a[r + n * q]);
                    a[r + n * p] = c * arp - s * arq;
                    a[r + n * q] = s * arp + c * arq;
                }
                for r in 0..n {
                    let (apr, aqr) = (a[p + n * r], a[q + n * r]);
                    a[p + n * r] = c * apr - s * aqr;
                    a[q + n * r] = s * apr + c * aqr;
                }
                for r in 0..n {
                    let (vrp, vrq) = (vectors[r + n * p], vectors[r + n * q]);
                    vectors[r + n * p] = c * vrp - s * vrq;
                    vectors[r + n * q] = s * vrp + c * vrq;
                }
            }
        }
    }
}

/// `into[i] = u_i · u_i` for the `m` columns of order `n` of `u`, side by
/// side: one batched GEMM of `1 × 1` products.
fn dots(
    gpu: &GpuResources,
    n: usize,
    m: usize,
    u: &impl DeviceSlice<f64>,
    into: &mut impl DeviceSliceMut<f64>,
) -> Status {
    // In range: `new` refused an n × subspace past i32, and m is at most k.
    let (ni, mi, stride) = (n as i32, m as i32, n as i64);
    gpu.gemm_strided_batched(
        OP_T, OP_N, 1, 1, ni, 1.0, u, ni, stride, u, ni, stride, 0.0, into, 1, 1, mi,
    )
}

/// The corrections `w = P r` (`n × k`, P applied) projected off V (`n × m`)
/// twice, their squared norms before the projection into `scalars` at
/// `at_t` and their Gram matrix after it at `at_s`: step 2's tail, for
/// either preconditioner.
fn corrections(
    gpu: &GpuResources,
    (n, m, k): (usize, usize, usize),
    v_m: &Part<'_, f64>,
    w: &mut impl DeviceSliceMut<f64>,
    projection: &mut impl DeviceSliceMut<f64>,
    scalars: &mut impl DeviceSliceMut<f64>,
    (at_t, at_s): (usize, usize),
) -> Status {
    // In range: `new` refused an n × subspace past i32, and k and m are at
    // most the subspace.
    let (ni, mi, ki, nk) = (n as i32, m as i32, k as i32, n * k);
    dots(gpu, n, k, &*w, &mut part_mut(scalars, at_t, k))?;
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
        &mut part_mut(scalars, at_s, k * k),
        ki,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Jacobi's eigenpairs of a small symmetric matrix: `A v = λ v` for
    /// each, to round-off, and the vectors orthonormal.
    #[test]
    fn jacobi_diagonalizes_a_symmetric_matrix() {
        let n = 5;
        let mut a = [0.0; 25];
        for c in 0..n {
            for r in 0..n {
                a[r + n * c] = 1.0 / (1.0 + r as f64 + c as f64) + f64::from(u8::from(r == c));
            }
        }
        let original = a;
        let mut v = [0.0; 25];
        jacobi(&mut a, &mut v, n);
        for j in 0..n {
            let lambda = a[j + n * j];
            for r in 0..n {
                let av: f64 = (0..n).map(|c| original[r + n * c] * v[c + n * j]).sum();
                assert!(
                    (av - lambda * v[r + n * j]).abs() < 1e-14,
                    "pair {j}, row {r}"
                );
            }
            for q in 0..n {
                let dot: f64 = (0..n).map(|r| v[r + n * j] * v[r + n * q]).sum();
                let want = f64::from(u8::from(j == q));
                assert!((dot - want).abs() < 1e-14, "columns {j} and {q}");
            }
        }
        let order = ascending(&a, n);
        assert!(
            order
                .windows(2)
                .all(|p| a[p[0] * (n + 1)] <= a[p[1] * (n + 1)])
        );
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
        let (candidates, b) = new_block((&gram, &t2, &[1e-9, 0.0]), (1e-6, 2), &mut basis, &mut z);
        assert!(candidates.is_empty());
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
        let (candidates, b) = new_block((&gram, &t2, &residuals), (1e-6, k), &mut basis, &mut z);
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
