//! The lowest roots of one spin of the CI Hamiltonian on gpu0, through
//! `fb-recipes`' Davidson over the sigma, with S² on a vector. The port of
//! `cpp-final:src/ci/solver`, in fp64 alone (`docs/casscf.md`, "The
//! decisions", "The CI").
//!
//! **The spin is held by a penalty.** The Davidson runs on
//!
//! ```text
//! H̃ = H + λ (S² − S(S+1)),   λ = 1 hartree,   2S = |N_α − N_β|
//! S² = S_z (S_z + 1) + N_β − Σ_pq E^β_qp E^α_pq
//! ```
//!
//! which leaves spin S where it is and lifts every higher spin by at least
//! 2λ (S is the sector's lowest). Each root's energy is its Ritz value less
//! the penalty's `λ (⟨S²⟩ − S(S+1))`, ⟨S²⟩ taken on the device, and a root
//! whose ⟨S²⟩ is more than 1e-6 off S(S+1) is refused: a state of another
//! spin lay too far below for λ to lift. S² is one gather a row over the
//! row's α links and each one's β partner, read by its position in the β
//! list ([`crate::strings`] fixes that order), so it needs no table of its
//! own ([`Solving::spin_square`]). The penalty is [`penalize`], added
//! after each sigma, the one place λ is applied: an operator over the same
//! sector outside the solve takes it there too (`docs/rasscf.md`, "The
//! decisions", the response over a restricted space).
//!
//! **A singlet sector runs on [`Layout::Symmetric`]**, `N_α = N_β` over
//! one set for both spins: every vector of even S is symmetric under the
//! swap of the two strings, so the Davidson keeps to that subspace, its
//! vectors about half as long, quintets the nearest spin the penalty lifts.
//! The roots come out in the full layout either way.
//!
//! **Over a restricted space** (`docs/rasscf.md`, "The CI") the solve is
//! the same over the space's dimension, in the full layout alone: the
//! layout of its class-pair blocks, which [`SigmaSpans::restricted`] says
//! the sigma is over, and from which [`Solver::new`] takes it. S² moves
//! spins between the two strings and leaves every orbital's occupation, so
//! it maps the space into itself: its gather reads the space's own
//! elements through the α copy's tables, with no extended rows, and the
//! penalized diagonal is the space's diag(H). A space of one block over
//! two one-class sets is a CAS, its path and its numbers unchanged.
//!
//! **The Davidson** is [`fb_recipes::davidson`]'s, k = `min(length,
//! 2 nroots)` wide, its subspace `min(length, 16 nroots)`:
//!
//! - its preconditioner is Davidson's own, per root, the C++ tree's:
//!   `(H̃_ii − θ_j)⁻¹` at each pair's Ritz value of the iteration, each
//!   denominator held at least 1e-3 from zero with its sign kept (a root
//!   on one determinant has θ near its diagonal), the recipe's
//!   [`Preconditioner::Shifted`] over the penalized diagonal on the host;
//! - its start is the k − 1 elements of lowest `H̃_ii` and one dense
//!   column, `(H̃_ii − σ)⁻¹` off them, σ the lowest `H̃_ii` (the shifted
//!   preconditioner at the lowest θ the diagonal promises), formed on gpu0
//!   at the same floor, which overlaps every spatial symmetry
//!   ([`Start::Dense`]); or, warm, the caller's vectors, so a solve from
//!   its own converged roots returns after one iteration and the start's
//!   products alone;
//! - its tolerance on `‖H̃ x − θ x‖` is the caller's relative one times
//!   `max |H̃_ii|`, a lower bound of `‖H̃‖₂`: at least as tight as the C++
//!   tree's `max(|θ|, ‖H‖₂)`.
//!
//! The penalized diagonal comes down once a solve, read before the
//! Davidson's first turn, for σ, the bar, the lowest elements and the
//! shifted preconditioner; the start's column is formed from it on gpu0.
//! With the Davidson's own reads, two an unconverged iteration (the
//! shifted preconditioner's corrections wait for θ), and one for ⟨S²⟩
//! after, those are a solve's host waits.
//!
//! **Not ported** from the C++ solver: the single-precision first stage
//! (`docs/casscf.md`, "The decisions"), Olsen's correction, the P-space, the spin-averaged diagonal and the restart
//! from `[X, X_prev]`, each an option the C++ tree shipped off by default.
//!
//! **Its tenants are the caller's step scratch**, laid out by
//! [`Solver::new`] in `mem_budget` and carved once a run
//! ([`Solver::carve`]), as the Davidson's are.

#![forbid(unsafe_code)]

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, Layout as Scratch, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part, part_mut, wwr_blas_operation,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_recipes::davidson::{Davidson, Eigensolver, Preconditioner, Start};

use crate::launch::solver as launch;
use crate::sigma::{Layout, Sigma, SigmaSpans, pack, unpack};
use crate::strings::{DeviceStringSet, StringSet};

/// The GPU the solver runs on: the privileged one.
const GPU0: usize = 0;

/// λ, the spin penalty, in hartree.
const PENALTY: f64 = 1.0;

/// The floor on a preconditioner's denominator, `H̃_ii − θ_j` or the start's `H̃_ii − σ`.
const FLOOR: f64 = 1e-3;

/// How far a root's ⟨S²⟩ may be from S(S+1).
pub const SPIN_SLACK: f64 = 1e-6;

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;

/// The roots a solve converged, ascending in energy; their vectors are the
/// caller's buffer.
#[derive(Clone, Debug)]
pub struct Roots {
    /// ⟨H⟩ per root, E_core included: the Ritz value less its penalty.
    pub energies: Vec<f64>,
    /// ⟨S²⟩ per root.
    pub spin_squares: Vec<f64>,
    /// The Davidson's iterations: 1 when the start had converged.
    pub iterations: usize,
}

/// The solve's tenants of the caller's scratch, for `nroots` roots over
/// one sector: the one layout `mem_budget` declares and the body carves.
pub struct Solver {
    shape: Shape,
    davidson: Davidson,
    diagonal: Span<f64>,
    shifted: Span<f64>,
    preconditioner: Span<f64>,
    block: Span<f64>,
    packed: Span<f64>,
    spin: Span<f64>,
    dots: Span<f64>,
    scratch: Span<f64>,
    h_diagonal: Span<f64>,
    h_dots: Span<f64>,
}

/// What a solve is over: the orbitals, the layout, the lengths and the
/// spin.
#[derive(Clone, Copy)]
struct Shape {
    n: usize,
    layout: Layout,
    roots: usize,
    /// The Davidson's block, `min(length, 2 nroots)`.
    k: usize,
    /// A vector's length in the layout.
    length: usize,
    /// A vector's length in the full layout.
    dim: usize,
    /// The α set's strings, the symmetric layout's m.
    strings: usize,
    /// Whether the vectors are over a restricted space of more than one
    /// block, its tables the α copy's.
    restricted: bool,
    /// S²'s constant, `S_z (S_z + 1) + N_β`.
    constant: f64,
    /// S(S+1).
    target: f64,
}

/// The solve's tenants carved from a lease for one body
/// ([`Solver::carve`]): it solves as often as asked in them.
pub struct Solving<'a> {
    shape: Shape,
    eigensolver: Eigensolver<'a>,
    diagonal: DeviceScratch<'a, f64>,
    shifted: DeviceScratch<'a, f64>,
    preconditioner: DeviceScratch<'a, f64>,
    block: DeviceScratch<'a, f64>,
    packed: DeviceScratch<'a, f64>,
    spin: DeviceScratch<'a, f64>,
    dots: DeviceScratch<'a, f64>,
    scratch: DeviceScratch<'a, f64>,
    /// The host ends, home between reads; `None` once a read has failed,
    /// which ends the solver.
    h_diagonal: Option<PinnedScratch<'a, f64>>,
    h_dots: Option<PinnedScratch<'a, f64>>,
}

impl Solver {
    /// The solve's tenants for the `n_roots` lowest roots over `alpha` and
    /// `beta` through `sigma`, after what `device` and `pinned` already
    /// hold: on gpu0 diag(H), the penalized diagonal and the start's
    /// column, the Davidson's block of Ritz vectors, the packed start (the
    /// symmetric layout's), S² X and its dots with X, the sigma's scratch
    /// ([`SigmaSpans::scratch_len`]) and the Davidson's own
    /// ([`Davidson::new`], `lwork` its `syevd` query, and
    /// [`Davidson::shifted`]'s); pinned, the diagonal's and the dots' host
    /// ends. Over a restricted space, which
    /// `sigma` is over when made by [`SigmaSpans::restricted`] from sets of
    /// more than one class, the solve is over the space's dimension in the
    /// full layout, whatever the sector.
    ///
    /// # Errors
    /// `InvalidConfig` for two sets over different orbital counts, or
    /// `n_roots` outside `[1, length]`; `lwork`'s failure.
    pub fn new(
        device: &mut Scratch,
        pinned: &mut Scratch,
        sigma: &SigmaSpans,
        (alpha, beta): (&StringSet, &StringSet),
        n_roots: usize,
        lwork: impl FnOnce(usize) -> Result<usize>,
    ) -> Result<Solver> {
        let n = alpha.n_orbitals();
        if beta.n_orbitals() != n {
            return Err(Error::config(format!(
                "ci solve: alpha strings span {n} orbitals, beta {}",
                beta.n_orbitals()
            )));
        }
        let (na, nb) = (alpha.n_electrons(), beta.n_electrons());
        // Sets of one class each make a CAS's sigma, or a space of one
        // block over them, the plain layout (`SigmaSpans::restricted`).
        let restricted = alpha.classes().len() > 1 || beta.classes().len() > 1;
        let layout = match na == nb && !restricted {
            true => Layout::Symmetric,
            false => Layout::Full,
        };
        let length = sigma.dim(layout);
        if n_roots == 0 || n_roots > length {
            return Err(Error::config(format!(
                "ci solve: {n_roots} roots asked of a space of {length}"
            )));
        }
        let (constant, target) = spin(na, nb);
        let shape = Shape {
            n,
            layout,
            roots: n_roots,
            k: length.min(2 * n_roots),
            length,
            dim: sigma.dim(Layout::Full),
            strings: alpha.count(),
            restricted,
            constant,
            target,
        };
        let subspace = length.min(16 * n_roots);
        let davidson = Davidson::new(device, pinned, length, shape.k, subspace, lwork)?
            .shifted(device, pinned);
        let r = n_roots;
        let packed = match layout {
            Layout::Symmetric => length * r,
            Layout::Full => 0,
        };
        Ok(Solver {
            shape,
            davidson,
            diagonal: device.span(shape.dim),
            shifted: device.span(length),
            preconditioner: device.span(length),
            block: device.span(length * shape.k),
            packed: device.span(packed),
            spin: device.span(length * r),
            dots: device.span(r * r),
            scratch: device.span(sigma.scratch_len(layout)),
            h_diagonal: pinned.span(length),
            h_dots: pinned.span(r * r),
        })
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Solving<'a> {
        let dev = |span| scratch.device(GPU0, span);
        Solving {
            shape: self.shape,
            eigensolver: self.davidson.carve(scratch),
            diagonal: dev(self.diagonal),
            shifted: dev(self.shifted),
            preconditioner: dev(self.preconditioner),
            block: dev(self.block),
            packed: dev(self.packed),
            spin: dev(self.spin),
            dots: dev(self.dots),
            scratch: dev(self.scratch),
            h_diagonal: Some(scratch.pinned(GPU0, self.h_diagonal)),
            h_dots: Some(scratch.pinned(GPU0, self.h_dots)),
        }
    }
}

impl Solving<'_> {
    /// The lowest roots of the sector of the H `sigma` holds, by the
    /// module's method, their unit vectors in the full layout into
    /// `vectors`, root r at `[r dim, (r + 1) dim)`, on gpu0's stream. The
    /// Davidson stops when every root's residual is at or under
    /// `tolerance` relative to `max |H̃_ii|`, or after `max_iterations`.
    /// `start`, the same block of full-layout vectors as `vectors` (a
    /// previous solve's roots, of this H or a nearby one), warm-starts it.
    /// The penalized diagonal is the library's
    /// [`fb_ci_spin_diagonal`](crate::fb_ci_spin_diagonal), the
    /// start's column [`fb_ci_precondition`](crate::fb_ci_precondition),
    /// and the penalty and ⟨S²⟩ [`fb_ci_spin_square`](crate::fb_ci_spin_square).
    ///
    /// # Errors
    /// The Davidson's (`MaxIterationsExceeded`, a stagnation, a start
    /// whose vectors span fewer directions than the roots); `Numerical`
    /// when a root's ⟨S²⟩ is more than 1e-6 off S(S+1); or the failure of
    /// an enqueue, a launch, a BLAS call or a read.
    ///
    /// # Panics
    /// If an earlier solve's read failed, which took a host end with it.
    #[debug_requires(
        eq!(alpha.n_orbitals(), self.shape.n) && eq!(beta.n_orbitals(), self.shape.n),
        "the sets this solver was laid out for"
    )]
    #[debug_requires(
        le!(self.shape.dim * self.shape.roots, vectors.len())
            && start.as_ref().is_none_or(|s| s.len() == self.shape.dim * self.shape.roots),
        "vectors holds the roots, and a start is the roots' block"
    )]
    #[debug_requires(
        eq!(sigma.dim(Layout::Full), self.shape.dim),
        "the sigma this solver was laid out for"
    )]
    #[debug_requires(
        !self.shape.restricted || alpha.dimensions().is_some_and(|d| d[0] == self.shape.dim),
        "over a restricted space, alpha carries its tables"
    )]
    #[allow(
        clippy::too_many_lines,
        reason = "the diagonal, the Davidson and the roots, turn for turn"
    )]
    pub fn solve(
        &mut self,
        held: &mut Held<'_>,
        sigma: &Sigma,
        (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
        (tolerance, max_iterations): (f64, usize),
        start: Option<Part<'_, f64>>,
        vectors: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Roots> {
        let Solving {
            shape,
            eigensolver,
            diagonal,
            shifted,
            preconditioner,
            block,
            packed,
            spin,
            dots,
            scratch,
            h_diagonal,
            h_dots,
        } = self;
        let shape = *shape;
        let (length, r, k) = (shape.length, shape.roots, shape.k);
        let symmetric = shape.layout == Layout::Symmetric;

        // diag(H), penalized in the layout, and down to the host.
        let gpu = &*held.gpu(GPU0);
        sigma.diagonal(gpu, alpha, beta, diagonal)?;
        launch::spin_diagonal(
            gpu,
            shape.n,
            (alpha, beta),
            (symmetric, shape.restricted),
            (shape.constant, shape.target, PENALTY),
            &*diagonal,
            shifted,
        )?;
        let h = h_diagonal
            .take()
            .expect("the diagonal's host end is home: no earlier read failed");
        let h = turn_read!(gpu.stream().download(h, &part(&*shifted, 0, length))?)?;

        // σ, the bar and the start's lowest elements on the host; the
        // start's column, 1 / max(H̃_ii − σ, FLOOR), on gpu0 from the same
        // values, its norm on the host by the same formula.
        let (mut lowest, mut largest) = (f64::INFINITY, 0.0_f64);
        for &d in &h[..length] {
            lowest = lowest.min(d);
            largest = largest.max(d.abs());
        }
        let units = lowest_elements(&h[..length], k - 1);
        let norm: f64 = h[..length]
            .iter()
            .enumerate()
            .filter(|(i, _)| !units.contains(i))
            .map(|(_, d)| (1.0 / (d - lowest).max(FLOOR)).powi(2))
            .sum();
        // From here to the Davidson's end the host diagonal is its shifted
        // preconditioner's, so a failure on the way hands it home first.
        // The fixed preconditioner on gpu0, the dense start's column.
        let start = launch::precondition(gpu, length, (lowest, FLOOR), &*shifted, preconditioner)
            .and_then(|()| match start {
                // The Davidson's start: the caller's roots, packed in the
                // symmetric layout; or the lowest elements and the dense
                // column.
                Some(roots) if symmetric => {
                    let into = &mut part_mut(packed, 0, length * r);
                    pack(gpu, shape.strings, r, &roots, into)?;
                    Ok(Start::Vectors(part(&*packed, 0, length * r)))
                }
                Some(roots) => Ok(Start::Vectors(roots)),
                None => Ok(Start::Dense(
                    &units,
                    1.0 / norm.sqrt(),
                    part(&*preconditioner, 0, length),
                )),
            });

        // H̃ X: the sigma, then the penalty added into its output.
        let n = shape.n;
        let op = |held: &mut Held<'_>, input: &Part<'_, f64>, output: &mut PartMut<'_, f64>| {
            let gpu = &*held.gpu(GPU0);
            sigma.apply(gpu, alpha, beta, shape.layout, input, output, scratch)?;
            penalize(gpu, sigma, (alpha, beta), shape.layout, input, output)
        };
        #[allow(
            clippy::disallowed_macros,
            reason = "the roots' values and residuals, 2 nroots doubles"
        )]
        let (mut theta, mut residuals) = (vec![0.0; r], vec![0.0; r]);
        let solved = start.and_then(|start| {
            eigensolver.solve(
                held,
                "ci solve",
                Preconditioner::Shifted(&h[..length], FLOOR),
                start,
                (tolerance * largest, max_iterations, f64::NEG_INFINITY),
                (&mut theta, &mut residuals),
                &mut part_mut(block, 0, length * k),
                op,
            )
        });
        *h_diagonal = Some(h);
        let iterations = solved?;

        // ⟨S²⟩ per root, the diagonal of Xᵀ S² X, read on the host.
        let gpu = &*held.gpu(GPU0);
        let x = part(&*block, 0, length * r);
        launch::spin_square(
            gpu,
            n,
            (alpha, beta),
            (symmetric, shape.restricted),
            (shape.constant, 0.0, 1.0),
            false,
            r,
            &x,
            spin,
        )?;
        // In range: `Davidson::new` refused an n × subspace past i32, and
        // the roots are within the subspace.
        let (li, ri) = (length as i32, r as i32);
        gpu.gemm(
            OP_T, OP_N, ri, ri, li, 1.0, &x, li, &*spin, li, 0.0, dots, ri,
        )?;
        // The roots in the full layout.
        let out = &mut part_mut(vectors, 0, shape.dim * r);
        match symmetric {
            true => unpack(gpu, shape.strings, r, &x, out)?,
            false => gpu.stream().copy_device(out, &x)?,
        }
        let h = h_dots
            .take()
            .expect("the dots' host end is home: no earlier read failed");
        let h = turn_read!(gpu.stream().download(h, &part(&*dots, 0, r * r))?)?;
        let spin_squares: Vec<f64> = (0..r).map(|j| h[j + r * j]).collect();
        *h_dots = Some(h);
        let energies = theta
            .iter()
            .zip(&spin_squares)
            .map(|(t, s2)| t - PENALTY * (s2 - shape.target))
            .collect();
        if let Some((j, s2)) = spin_squares
            .iter()
            .enumerate()
            .find(|(_, s2)| (*s2 - shape.target).abs() > SPIN_SLACK)
        {
            return Err(Error::numerical(format!(
                "ci solve: root {j} has <S^2> = {s2:.8}, not S(S+1) = {}: a state of another \
                 spin lies below the penalty's reach",
                shape.target
            )));
        }
        Ok(Roots {
            energies,
            spin_squares,
            iterations,
        })
    }

    /// `y = S² x` for the block `x` of whole vectors in the solve's layout,
    /// on gpu0's stream: the gather the penalty and ⟨S²⟩ are made of, for
    /// a caller's ⟨S²⟩ of its own vectors. The library's
    /// [`fb_ci_spin_square`](crate::fb_ci_spin_square).
    ///
    /// # Errors
    /// The launch's failure.
    #[debug_requires(
        eq!(x.len() % self.shape.length, 0) && eq!(y.len(), x.len()),
        "x and y are blocks of whole vectors"
    )]
    pub fn spin_square(
        &self,
        gpu: &GpuResources,
        (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
        x: &impl DeviceSlice<f64>,
        y: &mut impl DeviceSliceMut<f64>,
    ) -> fb_core::error_handling::Status {
        let shape = self.shape;
        launch::spin_square(
            gpu,
            shape.n,
            (alpha, beta),
            (shape.layout == Layout::Symmetric, shape.restricted),
            (shape.constant, 0.0, 1.0),
            false,
            x.len() / shape.length,
            x,
            y,
        )
    }
}

/// `y += λ (S² − S(S+1)) x` for the block `x` of whole vectors in
/// `layout` over `alpha` and `beta`, the sector `sigma` is over (over its
/// restricted space when it is over one), on gpu0's stream: the module's
/// penalty, λ and S the solve's own, added after a sigma. It leaves a
/// vector of spin S where it is and lifts every higher spin by at least
/// 2λ, so an operator `H − E` over the sector, the solve's or another's
/// (fb-mcscf's CI response over a restricted space), is positive off the
/// states of spin S below E. The library's
/// [`fb_ci_spin_square`](crate::fb_ci_spin_square), accumulating.
///
/// # Errors
/// The launch's failure.
#[debug_requires(
    eq!(alpha.n_orbitals(), beta.n_orbitals()),
    "the two sets span the same orbitals"
)]
#[debug_requires(
    eq!(x.len() % sigma.dim(layout), 0) && eq!(y.len(), x.len()),
    "x and y are blocks of whole vectors"
)]
#[debug_requires(
    sigma.over(0, 0).is_none() || alpha.dimensions().is_some_and(|d| d[0] == sigma.dim(layout)),
    "over a restricted space, alpha carries its tables"
)]
pub fn penalize(
    gpu: &GpuResources,
    sigma: &Sigma,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    layout: Layout,
    x: &impl DeviceSlice<f64>,
    y: &mut impl DeviceSliceMut<f64>,
) -> fb_core::error_handling::Status {
    let (constant, target) = spin(alpha.n_electrons(), beta.n_electrons());
    launch::spin_square(
        gpu,
        alpha.n_orbitals(),
        (alpha, beta),
        (layout == Layout::Symmetric, sigma.over(0, 0).is_some()),
        (constant, target, PENALTY),
        true,
        x.len() / sigma.dim(layout),
        x,
        y,
    )
}

/// S²'s constant `S_z (S_z + 1) + N_β` and S(S+1), at `N_α` and `N_β`
/// electrons, S the sector's lowest spin `|N_α − N_β| / 2`.
fn spin(na: usize, nb: usize) -> (f64, f64) {
    let two_sz = na as f64 - nb as f64;
    let two_s = two_sz.abs();
    (
        0.25 * two_sz * (two_sz + 2.0) + nb as f64,
        0.25 * two_s * (two_s + 2.0),
    )
}

/// The indices of the `count` lowest of `values`, ascending in value and
/// ties to the lower index: an insertion into a list of at most `count`.
fn lowest_elements(values: &[f64], count: usize) -> Vec<usize> {
    #[allow(
        clippy::disallowed_methods,
        reason = "the start's indices, at most 2 nroots"
    )]
    let mut kept: Vec<usize> = Vec::with_capacity(count + 1);
    for (i, &v) in values.iter().enumerate() {
        if kept.len() == count && kept.last().is_none_or(|&l| values[l] <= v) {
            continue;
        }
        let at = kept.partition_point(|&l| values[l] <= v);
        kept.insert(at, i);
        kept.truncate(count);
    }
    kept
}
