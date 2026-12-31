//! The lowest roots of one spin of the CI Hamiltonian on gpu0, through
//! `fb-recipes`' Davidson over the sigma, with S² on a vector.
//!
//! The port of `cpp-final:src/ci/solver`, in fp64 alone
//! (`docs/casscf.md`, "The decisions", "The CI").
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
//! list ([`crate::strings`] fixes that order), with no table of its own
//! ([`Solving::spin_square`]). The penalty is [`penalize`], added after each
//! sigma but those over the singlets, where it is zero, the one place λ is
//! applied: an operator over the same sector outside the solve takes it
//! there too (`docs/rasscf.md`, "The decisions", a restricted response).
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
//! - at a singlet sector it is **kept in the singlets** where it can be
//!   (`Solving::within_singlets`), its diagonal, with no penalty in it,
//!   its start and its σ their own;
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
//! **Not ported**, each off by default in the C++ tree: the fp32 first stage
//! (`docs/casscf.md`, "The decisions"), Olsen's correction, the P-space and the
//! restart from `[X, X_prev]`.
//!
//! **Its tenants are the caller's step scratch**, laid out by
//! [`Solver::new`] in `mem_budget` and carved once a run ([`Solver::carve`]).

#![forbid(unsafe_code)]

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, Layout as Scratch, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, OP_T, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_recipes::davidson::{Davidson, Eigensolver, Preconditioner, Start, Within};

use crate::launch::solver as launch;
use crate::sigma::{Layout, Sigma, SigmaSpans, SingletLayout, pack, unpack};
use crate::singlets::{DeviceSinglets, SingletSpans};
use crate::strings::{DeviceStringSet, StringSet};

/// The GPU the solver runs on: the privileged one.
const GPU0: usize = 0;

/// λ, the spin penalty, in hartree.
const PENALTY: f64 = 1.0;

/// The floor on a preconditioner's denominator, `H̃_ii − θ_j` or the start's `H̃_ii − σ`.
const FLOOR: f64 = 1e-3;

/// The Davidson's subspace, in vectors a root.
const SUBSPACE: usize = 16;

/// The loosest relative tolerance a solve takes. A block stopped sooner can
/// stop on a state above a root it never held: from 3e-6 on in the
/// singlets and 1e-4 by the penalty, over small active spaces
/// (`docs/measured/casscf.md`, "The CI kept in the singlets").
const LOOSEST: f64 = 1e-7;

/// The most iterations a caller of this workspace gives a solve, past which
/// it fails: twice the most a measured one converged in
/// (`docs/measured/casscf.md`, "The CI's iterations").
pub const MAX_ITERATIONS: usize = 3500;

/// How far a root's ⟨S²⟩ may be from S(S+1).
pub const SPIN_SLACK: f64 = 1e-6;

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
    /// The singlets' tables, where the solve keeps to them.
    singlets: Option<SingletSpans>,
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

impl Shape {
    /// `scale (S² − shift)` over `of`, in the solve's space.
    fn spin(self, of: launch::Sector<'_>, shift: f64, scale: f64) -> launch::SpinOperator<'_> {
        launch::SpinOperator {
            sector: of,
            restricted: self.restricted,
            constant: self.constant,
            shift,
            scale,
        }
    }
}

/// The block [`Solving::spin_dots`] is over.
#[derive(Clone, Copy)]
enum Of {
    /// The Davidson's Ritz vectors.
    Roots,
    /// The packed start.
    Start,
}

/// When a solve's Davidson stops.
#[derive(Clone, Copy)]
struct Stop {
    /// The residual's bar, the caller's relative one times `max |H̃_ii|`.
    residual: f64,
    /// The most iterations.
    max_iterations: usize,
}

/// What the host reads off the penalized diagonal for the Davidson's start
/// off the singlets.
struct Seed {
    /// σ, the lowest `H̃_ii`.
    lowest: f64,
    /// The start's unit vectors, the elements of lowest `H̃_ii`.
    units: Vec<usize>,
    /// The squared norm of the start's column, `1 / max(H̃_ii − σ, FLOOR)`
    /// off the unit vectors' elements.
    norm: f64,
}

impl Seed {
    /// The seed of the penalized diagonal `h`, with `units` unit vectors.
    fn of(h: &[f64], units: usize) -> Self {
        let lowest = h.iter().copied().fold(f64::INFINITY, f64::min);
        let units = Start::lowest(h, units);
        let norm: f64 = h
            .iter()
            .enumerate()
            .filter(|(i, _)| !units.contains(i))
            .map(|(_, d)| (1.0 / (d - lowest).max(FLOOR)).powi(2))
            .sum();
        Self {
            lowest,
            units,
            norm,
        }
    }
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
    /// The singlets' tables, where the solve keeps to them.
    singlets: Option<DeviceSinglets<'a>>,
}

impl Solver {
    /// The solve's tenants for the `n_roots` lowest roots over `alpha` and
    /// `beta` through `sigma`, after what `device` and `pinned` already
    /// hold: on gpu0 diag(H), the penalized diagonal and the start's
    /// column, the Davidson's block of Ritz vectors, the packed start (the
    /// symmetric layout's), the singlets' tables ([`SingletSpans::new`])
    /// where the solve keeps to them, S² X and its dots with X, the sigma's
    /// scratch ([`SigmaSpans::scratch_len`], or over those tables
    /// [`SigmaSpans::singlets_scratch_len`], in which a start of another
    /// spin is solved with G a block of strings at a time) and the Davidson's own
    /// ([`Davidson::new`], `lwork` its `syevd` query, and
    /// [`Davidson::shifted`]'s); pinned, the diagonal's and the dots' host
    /// ends and the tables'. Over a restricted space, which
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
    ) -> Result<Self> {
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
        let subspace = length.min(SUBSPACE * n_roots);
        let davidson = Davidson::new(device, pinned, length, shape.k, subspace, lwork)?
            .shifted(device, pinned);
        let r = n_roots;
        // The singlets hold the whole subspace, and the start a
        // configuration a vector.
        let singlets = match layout {
            Layout::Symmetric => alpha
                .singlets()
                .filter(|of| of.dim() >= SUBSPACE * r && of.configurations() >= shape.k),
            Layout::Full => None,
        };
        let packed = match (layout, singlets) {
            (Layout::Symmetric, Some(_)) => length * shape.k,
            (Layout::Symmetric, None) => length * r,
            (Layout::Full, _) => 0,
        };
        // Which path a warm start takes is known at the solve alone, so
        // the singlets' scratch holds the penalty's G too, by blocks.
        let scratch = match singlets {
            Some(of) => (sigma.singlets_scratch_len(of)).max(sigma.block_scratch_len(layout, 1)),
            None => sigma.scratch_len(layout),
        };
        Ok(Self {
            shape,
            davidson,
            diagonal: device.span(shape.dim),
            shifted: device.span(length),
            preconditioner: device.span(length),
            block: device.span(length * shape.k),
            packed: device.span(packed),
            spin: device.span(length * r),
            dots: device.span(r * r),
            scratch: device.span(scratch),
            h_diagonal: pinned.span(length),
            h_dots: pinned.span(r * r),
            singlets: singlets.map(|of| SingletSpans::new(device, pinned, of)),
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
            singlets: self.singlets.map(|spans| spans.carve(scratch, GPU0)),
        }
    }
}

impl<'a> Solving<'a> {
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
    #[debug_requires(le!(tolerance, LOOSEST), "a looser stop can miss a root")]
    pub fn solve(
        &mut self,
        held: &mut Held<'_>,
        sigma: &Sigma,
        (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
        (tolerance, max_iterations): (f64, usize),
        start: Option<Part<'_, f64>>,
        vectors: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Roots> {
        let shape = self.shape;
        let of = launch::Sector {
            n: shape.n,
            alpha,
            beta,
            symmetric: shape.layout == Layout::Symmetric,
        };
        let h = self.penalized_diagonal(&*held.gpu(GPU0), sigma, of)?;
        let largest = (h[..shape.length].iter()).fold(0.0_f64, |m, d| m.max(d.abs()));
        let stop = Stop {
            residual: tolerance * largest,
            max_iterations,
        };
        // Through the Davidson the host diagonal is its shifted
        // preconditioner's, so a failure there hands it home first.
        let (h, within) = self.within_singlets(&*held.gpu(GPU0), of, h, start)?;
        // The penalty in the Ritz values: none over the singlets.
        let penalty = if within.is_some() { 0.0 } else { PENALTY };
        let solved = match within {
            Some(width) => self.singlets_davidson(held, sigma, of, &h[..shape.length], stop, width),
            None => self.davidson(held, sigma, of, &h[..shape.length], stop, start),
        };
        self.h_diagonal = Some(h);
        let (iterations, theta) = solved?;

        let gpu = &*held.gpu(GPU0);
        self.spin_dots(gpu, of, Of::Roots)?;
        self.full_layout(gpu, vectors)?;
        let spin_squares = self.spin_squares(gpu)?;
        roots(&theta, spin_squares, penalty, shape.target, iterations)
    }

    /// diag(H), penalized in the layout, and down to the host.
    fn penalized_diagonal(
        &mut self,
        gpu: &GpuResources,
        sigma: &Sigma,
        of: launch::Sector<'_>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let shape = self.shape;
        sigma.diagonal(gpu, of.alpha, of.beta, &mut self.diagonal)?;
        let penalty = shape.spin(of, shape.target, PENALTY);
        launch::spin_diagonal(gpu, penalty, &self.diagonal, &mut self.shifted)?;
        let h = self
            .h_diagonal
            .take()
            .expect("the diagonal's host end is home: no earlier read failed");
        turn_read!(
            gpu.stream()
                .download(h, &part(&self.shifted, 0, shape.length))?
        )
    }

    /// The Davidson on H̃ from `start`, or cold from the penalized diagonal
    /// `h`: its iterations and the roots' Ritz values, their vectors the
    /// head of the block.
    fn davidson(
        &mut self,
        held: &mut Held<'_>,
        sigma: &Sigma,
        of: launch::Sector<'_>,
        h: &[f64],
        stop: Stop,
        start: Option<Part<'_, f64>>,
    ) -> Result<(usize, Vec<f64>)> {
        let Solving {
            shape,
            eigensolver,
            shifted,
            preconditioner,
            block,
            packed,
            scratch,
            ..
        } = self;
        let shape = *shape;
        let (length, r, k) = (shape.length, shape.roots, shape.k);
        // σ and the start's lowest elements on the host; the
        // start's column, 1 / max(H̃_ii − σ, FLOOR), on gpu0 from the same
        // values, its norm on the host by the same formula.
        let seed = Seed::of(h, k - 1);
        let gpu = &*held.gpu(GPU0);
        let start = first_block(gpu, shape, &seed, start, shifted, preconditioner, packed)?;

        #[expect(
            clippy::disallowed_macros,
            reason = "the roots' values and residuals, 2 nroots doubles"
        )]
        let (mut theta, mut residuals) = (vec![0.0; r], vec![0.0; r]);
        let iterations = eigensolver.solve(
            held,
            "ci solve",
            Preconditioner::Shifted(h, FLOOR),
            start,
            (stop.residual, stop.max_iterations, f64::NEG_INFINITY),
            (&mut theta, &mut residuals),
            &mut part_mut(block, 0, length * k),
            penalized_sigma(sigma, of, shape.layout, scratch),
        )?;
        Ok((iterations, theta))
    }

    /// The solve kept in the singlets readied: the start in the head of
    /// the packed block, its width returned, and `h` made diag(H)'s mean
    /// over each spatial configuration, which keeps a singlet one
    /// ([`crate::singlets`]). The penalty is out of it: S² is zero on a
    /// singlet and its diagonal is not, so left in it would part the
    /// preconditioner from the operator by λ/2 an open orbital. Each new
    /// direction is then put back in them before it joins the subspace
    /// ([`Eigensolver::solve_within`]): unkept, rounding's share of the
    /// higher spins costs near twice the iterations
    /// (`docs/measured/casscf.md`, "The CI kept in the singlets").
    ///
    /// `None`, `h` as it was, is the penalty's solve: of a sector with no
    /// tables (no singlet one of a CAS, over 14 open orbitals, or fewer
    /// singlets than the subspace), and from a start one of whose vectors
    /// has ⟨S²⟩ past [`SPIN_SLACK`], a root's own test. That one is of
    /// another spin, which the singlets' pivots would misread.
    ///
    /// Cold, the start is a singlet of each of the k − 1 lowest
    /// configurations and one over them all, `(H̄_ii − σ)⁻¹` at every pivot,
    /// its denominators held at least the k-th configuration's, so that no
    /// one of the k − 1 dominates it.
    fn within_singlets(
        &mut self,
        gpu: &GpuResources,
        of: launch::Sector<'_>,
        mut h: PinnedScratch<'a, f64>,
        start: Option<Part<'_, f64>>,
    ) -> Result<(PinnedScratch<'a, f64>, Option<usize>)> {
        let shape = self.shape;
        let (length, r, k) = (shape.length, shape.roots, shape.k);
        let Some(singlets) = self.singlets.as_mut() else {
            return Ok((h, None));
        };
        singlets.upload(gpu)?;
        let width = if start.is_some() { r } else { k };
        if let Some(roots) = start {
            let packed = &mut part_mut(&mut self.packed, 0, length * r);
            pack(gpu, shape.strings, r, &roots, packed)?;
            self.spin_dots(gpu, of, Of::Start)?;
            let spin_squares = self.spin_squares(gpu)?;
            // A NaN is no singlet's either.
            if !spin_squares.iter().all(|s2| s2.abs() <= SPIN_SLACK) {
                return Ok((h, None));
            }
        }
        let singlets = (self.singlets.as_ref()).expect("the tables just uploaded");
        singlets.host().less_spin_square(&mut h[..length], PENALTY);
        singlets.host().average(&mut h[..length]);
        if start.is_none() {
            let lowest = singlets.host().lowest(&h[..length], k);
            let sigma = h[lowest[0]];
            let floor = (h[lowest[k - 1]] - sigma).max(FLOOR);
            h = turn_read!(gpu.stream().upload(&mut self.shifted, h)?)?;
            let column = &mut self.preconditioner;
            launch::precondition(gpu, length, sigma, floor, &self.shifted, column)?;
            let (mut units, mut dense) = split_at_mut(&mut self.packed, length * (k - 1));
            gpu.stream().zero(&mut units)?;
            for (j, &i) in lowest[..k - 1].iter().enumerate() {
                // Any positive value: the Davidson normalizes its start.
                let to = &mut part_mut(&mut units, length * j + i, 1);
                gpu.stream().copy_device(to, &part(&*column, i, 1))?;
            }
            let to = &mut part_mut(&mut dense, 0, length);
            gpu.stream().copy_device(to, &part(&*column, 0, length))?;
        }
        singlets.put_back(gpu, &mut part_mut(&mut self.packed, 0, length * width))?;
        Ok((h, Some(width)))
    }

    /// The Davidson on H kept in the singlets, from the packed block's
    /// first `width` vectors and the averaged diagonal `h`
    /// ([`Self::within_singlets`]): [`Self::davidson`]'s results. Its σ is
    /// [`Sigma::apply_singlets`]', right on singlets alone: every block it
    /// is given was put back this iteration.
    fn singlets_davidson(
        &mut self,
        held: &mut Held<'_>,
        sigma: &Sigma,
        of: launch::Sector<'_>,
        h: &[f64],
        stop: Stop,
        width: usize,
    ) -> Result<(usize, Vec<f64>)> {
        let Solving {
            shape,
            eigensolver,
            block,
            packed,
            scratch,
            singlets,
            ..
        } = self;
        let (length, r, k) = (shape.length, shape.roots, shape.k);
        let singlets = singlets.as_ref().expect("within_singlets readied them");
        #[expect(
            clippy::disallowed_macros,
            reason = "the roots' values and residuals, 2 nroots doubles"
        )]
        let (mut theta, mut residuals) = (vec![0.0; r], vec![0.0; r]);
        let keep = |gpu: &GpuResources, block: &mut PartMut<'_, f64>| singlets.put_back(gpu, block);
        let over = SingletLayout::new(of.alpha, singlets);
        let within = Within {
            step: "ci solve",
            diagonal: h,
            floor: FLOOR,
            keep: &keep,
            start: part(&*packed, 0, length * width),
            tolerance: stop.residual,
            max_iterations: stop.max_iterations,
        };
        let iterations = eigensolver.solve_within(
            held,
            &within,
            &mut theta,
            &mut residuals,
            &mut part_mut(block, 0, length * k),
            |held: &mut Held<'_>, x: &Part<'_, f64>, y: &mut PartMut<'_, f64>| {
                sigma.apply_singlets(&*held.gpu(GPU0), over, x, y, scratch, |_| 0.0)
            },
        )?;
        Ok((iterations, theta))
    }

    /// `S² X` for the head of `block`, a vector a root, and the dots
    /// `Xᵀ S² X`, whose diagonal is ⟨S²⟩ per vector.
    fn spin_dots(&mut self, gpu: &GpuResources, of: launch::Sector<'_>, block: Of) -> Status {
        let shape = self.shape;
        let (length, r) = (shape.length, shape.roots);
        let x = match block {
            Of::Roots => part(&self.block, 0, length * r),
            Of::Start => part(&self.packed, 0, length * r),
        };
        launch::spin_square(gpu, shape.spin(of, 0.0, 1.0), false, r, &x, &mut self.spin)?;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "Davidson::new refused an n × subspace past an i32, and the roots are within the subspace"
        )]
        let (li, ri) = (length as i32, r as i32);
        gpu.gemm(
            OP_T,
            OP_N,
            ri,
            ri,
            li,
            1.0,
            &x,
            li,
            &self.spin,
            li,
            0.0,
            &mut self.dots,
            ri,
        )
    }

    /// The roots in the full layout, into `vectors`.
    fn full_layout(
        &self,
        gpu: &GpuResources,
        vectors: &mut impl DeviceSliceMut<f64>,
    ) -> Result<()> {
        let shape = self.shape;
        let r = shape.roots;
        let x = part(&self.block, 0, shape.length * r);
        let out = &mut part_mut(vectors, 0, shape.dim * r);
        match shape.layout == Layout::Symmetric {
            true => unpack(gpu, shape.strings, r, &x, out),
            false => gpu.stream().copy_device(out, &x),
        }
    }

    /// ⟨S²⟩ per root, the diagonal of the dots, read on the host.
    fn spin_squares(&mut self, gpu: &GpuResources) -> Result<Vec<f64>> {
        let r = self.shape.roots;
        let h = self
            .h_dots
            .take()
            .expect("the dots' host end is home: no earlier read failed");
        let h = turn_read!(gpu.stream().download(h, &part(&self.dots, 0, r * r))?)?;
        let spin_squares: Vec<f64> = (0..r).map(|j| h[j + r * j]).collect();
        self.h_dots = Some(h);
        Ok(spin_squares)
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
    ) -> Status {
        let shape = self.shape;
        let of = launch::Sector {
            n: shape.n,
            alpha,
            beta,
            symmetric: shape.layout == Layout::Symmetric,
        };
        let k = x.len() / shape.length;
        launch::spin_square(gpu, shape.spin(of, 0.0, 1.0), false, k, x, y)
    }
}

/// The Davidson's operator H̃ X: the sigma, then the penalty added into its
/// output.
fn penalized_sigma(
    sigma: &Sigma,
    of: launch::Sector<'_>,
    layout: Layout,
    scratch: &mut DeviceScratch<'_, f64>,
) -> impl FnMut(&mut Held<'_>, &Part<'_, f64>, &mut PartMut<'_, f64>) -> Status {
    let (alpha, beta) = (of.alpha, of.beta);
    move |held, input, output| {
        let gpu = &*held.gpu(GPU0);
        sigma.apply(gpu, alpha, beta, layout, input, output, scratch)?;
        penalize(gpu, sigma, (alpha, beta), layout, input, output)
    }
}

/// The Davidson's start, after the fixed preconditioner on gpu0, the dense
/// start's column: the caller's `roots`, packed in the symmetric layout,
/// or the seed's lowest elements and that column.
fn first_block<'s>(
    gpu: &GpuResources,
    shape: Shape,
    seed: &'s Seed,
    roots: Option<Part<'s, f64>>,
    shifted: &DeviceScratch<'_, f64>,
    preconditioner: &'s mut DeviceScratch<'_, f64>,
    packed: &'s mut DeviceScratch<'_, f64>,
) -> Result<Start<'s>> {
    let (length, r) = (shape.length, shape.roots);
    launch::precondition(gpu, length, seed.lowest, FLOOR, shifted, preconditioner)?;
    match roots {
        Some(roots) if shape.layout == Layout::Symmetric => {
            let into = &mut part_mut(packed, 0, length * r);
            pack(gpu, shape.strings, r, &roots, into)?;
            Ok(Start::Vectors(part(&*packed, 0, length * r)))
        }
        Some(roots) => Ok(Start::Vectors(roots)),
        None => Ok(Start::Dense(
            &seed.units,
            1.0 / seed.norm.sqrt(),
            part(&*preconditioner, 0, length),
        )),
    }
}

/// The roots of Ritz values `theta` and ⟨S²⟩ `spin_squares`: each energy
/// its Ritz value less the `penalty` the solve was under, and a root off
/// S(S+1) = `target` refused.
fn roots(
    theta: &[f64],
    spin_squares: Vec<f64>,
    penalty: f64,
    target: f64,
    iterations: usize,
) -> Result<Roots> {
    let energies = theta
        .iter()
        .zip(&spin_squares)
        .map(|(t, s2)| t - penalty * (s2 - target))
        .collect();
    if let Some((j, s2)) = spin_squares
        .iter()
        .enumerate()
        .find(|(_, s2)| (*s2 - target).abs() > SPIN_SLACK)
    {
        return Err(Error::numerical(format!(
            "ci solve: root {j} has <S^2> = {s2:.8}, not S(S+1) = {target}: a state of another \
             spin lies below the penalty's reach"
        )));
    }
    Ok(Roots {
        energies,
        spin_squares,
        iterations,
    })
}

/// `y += λ (S² − S(S+1)) x` for the block `x` of whole vectors in
/// `layout` over `alpha` and `beta`, on gpu0's stream: the module's
/// penalty, added after a sigma.
///
/// `alpha` and `beta` are the sector `sigma` is over (over its
/// restricted space when it is over one), and λ and S the solve's own.
/// It leaves a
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
) -> Status {
    let (constant, target) = spin(alpha.n_electrons(), beta.n_electrons());
    let penalty = launch::SpinOperator {
        sector: launch::Sector {
            n: alpha.n_orbitals(),
            alpha,
            beta,
            symmetric: layout == Layout::Symmetric,
        },
        restricted: sigma.over(0, 0).is_some(),
        constant,
        shift: target,
        scale: PENALTY,
    };
    launch::spin_square(gpu, penalty, true, x.len() / sigma.dim(layout), x, y)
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

#[cfg(test)]
mod tests {
    use fb_core::error_handling::Error;
    use fb_core_gpu::budget::Layout as Scratch;

    use super::Solver;
    use crate::sigma::{Layout, SigmaSpans};
    use crate::strings::StringSet;

    /// The sigma's scratch a solve of two roots plans over `n` orbitals, and
    /// the sigma's sizes.
    fn planned(n: usize, na: usize, nb: usize) -> (usize, SigmaSpans) {
        let alpha = StringSet::new(n, na).unwrap();
        let beta = StringSet::new(n, nb).unwrap();
        let (mut device, mut pinned) = (Scratch::new(), Scratch::new());
        let sigma = SigmaSpans::new(&mut device, &alpha, &beta).unwrap();
        let sets = (&alpha, &beta);
        let solver = Solver::new(&mut device, &mut pinned, &sigma, sets, 2, |_| {
            Err(Error::config("no syevd".to_owned()))
        })
        .unwrap();
        assert_eq!(solver.singlets.is_some(), n == 6 && na == nb);
        (solver.scratch.len(), sigma)
    }

    /// A singlet solve plans the pivots' scratch, one string's block in it
    /// for a start of another spin; a triplet's, and a singlet sector too
    /// small to keep to, the whole G's.
    #[test]
    fn each_path_plans_its_own_sigma_scratch() {
        let (scratch, sigma) = planned(6, 3, 3);
        let set = StringSet::new(6, 3).unwrap();
        assert_eq!(scratch, sigma.singlets_scratch_len(set.singlets().unwrap()));
        assert!(scratch < sigma.scratch_len(Layout::Symmetric));
        assert!(scratch >= sigma.block_scratch_len(Layout::Symmetric, 1));
        let (scratch, sigma) = planned(6, 4, 2);
        assert_eq!(scratch, sigma.scratch_len(Layout::Full));
        let (scratch, sigma) = planned(4, 2, 2);
        assert_eq!(scratch, sigma.scratch_len(Layout::Symmetric));
    }
}
