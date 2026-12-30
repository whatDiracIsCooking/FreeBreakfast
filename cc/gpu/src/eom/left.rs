//! Holds the solve for the left vectors of EOM-CCSD (`docs/eom_ccsd.md`, "The
//! left sigma", "The solver"), the `eom_left` step's body.
//!
//! It is `fb-recipes`' nonsymmetric Davidson on gpu0 with the left sigma
//! ([`Sigma`]) as its product, started from the right vectors ([`solve`]),
//! and the left vectors then made biorthonormal to the right ones
//! ([`biorthonormalize`]).
//!
//! **The left sigma** is the Λ iteration's turn
//! ([`crate::ccsd::lambda`]) over every GPU with L in λ's place and the
//! Λ and density phases on their homogeneous switch ([`homogeneous`]): `L A =
//! g(L) − g(0)`, g the Λ residual, since the four terms the switch drops
//! are the energy's, the only ones that do not hold λ. A turn
//! ([`Sigma::apply`]) is
//!
//! 1. on gpu0 L into λ's place, and over more than one GPU L down once,
//!    read before the other GPUs' uploads;
//! 2. the Λ turn's phases on every GPU: Λ2's ladder over the exchanged
//!    `B̃_vv`, the Λ phase's rows, the density phase's ladder part of
//!    Γ̃3, then Λ1's residual by aux batch;
//! 3. on gpu0 the sum, `g = t̄^lad + Ŝ^Λ + P Ŝ^Λ` with g1 beside it, into
//!    σ, then σ2 made exactly symmetric, `½ σ2 + ½ σ2ᵀ`, as the right
//!    sigma's is ([`super::solve`]).
//!
//! What every sigma reads at the amplitudes is set up once
//! ([`Sigma::start`]): h in the orbitals on gpu0, the dress at t1 into the
//! host slabs, F̃ and `B̃_vv` exchanged, and on every GPU `(ia|jb)`, t2,
//! u, the slabs and F̃'s blocks, the Λ iteration's start.
//!
//! **The solve** is the right one's ([`super::solve`]) with this product:
//! the same preconditioner and stopping rule, started from the right
//! vectors R_k themselves (the identity map: with no metric a right vector
//! is the left one of a symmetric A), the roots of least real part. Each
//! left ω is checked against its right one, root by root.
//!
//! **Its layout** is the Λ iteration's ([`crate::ccsd::lambda::layout_of`]
//! with no DIIS ring) and after it on gpu0 the Davidson's, the start and
//! the Ritz vectors with their pinned host end ([`layout_of`]).

#![forbid(unsafe_code)]

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, ForkStream, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_recipes::davidson::{Davidson, Eigensolver, Preconditioner, Start};
use fb_recipes::einsum::{Block, permute};

use super::solve::{FLOOR, Options, differences};
use crate::ccsd::iteration::{Cut, everywhere, home};
use crate::ccsd::lambda::{self, Gpu0, Multipliers, OnGpu, Phases, Tenants, Work};

/// gpu0, where the Davidson runs and σ is summed.
const GPU0: usize = 0;

/// The smallest `|L_k·R_k|`, of unit vectors, a group's elimination
/// takes as its pivot: the reciprocal of the root's condition, past which
/// no residual of the solve's would leave ω meaningful.
const PIVOT: f64 = 1e-8;

/// What the solve and every left sigma read: the cut and the Λ turn's
/// phases on their homogeneous switch ([`homogeneous`]), every orbital's
/// energy, the MO store's three blocks and the converged amplitudes.
pub struct Context<'a> {
    /// The dimensions.
    pub cut: Cut,
    /// The Λ turn's phases, homogeneous.
    pub phases: Phases,
    /// Every orbital's energy, frozen ones first.
    pub eps: &'a [f64],
    /// The MO store's blocks, `[oo, vo, vv]`.
    pub store: [&'a [f64]; 3],
    /// The converged t1, `o × v`.
    pub t1: &'a [f64],
    /// The converged t2, `o × o × v × v`.
    pub t2: &'a [f64],
}

/// The Λ turn's phases within `limit` bytes of each GPU
/// ([`lambda::phases`]), the Λ and the density phases on their
/// homogeneous switch, so the turn's g at L is the left sigma.
///
/// # Errors
/// A phase's refusal of a grant under its least, which the caller's
/// `mem_budget` refuses first.
pub fn homogeneous(cut: &Cut, limit: u64) -> Result<Phases> {
    let p = lambda::phases(cut, limit)?;
    Ok(Phases {
        lambda: p.lambda.homogeneous(),
        density: p.density.homogeneous(),
        ..p
    })
}

/// The solve's scratch: the Λ turn's tenants ([`Tenants`], with no DIIS
/// ring), the Davidson's on gpu0 after them, the start and the Ritz
/// vectors, `n × roots` each, and their one pinned host end.
pub struct Layout {
    /// The Λ turn's tenants, the Davidson's and the rest after them.
    pub tenants: Tenants,
    davidson: Davidson,
    start: Span<f64>,
    vectors: Span<f64>,
    staging: Span<f64>,
}

/// Lays out the left solve's scratch at `cut`, `p`, `roots` and a subspace of
/// `subspace` vectors of `cut.column()` doubles.
///
/// Each GPU's tenants are [`lambda::gpu_of`]'s and gpu0's
/// [`lambda::gpu0_of`]'s of its `tenants`; the Davidson's
/// [`Layout::carve`]'s.
///
/// # Errors
/// `InvalidConfig` naming `[eom] space` for a subspace past the projected
/// problem's device solver, which setup refuses first; `Unsupported` for
/// one past the 32-bit extent of its products, the same.
pub fn layout_of(cut: &Cut, p: &Phases, roots: usize, subspace: usize) -> Result<Layout> {
    let n = cut.column();
    if i32::try_from(n.saturating_mul(subspace)).is_err() {
        return Err(Error::unsupported(format!(
            "[eom] space: the subspace's {subspace} vectors of {n} doubles are past the 32-bit \
             extent the Davidson's products take"
        )));
    }
    let mut t = lambda::layout_of(cut, p, 0);
    let davidson = Davidson::nonsymmetric(&mut t.device, &mut t.pinned, n, roots, subspace)
        .map_err(|e| Error::config(format!("[eom] space: {}", e.message)))?
        .shifted(&mut t.device, &mut t.pinned);
    let start = t.device.span(n * roots);
    let vectors = t.device.span(n * roots);
    let staging = t.pinned.span(n * roots);
    Ok(Layout {
        tenants: t,
        davidson,
        start,
        vectors,
        staging,
    })
}

impl Layout {
    /// The Davidson's, the start's and the Ritz vectors' tenants on gpu0,
    /// carved from `scratch`; the Λ turn's are [`lambda::gpu_of`]'s and
    /// [`lambda::gpu0_of`]'s, from [`layout_of`] at the same arguments.
    #[must_use]
    pub fn carve<'l>(self, scratch: &'l Lease<'_>) -> Solver<'l> {
        Solver {
            davidson: self.davidson.carve(scratch),
            start: scratch.device(GPU0, self.start),
            vectors: scratch.device(GPU0, self.vectors),
            staging: scratch.pinned(GPU0, self.staging),
        }
    }
}

/// The Davidson's tenants on gpu0, carved once ([`Layout::carve`]).
pub struct Solver<'l> {
    davidson: Eigensolver<'l>,
    start: DeviceScratch<'l, f64>,
    vectors: DeviceScratch<'l, f64>,
    staging: PinnedScratch<'l, f64>,
}

/// Holds a left sigma over every GPU at the amplitudes (the module doc, "The
/// left sigma").
///
/// Its fields are the Λ turn's context, the amplitudes, each GPU's tenants
/// and the turn's host buffers. L and σ are on gpu0, one `o² v² + o v` vector
/// each, `[L2, L1]` in the amplitudes' `[t2, t1]` order.
pub struct Sigma<'a, 'l> {
    turn: lambda::Context<'a>,
    t1: &'a [f64],
    t2: &'a [f64],
    on: Vec<OnGpu<'l>>,
    zero: Gpu0<'l>,
    work: &'a mut Work,
}

impl<'a, 'l> Sigma<'a, 'l> {
    /// The sigma at `ctx` over the GPUs whose tenants `on` holds, gpu0
    /// first, each [`lambda::gpu_of`]'s of one [`layout_of`] at `ctx`'s cut
    /// and phases, and gpu0's own `zero`, [`lambda::gpu0_of`]'s; `work`
    /// the Λ turn's host buffers ([`Work`]).
    #[must_use]
    pub fn new(
        ctx: &Context<'a>,
        (on, zero): (Vec<OnGpu<'l>>, Gpu0<'l>),
        work: &'a mut Work,
    ) -> Self {
        Sigma {
            turn: lambda::Context {
                cut: ctx.cut,
                phases: ctx.phases,
                eps: ctx.eps,
                store: ctx.store,
            },
            t1: ctx.t1,
            t2: ctx.t2,
            on,
            zero,
            work,
        }
    }

    /// What every sigma reads at the amplitudes, once, on `held`'s GPUs
    /// with `rings` their ring streams, gpu0 first: h in the orbitals on
    /// gpu0 from the core Hamiltonian `core_h` and the orbitals `c_mo`,
    /// each `n_mo × n_mo` column-major on gpu0; the dress at t1 on every
    /// GPU, F̃ and `B̃_vv` exchanged on the host; and the Λ iteration's
    /// start on every GPU.
    ///
    /// # Errors
    /// A phase's, a copy's or a contraction's failure.
    #[debug_requires(eq!(rings.len(), self.on.len()), "a ring stream a GPU")]
    pub fn start(
        &mut self,
        held: &mut Held<'_>,
        rings: &[&ForkStream],
        (core_h, c_mo): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    ) -> Status {
        let stage = scope!("start");
        let mut gpus = held.all_gpus();
        let work = &mut *self.work;
        (self.turn).h_mo_into(&*gpus[GPU0], (core_h, c_mo), &mut self.zero, work)?;
        (self.turn).dress((&mut gpus, rings), &mut self.on, self.t1, work)?;
        (self.turn).start(
            &mut gpus,
            &mut self.on,
            &mut self.zero,
            work,
            (self.t1, self.t2),
        )?;
        everywhere(stage, &gpus, rings)
    }

    /// `σ = L A` into `sigma` on gpu0 from `l` on gpu0, both `[L2, L1]` in
    /// the amplitudes' `[t2, t1]` layout, `o² v² + o v` doubles, L2 with
    /// the pair symmetry `L_ij^ab = L_ji^ba`: the module doc's turn, after
    /// [`start`](Sigma::start). Every element of `sigma` is written.
    ///
    /// # Errors
    /// A phase's, a copy's or a sum's failure.
    #[debug_requires(
        eq!(l.len(), self.turn.cut.column()) && eq!(sigma.len(), self.turn.cut.column()),
        "L and σ are o² v² + o v"
    )]
    pub fn apply(
        &mut self,
        held: &mut Held<'_>,
        rings: &[&ForkStream],
        l: &impl DeviceSlice<f64>,
        sigma: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let c = self.turn.cut;
        let (o, v, l2, column) = (c.o, c.v, c.l2(), c.column());
        let mut gpus = held.all_gpus();
        // L into λ's place on gpu0, and down for every other GPU's upload;
        // gpu0's result's host end is free until the sum.
        let host = {
            let gpu = &*gpus[GPU0];
            gpu.stream().copy_device(&mut self.on[GPU0].lam, l)?;
            if gpus.len() > 1 {
                let down = gpu.stream().download(home(&mut self.on[GPU0].h_out)?, l)?;
                Some(turn_read!(down)?)
            } else {
                None
            }
        };
        let (l1, l2_host): (&[f64], &[f64]) = match &host {
            Some(h) => (&h[l2..column], &h[..l2]),
            None => (&[], &[]),
        };
        let work = &mut *self.work;
        let lambda = Multipliers {
            first: false,
            l1,
            l2: l2_host,
        };
        (self.turn).turn(
            &mut gpus,
            rings,
            &mut self.on,
            &mut self.zero,
            work,
            &lambda,
        )?;
        if let Some(h) = host {
            self.on[GPU0].h_out = Some(h);
        }
        let gpu = &*gpus[GPU0];
        let up = (self.turn).sum(
            gpu,
            &mut self.on,
            &mut self.zero,
            (&work.slices[..], &work.g1[..]),
        )?;
        if let Some(up) = up {
            self.zero.h_g1 = Some(turn_read!(up)?);
        }
        // σ, its doubles exactly symmetric: ½ σ2 + ½ σ2ᵀ, the same sum each
        // way; the extrapolation's buffer, free past the sum, the transpose.
        let stage = scope!("symmetric");
        gpu.stream().copy_device(sigma, &self.zero.omega)?;
        let whole = Block::whole(&[o, o, v, v]);
        let swapped = whole.permuted(&[1, 0, 3, 2]);
        let mut swap = part_mut(&mut self.zero.star, 0, l2);
        let g2 = part(&self.zero.omega, 0, l2);
        permute(gpu, 1.0, (&g2, &swapped), 0.0, (&mut swap, &whole))?;
        permute(
            gpu,
            0.5,
            (&swap, &whole),
            0.5,
            (&mut part_mut(sigma, 0, l2), &whole),
        )?;
        stage.end([gpu.stream()])
    }
}

/// Runs the left solve at `ctx` and returns its iterations.
///
/// It is the left sigma's start, the Davidson over its turn from the right
/// vectors, `right`'s `r1` (`roots × o × v`) and `r2` (`roots × o × o × v ×
/// v`), and the Ritz vectors down into `l1` and `l2` in the same layouts, ω
/// ascending into `omega` and each root's residual norm into `residuals`,
/// `roots` their length; `diagonal` takes the preconditioner's d, `o² v² + o
/// v`. `held` holds every GPU, `rings` their ring streams and `gpus` their
/// tenants, gpu0 first, with gpu0's own `zero` and the Davidson's `solver`,
/// all of one [`layout_of`] at `ctx`'s cut and phases; `work` the Λ turn's
/// host buffers; `core_h` and `c_mo` as [`Sigma::start`] reads them.
///
/// # Errors
/// A phase's, a copy's or the solve's failure, its statuses among them (a
/// complex pair, the kernel's flag, `MaxIterationsExceeded`); `Numerical`
/// naming the root whose left ω is off its right one, `right`'s `omega`,
/// by more than `10 × options.tolerance`.
#[debug_requires(!rings.is_empty(), "the solve runs on a device")]
#[debug_requires(eq!(gpus.len(), rings.len()), "a GPU's tenants a GPU")]
#[debug_requires(
    eq!(diagonal.len(), ctx.cut.column())
        && eq!(right.0.len(), omega.len())
        && eq!(right.1.len(), omega.len() * ctx.cut.o * ctx.cut.v)
        && eq!(right.2.len(), omega.len() * ctx.cut.l2())
        && eq!(l1.len(), right.1.len())
        && eq!(l2.len(), right.2.len()),
    "d is a vector's, ω, R1, R2, L1 and L2 a root's each"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the solve's GPUs, tenants, host buffers, h's operands, start, results and stopping rule"
)]
pub fn solve(
    ctx: &Context<'_>,
    held: &mut Held<'_>,
    rings: &[&ForkStream],
    (gpus, zero, solver): (Vec<OnGpu<'_>>, Gpu0<'_>, Solver<'_>),
    work: &mut Work,
    (core_h, c_mo): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    diagonal: &mut [f64],
    right: (&[f64], &[f64], &[f64]),
    (omega, residuals): (&mut [f64], &mut [f64]),
    (l1, l2): (&mut [f64], &mut [f64]),
    options: &Options,
) -> Result<usize> {
    let cut = ctx.cut;
    let (n, ov, len2, roots) = (cut.column(), cut.o * cut.v, cut.l2(), omega.len());
    let (right_omega, r1, r2) = right;
    differences(&cut, ctx.eps, diagonal);
    let Solver {
        davidson: mut solver,
        mut start,
        mut vectors,
        mut staging,
    } = solver;
    // The right vectors up as the start, `[R2, R1]` a column.
    for (k, column) in staging.chunks_exact_mut(n).enumerate() {
        column[..len2].copy_from_slice(&r2[k * len2..][..len2]);
        column[len2..].copy_from_slice(&r1[k * ov..][..ov]);
    }
    let up = held.gpu(GPU0).stream().upload(&mut start, staging)?;
    let staging = turn_read!(up)?;
    let mut sigma = Sigma::new(ctx, (gpus, zero), work);
    sigma.start(held, rings, (core_h, c_mo))?;
    let iterations = solver.solve_nonsymmetric(
        held,
        "eom_left",
        Preconditioner::Shifted(diagonal, FLOOR),
        Start::Vectors(part(&start, 0, n * roots)),
        (options.tolerance, options.max_iterations),
        (omega, residuals),
        &mut vectors,
        |held, input, output| {
            for j in 0..input.len() / n {
                let l = part(input, j * n, n);
                let mut s = part_mut(output, j * n, n);
                sigma.apply(held, rings, &l, &mut s)?;
            }
            Ok(())
        },
    )?;
    // The vectors down, after the solve's last enqueue.
    let h = turn_read!(held.gpu(GPU0).stream().download(staging, &vectors)?)?;
    for (k, column) in h.chunks_exact(n).enumerate() {
        l2[k * len2..][..len2].copy_from_slice(&column[..len2]);
        l1[k * ov..][..ov].copy_from_slice(&column[len2..]);
    }
    let window = 10.0 * options.tolerance;
    for (k, (left, right)) in omega.iter().zip(right_omega).enumerate() {
        let off = (left - right).abs();
        if off.is_nan() || off > window {
            return Err(Error::numerical(format!(
                "eom_left: root {}: the left omega {left:.12} is off the right one {right:.12} \
                 by {off:.1e} hartree, past 10 × [eom] tolerance = {window:.1e}",
                k + 1
            )));
        }
    }
    Ok(iterations)
}

/// Every root's right and left vectors, a root's `ov` singles and `len2`
/// doubles each.
struct Vectors<'a> {
    /// A root's singles, `o v`.
    ov: usize,
    /// A root's doubles, `o² v²`.
    len2: usize,
    /// The right singles.
    r1: &'a [f64],
    /// The right doubles.
    r2: &'a [f64],
    /// The left singles.
    l1: &'a [f64],
    /// The left doubles.
    l2: &'a [f64],
}

impl Vectors<'_> {
    /// `L_j·R_k` over every element, the pairing (`docs/eom_ccsd.md`, "The
    /// decisions"), of root `j`'s left vector and root `k`'s right one.
    fn pairing(&self, j: usize, k: usize) -> f64 {
        let (ov, len2) = (self.ov, self.len2);
        let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).fold(0.0, |s, (a, b)| s + a * b);
        dot(&self.l1[j * ov..][..ov], &self.r1[k * ov..][..ov])
            + dot(&self.l2[j * len2..][..len2], &self.r2[k * len2..][..len2])
    }
}

/// One step of a group's elimination: `f` times root `src` taken from root
/// `dst`, `dst ≠ src`.
#[derive(Clone, Copy)]
struct Step {
    /// The root written.
    dst: usize,
    /// The root read.
    src: usize,
    /// The multiple of `src` subtracted.
    f: f64,
}

/// Root `step.dst`'s slice of `x`, `len` doubles a root, less `step.f`
/// times root `step.src`'s.
fn subtract(x: &mut [f64], len: usize, step: Step) {
    let Step { dst, src, f } = step;
    let (lo, hi) = x.split_at_mut(dst.max(src) * len);
    let (to, from) = if dst < src {
        (&mut lo[dst * len..][..len], &hi[..len])
    } else {
        (&mut hi[..len], &lo[src * len..][..len])
    };
    for (t, s) in to.iter_mut().zip(from) {
        *t -= f * s;
    }
}

/// Makes the left vectors `l1` and `l2` biorthonormal to the right ones `r1`
/// and `r2` (`docs/eom_ccsd.md`, "The moments and the strength").
///
/// The vectors are each `roots × o × v` and `roots × o × o × v × v` at `cut`:
/// over each degenerate group of roots, consecutive ω, ascending, each within
/// `window` of the one before, the group's left vectors replaced by `O⁻¹ L`,
/// O the group's pairings `L_j·R_k`, by elimination with no pivoting, so
/// `L_k·R_k = 1` and the group's other pairings vanish; a group of one is
/// scaled. Every pairing `L_j·R_k` after it into `overlaps`, `roots × roots`
/// row-major by j, and the largest `|L_j·R_k|`, j ≠ k, returned; zero for one
/// root.
///
/// ```
/// use fb_cc::ccsd::iteration::Cut;
/// use fb_cc::eom::left::biorthonormalize;
///
/// // One active occupied and two virtual orbitals: o v = 2, o² v² = 4.
/// let cut = Cut::extents(4, (0, 1, 2)).unwrap();
/// let (r1, r2) = ([1.0, 0.0, 0.0, 1.0], [0.0; 8]);
/// let (mut l1, mut l2) = ([2.0, 1.0, 1.0, 4.0], [0.0; 8]);
/// let mut overlaps = [0.0; 4];
/// let omega = [0.3, 0.3];
/// let largest =
///     biorthonormalize(&cut, (&omega, 1e-8), (&r1, &r2), (&mut l1, &mut l2), &mut overlaps)
///         .unwrap();
/// assert!(largest < 1e-15);
/// assert!((overlaps[0] - 1.0).abs() < 1e-15 && (overlaps[3] - 1.0).abs() < 1e-15);
/// ```
///
/// # Errors
/// `Numerical` naming the root whose pivot, its left vector's pairing
/// with its right one once the group's earlier roots are eliminated, is
/// under 1e-8 in magnitude: of unit vectors the reciprocal of a condition
/// no residual of the solve's would survive.
#[debug_requires(
    eq!(r1.len(), omega.len() * cut.o * cut.v)
        && eq!(r2.len(), omega.len() * cut.l2())
        && eq!(l1.len(), r1.len())
        && eq!(l2.len(), r2.len())
        && eq!(overlaps.len(), omega.len() * omega.len()),
    "R1, R2, L1 and L2 a root's each, the overlaps roots × roots"
)]
pub fn biorthonormalize(
    cut: &Cut,
    (omega, window): (&[f64], f64),
    (r1, r2): (&[f64], &[f64]),
    (l1, l2): (&mut [f64], &mut [f64]),
    overlaps: &mut [f64],
) -> Result<f64> {
    let (ov, len2, roots) = (cut.o * cut.v, cut.l2(), omega.len());
    let at = |j: usize, k: usize| j * roots + k;
    let mut first = 0;
    while first < roots {
        let mut end = first + 1;
        while end < roots && omega[end] - omega[end - 1] <= window {
            end += 1;
        }
        // The group's pairings into its block of `overlaps`, which the
        // elimination reduces to U in place.
        let group = Vectors {
            ov,
            len2,
            r1,
            r2,
            l1: &*l1,
            l2: &*l2,
        };
        for j in first..end {
            for k in first..end {
                overlaps[at(j, k)] = group.pairing(j, k);
            }
        }
        for p in first..end {
            let pivot = overlaps[at(p, p)];
            if pivot.is_nan() || pivot.abs() < PIVOT {
                return Err(Error::numerical(format!(
                    "eom_left: root {}: its left vector pairs with its right one to {pivot:.1e}, \
                     under {PIVOT:.0e}: the root is too ill-conditioned to biorthonormalise",
                    p + 1
                )));
            }
            for r in p + 1..end {
                let f = overlaps[at(r, p)] / pivot;
                for q in p..end {
                    overlaps[at(r, q)] -= f * overlaps[at(p, q)];
                }
                let step = Step { dst: r, src: p, f };
                subtract(l1, ov, step);
                subtract(l2, len2, step);
            }
        }
        for p in (first..end).rev() {
            for q in p + 1..end {
                let step = Step {
                    dst: p,
                    src: q,
                    f: overlaps[at(p, q)],
                };
                subtract(l1, ov, step);
                subtract(l2, len2, step);
            }
            let scale = 1.0 / overlaps[at(p, p)];
            l1[p * ov..][..ov].iter_mut().for_each(|x| *x *= scale);
            l2[p * len2..][..len2].iter_mut().for_each(|x| *x *= scale);
        }
        first = end;
    }
    let all = Vectors {
        ov,
        len2,
        r1,
        r2,
        l1: &*l1,
        l2: &*l2,
    };
    let mut largest = 0.0_f64;
    for j in 0..roots {
        for k in 0..roots {
            let x = all.pairing(j, k);
            overlaps[at(j, k)] = x;
            if j != k {
                largest = largest.max(x.abs());
            }
        }
    }
    Ok(largest)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One active occupied and two virtual orbitals.
    fn cut() -> Cut {
        Cut::extents(4, (0, 1, 2)).unwrap()
    }

    /// A root apart and a degenerate group of two: each group's pairings
    /// the identity after it, and the largest pairing across the groups
    /// the one returned.
    #[test]
    fn a_group_is_made_biorthonormal_and_a_lone_root_scaled() {
        let c = cut();
        let omega = [0.1, 0.5, 0.5];
        let r1 = [1.0, 0.0, 0.2, 0.9, 0.0, 0.3];
        let r2 = [0.1, 0.0, 0.0, 0.1, 0.0, 0.2, 0.2, 0.0, 0.3, 0.0, 0.0, 0.3];
        let mut l1 = [2.0, 0.5, 0.4, 1.0, 0.5, 0.7];
        let mut l2 = [0.1, 0.1, 0.1, 0.1, 0.0, 0.2, 0.2, 0.0, 0.1, 0.0, 0.0, 0.5];
        let mut overlaps = [0.0; 9];
        let largest = biorthonormalize(
            &c,
            (&omega, 1e-8),
            (&r1, &r2),
            (&mut l1, &mut l2),
            &mut overlaps,
        )
        .unwrap();
        for k in 0..3 {
            assert!((overlaps[k * 3 + k] - 1.0).abs() < 1e-14, "{overlaps:?}");
        }
        assert!(overlaps[5].abs() < 1e-14 && overlaps[7].abs() < 1e-14);
        let across = [overlaps[1], overlaps[2], overlaps[3], overlaps[6]];
        let want = across.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        assert!(want > 0.0);
        assert_eq!(largest, want);
    }

    /// A root whose left vector is orthogonal to its right one is refused,
    /// naming it.
    #[test]
    fn an_orthogonal_pair_is_refused_naming_its_root() {
        let c = cut();
        let (r1, r2) = ([1.0, 0.0], [0.0; 4]);
        let (mut l1, mut l2) = ([0.0, 1.0], [0.0; 4]);
        let mut overlaps = [0.0; 1];
        let error = biorthonormalize(
            &c,
            (&[0.3], 1e-8),
            (&r1, &r2),
            (&mut l1, &mut l2),
            &mut overlaps,
        )
        .unwrap_err();
        assert!(error.message.contains("root 1"), "{}", error.message);
    }
}
