//! The EOM-CCSD solve (`docs/eom_ccsd.md`, "The solver"), the `eom`
//! step's body, moved from `fb-steps`' `eom/solve.rs` with the right
//! sigma's turn, `eom/right.rs` (#3676): `fb-recipes`' nonsymmetric
//! Davidson on gpu0 with the right sigma ([`Sigma`]) as its product,
//! after the sigma's start at the converged amplitudes ([`solve`]).
//!
//! - **The start**: `roots` singles unit vectors at the smallest `ε_a −
//!   ε_i`, ties by index in (a, i) order.
//! - **The preconditioner**: Davidson's own, `(d − θ)⁻¹ r` at each root's
//!   Ritz value θ, d the orbital-energy differences, `ε_a + ε_b − ε_i −
//!   ε_j` on the doubles and `ε_a − ε_i` on the singles, in the vector's
//!   `[R2, R1]` layout; the page's `r / (θ − d)` but for a sign the
//!   orthonormalisation drops.
//! - **The collapse** at the subspace's bound, `space × roots`.
//! - **σ2 made exactly symmetric**, `½ σ2 + ½ σ2ᵀ` after each sigma,
//!   `ᵀ` exchanging (i, a) with (j, b), the same sum both ways round. A
//!   maps the symmetric doubles to themselves, but the turn's σ2 is
//!   symmetric only to its rounding; the solve's own arithmetic keeps a
//!   symmetric vector's pairs equal, so with an exact σ2 no antisymmetric
//!   direction enters the subspace. Without it they grew there: such a
//!   direction has `vᵀ A v` near 0, the least real part, so formaldehyde
//!   (`h2co_ccpvdz_fc`) stalled at a residual of 2e-8 at 1e-9 and, given
//!   more iterations, converged a complex pair at 1e-11 Eh.
//!
//! **The right sigma** ([`Sigma`], `docs/eom_ccsd.md`, "The right sigma",
//! "The phases"): one application `σ = A R` over every GPU at the
//! converged amplitudes, laid out as the CCSD iteration's turn is
//! ([`crate::ccsd::iteration`]): task `p` of a fixed order GPU `p mod
//! n`'s, every GPU under every GPU's lock, within the grant its
//! [`Phases`] are cut from. A turn ([`Sigma::apply`]) is
//!
//! 1. on gpu0 Φᴿ from `(ia|jb)` and R2, and R and Φᴿ down;
//! 2. the first-order dress at t1 and R1 on every GPU, its batches dealt,
//!    `B̃ˣ_oo`, `B̃ˣ_vo` and `B̃ˣ_vv` into the host slabs, `B̃ˣ_vv` onto
//!    every GPU instead where [held](Phases::held), then F̃ˣ on the host;
//! 3. on every GPU, F̃ˣ's blocks with Φᴿ (`F′ˣ = F̃ˣ ∓ Φᴿ`), `B̃ˣ_oo` and
//!    `B̃ˣ_vo` up, and R2 on every other GPU than gpu0; the ladder's term,
//!    each task's tile of `B̃_vv` at R2 and then the mixed tile of `B̃ˣ_vv`
//!    and `B̃_vv` at t2 into one slice; the right phase by occupied block;
//!    gpu0's ladder share straight into σ and its rows kept, every other
//!    GPU's slices and rows down;
//! 4. on gpu0 the other GPUs' slices and rows up and placed by task, and
//!    `σ2 = σ^lad + Ŝˣ + P Ŝˣ` and σ1 by the permute-add.
//!
//! Its interface is the nonsymmetric Davidson's product: R on gpu0 as one
//! `o² v² + o v` vector, `[R2, R1]` in the amplitudes' `[t2, t1]` order,
//! in, and σ on gpu0 in the same layout out. What every sigma reads at
//! the amplitudes is set up once ([`Sigma::start`]): the dress at t1 into
//! the host slabs and F̃, and on every GPU t2, u, `(ia|jb)`, the slabs at
//! t, `B̃_vv` where held, and F′, Φ formed on gpu0.
//!
//! **The host waits** are the CCSD turn's: R and Φᴿ down from gpu0 once
//! a sigma, read before the dress, which takes R1, and before the other
//! GPUs' R2 goes up; each other GPU's slices and rows down and every
//! GPU's uploads, read after its last enqueue; and on gpu0 the other
//! GPUs' slices and rows up, read before their pinned ends are reused.
//! The phases' rings wait on their own copies inside them; the Ritz
//! vectors come down once, after the solve's last enqueue.
//!
//! **Its layout** is beside it: [`Phases`], the sigma's three phases cut
//! from one grant, with its least; [`tenants`], the sigma's scratch on
//! every GPU, which a caller's lease carves ([`Tenants::carve`],
//! [`Tenants::carve_gpu0`]);
//! [`Work`], its host buffers; and [`layout`], the sigma's tenants and on
//! gpu0 after them the Davidson's, the Ritz vectors with their pinned
//! host end and σ2's transpose, carved into a [`Solver`]. The `eom` step
//! of `fb-steps` declares them in its `mem_budget`, carves its lease and
//! calls [`solve`].

#![forbid(unsafe_code)]

mod cut;
mod sigma;

pub use cut::{Gpu0, OnGpu, Phases, Tenants, Work, tenants};
pub use sigma::Sigma;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, ForkStream, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_recipes::davidson::{Davidson, Eigensolver, Preconditioner, Start};
use fb_recipes::einsum::{Block, permute};

use crate::ccsd::iteration::Cut;

/// gpu0, where the Davidson runs and σ is summed.
const GPU0: usize = 0;

/// The shifted preconditioner's floor: a denominator `d − θ` under it in
/// magnitude is held at it, its sign kept, as the recipes' and the
/// CASSCF's are.
pub(crate) const FLOOR: f64 = 1e-8;

/// What the solve and every sigma read: the cut and the sigma's phases,
/// every orbital's energy, the MO store's three blocks and the converged
/// amplitudes.
pub struct Context<'a> {
    /// The dimensions.
    pub cut: Cut,
    /// The sigma's three phases cut from the grant.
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

/// The solve's stopping rule (`[eom]`'s `tolerance` and `max_iterations`).
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// The bar on each root's residual 2-norm at `‖R‖ = 1`.
    pub tolerance: f64,
    /// The Davidson iterations before the solve is an error.
    pub max_iterations: usize,
}

/// The solve's scratch: the sigma's tenants ([`Tenants`], its `device` and
/// `pinned` layouts holding gpu0's whole), the Davidson's on gpu0 after
/// them, the Ritz vectors, `n × roots`, with their pinned host end, and
/// σ2's transpose, `o² v²`.
pub struct Layout {
    /// The sigma's tenants, the Davidson's and the rest after them.
    pub tenants: Tenants,
    davidson: Davidson,
    vectors: Span<f64>,
    staging: Span<f64>,
    swap: Span<f64>,
}

/// The layout at `cut`, `p`, `roots` and a subspace of `subspace` vectors
/// of `cut.column()` doubles.
///
/// # Errors
/// `InvalidConfig` naming `[eom] space` for a subspace past the projected
/// problem's device solver, which setup refuses first; `Unsupported` for
/// one past the 32-bit extent of its products, the same.
pub fn layout(cut: &Cut, p: &Phases, roots: usize, subspace: usize) -> Result<Layout> {
    let n = cut.column();
    if i32::try_from(n.saturating_mul(subspace)).is_err() {
        return Err(Error::unsupported(format!(
            "[eom] space: the subspace's {subspace} vectors of {n} doubles are past the 32-bit \
             extent the Davidson's products take"
        )));
    }
    let mut t = tenants(cut, p);
    let davidson = Davidson::nonsymmetric(&mut t.device, &mut t.pinned, n, roots, subspace)
        .map_err(|e| Error::config(format!("[eom] space: {}", e.message)))?
        .shifted(&mut t.device, &mut t.pinned);
    let vectors = t.device.span(n * roots);
    let staging = t.pinned.span(n * roots);
    let swap = t.device.span(cut.l2());
    Ok(Layout {
        tenants: t,
        davidson,
        vectors,
        staging,
        swap,
    })
}

impl Layout {
    /// The Davidson's, the Ritz vectors' and σ2's transpose's tenants on
    /// gpu0, carved from `scratch`; the sigma's are [`Tenants::carve`]'s
    /// and [`Tenants::carve_gpu0`]'s, from [`tenants`] at the same cut and
    /// phases.
    #[must_use]
    pub fn carve<'l>(self, scratch: &'l Lease<'_>) -> Solver<'l> {
        Solver {
            davidson: self.davidson.carve(scratch),
            vectors: scratch.device(GPU0, self.vectors),
            staging: scratch.pinned(GPU0, self.staging),
            swap: scratch.device(GPU0, self.swap),
        }
    }
}

/// The Davidson's tenants on gpu0, carved once ([`Layout::carve`]).
pub struct Solver<'l> {
    davidson: Eigensolver<'l>,
    vectors: DeviceScratch<'l, f64>,
    staging: PinnedScratch<'l, f64>,
    swap: DeviceScratch<'l, f64>,
}

/// The `roots` singles' indices in the `[R2, R1]` vector at the smallest
/// `ε_a − ε_i`, ascending, ties in (a, i) order: `eps` every orbital's
/// energy, the frozen ones first.
fn units(cut: &Cut, eps: &[f64], roots: usize) -> Vec<usize> {
    let (f, o, v, l2) = (cut.f, cut.o, cut.v, cut.l2());
    let key = |(a, i): (usize, usize)| (eps[f + o + a] - eps[f + i], a, i);
    let mut chosen: Vec<(usize, usize)> = Vec::new();
    for _ in 0..roots {
        let next = (0..v)
            .flat_map(|a| (0..o).map(move |i| (a, i)))
            .filter(|ai| !chosen.contains(ai))
            .min_by(|&x, &y| {
                let (kx, ky) = (key(x), key(y));
                kx.0.total_cmp(&ky.0).then((kx.1, kx.2).cmp(&(ky.1, ky.2)))
            });
        // In range: setup holds roots at most o v.
        chosen.extend(next);
    }
    chosen.into_iter().map(|(a, i)| l2 + i * v + a).collect()
}

/// The orbital-energy differences d into `d`, the `[R2, R1]` layout.
pub(crate) fn differences(cut: &Cut, eps: &[f64], d: &mut [f64]) {
    let (f, o, v, l2) = (cut.f, cut.o, cut.v, cut.l2());
    let (occ, vir) = (&eps[f..f + o], &eps[f + o..f + o + v]);
    let (doubles, singles) = d.split_at_mut(l2);
    for (ij, row) in doubles.chunks_exact_mut(v * v).enumerate() {
        let eij = occ[ij / o] + occ[ij % o];
        for (ab, x) in row.iter_mut().enumerate() {
            *x = vir[ab / v] + vir[ab % v] - eij;
        }
    }
    for (ia, x) in singles.iter_mut().enumerate() {
        *x = vir[ia % v] - occ[ia / v];
    }
}

/// The solve at `ctx`: the sigma's start, the Davidson over its turn,
/// and the Ritz vectors down into `r1` (`roots × o × v`) and `r2` (`roots
/// × o × o × v × v`), ω ascending into `omega` and each root's residual
/// norm into `residuals`, `roots` their length; `diagonal` takes the
/// preconditioner's d, `o² v² + o v`. `held` holds every GPU, `rings`
/// their ring streams and `gpus` their tenants, gpu0 first, with gpu0's
/// own `zero` and the Davidson's `solver`, all of one [`layout`] at `ctx`'s
/// cut and phases; `work` the sigma's host buffers. Its iterations.
///
/// # Errors
/// A phase's, a copy's or the solve's failure, its statuses among them (a
/// complex pair, the kernel's flag, `MaxIterationsExceeded`).
#[debug_requires(!rings.is_empty(), "the solve runs on a device")]
#[debug_requires(eq!(gpus.len(), rings.len()), "a GPU's tenants a GPU")]
#[debug_requires(
    eq!(diagonal.len(), ctx.cut.column())
        && eq!(r1.len(), omega.len() * ctx.cut.o * ctx.cut.v)
        && eq!(r2.len(), omega.len() * ctx.cut.l2()),
    "d is a vector's, R1 and R2 a root's each"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the solve's GPUs, tenants, host buffers, results and stopping rule"
)]
pub fn solve(
    ctx: &Context<'_>,
    held: &mut Held<'_>,
    rings: &[&ForkStream],
    (gpus, zero, solver): (Vec<OnGpu<'_>>, Gpu0<'_>, Solver<'_>),
    work: &mut Work,
    diagonal: &mut [f64],
    (omega, residuals): (&mut [f64], &mut [f64]),
    (r1, r2): (&mut [f64], &mut [f64]),
    options: &Options,
) -> Result<usize> {
    let cut = ctx.cut;
    let n = cut.column();
    differences(&cut, ctx.eps, diagonal);
    let units = units(&cut, ctx.eps, omega.len());
    let Solver {
        davidson: mut solver,
        mut vectors,
        staging,
        mut swap,
    } = solver;
    let mut sigma = Sigma::new(ctx, (gpus, zero), work);
    sigma.start(held, rings)?;
    let (o, v, l2) = (cut.o, cut.v, cut.l2());
    let whole = Block::whole(&[o, o, v, v]);
    let swapped = whole.permuted(&[1, 0, 3, 2]);
    let iterations = solver.solve_nonsymmetric(
        held,
        "eom",
        Preconditioner::Shifted(diagonal, FLOOR),
        Start::Units(&units, None),
        (options.tolerance, options.max_iterations),
        (omega, residuals),
        &mut vectors,
        |held, input, output| {
            for j in 0..input.len() / n {
                let r = part(input, j * n, n);
                let mut s = part_mut(output, j * n, n);
                sigma.apply(held, rings, &r, &mut s)?;
                // σ2 exactly symmetric: ½ σ2 + ½ σ2ᵀ, the same sum each way.
                let gpu = held.gpu(GPU0);
                permute(
                    gpu,
                    1.0,
                    (&part(&s, 0, l2), &swapped),
                    0.0,
                    (&mut swap, &whole),
                )?;
                permute(
                    gpu,
                    0.5,
                    (&swap, &whole),
                    0.5,
                    (&mut part_mut(&mut s, 0, l2), &whole),
                )?;
            }
            Ok(())
        },
    )?;
    // The vectors down, after the solve's last enqueue.
    let h = turn_read!(held.gpu(GPU0).stream().download(staging, &vectors)?)?;
    let ov = o * v;
    for (k, column) in h.chunks_exact(n).enumerate() {
        r2[k * l2..][..l2].copy_from_slice(&column[..l2]);
        r1[k * ov..][..ov].copy_from_slice(&column[l2..]);
    }
    Ok(iterations)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One frozen, two active occupied and three virtual orbitals.
    fn cut() -> Cut {
        Cut::extents(4, (1, 2, 3)).unwrap()
    }

    /// The start is the singles at the smallest `ε_a − ε_i`, ascending,
    /// a tie in (a, i) order, each at its index after the doubles.
    #[test]
    fn the_start_is_the_smallest_singles_ties_by_a_then_i() {
        let c = cut();
        // ε_a − ε_i: (a0, i0) 2, (a0, i1) 1, (a1, i0) 3, (a1, i1) 2,
        // (a2, i0) 4, (a2, i1) 3.
        let eps = [-9.0, -1.0, 0.0, 1.0, 2.0, 3.0];
        let at = |a: usize, i: usize| c.l2() + i * c.v + a;
        let want = [at(0, 1), at(0, 0), at(1, 1), at(1, 0)];
        assert_eq!(units(&c, &eps, 4), want);
    }

    /// The preconditioner's d is `ε_a + ε_b − ε_i − ε_j` at `t2`'s
    /// `[i, j, a, b]` and `ε_a − ε_i` at the singles' `[i, a]`, the frozen
    /// orbital's energy read by none.
    #[test]
    fn the_differences_are_in_the_vectors_layout() {
        let c = cut();
        let eps = [-9.0, -1.0, -0.5, 1.0, 2.0, 4.0];
        let mut d = [0.0; 3 * 3 * 2 * 2 + 2 * 3];
        differences(&c, &eps, &mut d);
        let (occ, vir) = (&eps[1..3], &eps[3..]);
        for (i, j, a, b) in (0..2).flat_map(|i| {
            (0..2).flat_map(move |j| (0..3).flat_map(move |a| (0..3).map(move |b| (i, j, a, b))))
        }) {
            let at = ((i * 2 + j) * 3 + a) * 3 + b;
            assert_eq!(d[at], vir[a] + vir[b] - occ[i] - occ[j]);
        }
        for (i, a) in (0..2).flat_map(|i| (0..3).map(move |a| (i, a))) {
            assert_eq!(d[c.l2() + i * 3 + a], vir[a] - occ[i]);
        }
    }
}
