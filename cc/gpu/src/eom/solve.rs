//! Holds the EOM-CCSD solve (`docs/eom_ccsd.md`, "The solver"), the `eom`
//! step's body.
//!
//! It is `fb-recipes`' nonsymmetric Davidson on gpu0 with the right sigma
//! ([`Sigma`]) as its product, after the sigma's start at the converged
//! amplitudes ([`solve`]).
//!
//! - **The start**: `roots` singles unit vectors at the smallest `ε_a −
//!   ε_i`, ties by index in (a, i) order.
//! - **The preconditioner**: Davidson's own, `(d − θ)⁻¹ r` at each root's
//!   Ritz value θ, d the orbital-energy differences, `ε_a + ε_b − ε_i −
//!   ε_j` on the doubles and `ε_a − ε_i` on the singles, in the vector's
//!   `[R2, R1]` layout; the page's `r / (θ − d)` but for a sign the
//!   orthonormalisation drops.
//! - **The collapse** at the subspace's bound, `space × roots`.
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
//!    `σ2 = X + P X`, `X = ½ σ^lad + Ŝˣ`, exactly symmetric
//!    ([`RightPhase::sum`](crate::eom::right::RightPhase::sum)), and σ1.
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
pub mod zeta;

use contracts::debug_requires;
pub use cut::{Gpu0, OnGpu, Phases, Tenants, Work, tenants};
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, ForkStream, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_recipes::davidson::{Davidson, Eigensolver, Preconditioner, Start};
pub use sigma::Sigma;

use crate::ccsd::Vector;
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
/// them, and the Ritz vectors, `n × roots`, with their pinned host end.
pub struct Layout {
    /// The sigma's tenants, the Davidson's and the rest after them.
    pub tenants: Tenants,
    davidson: Davidson,
    vectors: Span<f64>,
    staging: Span<f64>,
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
    Ok(Layout {
        tenants: t,
        davidson,
        vectors,
        staging,
    })
}

impl Layout {
    /// The Davidson's and the Ritz vectors' tenants on gpu0, carved from
    /// `scratch`; the sigma's are [`Tenants::carve`]'s and
    /// [`Tenants::carve_gpu0`]'s, from [`tenants`] at the same cut and
    /// phases.
    #[must_use]
    pub fn carve<'l>(self, scratch: &'l Lease<'_>) -> Solver<'l> {
        Solver {
            davidson: self.davidson.carve(scratch),
            vectors: scratch.device(GPU0, self.vectors),
            staging: scratch.pinned(GPU0, self.staging),
        }
    }
}

/// The Davidson's tenants on gpu0, carved once ([`Layout::carve`]).
pub struct Solver<'l> {
    davidson: Eigensolver<'l>,
    vectors: DeviceScratch<'l, f64>,
    staging: PinnedScratch<'l, f64>,
}

/// The solve's scratch, all of one [`layout`] at the context's cut and
/// phases, and its host buffers.
pub struct Scratch<'a, 'l> {
    /// Every GPU's tenants of the sigma, gpu0 first.
    pub gpus: Vec<OnGpu<'l>>,
    /// gpu0's own tenants of the sigma.
    pub zero: Gpu0<'l>,
    /// The Davidson's tenants on gpu0.
    pub solver: Solver<'l>,
    /// The sigma's host buffers.
    pub work: &'a mut Work,
    /// Takes the preconditioner's d, `o² v² + o v`.
    pub diagonal: &'a mut [f64],
}

/// A solve's results on the host, `roots` the length of `omega`.
#[derive(Debug)]
pub struct Roots<'a> {
    /// ω, ascending.
    pub omega: &'a mut [f64],
    /// Each root's residual norm.
    pub residuals: &'a mut [f64],
    /// The Ritz vectors, the singles `roots × o × v` and the doubles
    /// `roots × o × o × v × v`.
    pub vectors: Vector<&'a mut [f64]>,
}

/// The `roots` singles' indices in the `[R2, R1]` vector at the smallest
/// `ε_a − ε_i`, ascending, ties in (a, i) order: `eps` every orbital's
/// energy, the frozen ones first.
fn units(cut: &Cut, eps: &[f64], roots: usize) -> Vec<usize> {
    let (f, o, v, l2) = (cut.f, cut.o, cut.v, cut.l2());
    // The singles' differences in (a, i) order, so a tie takes the
    // earlier (a, i).
    let gaps: Vec<f64> = (0..v)
        .flat_map(|a| (0..o).map(move |i| eps[f + o + a] - eps[f + i]))
        .collect();
    Start::lowest(&gaps, roots)
        .into_iter()
        .map(|ai| l2 + (ai % o) * v + ai / o)
        .collect()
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

/// Runs the solve at `ctx` and returns its iterations.
///
/// It is the sigma's start, the Davidson over its turn, and the Ritz vectors
/// down into `roots`. `held` holds every GPU and `rings` their ring streams,
/// gpu0 first.
///
/// # Errors
/// A phase's, a copy's or the solve's failure, its statuses among them (a
/// complex pair, the kernel's flag, `MaxIterationsExceeded`).
#[debug_requires(!rings.is_empty(), "the solve runs on a device")]
#[debug_requires(eq!(scratch.gpus.len(), rings.len()), "a GPU's tenants a GPU")]
#[debug_requires(
    eq!(scratch.diagonal.len(), ctx.cut.column())
        && eq!(roots.vectors.singles.len(), roots.omega.len() * ctx.cut.o * ctx.cut.v)
        && eq!(roots.vectors.doubles.len(), roots.omega.len() * ctx.cut.l2()),
    "d is a vector's, R1 and R2 a root's each"
)]
pub fn solve(
    ctx: &Context<'_>,
    held: &mut Held<'_>,
    rings: &[&ForkStream],
    scratch: Scratch<'_, '_>,
    roots: Roots<'_>,
    options: &Options,
) -> Result<usize> {
    let Scratch {
        gpus,
        zero,
        solver,
        work,
        diagonal,
    } = scratch;
    let Roots {
        omega,
        residuals,
        vectors: Vector {
            singles: r1,
            doubles: r2,
        },
    } = roots;
    let cut = ctx.cut;
    let n = cut.column();
    differences(&cut, ctx.eps, diagonal);
    let units = units(&cut, ctx.eps, omega.len());
    let Solver {
        davidson: mut solver,
        mut vectors,
        staging,
    } = solver;
    let mut sigma = Sigma::new(ctx, gpus, zero, work);
    sigma.start(held, rings)?;
    let (o, v, l2) = (cut.o, cut.v, cut.l2());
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
