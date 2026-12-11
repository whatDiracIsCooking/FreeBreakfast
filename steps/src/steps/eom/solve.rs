//! The `eom` step's solve (`docs/eom_ccsd.md`, "The solver"): `fb-recipes`'
//! nonsymmetric Davidson on gpu0 with the right sigma's turn (`right.rs`)
//! as its product, after the turn's start at the converged amplitudes.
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
//! **The layout** ([`layout`]) is the sigma's tenants on every GPU, and on
//! gpu0 after them the Davidson's, the Ritz vectors and their pinned host
//! end: the one layout `mem_budget` declares and the body carves. The
//! Ritz vectors come down once, after the solve's last enqueue, into the
//! `Output`'s R1 and R2.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Lease, Span};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{Held, Step, StepStreams, View};
use fb_core_gpu::turn_read;
use fb_recipes::davidson::{Davidson, Preconditioner, Start};
use fb_recipes::einsum::{Block, permute};

use super::right::{Phases, Sigma, Tenants, tenants};
use super::{EomOutput, EomStep};
use crate::bus::MainBus;
use crate::steps::GPU0;
use crate::steps::ccsd::CcsdStep;
use crate::steps::ccsd::cut::Cut;
use crate::steps::mo_store::MoStoreStep;
use crate::steps::scf::ScfStep;

/// The shifted preconditioner's floor: a denominator `d − θ` under it in
/// magnitude is held at it, its sign kept, as the recipes' and the
/// CASSCF's are.
const FLOOR: f64 = 1e-8;

/// The step's scratch: the sigma's tenants ([`Tenants`], its `device` and
/// `pinned` layouts holding gpu0's whole), the Davidson's on gpu0 after
/// them, the Ritz vectors, `n × roots`, with their pinned host end, and
/// σ2's transpose, `o² v²`.
pub(super) struct Layout {
    pub(super) tenants: Tenants,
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
pub(super) fn layout(cut: &Cut, p: &Phases, roots: usize, subspace: usize) -> Result<Layout> {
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
fn differences(cut: &Cut, eps: &[f64], d: &mut [f64]) {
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

/// The solve into `out`: the sigma's start, the Davidson over its turn,
/// and the Ritz vectors down into R1 and R2.
///
/// # Errors
/// A phase's, a copy's or the solve's failure, its statuses among them (a
/// complex pair, the kernel's flag, `MaxIterationsExceeded`);
/// `InvalidConfig` with no device.
pub(super) fn solve(
    out: &mut EomOutput,
    view: &View<'_, MainBus, EomStep>,
    held: &mut Held<'_>,
    streams: &StepStreams,
    scratch: &Lease<'_>,
) -> Status {
    let options = view.shared().options::<EomStep>();
    if streams.gpus().is_empty() {
        return Err(Error::config("the eom step runs on a device"));
    }
    let (scf, store, ccsd) = (
        view.read(ScfStep),
        view.read(MoStoreStep),
        view.read(CcsdStep),
    );
    let (cut, p, subspace) = (out.cut, out.phases, out.subspace);
    let (n, roots) = (cut.column(), out.omega.len());
    let l = layout(&cut, &p, roots, subspace)?;
    let eps = scf.epsilon();
    differences(&cut, eps, &mut out.diagonal);
    let units = units(&cut, eps, roots);
    let EomOutput {
        omega,
        residuals,
        r1,
        r2,
        iterations,
        diagonal,
        work,
        ..
    } = out;
    let reads = (eps, [store.oo(), store.vo(), store.vv()], ccsd.t1());
    let mut sigma = Sigma::new((cut, p), streams.gpus().len(), scratch, reads, work);
    sigma.start(held, streams, ccsd.t2())?;
    let (o, v, l2) = (cut.o, cut.v, cut.l2());
    let whole = Block::whole(&[o, o, v, v]);
    let swapped = whole.permuted(&[1, 0, 3, 2]);
    let mut swap = scratch.device(GPU0, l.swap);
    let mut solver = l.davidson.carve(scratch);
    let mut vectors = scratch.device(GPU0, l.vectors);
    *iterations = solver.solve_nonsymmetric(
        held,
        EomStep::NAME,
        Preconditioner::Shifted(diagonal, FLOOR),
        Start::Units(&units, None),
        (options.tolerance, options.max_iterations),
        (omega, residuals),
        &mut vectors,
        |held, input, output| {
            for j in 0..input.len() / n {
                let r = part(input, j * n, n);
                let mut s = part_mut(output, j * n, n);
                sigma.apply(held, streams, &r, &mut s)?;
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
    let staging = scratch.pinned(GPU0, l.staging);
    let h = turn_read!(held.gpu(GPU0).stream().download(staging, &vectors)?)?;
    let ov = o * v;
    for (k, column) in h.chunks_exact(n).enumerate() {
        r2[k * l2..][..l2].copy_from_slice(&column[..l2]);
        r1[k * ov..][..ov].copy_from_slice(&column[l2..]);
    }
    Ok(())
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
