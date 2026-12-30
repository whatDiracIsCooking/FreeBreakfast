//! Divides f's inactive blocks into κ_oo, by the degenerate-pair rule.
//!
//! # The degenerate-pair rule
//!
//! z^c's ([`crate::nevpt2::zc`]) at its constants: under a gap of 1e-6 Eh κ_oo is
//! 0 while |f^(x)_pq| is at most 1e-8, a split the displacement does not
//! lift. Past that **SC refuses**, `Numerical`, naming the pair, the gap,
//! f^(x)_pq and the coordinate: SC is not invariant to the rotation, and
//! κ_oo enters its Hessian quadratically. **PC records** every pair under
//! the floor along every coordinate as a [`Degenerate`], κ_oo left 0, and
//! goes on: PC is invariant to the rotation and takes the pair's
//! off-diagonal f in the Hessian itself ("A degenerate inactive pair").
//! PC's reach is wider than the floor: [`taken_pairs`] takes every pair
//! closer than [`REACH`], 1e-4 Eh, and every pair of a cluster such pairs
//! chain together, up to [`CLUSTER`] orbitals; a larger cluster falls back
//! to disjoint pairs under the reach, the closest first, its other pairs
//! divided. A pair under the floor is recorded whatever the fallback
//! leaves, so a cluster past [`CLUSTER`] that pairs under the floor still
//! join is the Hessian's refusal. An off-diagonal |f_pq| above 1e-8 at
//! the point is refused, `Numerical`: the orbitals are not canonical, and
//! the division is f_pq = 0's stationarity only where f is diagonal.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};

use super::super::adjoint::Functional;
use super::super::zc::{GAP_FLOOR, ZERO_SOURCE};
#[cfg(doc)]
use super::tangents;

/// The largest off-diagonal |f_pq| over the core or the virtuals of
/// orbitals still canonical; a canonicalized CASSCF's sits at round-off.
const CANONICAL: f64 = 1e-8;

/// Sets PC's reach, Eh: a core or virtual pair closer than this is left
/// unrotated and taken by its off-diagonal f, never divided.
///
/// See `docs/nevpt2_hessian.md`, "A degenerate inactive pair"; it is
/// `cpp-final`'s `kPcPairReach`. It sits between the two errors a pair can
/// carry: the division's rounding, C / gap² left by its cancelling 1/gap²
/// parts, past it at most 3e-11 Eh/bohr² on `nh3_near_631g`'s family and
/// about 6e-9 at the Cope study's C, 200 times that one's; and the pair's
/// terms' O(gap) bias, under it at most 5e-5 of their part, under 0.1 of a
/// bar there.
pub const REACH: f64 = 1e-4;

/// Sets the most orbitals one cluster of pairs under [`REACH`] is taken
/// whole with (`docs/nevpt2_hessian.md`, "A degenerate inactive pair";
/// `cpp-final`'s `kPcClusterLimit`).
///
/// A cluster's m (m − 1) / 2 pairs take three products each and every two
/// sharing an orbital one more, about m⁴ / 4, some 120 at six.
pub const CLUSTER: usize = 6;

/// Returns the pairs `[p, q]`, q < p, that PC's rule takes by their
/// off-diagonal f, the closest first (the module's "The degenerate-pair
/// rule").
///
/// `p` and `q` are indices into `eps`, one inactive block's orbital
/// energies (the core's or the virtuals'). The pairs are every pair within
/// a cluster, a run of orbitals that pairs closer than [`REACH`] chain
/// together, those past the reach between its ends among them; within a
/// cluster of more than [`CLUSTER`] orbitals only the pairs under the
/// reach, each orbital in one at most. `cpp-final`'s `pc_taken_pairs`.
///
/// ```
/// use fb_mrpt::nevpt2::hessian_tangents::taken_pairs;
///
/// // 0, 1 and 2 a step of 2⁻¹⁴ Eh (6.1e-5) apart: one cluster, its ends'
/// // 1.2e-4 taken too; 3 alone.
/// let h = 2.0_f64.powi(-14);
/// assert_eq!(taken_pairs(&[0.0, h, 2.0 * h, 1.0]), [[1, 0], [2, 1], [2, 0]]);
/// // Seven in a chain: past six, disjoint pairs under the reach.
/// let chain: Vec<f64> = (0..7).map(|o| f64::from(o) * h).collect();
/// assert_eq!(taken_pairs(&chain), [[1, 0], [3, 2], [5, 4]]);
/// ```
#[must_use]
pub fn taken_pairs(eps: &[f64]) -> Vec<[usize; 2]> {
    // The clusters are runs of the sorted energies whose steps are under
    // the reach: in one dimension, the components of the pairs under it.
    let mut order: Vec<usize> = (0..eps.len()).collect();
    order.sort_by(|&a, &b| eps[a].total_cmp(&eps[b]));
    let mut close: Vec<(f64, usize, usize)> = Vec::new();
    #[expect(
        clippy::disallowed_macros,
        reason = "two flags an orbital of one block"
    )]
    let (mut past, mut used) = (vec![false; eps.len()], vec![false; eps.len()]);
    let mut start = 0;
    while start < order.len() {
        let mut end = start + 1;
        while end < order.len() && eps[order[end]] - eps[order[end - 1]] < REACH {
            end += 1;
        }
        let run = &order[start..end];
        for (at, &a) in run.iter().enumerate() {
            past[a] = run.len() > CLUSTER;
            for &b in &run[..at] {
                let gap = (eps[a] - eps[b]).abs();
                if !past[a] || gap < REACH {
                    close.push((gap, a.max(b), a.min(b)));
                }
            }
        }
        start = end;
    }
    close.sort_by(|a, b| (a.0.total_cmp(&b.0)).then((a.1, a.2).cmp(&(b.1, b.2))));
    // Past the bound, each orbital in one pair at most, the closest first.
    let mut taken = Vec::new();
    for (_, p, q) in close {
        if past[p] {
            if used[p] || used[q] {
                continue;
            }
            (used[p], used[q]) = (true, true);
        }
        taken.push([p, q]);
    }
    taken
}

/// A near-degenerate inactive pair PC took along one coordinate, its κ_oo
/// left 0 (the module's "The degenerate-pair rule").
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Degenerate {
    /// The coordinate, `3 A + k`.
    pub coordinate: usize,
    /// The pair's upper orbital, both core or both virtual, over every
    /// orbital.
    pub p: usize,
    /// Its lower orbital, q < p.
    pub q: usize,
    /// ε_p − ε_q, Eh.
    pub gap: f64,
    /// f^(x)_pq, symmetrized.
    pub f: f64,
    /// The change of the pair's split, (f^(x)_pp − f^(x)_qq) / 2.
    pub split: f64,
}

/// What [`tangents`] reports beside the stacks.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Response {
    /// PC's taken pairs, [`taken_pairs`]' and those under the floor,
    /// coordinate by coordinate; empty for SC, which refuses the floor's.
    pub degenerate: Vec<Degenerate>,
    /// The largest |κ_oo| written over the run.
    pub max_kappa_oo: f64,
}

/// Writes κ_oo along one coordinate into `kappa`, every element but the
/// core–core and virtual–virtual pairs' left as it is.
///
/// `kappa` is `n_mo²`, column-major, κ_pq at `p + n_mo q`, antisymmetric;
/// `value` is f's two inactive blocks at the point and `tangent` their
/// change f^(x) along everything but κ_oo, each `(f_core, f_virt)`
/// row-major as [`crate::nevpt2::tangent::Outputs`] lays them out; `coordinate`
/// names the coordinate, and `pc` takes PC's rule (the module's "The
/// degenerate-pair rule"), recording its pairs, [`taken_pairs`]' of each
/// block and those under the floor, onto `pairs`, their κ_oo left 0.
/// Returns the largest |κ_oo| written.
///
/// ```
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::nevpt2::hessian_tangents::kappa_oo;
/// use fb_mrpt::integrals::Counts;
///
/// // Two core orbitals, one active, none virtual: f_core is 2 × 2.
/// let f = Functional { counts: Counts { aux: 1, core: 2, act: 1, virt: 0 }, frozen: 0, electrons: 2, tile_bytes: TILE_BYTES };
/// let value = [-1.0, 0.0, 0.0, -0.5];
/// let tangent = [0.0, 0.2, 0.2, 0.0];
/// let mut kappa = [0.0; 9];
/// let mut pairs = Vec::new();
/// let most = kappa_oo(&f, (&value, &[]), (&tangent, &[]), (0, false), &mut kappa, &mut pairs).unwrap();
/// assert_eq!(kappa[1], -0.2 / 0.5); // κ_10 = −f^(x)_10 / (ε_1 − ε_0)
/// assert_eq!((kappa[3], most), (0.2 / 0.5, 0.4));
/// assert!(pairs.is_empty());
/// // Under PC a pair 5e-5 Eh apart is within the reach: recorded, not divided.
/// let close = [-1.0, 0.0, 0.0, -1.0 + 5e-5];
/// let mut kappa = [0.0; 9];
/// kappa_oo(&f, (&close, &[]), (&tangent, &[]), (0, true), &mut kappa, &mut pairs).unwrap();
/// assert_eq!((kappa[1], pairs.len(), pairs[0].f), (0.0, 1, 0.2));
/// ```
///
/// # Errors
/// `Numerical` for an off-diagonal |f_pq| above 1e-8 at the point, naming
/// the pair; and under SC for a pair under the 1e-6 Eh floor whose
/// |f^(x)_pq| passes 1e-8, naming the pair, the gap, f^(x)_pq and the
/// coordinate.
#[debug_requires(eq!(f.frozen, 0), "the tangent is all-electron")]
#[debug_requires(
    eq!(value.0.len(), f.counts.core * f.counts.core)
        && eq!(tangent.0.len(), value.0.len()),
    "the core blocks are n_core²"
)]
#[debug_requires(
    eq!(value.1.len(), f.counts.virt * f.counts.virt)
        && eq!(tangent.1.len(), value.1.len()),
    "the virtual blocks are n_virt²"
)]
#[debug_requires(eq!(kappa.len(), f.n_mo() * f.n_mo()), "κ is n_mo²")]
pub fn kappa_oo(
    f: &Functional,
    value: (&[f64], &[f64]),
    tangent: (&[f64], &[f64]),
    (coordinate, pc): (usize, bool),
    kappa: &mut [f64],
    pairs: &mut Vec<Degenerate>,
) -> Result<f64> {
    let m = f.n_mo();
    let (nc, v0) = (f.counts.core, f.counts.core + f.counts.act);
    let mut most = 0.0_f64;
    for (first, width, at, along) in [
        (0, nc, value.0, tangent.0),
        (v0, f.counts.virt, value.1, tangent.1),
    ] {
        let eps = |p: usize| at[p * (width + 1)];
        for p in 0..width {
            for q in 0..width {
                let f_pq = at[q + width * p];
                if p != q && f_pq.abs() > CANONICAL {
                    return Err(Error::numerical(format!(
                        "nevpt2 tangents: f_{},{} is {f_pq:.2e} (past {CANONICAL:e}): the core \
                         and the virtuals are not canonical",
                        first + p,
                        first + q
                    )));
                }
            }
        }
        // PC's taken pairs over the block, sorted to be looked up.
        let mut taken = match pc {
            true => taken_pairs(&(0..width).map(eps).collect::<Vec<_>>()),
            false => Vec::new(),
        };
        taken.sort_unstable();
        for p in 1..width {
            for q in 0..p {
                let f_pq = 0.5 * (along[q + width * p] + along[p + width * q]);
                let gap = eps(p) - eps(q);
                let (op, oq) = (first + p, first + q);
                if gap.abs() < GAP_FLOOR || taken.binary_search(&[p, q]).is_ok() {
                    if pc {
                        pairs.push(Degenerate {
                            coordinate,
                            p: op,
                            q: oq,
                            gap,
                            f: f_pq,
                            split: 0.5 * (along[p * (width + 1)] - along[q * (width + 1)]),
                        });
                        continue;
                    }
                    if f_pq.abs() <= ZERO_SOURCE {
                        continue;
                    }
                    return Err(Error::numerical(format!(
                        "nevpt2 tangents: orbitals {op} and {oq} are {:.2e} Eh apart (floor \
                         {GAP_FLOOR:e}) and f^(x)_pq is {f_pq:.2e} along coordinate {coordinate} \
                         (past {ZERO_SOURCE:e}): their κ_oo is not determined by the state, and \
                         SC is not invariant to it",
                        gap.abs()
                    )));
                }
                let value = -f_pq / gap;
                kappa[op + m * oq] = value;
                kappa[oq + m * op] = -value;
                most = most.max(value.abs());
            }
        }
    }
    Ok(most)
}
