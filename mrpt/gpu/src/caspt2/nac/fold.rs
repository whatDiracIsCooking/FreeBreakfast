//! The coupling d_PQ put together (`docs/caspt2_gradient.md`, "The
//! coupling"): its functionals folded into one solve.
//!
//! # The fold
//!
//! Without `[nac] pieces` the functional is one,
//!
//! ```text
//! h_PQ + (E_Q − E_P) (d^CAS + d^XMS + d^PT2)
//! ```
//!
//! and the Lagrangian is linear in it, so h_PQ's takes the rest before its
//! solve:
//!
//! 1. [`Folded::new`] splits T over the input roots by the pairs' weights.
//!    A pair of equal weights has d^CAS's and d^XMS's pair terms cancel, and
//!    neither is formed: no term divides by its gap, which may be zero. A
//!    pair of unequal weights, `fb_mcscf::zvector::rotating_pairs`', keeps
//!    d^CAS's.
//! 2. [`Tenants::transition_density`] is D^X = D^PT2 + Σ T_MN γ^MN over
//!    the first kind, whose CSF part is d^CAS's there.
//! 3. `fb_mcscf::nac::Tenants::combination_rhs` at the second kind's T
//!    ([`Folded::t`]) and D^X is d^CAS's and d^PT2's orbital right-hand side
//!    and basis motion. It joins the solve at E_Q − E_P, by
//!    [`Response::extra`], and its P joins ζ's pair matrix there.
//! 4. [`Tenants::xms_lagrangian`] at W^PQ with [`Multistate::rotation`]
//!    adds d^XMS's bars to its own, and its extra MO adjoint is so the sum's.
//!
//! At dynamic weights that solve is the transposed one: by linearity its u is
//! every functional's, and its q h_PQ's and d^XMS's, the two that read the
//! weights through f^SA.
//!
//! One derivative pass follows, and [`coupling`] of it alone, at the one
//! basis motion; apart, [`coupling`] takes h_PQ's, d^CAS's, d^XMS's and
//! d^PT2's passes in that order.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{DeviceSliceMut, GpuResources, HostSliceMut, part_mut};
use fb_mcscf::zvector::rotating_pairs;
use fb_recipes::einsum::{Block, permute};

use super::{over_roots, root_gap};
use crate::caspt2::adjoint::XmsEnergy;
#[cfg(doc)]
use crate::caspt2::lagrangian::{Multistate, Tenants};
use crate::caspt2::solve::up;
use crate::caspt2::{FockBlock, Space};
use crate::coupling::Pair;
#[cfg(doc)]
use crate::coupling::coupling;
#[cfg(doc)]
use crate::lagrangian::Response;

/// A pair's T = U T̃ Uᵀ over the input roots by its pairs' weights, each part
/// `n²` antisymmetric, T_MN at `M + n N` (the module's step 1).
#[derive(Clone, Debug, PartialEq)]
pub struct Folded {
    /// T over the pairs of unequal weights, `combination_rhs`'s.
    pub t: Vec<f64>,
    /// T over the pairs of equal weights, D^X's share.
    pub level: Vec<f64>,
    /// The smallest gap [`Self::t`] couples, infinite where it couples none:
    /// the solve stops at the tighter of [`Pair::tolerance`] and
    /// `fb_mcscf::nac::tolerance` of it.
    pub gap: f64,
}

impl Folded {
    /// `pair`'s, over `u`, [`rotation`](crate::caspt2::rotation)'s, at the
    /// input roots' `weights` and `energies`.
    ///
    /// ```
    /// use fb_mrpt::caspt2::{effective_hamiltonian, nac::{Folded, pair}};
    ///
    /// let one = [1.0, 0.0, 0.0, 1.0];
    /// let heff = effective_hamiltonian(&[-1.5, 0.0, 0.0, -1.0], &one, &[0.0; 4]);
    /// let pq = pair(&heff, 0, 1).unwrap();
    /// // At equal weights two roots may meet; at others they may not.
    /// let close = [-1.0, -1.0];
    /// let level = Folded::new(&pq, &one, &[0.5, 0.5], &close).unwrap();
    /// // Equal is the Z-vector's equal, which rotates no such pair.
    /// let near = Folded::new(&pq, &one, &[0.5, 0.5 + 1e-10], &close).unwrap();
    /// assert_eq!(near, level);
    /// assert_eq!((level.level, level.t, level.gap), (pq.t.clone(), vec![0.0; 4], f64::INFINITY));
    /// assert!(Folded::new(&pq, &one, &[0.6, 0.4], &close).is_err());
    /// ```
    ///
    /// # Errors
    /// [`root_gap`]'s, for two roots of unequal weights T couples.
    #[debug_requires(
        eq!(u.len(), pair.t.len()) && eq!(u.len(), weights.len().pow(2))
            && eq!(energies.len(), weights.len()),
        "U is over the states, a weight and an energy a root"
    )]
    pub fn new(pair: &Pair, u: &[f64], weights: &[f64], energies: &[f64]) -> Result<Self> {
        let n = weights.len();
        let mut t = over_roots(pair, u);
        let mut level: Vec<f64> = t.iter().map(|_| 0.0).collect();
        let pairs = (0..n).flat_map(|r| (r + 1..n).map(move |s| (r, s)));
        for ((r, s), rotates) in pairs.zip(rotating_pairs(weights)) {
            if !rotates {
                for at in [r + n * s, s + n * r] {
                    level[at] = std::mem::take(&mut t[at]);
                }
            }
        }
        let gap = root_gap(pair, &t, energies)?;
        Ok(Self { t, level, gap })
    }
}

/// Adds Σ_MN `t`_MN ⟨M|E_xy|N⟩ over `energy`'s input roots onto the active
/// block of D `out`, `n_mo²` column-major.
#[track_caller]
pub(in crate::caspt2) fn add_transition_density<H>(
    gpu: &GpuResources,
    space: &Space,
    energy: &XmsEnergy,
    t: &[f64],
    out: &mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let (n, a) = (t.len().isqrt(), space.counts.act);
    let (_, gammas) = energy.model_inputs();
    // γ^MN is `[M][N][x][y]`, D_xy at `x + a y`.
    let block: Vec<f64> = (0..a * a)
        .map(|at| {
            let xy = at % a * a + at / a;
            (0..n * n)
                .map(|mk| t[mk / n + n * (mk % n)] * gammas[mk * a * a + xy])
                .sum()
        })
        .collect();
    let mut on = part_mut(scratch, 0, a * a);
    up(gpu, host, &mut on, &block)?;
    let whole = Block::whole(&[a, a]);
    permute(
        gpu,
        1.0,
        (&on, &whole),
        1.0,
        (out, &space.block(FockBlock::Active)),
    )
}
