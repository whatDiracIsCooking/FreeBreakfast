//! Takes the readings of M_PP' of two degenerate pairs and sums the
//! pairs' terms, [`degenerate_terms`]' third function.
//!
//! [`degenerate_terms`]: super::degenerate_terms

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, part_mut};

use super::DegenerateTerms;
use super::readings::{
    PairReadings, ReadingPoint, ReadingRun, Readings, TURN, identity, split_in, split_of, turn,
    with_readings,
};

/// Takes M_PP' of every two of the pairs, disjoint or sharing an orbital,
/// and returns the pairs' terms (the module's "A degenerate inactive
/// pair") over the k coordinates.
///
/// `readings` holds every pair's, the walk's rows added; `phi` and `split`
/// are φ^P_i and d^P_i, `i + k P`. One product a group of disjoint
/// partners and one a pair sharing an orbital with another, none with one
/// pair. No Ḃ is read: `slab`, `n_aux n_mo²` of scratch for the turned B,
/// may be one of Λ̇'s once the walk has read them.
///
/// # Errors
/// As [`degenerate_readings`](super::degenerate_readings)'.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(
    eq!(phi.len(), readings.pairs.len() * readings.k) && eq!(split.len(), phi.len()),
    "φ and d are k a pair"
)]
#[debug_requires(le!(at.b_mo.len(), slab.len()), "the slab holds the turned B")]
#[track_caller]
pub fn degenerate_part<H, I, D, S, N>(
    gpu: &GpuResources,
    at: &ReadingPoint<'_>,
    readings: &PairReadings<'_>,
    phi: &[f64],
    split: &[f64],
    slab: &mut impl DeviceSliceMut<f64>,
    run: &mut ReadingRun<'_, '_, H, I, D, S, N>,
) -> Result<DegenerateTerms>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    D: DeviceSliceMut<f64>,
    S: DeviceSliceMut<f64>,
    N: DeviceSliceMut<i32>,
{
    let (m, k, np) = (at.f.n_mo(), readings.k, readings.pairs.len());
    #[expect(
        clippy::disallowed_macros,
        reason = "the part, k², and np² doubles on the host"
    )]
    let (mut part, mut mm) = (vec![0.0; k * k], vec![0.0; np * np]);
    let mut rotation_shift = readings.rotation_shift;
    for (p, own) in readings.own.iter().enumerate() {
        mm[p * (np + 1)] = *own;
    }
    if np > 1 {
        let b = part_mut(slab, 0, at.b_mo.len());
        let shift = with_readings(gpu, at, b, run, |turned| {
            turned.disjoint_partners(m, readings.pairs, &mut mm)?;
            turned.sharing_partners(m, readings.pairs, &mut mm)
        })?;
        rotation_shift = rotation_shift.max(shift);
    }
    pairs_part(readings, &mm, phi, split, &mut part);
    Ok(DegenerateTerms {
        part,
        rotation_shift,
    })
}

/// The orbital pairs `a` and `b` share, none when they are disjoint.
fn shared(pairs: &[[usize; 2]], a: usize, b: usize) -> Option<usize> {
    (pairs[a].iter()).find(|o| pairs[b].contains(o)).copied()
}

impl<H, I, S, N> Readings<'_, '_, H, I, S, N>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    S: DeviceSliceMut<f64>,
    N: DeviceSliceMut<i32>,
{
    /// Reads M_PP' of disjoint pairs: P with as many of its partners not
    /// yet read as are disjoint from each other, turned by π/4 at once.
    fn disjoint_partners(&mut self, m: usize, pairs: &[[usize; 2]], mm: &mut [f64]) -> Status {
        let np = pairs.len();
        #[expect(clippy::disallowed_macros, reason = "np² flags on the host")]
        let mut known = vec![false; np * np];
        for at in 0..np {
            loop {
                let mut group: Vec<usize> = Vec::new();
                for other in 0..np {
                    if other == at
                        || known[at + np * other]
                        || shared(pairs, at, other).is_some()
                        || group.iter().any(|&g0| shared(pairs, g0, other).is_some())
                    {
                        continue;
                    }
                    group.push(other);
                }
                if group.is_empty() {
                    break;
                }
                let mut u = identity(m);
                for &p in std::iter::once(&at).chain(&group) {
                    turn(&mut u, m, pairs[p], TURN);
                }
                let diagonal = self.product_in(&u, &split_of(m, pairs[at]))?.0;
                for other in group {
                    let s = split_in(&diagonal, pairs[other]);
                    (mm[at + np * other], mm[other + np * at]) = (s, s);
                    (known[at + np * other], known[other + np * at]) = (true, true);
                }
            }
        }
        Ok(())
    }

    /// Reads M_PP' of pairs sharing an orbital, by the polarization of
    /// Y = δ_P + δ_P'.
    fn sharing_partners(&mut self, m: usize, pairs: &[[usize; 2]], mm: &mut [f64]) -> Status {
        let np = pairs.len();
        // M_PP' of pairs sharing orbital s, P = (a, s) and P' = (s, b): Y = δ_P
        // + δ_P' is [[0, 1, 0], [1, 0, 1], [0, 1, 0]] over (a, s, b), whose
        // eigenvectors (1, √2, 1) / 2, (1, 0, −1) / √2 and (1, −√2, 1) / 2
        // (eigenvalues √2, 0, −√2) are U's columns a, s and b; along
        // diag(√2, 0, −√2) there Y·Y = √2 (h̄_aa − h̄_bb).
        let (root, half_root) = (std::f64::consts::SQRT_2, std::f64::consts::FRAC_1_SQRT_2);
        for at in 0..np {
            for other in 0..at {
                let Some(s) = shared(pairs, at, other) else {
                    continue;
                };
                let end = |pair: [usize; 2]| if pair[0] == s { pair[1] } else { pair[0] };
                let (a, b) = (end(pairs[at]), end(pairs[other]));
                let mut u = identity(m);
                for (col, va, vs, vb) in [
                    (a, 0.5, half_root, 0.5),
                    (s, half_root, 0.0, -half_root),
                    (b, 0.5, -half_root, 0.5),
                ] {
                    (u[a + m * col], u[s + m * col], u[b + m * col]) = (va, vs, vb);
                }
                #[expect(clippy::disallowed_macros, reason = "n_mo doubles on the host")]
                let mut along = vec![0.0; m];
                (along[a], along[b]) = (root, -root);
                let diagonal = self.product_in(&u, &along)?.0;
                let yy = root * (diagonal[a] - diagonal[b]);
                let value = 0.5 * (yy - mm[at * (np + 1)] - mm[other * (np + 1)]);
                (mm[at + np * other], mm[other + np * at]) = (value, value);
            }
        }
        Ok(())
    }
}

/// Sums the pairs' terms into `out`, `k × k`: K^P_j = G^P_j + M^dP d^P_j −
/// M_PP φ^P_j, then Σ_P (φ^P_i K^P_j + φ^P_j K^P_i) + Σ_PP' M_PP' φ^P_i
/// φ^P'_j.
fn pairs_part(
    readings: &PairReadings<'_>,
    mm: &[f64],
    phi: &[f64],
    split: &[f64],
    out: &mut [f64],
) {
    let PairReadings { k, mixed, g, .. } = readings;
    let (k, np) = (*k, mixed.len());
    // K^P_j = G^P_j + M^dP d^P_j − M_PP φ^P_j, then the terms.
    let kk: Vec<f64> = (0..np * k)
        .map(|at| g[at] + mixed[at / k] * split[at] - mm[(at / k) * (np + 1)] * phi[at])
        .collect();
    for j in 0..k {
        for i in 0..k {
            let mut sum = 0.0;
            for at in 0..np {
                sum += phi[at * k + i] * kk[at * k + j] + phi[at * k + j] * kk[at * k + i];
                for other in 0..np {
                    sum += mm[at + np * other] * phi[at * k + i] * phi[other * k + j];
                }
            }
            out[i + k * j] = sum;
        }
    }
}
