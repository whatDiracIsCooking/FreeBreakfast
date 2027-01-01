//! Reads a degenerate inactive pair's Hessian terms by PC's product in bases turned within the pair.
//!
//! # A degenerate inactive pair
//!
//! PC is invariant to a rotation within the core or within the virtuals,
//! so where `hessian_tangents`' rule leaves a pair P = (p, q) under the
//! gap floor unrotated (κ_oo^x_pq = 0) the energy along the path is the
//! functional N, which reads f's diagonal alone, plus the Taylor terms of
//! the resolvent Ẽ in the pair's off-diagonal δ_P = f_pq
//! (`docs/nevpt2_hessian.md`, "A degenerate inactive pair"):
//!
//! ```text
//! H_ij += Σ_P (φ^P_i K^P_j + φ^P_j K^P_i) + Σ_PP' M_PP' φ^P_i φ^P'_j
//! φ^P_i = f^(i)_pq      K^P_j = ∂_t_j (∂Ẽ/∂δ_P) at fixed δ      M_PP' = ∂²Ẽ/∂δ_P ∂δ_P'
//! ```
//!
//! [`degenerate_terms`] reads each term by PC's product at z = 0 in a
//! basis C U turned within the pair, the point (Uᵀ h U, Uᵀ B_Q U), along
//! the h direction +1 at p′p′ and −1 at q′q′, a unit step in the pair's
//! split d′ = d cos 2θ + δ sin 2θ there, d = (f_pp − f_qq) / 2: by π/4 it
//! reads M_PP from the split of h̄'s change, and paired with each t_j
//! turned back (U · Uᵀ on h̄ and on each Λ_Q) G^P_j = K^P_j − M^dP d^P_j +
//! M_PP φ^P_j, d^P_j the split's change; by π/8 and 0 the splits give
//! M^dP = ∂²Ẽ/∂δ_P ∂d_P. Disjoint pairs' M_PP' are the split of P′ along
//! P's in a basis turning both by π/4; two sharing an orbital s, P = (a,
//! s) and P′ = (s, b), take the polarization (Y·Y − M_PP − M_P′P′) / 2 of
//! Y = δ_P + δ_P′, read along Y in the basis that diagonalizes it within
//! (a, s, b). Nothing divides by the gap: the terms are exact at a
//! degenerate pair and O(gap) off one. The pairs are the tangents' PC
//! rule's, every pair under its 1e-4 Eh reach and every pair of a cluster
//! they chain together ([`crate::nevpt2::hessian_tangents::taken_pairs`]);
//! [`degenerate_pairs`] gathers their records, [`clusters`] the orbitals
//! each cluster joins, and a cluster past
//! [`crate::nevpt2::hessian_tangents::CLUSTER`] orbitals, which only pairs under
//! the 1e-6 Eh floor still join after the fallback to disjoint pairs, is
//! refused. Each turned basis's E_corr against the canonical one is
//! reported, round-off where PC is invariant. At a QD state every H_eff
//! element is such a resolvent in f^SA's blocks, so the same readings of
//! the QD product at term (i)'s W take the pair in tr(W H_eff).
//! At dynamic weights t_j carries the weight slot ẇ^j, whose share of
//! f^SA's tangent φ^P_j and d^P_j already hold, so each π/4 reading's
//! G^P_j gains ⟨ẇ^j, ṗ⟩, ṗ = ∂p/∂δ_P the reading's own weight row.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T, Part, PartMut,
    part, part_mut, split_at_mut,
};
use fb_core_gpu::turn_read;

use super::super::adjoint::read;
use super::super::hessian_product::{pc_hessian_product, product_len, qd_pc_hessian_product};
use super::super::hessian_tangents::{CLUSTER, Degenerate};
use super::super::pc_adjoint::HeldPool;
use super::product_terms::{Extents as Pairing, Stacks, pair_with};
use crate::class::Batch;
use crate::functional::Functional;

/// Returns the orbitals each cluster of `pairs` joins.
///
/// The pairs are chained by a shared orbital, each ascending, the clusters
/// in the order of their first pair; a lone pair is a cluster of two (the
/// module's "A degenerate inactive pair").
///
/// ```
/// use fb_mrpt::nevpt2::hessian::clusters;
///
/// let got = clusters(&[[10, 9], [15, 14], [11, 10], [15, 13]]);
/// assert_eq!(got, [vec![9, 10, 11], vec![13, 14, 15]]);
/// ```
#[must_use]
pub fn clusters(pairs: &[[usize; 2]]) -> Vec<Vec<usize>> {
    #[expect(clippy::disallowed_macros, reason = "a flag a pair on the host")]
    let mut seen = vec![false; pairs.len()];
    let mut out = Vec::new();
    for start in 0..pairs.len() {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        let mut orbitals = Vec::from(pairs[start]);
        let mut grew = true;
        while grew {
            grew = false;
            for (at, pair) in pairs.iter().enumerate() {
                if !seen[at] && pair.iter().any(|o| orbitals.contains(o)) {
                    (seen[at], grew) = (true, true);
                    for &o in pair {
                        if !orbitals.contains(&o) {
                            orbitals.push(o);
                        }
                    }
                }
            }
        }
        orbitals.sort_unstable();
        out.push(orbitals);
    }
    out
}

/// The pairs `records` hold (`hessian_tangents::tangents`' PC records,
/// every coordinate's), each once in the order first recorded, `[p, q]`
/// with q < p.
///
/// ```
/// use fb_mrpt::nevpt2::hessian::degenerate_pairs;
/// use fb_mrpt::nevpt2::hessian_tangents::Degenerate;
///
/// let at = |coordinate, p, q| Degenerate { coordinate, p, q, gap: 0.0, f: 0.1, split: 0.0 };
/// let pairs = degenerate_pairs(&[at(0, 10, 9), at(0, 12, 11), at(1, 10, 9)]).unwrap();
/// assert_eq!(pairs, [[10, 9], [12, 11]]);
/// // A chain of six pairs joins seven orbitals: one cluster past six.
/// let chain: Vec<_> = (1..7).map(|p| at(0, p, p - 1)).collect();
/// assert!(degenerate_pairs(&chain).unwrap_err().to_string().contains("0, 1, 2, 3, 4, 5, 6"));
/// ```
///
/// # Errors
/// `Unsupported` for a cluster ([`clusters`]) of more than
/// [`CLUSTER`] orbitals, naming them: the tangents' rule takes a larger
/// one as disjoint pairs, so only pairs under the 1e-6 Eh floor join it.
pub fn degenerate_pairs(records: &[Degenerate]) -> Result<Vec<[usize; 2]>> {
    let mut pairs: Vec<[usize; 2]> = Vec::new();
    for d in records {
        if !pairs.contains(&[d.p, d.q]) {
            pairs.push([d.p, d.q]);
        }
    }
    if let Some(past) = clusters(&pairs).into_iter().find(|c| c.len() > CLUSTER) {
        let named: Vec<String> = past.iter().map(ToString::to_string).collect();
        return Err(Error::unsupported(format!(
            "nevpt2 PC Hessian: a cluster of {} near-degenerate inactive orbitals ({}) is \
             past the {CLUSTER} the pairs' terms take, joined by pairs under the 1e-6 Eh \
             floor: their cross terms grow as the fourth power of its size",
            past.len(),
            named.join(", ")
        )));
    }
    Ok(pairs)
}

/// What [`degenerate_terms`] returns.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct DegenerateTerms {
    /// The pairs' part, `k × k` column-major, (i, j) at `i + k j`,
    /// symmetric by construction.
    pub part: Vec<f64>,
    /// The largest |E_corr(C U) − E_corr(C)| over every turned basis,
    /// hartree: round-off, PC being invariant to the turns.
    pub rotation_shift: f64,
}

/// Returns the `(device, pinned)` doubles [`degenerate_terms`] takes
/// beside [`pc_hessian_product`]'s scratch, over `n_det` determinants and
/// `k` coordinates.
///
/// They are U and the direction (`n_mo²` each), the turned point and the
/// product turned back (`n_mo² + n_aux n_mo² + n_det`), a turn's work
/// (`n_aux n_mo²`, zeroed as Ḃ = 0), z = 0 and ċ = 0, one direction's
/// product ([`product_len`]) and a column of `k`; the host end reads h̄'s
/// change and the column and takes U and the direction up.
///
/// ```
/// use fb_mrpt::functional::Functional;
/// use fb_mrpt::integrals::{Counts, TILE_BYTES};
/// use fb_mrpt::nevpt2::hessian::degenerate_scratch;
///
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// assert_eq!(degenerate_scratch(&f, 36, 9), (7 * 121 + 3 * 10 * 121 + 3 * 36 + 9, 2 * 121));
/// ```
#[must_use]
pub fn degenerate_scratch(f: &Functional, n_det: usize, k: usize) -> (usize, usize) {
    let m2 = f.n_mo() * f.n_mo();
    let bq = f.counts.aux * m2;
    (
        2 * m2 + (m2 + bq + n_det) + bq + (m2 + n_det) + product_len(f, n_det) + k,
        (2 * m2).max(k),
    )
}

/// The turn by π/4 that reads a pair's δ as its split.
const TURN: f64 = std::f64::consts::FRAC_PI_4;

/// The turn by π/8 that reads (d + δ) / √2.
const HALF_TURN: f64 = std::f64::consts::FRAC_PI_8;

/// U, `n_mo²` column-major, turning `pair` = (p, q) by `angle`: column p′
/// = cos p + sin q, column q′ = −sin p + cos q; the rest as it stands.
fn turn(u: &mut [f64], m: usize, [p, q]: [usize; 2], angle: f64) {
    let (sin, cos) = angle.sin_cos();
    (u[p + m * p], u[q + m * p]) = (cos, sin);
    (u[p + m * q], u[q + m * q]) = (-sin, cos);
}

/// The identity, `n_mo²` column-major.
fn identity(m: usize) -> Vec<f64> {
    (0..m * m)
        .map(|at| f64::from(u8::from(at % (m + 1) == 0)))
        .collect()
}

/// The orbital count and the extents a turn hands the BLAS, beside the
/// pairing's.
struct Extents {
    m: usize,
    mi: i32,
    qi: i32,
    qmi: i32,
    stride: i64,
    pairing: Pairing,
}

/// The point the readings are taken at: h, B and the CI vectors.
struct Point<'a> {
    h_mo: Part<'a, f64>,
    b_mo: Part<'a, f64>,
    vector: Part<'a, f64>,
}

/// A QD state's operands: the roots' weights, W and, at dynamic weights,
/// the coordinates' weight slot.
#[derive(Clone, Copy)]
struct Qd<'a> {
    weights: &'a [f64],
    w: &'a [f64],
    w_dot: Option<&'a [f64]>,
}

/// The held scratch a reading writes: U and the direction, the turned
/// point, a turn's work, the zeros, the product and the pairing's column.
struct Tenants<'a> {
    ud: PartMut<'a, f64>,
    point: PartMut<'a, f64>,
    w: PartMut<'a, f64>,
    zero: PartMut<'a, f64>,
    product: PartMut<'a, f64>,
    column: PartMut<'a, f64>,
}

/// The pairs' host tables: M_PP' (`np × np`), M^dP (`np`) and G^P_j (`k` a
/// pair).
struct Tables {
    mm: Vec<f64>,
    mixed: Vec<f64>,
    g: Vec<f64>,
}

/// What every reading of [`degenerate_terms`] takes, and the largest
/// shift of E_corr its turned bases have shown.
struct Readings<'a, 's, H, I, S, N> {
    gpu: &'a GpuResources,
    f: &'a Functional,
    e: Extents,
    at: Point<'a>,
    sigma: &'a mut Sigma<'s>,
    strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    qd: Option<Qd<'a>>,
    settings: (Batch, f64, usize),
    stacks: Stacks<'a>,
    energy: f64,
    to: Tenants<'a>,
    host: &'a mut Option<H>,
    host_info: &'a mut Option<I>,
    work: &'a mut [f64],
    pool: &'a HeldPool,
    scratch: &'a mut S,
    info: &'a mut N,
    rotation_shift: f64,
}

/// Narrows the extents of `k` coordinates over `m` orbitals, `q` auxiliary
/// functions and `n_det` determinants, one past the BLAS's 32-bit dispatch
/// refused `InvalidConfig`.
fn turn_extents(m: usize, q: usize, n_det: usize, k: usize) -> Result<Extents> {
    let (m2, bq) = (m * m, q * m * m);
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let blas = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "nevpt2 degenerate pairs: {what} of {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let (mi, qi, qmi) = (
        blas("n_mo", m)?,
        blas("n_aux", q)?,
        blas("n_aux n_mo", q * m)?,
    );
    let pairing = Pairing {
        m2,
        bq,
        n_det,
        k,
        m2i: blas("n_mo²", m2)?,
        bqi: blas("n_aux n_mo²", bq)?,
        ni: blas("n_det", n_det)?,
        ki: blas("k", k)?,
    };
    let stride = i64::from(qmi);
    Ok(Extents {
        m,
        mi,
        qi,
        qmi,
        stride,
        pairing,
    })
}

/// The split of `diagonal` over the pair.
fn split_in(diagonal: &[f64], [p, q]: [usize; 2]) -> f64 {
    diagonal[p] - diagonal[q]
}

/// The h direction of a unit step in the pair's split: +1 at p, −1 at q.
fn split_of(m: usize, [p, q]: [usize; 2]) -> Vec<f64> {
    #[expect(clippy::disallowed_macros, reason = "n_mo doubles on the host")]
    let mut along = vec![0.0; m];
    (along[p], along[q]) = (1.0, -1.0);
    along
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
    /// Takes `u` and diag(`along`) up through the host end.
    fn upload_turn(&mut self, u: &[f64], along: &[f64]) -> Status {
        let (m, m2) = (self.e.m, self.e.pairing.m2);
        let mut end = fb_mcscf::home(self.host, "nevpt2 degenerate pairs'");
        end[..m2].copy_from_slice(u);
        end[m2..2 * m2].fill(0.0);
        for (r, a) in along.iter().enumerate() {
            end[m2 + r * (m + 1)] = *a;
        }
        *self.host = Some(turn_read!(self.gpu.stream().upload(&mut self.to.ud, end)?)?);
        Ok(())
    }

    /// Forms the turned point (Uᵀ h U, Uᵀ B_Q U).
    fn turn_point(&mut self) -> Status {
        let (gpu, to) = (self.gpu, &mut self.to);
        let (mi, qi, qmi, stride) = (self.e.mi, self.e.qi, self.e.qmi, self.e.stride);
        let (m2, bq) = (self.e.pairing.m2, self.e.pairing.bq);
        let u = part(&to.ud, 0, m2);
        // (Uᵀ h U, Uᵀ B_Q U): B U as rows (Q, p), then each r slab by U.
        // Not fb_recipes::congruence: (Uᵀ h) U associates the other way.
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            mi,
            mi,
            1.0,
            &u,
            mi,
            &self.at.h_mo,
            mi,
            0.0,
            &mut to.w,
            mi,
        )?;
        let mut turned_h = part_mut(&mut to.point, 0, m2);
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            mi,
            mi,
            1.0,
            &to.w,
            mi,
            &u,
            mi,
            0.0,
            &mut turned_h,
            mi,
        )?;
        gpu.gemm(
            OP_N,
            OP_N,
            qmi,
            mi,
            mi,
            1.0,
            &self.at.b_mo,
            qmi,
            &u,
            mi,
            0.0,
            &mut to.w,
            qmi,
        )?;
        let mut turned_b = part_mut(&mut to.point, m2, bq);
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            qi,
            mi,
            mi,
            1.0,
            &to.w,
            qi,
            stride,
            &u,
            mi,
            0,
            0.0,
            &mut turned_b,
            qi,
            stride,
            mi,
        )
    }

    /// Runs the product at the turned point along the direction, Ḃ = 0 and
    /// ċ = 0: its E_corr there and, at a QD state, its weight row ṗ.
    fn product_at(&mut self) -> Result<(f64, Vec<f64>)> {
        let (gpu, f) = (self.gpu, self.f);
        let (m2, bq, n_det) = (self.e.pairing.m2, self.e.pairing.bq, self.e.pairing.n_det);
        gpu.stream().zero(&mut self.to.w)?;
        let direction = part(&self.to.ud, m2, m2);
        let turned = (part(&self.to.point, 0, m2), part(&self.to.point, m2, bq));
        let along = (
            direction,
            part(&self.to.w, 0, bq),
            part(&self.to.zero, m2, n_det),
        );
        Ok(match self.qd {
            None => (
                pc_hessian_product(
                    gpu,
                    f,
                    turned,
                    (&mut *self.sigma, self.strings),
                    part(&self.at.vector, 0, n_det),
                    part(&self.to.zero, 0, m2),
                    self.settings,
                    along,
                    &mut self.to.product,
                    (
                        &mut *self.host,
                        &mut *self.host_info,
                        &mut *self.work,
                        self.pool,
                    ),
                    &mut *self.scratch,
                    &mut *self.info,
                )?
                .energies
                .total,
                Vec::new(),
            ),
            Some(Qd {
                weights, w: w_qd, ..
            }) => {
                let none = part(&self.to.zero, 0, 0);
                let got = qd_pc_hessian_product(
                    gpu,
                    f,
                    turned,
                    (&mut *self.sigma, self.strings),
                    (weights, part(&self.at.vector, 0, n_det)),
                    (w_qd, part(&self.to.zero, 0, m2)),
                    self.settings,
                    (along.0, along.1, along.2, None),
                    (none, none, none),
                    &mut self.to.product,
                    (
                        &mut *self.host,
                        &mut *self.host_info,
                        &mut *self.work,
                        self.pool,
                    ),
                    &mut *self.scratch,
                    &mut *self.info,
                )?;
                let total = (w_qd.iter().zip(&got.adjoint.walked))
                    .map(|(w, e)| w * e.total)
                    .sum();
                (total, got.p_dot)
            }
        })
    }

    /// Turns the product back, U · Uᵀ on h̄'s and each Λ_Q's change, into
    /// the point's place, ẏ as it stands beside them.
    fn turn_back(&mut self) -> Status {
        let (gpu, to) = (self.gpu, &mut self.to);
        let (mi, qi, qmi, stride) = (self.e.mi, self.e.qi, self.e.qmi, self.e.stride);
        let (m2, bq, n_det) = (self.e.pairing.m2, self.e.pairing.bq, self.e.pairing.n_det);
        let u = part(&to.ud, 0, m2);
        // Not fb_recipes::congruence: (U h̄) Uᵀ associates the other way.
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            mi,
            mi,
            1.0,
            &u,
            mi,
            &to.product,
            mi,
            0.0,
            &mut to.w,
            mi,
        )?;
        let mut back_h = part_mut(&mut to.point, 0, m2);
        gpu.gemm(
            OP_N,
            OP_T,
            mi,
            mi,
            mi,
            1.0,
            &to.w,
            mi,
            &u,
            mi,
            0.0,
            &mut back_h,
            mi,
        )?;
        let lambda = part(&to.product, m2, bq);
        gpu.gemm(
            OP_N, OP_T, qmi, mi, mi, 1.0, &lambda, qmi, &u, mi, 0.0, &mut to.w, qmi,
        )?;
        let mut back_b = part_mut(&mut to.point, m2, bq);
        gpu.gemm_strided_batched(
            OP_N,
            OP_T,
            qi,
            mi,
            mi,
            1.0,
            &to.w,
            qi,
            stride,
            &u,
            mi,
            0,
            0.0,
            &mut back_b,
            qi,
            stride,
            mi,
        )?;
        let y = part(&to.product, m2 + bq, n_det);
        gpu.stream()
            .copy_device(&mut part_mut(&mut to.point, m2 + bq, n_det), &y)
    }

    /// Runs the product at C U along diag(along) there: h̄'s change's
    /// diagonal, and with `paired` ⟨t_j, U P Uᵀ⟩ over every j.
    fn product_in(
        &mut self,
        u: &[f64],
        along: &[f64],
        paired: bool,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let m = self.e.m;
        let (m2, bq, n_det, k) = (
            self.e.pairing.m2,
            self.e.pairing.bq,
            self.e.pairing.n_det,
            self.e.pairing.k,
        );
        self.upload_turn(u, along)?;
        self.turn_point()?;
        let (total, p_dot) = self.product_at()?;
        self.rotation_shift = self.rotation_shift.max((total - self.energy).abs());
        let h_bar = read(self.gpu, self.host, &part(&self.to.product, 0, m2))?;
        let diagonal = (0..m).map(|r| h_bar[r * (m + 1)]).collect();
        if !paired {
            return Ok((diagonal, Vec::new()));
        }
        self.turn_back()?;
        let back = part(&self.to.point, 0, m2 + bq + n_det);
        pair_with(
            self.gpu,
            &self.stacks,
            &self.e.pairing,
            &back,
            0,
            1,
            &mut self.to.column,
        )?;
        let mut paired = read(self.gpu, self.host, &part(&self.to.column, 0, k))?;
        // The weight slot's share, ⟨ẇ^j, ṗ⟩, ṗ the reading's ∂p/∂δ_P.
        if let Some(w_dot) = self.qd.and_then(|qd| qd.w_dot) {
            let n = p_dot.len();
            for (j, g) in paired.iter_mut().enumerate() {
                *g += (w_dot[j * n..(j + 1) * n].iter().zip(&p_dot))
                    .map(|(w, p)| w * p)
                    .sum::<f64>();
            }
        }
        Ok((diagonal, paired))
    }

    /// Takes each pair's own three readings: the splits at 0, π/4 (M_PP,
    /// with G^P) and π/8 (M^dP).
    fn own_readings(&mut self, pairs: &[[usize; 2]], t: &mut Tables) -> Status {
        let (m, k, np) = (self.e.m, self.e.pairing.k, pairs.len());
        let Tables { mm, mixed, g } = t;
        for (at, &pair) in pairs.iter().enumerate() {
            let along = split_of(m, pair);
            let mut u = identity(m);
            let dd = split_in(&self.product_in(&u, &along, false)?.0, pair);
            turn(&mut u, m, pair, TURN);
            let (diagonal, paired) = self.product_in(&u, &along, true)?;
            mm[at * (np + 1)] = split_in(&diagonal, pair);
            g[at * k..(at + 1) * k].copy_from_slice(&paired);
            turn(&mut u, m, pair, HALF_TURN);
            let half = split_in(&self.product_in(&u, &along, false)?.0, pair);
            mixed[at] = half - 0.5 * (dd + mm[at * (np + 1)]);
        }
        Ok(())
    }

    /// Reads M_PP' of disjoint pairs: P with as many of its partners not
    /// yet read as are disjoint from each other, turned by π/4 at once.
    fn disjoint_partners(&mut self, pairs: &[[usize; 2]], mm: &mut [f64]) -> Status {
        let (m, np) = (self.e.m, pairs.len());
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
                let diagonal = self.product_in(&u, &split_of(m, pairs[at]), false)?.0;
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
    fn sharing_partners(&mut self, pairs: &[[usize; 2]], mm: &mut [f64]) -> Status {
        let (m, np) = (self.e.m, pairs.len());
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
                let diagonal = self.product_in(&u, &along, false)?.0;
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
fn pairs_part(k: usize, phi: &[f64], split: &[f64], t: &Tables, out: &mut [f64]) {
    let Tables { mm, mixed, g } = t;
    let np = mixed.len();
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

/// Returns a degenerate inactive pair's own terms (the module's "A
/// degenerate inactive pair") over the k coordinates.
///
/// `pairs` is [`degenerate_pairs`]', `phi` and `split` φ^P_i and d^P_i,
/// `i + k P`, the coordinates' f^(i)_pq and split change; `energy` E_corr
/// at the point `(h_mo, b_mo, vector)`, `stacks` the coordinates' ḣ, Ḃ and
/// ċ (the total tangent's) that each π/4 reading is paired with. Each
/// reading is one [`pc_hessian_product`] at z = 0 and one direction, at
/// `batch`, the floor `floor` and `lwork`, in its scratch, host end,
/// `work`, `pool` and `info`; `held` holds [`degenerate_scratch`]'s device
/// doubles and the host end the more of its pinned ones and the product's.
/// Three products a pair, one a group of disjoint partners, one a pair
/// sharing an orbital with it.
///
/// **At a QD state** `qd` is the roots' weights and W (`n × n`,
/// symmetric, term (i)'s), `vector` every root's CI vector, root after
/// root, `stacks`' ċ every root's, and `energy` E_corr\[W\] = Σ W_rs
/// H_eff,rs at the point: each reading is one [`qd_pc_hessian_product`]
/// at z = 0 along (diag, 0, 0) with no partners and no weight slot, the
/// same terms of tr(W H_eff), every element a resolvent in f^SA's blocks
/// (`docs/nevpt2_hessian.md`, "A degenerate inactive pair"); its scratch
/// is that product's, `n_det` in [`degenerate_scratch`] every root's.
/// At dynamic weights `qd`'s third entry is the coordinates' weight slot,
/// ẇ^j_r at `r + n j` (the stacks' ẇ, whose share of f^SA's tangent
/// `phi` and `split` hold), and each π/4 reading's pairing gains
/// ⟨ẇ^j, ṗ⟩ over the reading's ṗ = ∂p/∂δ_P; `None` at fixed weights.
///
/// # Errors
/// `InvalidConfig` for a scratch or a host end under
/// [`degenerate_scratch`]'s or an extent past the BLAS's 32-bit dispatch;
/// [`pc_hessian_product`]'s or [`qd_pc_hessian_product`]'s; a gemm's, a
/// copy's, a zero's or a read's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(
    eq!(phi.len(), pairs.len() * (stacks.0.len() / h_mo.len()))
        && eq!(split.len(), phi.len()),
    "φ and d are k a pair"
)]
#[debug_requires(eq!(h_mo.len(), f.n_mo() * f.n_mo()), "h is n_mo²")]
#[debug_requires(eq!(b_mo.len(), f.counts.aux * h_mo.len()), "B is n_aux n_mo²")]
#[debug_requires(
    qd.is_none_or(|(weights, w, _)| w.len() == weights.len() * weights.len()
        && vector.len() % weights.len().max(1) == 0),
    "W is n × n and the vectors a root each"
)]
#[debug_requires(
    qd.and_then(|(_, _, w_dot)| w_dot).is_none_or(|w_dot| qd.is_some_and(|(weights, _, _)| {
        w_dot.len() * h_mo.len() == weights.len() * stacks.0.len()
    })),
    "ẇ is one number a root and coordinate"
)]
#[debug_requires(
    eq!(stacks.0.len() % h_mo.len(), 0)
        && eq!(stacks.1.len() * h_mo.len(), stacks.0.len() * b_mo.len())
        && eq!(stacks.2.len() * h_mo.len(), stacks.0.len() * vector.len()),
    "the stacks are whole coordinates"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[expect(
    clippy::type_complexity,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn degenerate_terms<H, I>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (vector, qd): (Part<'_, f64>, Option<(&[f64], &[f64], Option<&[f64]>)>),
    (batch, floor, lwork): (Batch, f64, usize),
    (pairs, phi, split, energy): (&[[usize; 2]], &[f64], &[f64], f64),
    stacks: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    held: &mut impl DeviceSliceMut<f64>,
    (host, host_info, work, pool): (&mut Option<H>, &mut Option<I>, &mut [f64], &HeldPool),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<DegenerateTerms>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (m, q, n_det) = (f.n_mo(), f.counts.aux, vector.len());
    let (m2, bq) = (m * m, q * m * m);
    let k = stacks.0.len() / m2;
    let np = pairs.len();
    #[expect(clippy::disallowed_macros, reason = "the part, k² on the host")]
    let mut out = DegenerateTerms {
        part: vec![0.0; k * k],
        rotation_shift: 0.0,
    };
    if np == 0 {
        return Ok(out);
    }
    let (need, pinned) = degenerate_scratch(f, n_det, k);
    let room = host.as_ref().map_or(0, HostSlice::len);
    if held.len() < need || room < pinned {
        return Err(Error::config(format!(
            "nevpt2 degenerate pairs: the scratch is {} doubles and the host end {room}, under \
             the {need} and {pinned} they take",
            held.len()
        )));
    }
    let e = turn_extents(m, q, n_det, k)?;
    let (t_h, t_b, t_c) = stacks;
    let (ud, mut rest) = split_at_mut(held, 2 * m2);
    let (point, mut rest) = split_at_mut(&mut rest, m2 + bq + n_det);
    let (w, mut rest) = split_at_mut(&mut rest, bq);
    let (mut zero, mut rest) = split_at_mut(&mut rest, m2 + n_det);
    let (product, column) = split_at_mut(&mut rest, product_len(f, n_det));
    gpu.stream().zero(&mut zero)?;
    let mut readings = Readings {
        gpu,
        f,
        e,
        at: Point { h_mo, b_mo, vector },
        sigma,
        strings,
        qd: qd.map(|(weights, w, w_dot)| Qd { weights, w, w_dot }),
        settings: (batch, floor, lwork),
        stacks: Stacks { t_h, t_b, t_c },
        energy,
        to: Tenants {
            ud,
            point,
            w,
            zero,
            product,
            column,
        },
        host,
        host_info,
        work,
        pool,
        scratch,
        info,
        rotation_shift: 0.0,
    };

    #[expect(
        clippy::disallowed_macros,
        reason = "np², np and np k doubles on the host"
    )]
    let mut tables = Tables {
        mm: vec![0.0; np * np],
        mixed: vec![0.0; np],
        g: vec![0.0; np * k],
    };
    readings.own_readings(pairs, &mut tables)?;
    readings.disjoint_partners(pairs, &mut tables.mm)?;
    readings.sharing_partners(pairs, &mut tables.mm)?;
    out.rotation_shift = readings.rotation_shift;
    pairs_part(k, phi, split, &tables, &mut out.part);
    Ok(out)
}
