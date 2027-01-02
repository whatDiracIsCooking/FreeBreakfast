//! A degenerate pair's terms with the derivative of B as W and T.
//!
//! [`degenerate_terms`] is `fb_mrpt::nevpt2::hessian::degenerate_terms`
//! (`mrpt/gpu/src/nevpt2/hessian/degenerate.rs`, whose module doc has the
//! terms), copied at 31f766bfb. One pairing differs, each pair's π/4
//! reading's: with Ḃ_i = W_i + O(B, T_i) and Λ̇_P the reading's Λ̇ turned
//! back,
//!
//! ```text
//! ⟨Ḃ_i, Λ̇_P⟩ = ⟨W_i, Λ̇_P⟩ + ⟨T_i, O*_B(Λ̇_P)⟩
//! ```
//!
//! The second term is taken in the reading. The first waits for a walk of
//! the atoms, which makes W: the Λ̇_P stand `b` at a time in `b` slabs, and
//! a walk pairs them all. The turned B takes the last of those slabs, so a
//! batch of one adds none to today's.

use std::ops::DerefMut;

use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::chunk_ranges;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T, Part, PartMut,
    part, part_mut, split_at_mut,
};
use fb_core_gpu::turn_read;
use fb_mrpt::class::Batch;
use fb_mrpt::functional::Functional;
use fb_mrpt::nevpt2::hessian::degenerate_scratch;
use fb_mrpt::nevpt2::hessian_product::{pc_hessian_product, product_len, qd_pc_hessian_product};
use fb_mrpt::nevpt2::pc_adjoint::HeldPool;

use crate::transform::{Extents, one_index_adjoint, one_index_adjoint_symmetric};

/// What [`degenerate_terms`] returns.
#[derive(Clone, Debug, Default)]
pub struct Terms {
    /// The pairs' part, `k × k` column-major.
    pub part: Vec<f64>,
    /// The largest |E_corr(C U) − `energy`|.
    pub rotation_shift: f64,
    pub products: usize,
    pub walks: usize,
    /// max |·| of G's two shares, ⟨T, O*_B(Λ̇)⟩ and ⟨W, Λ̇⟩, and of G.
    pub shares: [f64; 3],
    /// ⟨W_i, Λ̇_P⟩ + ⟨T_i, O*_B(Λ̇_P)⟩, `i + k P`.
    pub pairing: Vec<f64>,
    /// O*_B's symmetric form against the full one, relative, the largest.
    pub asymmetry: f64,
}

/// The `(device, pinned)` doubles [`degenerate_terms`] takes at `b` pairs a
/// walk: today's, `b − 1` more slabs and columns, and O*_B twice, the second
/// a check's.
#[must_use]
pub fn scratch_len(f: &Functional, n_det: usize, k: usize, b: usize) -> (usize, usize) {
    let m2 = f.n_mo().pow(2);
    let (device, pinned) = degenerate_scratch(f, n_det, k);
    // ẏ is paired where the product leaves it, so its copy goes.
    let more = (b - 1) * (f.counts.aux * m2 + k) + 2 * m2 - n_det;
    (device + more, pinned.max(b * k))
}

/// The point the readings are taken at: h, B and the CI vectors.
struct Point<'a> {
    h_mo: Part<'a, f64>,
    b_mo: Part<'a, f64>,
    vector: Part<'a, f64>,
}

/// A QD state's operands: the roots' weights, W and the weight slot.
#[derive(Clone, Copy)]
struct Qd<'a> {
    weights: &'a [f64],
    w: &'a [f64],
    w_dot: Option<&'a [f64]>,
}

/// The coordinates' ḣ, T = τ + κ and ċ.
struct Stacks<'a> {
    t_h: Part<'a, f64>,
    t_t: Part<'a, f64>,
    t_c: Part<'a, f64>,
}

/// The held scratch a reading writes.
struct Tenants<'a> {
    /// U and the direction.
    ud: PartMut<'a, f64>,
    /// The turned h, then h̄'s change turned back.
    h: PartMut<'a, f64>,
    /// The batch's Λ̇ turned back; its last slab the turned B before that.
    lambda: PartMut<'a, f64>,
    /// A turn's work.
    w: PartMut<'a, f64>,
    zero: PartMut<'a, f64>,
    product: PartMut<'a, f64>,
    /// O*_B(Λ̇), and by its symmetric form.
    adjoint: PartMut<'a, f64>,
    /// A batch's columns of `k`.
    column: PartMut<'a, f64>,
}

/// The pairs' host tables: M_PP' (`np × np`), M^dP (`np`) and G^P_j (`k` a
/// pair).
struct Tables {
    mm: Vec<f64>,
    mixed: Vec<f64>,
    g: Vec<f64>,
}

/// The lengths and the extents the BLAS takes.
#[derive(Clone, Copy)]
struct Lens {
    e: Extents,
    m: usize,
    m2: usize,
    bq: usize,
    n_det: usize,
    k: usize,
    b: usize,
}

/// What every reading of [`degenerate_terms`] takes, and what they count.
struct Readings<'a, 's, H, I, S, N> {
    gpu: &'a GpuResources,
    f: &'a Functional,
    l: Lens,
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
    out: Terms,
}

fn narrow(n: usize) -> i32 {
    i32::try_from(n).expect("a 32-bit extent")
}

/// max |x|.
fn largest(x: &[f64]) -> f64 {
    fb_core::primitives::max_abs(x)
}

/// `from` on the host through the pinned end.
fn read<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    host: &mut Option<H>,
    from: &impl DeviceSlice<f64>,
) -> Result<Vec<f64>> {
    let end = host.take().expect("the host end is home");
    let end = turn_read!(gpu.stream().download(end, from)?)?;
    let got = end[..from.len()].to_vec();
    *host = Some(end);
    Ok(got)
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

/// The split of `diagonal` over the pair.
fn split_in(diagonal: &[f64], [p, q]: [usize; 2]) -> f64 {
    diagonal[p] - diagonal[q]
}

/// The h direction of a unit step in the pair's split: +1 at p, −1 at q.
fn split_of(m: usize, [p, q]: [usize; 2]) -> Vec<f64> {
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
        let (m, m2) = (self.l.m, self.l.m2);
        let mut end = self.host.take().expect("the host end is home");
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
        let (mi, qi, qmi, stride) = (
            self.l.e.mi,
            self.l.e.qi,
            self.l.e.qmi,
            i64::from(self.l.e.qmi),
        );
        let (m2, bq) = (self.l.m2, self.l.bq);
        let u = part(&to.ud, 0, m2);
        let last = (self.l.b - 1) * bq;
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
        let mut turned_h = part_mut(&mut to.h, 0, m2);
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
        let mut turned_b = part_mut(&mut to.lambda, last, bq);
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
        let (m2, bq, n_det) = (self.l.m2, self.l.bq, self.l.n_det);
        gpu.stream().zero(&mut self.to.w)?;
        let direction = part(&self.to.ud, m2, m2);
        let last = (self.l.b - 1) * bq;
        let turned = (part(&self.to.h, 0, m2), part(&self.to.lambda, last, bq));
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
    /// the turned point's places.
    fn turn_back(&mut self) -> Status {
        let (gpu, to) = (self.gpu, &mut self.to);
        let (mi, qi, qmi, stride) = (
            self.l.e.mi,
            self.l.e.qi,
            self.l.e.qmi,
            i64::from(self.l.e.qmi),
        );
        let (m2, bq) = (self.l.m2, self.l.bq);
        let u = part(&to.ud, 0, m2);
        let last = (self.l.b - 1) * bq;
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
        let mut back_h = part_mut(&mut to.h, 0, m2);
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
        let mut back_b = part_mut(&mut to.lambda, last, bq);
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
        )
    }

    /// Runs the product at C U along diag(along) there: h̄'s change's
    /// diagonal and, at a QD state, ṗ.
    fn product_in(&mut self, u: &[f64], along: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        let Lens { m, m2, .. } = self.l;
        self.upload_turn(u, along)?;
        self.turn_point()?;
        let (total, p_dot) = self.product_at()?;
        self.out.products += 1;
        let shift = (total - self.energy).abs();
        self.out.rotation_shift = self.out.rotation_shift.max(shift);
        let h_bar = read(self.gpu, self.host, &part(&self.to.product, 0, m2))?;
        Ok(((0..m).map(|r| h_bar[r * (m + 1)]).collect(), p_dot))
    }

    /// The product just run, turned back and paired with every t_j, but for
    /// its ⟨W_j, Λ̇⟩; Λ̇ stays in the last slab.
    fn paired(&mut self, p_dot: &[f64]) -> Result<Vec<f64>> {
        self.turn_back()?;
        let Lens {
            e,
            m2,
            bq,
            n_det,
            k,
            b,
            ..
        } = self.l;
        let (gpu, to, ki) = (self.gpu, &mut self.to, narrow(k));
        let mut column = part_mut(&mut to.column, 0, k);
        let mut row = |stack: &Part<'_, f64>, x: &Part<'_, f64>, n: usize, beta: f64| {
            gpu.gemv(
                OP_T,
                narrow(n),
                ki,
                1.0,
                stack,
                narrow(n),
                x,
                beta,
                &mut column,
            )
        };
        row(&self.stacks.t_h, &part(&to.h, 0, m2), m2, 0.0)?;
        let y = part(&to.product, m2 + bq, n_det);
        row(&self.stacks.t_c, &y, n_det, 1.0)?;
        let mut g = read(gpu, self.host, &part(&to.column, 0, k))?;

        let lambda = part(&to.lambda, (b - 1) * bq, bq);
        let (mut full, mut half) = split_at_mut(&mut to.adjoint, m2);
        one_index_adjoint(gpu, e, &self.at.b_mo, &lambda, &mut full)?;
        one_index_adjoint_symmetric(gpu, e, &self.at.b_mo, &lambda, &mut half)?;
        let mut column = part_mut(&mut to.column, 0, k);
        let m2i = narrow(m2);
        gpu.gemv(
            OP_T,
            m2i,
            ki,
            1.0,
            &self.stacks.t_t,
            m2i,
            &full,
            0.0,
            &mut column,
        )?;
        let share = read(gpu, self.host, &part(&to.column, 0, k))?;
        g.iter_mut().zip(&share).for_each(|(g, s)| *g += s);
        let (full, half) = (read(gpu, self.host, &full)?, read(gpu, self.host, &half)?);
        let off: Vec<f64> = full.iter().zip(&half).map(|(x, y)| x - y).collect();
        self.out.asymmetry = self.out.asymmetry.max(largest(&off) / largest(&full));
        self.out.shares[0] = self.out.shares[0].max(largest(&share));
        self.out.pairing.extend(&share);

        // The weight slot's share, ⟨ẇ^j, ṗ⟩, ṗ the reading's ∂p/∂δ_P.
        if let Some(w_dot) = self.qd.and_then(|qd| qd.w_dot) {
            for (g, w) in g.iter_mut().zip(w_dot.chunks(p_dot.len())) {
                *g += w.iter().zip(p_dot).map(|(w, p)| w * p).sum::<f64>();
            }
        }
        Ok(g)
    }

    /// Takes each pair's own three readings: the splits at 0, π/8 (M^dP)
    /// and, last, π/4 (M_PP, with G^P), whose Λ̇ the batch's walk takes
    /// before the last slab is written again.
    fn own_readings<W>(&mut self, pairs: &[[usize; 2]], t: &mut Tables, walk: &mut W) -> Status
    where
        W: FnMut(&GpuResources, Part<'_, f64>, &mut PartMut<'_, f64>, &mut S) -> Status,
    {
        let Lens { m, bq, k, b, .. } = self.l;
        let np = pairs.len();
        let Tables { mm, mixed, g } = t;
        for batch in chunk_ranges(0..np, b) {
            // The batch's slabs are the last ones, the last pair's in place.
            let first = b - batch.len();
            for (to, at) in (first..).zip(batch.clone()) {
                let pair = pairs[at];
                let along = split_of(m, pair);
                let mut u = identity(m);
                let dd = split_in(&self.product_in(&u, &along)?.0, pair);
                turn(&mut u, m, pair, HALF_TURN);
                let half = split_in(&self.product_in(&u, &along)?.0, pair);
                turn(&mut u, m, pair, TURN);
                let (diagonal, p_dot) = self.product_in(&u, &along)?;
                mm[at * (np + 1)] = split_in(&diagonal, pair);
                mixed[at] = half - 0.5 * (dd + mm[at * (np + 1)]);
                g[at * k..(at + 1) * k].copy_from_slice(&self.paired(&p_dot)?);
                if to + 1 < b {
                    let (mut before, last) = split_at_mut(&mut self.to.lambda, (b - 1) * bq);
                    let mut slab = part_mut(&mut before, to * bq, bq);
                    self.gpu.stream().copy_device(&mut slab, &last)?;
                }
            }
            let len = batch.len() * k;
            let lambda = part(&self.to.lambda, first * bq, batch.len() * bq);
            let mut column = part_mut(&mut self.to.column, 0, len);
            walk(self.gpu, lambda, &mut column, self.scratch)?;
            self.out.walks += 1;
            let share = read(self.gpu, self.host, &column)?;
            self.out.shares[1] = self.out.shares[1].max(largest(&share));
            for of in [&mut *g, &mut self.out.pairing] {
                let of = &mut of[batch.start * k..batch.end * k];
                of.iter_mut().zip(&share).for_each(|(g, s)| *g += s);
            }
        }
        self.out.shares[2] = largest(g);
        Ok(())
    }

    /// Reads M_PP' of disjoint pairs: P with as many of its partners not
    /// yet read as are disjoint from each other, turned by π/4 at once.
    fn disjoint_partners(&mut self, pairs: &[[usize; 2]], mm: &mut [f64]) -> Status {
        let (m, np) = (self.l.m, pairs.len());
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
    fn sharing_partners(&mut self, pairs: &[[usize; 2]], mm: &mut [f64]) -> Status {
        let (m, np) = (self.l.m, pairs.len());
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
/// The pairs' terms, as `fb_mrpt`'s `degenerate_terms` takes its arguments
/// but for three: `stacks`' second is T, `n_mo²` a coordinate, and not Ḃ;
/// `b` is the pairs a walk takes; and `walk(gpu, Λ̇, column, scratch)`
/// writes `⟨W_i, Λ̇_P⟩`, `k` a slab of Λ̇, into `column`, free to write
/// `scratch`, the product's. `held` holds [`scratch_len`].
///
/// # Errors
/// `InvalidConfig` for a scratch under [`scratch_len`]'s; the products', a
/// gemm's, a copy's and the walk's.
#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "the crate's own"
)]
pub fn degenerate_terms<H, I, S: DeviceSliceMut<f64>, W>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (vector, qd): (Part<'_, f64>, Option<(&[f64], &[f64], Option<&[f64]>)>),
    settings: (Batch, f64, usize),
    (pairs, phi, split, energy): (&[[usize; 2]], &[f64], &[f64], f64),
    (t_h, t_t, t_c): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    (b, walk): (usize, &mut W),
    held: &mut impl DeviceSliceMut<f64>,
    (host, host_info, work, pool): (&mut Option<H>, &mut Option<I>, &mut [f64], &HeldPool),
    scratch: &mut S,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<Terms>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    W: FnMut(&GpuResources, Part<'_, f64>, &mut PartMut<'_, f64>, &mut S) -> Status,
{
    let (m, q, n_det, np) = (f.n_mo(), f.counts.aux, vector.len(), pairs.len());
    let (m2, bq) = (m * m, q * m * m);
    let k = t_h.len() / m2;
    let (need, pinned) = scratch_len(f, n_det, k, b);
    let room = host.as_ref().map_or(0, HostSlice::len);
    if held.len() < need || room < pinned {
        return Err(Error::config(format!(
            "degenerate pairs: {} doubles and a host end of {room}, under {need} and {pinned}",
            held.len()
        )));
    }
    let (ud, mut rest) = split_at_mut(held, 2 * m2);
    let (h, mut rest) = split_at_mut(&mut rest, m2);
    let (lambda, mut rest) = split_at_mut(&mut rest, b * bq);
    let (w, mut rest) = split_at_mut(&mut rest, bq);
    let (mut zero, mut rest) = split_at_mut(&mut rest, m2 + n_det);
    let (product, mut rest) = split_at_mut(&mut rest, product_len(f, n_det));
    let (adjoint, column) = split_at_mut(&mut rest, 2 * m2);
    gpu.stream().zero(&mut zero)?;
    let mut readings = Readings {
        gpu,
        f,
        l: Lens {
            e: Extents::new(m, q),
            m,
            m2,
            bq,
            n_det,
            k,
            b,
        },
        at: Point { h_mo, b_mo, vector },
        sigma,
        strings,
        qd: qd.map(|(weights, w, w_dot)| Qd { weights, w, w_dot }),
        settings,
        stacks: Stacks { t_h, t_t, t_c },
        energy,
        to: Tenants {
            ud,
            h,
            lambda,
            w,
            zero,
            product,
            adjoint,
            column,
        },
        host,
        host_info,
        work,
        pool,
        scratch,
        info,
        out: Terms {
            part: vec![0.0; k * k],
            ..Terms::default()
        },
    };
    let mut tables = Tables {
        mm: vec![0.0; np * np],
        mixed: vec![0.0; np],
        g: vec![0.0; np * k],
    };
    readings.own_readings(pairs, &mut tables, walk)?;
    readings.disjoint_partners(pairs, &mut tables.mm)?;
    readings.sharing_partners(pairs, &mut tables.mm)?;
    let mut out = readings.out;
    pairs_part(k, phi, split, &tables, &mut out.part);
    Ok(out)
}
