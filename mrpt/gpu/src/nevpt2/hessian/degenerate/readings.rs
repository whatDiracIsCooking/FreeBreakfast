//! Takes the readings of a batch of degenerate pairs, [`degenerate_terms`]'
//! first function, and the walk that pairs their Λ̇ with the coordinates'
//! Ḃ, its second.
//!
//! [`degenerate_terms`]: super::degenerate_terms

use std::ops::{DerefMut, Range};

use contracts::debug_requires;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T, Part, PartMut,
    part, part_mut, split_at_mut,
};
use fb_core_gpu::turn_read;

use crate::class::Batch;
use crate::functional::Functional;
use crate::nevpt2::adjoint::read;
use crate::nevpt2::hessian_product::{pc_hessian_product, product_len, qd_pc_hessian_product};
use crate::nevpt2::pc_adjoint::HeldPool;

/// What every reading of a degenerate pair is taken at and paired with.
#[derive(Clone, Copy)]
pub struct ReadingPoint<'a> {
    /// The functional's shape.
    pub f: &'a Functional,
    /// h, `n_mo²`.
    pub h_mo: Part<'a, f64>,
    /// B, `n_aux n_mo²`.
    pub b_mo: Part<'a, f64>,
    /// The CI vector, at a QD state every root's, root after root.
    pub vector: Part<'a, f64>,
    /// The α and β strings.
    pub strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    /// A QD state's operands, `None` at one root.
    pub qd: Option<QdReading<'a>>,
    /// The products' batch.
    pub batch: Batch,
    /// The products' conditioning floor.
    pub floor: f64,
    /// The products' syevd work.
    pub lwork: usize,
    /// E_corr at the point, tr(W H_eff) at a QD state.
    pub energy: f64,
    /// The k coordinates' ḣ, `n_mo²` each.
    pub h_dot: Part<'a, f64>,
    /// The coordinates' ċ, a `vector` each.
    pub c_dot: Part<'a, f64>,
}

impl ReadingPoint<'_> {
    /// The coordinates' count.
    fn k(&self) -> usize {
        self.h_dot.len() / self.h_mo.len()
    }
}

/// A QD state's operands of a reading.
#[derive(Clone, Copy)]
pub struct QdReading<'a> {
    /// The roots' weights.
    pub weights: &'a [f64],
    /// W, `n × n` and symmetric.
    pub w: &'a [f64],
    /// At dynamic weights the coordinates' weight slot, ẇ^j_r at `r + n j`.
    pub w_dot: Option<&'a [f64]>,
}

/// What the readings run through: the sigma, the products' scratch and
/// host ends, and the readings' own scratch.
pub struct ReadingRun<'a, 's, H, I, D, S, N> {
    /// The sigma.
    pub sigma: &'a mut Sigma<'s>,
    /// The host end, the more of [`degenerate_readings_scratch`]'s pinned
    /// doubles and the product's.
    pub host: &'a mut Option<H>,
    /// The flag's host end.
    pub host_info: &'a mut Option<I>,
    /// The product's host work.
    pub work: &'a mut [f64],
    /// The product's slabs.
    pub pool: &'a HeldPool,
    /// The readings' own device doubles, [`degenerate_readings_scratch`]'s
    /// at no pair; nothing is read of it after a call.
    pub held: &'a mut D,
    /// The product's device scratch.
    pub scratch: &'a mut S,
    /// The solver's flag.
    pub info: &'a mut N,
}

/// What the readings of `pairs` have found, filled a batch at a time.
///
/// [`degenerate_readings`] writes a batch's readings,
/// [`PairReadings::add_walk`] adds its ⟨Ḃ_i, Λ̇_P⟩, and
/// [`degenerate_part`](super::degenerate_part) sums the terms once every
/// pair has both.
#[derive(Clone, Debug)]
pub struct PairReadings<'a> {
    pub(super) pairs: &'a [[usize; 2]],
    pub(super) k: usize,
    /// M_PP a pair.
    pub(super) own: Vec<f64>,
    /// M^dP a pair.
    pub(super) mixed: Vec<f64>,
    /// G^P_i at `i + k P`.
    pub(super) g: Vec<f64>,
    /// The largest shift of E_corr a turned basis has shown.
    pub(super) rotation_shift: f64,
}

impl<'a> PairReadings<'a> {
    /// No reading yet of `pairs`, [`degenerate_pairs`]', over `k`
    /// coordinates.
    ///
    /// [`degenerate_pairs`]: super::degenerate_pairs
    #[must_use]
    pub fn new(pairs: &'a [[usize; 2]], k: usize) -> Self {
        let zeros = |len: usize| (0..len).map(|_| 0.0).collect();
        Self {
            pairs,
            k,
            own: zeros(pairs.len()),
            mixed: zeros(pairs.len()),
            g: zeros(k * pairs.len()),
            rotation_shift: 0.0,
        }
    }

    /// Adds the walk's rows ⟨Ḃ_i, Λ̇_P⟩ of the pairs `batch`, `i + k P`
    /// over the batch, to theirs: once a batch, after its readings, which
    /// overwrite them.
    #[debug_requires(
        le!(batch.start, batch.end) && le!(batch.end, self.pairs.len())
            && eq!(rows.len(), batch.len() * self.k),
        "the batch is of the pairs and the rows k a pair"
    )]
    pub fn add_walk(&mut self, batch: Range<usize>, rows: &[f64]) {
        let g = &mut self.g[batch.start * self.k..batch.end * self.k];
        g.iter_mut().zip(rows).for_each(|(g, row)| *g += row);
    }
}

/// Returns the `(device, pinned)` doubles [`degenerate_readings`] takes at
/// `b` pairs a batch beside the product's scratch, over `n_det`
/// determinants and `k` coordinates.
///
/// On the device they are the b slabs of Λ̇ (`n_aux n_mo²` each), then
/// [`ReadingRun::held`]'s, which no b moves, as the turned B takes the
/// batch's last slab: U and the direction (`n_mo²` each), the turned h, a
/// turn's work (`n_aux n_mo²`, zeroed as Ḃ = 0), z = 0 and ċ = 0, one
/// direction's product ([`product_len`]) and a column of `k`. The host end
/// takes U and the direction up and reads h̄'s change and the batch's `k`
/// a pair.
///
/// ```
/// use fb_mrpt::functional::Functional;
/// use fb_mrpt::integrals::{Counts, TILE_BYTES};
/// use fb_mrpt::nevpt2::hessian::{degenerate_readings_scratch, degenerate_scratch};
///
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let [held, one, four] = [0, 1, 4].map(|b| degenerate_readings_scratch(&f, 36, 9, b));
/// assert_eq!((one.0 - held.0, four.0 - held.0), (10 * 121, 4 * 10 * 121));
/// assert!(one.0 <= degenerate_scratch(&f, 36, 9).0);
/// ```
#[must_use]
pub fn degenerate_readings_scratch(
    f: &Functional,
    n_det: usize,
    k: usize,
    b: usize,
) -> (usize, usize) {
    let m2 = f.n_mo() * f.n_mo();
    let bq = f.counts.aux * m2;
    (
        b * bq + 2 * m2 + m2 + bq + (m2 + n_det) + product_len(f, n_det) + k,
        (2 * m2).max(k * b.max(1)),
    )
}

/// Takes the readings of the pairs `batch` of `readings`: three products a
/// pair, at the angles 0, π/8 and π/4.
///
/// It writes their M_PP, M^dP and G^P_i but for ⟨Ḃ_i, Λ̇_P⟩ into
/// `readings`, over what the batch's held, and leaves each pair's Λ̇_P,
/// its π/4 reading's turned back to C, in `lambda`: a column of
/// `n_aux n_mo²` a pair in the batch's order, each in B's layout
/// `[p][q][Q]` and symmetric in its orbital pair to rounding. That is the
/// `lambda` a walk of W^x takes ([`w_pass`]'s), whose rows are k × b as
/// [`degenerate_pairing`]'s are, and each column is a Λ̇
/// [`one_index_adjoint`] takes.
///
/// [`w_pass`]: super::super::w_pass()
/// [`one_index_adjoint`]: crate::nevpt2::hessian_tangents::one_index_adjoint
///
/// # Errors
/// `InvalidConfig` for a scratch or a host end under
/// [`degenerate_readings_scratch`]'s or an extent past the BLAS's 32-bit
/// dispatch; [`pc_hessian_product`]'s or [`qd_pc_hessian_product`]'s; a
/// gemm's, a gemv's, a copy's, a zero's or a read's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(
    le!(batch.start, batch.end) && le!(batch.end, readings.pairs.len()),
    "the batch is of the pairs"
)]
#[debug_requires(
    eq!(lambda.len(), batch.len() * at.b_mo.len()),
    "Λ̇ is a slab a pair of the batch"
)]
#[debug_requires(
    eq!(at.h_mo.len(), at.f.n_mo() * at.f.n_mo())
        && eq!(at.b_mo.len(), at.f.counts.aux * at.h_mo.len()),
    "h is n_mo² and B n_aux n_mo²"
)]
#[debug_requires(
    eq!(at.h_dot.len(), readings.k * at.h_mo.len())
        && eq!(at.c_dot.len(), readings.k * at.vector.len()),
    "ḣ and ċ are the k coordinates'"
)]
#[track_caller]
pub fn degenerate_readings<H, I, D, S, N>(
    gpu: &GpuResources,
    at: &ReadingPoint<'_>,
    readings: &mut PairReadings<'_>,
    batch: Range<usize>,
    lambda: &mut impl DeviceSliceMut<f64>,
    run: &mut ReadingRun<'_, '_, H, I, D, S, N>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    D: DeviceSliceMut<f64>,
    S: DeviceSliceMut<f64>,
    N: DeviceSliceMut<i32>,
{
    if batch.is_empty() {
        return Ok(());
    }
    let bq = at.b_mo.len();
    let (mut before, last) = split_at_mut(lambda, (batch.len() - 1) * bq);
    let shift = with_readings(gpu, at, last, run, |turned| {
        for (slab, p) in batch.clone().enumerate() {
            let into = (p + 1 < batch.end).then(|| part_mut(&mut before, slab * bq, bq));
            turned.own(readings, p, into)?;
        }
        Ok(())
    })?;
    readings.rotation_shift = readings.rotation_shift.max(shift);
    Ok(())
}

/// Adds ⟨Ḃ_i, Λ̇_P⟩ to `pairing`, `k × b` column-major, over the stack of
/// every coordinate's Ḃ, `n_aux n_mo²` each, and the b columns of `lambda`
/// ([`degenerate_readings`]'): a gemv a column.
///
/// # Errors
/// `InvalidConfig` for an extent past the BLAS's 32-bit dispatch; a gemv's
/// failure.
#[debug_requires(
    eq!(b_dot.len() % (f.counts.aux * f.n_mo() * f.n_mo()), 0)
        && eq!(lambda.len() % (f.counts.aux * f.n_mo() * f.n_mo()), 0),
    "Ḃ and Λ̇ are whole columns of n_aux n_mo²"
)]
#[debug_requires(
    eq!(
        pairing.len() * (f.counts.aux * f.n_mo() * f.n_mo()).pow(2),
        b_dot.len() * lambda.len()
    ),
    "the pairing is k × b"
)]
#[track_caller]
pub fn degenerate_pairing(
    gpu: &GpuResources,
    f: &Functional,
    b_dot: &impl DeviceSlice<f64>,
    lambda: &impl DeviceSlice<f64>,
    pairing: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let bq = f.counts.aux * f.n_mo() * f.n_mo();
    let k = b_dot.len() / bq;
    let (bqi, ki) = (narrow("n_aux n_mo²", bq)?, narrow("k", k)?);
    for p in 0..lambda.len() / bq {
        let (column, mut rows) = (part(lambda, p * bq, bq), part_mut(pairing, p * k, k));
        gpu.gemv(OP_T, bqi, ki, 1.0, b_dot, bqi, &column, 1.0, &mut rows)?;
    }
    Ok(())
}

/// The turn by π/4 that reads a pair's δ as its split.
pub(super) const TURN: f64 = std::f64::consts::FRAC_PI_4;

/// The turn by π/8 that reads (d + δ) / √2.
const HALF_TURN: f64 = std::f64::consts::FRAC_PI_8;

/// U, `n_mo²` column-major, turning `pair` = (p, q) by `angle`: column p′
/// = cos p + sin q, column q′ = −sin p + cos q; the rest as it stands.
pub(super) fn turn(u: &mut [f64], m: usize, [p, q]: [usize; 2], angle: f64) {
    let (sin, cos) = angle.sin_cos();
    (u[p + m * p], u[q + m * p]) = (cos, sin);
    (u[p + m * q], u[q + m * q]) = (-sin, cos);
}

/// The identity, `n_mo²` column-major.
pub(super) fn identity(m: usize) -> Vec<f64> {
    (0..m * m)
        .map(|at| f64::from(u8::from(at % (m + 1) == 0)))
        .collect()
}

/// The extent `n` as the BLAS takes it, one past its 32-bit dispatch
/// refused `InvalidConfig`.
fn narrow(what: &str, n: usize) -> Result<i32> {
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    i32::try_from(n).map_err(|_| {
        Error::config(format!(
            "nevpt2 degenerate pairs: {what} of {n} is past the BLAS's 32-bit dispatch"
        ))
    })
}

/// The lengths of a reading's fields and the extents it hands the BLAS.
struct Extents {
    m: usize,
    m2: usize,
    bq: usize,
    n_det: usize,
    k: usize,
    mi: i32,
    qi: i32,
    qmi: i32,
    m2i: i32,
    ni: i32,
    ki: i32,
    stride: i64,
}

impl Extents {
    /// `at`'s, each narrowed ([`narrow`]).
    fn new(at: &ReadingPoint<'_>) -> Result<Self> {
        let (m, q, n_det, k) = (at.f.n_mo(), at.f.counts.aux, at.vector.len(), at.k());
        let (m2, qmi) = (m * m, narrow("n_aux n_mo", q * m)?);
        Ok(Self {
            m,
            m2,
            bq: q * m2,
            n_det,
            k,
            mi: narrow("n_mo", m)?,
            qi: narrow("n_aux", q)?,
            qmi,
            m2i: narrow("n_mo²", m2)?,
            ni: narrow("n_det", n_det)?,
            ki: narrow("k", k)?,
            stride: i64::from(qmi),
        })
    }
}

/// The scratch a reading writes: U and the direction, the turned h and B,
/// a turn's work, the zeros, the product and the pairing's column.
struct Tenants<'a> {
    ud: PartMut<'a, f64>,
    h: PartMut<'a, f64>,
    /// A slab of the caller's.
    b: PartMut<'a, f64>,
    w: PartMut<'a, f64>,
    zero: PartMut<'a, f64>,
    product: PartMut<'a, f64>,
    column: PartMut<'a, f64>,
}

/// The product in turned bases, and the largest shift of E_corr they have
/// shown.
pub(super) struct Readings<'a, 's, H, I, S, N> {
    gpu: &'a GpuResources,
    at: &'a ReadingPoint<'a>,
    e: Extents,
    sigma: &'a mut Sigma<'s>,
    to: Tenants<'a>,
    host: &'a mut Option<H>,
    host_info: &'a mut Option<I>,
    work: &'a mut [f64],
    pool: &'a HeldPool,
    scratch: &'a mut S,
    info: &'a mut N,
    rotation_shift: f64,
}

/// The split of `diagonal` over the pair.
pub(super) fn split_in(diagonal: &[f64], [p, q]: [usize; 2]) -> f64 {
    diagonal[p] - diagonal[q]
}

/// The h direction of a unit step in the pair's split: +1 at p, −1 at q.
pub(super) fn split_of(m: usize, [p, q]: [usize; 2]) -> Vec<f64> {
    #[expect(clippy::disallowed_macros, reason = "n_mo doubles on the host")]
    let mut along = vec![0.0; m];
    (along[p], along[q]) = (1.0, -1.0);
    along
}

/// Hands `take` the readings over `run`, its scratch carved and z and ċ
/// zeroed, the turned B's place the slab `b` of the caller's, and returns
/// the largest shift of E_corr they showed.
///
/// # Errors
/// `InvalidConfig` for a scratch or a host end too small or an extent past
/// the BLAS's dispatch; the zero's failure; `take`'s.
#[track_caller]
pub(super) fn with_readings<'s, H, I, D, S, N>(
    gpu: &GpuResources,
    at: &ReadingPoint<'_>,
    b: PartMut<'_, f64>,
    run: &mut ReadingRun<'_, 's, H, I, D, S, N>,
    take: impl FnOnce(&mut Readings<'_, 's, H, I, S, N>) -> Status,
) -> Result<f64>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    D: DeviceSliceMut<f64>,
    S: DeviceSliceMut<f64>,
    N: DeviceSliceMut<i32>,
{
    let e = Extents::new(at)?;
    let (need, pinned) = degenerate_readings_scratch(at.f, e.n_det, e.k, 0);
    let room = run.host.as_ref().map_or(0, HostSlice::len);
    if run.held.len() < need || room < pinned {
        return Err(Error::config(format!(
            "nevpt2 degenerate pairs: the readings' scratch is {} doubles and the host end \
             {room}, under the {need} and {pinned} they take",
            run.held.len()
        )));
    }
    let (ud, mut rest) = split_at_mut(run.held, 2 * e.m2);
    let (h, mut rest) = split_at_mut(&mut rest, e.m2);
    let (w, mut rest) = split_at_mut(&mut rest, e.bq);
    let (mut zero, mut rest) = split_at_mut(&mut rest, e.m2 + e.n_det);
    let (product, column) = split_at_mut(&mut rest, product_len(at.f, e.n_det));
    gpu.stream().zero(&mut zero)?;
    let mut readings = Readings {
        gpu,
        at,
        e,
        sigma: &mut *run.sigma,
        to: Tenants {
            ud,
            h,
            b,
            w,
            zero,
            product,
            column,
        },
        host: &mut *run.host,
        host_info: &mut *run.host_info,
        work: &mut *run.work,
        pool: run.pool,
        scratch: &mut *run.scratch,
        info: &mut *run.info,
        rotation_shift: 0.0,
    };
    take(&mut readings)?;
    Ok(readings.rotation_shift)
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
        let (m, m2) = (self.e.m, self.e.m2);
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
        let (m2, bq) = (self.e.m2, self.e.bq);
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
        let mut turned_b = part_mut(&mut to.b, 0, bq);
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
        let (gpu, at) = (self.gpu, self.at);
        let (m2, bq, n_det) = (self.e.m2, self.e.bq, self.e.n_det);
        let settings = (at.batch, at.floor, at.lwork);
        gpu.stream().zero(&mut self.to.w)?;
        let direction = part(&self.to.ud, m2, m2);
        let turned = (part(&self.to.h, 0, m2), part(&self.to.b, 0, bq));
        let along = (
            direction,
            part(&self.to.w, 0, bq),
            part(&self.to.zero, m2, n_det),
        );
        Ok(match at.qd {
            None => (
                pc_hessian_product(
                    gpu,
                    at.f,
                    turned,
                    (&mut *self.sigma, at.strings),
                    part(&at.vector, 0, n_det),
                    part(&self.to.zero, 0, m2),
                    settings,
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
            Some(QdReading {
                weights, w: w_qd, ..
            }) => {
                let none = part(&self.to.zero, 0, 0);
                let got = qd_pc_hessian_product(
                    gpu,
                    at.f,
                    turned,
                    (&mut *self.sigma, at.strings),
                    (weights, part(&at.vector, 0, n_det)),
                    (w_qd, part(&self.to.zero, 0, m2)),
                    settings,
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

    /// Turns the product back, U · Uᵀ on h̄'s and each Λ_Q's change: h̄'s
    /// into the turned h's place and Λ's into `slab`, the turned B's where
    /// it is `None`.
    fn turn_back(&mut self, slab: Option<PartMut<'_, f64>>) -> Status {
        let (gpu, to) = (self.gpu, &mut self.to);
        let (mi, qi, qmi, stride) = (self.e.mi, self.e.qi, self.e.qmi, self.e.stride);
        let (m2, bq) = (self.e.m2, self.e.bq);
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
        let mut back_b = match slab {
            Some(slab) => slab,
            None => part_mut(&mut to.b, 0, bq),
        };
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
    /// diagonal and, at a QD state, the weight row ṗ.
    pub(super) fn product_in(&mut self, u: &[f64], along: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        let (m, m2) = (self.e.m, self.e.m2);
        self.upload_turn(u, along)?;
        self.turn_point()?;
        let (total, p_dot) = self.product_at()?;
        self.rotation_shift = self.rotation_shift.max((total - self.at.energy).abs());
        let h_bar = read(self.gpu, self.host, &part(&self.to.product, 0, m2))?;
        Ok(((0..m).map(|r| h_bar[r * (m + 1)]).collect(), p_dot))
    }

    /// ⟨t_j, U P Uᵀ⟩ over every j of the product P just run but for its
    /// ⟨Ḃ_j, Λ̇⟩, and Λ̇ turned back into `slab` ([`Self::turn_back`]).
    fn paired(&mut self, p_dot: &[f64], slab: Option<PartMut<'_, f64>>) -> Result<Vec<f64>> {
        self.turn_back(slab)?;
        let (gpu, e, to) = (self.gpu, &self.e, &mut self.to);
        let y = part(&to.product, e.m2 + e.bq, e.n_det);
        let mut column = part_mut(&mut to.column, 0, e.k);
        for (stack, x, n, beta) in [
            (&self.at.h_dot, part(&to.h, 0, e.m2), e.m2i, 0.0),
            (&self.at.c_dot, y, e.ni, 1.0),
        ] {
            gpu.gemv(OP_T, n, e.ki, 1.0, stack, n, &x, beta, &mut column)?;
        }
        let mut g = read(gpu, self.host, &column)?;
        // The weight slot's share, ⟨ẇ^j, ṗ⟩, ṗ the reading's ∂p/∂δ_P.
        if let Some(w_dot) = self.at.qd.and_then(|qd| qd.w_dot) {
            for (g, w) in g.iter_mut().zip(w_dot.chunks_exact(p_dot.len())) {
                *g += w.iter().zip(p_dot).map(|(w, p)| w * p).sum::<f64>();
            }
        }
        Ok(g)
    }

    /// Takes pair `p`'s own three readings into `readings`: the splits at
    /// 0 and π/8 (M^dP) and π/4 (M_PP, with G^P). π/4 comes last, so that
    /// its product is the one turned back, into `slab`.
    fn own(
        &mut self,
        readings: &mut PairReadings<'_>,
        p: usize,
        slab: Option<PartMut<'_, f64>>,
    ) -> Status {
        let (m, k, pair) = (self.e.m, self.e.k, readings.pairs[p]);
        let along = split_of(m, pair);
        let mut u = identity(m);
        let dd = split_in(&self.product_in(&u, &along)?.0, pair);
        turn(&mut u, m, pair, HALF_TURN);
        let half = split_in(&self.product_in(&u, &along)?.0, pair);
        turn(&mut u, m, pair, TURN);
        let (diagonal, p_dot) = self.product_in(&u, &along)?;
        let own = split_in(&diagonal, pair);
        (readings.own[p], readings.mixed[p]) = (own, half - 0.5 * (dd + own));
        readings.g[p * k..(p + 1) * k].copy_from_slice(&self.paired(&p_dot, slab)?);
        Ok(())
    }
}
