//! Runs one chunk of a QD product's directions and takes its ẏ to the root set's terms.
//!
//! Its mathematics is the module's "The QD product", `qd_sc`'s header: the
//! generators' image of a raw direction, the body, Φ^SA's share, X and A, and the
//! host's coefficients of y from five overlaps.

use std::ops::DerefMut;

use fb_ci::sigma::Sigma;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, PartMut, part,
    part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::phi::qd_phi_tangent;
use super::qd_body::qd_adjoint_tangent;
use super::sc::{Directions, Ends, Fields, Point, UNIT, Walks};
use super::source::source_tangent;
use crate::functional::Functional;
use crate::inputs::EnergyBars;
use crate::nevpt2::adjoint::read;
#[cfg(doc)]
use crate::nevpt2::qd_adjoint::qd_adjoint;
use crate::nevpt2::qd_adjoint::{self, Handoff, QdAdjoint, QdBuilt, own_len};
use crate::nevpt2::tangent::{QdOutputs, qd_builders_tangent, qd_outputs_len};
use crate::zc;

/// `out = aᵀ x` over the `n` roots' stacked columns of `n_det` (`(n, n_det)`
/// as the BLAS takes them), `n × n` column-major, read back: element
/// `s + n r` is `a_s · x_r`.
fn overlaps<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    (a, x): (&Part<'_, f64>, &Part<'_, f64>),
    (n, n_det): (i32, i32),
    out: &mut PartMut<'_, f64>,
    host: &mut Option<H>,
) -> Result<Vec<f64>> {
    gpu.gemm(
        OP_T, OP_N, n, n, n_det, 1.0, a, n_det, x, n_det, 0.0, out, n,
    )?;
    read(gpu, host, &*out)
}

/// `a b` of two `n × n` column-major matrices.
#[expect(clippy::disallowed_macros, reason = "an n × n on the host")]
fn times(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for r in 0..n {
        for t in 0..n {
            out[t + n * r] = (0..n).map(|s| a[t + n * s] * b[s + n * r]).sum();
        }
    }
    out
}

/// `aᵀ` of an `n × n` column-major matrix.
pub(super) fn transposed(a: &[f64], n: usize) -> Vec<f64> {
    (0..n * n).map(|k| a[k / n + n * (k % n)]).collect()
}

/// The root set's y terms' coefficients (the module's "The QD product"):
/// from the overlaps `S = Cᵀ C`, `Cᵀ Ẏ`, `Cᵀ Ȳ`, `Cᵀ U` and `Uᵀ Ȳ`, the
/// `n × n` matrices `[K_ẏ, K_ȳ, K_u, K_c]` of
/// `y = Ẏ K_ẏ + Ȳ K_ȳ + U K_u + C K_c`, each column-major.
fn root_set_terms(n: usize, [s, gd, gy, gu, py]: [&[f64]; 5]) -> [Vec<f64>; 4] {
    let mix = |terms: &[(f64, &[f64])]| -> Vec<f64> {
        (0..n * n)
            .map(|k| terms.iter().map(|(c, m)| c * m[k]).sum())
            .collect()
    };
    let (gut, gyt, gdt) = (transposed(gu, n), transposed(gy, n), transposed(gd, n));
    let alpha = mix(&[(-0.5, gy)]);
    let beta = mix(&[(0.5, py), (-0.5, &times(&gut, gy, n))]);
    let beta_s = times(&beta, s, n);
    let q = mix(&[
        (1.0, &times(gd, s, n)),
        (0.5, &times(gy, &gut, n)),
        (1.0, &times(&times(gu, &alpha, n), s, n)),
        (1.0, &times(s, &beta_s, n)),
    ]);
    let k_u = mix(&[(1.0, &times(&alpha, s, n)), (-0.5, &gyt)]);
    let k_c = mix(&[
        (1.0, &beta_s),
        (-1.0, &gdt),
        (-1.0, &times(&transposed(&alpha, n), &gut, n)),
        (-1.0, &times(&transposed(&beta, n), s, n)),
        (-0.5, &q),
        (0.5, &transposed(&q, n)),
    ]);
    [s.to_vec(), mix(&[(0.5, &gut)]), k_u, k_c]
}

/// A QD chunk's directions with their weight slot: ẇ_r of direction k at
/// `k n + r`, or `None` at fixed weights.
#[derive(Clone, Copy)]
pub(super) struct QdDirections<'r> {
    pub(super) set: Directions<'r>,
    pub(super) w_dot: Option<&'r [f64]>,
}

/// A QD chunk's directions and their partners, none or one a direction,
/// which carry no weight slot.
#[derive(Clone, Copy)]
pub(super) struct QdSets<'r> {
    pub(super) directions: QdDirections<'r>,
    pub(super) partners: Directions<'r>,
}

/// Where a QD chunk's fields are: the product over `count` directions,
/// field after field (every ḣ̄, Λ̇, ẏ, Ẋ and Ȧ, then every raw ẏ or none),
/// and `k`, the chunk's first direction.
pub(super) struct QdProduct<'r, P> {
    pub(super) product: &'r mut P,
    pub(super) count: usize,
    pub(super) k: usize,
}

impl<P: DeviceSliceMut<f64>> QdProduct<'_, P> {
    /// Hands `run` the fields of the chunk of `w` directions at the point
    /// `at`, and its raw ẏ where the product holds it.
    pub(super) fn chunk<O>(
        self,
        at: &Point<'_>,
        w: usize,
        run: impl FnOnce(QdFields<'_, '_>) -> O,
    ) -> O {
        let (m, q) = (at.f.n_mo(), at.f.counts.aux);
        let (m2, bq, ny) = (m * m, q * m * m, at.vector.len());
        let QdProduct { product, count, k } = self;
        let (mut ht, mut rest) = split_at_mut(product, count * m2);
        let (mut lt, mut rest) = split_at_mut(&mut rest, count * bq);
        let (mut yt, mut rest) = split_at_mut(&mut rest, count * ny);
        let (mut xt, mut rest) = split_at_mut(&mut rest, count * m2);
        let (mut at_dot, mut raw) = split_at_mut(&mut rest, count * m2);
        let mut raw = (!raw.is_empty()).then(|| part_mut(&mut raw, k * ny, w * ny));
        run(QdFields {
            fields: Fields {
                h: &mut part_mut(&mut ht, k * m2, w * m2),
                lambda: &mut part_mut(&mut lt, k * bq, w * bq),
                y: &mut part_mut(&mut yt, k * ny, w * ny),
                x: &mut part_mut(&mut xt, k * m2, w * m2),
                a: &mut part_mut(&mut at_dot, k * m2, w * m2),
            },
            raw: raw.as_mut(),
        })
    }
}

/// A QD chunk's fields of the product and the raw ẏ, where the product
/// holds it.
pub(super) struct QdFields<'r, 'a> {
    pub(super) fields: Fields<'r, 'a>,
    pub(super) raw: Option<&'r mut PartMut<'a, f64>>,
}

/// What a pair walk writes: a root's bars each, Λ at its frozen offset,
/// the hand-off of each ordered pair's transition bars, the host end and
/// the scratch.
pub(super) struct QdRoom<'r, 'b, 'l, 't, 's, H> {
    pub(super) bars: &'r mut [EnergyBars<'b>],
    pub(super) lambda: (&'r mut PartMut<'l, f64>, usize),
    pub(super) transition: &'r mut Handoff<'t>,
    pub(super) host: &'r mut Option<H>,
    pub(super) scratch: &'r mut PartMut<'s, f64>,
}

/// What a pair walk's second order reads: the builders' value, the
/// direction's tangent and its partner's where there is one.
pub(super) struct QdAlong<'r, 'a> {
    pub(super) x: &'r QdBuilt<'a>,
    pub(super) dot: &'r QdBuilt<'a>,
    pub(super) partner: Option<&'r QdBuilt<'a>>,
}

/// What one chunk of a QD product returns: [`qd_adjoint()`]'s result,
/// Φ^SA, each direction's walk result and ṗ, ṗ_r of direction k at
/// `k n + r`.
pub(super) struct QdChunked<T, R> {
    pub(super) adjoint: QdAdjoint<T>,
    pub(super) phi: f64,
    pub(super) reports: Vec<R>,
    pub(super) p_dot: Vec<f64>,
}

/// One chunk of a QD product's directions, each with its partner where
/// `sets.partners` is not empty, into the chunk's fields of `product` and
/// the raw ẏ where it holds it, the pair walk backwards and its second
/// order `walks`.
///
/// The second is given, beside the value's and the direction's
/// [`QdBuilt`], the partner's; `at.who` names the product in its errors.
#[track_caller]
pub(super) fn qd_chunk<H, S, P, W, V, T, R>(
    gpu: &GpuResources,
    at: Point<'_>,
    sigma: &mut Sigma<'_>,
    sets: QdSets<'_>,
    product: QdProduct<'_, P>,
    ends: Ends<'_, H, S>,
    walks: Walks<W, V>,
) -> Result<QdChunked<T, R>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    S: DeviceSliceMut<f64>,
    P: DeviceSliceMut<f64>,
    W: FnOnce(&QdBuilt<'_>, QdRoom<'_, '_, '_, '_, '_, H>) -> Result<T>,
    V: FnMut(QdAlong<'_, '_>, QdRoom<'_, '_, '_, '_, '_, H>) -> Result<R>,
{
    let w = sets.directions.set.h.len() / (at.f.n_mo() * at.f.n_mo());
    product.chunk(&at, w, |fields: QdFields<'_, '_>| {
        qd_chunk_fields(gpu, at, sigma, sets, fields, ends, walks)
    })
}

/// [`qd_chunk`] at the chunk's fields `product`: the extents, the carve
/// of the scratch and the stages in order.
#[track_caller]
fn qd_chunk_fields<H, S, W, V, T, R>(
    gpu: &GpuResources,
    at: Point<'_>,
    sigma: &mut Sigma<'_>,
    sets: QdSets<'_>,
    product: QdFields<'_, '_>,
    ends: Ends<'_, H, S>,
    walks: Walks<W, V>,
) -> Result<QdChunked<T, R>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    S: DeviceSliceMut<f64>,
    W: FnOnce(&QdBuilt<'_>, QdRoom<'_, '_, '_, '_, '_, H>) -> Result<T>,
    V: FnMut(QdAlong<'_, '_>, QdRoom<'_, '_, '_, '_, '_, H>) -> Result<R>,
{
    let n = QdSizes::of(&at, &sets.directions.set)?;
    let n_p = usize::from(!sets.partners.h.is_empty()) * n.count;
    let Ends {
        host,
        work,
        scratch,
    } = ends;
    let QdFields { mut fields, raw } = product;

    // `sc`'s "The even carve": one unused double after an odd run of sets,
    // and the work at an even offset.
    let outputs = qd_outputs_len(at.f, n.n);
    let bars_len = qd_adjoint::arrays_len(at.f, n.n).1;
    let room = scratch.len();
    let (value, mut rest) = split_at_mut(scratch, outputs);
    let (mut p_value, mut rest) = split_at_mut(&mut rest, outputs);
    let (tangents, mut rest) = split_at_mut(&mut rest, n.count * outputs);
    let (_, mut rest) = split_at_mut(&mut rest, n.count * outputs % 2);
    let (mut p_tangents, mut rest) = split_at_mut(&mut rest, n_p * outputs);
    let (_, mut rest) = split_at_mut(&mut rest, n_p * outputs % 2);
    let (bars, mut rest) = split_at_mut(&mut rest, bars_len);
    let (bar_dot, mut rest) = split_at_mut(&mut rest, bars_len);
    let (h_bar, mut rest) = split_at_mut(&mut rest, n.m2);
    let (lambda, mut rest) = split_at_mut(&mut rest, n.bq);
    let (y, mut rest) = split_at_mut(&mut rest, n.ny);
    let (moved, mut rest) = split_at_mut(&mut rest, n.ny);
    let (u, mut rest) = split_at_mut(&mut rest, n.count * n.ny);
    let (_, mut rest) = split_at_mut(&mut rest, n.count * n.ny % 2);
    let (mut p_u, mut rest) = split_at_mut(&mut rest, n_p * n.ny);
    let (_, mut rest) = split_at_mut(&mut rest, n_p * n.ny % 2);
    let (w_act, mut rest) = split_at_mut(&mut rest, n.a * n.a);
    let (gram, mut rest) = split_at_mut(&mut rest, 4 * n.n * n.n);
    let odd = (room - rest.len()) % 2;
    let (_, work_d) = split_at_mut(&mut rest, odd);
    let mut c = QdChunk {
        gpu,
        at,
        directions: sets.directions,
        n,
        outputs,
        host,
        value,
        tangents,
        bars,
        bar_dot,
        h_bar,
        lambda,
        y,
        moved,
        u,
        w_act,
        gram,
        work: work_d,
    };

    let s = c.orthonormal()?;
    // The partners' u alike.
    c.generators()?;
    qd_generators(
        gpu,
        &at.vector,
        n.dims,
        (&sets.partners.c, &mut p_u),
        &mut c.gram,
        c.host,
    )?;
    let partners = c.partner_tangents(sets.partners, &p_u, &mut p_value, &mut p_tangents)?;
    let (adjoint, reports, mut p_dot) = c.adjoint(&mut fields, &partners, walks)?;
    let phi = c.tail(sigma, &mut fields, raw, &s, &mut p_dot, work)?;
    Ok(QdChunked {
        adjoint,
        phi,
        reports,
        p_dot,
    })
}

/// The extents of one QD chunk: `n_mo²`, `n_aux n_mo²`, every root's
/// determinants, the roots, one root's determinants, `n_act`, the
/// directions, and the roots and one root's determinants as the BLAS takes
/// them.
#[derive(Clone, Copy)]
pub(super) struct QdSizes {
    pub(super) m2: usize,
    pub(super) bq: usize,
    pub(super) ny: usize,
    pub(super) n: usize,
    pub(super) n_det: usize,
    pub(super) a: usize,
    pub(super) count: usize,
    pub(super) dims: (i32, i32),
}

impl QdSizes {
    /// The extents at the point `at` over the directions `directions`.
    ///
    /// # Errors
    /// `InvalidConfig`, naming `at.who`, for roots or determinants past
    /// the BLAS's 32-bit dispatch.
    pub(super) fn of(at: &Point<'_>, directions: &Directions<'_>) -> Result<Self> {
        let (m, q, a, n) = (
            at.f.n_mo(),
            at.f.counts.aux,
            at.f.counts.act,
            at.weights.len(),
        );
        let (m2, bq, ny) = (m * m, q * m * m, at.vector.len());
        let n_det = ny / n;
        let count = directions.h.len() / m2;
        let who = at.who;
        // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
        let blas = |what: &str, extent: usize| {
            i32::try_from(extent).map_err(|_| {
                Error::config(format!(
                    "{who}: {what} of {extent} is past the BLAS's 32-bit dispatch"
                ))
            })
        };
        let dims = (blas("n", n)?, blas("n_det", n_det)?);
        Ok(Self {
            m2,
            bq,
            ny,
            n,
            n_det,
            a,
            count,
            dims,
        })
    }
}

/// One QD chunk's reads and the tenants of its scratch its stages share.
pub(super) struct QdChunk<'r, 's, H> {
    pub(super) gpu: &'r GpuResources,
    pub(super) at: Point<'r>,
    pub(super) directions: QdDirections<'r>,
    pub(super) n: QdSizes,
    /// One set's doubles of the builders' outputs.
    pub(super) outputs: usize,
    pub(super) host: &'r mut Option<H>,
    /// The builders' value.
    pub(super) value: PartMut<'s, f64>,
    /// Each direction's tangent of it.
    pub(super) tangents: PartMut<'s, f64>,
    /// Ē, the base point's bars.
    pub(super) bars: PartMut<'s, f64>,
    /// One direction's Ė.
    pub(super) bar_dot: PartMut<'s, f64>,
    /// h̄ at the point.
    pub(super) h_bar: PartMut<'s, f64>,
    /// Λ at the point.
    pub(super) lambda: PartMut<'s, f64>,
    /// ȳ at the point, every root's.
    pub(super) y: PartMut<'s, f64>,
    /// One direction's ẏ at the root set's terms, before it is copied back.
    pub(super) moved: PartMut<'s, f64>,
    /// Each direction's generators u.
    pub(super) u: PartMut<'s, f64>,
    /// 𝒲 at the point.
    pub(super) w_act: PartMut<'s, f64>,
    /// An n × n of overlaps.
    pub(super) gram: PartMut<'s, f64>,
    /// The work past the held head.
    pub(super) work: PartMut<'s, f64>,
}

impl<H: HostSliceMut<f64> + DerefMut<Target = [f64]>> QdChunk<'_, '_, H> {
    /// The roots' overlaps, refused where two are not orthonormal.
    #[track_caller]
    pub(super) fn orthonormal(&mut self) -> Result<Vec<f64>> {
        let (vectors, who) = (self.at.vector, self.at.who);
        qd_orthonormal(
            self.gpu,
            &vectors,
            self.n.dims,
            &mut self.gram,
            self.host,
            who,
        )
    }

    /// Each direction's generators' image u of its raw ċ, into its tenant.
    #[track_caller]
    pub(super) fn generators(&mut self) -> Status {
        let vectors = self.at.vector;
        qd_generators(
            self.gpu,
            &vectors,
            self.n.dims,
            (&self.directions.set.c, &mut self.u),
            &mut self.gram,
            self.host,
        )
    }

    /// The partners' QD builders' tangent at fixed weights along
    /// (`partners`' ḣ and Ḃ, their generators `u`) into `value` and
    /// `tangents`, handed to the walk with their directions, one a
    /// direction in order; none where no direction is partnered.
    #[track_caller]
    fn partner_tangents<'t>(
        &mut self,
        partners: Directions<'_>,
        u: &PartMut<'_, f64>,
        value: &mut PartMut<'_, f64>,
        tangents: &'t mut PartMut<'_, f64>,
    ) -> Result<Vec<QdOutputs<'t>>> {
        let at = self.at;
        if partners.h.is_empty() {
            return Ok(Vec::new());
        }
        let built = qd_builders_tangent(
            self.gpu,
            at.f,
            at.weights,
            (at.h_mo, at.b_mo),
            at.strings,
            &at.vector,
            (partners.h, partners.b, part(u, 0, u.len())),
            None,
            (value, tangents),
            self.host,
            &mut self.work,
        )?;
        Ok(built.1)
    }

    /// E\[W\]'s adjoint and its tangent along (ḣ, Ḃ, u) onto `fields`, the
    /// second walk along direction k given partner k of `partners`;
    /// returns [`qd_adjoint()`]'s result, each direction's report and ṗ.
    #[track_caller]
    fn adjoint<W, V, T, R>(
        &mut self,
        fields: &mut Fields<'_, '_>,
        partners: &[QdOutputs<'_>],
        walks: Walks<W, V>,
    ) -> Result<(QdAdjoint<T>, Vec<R>, Vec<f64>)>
    where
        W: FnOnce(&QdBuilt<'_>, QdRoom<'_, '_, '_, '_, '_, H>) -> Result<T>,
        V: FnMut(QdAlong<'_, '_>, QdRoom<'_, '_, '_, '_, '_, H>) -> Result<R>,
    {
        let (at, directions) = (self.at, self.directions);
        let Walks {
            back,
            second: mut hvp,
        } = walks;
        let mut next = 0;
        qd_adjoint_tangent(
            self.gpu,
            at.f,
            at.weights,
            (at.h_mo, at.b_mo),
            at.strings,
            &at.vector,
            (
                directions.set.h,
                directions.set.b,
                part(&self.u, 0, self.n.count * self.n.ny),
                directions.w_dot,
            ),
            (
                |x: &QdBuilt<'_>,
                 bars: &mut [EnergyBars<'_>],
                 lambda: (&mut PartMut<'_, f64>, usize),
                 transition: &mut Handoff<'_>,
                 host: &mut Option<H>,
                 scratch: &mut PartMut<'_, f64>| {
                    back(
                        x,
                        QdRoom {
                            bars,
                            lambda,
                            transition,
                            host,
                            scratch,
                        },
                    )
                },
                |x: &QdBuilt<'_>,
                 dot: &QdBuilt<'_>,
                 bars: &mut [EnergyBars<'_>],
                 lambda: (&mut PartMut<'_, f64>, usize),
                 transition: &mut Handoff<'_>,
                 host: &mut Option<H>,
                 scratch: &mut PartMut<'_, f64>| {
                    let k = next;
                    next += 1;
                    let partner = partners.get(k).map(|p| &p.qd);
                    hvp(
                        QdAlong { x, dot, partner },
                        QdRoom {
                            bars,
                            lambda,
                            transition,
                            host,
                            scratch,
                        },
                    )
                },
            ),
            (
                &mut self.value,
                &mut self.tangents,
                &mut self.bars,
                &mut self.bar_dot,
            ),
            (&mut self.h_bar, &mut self.lambda, &mut self.y),
            (&mut *fields.h, &mut *fields.lambda, &mut *fields.y),
            self.host,
            &mut self.work,
        )
    }
}

/// The roots' overlaps `S = Cᵀ C` of `vectors` (`n × n` column-major),
/// each within 1e-10 of δ_rs.
///
/// # Errors
/// `InvalidConfig`, naming `who`, for two roots past it; a gemm's or a
/// read's failure.
pub(in crate::nevpt2) fn qd_orthonormal<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    vectors: &Part<'_, f64>,
    dims: (i32, i32),
    gram: &mut PartMut<'_, f64>,
    host: &mut Option<H>,
    who: &str,
) -> Result<Vec<f64>> {
    let n = usize::try_from(dims.0).unwrap_or(0);
    let s = overlaps(gpu, (vectors, vectors), dims, gram, host)?;
    for r in 0..n {
        for t in 0..n {
            let overlap = s[t + n * r];
            if (overlap - f64::from(u8::from(r == t))).abs() > UNIT {
                return Err(Error::config(format!(
                    "{who}: roots {t} and {r} overlap by {overlap:.17}: the vectors must \
                     be orthonormal within {UNIT:e}"
                )));
            }
        }
    }
    Ok(s)
}

/// Each of the raw directions `from`'s generator image into `to`, laid
/// alike: u_r = ċ_r − ½ Σ_s c_s (c_s·ċ_r + c_r·ċ_s) at the roots
/// `vectors` (the module's "The QD product").
///
/// # Errors
/// A gemm's, a read's, a copy's or a permute's failure.
pub(super) fn qd_generators<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    vectors: &Part<'_, f64>,
    dims: (i32, i32),
    (from, to): (&Part<'_, f64>, &mut PartMut<'_, f64>),
    gram: &mut PartMut<'_, f64>,
    host: &mut Option<H>,
) -> Status {
    let ny = vectors.len();
    let n = usize::try_from(dims.0).unwrap_or(0);
    let n_det = ny / n.max(1);
    let one = Block::whole(&[n_det]);
    for k in 0..from.len() / ny.max(1) {
        let cd = part(from, k * ny, ny);
        let d = overlaps(gpu, (vectors, &cd), dims, gram, host)?;
        let mut uk = part_mut(to, k * ny, ny);
        gpu.stream().copy_device(&mut uk, &cd)?;
        for r in 0..n {
            let mut ur = part_mut(&mut uk, r * n_det, n_det);
            for t in 0..n {
                let coefficient = 0.5 * (d[t + n * r] + d[r + n * t]);
                permute(
                    gpu,
                    -coefficient,
                    (&part(vectors, t * n_det, n_det), &one),
                    1.0,
                    (&mut ur, &one),
                )?;
            }
        }
    }
    Ok(())
}

impl<H: HostSliceMut<f64> + DerefMut<Target = [f64]>> QdChunk<'_, '_, H> {
    /// A QD chunk's tail past E\[W\]'s adjoint and its tangent (the
    /// module's "The QD product"); returns Φ^SA.
    ///
    /// Φ^SA's adjoint goes onto h̄, Λ and ȳ, its tangent onto the product's
    /// Λ̇ and ẏ and its share of ṗ onto `p_dot`, X's and A's tangents are
    /// taken at the sums, and every ẏ, copied to `raw` where it is given,
    /// is taken to the root set's terms over the directions' generators,
    /// `s` the roots' overlaps.
    ///
    /// # Errors
    /// [`zc::adjoint`]'s, Φ^SA's tangent's and [`source_tangent`]'s; a
    /// gemm's, a read's, a copy's or a permute's failure.
    ///
    /// # Panics
    /// If the host end is not home: an earlier read failed and took it.
    #[track_caller]
    pub(super) fn tail(
        &mut self,
        sigma: &mut Sigma<'_>,
        fields: &mut Fields<'_, '_>,
        raw: Option<&mut PartMut<'_, f64>>,
        s: &[f64],
        p_dot: &mut [f64],
        work: &mut [f64],
    ) -> Result<f64> {
        let phi = self.phi(sigma, fields, p_dot, work)?;
        if let Some(raw) = raw {
            self.gpu.stream().copy_device(raw, &*fields.y)?;
        }
        self.root_set(s, &mut *fields.y)?;
        Ok(phi)
    }

    /// Φ^SA's adjoint onto E\[W\]'s, its tangent onto the product's with
    /// its share of ṗ onto `p_dot`, and X's and A's tangents at the sums;
    /// returns Φ^SA.
    #[track_caller]
    fn phi(
        &mut self,
        sigma: &mut Sigma<'_>,
        fields: &mut Fields<'_, '_>,
        p_dot: &mut [f64],
        work: &mut [f64],
    ) -> Result<f64> {
        let (gpu, at, n) = (self.gpu, self.at, self.n);
        let (h_dot, b_dot) = (self.directions.set.h, self.directions.set.b);
        let a = n.a;
        let phi = zc::adjoint(
            gpu,
            at.f,
            (at.h_mo, at.b_mo),
            (&mut *sigma, at.strings),
            (at.weights, at.vector),
            at.z,
            (
                &mut self.h_bar,
                &mut self.lambda,
                &mut self.y,
                &mut self.w_act,
            ),
            (&mut *self.host, &mut *work),
            &mut self.work,
        )?;
        let w_act_dot = qd_phi_tangent(
            gpu,
            at.f,
            (at.h_mo, at.b_mo),
            (sigma, at.strings),
            (at.weights, at.vector),
            at.z,
            (b_dot, part(&self.u, 0, self.u.len()), self.directions.w_dot),
            (&mut *fields.lambda, &mut *fields.y),
            (&mut *self.host, &mut *work),
            &mut self.work,
        )?;

        // Φ^SA's share of ṗ, p_r = ⟨𝒲, γ_r⟩ linear in γ_SA: ⟨𝒲̇, γ_r⟩ +
        // ⟨𝒲, γ̇_r⟩, the roots' dm1 and their tangents in the builders' value
        // and tangents.
        let w_now = read(gpu, self.host, &self.w_act)?;
        let along = |p: &[f64], q: &[f64]| -> f64 { p.iter().zip(q).map(|(p, q)| p * q).sum() };
        let gammas = (0..n.n)
            .map(|r| read(gpu, self.host, &own_dm1(at.f, &self.value, 0, r)))
            .collect::<Result<Vec<_>>>()?;
        for k in 0..n.count {
            for (r, gamma) in gammas.iter().enumerate() {
                let at_k = k * self.outputs;
                let gamma_dot = read(gpu, self.host, &own_dm1(at.f, &self.tangents, at_k, r))?;
                p_dot[k * n.n + r] += along(&w_act_dot[k * a * a..(k + 1) * a * a], gamma)
                    + along(&w_now, &gamma_dot);
            }
        }
        source_tangent(
            gpu,
            at.f,
            (at.h_mo, at.b_mo),
            (part(&self.h_bar, 0, n.m2), part(&self.lambda, 0, n.bq)),
            (h_dot, b_dot),
            (
                part(&*fields.h, 0, n.count * n.m2),
                part(&*fields.lambda, 0, n.count * n.bq),
            ),
            (&mut *fields.x, &mut *fields.a),
        )?;
        Ok(phi)
    }

    /// Every ẏ of `yt` taken to the root set's terms, `s` the roots'
    /// overlaps: y = K*(Σ_r ẏ_r c_rᵀ + ½ Σ_r [ȳ_r u_rᵀ − (K_u ȳ_r) c_rᵀ]),
    /// as Ẏ K_ẏ + Ȳ K_ȳ + U K_u + C K_c.
    #[track_caller]
    fn root_set(&mut self, s: &[f64], yt: &mut PartMut<'_, f64>) -> Status {
        let (gpu, vectors, n) = (self.gpu, self.at.vector, self.n);
        let (ny, n_det, dims) = (n.ny, n.n_det, n.dims);
        let one = Block::whole(&[n_det]);
        let yv = part(&self.y, 0, ny);
        let gy = overlaps(gpu, (&vectors, &yv), dims, &mut self.gram, self.host)?;
        for k in 0..n.count {
            let uk = part(&self.u, k * ny, ny);
            let gu = overlaps(gpu, (&vectors, &uk), dims, &mut self.gram, self.host)?;
            let py = overlaps(gpu, (&uk, &yv), dims, &mut self.gram, self.host)?;
            let mut yk = part_mut(yt, k * ny, ny);
            let gd = overlaps(
                gpu,
                (&vectors, &part(&yk, 0, ny)),
                dims,
                &mut self.gram,
                self.host,
            )?;
            let terms = root_set_terms(n.n, [s, &gd, &gy, &gu, &py]);
            gpu.stream().zero(&mut self.moved)?;
            for (from, coefficients) in [
                (&part(&yk, 0, ny), &terms[0]),
                (&yv, &terms[1]),
                (&uk, &terms[2]),
                (&vectors, &terms[3]),
            ] {
                for r in 0..n.n {
                    let mut to = part_mut(&mut self.moved, r * n_det, n_det);
                    for t in 0..n.n {
                        permute(
                            gpu,
                            coefficients[t + n.n * r],
                            (&part(from, t * n_det, n_det), &one),
                            1.0,
                            (&mut to, &one),
                        )?;
                    }
                }
            }
            gpu.stream().copy_device(&mut yk, &self.moved)?;
        }
        Ok(())
    }
}

/// Root `r`'s own dm1 in one set of [`qd_builders_tangent`]'s outputs at
/// `at` of `of` ([`qd_outputs_len`]'s layout: the shared arrays, then each
/// root's own RDMs, dm1 first).
fn own_dm1<'a>(
    f: &Functional,
    of: &'a impl DeviceSlice<f64>,
    at: usize,
    r: usize,
) -> Part<'a, f64> {
    let a = f.counts.act;
    part(of, at + f.arrays_len() + r * own_len(a), a * a)
}
