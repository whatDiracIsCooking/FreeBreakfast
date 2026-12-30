//! Runs one chunk of a QD product's directions and takes its ẏ to the root set's terms.
//!
//! Its mathematics is the module's "The QD product", `qd_sc`'s header: the
//! generators' image of a raw direction, the body, Φ^SA's share, X and A, and the
//! host's coefficients of y from five overlaps.

use std::ops::DerefMut;

use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, PartMut, part,
    part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::phi::qd_phi_tangent;
use super::qd_body::qd_adjoint_tangent;
use super::sc::UNIT;
use super::source::source_tangent;
use crate::nevpt2::adjoint::{Functional, read};
#[cfg(doc)]
use crate::nevpt2::qd_adjoint::qd_adjoint;
use crate::nevpt2::qd_adjoint::{self, Handoff, QdAdjoint, QdBuilt, own_len};
use crate::nevpt2::sc_adjoint::EnergyBars;
use crate::nevpt2::tangent::{qd_builders_tangent, qd_outputs_len};
use crate::nevpt2::zc;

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

/// One chunk of a QD product's directions, each with its partner where
/// `partners` is not empty (the directions' weight slot beside them), into
/// the chunk's fields of the product and `raw`, the raw ẏ where the caller
/// holds it, the pair walk backwards and its second order `walks`: the
/// second given, beside the value's and the direction's [`QdBuilt`], the partner's. It
/// returns [`qd_adjoint()`]'s result, Φ^SA and each direction's report.
#[expect(
    clippy::too_many_arguments,
    reason = "the products', the product's five fields apart, and the walks"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the overlaps, the projection, the partners' tangent, the adjoint's tangent, Φ^SA's, X and A, and the root set's terms, in order"
)]
#[expect(
    clippy::type_complexity,
    reason = "the directions and partners, the product's five fields and the walks' closures"
)]
#[track_caller]
pub(super) fn qd_chunk<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, T, R>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (weights, vectors, z, who): (&[f64], Part<'_, f64>, Part<'_, f64>, &str),
    (directions, w_dot, partners): (
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        Option<&[f64]>,
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    ),
    (ht, lt, yt, xt, at): (
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
    ),
    raw: Option<&mut PartMut<'_, f64>>,
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut impl DeviceSliceMut<f64>,
    (walk, mut hvp): (
        impl FnOnce(
            &QdBuilt<'_>,
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Handoff<'_>,
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
        impl FnMut(
            &QdBuilt<'_>,
            &QdBuilt<'_>,
            Option<&QdBuilt<'_>>,
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Handoff<'_>,
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<R>,
    ),
) -> Result<(QdAdjoint<T>, f64, Vec<R>, Vec<f64>)> {
    let (m, q, a, n) = (f.n_mo(), f.counts.aux, f.counts.act, weights.len());
    let (m2, bq, ny) = (m * m, q * m * m, vectors.len());
    let n_det = ny / n;
    let count = directions.0.len() / m2;
    let partnered = !partners.0.is_empty();
    let n_p = usize::from(partnered) * count;
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let blas = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "{who}: {what} of {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let dims = (blas("n", n)?, blas("n_det", n_det)?);

    // `sc`'s "The even carve": one unused double after an odd run of sets,
    // and the work at an even offset.
    let (outputs, bars_len) = (qd_outputs_len(f, n), qd_adjoint::arrays_len(f, n).1);
    let room = scratch.len();
    let (mut value, mut rest) = split_at_mut(scratch, outputs);
    let (mut p_value, mut rest) = split_at_mut(&mut rest, outputs);
    let (mut tangents, mut rest) = split_at_mut(&mut rest, count * outputs);
    let (_, mut rest) = split_at_mut(&mut rest, count * outputs % 2);
    let (mut p_tangents, mut rest) = split_at_mut(&mut rest, n_p * outputs);
    let (_, mut rest) = split_at_mut(&mut rest, n_p * outputs % 2);
    let (mut bars, mut rest) = split_at_mut(&mut rest, bars_len);
    let (mut bar_dot, mut rest) = split_at_mut(&mut rest, bars_len);
    let (mut h_bar, mut rest) = split_at_mut(&mut rest, m2);
    let (mut lambda, mut rest) = split_at_mut(&mut rest, bq);
    let (mut y, mut rest) = split_at_mut(&mut rest, ny);
    let (mut moved, mut rest) = split_at_mut(&mut rest, ny);
    let (mut u, mut rest) = split_at_mut(&mut rest, count * ny);
    let (_, mut rest) = split_at_mut(&mut rest, count * ny % 2);
    let (mut p_u, mut rest) = split_at_mut(&mut rest, n_p * ny);
    let (_, mut rest) = split_at_mut(&mut rest, n_p * ny % 2);
    let (mut w_act, mut rest) = split_at_mut(&mut rest, a * a);
    let (mut gram, mut rest) = split_at_mut(&mut rest, 4 * n * n);
    let odd = (room - rest.len()) % 2;
    let (_, mut work_d) = split_at_mut(&mut rest, odd);

    let s = qd_orthonormal(gpu, &vectors, dims, &mut gram, host, who)?;
    // The partners' u alike.
    qd_generators(
        gpu,
        &vectors,
        dims,
        (&directions.2, &mut u),
        &mut gram,
        host,
    )?;
    qd_generators(
        gpu,
        &vectors,
        dims,
        (&partners.2, &mut p_u),
        &mut gram,
        host,
    )?;

    // The partners' QD builders' tangent at fixed weights, handed to the
    // walk with their directions, one a direction in order.
    let partner_outputs = match partnered {
        true => {
            qd_builders_tangent(
                gpu,
                f,
                weights,
                (h_mo, b_mo),
                strings,
                &vectors,
                (partners.0, partners.1, part(&p_u, 0, n_p * ny)),
                None,
                (&mut p_value, &mut p_tangents),
                host,
                &mut work_d,
            )?
            .1
        }
        false => Vec::new(),
    };
    let mut next = 0;

    // E[W]'s adjoint and its tangent along (ḣ, Ḃ, u).
    let (h_dot, b_dot, _) = directions;
    let len_y = count * ny;
    let (adjoint, reports, mut p_dot) = qd_adjoint_tangent(
        gpu,
        f,
        weights,
        (h_mo, b_mo),
        strings,
        &vectors,
        (h_dot, b_dot, part(&u, 0, len_y), w_dot),
        (
            walk,
            |x: &QdBuilt<'_>,
             dot: &QdBuilt<'_>,
             bars: &mut [EnergyBars<'_>],
             lambda: (&mut PartMut<'_, f64>, usize),
             transition: &mut Handoff<'_>,
             host: &mut Option<H>,
             scratch: &mut PartMut<'_, f64>| {
                let k = next;
                next += 1;
                let partner = partner_outputs.get(k).map(|p| &p.qd);
                hvp(x, dot, partner, bars, lambda, transition, host, scratch)
            },
        ),
        (&mut value, &mut tangents, &mut bars, &mut bar_dot),
        (&mut h_bar, &mut lambda, &mut y),
        (&mut *ht, &mut *lt, &mut *yt),
        host,
        &mut work_d,
    )?;

    let phi = qd_tail(
        gpu,
        f,
        (h_mo, b_mo),
        (sigma, strings),
        (weights, vectors, z),
        (h_dot, b_dot, part(&u, 0, len_y), w_dot),
        (&value, &tangents, outputs),
        (&mut h_bar, &mut lambda, &mut y),
        (&mut w_act, &mut moved, &mut gram),
        (ht, lt, yt, xt, at),
        raw,
        (&s, dims),
        &mut p_dot,
        (host, work),
        &mut work_d,
    )?;
    Ok((adjoint, phi, reports, p_dot))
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

/// A QD chunk's tail past E\[W\]'s adjoint and its tangent (the module's
/// "The QD product"): Φ^SA's adjoint onto h̄, Λ and ȳ, its tangent onto
/// the product's Λ̇ and ẏ and its share of ṗ onto `p_dot`, the builders'
/// value and tangents read from `value` and `tangents` at `outputs`
/// doubles a set, X's and A's tangents at the sums, and every ẏ, copied to
/// `raw` where it is given, taken to the root set's terms over `u`, the
/// directions' generators, `s` the roots' overlaps. It returns Φ^SA.
///
/// # Errors
/// [`zc::adjoint`]'s, Φ^SA's tangent's and [`source_tangent`]'s; a gemm's,
/// a read's, a copy's or a permute's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[expect(
    clippy::too_many_arguments,
    reason = "qd_chunk's ends past the adjoint's tangent"
)]
#[expect(
    clippy::type_complexity,
    reason = "the directions, the held head's runs and the product's five fields"
)]
#[track_caller]
pub(super) fn qd_tail<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (weights, vectors, z): (&[f64], Part<'_, f64>, Part<'_, f64>),
    (h_dot, b_dot, u, w_dot): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
    (value, tangents, outputs): (&PartMut<'_, f64>, &PartMut<'_, f64>, usize),
    (h_bar, lambda, y): (
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
    ),
    (w_act, moved, gram): (
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
    ),
    (ht, lt, yt, xt, at): (
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
    ),
    raw: Option<&mut PartMut<'_, f64>>,
    (s, dims): (&[f64], (i32, i32)),
    p_dot: &mut [f64],
    (host, work): (&mut Option<H>, &mut [f64]),
    work_d: &mut PartMut<'_, f64>,
) -> Result<f64> {
    let (m, q, a, n) = (f.n_mo(), f.counts.aux, f.counts.act, weights.len());
    let (m2, bq, ny) = (m * m, q * m * m, vectors.len());
    let n_det = ny / n;
    let count = h_dot.len() / m2;
    let one = Block::whole(&[n_det]);
    // Φ^SA's adjoint onto E[W]'s, its tangent onto the product's, and X's
    // and A's tangents at the sums.
    let phi = zc::adjoint(
        gpu,
        f,
        (h_mo, b_mo),
        (&mut *sigma, strings),
        (weights, vectors),
        z,
        (&mut *h_bar, &mut *lambda, &mut *y, &mut *w_act),
        (&mut *host, &mut *work),
        &mut *work_d,
    )?;
    let w_act_dot = qd_phi_tangent(
        gpu,
        f,
        (h_mo, b_mo),
        (sigma, strings),
        (weights, vectors),
        z,
        (b_dot, part(&u, 0, u.len()), w_dot),
        (&mut *lt, &mut *yt),
        (&mut *host, &mut *work),
        &mut *work_d,
    )?;

    // Φ^SA's share of ṗ, p_r = ⟨𝒲, γ_r⟩ linear in γ_SA: ⟨𝒲̇, γ_r⟩ +
    // ⟨𝒲, γ̇_r⟩, the roots' dm1 and their tangents in the builders' value
    // and tangents.
    let w_now = read(gpu, host, &*w_act)?;
    let along = |p: &[f64], q: &[f64]| -> f64 { p.iter().zip(q).map(|(p, q)| p * q).sum() };
    let gammas = (0..n)
        .map(|r| read(gpu, host, &own_dm1(f, value, 0, r)))
        .collect::<Result<Vec<_>>>()?;
    for k in 0..count {
        for (r, gamma) in gammas.iter().enumerate() {
            let gamma_dot = read(gpu, host, &own_dm1(f, tangents, k * outputs, r))?;
            p_dot[k * n + r] +=
                along(&w_act_dot[k * a * a..(k + 1) * a * a], gamma) + along(&w_now, &gamma_dot);
        }
    }
    source_tangent(
        gpu,
        f,
        (h_mo, b_mo),
        (part(&*h_bar, 0, m2), part(&*lambda, 0, bq)),
        (h_dot, b_dot),
        (part(&*ht, 0, count * m2), part(&*lt, 0, count * bq)),
        (&mut *xt, &mut *at),
    )?;

    if let Some(raw) = raw {
        gpu.stream().copy_device(raw, &*yt)?;
    }
    // The root set's terms: y = K*(Σ_r ẏ_r c_rᵀ + ½ Σ_r [ȳ_r u_rᵀ −
    // (K_u ȳ_r) c_rᵀ]), as Ẏ K_ẏ + Ȳ K_ȳ + U K_u + C K_c.
    let yv = part(&*y, 0, ny);
    let gy = overlaps(gpu, (&vectors, &yv), dims, gram, host)?;
    for k in 0..count {
        let uk = part(&u, k * ny, ny);
        let gu = overlaps(gpu, (&vectors, &uk), dims, gram, host)?;
        let py = overlaps(gpu, (&uk, &yv), dims, gram, host)?;
        let mut yk = part_mut(yt, k * ny, ny);
        let gd = overlaps(gpu, (&vectors, &part(&yk, 0, ny)), dims, gram, host)?;
        let terms = root_set_terms(n, [s, &gd, &gy, &gu, &py]);
        gpu.stream().zero(moved)?;
        for (from, coefficients) in [
            (&part(&yk, 0, ny), &terms[0]),
            (&yv, &terms[1]),
            (&uk, &terms[2]),
            (&vectors, &terms[3]),
        ] {
            for r in 0..n {
                let mut to = part_mut(moved, r * n_det, n_det);
                for t in 0..n {
                    permute(
                        gpu,
                        coefficients[t + n * r],
                        (&part(from, t * n_det, n_det), &one),
                        1.0,
                        (&mut to, &one),
                    )?;
                }
            }
        }
        gpu.stream().copy_device(&mut yk, &*moved)?;
    }
    Ok(phi)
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
