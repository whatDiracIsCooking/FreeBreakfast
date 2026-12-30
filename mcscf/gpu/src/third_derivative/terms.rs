//! Holds the operator's pieces: a column's parameters, the densities, a sigma's integrals, the
//! transforms of L and the pullbacks.

use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part, part_mut,
};
use fb_core_gpu::turn_read;

use super::{Column, Shape};
use crate::exy::occupied_rdms;
use crate::{OP_N, OP_T, as_i32, as_i64};

/// A column's CI and Θ covector into `out` past its pairs: `g_d` as it
/// stands, then `X − Xᵀ` of `x_theta` at each of the pairs `column`'s slots
/// make parameters at the weights, in (r, s) order.
pub(super) fn ci_covector<'h>(
    gpu: &GpuResources,
    column: &Column<'_>,
    g_d: &DeviceScratch<'_, f64>,
    x_theta: &DeviceScratch<'_, f64>,
    mut io: PinnedScratch<'h, f64>,
    out: &mut PartMut<'_, f64>,
) -> Result<PinnedScratch<'h, f64>> {
    let (l, r) = (column.shape.l, column.shape.r);
    let (slots, weights) = (column.slots, column.weights);
    let (count, rotations) = (column.pairs.count(), column.rotations);
    gpu.stream()
        .copy_device(&mut part_mut(&mut *out, count, l * r), g_d)?;
    if rotations > 0 {
        io = turn_read!(gpu.stream().download(io, x_theta)?)?;
        let packed = r * r;
        let mut at = packed;
        for ((low, high), rotates) in (0..r)
            .flat_map(|low| (low + 1..r).map(move |high| (low, high)))
            .zip(slots.pairs(weights))
        {
            if rotates {
                io[at] = io[high + r * low] - io[low + r * high];
                at += 1;
            }
        }
        io.copy_within(packed..at, 0);
        io = turn_read!(
            gpu.stream()
                .upload(&mut part_mut(&mut *out, count + l * r, rotations), io)?
        )?;
    }
    Ok(io)
}

/// `y += α x` over `y`'s length, a gemm against the device's 1.
// Not `fb_recipes::axpy`: the gemm rounds α x before the sum, axpy's fma
// once, so at an α of 1/6 the bits differ.
pub(super) fn add(
    gpu: &GpuResources,
    alpha: f64,
    x: &impl DeviceSlice<f64>,
    one: &impl DeviceSlice<f64>,
    y: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let n = as_i32(y.len())?;
    gpu.gemm(OP_N, OP_N, n, 1, 1, alpha, x, n, one, 1, 1.0, y, n)
}

/// `c = α a b + β c` over `n × n` matrices.
pub(super) fn mm(
    gpu: &GpuResources,
    n: i32,
    alpha: f64,
    a: &DeviceScratch<'_, f64>,
    b: &DeviceScratch<'_, f64>,
    beta: f64,
    c: &mut DeviceScratch<'_, f64>,
) -> Status {
    gpu.gemm(OP_N, OP_N, n, n, n, alpha, a, n, b, n, beta, c, n)
}

/// The occupied block of the `m × m` column-major `from` into `to`,
/// `o × o`.
pub(super) fn occupied_block(from: &[f64], m: usize, o: usize, to: &mut [f64]) {
    for q in 0..o {
        for p in 0..o {
            to[p + o * q] = from[p + m * q];
        }
    }
}

/// The occupied block of `from + fromᵀ`, `from` `m × m`, into `to`.
pub(super) fn symmetric_block(from: &[f64], m: usize, o: usize, to: &mut [f64]) {
    for q in 0..o {
        for p in 0..o {
            to[p + o * q] = from[p + m * q] + from[q + m * p];
        }
    }
}

/// `L X` over X's occupied columns, `(Q, p, j)` at `Q + n_aux (p + n_mo j)`:
/// one gemm, L as `(n_aux n_mo) × n_mo`.
pub(super) fn right_transform(
    gpu: &GpuResources,
    s: &Shape,
    l: &impl DeviceSlice<f64>,
    x: &impl DeviceSlice<f64>,
    lx: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (mi, oi) = (as_i32(s.m)?, as_i32(s.o())?);
    gpu.gemm(
        OP_N,
        OP_N,
        as_i32(s.q * s.m)?,
        oi,
        mi,
        1.0,
        l,
        as_i32(s.q * s.m)?,
        x,
        mi,
        0.0,
        lx,
        as_i32(s.q * s.m)?,
    )
}

/// `P(X) = Xᵀ L + L X` over the occupied pair, `(Q, i, j)` at
/// `Q + n_aux (i + n_occ j)`: L X's occupied rows copied, then `Xᵀ L` added
/// one occupied j a batch.
pub(super) fn pair_transform(
    gpu: &GpuResources,
    s: &Shape,
    l: &impl DeviceSlice<f64>,
    x: &impl DeviceSlice<f64>,
    lx: &impl DeviceSlice<f64>,
    p: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (mi, oi, qi) = (as_i32(s.m)?, as_i32(s.o())?, as_i32(s.q)?);
    gpu.stream().copy_2d(
        p,
        as_i32(s.q * s.o())?,
        lx,
        as_i32(s.q * s.m)?,
        as_i32(s.q * s.o())?,
        oi,
    )?;
    gpu.gemm_strided_batched(
        OP_N,
        OP_N,
        qi,
        oi,
        mi,
        1.0,
        l,
        qi,
        as_i64(s.q * s.m)?,
        x,
        mi,
        0,
        1.0,
        p,
        qi,
        as_i64(s.q * s.o())?,
        oi,
    )
}

/// `out[:, occ] += 2 Σ_Q,r X_Q,pr Y_Q,ir` for `X` in L's layout over its
/// occupied r and `Y` a pair tensor's: one gemm an occupied r.
pub(super) fn fock_add(
    gpu: &GpuResources,
    s: &Shape,
    x: &impl DeviceSlice<f64>,
    y: &impl DeviceSlice<f64>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (m, o, q) = (s.m, s.o(), s.q);
    let (mi, oi, qi) = (as_i32(m)?, as_i32(o)?, as_i32(q)?);
    for r in 0..o {
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            oi,
            qi,
            2.0,
            &part(x, q * m * r, q * m),
            qi,
            &part(y, q * o * r, q * o),
            qi,
            1.0,
            out,
            mi,
        )?;
    }
    Ok(())
}

/// `out[:, occ] += 2 h[:, occ] D`, D `n_occ × n_occ`.
pub(super) fn h_add(
    gpu: &GpuResources,
    s: &Shape,
    h: &impl DeviceSlice<f64>,
    d: &impl DeviceSlice<f64>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (mi, oi) = (as_i32(s.m)?, as_i32(s.o())?);
    gpu.gemm(OP_N, OP_N, mi, oi, oi, 2.0, h, mi, d, oi, 1.0, out, mi)
}

/// A generator A's CI parts: d off every root and Θ, `R²`.
#[derive(Clone, Copy)]
pub(super) struct Generator<'a, 't> {
    pub(super) d: &'a DeviceScratch<'t, f64>,
    pub(super) theta: &'a DeviceScratch<'t, f64>,
}

/// The two `R²` products a rotation goes through, `Cᵀ V` and `dᵀ V`.
pub(super) struct Squares<'a, 't> {
    pub(super) ctv: &'a mut DeviceScratch<'t, f64>,
    pub(super) dtv: &'a mut DeviceScratch<'t, f64>,
}

/// `out = A V` for the R columns `v`, `A = Σ_r (d_r c_rᵀ − c_r d_rᵀ) +
/// Σ c_s Θ_sr c_rᵀ`: `d (Cᵀ V) + C (Θ Cᵀ V − dᵀ V)`.
pub(super) fn rotate(
    gpu: &GpuResources,
    s: &Shape,
    roots: &impl DeviceSlice<f64>,
    generator: Generator<'_, '_>,
    v: &impl DeviceSlice<f64>,
    squares: &mut Squares<'_, '_>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (d, theta) = (generator.d, generator.theta);
    let (ctv, dtv) = (&mut *squares.ctv, &mut *squares.dtv);
    let (li, ri) = (as_i32(s.l)?, as_i32(s.r)?);
    gpu.gemm(OP_T, OP_N, ri, ri, li, 1.0, roots, li, v, li, 0.0, ctv, ri)?;
    gpu.gemm(OP_T, OP_N, ri, ri, li, 1.0, d, li, v, li, 0.0, dtv, ri)?;
    gpu.gemm(
        OP_N, OP_N, ri, ri, ri, 1.0, theta, ri, &*ctv, ri, -1.0, dtv, ri,
    )?;
    gpu.gemm(OP_N, OP_N, li, ri, ri, 1.0, d, li, &*ctv, ri, 0.0, out, li)?;
    gpu.gemm(
        OP_N, OP_N, li, ri, ri, 1.0, roots, li, &*dtv, ri, 1.0, out, li,
    )
}

/// Where a column's parameters go: κ (`n_mo²`), d off every root, Θ (`R²`)
/// and A c.
pub(super) struct Unpacked<'a, 't> {
    pub(super) kappa: &'a mut DeviceScratch<'t, f64>,
    pub(super) d: &'a mut DeviceScratch<'t, f64>,
    pub(super) theta: &'a mut DeviceScratch<'t, f64>,
    pub(super) rotated: &'a mut DeviceScratch<'t, f64>,
}

/// The `R²` scratch an unpack takes: d's overlaps with the roots, and a
/// rotation's two products.
pub(super) struct Overlaps<'a, 't> {
    pub(super) ov: &'a mut DeviceScratch<'t, f64>,
    pub(super) ctv: &'a mut DeviceScratch<'t, f64>,
    pub(super) dtv: &'a mut DeviceScratch<'t, f64>,
}

/// A column's parameters: κ (`n_mo²`), d off every root, Θ (`R²`, Θ_sr at
/// `s + R r`, the rotating pairs' alone) and A c.
pub(super) fn unpack<'h>(
    gpu: &GpuResources,
    column: &Column<'_>,
    roots: &DeviceScratch<'_, f64>,
    v: &Part<'_, f64>,
    into: Unpacked<'_, '_>,
    scratch: Overlaps<'_, '_>,
    mut io: PinnedScratch<'h, f64>,
) -> Result<PinnedScratch<'h, f64>> {
    let (s, pairs) = (&column.shape, &column.pairs);
    let (slots, weights) = (column.slots, column.weights);
    let Unpacked {
        kappa,
        d,
        theta,
        rotated,
    } = into;
    let Overlaps { ov, ctv, dtv } = scratch;
    let (l, r, count) = (s.l, s.r, pairs.count());
    let (li, ri) = (as_i32(l)?, as_i32(r)?);
    pairs.unpack(gpu, &part(v, 0, count), kappa)?;
    gpu.stream().copy_device(d, &part(v, count, l * r))?;
    gpu.gemm(OP_T, OP_N, ri, ri, li, 1.0, roots, li, &*d, li, 0.0, ov, ri)?;
    gpu.gemm(
        OP_N, OP_N, li, ri, ri, -1.0, roots, li, &*ov, ri, 1.0, d, li,
    )?;
    let rotations = slots.slots(weights);
    if rotations == 0 {
        gpu.stream().zero(theta)?;
    } else {
        io = turn_read!(
            gpu.stream()
                .download(io, &part(v, count + l * r, rotations))?
        )?;
        let square = rotations;
        io[square..square + r * r].fill(0.0);
        let mut at = 0;
        for ((low, high), rotates) in (0..r)
            .flat_map(|low| (low + 1..r).map(move |high| (low, high)))
            .zip(slots.pairs(weights))
        {
            if rotates {
                io[square + high + r * low] = io[at];
                io[square + low + r * high] = -io[at];
                at += 1;
            }
        }
        io.copy_within(square..square + r * r, 0);
        io = turn_read!(gpu.stream().upload(theta, io)?)?;
    }
    let generator = Generator {
        d: &*d,
        theta: &*theta,
    };
    rotate(
        gpu,
        s,
        roots,
        generator,
        roots,
        &mut Squares { ctv, dtv },
        rotated,
    )?;
    Ok(io)
}

/// The average a density is taken over: the CI's sets, the shape and the
/// roots' weights.
#[derive(Clone, Copy)]
pub(super) struct Average<'a> {
    pub(super) sets: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    pub(super) shape: Shape,
    pub(super) weights: &'a [f64],
}

/// The scratch a density takes: on the device a root's active RDMs, their
/// scratch and the vectors' `R²` overlaps; on the host the accumulated
/// active RDMs and the raw occupied Γ.
pub(super) struct RdmScratch<'a, 't> {
    pub(super) g1: &'a mut DeviceScratch<'t, f64>,
    pub(super) g2: &'a mut DeviceScratch<'t, f64>,
    pub(super) work: &'a mut DeviceScratch<'t, f64>,
    pub(super) dots: &'a mut DeviceScratch<'t, f64>,
    pub(super) acc: &'a mut [f64],
    pub(super) raw: &'a mut [f64],
}

/// Where a density goes: the occupied D (`n_occ²`) and Γ (`n_occ⁴`).
pub(super) struct Occupied<'a, 't> {
    pub(super) d: &'a mut DeviceScratch<'t, f64>,
    pub(super) gamma: &'a mut DeviceScratch<'t, f64>,
}

/// The occupied D (`n_occ²`) and 8-fold Γ (`n_occ⁴`) of
/// `scale Σ_(a, b) Σ_r w_r (T(a_r, b_r) + T(b_r, a_r))` over `vectors`'
/// pairs, core weighted by `scale Σ 2 w_r a_r·b_r`, up into `into`: each
/// root's symmetric transition RDMs by [`rdm::trans_rdm12`], read back and
/// summed on the host, then [`occupied_rdms`].
pub(super) fn densities<'h>(
    gpu: &GpuResources,
    average: &Average<'_>,
    vectors: &[(&DeviceScratch<'_, f64>, &DeviceScratch<'_, f64>)],
    scale: f64,
    scratch: &mut RdmScratch<'_, '_>,
    mut io: PinnedScratch<'h, f64>,
    into: Occupied<'_, '_>,
) -> Result<PinnedScratch<'h, f64>> {
    let (sets, s, weights) = (average.sets, &average.shape, average.weights);
    let (g1, g2, work) = (&mut *scratch.g1, &mut *scratch.g2, &mut *scratch.work);
    let (dots, acc, raw) = (&mut *scratch.dots, &mut *scratch.acc, &mut *scratch.raw);
    let Occupied { d, gamma } = into;
    let (a, o, l, r) = (s.a, s.o(), s.l, s.r);
    let (li, ri) = (as_i32(l)?, as_i32(r)?);
    let (a2, a4) = (a * a, a.pow(4));
    acc[..a2 + a4].fill(0.0);
    let mut n0 = 0.0;
    for (x, y) in vectors {
        gpu.gemm(OP_T, OP_N, ri, ri, li, 1.0, *x, li, *y, li, 0.0, dots, ri)?;
        io = turn_read!(gpu.stream().download(io, &*dots)?)?;
        for (root, w) in weights.iter().enumerate() {
            n0 += scale * 2.0 * w * io[root * (r + 1)];
        }
        for (root, &w) in weights.iter().enumerate() {
            if w == 0.0 {
                continue;
            }
            let (bra, ket) = (part(*x, root * l, l), part(*y, root * l, l));
            rdm::trans_rdm12(gpu, sets, CiLayout::Full, &bra, &ket, g1, g2, work)?;
            let factor = scale * 2.0 * w;
            io = turn_read!(gpu.stream().download(io, &*g1)?)?;
            acc[..a2]
                .iter_mut()
                .zip(&io[..a2])
                .for_each(|(s, v)| *s += factor * v);
            io = turn_read!(gpu.stream().download(io, &*g2)?)?;
            acc[a2..a2 + a4]
                .iter_mut()
                .zip(&io[..a4])
                .for_each(|(s, v)| *s += factor * v);
        }
    }
    {
        let (gamma1, gamma2) = acc[..a2 + a4].split_at(a2);
        let (d_host, rest) = io.split_at_mut(o * o);
        occupied_rdms(
            (s.nc, a),
            (gamma1, gamma2, n0),
            (d_host, &mut rest[..o.pow(4)], raw),
        );
    }
    io = turn_read!(gpu.stream().upload(d, io)?)?;
    io.copy_within(o * o..o * o + o.pow(4), 0);
    io = turn_read!(gpu.stream().upload(gamma, io)?)?;
    Ok(io)
}

/// The scratch a sigma's integrals are folded through: G on the device
/// (`n_occ⁴`), and h_eff with (tu|vw) on the host.
pub(super) struct Fold<'a, 't> {
    pub(super) ints: &'a mut DeviceScratch<'t, f64>,
    pub(super) ham: &'a mut [f64],
}

/// Set `sigma` to the active-space H over the occupied one-electron block
/// `h_oo` (`n_occ²`) and the two-electron integrals `Σ_(P₁, P₂) Σ_Q P₁ P₂ᵀ`
/// over the occupied pairs: G formed in `ints`, read back, and folded into
/// E_core, h_eff and (tu|vw) on the host in `ham`.
pub(super) fn set_hamiltonian<'h>(
    gpu: &GpuResources,
    s: &Shape,
    h_oo: &[f64],
    products: &[(&DeviceScratch<'_, f64>, &DeviceScratch<'_, f64>)],
    fold: &mut Fold<'_, '_>,
    mut io: PinnedScratch<'h, f64>,
    sigma: &mut Sigma<'_>,
) -> Result<PinnedScratch<'h, f64>> {
    let (ints, ham) = (&mut *fold.ints, &mut *fold.ham);
    let (nc, a, o, q) = (s.nc, s.a, s.o(), s.q);
    let (ooi, qi) = (as_i32(o * o)?, as_i32(q)?);
    for (i, (p1, p2)) in products.iter().enumerate() {
        let beta = if i == 0 { 0.0 } else { 1.0 };
        gpu.gemm(
            OP_T, OP_N, ooi, ooi, qi, 1.0, *p1, qi, *p2, qi, beta, ints, ooi,
        )?;
    }
    io = turn_read!(gpu.stream().download(io, &*ints)?)?;
    let g = &io[..o.pow(4)];
    let at = |p: usize, q: usize, r: usize, t: usize| g[p + o * (q + o * (r + o * t))];
    let mut e_core = 0.0;
    for i in 0..nc {
        e_core += 2.0 * h_oo[i + o * i];
        for j in 0..nc {
            e_core += 2.0 * at(i, i, j, j) - at(i, j, j, i);
        }
    }
    let (h_eff, eri) = ham[..a * a + a.pow(4)].split_at_mut(a * a);
    for t in 0..a {
        for u in 0..a {
            let (tt, uu) = (nc + t, nc + u);
            let core: f64 = (0..nc)
                .map(|i| 2.0 * at(tt, uu, i, i) - at(tt, i, i, uu))
                .sum();
            h_eff[t * a + u] = h_oo[tt + o * uu] + core;
            for v in 0..a {
                for w in 0..a {
                    eri[((t * a + u) * a + v) * a + w] = at(tt, uu, nc + v, nc + w);
                }
            }
        }
    }
    let pending = sigma.set_integrals(gpu.stream(), e_core, h_eff, eri, io)?;
    Ok(turn_read!(pending)?)
}

/// Where a CI pullback goes: the roots' rows (`L R`) and X (`R²`).
pub(super) struct Pulled<'a, 't> {
    pub(super) g_d: &'a mut DeviceScratch<'t, f64>,
    pub(super) x_theta: &'a mut DeviceScratch<'t, f64>,
}

/// The CI pullback of the pairs (M, V) of `M · A_a V`: into `g_d`,
/// `Σ M (CᵀV)ᵀ − V (CᵀM)ᵀ` off every root, and into `x_theta`,
/// `X = Σ (CᵀM)(CᵀV)ᵀ`, whose `X − Xᵀ` pairs with Θ.
pub(super) fn pull_ci(
    gpu: &GpuResources,
    s: &Shape,
    roots: &DeviceScratch<'_, f64>,
    pulls: &[(&DeviceScratch<'_, f64>, &DeviceScratch<'_, f64>)],
    ctm: &mut DeviceScratch<'_, f64>,
    ctv: &mut DeviceScratch<'_, f64>,
    into: Pulled<'_, '_>,
) -> Status {
    let Pulled { g_d, x_theta } = into;
    let (li, ri) = (as_i32(s.l)?, as_i32(s.r)?);
    for (i, (m, v)) in pulls.iter().enumerate() {
        let beta = if i == 0 { 0.0 } else { 1.0 };
        gpu.gemm(OP_T, OP_N, ri, ri, li, 1.0, roots, li, *m, li, 0.0, ctm, ri)?;
        gpu.gemm(OP_T, OP_N, ri, ri, li, 1.0, roots, li, *v, li, 0.0, ctv, ri)?;
        gpu.gemm(
            OP_N, OP_T, li, ri, ri, 1.0, *m, li, &*ctv, ri, beta, g_d, li,
        )?;
        gpu.gemm(
            OP_N, OP_T, li, ri, ri, -1.0, *v, li, &*ctm, ri, 1.0, g_d, li,
        )?;
        gpu.gemm(
            OP_N, OP_T, ri, ri, ri, 1.0, &*ctm, ri, &*ctv, ri, beta, x_theta, ri,
        )?;
    }
    gpu.gemm(
        OP_T, OP_N, ri, ri, li, 1.0, roots, li, &*g_d, li, 0.0, ctm, ri,
    )?;
    gpu.gemm(
        OP_N, OP_N, li, ri, ri, -1.0, roots, li, &*ctm, ri, 1.0, g_d, li,
    )
}
