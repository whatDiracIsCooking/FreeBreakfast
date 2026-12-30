//! Forms the multipliers' tangent over batches of tuples closed under
//! their pairing.

use std::ops::{DerefMut, Range};

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{
    DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, part, part_mut, split_at_mut,
};

use super::super::pc::dispatch;
use super::super::pc_adjoint::{Held, HeldField};
use super::algebra::{put_with, with_read};
use super::rows::Mults;
#[cfg(doc)]
use super::rows::rows_len;
use crate::class::{Class, sizes, tuples};
use crate::integrals::Counts;

/// What a tuple's energy pairs its row with (the module's "The two
/// terms"): nothing, at its scale `c`; its partner's row (Sijr's); or its
/// exchange row (Srsi's).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::nevpt2) enum Pair {
    Single(f64),
    Row(usize),
    Exchange,
}

/// The tuples `ts` of `class` (any but Sijrs), in [`super::super::pc`]'s order:
/// each one's index, its pairing, and the virtual and core orbitals its Δ
/// reads, `+` and `−`.
pub(in crate::nevpt2) fn each_tuple(
    class: Class,
    c: &Counts,
    ts: Range<usize>,
    mut f: impl FnMut(usize, Pair, &[usize], &[usize]),
) {
    let (nc, nv) = (c.core, c.virt);
    for t in ts {
        match class {
            Class::Sijr => {
                let (i, j, r) = (t % nc, (t / nc) % nc, t / (nc * nc));
                f(t, Pair::Row((r * nc + i) * nc + j), &[r], &[j, i]);
            }
            Class::Srsi => {
                let (i, s, r) = (t % nc, (t / nc) % nv, t / (nc * nv));
                f(t, Pair::Exchange, &[r, s], &[i]);
            }
            Class::Srs => f(t, Pair::Single(0.5), &[t / nv, t % nv], &[]),
            Class::Sij => f(t, Pair::Single(0.5), &[], &[t / nc, t % nc]),
            Class::Sir => f(t, Pair::Single(1.0), &[t / nc], &[t % nc]),
            Class::Sr => f(t, Pair::Single(1.0), &[t], &[]),
            Class::Si => f(t, Pair::Single(1.0), &[], &[t]),
            Class::Sijrs => {}
        }
    }
}

/// The tuples of `class` (any but Sijrs) over `c` in batches of at least
/// `width`, in order, each closed under the pairing [`each_tuple`] gives:
/// Sijr's are whole runs of a virtual's `n_core²` tuples, so a tuple's
/// partner row is in its batch; any run of the others' is, Srsi's
/// exchange row the same tuple's.
pub(super) fn pair_closed(
    class: Class,
    c: &Counts,
    width: usize,
) -> impl Iterator<Item = Range<usize>> {
    let count = tuples(class, c, sizes(class, c).1);
    let unit = if class == Class::Sijr {
        (c.core * c.core).max(1)
    } else {
        1
    };
    let w = width.div_ceil(unit).max(1) * unit;
    (0..count).step_by(w).map(move |t0| t0..(t0 + w).min(count))
}

/// What the multipliers' tangent is formed from (the module's "The two
/// terms" and "PC-QD").
///
/// The base walk's reads `base`, the device's `Ṡ′` and `K̇′` (`m × m`),
/// the ket's weight and each bra's, and the doubles of a tile, `tile ≥ m`.
pub(super) struct Solved<'a, B> {
    pub(super) class: Class,
    pub(super) counts: &'a Counts,
    pub(super) base: &'a Held<B>,
    pub(super) s_dot: Part<'a, f64>,
    pub(super) k_dot: Part<'a, f64>,
    pub(super) weight: f64,
    pub(super) bras: &'a [f64],
    pub(super) tile: usize,
}

/// One pass of the multipliers' tangent over the tuples: what it is
/// formed from and the sizes its stages share.
struct Pass<'a, B> {
    gpu: &'a GpuResources,
    of: &'a Solved<'a, B>,
    /// The kept modes, and their count as a BLAS extent.
    m: usize,
    mi: i32,
    /// The rows a share or a bra, and the shares and bras together.
    rows: usize,
    sets: usize,
    /// The ket's shares.
    sh: usize,
    /// A run of tuples, `run · m` doubles a tile.
    run: usize,
}

/// What the pass sums: Ṁ and Ṁ_Δ on the device, a run's R's tangent and
/// the orbital energies' bars on the host.
struct Sums<'a, M, D> {
    m: &'a mut M,
    m_delta: &'a mut D,
    r_dot: Vec<f64>,
    core_bar: Vec<f64>,
    virt_bar: Vec<f64>,
}

/// Forms the multipliers' tangent of `of` along the rungs' ẏ and Δ̇ in
/// `dots` ([`rows_len`]'s layout).
///
/// One pass over pair-closed batches of tuples ([`pair_closed`]): ġ in
/// ẏ's place, Ṁ and Ṁ_Δ into the heads of `m_out` and `m_delta_out`,
/// `m × m`, as gemms over `tiles`, seven tiles of `of.tile` doubles, a
/// run of tuples at a time; and the core and virtual orbital energies'
/// bars, which the one fixed walk that takes it holds.
#[expect(
    clippy::disallowed_macros,
    reason = "the orbital energies' bars and a run's R, n_core, n_virt and a tile long"
)]
#[track_caller]
pub(super) fn multipliers_tangent<B: HeldField, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    of: &Solved<'_, B>,
    dots: &mut [f64],
    m_out: &mut impl DeviceSliceMut<f64>,
    m_delta_out: &mut impl DeviceSliceMut<f64>,
    tiles: &mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let (class, c, base) = (of.class, of.counts, of.base);
    let m = base.lambda.len();
    let count = base.delta.host().len();
    let rows = count * m;
    let sh = base.y.host().len() / rows;
    let nbra = of.bras.len();
    let sets = sh + nbra;
    let mi = dispatch(class, m)?;
    // A run of tuples, `run · m` doubles a tile.
    let run = (of.tile / m).max(1);
    let (core_bar, virt_bar) = (vec![0.0; c.core], vec![0.0; c.virt]);
    let r_dot = vec![0.0; run];
    let on = gpu.stream();
    on.zero(m_out)?;
    on.zero(m_delta_out)?;
    let pass = Pass {
        gpu,
        of,
        m,
        mi,
        rows,
        sets,
        sh,
        run,
    };
    let mut sums = Sums {
        m: m_out,
        m_delta: m_delta_out,
        r_dot,
        core_bar,
        virt_bar,
    };
    for batch in pair_closed(class, c, run) {
        pass.solve_tangent(&batch, dots, tiles, host)?;
        pass.moments(&batch, dots, tiles, host, &mut sums)?;
    }
    Ok((sums.core_bar, sums.virt_bar))
}

impl<B: HeldField> Pass<'_, B> {
    /// ġ of the batch's rows, the ket's and each bra's, through the ket's
    /// one factorization.
    ///
    /// Ȧ g = K̇′ g + Δ Ṡ′ g + Δ̇ g, K̇′ G and Ṡ′ G a run of tuples at a
    /// time on the device, side by side in two tiles and read in one.
    #[track_caller]
    fn solve_tangent<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        batch: &Range<usize>,
        dots: &mut [f64],
        tiles: &mut impl DeviceSliceMut<f64>,
        host: &mut Option<H>,
    ) -> Status {
        let Pass {
            gpu,
            m,
            mi,
            rows,
            sets,
            sh,
            run,
            ..
        } = *self;
        let Solved {
            class,
            base,
            s_dot,
            k_dot,
            weight,
            bras,
            tile,
            ..
        } = *self.of;
        let of = Mults::of(base, &[], (weight, bras));
        let (mut gt, mut rest) = split_at_mut(&mut *tiles, tile);
        let (mut pq, _) = split_at_mut(&mut rest, 2 * tile);
        for set in 0..sets {
            let y = if set < sh {
                base.y.host()
            } else {
                base.ys.host()
            };
            let r0 = if set < sh { set } else { set - sh } * rows;
            let at0 = set * rows;
            for t0 in batch.clone().step_by(run) {
                let t1 = (t0 + run).min(batch.end);
                let len = (t1 - t0) * m;
                let n = dispatch(class, t1 - t0)?;
                put_with(gpu, host, &mut part_mut(&mut gt, 0, len), |x| {
                    for (i, v) in x.iter_mut().enumerate() {
                        *v = of.g(y, r0 + t0 * m + i);
                    }
                })?;
                {
                    let (mut p, mut q) = split_at_mut(&mut pq, tile);
                    gpu.gemm(
                        OP_N, OP_N, mi, n, mi, 1.0, &k_dot, mi, &gt, mi, 0.0, &mut p, mi,
                    )?;
                    gpu.gemm(
                        OP_N, OP_N, mi, n, mi, 1.0, &s_dot, mi, &gt, mi, 0.0, &mut q, mi,
                    )?;
                }
                with_read(gpu, host, &part(&pq, 0, tile + len), |x| {
                    for t in t0..t1 {
                        let (delta, delta_dot) = (base.delta.host()[t], dots[sets * rows + t]);
                        for k in 0..m {
                            let (at, here) = (r0 + t * m + k, (t - t0) * m + k);
                            let a_g = x[here] + delta * x[tile + here] + delta_dot * of.g(y, at);
                            let to = &mut dots[at0 + t * m + k];
                            *to = (*to - a_g) / (base.lambda[k] + delta);
                        }
                    }
                })?;
            }
        }
        Ok(())
    }

    /// The batch's shares of Ṁ, Ṁ_Δ and, by [`Self::r_tangent`], of the
    /// orbital energies' bars.
    ///
    /// Each tuple's W, Ẇ, A, Ȧ, A Δ̇ + Ȧ Δ and A Δ a run of tuples at a
    /// time through the host end, Ṁ = Ȧ Wᵀ + A Ẇᵀ, Ṁ_Δ = (A Δ̇ + Ȧ Δ) Wᵀ +
    /// A Δ Ẇᵀ and Ṡ′ W on the device.
    #[track_caller]
    fn moments<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        batch: &Range<usize>,
        dots: &[f64],
        tiles: &mut impl DeviceSliceMut<f64>,
        host: &mut Option<H>,
        sums: &mut Sums<'_, impl DeviceSliceMut<f64>, impl DeviceSliceMut<f64>>,
    ) -> Status {
        let Pass {
            gpu,
            m,
            mi,
            rows,
            sets,
            run,
            ..
        } = *self;
        let Solved {
            class,
            counts: c,
            base,
            s_dot,
            weight,
            bras,
            tile,
            ..
        } = *self.of;
        let of = Mults::of(base, dots, (weight, bras));
        let (mut w, mut rest) = split_at_mut(&mut *tiles, tile);
        let (mut w_dot, mut rest) = split_at_mut(&mut rest, tile);
        let (mut a, mut rest) = split_at_mut(&mut rest, tile);
        let (mut a_dot, mut rest) = split_at_mut(&mut rest, tile);
        let (mut a1, mut rest) = split_at_mut(&mut rest, tile);
        let (mut a2, mut rest) = split_at_mut(&mut rest, tile);
        let (mut z, _) = split_at_mut(&mut rest, tile);
        for t0 in batch.clone().step_by(run) {
            let t1 = (t0 + run).min(batch.end);
            let len = (t1 - t0) * m;
            let n = dispatch(class, t1 - t0)?;
            for (f, to) in [&mut w, &mut w_dot, &mut a, &mut a_dot, &mut a1, &mut a2]
                .into_iter()
                .enumerate()
            {
                put_with(gpu, host, &mut part_mut(to, 0, len), |x| {
                    each_tuple(class, c, t0..t1, |t, pair, _, _| {
                        let (delta, delta_dot) = (base.delta.host()[t], dots[sets * rows + t]);
                        for k in 0..m {
                            let here = (t - t0) * m + k;
                            x[here] = if f < 2 {
                                let (wk, wk_dot, _) = of.w_of(t, pair, k);
                                if f == 0 { wk } else { wk_dot }
                            } else {
                                let (ak, ak_dot) = of.a_of(t * m + k);
                                match f {
                                    2 => ak,
                                    3 => ak_dot,
                                    4 => delta_dot * ak + delta * ak_dot,
                                    _ => delta * ak,
                                }
                            };
                        }
                    });
                })?;
            }
            gpu.gemm(
                OP_N, OP_T, mi, mi, n, 1.0, &a_dot, mi, &w, mi, 1.0, sums.m, mi,
            )?;
            gpu.gemm(
                OP_N, OP_T, mi, mi, n, 1.0, &a, mi, &w_dot, mi, 1.0, sums.m, mi,
            )?;
            gpu.gemm(
                OP_N,
                OP_T,
                mi,
                mi,
                n,
                1.0,
                &a1,
                mi,
                &w,
                mi,
                1.0,
                sums.m_delta,
                mi,
            )?;
            gpu.gemm(
                OP_N,
                OP_T,
                mi,
                mi,
                n,
                1.0,
                &a2,
                mi,
                &w_dot,
                mi,
                1.0,
                sums.m_delta,
                mi,
            )?;
            // R's tangent, ȧ·w + a·ẇ + aᵀ Ṡ′ w, each tuple's.
            gpu.gemm(
                OP_N, OP_N, mi, n, mi, 1.0, &s_dot, mi, &w, mi, 0.0, &mut z, mi,
            )?;
            self.r_tangent(&of, t0..t1, &part(&z, 0, len), host, sums)?;
        }
        Ok(())
    }

    /// R's tangent of the tuples `ts` on the host, from the read of their
    /// `Ṡ′ w` in `z`, onto the orbital energies' bars.
    #[track_caller]
    fn r_tangent<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        of: &Mults<'_>,
        ts: Range<usize>,
        z: &Part<'_, f64>,
        host: &mut Option<H>,
        sums: &mut Sums<'_, impl DeviceSliceMut<f64>, impl DeviceSliceMut<f64>>,
    ) -> Status {
        let (class, c, m) = (self.of.class, self.of.counts, self.m);
        let t0 = ts.start;
        let Sums {
            r_dot,
            core_bar,
            virt_bar,
            ..
        } = sums;
        with_read(self.gpu, host, z, |x| {
            each_tuple(class, c, ts.clone(), |t, pair, _, _| {
                let mut rd = 0.0;
                for k in 0..m {
                    let (wk, wk_dot, _) = of.w_of(t, pair, k);
                    let (ak, ak_dot) = of.a_of(t * m + k);
                    rd += ak_dot * wk + ak * wk_dot;
                }
                rd += (0..m)
                    .map(|k| of.a_of(t * m + k).0 * x[(t - t0) * m + k])
                    .sum::<f64>();
                r_dot[t - t0] = rd;
            });
        })?;
        each_tuple(class, c, ts, |t, _, virt, core| {
            for &v in virt {
                virt_bar[v] += r_dot[t - t0];
            }
            for &i in core {
                core_bar[i] -= r_dot[t - t0];
            }
        });
        Ok(())
    }
}
