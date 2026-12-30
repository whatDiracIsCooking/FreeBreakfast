//! Builds a run's connection terms: G[dD_c] and G[dD_a] of τ^x by J/K calls,
//! and the assembly's τ terms on gpu0.

use fb_core::error_handling::Status;
use fb_core_gpu::budget::widest_in;
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{Density, JkSum};

use super::super::assembly::{rdm_factors, symmetrized};
use super::super::device::{Extents, Walk, host, read};
use super::super::{GPU0, Shape, Tenants};
use crate::{OP_N, OP_T, as_i32, as_i64};

/// The extents of the τ terms' batched products: `n_act³`, `n_mo n_act²`, the
/// run's coordinates, and the strides of an `n_mo²` and an `n_mo n_act` block.
#[derive(Clone, Copy)]
pub(super) struct Batches {
    pub(super) a3i: i32,
    pub(super) ma2i: i32,
    pub(super) wi: i32,
    pub(super) square_stride: i64,
    pub(super) act_stride: i64,
}

impl Tenants<'_> {
    /// Writes every coordinate's factors of dD_c and dD_a: `L_c = [2 C
    /// τ_core, 0]` and `L_a = [0, C τ_act γ]`.
    pub(super) fn tau_factors(&mut self, held: &mut Held<'_>, walk: &Walk<'_, '_>) -> Status {
        let Shape { n, m, nc, a, .. } = self.shape;
        let (m2, w, no) = (m * m, 3 * walk.atoms.len(), n * (nc + a));
        let Extents { ni, mi, ai, .. } = walk.extents;
        let (c, gamma) = (walk.point.c, walk.point.rdms.0);
        let Tenants {
            stacks,
            half,
            factors,
            ..
        } = self;
        let [_, tau, ..] = stacks;
        {
            let gpu = held.gpu(GPU0);
            let [l_core, l_act] = &mut *factors;
            gpu.stream().zero(&mut part_mut(l_core, 0, w * no))?;
            gpu.stream().zero(&mut part_mut(l_act, 0, w * no))?;
            for x in 0..w {
                let tau_x = part(&*tau, x * m2, m2);
                if nc > 0 {
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        ni,
                        as_i32(nc)?,
                        mi,
                        2.0,
                        &c,
                        ni,
                        &tau_x,
                        mi,
                        0.0,
                        &mut part_mut(l_core, x * no, n * nc),
                        ni,
                    )?;
                }
                gpu.gemm(
                    OP_N,
                    OP_N,
                    ni,
                    ai,
                    mi,
                    1.0,
                    &c,
                    ni,
                    &part(&tau_x, m * nc, m * a),
                    mi,
                    0.0,
                    &mut part_mut(half, 0, n * a),
                    ni,
                )?;
                gpu.gemm(
                    OP_N,
                    OP_N,
                    ni,
                    ai,
                    ai,
                    1.0,
                    &part(half, 0, n * a),
                    ni,
                    &gamma,
                    ai,
                    0.0,
                    &mut part_mut(l_act, x * no + n * nc, n * a),
                    ni,
                )?;
            }
        }
        Ok(())
    }

    /// Builds G[dD_c] and G[dD_a] of τ^x in the AO basis, the widest block of
    /// coordinates the ERI buffer holds a pass.
    pub(super) fn tau_passes(&mut self, held: &mut Held<'_>, walk: &Walk<'_, '_>) -> Status {
        let Shape { n, nc, a, .. } = self.shape;
        let (o, n2, w) = (nc + a, n * n, 3 * walk.atoms.len());
        let (manager, dims, bases) = (walk.manager, walk.dims, walk.bases);
        let c_occ = part(&walk.point.c, 0, n * o);
        let no = n * o;
        let Tenants { factors, sums, .. } = self;
        let [l_core, l_act] = &*factors;
        // Coordinate x's core density at 2 x and active one at 2 x + 1.
        let densities: Vec<Density<'_>> = (0..w)
            .flat_map(|x| [l_core, l_act].map(|l| Density::Shared(part(l, x * no, no), c_occ, o)))
            .collect();
        // The widest block whose pass the ERI buffer holds; at none, a
        // block of one, the pass `least` holds, which the pass refuses
        // itself where the buffer is under it.
        let k = widest_in(1, w, |k| {
            manager
                .pass_width(dims, &densities[..2 * k], 2 * k, false)
                .is_some()
        })
        .unwrap_or(1);
        let mut passes = 0;
        for block in (0..w).step_by(k) {
            let x_end = (block + k).min(w);
            let d = &densities[2 * block..2 * x_end];
            // Sum i weighs density i alone: its J − ½ K.
            let unit = |i: usize, scale: f64| -> Vec<f64> {
                (0..d.len())
                    .map(|j| if j == i { scale } else { 0.0 })
                    .collect()
            };
            let weights: Vec<(Vec<f64>, Vec<f64>)> = (0..d.len())
                .map(|i| (unit(i, 1.0), unit(i, -0.5)))
                .collect();
            let mut jk_sums: Vec<JkSum<'_, '_>> = (sums[block..x_end].iter_mut())
                .flat_map(|pair| pair.each_mut().map(|s| part_mut(s, 0, n2)))
                .zip(&weights)
                .map(|(into, (j, k))| JkSum { j, k, into })
                .collect();
            manager.build_jk(dims, bases.0, held, (d, false), &mut jk_sums)?;
            passes += 1;
        }
        log::debug!(
            "the CASSCF derivative: τ^x of the run's {w} coordinates in {passes} J/K calls of \
             at most {k}"
        );
        Ok(())
    }

    /// Carries each coordinate's two G sums into the MO basis, `Cᵀ G C`.
    pub(super) fn tau_sums(&mut self, held: &mut Held<'_>, walk: &Walk<'_, '_>) -> Status {
        let Shape { n, m, .. } = self.shape;
        let (m2, w, c) = (m * m, 3 * walk.atoms.len(), walk.point.c);
        let Tenants {
            stacks, half, sums, ..
        } = self;
        let [_, _, _, _, gc, ga] = stacks;
        {
            let gpu = held.gpu(GPU0);
            for (x, [s_core, s_act]) in sums.iter().take(w).enumerate() {
                for (sum, into) in [(s_core, &mut *gc), (s_act, &mut *ga)] {
                    fb_recipes::congruence(
                        gpu,
                        (m, n, n, m),
                        (OP_T, &c),
                        sum,
                        (OP_N, &c),
                        (1.0, 0.0),
                        half,
                        &mut part_mut(into, x * m2, m2),
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Writes what the τ terms read of the point: G1 and G2 from the host's
    /// symmetrized Γ, Q, and A^x into Ã's place.
    pub(super) fn tau_point(&mut self, held: &mut Held<'_>, walk: &Walk<'_, '_>) -> Status {
        let Shape { m, nc, a, .. } = self.shape;
        let (a4, ma, w) = (a.pow(4), m * a, 3 * walk.atoms.len());
        let Extents { mi, ai, .. } = walk.extents;
        let (point, gamma, gamma2) = (walk.point, walk.point.rdms.0, walk.point.rdms.1);
        let Tenants {
            ax,
            act,
            qm,
            g,
            h_zero,
            h_work,
            ..
        } = self;
        let gpu = held.gpu(GPU0);
        read(gpu, &mut h_zero[1], &gamma2, a4)?;
        let g2 = &mut h_work[..a4];
        symmetrized(&host(&h_zero[1])[..a4], a, g2);
        let mut up = crate::home(&mut h_zero[1], "Γ's");
        rdm_factors(a, g2, &mut up[..2 * a4]);
        let mut to = part_mut(g, 0, 2 * a4);
        h_zero[1] = Some(turn_read!(gpu.stream().upload(&mut to, up)?)?);
        let f = point.fock;
        gpu.stream()
            .copy_device(&mut *qm, &part(&f.generalized, m * nc, ma))?;
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            ai,
            ai,
            -1.0,
            &part(&f.inactive, m * nc, ma),
            mi,
            &gamma,
            ai,
            1.0,
            qm,
            mi,
        )?;
        gpu.stream()
            .copy_device(&mut part_mut(act, 0, w * ma), &part(ax, 0, w * ma))?;
        Ok(())
    }

    /// Adds `τ X + X τ` onto h^x, G[dD_c] and G[dD_a], X the point's h, F^I
    /// and F^A, and τ Q onto Ã.
    pub(super) fn tau_focks(
        &mut self,
        held: &mut Held<'_>,
        walk: &Walk<'_, '_>,
        batches: &Batches,
    ) -> Status {
        let m = self.shape.m;
        let m2 = m * m;
        let Extents { mi, ai, .. } = walk.extents;
        let Batches {
            wi,
            square_stride,
            act_stride,
            ..
        } = *batches;
        let f = walk.point.fock;
        let Tenants {
            stacks,
            h_mo,
            act,
            qm,
            ..
        } = self;
        let [hx, tau, _, _, gc, ga] = stacks;
        let gpu = held.gpu(GPU0);
        for (zeroth, into) in [
            (part(h_mo, 0, m2), &mut *hx),
            (part(&f.inactive, 0, m2), &mut *gc),
            (part(&f.active, 0, m2), &mut *ga),
        ] {
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                mi,
                mi,
                mi,
                1.0,
                &*tau,
                mi,
                square_stride,
                &zeroth,
                mi,
                0,
                1.0,
                into,
                mi,
                square_stride,
                wi,
            )?;
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                mi,
                mi,
                mi,
                1.0,
                &zeroth,
                mi,
                0,
                &*tau,
                mi,
                square_stride,
                1.0,
                into,
                mi,
                square_stride,
                wi,
            )?;
        }
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            mi,
            ai,
            mi,
            1.0,
            &*tau,
            mi,
            square_stride,
            &*qm,
            mi,
            0,
            1.0,
            act,
            mi,
            act_stride,
            wi,
        )?;
        Ok(())
    }

    /// Adds the τ terms over the active integrals, a coordinate at a time.
    ///
    /// `Σ_avw (pa|vw) R1 + 2 Σ_uaw (pu|aw) R2` onto Ã and `Σ_b τ_bt (bu|vw) +
    /// τ_bu (tb|vw)` onto (tu|vw)^x's fitted half.
    pub(super) fn tau_active(
        &mut self,
        held: &mut Held<'_>,
        walk: &Walk<'_, '_>,
        batches: &Batches,
    ) -> Status {
        let Shape { m, nc, a, .. } = self.shape;
        let (m2, a2, a3, a4, ma) = (m * m, a * a, a.pow(3), a.pow(4), m * a);
        let w = 3 * walk.atoms.len();
        let Extents { mi, ai, .. } = walk.extents;
        let Batches { a3i, ma2i, .. } = *batches;
        let point = walk.point;
        let Tenants {
            stacks,
            eri,
            act,
            r,
            g,
            ..
        } = self;
        let [_, tau, ..] = stacks;
        let gpu = held.gpu(GPU0);
        let (ppaa, papa) = point.integrals;
        let factors = [(&ppaa, part(g, 0, a4), 1.0), (&papa, part(g, a4, a4), 2.0)];
        // ppaa's (b, nc + u) block at (v, w), and its (nc + t, b) one.
        let (cols, rows) = (
            part(&ppaa, m * nc, ppaa.len() - m * nc),
            part(&ppaa, nc, ppaa.len() - nc),
        );
        let pair_stride = as_i64(m2 * a)?;
        for x in 0..w {
            let tau_act = part(&*tau, x * m2 + m * nc, ma);
            let mut act_x = part_mut(act, x * ma, ma);
            for (integrals, factor, scale) in &factors {
                gpu.gemm(
                    OP_N, OP_N, mi, a3i, ai, 1.0, &tau_act, mi, factor, ai, 0.0, r, mi,
                )?;
                gpu.gemm(
                    OP_N, OP_N, mi, ai, ma2i, *scale, *integrals, mi, &*r, ma2i, 1.0, &mut act_x,
                    mi,
                )?;
            }
            // (u, t) of the block (v, w) at x a⁴ + a² (w + a v), a v's
            // blocks a batch over w.
            for v in 0..a {
                let at = m2 * v;
                let mut block = part_mut(eri, x * a4 + a3 * v, a3);
                gpu.gemm_strided_batched(
                    OP_T,
                    OP_N,
                    ai,
                    ai,
                    mi,
                    1.0,
                    &part(&cols, at, cols.len() - at),
                    mi,
                    pair_stride,
                    &tau_act,
                    mi,
                    0,
                    1.0,
                    &mut block,
                    ai,
                    as_i64(a2)?,
                    ai,
                )?;
                gpu.gemm_strided_batched(
                    OP_T,
                    OP_T,
                    ai,
                    ai,
                    mi,
                    1.0,
                    &tau_act,
                    mi,
                    0,
                    &part(&rows, at, rows.len() - at),
                    mi,
                    pair_stride,
                    1.0,
                    &mut block,
                    ai,
                    as_i64(a2)?,
                    ai,
                )?;
            }
        }
        Ok(())
    }
}
