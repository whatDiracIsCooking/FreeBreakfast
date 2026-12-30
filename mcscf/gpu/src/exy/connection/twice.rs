//! Holds step 8 of the connection terms: `E^(2)[τ^x, τ^y]`'s two Gram
//! matrices and, at a rotation, their derivative.

use fb_core::error_handling::Status;
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut, part, part_mut};

use super::super::Tenants;
use super::{Sizes, rotated_tenants};
use crate::gradient::whole;
use crate::{OP_N, OP_T, as_i32, as_i64};

/// R^x over the aux functions `[q0, q0 + width)` of every coordinate x
/// into `r`, `(Q, i, j)` at `x · width n_occ² + Q + width (i + n_occ j)`,
/// at `sizes`' `(n_aux, n_mo, n_occ)`: `R^x(Q, i, j) = Σ_p B(Q, p, j)
/// τ^x(p, i)` summed over `terms`, each a B `(Q, p, r)` at `Q + n_aux (p +
/// n_mo r)`, a τ stack `n_mo²` a coordinate and the β its product adds
/// at, an occupied j at a time batched over x.
///
/// # Errors
/// The library's refusal.
fn occupied_rows(
    gpu: &GpuResources,
    sizes: &Sizes,
    q0: usize,
    width: usize,
    terms: &[(&Part<'_, f64>, &Part<'_, f64>, f64)],
    r: &mut PartMut<'_, f64>,
) -> Status {
    let Sizes { q, m, o, .. } = *sizes;
    let (mm, woo) = (m * m, width * o * o);
    let n3 = r.len() / woo;
    // The extents the BLAS takes, within the caller's contracts' i32.
    let (wi, mi, oi, n3i) = (as_i32(width)?, as_i32(m)?, as_i32(o)?, as_i32(n3)?);
    for j in 0..o {
        let (at, to) = (q0 + q * m * j, width * o * j);
        for (b, tau, beta) in terms {
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                wi,
                oi,
                mi,
                1.0,
                &part(*b, at, b.len() - at),
                as_i32(q)?,
                0,
                *tau,
                mi,
                as_i64(mm)?,
                *beta,
                &mut part_mut(r, to, n3 * woo - to),
                wi,
                as_i64(woo)?,
                n3i,
            )?;
        }
    }
    Ok(())
}

impl Tenants<'_> {
    /// Step 8, per x: V^x, and at a rotation V′^x after it.
    pub(super) fn twice_columns(
        &mut self,
        gpu: &GpuResources,
        sizes: &Sizes,
        rotated: bool,
    ) -> Status {
        for x in 0..sizes.n3 {
            self.twice_column(gpu, sizes, x)?;
            if rotated {
                self.twice_column_at_rotation(gpu, sizes, x)?;
            }
        }
        Ok(())
    }

    /// Coordinate x's Y = B τ^x_occ an orbital p of B at a time, `(Q, i,
    /// p)` at `Q + n_aux (i + n_occ p)`, and `V^x = 2 Yᵀ G + 2 h τ^x_occ D`.
    fn twice_column(&mut self, gpu: &GpuResources, sizes: &Sizes, x: usize) -> Status {
        let Sizes {
            m,
            o,
            q,
            mi,
            oi,
            qi,
            ..
        } = *sizes;
        let mm = m * m;
        let Tenants {
            d_occ,
            b_all,
            g_fit,
            h_mo,
            tau,
            y,
            v,
            h_tau,
            ..
        } = self;
        let (d_occ, b_all, g_fit, h_mo) = (whole(d_occ), whole(b_all), whole(g_fit), whole(h_mo));
        let (tau, mut y, mut v, mut h_tau) = (whole(tau), whole(y), whole(v), whole(h_tau));
        let tau_x = part(&tau, x * mm, mm);
        let mut v_x = part_mut(&mut v, x * m * o, m * o);
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            qi,
            oi,
            mi,
            1.0,
            &b_all,
            qi,
            as_i64(q * m)?,
            &tau_x,
            mi,
            0,
            0.0,
            &mut y,
            qi,
            as_i64(q * o)?,
            mi,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            oi,
            as_i32(q * o)?,
            2.0,
            &y,
            as_i32(q * o)?,
            &g_fit,
            as_i32(q * o)?,
            0.0,
            &mut v_x,
            mi,
        )?;
        gpu.gemm(
            OP_N, OP_N, mi, oi, mi, 1.0, &h_mo, mi, &tau_x, mi, 0.0, &mut h_tau, mi,
        )?;
        gpu.gemm(
            OP_N, OP_N, mi, oi, oi, 2.0, &h_tau, mi, &d_occ, oi, 1.0, &mut v_x, mi,
        )?;
        Ok(())
    }

    /// Coordinate x's Y′ = B′ τ^x_occ + B τ′^x_occ and V′^x = 2 Y′ᵀ G + 2 Yᵀ
    /// G′ + 2 h τ′^x_occ D + 2 h′ τ^x_occ D, Y coordinate x's still.
    fn twice_column_at_rotation(&mut self, gpu: &GpuResources, sizes: &Sizes, x: usize) -> Status {
        let Sizes {
            m,
            o,
            q,
            mi,
            oi,
            qi,
            ..
        } = *sizes;
        let mm = m * m;
        let Tenants {
            d_occ,
            b_all,
            g_fit,
            h_mo,
            tau,
            y,
            h_tau,
            rotation,
            ..
        } = self;
        let rot = rotated_tenants(rotation);
        let (d_occ, b_all, g_fit, h_mo) = (whole(d_occ), whole(b_all), whole(g_fit), whole(h_mo));
        let (tau, y, mut h_tau) = (whole(tau), whole(y), whole(h_tau));
        let tau_x = part(&tau, x * mm, mm);
        // Y′ = B′ τ^x_occ + B τ′^x_occ, R′^x its occupied rows,
        // taken again below; V′^x = 2 Y′ᵀ G + 2 Yᵀ G′ + 2 h τ′^x_occ D + 2 h′ τ^x_occ D.
        let tau_rot = part(&rot.tau, x * mm, mm);
        for (b, t, beta) in [
            (part(&rot.b, 0, q * mm), tau_x, 0.0),
            (part(&b_all, 0, q * mm), tau_rot, 1.0),
        ] {
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                qi,
                oi,
                mi,
                1.0,
                &b,
                qi,
                as_i64(q * m)?,
                &t,
                mi,
                0,
                beta,
                &mut rot.y,
                qi,
                as_i64(q * o)?,
                mi,
            )?;
        }
        let mut v_rot = part_mut(&mut rot.v, x * m * o, m * o);
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            oi,
            as_i32(q * o)?,
            2.0,
            &rot.y,
            as_i32(q * o)?,
            &g_fit,
            as_i32(q * o)?,
            0.0,
            &mut v_rot,
            mi,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            oi,
            as_i32(q * o)?,
            2.0,
            &y,
            as_i32(q * o)?,
            &rot.g,
            as_i32(q * o)?,
            1.0,
            &mut v_rot,
            mi,
        )?;
        for (left, t) in [(part(&h_mo, 0, mm), tau_rot), (part(&rot.h, 0, mm), tau_x)] {
            gpu.gemm(
                OP_N, OP_N, mi, oi, mi, 1.0, &left, mi, &t, mi, 0.0, &mut h_tau, mi,
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, oi, oi, 2.0, &h_tau, mi, &d_occ, oi, 1.0, &mut v_rot, mi,
            )?;
        }
        Ok(())
    }

    /// Step 8's first Gram matrix: `⟨V^x, τ^y_occ⟩`, τ^y_occ the first
    /// `n_mo n_occ` of slab y; rotated, `⟨V′^x, τ^y_occ⟩ + ⟨V^x, τ′^y_occ⟩`.
    pub(super) fn twice_products(
        &mut self,
        gpu: &GpuResources,
        sizes: &Sizes,
        rotated: bool,
    ) -> Status {
        let Sizes {
            m, o, n3, n3i, mmi, ..
        } = *sizes;
        let (mm, nn) = (m * m, n3 * n3);
        let Tenants {
            tau,
            v,
            products,
            rotation,
            ..
        } = self;
        let rotation = rotated.then(|| ((), rotated_tenants(rotation)));
        let (tau, v, mut products) = (whole(tau), whole(v), whole(products));
        let (v_all, tau_all) = (n3 * m * o, n3 * mm);
        let unrotated = (part(&v, 0, v_all), part(&tau, 0, tau_all));
        let grams = match &rotation {
            Some((_, rot)) => [
                (part(&rot.v, 0, v_all), part(&tau, 0, tau_all)),
                (part(&v, 0, v_all), part(&rot.tau, 0, tau_all)),
            ],
            None => [unrotated, unrotated],
        };
        let count = if rotation.is_some() { 2 } else { 1 };
        for (at, (left, right)) in grams.into_iter().take(count).enumerate() {
            gpu.gemm(
                OP_T,
                OP_N,
                n3i,
                n3i,
                as_i32(m * o)?,
                1.0,
                &left,
                as_i32(m * o)?,
                &right,
                mmi,
                if at == 0 { 0.0 } else { 1.0 },
                &mut part_mut(&mut products, 2 * nn, nn),
                n3i,
            )?;
        }
        Ok(())
    }

    /// Step 8's second Gram matrix: `4 ⟨R^x, R^y Γ⟩`, a chunk of the aux
    /// functions at a time; rotated, `4 ⟨R′^x, R^y Γ⟩`.
    pub(super) fn row_products(
        &mut self,
        gpu: &GpuResources,
        sizes: &Sizes,
        rotated: bool,
    ) -> Status {
        let Sizes {
            m,
            o,
            q,
            n3,
            chunk,
            n3i,
            ooi,
            ..
        } = *sizes;
        let (mm, oo, nn) = (m * m, o * o, n3 * n3);
        let Tenants {
            gamma_occ,
            b_all,
            tau,
            r,
            r_gamma,
            products,
            rotation,
            ..
        } = self;
        let rotation = rotated.then(|| ((), rotated_tenants(rotation)));
        let (gamma_occ, b_all, tau) = (whole(gamma_occ), whole(b_all), whole(tau));
        let (mut r, mut r_gamma, mut products) = (whole(r), whole(r_gamma), whole(products));
        // `4 ⟨R^x, R^y Γ⟩`, a chunk of the aux functions at a time: every
        // x's R^x over the chunk, `(Q, i, j)` at `Q + chunk (i + n_occ j)`,
        // then `R^y Γ`; rotated, `4 ⟨R′^x, R^y Γ⟩`, R′^x over R^x once its
        // `R^y Γ` is formed, its transpose added below.
        let dual = (rotation.as_ref())
            .map(|(_, rot)| (part(&rot.b, 0, q * mm), part(&rot.tau, 0, n3 * mm)));
        let (b, t) = (part(&b_all, 0, q * mm), part(&tau, 0, n3 * mm));
        for q0 in (0..q).step_by(chunk) {
            let width = chunk.min(q - q0);
            let woo = width * oo;
            let (wi, wooi) = (as_i32(width)?, as_i32(woo)?);
            occupied_rows(
                gpu,
                sizes,
                q0,
                width,
                &[(&b, &t, 0.0)],
                &mut part_mut(&mut r, 0, n3 * woo),
            )?;
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                wi,
                ooi,
                ooi,
                1.0,
                &part(&r, 0, n3 * woo),
                wi,
                as_i64(woo)?,
                &gamma_occ,
                ooi,
                0,
                0.0,
                &mut part_mut(&mut r_gamma, 0, n3 * woo),
                wi,
                as_i64(woo)?,
                n3i,
            )?;
            if let Some((b_rot, tau_rot)) = &dual {
                occupied_rows(
                    gpu,
                    sizes,
                    q0,
                    width,
                    &[(b_rot, &t, 0.0), (&b, tau_rot, 1.0)],
                    &mut part_mut(&mut r, 0, n3 * woo),
                )?;
            }
            gpu.gemm(
                OP_T,
                OP_N,
                n3i,
                n3i,
                wooi,
                4.0,
                &part(&r, 0, n3 * woo),
                wooi,
                &part(&r_gamma, 0, n3 * woo),
                wooi,
                if q0 == 0 { 0.0 } else { 1.0 },
                &mut part_mut(&mut products, 3 * nn, nn),
                n3i,
            )?;
        }
        Ok(())
    }
}
