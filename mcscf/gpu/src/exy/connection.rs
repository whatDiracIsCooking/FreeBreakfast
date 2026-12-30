//! Computes the connection terms and, at a rotation, their derivative: the
//! one body of [`Tenants::build`] and [`Tenants::rotated`].

use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_recipes::Parity;

use super::{Connection, GPU0, Shape, Tenants, occupied_rdms};
use crate::gradient::whole;
use crate::{OP_N, OP_T, as_i32, as_i64, home};

/// R^x over the aux functions `[q0, q0 + width)` of every coordinate x
/// into `r`, `(Q, i, j)` at `x · width n_occ² + Q + width (i + n_occ j)`,
/// at `shape` `(n_aux, n_mo, n_occ)`: `R^x(Q, i, j) = Σ_p B(Q, p, j)
/// τ^x(p, i)` summed over `terms`, each a B `(Q, p, r)` at `Q + n_aux (p +
/// n_mo r)`, a τ stack `n_mo²` a coordinate and the β its product adds
/// at, an occupied j at a time batched over x.
///
/// # Errors
/// The library's refusal.
fn occupied_rows(
    gpu: &GpuResources,
    ((q, m, o), q0, width): ((usize, usize, usize), usize, usize),
    terms: &[(&Part<'_, f64>, &Part<'_, f64>, f64)],
    r: &mut PartMut<'_, f64>,
) -> Status {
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
    /// [`Self::build`] and [`Self::rotated`]: the connection terms, at
    /// `kappa` their derivative along C → C (1 + ε K).
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's transform, the orbitals, the functional, the first derivatives, the rotation and where each piece goes"
    )]
    #[expect(clippy::too_many_lines, reason = "the call, piece by piece")]
    #[track_caller]
    pub(super) fn connection(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, n_mo): (Part<'_, f64>, usize),
        (n_core, n_act): (usize, usize),
        (gamma, gamma2, omega): (&[f64], &[f64], f64),
        h: Part<'_, f64>,
        (s_x, fock_x): (&[f64], &[f64]),
        kappa: Option<Part<'_, f64>>,
        into: Connection<'_>,
    ) -> Status {
        let Shape {
            n, q, atoms, chunk, ..
        } = self.shape;
        let m = n_mo;
        let o = n_core + n_act;
        let n3 = 3 * atoms;
        let (mm, oo, qoo) = (m * m, o * o, q * o * o);
        let Tenants {
            d_occ,
            gamma_occ,
            b_all,
            b_oo,
            g_fit,
            h_mo,
            fock,
            neg_sym,
            half,
            s_ao,
            tau,
            f_tau,
            y,
            r,
            r_gamma,
            v,
            h_tau,
            products,
            d_ao,
            w_ao,
            h_raw,
            h_io,
            rotation,
            ..
        } = self;
        let mut rotation = kappa.map(|k| {
            (
                k,
                rotation
                    .as_mut()
                    .expect("the spans were laid out with the rotation"),
            )
        });
        let (mut d_occ, mut gamma_occ) = (whole(d_occ), whole(gamma_occ));
        let (mut b_all, mut b_oo, mut g_fit) = (whole(b_all), whole(b_oo), whole(g_fit));
        let (mut h_mo, mut fock, mut neg_sym) = (whole(h_mo), whole(fock), whole(neg_sym));
        let (mut half, mut s_ao, mut tau, mut f_tau) =
            (whole(half), whole(s_ao), whole(tau), whole(f_tau));
        let (mut y, mut r, mut r_gamma, mut v) = (whole(y), whole(r), whole(r_gamma), whole(v));
        let (mut h_tau, mut products) = (whole(h_tau), whole(products));
        let (mut d_ao, mut w_ao) = (whole(d_ao), whole(w_ao));
        // The extents the BLAS takes, each within the contracts' i32.
        let (ni, mi, oi, qi) = (as_i32(n)?, as_i32(m)?, as_i32(o)?, as_i32(q)?);
        let (n3i, mmi, ooi) = (as_i32(n3)?, as_i32(mm)?, as_i32(oo)?);
        let c_occ = part(&c, 0, n * o);
        let mut io = home(h_io, "copies'");

        // 1. B over every MO pair, `(Q, p, r)` at `Q + n_aux (p + n_mo r)`,
        //    up to gpu0, then its occupied pairs, `(Q, i, j)` at
        //    `Q + n_aux (i + n_occ j)`.
        manager.transform(dims, basis, held, (c, m), (c, m), (None, &mut io[..q * mm]))?;
        let gpu = held.gpu(GPU0);
        io = turn_read!(gpu.stream().upload(&mut b_all, io)?)?;
        gpu.stream().copy_2d(
            &mut b_oo,
            as_i32(q * o)?,
            &b_all,
            as_i32(q * m)?,
            as_i32(q * o)?,
            oi,
        )?;

        // 2. D and Γ over the occupied orbitals, then G = B_oo Γ.
        {
            let (d_host, rest) = io.split_at_mut(oo);
            occupied_rdms(
                (n_core, n_act),
                (gamma, gamma2, omega),
                (d_host, &mut rest[..o.pow(4)], h_raw),
            );
        }
        io = turn_read!(gpu.stream().upload(&mut d_occ, io)?)?;
        io.copy_within(oo..oo + o.pow(4), 0);
        io = turn_read!(gpu.stream().upload(&mut gamma_occ, io)?)?;
        gpu.gemm(
            OP_N, OP_N, qi, ooi, ooi, 1.0, &b_oo, qi, &gamma_occ, ooi, 0.0, &mut g_fit, qi,
        )?;

        // 3. h in the MO basis, then F: `h[:, occ] D` and
        //    `Σ_Q,r B_Q,rp G_Q,rq` into its occupied columns.
        fb_recipes::congruence(
            gpu,
            (m, n, n, m),
            (OP_T, &c),
            &h,
            (OP_N, &c),
            (1.0, 0.0),
            &mut half,
            &mut h_mo,
        )?;
        gpu.stream().zero(&mut fock)?;
        gpu.gemm(
            OP_N, OP_N, mi, oi, oi, 1.0, &h_mo, mi, &d_occ, oi, 0.0, &mut fock, mi,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            oi,
            as_i32(q * o)?,
            1.0,
            &b_all,
            as_i32(q * m)?,
            &g_fit,
            as_i32(q * o)?,
            1.0,
            &mut fock,
            mi,
        )?;
        if let Some((k, rot)) = rotation.as_mut() {
            let k = &*k;
            // B′ = B K − K B, `K B_Q` a column r of B at a time as
            // `slab_r Kᵀ`; G′ = B′_oo Γ through R's room, which holds
            // `n_aux n_occ²` (a chunk is at least `n_aux / n_atom`); h′ =
            // h K − K h.
            gpu.gemm(
                OP_N,
                OP_N,
                as_i32(q * m)?,
                mi,
                mi,
                1.0,
                &b_all,
                as_i32(q * m)?,
                k,
                mi,
                0.0,
                &mut rot.b,
                as_i32(q * m)?,
            )?;
            gpu.gemm_strided_batched(
                OP_N,
                OP_T,
                qi,
                mi,
                mi,
                -1.0,
                &b_all,
                qi,
                as_i64(q * m)?,
                k,
                mi,
                0,
                1.0,
                &mut rot.b,
                qi,
                as_i64(q * m)?,
                mi,
            )?;
            gpu.stream().copy_2d(
                &mut part_mut(&mut r, 0, qoo),
                as_i32(q * o)?,
                &rot.b,
                as_i32(q * m)?,
                as_i32(q * o)?,
                oi,
            )?;
            gpu.gemm(
                OP_N,
                OP_N,
                qi,
                ooi,
                ooi,
                1.0,
                &part(&r, 0, qoo),
                qi,
                &gamma_occ,
                ooi,
                0.0,
                &mut rot.g,
                qi,
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, mi, mi, 1.0, &h_mo, mi, k, mi, 0.0, &mut rot.h, mi,
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, mi, mi, -1.0, k, mi, &h_mo, mi, 1.0, &mut rot.h, mi,
            )?;
            // F_L = F Kᵀ + h K D + Σ_Q,a B_Q,ap G̃_Q,aq + Σ_Q,r B_Q,rp G′_Q,rq,
            // G̃_Q,aq = Σ_r K_ar G_Q,rq into Y′'s room, F_L formed in the
            // τ products' room and then over F.
            gpu.gemm_strided_batched(
                OP_N,
                OP_T,
                qi,
                mi,
                oi,
                1.0,
                &g_fit,
                qi,
                as_i64(q * o)?,
                k,
                mi,
                0,
                0.0,
                &mut rot.y,
                qi,
                as_i64(q * m)?,
                oi,
            )?;
            let mut f_l = part_mut(&mut f_tau, 0, mm);
            gpu.gemm(
                OP_N, OP_T, mi, mi, mi, 1.0, &fock, mi, k, mi, 0.0, &mut f_l, mi,
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, oi, mi, 1.0, &h_mo, mi, k, mi, 0.0, &mut h_tau, mi,
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, oi, oi, 1.0, &h_tau, mi, &d_occ, oi, 1.0, &mut f_l, mi,
            )?;
            gpu.gemm(
                OP_T,
                OP_N,
                mi,
                oi,
                as_i32(q * m)?,
                1.0,
                &b_all,
                as_i32(q * m)?,
                &rot.y,
                as_i32(q * m)?,
                1.0,
                &mut f_l,
                mi,
            )?;
            gpu.gemm(
                OP_T,
                OP_N,
                mi,
                oi,
                as_i32(q * o)?,
                1.0,
                &b_all,
                as_i32(q * m)?,
                &rot.g,
                as_i32(q * o)?,
                1.0,
                &mut f_l,
                mi,
            )?;
            gpu.stream().copy_device(&mut fock, &f_l)?;
        }
        fb_recipes::symmetrize(gpu, m, (-0.5, Parity::Symmetric), &fock, &mut neg_sym)?;

        // 4. W = C sym(F) Cᵀ and D^AO = C_occ D C_occᵀ, down to the host.
        gpu.gemm(
            OP_N, OP_N, ni, mi, mi, -1.0, &c, ni, &neg_sym, mi, 0.0, &mut half, ni,
        )?;
        gpu.gemm(
            OP_N, OP_T, ni, ni, mi, 1.0, &half, ni, &c, ni, 0.0, &mut w_ao, ni,
        )?;
        if let Some((k, rot)) = rotation.as_mut() {
            // D^AO's derivative X + Xᵀ, X = C̃_occ D C_occᵀ, C̃_occ = C K[:, occ].
            gpu.gemm(
                OP_N, OP_N, ni, oi, mi, 1.0, &c, ni, &*k, mi, 0.0, &mut rot.c, ni,
            )?;
            gpu.gemm(
                OP_N, OP_N, ni, oi, oi, 1.0, &rot.c, ni, &d_occ, oi, 0.0, &mut half, ni,
            )?;
            gpu.gemm(
                OP_N, OP_T, ni, ni, oi, 1.0, &half, ni, &c_occ, ni, 0.0, &mut s_ao, ni,
            )?;
            fb_recipes::symmetrize(gpu, n, (1.0, Parity::Symmetric), &s_ao, &mut d_ao)?;
        } else {
            gpu.gemm(
                OP_N, OP_N, ni, oi, oi, 1.0, &c_occ, ni, &d_occ, oi, 0.0, &mut half, ni,
            )?;
            gpu.gemm(
                OP_N, OP_T, ni, ni, oi, 1.0, &half, ni, &c_occ, ni, 0.0, &mut d_ao, ni,
            )?;
        }
        io = turn_read!(gpu.stream().download(io, &w_ao)?)?;
        into.weight.copy_from_slice(&io[..n * n]);
        io = turn_read!(gpu.stream().download(io, &d_ao)?)?;
        into.density.copy_from_slice(&io[..n * n]);

        // 5. τ^x = −½ Cᵀ S^x C, a coordinate at a time.
        for (x, sx) in s_x.chunks(n * n).enumerate() {
            io[..n * n].copy_from_slice(sx);
            io = turn_read!(gpu.stream().upload(&mut s_ao, io)?)?;
            fb_recipes::congruence(
                gpu,
                (m, n, n, m),
                (OP_T, &c),
                &s_ao,
                (OP_N, &c),
                (-0.5, 0.0),
                &mut half,
                &mut part_mut(&mut tau, x * mm, mm),
            )?;
        }

        // τ′ = τ K − K τ over every x.
        if let Some((k, rot)) = rotation.as_mut() {
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                mi,
                mi,
                mi,
                1.0,
                &tau,
                mi,
                i64::from(mmi),
                &*k,
                mi,
                0,
                0.0,
                &mut rot.tau,
                mi,
                i64::from(mmi),
                n3i,
            )?;
            gpu.gemm(
                OP_N,
                OP_N,
                mi,
                as_i32(m * n3)?,
                mi,
                -1.0,
                &*k,
                mi,
                &tau,
                mi,
                1.0,
                &mut rot.tau,
                mi,
            )?;
        }

        // 6. The ⅜ part: −sym(F) τ over every x as one gemm, then
        //    `−6 ⟨−sym(F) τ^x, τ^y⟩`.
        let nn = n3 * n3;
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            as_i32(m * n3)?,
            mi,
            1.0,
            &neg_sym,
            mi,
            &tau,
            mi,
            0.0,
            &mut f_tau,
            mi,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            n3i,
            n3i,
            mmi,
            -6.0,
            &f_tau,
            mmi,
            &tau,
            mmi,
            0.0,
            &mut part_mut(&mut products, 0, nn),
            n3i,
        )?;

        // 7. `⟨F^[x], τ^y⟩`, F^[x] up into the product's room.
        for (x, fx) in fock_x.chunks(mm).enumerate() {
            io[..mm].copy_from_slice(fx);
            io = turn_read!(
                gpu.stream()
                    .upload(&mut part_mut(&mut f_tau, x * mm, mm), io)?
            )?;
        }
        gpu.gemm(
            OP_T,
            OP_N,
            n3i,
            n3i,
            mmi,
            1.0,
            &f_tau,
            mmi,
            &tau,
            mmi,
            0.0,
            &mut part_mut(&mut products, nn, nn),
            n3i,
        )?;

        // 8. E^(2): per x, Y = B τ^x_occ an orbital p of B at a time,
        //    `(Q, i, p)` at `Q + n_aux (i + n_occ p)`, `V^x = 2 Yᵀ G + 2 h
        //    τ^x_occ D`; R^x, its occupied rows, is taken again below.
        for x in 0..n3 {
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
            if let Some((_, rot)) = rotation.as_mut() {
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
            }
        }
        // `⟨V^x, τ^y_occ⟩`, τ^y_occ the first `n_mo n_occ` of slab y; rotated,
        // `⟨V′^x, τ^y_occ⟩ + ⟨V^x, τ′^y_occ⟩`.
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
        // `4 ⟨R^x, R^y Γ⟩`, a chunk of the aux functions at a time: every
        // x's R^x over the chunk, `(Q, i, j)` at `Q + chunk (i + n_occ j)`,
        // then `R^y Γ`; rotated, `4 ⟨R′^x, R^y Γ⟩`, R′^x over R^x once its
        // `R^y Γ` is formed, its transpose added below.
        let dual = (rotation.as_ref())
            .map(|(_, rot)| (part(&rot.b, 0, q * mm), part(&rot.tau, 0, n3 * mm)));
        let (b, t) = (part(&b_all, 0, q * mm), part(&tau, 0, n3 * mm));
        let shape = (q, m, o);
        for q0 in (0..q).step_by(chunk) {
            let width = chunk.min(q - q0);
            let woo = width * oo;
            let (wi, wooi) = (as_i32(width)?, as_i32(woo)?);
            occupied_rows(
                gpu,
                (shape, q0, width),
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
                    (shape, q0, width),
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

        // 9. The four Gram matrices down, `(x, y)` at `x + 3 n_atom y`, into
        //    the pieces at `x · 3 n_atom + y`.
        io = turn_read!(gpu.stream().download(io, &products)?)?;
        {
            let (sq, rest) = io[..4 * nn].split_at(nn);
            let (fk, rest) = rest.split_at(nn);
            let (tw, tr) = rest.split_at(nn);
            for x in 0..n3 {
                for yy in 0..n3 {
                    let (xy, yx, at) = (x + n3 * yy, yy + n3 * x, x * n3 + yy);
                    into.second[at] = sq[xy];
                    into.fock[at] = 2.0 * (fk[xy] + fk[yx]);
                    into.twice[at] =
                        tw[xy] + tr[xy] + if rotation.is_some() { tr[yx] } else { 0.0 };
                }
            }
        }
        *h_io = Some(io);
        Ok(())
    }
}
