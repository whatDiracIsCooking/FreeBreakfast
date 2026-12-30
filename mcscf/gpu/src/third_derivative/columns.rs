//! Applies the operator to a block of columns, one column at a time.

use fb_ci::sigma::Layout as CiLayout;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::DeviceScratch;
use fb_core_gpu::device::{GpuResources, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_recipes::{Parity, symmetrize};

use super::terms::{
    add, ci_covector, densities, fock_add, h_add, pair_transform, pull_ci, right_transform, rotate,
    set_hamiltonian, symmetric_block, unpack,
};
use super::{GPU0, Tenants, ThirdDerivative};
use crate::{OP_N, OP_T, RIGHT, as_i32, as_i64, home};

impl ThirdDerivative<'_, '_> {
    /// [`Self::apply`] at L and h, the point's or, `shifted`, `wx` and
    /// `hw`, into `y`'s columns or, with none, the one column into `minus`.
    #[expect(
        clippy::too_many_lines,
        reason = "one column's covectors, step by step"
    )]
    pub(super) fn columns(
        &mut self,
        held: &mut Held<'_>,
        k: usize,
        v: &Part<'_, f64>,
        mut y: Option<&mut PartMut<'_, f64>>,
        shifted: bool,
    ) -> Status {
        let s = self.t.shape;
        let (m, q, o, l, r) = (s.m, s.q, s.o(), s.l, s.r);
        let size = self.size();
        let (count, rotations, weights) = (self.pairs.count(), self.rotations, self.weights);
        let slots = self.slots;
        let (alpha, beta) = self.sets;
        let gpu: &GpuResources = held.gpu(GPU0);
        let Tenants {
            sigmas: [sigma0, sigma_z, sigma_work],
            device,
            h_io,
            h_acc,
            h_raw,
            h_oo,
            h_ham,
            ..
        } = &mut *self.t;
        tenants!(
            device,
            [
                one, two_w, roots, _half, h_mo, l_mo, p0, gamma0, gamma_z, d0, d_z, k_z, h_k_z,
                d_zp, theta_z, rot_z, l_k_z, p_k_z, y0, y_b, m1, m_z, c1, c_z, ky, xm, hky, hx,
                m_n, m_y, t1, t2, t3, t4, lky, lx, pky, ps, yc, ya, gamma_y, gamma_a, ints, d_y,
                d_a, dyp, rot_y, rot_yz, c_y, c_n, w1, w2, v_dy, v_dz, g_d, ov, ctv, dtv, ctm,
                theta_y, x_theta, g1, g2, work, wx, hw, minus,
            ]
        );
        let (l_at, h_at) = if shifted {
            (&*wx, &*hw)
        } else {
            (&*l_mo, &*h_mo)
        };
        let sets = (alpha, beta);
        let full = CiLayout::Full;
        let mut io = home(h_io, "operator's");
        // The extents the BLAS takes, each within `new`'s contracts' i32.
        let (mi, oi, qi, li, ri) = (as_i32(m)?, as_i32(o)?, as_i32(q)?, as_i32(l)?, as_i32(r)?);
        let ooi = as_i32(o * o)?;
        let lo = part(l_at, 0, q * m * o);
        let mm = |alpha: f64,
                  a: &DeviceScratch<'_, f64>,
                  b: &DeviceScratch<'_, f64>,
                  beta: f64,
                  c: &mut DeviceScratch<'_, f64>| {
            gpu.gemm(OP_N, OP_N, mi, mi, mi, alpha, a, mi, b, mi, beta, c, mi)
        };

        for col in 0..k {
            let vc = part(v, col * size, size);

            // y's parameters, and the second-order rotation along y and z,
            // ½ (A_y A_z + A_z A_y) c; X = ½ (K_y K_z + K_z K_y).
            io = unpack(
                gpu,
                &s,
                (&self.pairs, slots, weights),
                &*roots,
                &vc,
                (&mut *ky, &mut *dyp, &mut *theta_y, &mut *rot_y),
                (&mut *ov, &mut *ctv, &mut *dtv),
                io,
            )?;
            mm(0.5, ky, k_z, 0.0, xm)?;
            mm(0.5, k_z, ky, 1.0, xm)?;
            rotate(
                gpu,
                &s,
                &*roots,
                (&*dyp, &*theta_y),
                &*rot_z,
                (&mut *ctv, &mut *dtv),
                w1,
            )?;
            rotate(
                gpu,
                &s,
                &*roots,
                (&*d_zp, &*theta_z),
                &*rot_y,
                (&mut *ctv, &mut *dtv),
                w2,
            )?;
            gpu.geam(OP_N, OP_N, li, ri, 0.5, &*w1, li, 0.5, &*w2, li, rot_yz, li)?;
            mm(1.0, h_at, ky, 0.0, hky)?;
            mm(1.0, h_at, xm, 0.0, hx)?;

            // The integrals: L K_y, L X, P(K_y), and P(X) + P(K_y, K_z),
            // `P(K_y, K_z) = K_yᵀ (L K_z) + K_zᵀ (L K_y)`.
            right_transform(gpu, &s, l_at, &*ky, lky)?;
            right_transform(gpu, &s, l_at, &*xm, lx)?;
            pair_transform(gpu, &s, l_at, &*ky, &*lky, pky)?;
            pair_transform(gpu, &s, l_at, &*xm, &*lx, ps)?;
            for (generator, transformed) in [(&*ky, &*l_k_z), (&*k_z, &*lky)] {
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    qi,
                    oi,
                    mi,
                    1.0,
                    transformed,
                    qi,
                    as_i64(q * m)?,
                    generator,
                    mi,
                    0,
                    1.0,
                    ps,
                    qi,
                    as_i64(q * o)?,
                    oi,
                )?;
            }

            // The densities: of A_y c, and of (A_y c, A_z c) with
            // (c, ½ (A_y A_z + A_z A_y) c).
            let dev = (&mut *g1, &mut *g2, &mut *work, &mut *ov);
            let host = (&mut **h_acc, &mut **h_raw);
            io = densities(
                gpu,
                sets,
                &s,
                weights,
                &[(&*roots, &*rot_y)],
                1.0,
                dev,
                host,
                io,
                (&mut *d_y, &mut *gamma_y),
            )?;
            let dev = (&mut *g1, &mut *g2, &mut *work, &mut *ov);
            let host = (&mut **h_acc, &mut **h_raw);
            io = densities(
                gpu,
                sets,
                &s,
                weights,
                &[(&*rot_y, &*rot_z), (&*roots, &*rot_yz)],
                1.0,
                dev,
                host,
                io,
                (&mut *d_a, &mut *gamma_a),
            )?;

            // Y_c = P(K_y) Γ_0 + P_0 Γ_y; Y_a = [P(X) + P(K_y, K_z)] Γ_0 +
            // P(K_y) Γ_z + P(K_z) Γ_y + P_0 Γ_a.
            for (i, (pair, gamma)) in [(&*pky, &*gamma0), (&*p0, &*gamma_y)]
                .into_iter()
                .enumerate()
            {
                let beta = if i == 0 { 0.0 } else { 1.0 };
                gpu.gemm(
                    OP_N, OP_N, qi, ooi, ooi, 1.0, pair, qi, gamma, ooi, beta, yc, qi,
                )?;
            }
            for (i, (pair, gamma)) in [
                (&*ps, &*gamma0),
                (&*pky, &*gamma_z),
                (&*p_k_z, &*gamma_y),
                (&*p0, &*gamma_a),
            ]
            .into_iter()
            .enumerate()
            {
                let beta = if i == 0 { 0.0 } else { 1.0 };
                gpu.gemm(
                    OP_N, OP_N, qi, ooi, ooi, 1.0, pair, qi, gamma, ooi, beta, ya, qi,
                )?;
            }

            // The orbital covectors, occupied columns: N_y = G3(y, z) +
            // G2(X, A_yz c) = 2 [L Y_a + (L K_y) Y_b + (L K_z) Y_c + (L X) Y_0
            // + (h K_y) D_z + (h K_z) D_y + (h X) D_0 + h D_a], and G2(y) =
            // 2 [L Y_c + (L K_y) Y_0 + (h K_y) D_0 + h D_y].
            gpu.stream().zero(m_n)?;
            gpu.stream().zero(m_y)?;
            fock_add(gpu, &s, &lo, &*ya, m_n)?;
            fock_add(gpu, &s, &*lky, &*y_b, m_n)?;
            fock_add(gpu, &s, &*l_k_z, &*yc, m_n)?;
            fock_add(gpu, &s, &*lx, &*y0, m_n)?;
            fock_add(gpu, &s, &lo, &*yc, m_y)?;
            fock_add(gpu, &s, &*lky, &*y0, m_y)?;
            h_add(gpu, &s, &*hky, &*d_z, m_n)?;
            h_add(gpu, &s, &*h_k_z, &*d_y, m_n)?;
            h_add(gpu, &s, &*hx, &*d0, m_n)?;
            h_add(gpu, &s, h_at, &*d_a, m_n)?;
            h_add(gpu, &s, &*hky, &*d0, m_y)?;
            h_add(gpu, &s, h_at, &*d_y, m_y)?;

            // The CI covectors: G2(y) = 2 w (H′[K_y] c + H A_y c) and N_y =
            // 2 w ((H″[K_y, K_z] + H′[X]) c + H′[K_y] A_z c + H′[K_z] A_y c +
            // H A_yz c). H″'s one-electron part is `K_yᵀ h K_z + K_zᵀ h K_y +
            // h X`, symmetrized: t2 = K_yᵀ (h K_z) + h X.
            gpu.gemm(
                OP_T, OP_N, mi, mi, mi, 1.0, &*ky, mi, &*h_k_z, mi, 0.0, t1, mi,
            )?;
            gpu.geam(OP_N, OP_N, mi, mi, 1.0, &*t1, mi, 1.0, &*hx, mi, t2, mi)?;
            io = turn_read!(gpu.stream().download(io, &*hky)?)?;
            symmetric_block(&io[..m * m], m, o, h_oo);
            io = set_hamiltonian(
                gpu,
                &s,
                h_oo,
                &[(&*pky, &*p0), (&*p0, &*pky)],
                ints,
                h_ham,
                io,
                sigma_work,
            )?;
            sigma_work.apply(gpu, alpha, beta, full, &*roots, w1, work)?; // H′[K_y] c
            sigma_work.apply(gpu, alpha, beta, full, &*rot_z, w2, work)?; // H′[K_y] A_z c
            sigma0.apply(gpu, alpha, beta, full, &*rot_y, v_dy, work)?; // H A_y c
            add(gpu, 1.0, &*w1, &*one, v_dy)?;
            gpu.dgmm(RIGHT, li, ri, &*v_dy, li, &*two_w, c_y, li)?;
            sigma_z.apply(gpu, alpha, beta, full, &*rot_y, v_dy, work)?; // H′[K_z] A_y c
            add(gpu, 1.0, &*w2, &*one, v_dy)?;
            sigma0.apply(gpu, alpha, beta, full, &*rot_yz, w1, work)?; // H A_yz c
            add(gpu, 1.0, &*w1, &*one, v_dy)?;
            io = turn_read!(gpu.stream().download(io, &*t2)?)?;
            symmetric_block(&io[..m * m], m, o, h_oo);
            io = set_hamiltonian(
                gpu,
                &s,
                h_oo,
                &[
                    (&*ps, &*p0),
                    (&*p0, &*ps),
                    (&*pky, &*p_k_z),
                    (&*p_k_z, &*pky),
                ],
                ints,
                h_ham,
                io,
                sigma_work,
            )?;
            sigma_work.apply(gpu, alpha, beta, full, &*roots, w1, work)?;
            add(gpu, 1.0, &*w1, &*one, v_dy)?;
            gpu.dgmm(RIGHT, li, ri, &*v_dy, li, &*two_w, c_n, li)?;

            // The orbital pullback: N_y along a, G2(z) along (a, y), G2(y)
            // along (a, z) and G1 along (a, y, z), each a matrix whose
            // antisymmetric part pairs with K_a.
            mm(-0.5, m_z, ky, 1.0, m_n)?;
            mm(-0.5, ky, m_z, 1.0, m_n)?;
            mm(-0.5, m_y, k_z, 1.0, m_n)?;
            mm(-0.5, k_z, m_y, 1.0, m_n)?;
            mm(1.0, m1, k_z, 0.0, t1)?; // M_1 K_z
            mm(1.0, m1, ky, 0.0, t2)?; // M_1 K_y
            mm(1.0, ky, m1, 0.0, t3)?; // K_y M_1
            mm(1.0, k_z, m1, 0.0, t4)?; // K_z M_1
            let sixth = 1.0 / 6.0;
            mm(sixth, t1, ky, 1.0, m_n)?;
            mm(sixth, ky, t1, 1.0, m_n)?;
            mm(sixth, t2, k_z, 1.0, m_n)?;
            mm(sixth, k_z, t2, 1.0, m_n)?;
            mm(sixth, k_z, t3, 1.0, m_n)?;
            mm(sixth, ky, t4, 1.0, m_n)?;
            symmetrize(gpu, m, (1.0, Parity::Antisymmetric), &*m_n, t1)?;
            let mut out = match y.as_deref_mut() {
                Some(y) => part_mut(y, col * size, size),
                None => part_mut(&mut *minus, 0, size),
            };
            self.pairs.pack(gpu, &*t1, &mut out)?;

            // The CI pullback, the pairs (M, V) of M · A_a V: with c,
            // N_y − ½ A_y c_z − ½ A_z c_y + ⅙ (A_z A_y + A_y A_z) c_1; with
            // A_y c, ½ c_z − ⅙ A_z c_1; with A_z c, ½ c_y − ⅙ A_y c_1; with
            // A_yz c, ⅓ c_1.
            let y_rot = (&*dyp, &*theta_y);
            let z_rot = (&*d_zp, &*theta_z);
            rotate(gpu, &s, &*roots, y_rot, &*c_z, (&mut *ctv, &mut *dtv), w1)?;
            add(gpu, -0.5, &*w1, &*one, c_n)?;
            rotate(gpu, &s, &*roots, z_rot, &*c_y, (&mut *ctv, &mut *dtv), w1)?;
            add(gpu, -0.5, &*w1, &*one, c_n)?;
            rotate(gpu, &s, &*roots, z_rot, &*c1, (&mut *ctv, &mut *dtv), w1)?; // A_z c_1
            rotate(gpu, &s, &*roots, y_rot, &*c1, (&mut *ctv, &mut *dtv), w2)?; // A_y c_1
            rotate(gpu, &s, &*roots, y_rot, &*w1, (&mut *ctv, &mut *dtv), v_dy)?; // A_y A_z c_1
            add(gpu, sixth, &*v_dy, &*one, c_n)?;
            rotate(gpu, &s, &*roots, z_rot, &*w2, (&mut *ctv, &mut *dtv), v_dz)?; // A_z A_y c_1
            add(gpu, sixth, &*v_dz, &*one, c_n)?;
            gpu.geam(
                OP_N, OP_N, li, ri, 0.5, &*c_z, li, -sixth, &*w1, li, v_dy, li,
            )?;
            gpu.geam(
                OP_N, OP_N, li, ri, 0.5, &*c_y, li, -sixth, &*w2, li, v_dz, li,
            )?;
            gpu.geam(
                OP_N,
                OP_N,
                li,
                ri,
                1.0 / 3.0,
                &*c1,
                li,
                0.0,
                &*c1,
                li,
                w1,
                li,
            )?;
            pull_ci(
                gpu,
                &s,
                &*roots,
                &[
                    (&*c_n, &*roots),
                    (&*v_dy, &*rot_y),
                    (&*v_dz, &*rot_z),
                    (&*w1, &*rot_yz),
                ],
                (&mut *ctm, &mut *ctv),
                (&mut *g_d, &mut *x_theta),
            )?;
            io = ci_covector(
                gpu,
                &s,
                (slots, weights),
                (&*g_d, &*x_theta),
                (count, rotations),
                io,
                &mut out,
            )?;
        }
        *h_io = Some(io);
        Ok(())
    }
}
