//! Builds what the columns share that moves with the integrals: the pair tensors, the Fock
//! matrices and the sigmas at the point and along z.

use fb_ci::sigma::Layout as CiLayout;
use fb_core::error_handling::Status;
use fb_core_gpu::device::{GpuResources, part};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;

use super::terms::{
    add, fock_add, h_add, occupied_block, pair_transform, right_transform, set_hamiltonian,
    symmetric_block,
};
use super::{GPU0, Tenants, ThirdDerivative};
use crate::{OP_N, RIGHT, as_i32, home};

impl ThirdDerivative<'_, '_> {
    /// Everything the columns share that moves with the integrals, at L
    /// and h, the point's or, `shifted`, `wx` and `hw`: P_0, H, h K_z,
    /// L K_z, P(K_z), Y_0, Y_b, M_1, M_z, H′[K_z], c_1 and c_z.
    pub(super) fn integrals(&mut self, held: &mut Held<'_>, shifted: bool) -> Status {
        let s = self.t.shape;
        let (m, q, o, l, r) = (s.m, s.q, s.o(), s.l, s.r);
        let (alpha, beta) = self.sets;
        let gpu: &GpuResources = held.gpu(GPU0);
        let Tenants {
            sigmas: [sigma0, sigma_z, _],
            device,
            h_io,
            h_oo,
            h_ham,
            ..
        } = &mut *self.t;
        tenants!(
            device,
            [
                one, two_w, roots_t, _half, h_mo, l_mo, p0, gamma0, gamma_z, d0, d_z, k_z, h_k_z,
                _d_zp, _theta_z, rot_z, l_k_z, p_k_z, y0, y_b, m1, m_z, c1, c_z, _ky, _xm, _hky,
                _hx, _m_n, _m_y, _t1, _t2, _t3, _t4, _lky, _lx, _pky, _ps, _yc, _ya, _gamma_y,
                _gamma_a, ints, _d_y, _d_a, _dyp, _rot_y, _rot_yz, _c_y, _c_n, w1, _w2, _v_dy,
                _v_dz, _g_d, _ov, _ctv, _dtv, _ctm, _theta_y, _x_theta, _g1, _g2, work, wx, hw,
                _minus,
            ]
        );
        let (l_at, h_at) = if shifted {
            (&*wx, &*hw)
        } else {
            (&*l_mo, &*h_mo)
        };
        let mut io = home(h_io, "operator's");
        // The extents the BLAS takes, each within `new`'s contracts' i32.
        let (mi, oi, qi, li, ri) = (as_i32(m)?, as_i32(o)?, as_i32(q)?, as_i32(l)?, as_i32(r)?);

        // 1. P_0, L's occupied pairs, `(Q, i, j)` at `Q + n_aux (i + n_occ j)`.
        gpu.stream()
            .copy_2d(p0, as_i32(q * o)?, l_at, as_i32(q * m)?, as_i32(q * o)?, oi)?;

        // 2. H, for the base sigma.
        io = turn_read!(gpu.stream().download(io, h_at)?)?;
        occupied_block(&io[..m * m], m, o, h_oo);
        io = set_hamiltonian(gpu, &s, h_oo, &[(&*p0, &*p0)], ints, h_ham, io, sigma0)?;

        // 3. h K_z, L K_z and P(K_z).
        gpu.gemm(
            OP_N, OP_N, mi, mi, mi, 1.0, h_at, mi, &*k_z, mi, 0.0, h_k_z, mi,
        )?;
        right_transform(gpu, &s, l_at, &*k_z, l_k_z)?;
        pair_transform(gpu, &s, l_at, &*k_z, &*l_k_z, p_k_z)?;

        // 4. Y_0 = P_0 Γ_0 and Y_b = P(K_z) Γ_0 + P_0 Γ_z.
        let ooi = as_i32(o * o)?;
        gpu.gemm(
            OP_N, OP_N, qi, ooi, ooi, 1.0, &*p0, qi, &*gamma0, ooi, 0.0, y0, qi,
        )?;
        gpu.gemm(
            OP_N, OP_N, qi, ooi, ooi, 1.0, &*p_k_z, qi, &*gamma0, ooi, 0.0, y_b, qi,
        )?;
        gpu.gemm(
            OP_N, OP_N, qi, ooi, ooi, 1.0, &*p0, qi, &*gamma_z, ooi, 1.0, y_b, qi,
        )?;

        // 5. M_1 = 2 F at the averaged densities, M_z its derivative along
        //    z: 2 (L Y_b + (L K_z) Y_0 + (h K_z) D_0 + h D_z), the occupied
        //    columns.
        let lo = part(l_at, 0, q * m * o);
        gpu.stream().zero(m1)?;
        gpu.stream().zero(m_z)?;
        fock_add(gpu, &s, &lo, &*y0, m1)?;
        h_add(gpu, &s, h_at, &*d0, m1)?;
        fock_add(gpu, &s, &lo, &*y_b, m_z)?;
        fock_add(gpu, &s, &*l_k_z, &*y0, m_z)?;
        h_add(gpu, &s, &*h_k_z, &*d0, m_z)?;
        h_add(gpu, &s, h_at, &*d_z, m_z)?;

        // 6. H′[K_z] for its own sigma: h K_z + (h K_z)ᵀ and
        //    P(K_z) P_0ᵀ + P_0 P(K_z)ᵀ.
        io = turn_read!(gpu.stream().download(io, &*h_k_z)?)?;
        symmetric_block(&io[..m * m], m, o, h_oo);
        io = set_hamiltonian(
            gpu,
            &s,
            h_oo,
            &[(&*p_k_z, &*p0), (&*p0, &*p_k_z)],
            ints,
            h_ham,
            io,
            sigma_z,
        )?;

        // 7. c_1 = 2 w H c and c_z = 2 w (H′[K_z] c + H A_z c).
        let full = CiLayout::Full;
        sigma0.apply(gpu, alpha, beta, full, &*roots_t, w1, work)?;
        gpu.dgmm(RIGHT, li, ri, &*w1, li, &*two_w, c1, li)?;
        sigma_z.apply(gpu, alpha, beta, full, &*roots_t, w1, work)?;
        sigma0.apply(gpu, alpha, beta, full, &*rot_z, c_z, work)?;
        add(gpu, 1.0, &*w1, &*one, c_z)?;
        gpu.dgmm(RIGHT, li, ri, &*c_z, li, &*two_w, w1, li)?;
        gpu.stream().copy_device(c_z, &*w1)?;
        *h_io = Some(io);
        Ok(())
    }
}
