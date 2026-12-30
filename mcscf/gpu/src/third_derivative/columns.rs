//! Applies the operator to a block of columns, one column at a time.

use fb_ci::sigma::Layout as CiLayout;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{GpuResources, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_recipes::{Parity, symmetrize};

use super::terms::{
    Fold, Generator, Occupied, Overlaps, Pulled, RdmScratch, Squares, Unpacked, add, ci_covector,
    densities, fock_add, h_add, mm, pair_transform, pull_ci, right_transform, rotate,
    set_hamiltonian, symmetric_block, unpack,
};
use super::{Device, Extents, GPU0, Tenants, ThirdDerivative};
use crate::{OP_N, OP_T, RIGHT, as_i64, home};

/// Column `col`'s place, `size` long: in `y`, or with none the one column
/// in `minus`.
fn landing<'o>(
    y: Option<&'o mut PartMut<'_, f64>>,
    minus: &'o mut DeviceScratch<'_, f64>,
    col: usize,
    size: usize,
) -> PartMut<'o, f64> {
    match y {
        Some(y) => part_mut(y, col * size, size),
        None => part_mut(minus, 0, size),
    }
}

impl ThirdDerivative<'_, '_> {
    /// [`Self::apply`] at L and h, the point's or, `shifted`, `wx` and
    /// `hw`, into `y`'s columns or, with none, the one column into `minus`.
    pub(super) fn columns(
        &mut self,
        held: &mut Held<'_>,
        k: usize,
        v: &Part<'_, f64>,
        mut y: Option<&mut PartMut<'_, f64>>,
        shifted: bool,
    ) -> Status {
        let size = self.size();
        let gpu: &GpuResources = held.gpu(GPU0);
        let mut io = home(&mut self.t.h_io, "operator's");
        let n = self.t.shape.extents()?;

        for col in 0..k {
            let vc = part(v, col * size, size);
            io = self.column_parameters(gpu, n, shifted, &vc, io)?;
            self.column_transforms(gpu, n, shifted)?;
            io = self.column_densities(gpu, io)?;
            self.column_pair_products(gpu, n)?;
            self.orbital_covectors(gpu, shifted)?;
            io = self.ci_covectors(gpu, n, io)?;
            self.orbital_pullback(gpu, n, y.as_deref_mut(), col)?;
            io = self.ci_pullback(gpu, n, y.as_deref_mut(), col, io)?;
        }
        self.t.h_io = Some(io);
        Ok(())
    }

    /// y's parameters off `vc`, and the second-order rotation along y and
    /// z, ½ (A_y A_z + A_z A_y) c; X = ½ (K_y K_z + K_z K_y), h K_y and h X.
    fn column_parameters<'h>(
        &mut self,
        gpu: &GpuResources,
        n: Extents,
        shifted: bool,
        vc: &Part<'_, f64>,
        mut io: PinnedScratch<'h, f64>,
    ) -> Result<PinnedScratch<'h, f64>> {
        let column = self.column();
        let s = column.shape;
        let (mi, li, ri) = (n.m, n.l, n.r);
        let Device {
            roots,
            h_mo,
            k_z,
            d_zp,
            theta_z,
            rot_z,
            ky,
            xm,
            hky,
            hx,
            dyp,
            rot_y,
            rot_yz,
            w1,
            w2,
            ov,
            ctv,
            dtv,
            theta_y,
            hw,
            ..
        } = &mut self.t.device;
        let h_at = if shifted { &*hw } else { &*h_mo };
        let into = Unpacked {
            kappa: &mut *ky,
            d: &mut *dyp,
            theta: &mut *theta_y,
            rotated: &mut *rot_y,
        };
        let scratch = Overlaps {
            ov,
            ctv: &mut *ctv,
            dtv: &mut *dtv,
        };
        io = unpack(gpu, &column, &*roots, vc, into, scratch, io)?;
        mm(gpu, mi, 0.5, ky, k_z, 0.0, xm)?;
        mm(gpu, mi, 0.5, k_z, ky, 1.0, xm)?;
        let mut squares = Squares { ctv, dtv };
        let y_rot = Generator {
            d: &*dyp,
            theta: &*theta_y,
        };
        let z_rot = Generator {
            d: &*d_zp,
            theta: &*theta_z,
        };
        rotate(gpu, &s, &*roots, y_rot, &*rot_z, &mut squares, w1)?;
        rotate(gpu, &s, &*roots, z_rot, &*rot_y, &mut squares, w2)?;
        gpu.geam(OP_N, OP_N, li, ri, 0.5, &*w1, li, 0.5, &*w2, li, rot_yz, li)?;
        mm(gpu, mi, 1.0, h_at, ky, 0.0, hky)?;
        mm(gpu, mi, 1.0, h_at, xm, 0.0, hx)?;
        Ok(io)
    }

    /// The integrals: L K_y, L X, P(K_y), and P(X) + P(K_y, K_z),
    /// `P(K_y, K_z) = K_yᵀ (L K_z) + K_zᵀ (L K_y)`.
    fn column_transforms(&mut self, gpu: &GpuResources, n: Extents, shifted: bool) -> Status {
        let s = self.t.shape;
        let (m, q, o) = (s.m, s.q, s.o());
        let (mi, oi, qi) = (n.m, n.o, n.q);
        let Device {
            l: l_mo,
            k_z,
            l_k_z,
            ky,
            xm,
            lky,
            lx,
            pky,
            ps,
            wx,
            ..
        } = &mut self.t.device;
        let l_at = if shifted { &*wx } else { &*l_mo };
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
        Ok(())
    }

    /// The densities: of A_y c, and of (A_y c, A_z c) with
    /// (c, ½ (A_y A_z + A_z A_y) c).
    fn column_densities<'h>(
        &mut self,
        gpu: &GpuResources,
        mut io: PinnedScratch<'h, f64>,
    ) -> Result<PinnedScratch<'h, f64>> {
        let average = self.average();
        let Tenants {
            device,
            h_acc,
            h_raw,
            ..
        } = &mut *self.t;
        let Device {
            roots,
            rot_z,
            gamma_y,
            gamma_a,
            d_y,
            d_a,
            rot_y,
            rot_yz,
            ov,
            g1,
            g2,
            work,
            ..
        } = device;
        let mut scratch = RdmScratch {
            g1,
            g2,
            work,
            dots: ov,
            acc: h_acc,
            raw: h_raw,
        };
        let along_y = Occupied {
            d: d_y,
            gamma: gamma_y,
        };
        let vectors = [(&*roots, &*rot_y)];
        io = densities(gpu, &average, &vectors, 1.0, &mut scratch, io, along_y)?;
        let along_both = Occupied {
            d: d_a,
            gamma: gamma_a,
        };
        let vectors = [(&*rot_y, &*rot_z), (&*roots, &*rot_yz)];
        densities(gpu, &average, &vectors, 1.0, &mut scratch, io, along_both)
    }

    /// `Y_c = P(K_y) Γ_0 + P_0 Γ_y` and `Y_a = [P(X) + P(K_y, K_z)] Γ_0 +
    /// P(K_y) Γ_z + P(K_z) Γ_y + P_0 Γ_a`.
    fn column_pair_products(&mut self, gpu: &GpuResources, n: Extents) -> Status {
        let (qi, ooi) = (n.q, n.oo);
        let Device {
            p0,
            gamma0,
            gamma_z,
            p_k_z,
            pky,
            ps,
            yc,
            ya,
            gamma_y,
            gamma_a,
            ..
        } = &mut self.t.device;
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
        Ok(())
    }

    /// The orbital covectors, occupied columns: `N_y = G3(y, z) +
    /// G2(X, A_yz c) = 2 [L Y_a + (L K_y) Y_b + (L K_z) Y_c + (L X) Y_0 +
    /// (h K_y) D_z + (h K_z) D_y + (h X) D_0 + h D_a]`, and `G2(y) =
    /// 2 [L Y_c + (L K_y) Y_0 + (h K_y) D_0 + h D_y]`.
    fn orbital_covectors(&mut self, gpu: &GpuResources, shifted: bool) -> Status {
        let s = self.t.shape;
        let (m, q, o) = (s.m, s.q, s.o());
        let Device {
            h_mo,
            l: l_mo,
            d0,
            d_z,
            h_k_z,
            l_k_z,
            y0,
            y_b,
            hky,
            hx,
            m_n,
            m_y,
            lky,
            lx,
            yc,
            ya,
            d_y,
            d_a,
            wx,
            hw,
            ..
        } = &mut self.t.device;
        let (l_at, h_at) = if shifted {
            (&*wx, &*hw)
        } else {
            (&*l_mo, &*h_mo)
        };
        let lo = part(l_at, 0, q * m * o);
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
        h_add(gpu, &s, h_at, &*d_y, m_y)
    }

    /// The CI covectors: G2(y) = 2 w (H′[K_y] c + H A_y c) and N_y =
    /// 2 w ((H″[K_y, K_z] + H′[X]) c + H′[K_y] A_z c + H′[K_z] A_y c +
    /// H A_yz c). H″'s one-electron part is `K_yᵀ h K_z + K_zᵀ h K_y +
    /// h X`, symmetrized: t2 = K_yᵀ (h K_z) + h X.
    fn ci_covectors<'h>(
        &mut self,
        gpu: &GpuResources,
        n: Extents,
        mut io: PinnedScratch<'h, f64>,
    ) -> Result<PinnedScratch<'h, f64>> {
        let s = self.t.shape;
        let (m, o) = (s.m, s.o());
        let (mi, li, ri) = (n.m, n.l, n.r);
        let (alpha, beta) = self.sets;
        let full = CiLayout::Full;
        let Tenants {
            sigmas: [sigma0, sigma_z, sigma_work],
            device,
            h_oo,
            h_ham,
            ..
        } = &mut *self.t;
        let Device {
            one,
            two_w,
            roots,
            p0,
            rot_z,
            h_k_z,
            p_k_z,
            ky,
            hky,
            hx,
            t1,
            t2,
            pky,
            ps,
            ints,
            rot_y,
            rot_yz,
            c_y,
            c_n,
            w1,
            w2,
            v_dy,
            work,
            ..
        } = device;
        let mut fold = Fold { ints, ham: h_ham };
        gpu.gemm(
            OP_T, OP_N, mi, mi, mi, 1.0, &*ky, mi, &*h_k_z, mi, 0.0, t1, mi,
        )?;
        gpu.geam(OP_N, OP_N, mi, mi, 1.0, &*t1, mi, 1.0, &*hx, mi, t2, mi)?;
        io = turn_read!(gpu.stream().download(io, &*hky)?)?;
        symmetric_block(&io[..m * m], m, o, h_oo);
        let products = [(&*pky, &*p0), (&*p0, &*pky)];
        io = set_hamiltonian(gpu, &s, h_oo, &products, &mut fold, io, sigma_work)?;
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
        let products = [
            (&*ps, &*p0),
            (&*p0, &*ps),
            (&*pky, &*p_k_z),
            (&*p_k_z, &*pky),
        ];
        io = set_hamiltonian(gpu, &s, h_oo, &products, &mut fold, io, sigma_work)?;
        sigma_work.apply(gpu, alpha, beta, full, &*roots, w1, work)?;
        add(gpu, 1.0, &*w1, &*one, v_dy)?;
        gpu.dgmm(RIGHT, li, ri, &*v_dy, li, &*two_w, c_n, li)?;
        Ok(io)
    }

    /// The orbital pullback into column `col`'s pairs: N_y along a, G2(z)
    /// along (a, y), G2(y) along (a, z) and G1 along (a, y, z), each a
    /// matrix whose antisymmetric part pairs with K_a.
    fn orbital_pullback(
        &mut self,
        gpu: &GpuResources,
        n: Extents,
        y: Option<&mut PartMut<'_, f64>>,
        col: usize,
    ) -> Status {
        let (m, mi, size) = (self.t.shape.m, n.m, self.size());
        let Device {
            k_z,
            m1,
            m_z,
            ky,
            m_n,
            m_y,
            t1,
            t2,
            t3,
            t4,
            minus,
            ..
        } = &mut self.t.device;
        mm(gpu, mi, -0.5, m_z, ky, 1.0, m_n)?;
        mm(gpu, mi, -0.5, ky, m_z, 1.0, m_n)?;
        mm(gpu, mi, -0.5, m_y, k_z, 1.0, m_n)?;
        mm(gpu, mi, -0.5, k_z, m_y, 1.0, m_n)?;
        mm(gpu, mi, 1.0, m1, k_z, 0.0, t1)?; // M_1 K_z
        mm(gpu, mi, 1.0, m1, ky, 0.0, t2)?; // M_1 K_y
        mm(gpu, mi, 1.0, ky, m1, 0.0, t3)?; // K_y M_1
        mm(gpu, mi, 1.0, k_z, m1, 0.0, t4)?; // K_z M_1
        let sixth = 1.0 / 6.0;
        mm(gpu, mi, sixth, t1, ky, 1.0, m_n)?;
        mm(gpu, mi, sixth, ky, t1, 1.0, m_n)?;
        mm(gpu, mi, sixth, t2, k_z, 1.0, m_n)?;
        mm(gpu, mi, sixth, k_z, t2, 1.0, m_n)?;
        mm(gpu, mi, sixth, k_z, t3, 1.0, m_n)?;
        mm(gpu, mi, sixth, ky, t4, 1.0, m_n)?;
        symmetrize(gpu, m, (1.0, Parity::Antisymmetric), &*m_n, t1)?;
        let mut out = landing(y, minus, col, size);
        self.pairs.pack(gpu, &*t1, &mut out)
    }

    /// The CI pullback into column `col` past its pairs, the pairs (M, V)
    /// of M · A_a V: with c, N_y − ½ A_y c_z − ½ A_z c_y +
    /// ⅙ (A_z A_y + A_y A_z) c_1; with A_y c, ½ c_z − ⅙ A_z c_1; with
    /// A_z c, ½ c_y − ⅙ A_y c_1; with A_yz c, ⅓ c_1.
    fn ci_pullback<'h>(
        &mut self,
        gpu: &GpuResources,
        n: Extents,
        y: Option<&mut PartMut<'_, f64>>,
        col: usize,
        io: PinnedScratch<'h, f64>,
    ) -> Result<PinnedScratch<'h, f64>> {
        let column = self.column();
        let (s, size) = (column.shape, self.size());
        let (li, ri) = (n.l, n.r);
        let Device {
            one,
            roots,
            d_zp,
            theta_z,
            rot_z,
            c1,
            c_z,
            dyp,
            rot_y,
            rot_yz,
            c_y,
            c_n,
            w1,
            w2,
            v_dy,
            v_dz,
            g_d,
            ctv,
            dtv,
            ctm,
            theta_y,
            x_theta,
            minus,
            ..
        } = &mut self.t.device;
        let mut out = landing(y, minus, col, size);
        let sixth = 1.0 / 6.0;
        let y_rot = Generator {
            d: &*dyp,
            theta: &*theta_y,
        };
        let z_rot = Generator {
            d: &*d_zp,
            theta: &*theta_z,
        };
        let mut squares = Squares { ctv, dtv };
        rotate(gpu, &s, &*roots, y_rot, &*c_z, &mut squares, w1)?;
        add(gpu, -0.5, &*w1, &*one, c_n)?;
        rotate(gpu, &s, &*roots, z_rot, &*c_y, &mut squares, w1)?;
        add(gpu, -0.5, &*w1, &*one, c_n)?;
        rotate(gpu, &s, &*roots, z_rot, &*c1, &mut squares, w1)?; // A_z c_1
        rotate(gpu, &s, &*roots, y_rot, &*c1, &mut squares, w2)?; // A_y c_1
        rotate(gpu, &s, &*roots, y_rot, &*w1, &mut squares, v_dy)?; // A_y A_z c_1
        add(gpu, sixth, &*v_dy, &*one, c_n)?;
        rotate(gpu, &s, &*roots, z_rot, &*w2, &mut squares, v_dz)?; // A_z A_y c_1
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
        let pulls = [
            (&*c_n, &*roots),
            (&*v_dy, &*rot_y),
            (&*v_dz, &*rot_z),
            (&*w1, &*rot_yz),
        ];
        let into = Pulled {
            g_d: &mut *g_d,
            x_theta: &mut *x_theta,
        };
        pull_ci(gpu, &s, &*roots, &pulls, ctm, squares.ctv, into)?;
        ci_covector(gpu, &column, &*g_d, &*x_theta, io, &mut out)
    }
}
