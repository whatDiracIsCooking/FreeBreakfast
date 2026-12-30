//! Applies the operator's derivatives along the integrals' first derivatives.
//!
//! **The integrals' derivative.** [`ThirdDerivative::apply_integrals`]
//! is I^x z, the L_xλ term `Σ_r w_r ∂_x (∇²E_r) z`
//! (`docs/casscf_hessian.md`, "The state-averaged Hessian"): E is linear in
//! the integrals (h, (pq|rs)), so E″(·, z) at the integrals I^x is its
//! derivative along them, G1 and G2 above with h → h̃ and, in each
//! two-electron term's one factor of L at a time, L → W̃: the first
//! derivatives of the MO integrals at fixed parameters, the connection's
//! one-index transform by τ^x = −½ S^x on every index included,
//!
//! ```text
//! h̃ = Cᵀ h^x C + τ h + h τ        W̃_Q = B^x_Q + L_Q τ + τ L_Q
//! (pq|rs)~ = Σ_Q W̃_Q,pq L_Q,rs + L_Q,pq W̃_Q,rs
//! ```
//!
//! B^x any gauge of the fitted derivative whose symmetric product is
//! (pq|rs)^x ([`crate::derivative::Tenants::integrals`]' half gauge). A
//! coordinate is a copy and two gemms for W̃, two pair transforms of it, three `Y`
//! gemms, the Fock gemms, two sigma integral builds and three sigmas of
//! the roots, and the pullbacks' pairs (c, A_z c): no density, the
//! parameters being z's alone.
//!
//! **The integrals' third derivative.**
//! [`ThirdDerivative::apply_integrals_along`] is `T^x(·, v, z)`, the
//! derivative along the same integrals of `T(·, v, z)`, the k = 1 term
//! `λ^x·𝒯^z(z, ·, ·) λ^y` (`docs/casscf_cubic.md`, "A state average's
//! root"). T is linear in h and quadratic in L, so by exact polarization
//!
//! ```text
//! T^x = ½ (T[L + W̃, h + h̃] − T[L − W̃, h − h̃])
//! ```
//!
//! with no truncation: a coordinate is twice the operator's integral
//! terms and one column's at moved integrals, then the point's once a
//! call.

use contracts::debug_requires;
use fb_ci::sigma::Layout as CiLayout;
use fb_core::error_handling::{Result, Status};
use fb_core::le;
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_recipes::{Parity, axpby, symmetrize};

use super::terms::{
    Fold, Generator, Pulled, Squares, add, ci_covector, fock_add, h_add, mm, occupied_block,
    pair_transform, pull_ci, right_transform, rotate, set_hamiltonian, symmetric_block,
};
use super::{Device, Extents, GPU0, Tenants, ThirdDerivative};
use crate::{OP_N, RIGHT, as_i32, home};

/// The coordinates' fixed-orbital derivatives and connection, each in its
/// coordinate's order: `Cᵀ h^x C` and τ^x, `n_mo²` each, and the fitted
/// B^x, `n_aux n_mo²`.
#[derive(Clone, Copy)]
struct Moved<'a, 'p> {
    h: &'a Part<'p, f64>,
    tau: &'a Part<'p, f64>,
    w: &'a Part<'p, f64>,
}

impl ThirdDerivative<'_, '_> {
    /// `Y = d/dε E″(·, z)` at the integrals moved along each of `k`
    /// coordinates' derivatives, into `y`'s `k` columns of [`Self::size`],
    /// on gpu0's stream with its reads: I^x z, the covector of the
    /// averaged parameter Hessian at I^x along z (the module's "The
    /// integrals' derivative"). `(h, tau, w)` are the coordinates'
    /// fixed-orbital derivatives and connection as
    /// [`crate::derivative::Tenants::integrals`] writes them: `Cᵀ h^x C`
    /// and τ^x, `n_mo²` each, and the fitted B^x over (C, C), `n_aux n_mo²`,
    /// each in its coordinate's order. The covectors' CI rows are off
    /// every root.
    ///
    /// # Errors
    /// An enqueue's, a launch's or a read's failure.
    ///
    /// # Panics
    /// If an earlier call failed partway, which took the host end of the
    /// tenants with it.
    #[debug_requires(
        le!(k * self.t.shape.m * self.t.shape.m, h.len())
            && le!(k * self.t.shape.m * self.t.shape.m, tau.len())
            && le!(k * self.t.shape.q * self.t.shape.m * self.t.shape.m, w.len())
            && le!(k * self.size(), y.len()),
        "h, τ, W and y hold k coordinates"
    )]
    pub fn apply_integrals(
        &mut self,
        held: &mut Held<'_>,
        k: usize,
        (h, tau, w): (&Part<'_, f64>, &Part<'_, f64>, &Part<'_, f64>),
        y: &mut PartMut<'_, f64>,
    ) -> Status {
        let (m, q) = (self.t.shape.m, self.t.shape.q);
        let gpu: &GpuResources = held.gpu(GPU0);
        let mut io = home(&mut self.t.h_io, "operator's");
        let n = self.t.shape.extents()?;
        let qmi = as_i32(q * m)?;
        let moved = Moved { h, tau, w };

        for col in 0..k {
            self.connection(gpu, n, qmi, &moved, col)?;
            self.moved_pairs(gpu, n, qmi)?;
            self.moved_orbital_covectors(gpu, n)?;
            io = self.moved_ci_covectors(gpu, n, io)?;
            self.moved_orbital_pullback(gpu, n, y, col)?;
            io = self.moved_ci_pullback(gpu, n, y, col, io)?;
        }
        self.t.h_io = Some(io);
        Ok(())
    }

    /// The connection on every index of coordinate `col`'s derivatives:
    /// h̃ = h^x + τ h + h τ and W̃_Q = B^x_Q + L_Q τ + τ L_Q, τ symmetric.
    fn connection(
        &mut self,
        gpu: &GpuResources,
        n: Extents,
        qmi: i32,
        moved: &Moved<'_, '_>,
        col: usize,
    ) -> Status {
        let (m, q) = (self.t.shape.m, self.t.shape.q);
        let (m2, qm2) = (m * m, q * m * m);
        let (mi, qi) = (n.m, n.q);
        let Moved { h, tau, w } = *moved;
        let Device {
            h_mo,
            l: l_mo,
            hx,
            wx,
            ..
        } = &mut self.t.device;
        let tau_x = part(tau, col * m2, m2);
        gpu.stream().copy_device(hx, &part(h, col * m2, m2))?;
        gpu.gemm(
            OP_N, OP_N, mi, mi, mi, 1.0, &tau_x, mi, &*h_mo, mi, 1.0, hx, mi,
        )?;
        gpu.gemm(
            OP_N, OP_N, mi, mi, mi, 1.0, &*h_mo, mi, &tau_x, mi, 1.0, hx, mi,
        )?;
        gpu.stream().copy_device(wx, &part(w, col * qm2, qm2))?;
        gpu.gemm(
            OP_N, OP_N, qmi, mi, mi, 1.0, &*l_mo, qmi, &tau_x, mi, 1.0, wx, qmi,
        )?;
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            qi,
            mi,
            mi,
            1.0,
            &*l_mo,
            qi,
            i64::from(qmi),
            &tau_x,
            mi,
            0,
            1.0,
            wx,
            qi,
            i64::from(qmi),
            mi,
        )
    }

    /// W̃'s occupied pairs W_oo, W̃ K_z and P_W(K_z) = K_zᵀ W̃ + W̃ K_z
    /// over the occupied pair; Y_W = W_oo Γ_0 and
    /// Y_Wb = P_W(K_z) Γ_0 + W_oo Γ_z.
    fn moved_pairs(&mut self, gpu: &GpuResources, n: Extents, qmi: i32) -> Status {
        let s = self.t.shape;
        let (q, o) = (s.q, s.o());
        let (oi, qi, ooi) = (n.o, n.q, n.oo);
        let Device {
            gamma0,
            gamma_z,
            k_z,
            lky,
            pky,
            ps,
            yc,
            ya,
            wx,
            ..
        } = &mut self.t.device;
        gpu.stream()
            .copy_2d(pky, as_i32(q * o)?, &*wx, qmi, as_i32(q * o)?, oi)?;
        right_transform(gpu, &s, &*wx, &*k_z, lky)?;
        pair_transform(gpu, &s, &*wx, &*k_z, &*lky, ps)?;
        gpu.gemm(
            OP_N, OP_N, qi, ooi, ooi, 1.0, &*pky, qi, &*gamma0, ooi, 0.0, yc, qi,
        )?;
        gpu.gemm(
            OP_N, OP_N, qi, ooi, ooi, 1.0, &*ps, qi, &*gamma0, ooi, 0.0, ya, qi,
        )?;
        gpu.gemm(
            OP_N, OP_N, qi, ooi, ooi, 1.0, &*pky, qi, &*gamma_z, ooi, 1.0, ya, qi,
        )
    }

    /// The orbital covectors, `new`'s M_1 and M_z differentiated along the
    /// integrals (occupied columns): `G1^x = 2 [W̃ Y_0 + L Y_W + h̃ D_0]` and
    /// `G2^x = 2 [W̃ Y_b + L Y_Wb + (W̃ K_z) Y_0 + (L K_z) Y_W + (h̃ K_z) D_0 +
    /// h̃ D_z]`.
    fn moved_orbital_covectors(&mut self, gpu: &GpuResources, n: Extents) -> Status {
        let s = self.t.shape;
        let (m, q, o) = (s.m, s.q, s.o());
        let Device {
            l: l_mo,
            d0,
            d_z,
            k_z,
            l_k_z,
            y0,
            y_b,
            hky,
            hx,
            m_n,
            m_y,
            lky,
            yc,
            ya,
            wx,
            ..
        } = &mut self.t.device;
        let lo = part(&*l_mo, 0, q * m * o);
        let wo = part(&*wx, 0, q * m * o);
        gpu.stream().zero(m_y)?;
        gpu.stream().zero(m_n)?;
        mm(gpu, n.m, 1.0, hx, k_z, 0.0, hky)?;
        fock_add(gpu, &s, &wo, &*y0, m_y)?;
        fock_add(gpu, &s, &lo, &*yc, m_y)?;
        h_add(gpu, &s, &*hx, &*d0, m_y)?;
        fock_add(gpu, &s, &wo, &*y_b, m_n)?;
        fock_add(gpu, &s, &lo, &*ya, m_n)?;
        fock_add(gpu, &s, &*lky, &*y0, m_n)?;
        fock_add(gpu, &s, &*l_k_z, &*yc, m_n)?;
        h_add(gpu, &s, &*hky, &*d0, m_n)?;
        h_add(gpu, &s, &*hx, &*d_z, m_n)
    }

    /// The CI covectors: c_1^x = 2 w H^x c and c_z^x = 2 w (H^x[K_z] c +
    /// H^x A_z c), H^x over (h̃, W̃ Lᵀ + L W̃ᵀ) and H^x[K_z] its one-index
    /// transform by K_z.
    fn moved_ci_covectors<'h>(
        &mut self,
        gpu: &GpuResources,
        n: Extents,
        mut io: PinnedScratch<'h, f64>,
    ) -> Result<PinnedScratch<'h, f64>> {
        let s = self.t.shape;
        let (m, o, m2) = (s.m, s.o(), s.m * s.m);
        let (li, ri) = (n.l, n.r);
        let (alpha, beta) = self.sets;
        let full = CiLayout::Full;
        let Tenants {
            sigmas: [_, _, sigma_work],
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
            p_k_z,
            hky,
            hx,
            pky,
            ps,
            ints,
            c_y,
            c_n,
            w1,
            w2,
            work,
            ..
        } = device;
        let mut fold = Fold { ints, ham: h_ham };
        io = turn_read!(gpu.stream().download(io, &*hx)?)?;
        occupied_block(&io[..m2], m, o, h_oo);
        let products = [(&*pky, &*p0), (&*p0, &*pky)];
        io = set_hamiltonian(gpu, &s, h_oo, &products, &mut fold, io, sigma_work)?;
        sigma_work.apply(gpu, alpha, beta, full, &*roots, w1, work)?; // H^x c
        sigma_work.apply(gpu, alpha, beta, full, &*rot_z, w2, work)?; // H^x A_z c
        gpu.dgmm(RIGHT, li, ri, &*w1, li, &*two_w, c_y, li)?;
        io = turn_read!(gpu.stream().download(io, &*hky)?)?;
        symmetric_block(&io[..m2], m, o, h_oo);
        let products = [
            (&*ps, &*p0),
            (&*p0, &*ps),
            (&*p_k_z, &*pky),
            (&*pky, &*p_k_z),
        ];
        io = set_hamiltonian(gpu, &s, h_oo, &products, &mut fold, io, sigma_work)?;
        sigma_work.apply(gpu, alpha, beta, full, &*roots, w1, work)?; // H^x[K_z] c
        add(gpu, 1.0, &*w2, &*one, w1)?;
        gpu.dgmm(RIGHT, li, ri, &*w1, li, &*two_w, c_n, li)?;
        Ok(io)
    }

    /// The orbital pullback into column `col`'s pairs: G2^x along a, and
    /// G1^x along (a, z) through ½ (K_a K_z + K_z K_a), antisymmetrized
    /// and packed.
    fn moved_orbital_pullback(
        &mut self,
        gpu: &GpuResources,
        n: Extents,
        y: &mut PartMut<'_, f64>,
        col: usize,
    ) -> Status {
        let (m, size) = (self.t.shape.m, self.size());
        let Device {
            k_z, m_n, m_y, t1, ..
        } = &mut self.t.device;
        mm(gpu, n.m, -0.5, m_y, k_z, 1.0, m_n)?;
        mm(gpu, n.m, -0.5, k_z, m_y, 1.0, m_n)?;
        symmetrize(gpu, m, (1.0, Parity::Antisymmetric), &*m_n, t1)?;
        let mut out = part_mut(y, col * size, size);
        self.pairs.pack(gpu, &*t1, &mut out)
    }

    /// The CI pullback into column `col` past its pairs, the pairs (M, V)
    /// of M · A_a V: with c, c_z^x − ½ A_z c_1^x; with A_z c, ½ c_1^x.
    fn moved_ci_pullback<'h>(
        &mut self,
        gpu: &GpuResources,
        n: Extents,
        y: &mut PartMut<'_, f64>,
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
            c_y,
            c_n,
            w1,
            w2,
            g_d,
            ctv,
            dtv,
            ctm,
            x_theta,
            ..
        } = &mut self.t.device;
        let mut out = part_mut(y, col * size, size);
        let z_rot = Generator {
            d: &*d_zp,
            theta: &*theta_z,
        };
        let mut squares = Squares { ctv, dtv };
        rotate(gpu, &s, &*roots, z_rot, &*c_y, &mut squares, w1)?;
        add(gpu, -0.5, &*w1, &*one, c_n)?;
        gpu.geam(OP_N, OP_N, li, ri, 0.5, &*c_y, li, 0.0, &*c_y, li, w2, li)?;
        let pulls = [(&*c_n, &*roots), (&*w2, &*rot_z)];
        let into = Pulled {
            g_d: &mut *g_d,
            x_theta: &mut *x_theta,
        };
        pull_ci(gpu, &s, &*roots, &pulls, ctm, squares.ctv, into)?;
        ci_covector(gpu, &column, &*g_d, &*x_theta, io, &mut out)
    }

    /// `Y = T^x(·, v, z)` for one column `v` of [`Self::size`], the third
    /// derivative at the integrals moved along each of `k` coordinates'
    /// derivatives, into `y`'s `k` columns, on gpu0's stream with its reads
    /// (the module's "The integrals' third derivative"). `(h, tau, w)` are
    /// [`Self::apply_integrals`]'. The column's d_r are taken off every
    /// root first; the covectors' CI rows are off every root.
    ///
    /// # Errors
    /// An enqueue's, a launch's or a read's failure, which leaves the
    /// operator at moved integrals.
    ///
    /// # Panics
    /// If an earlier call failed partway, which took the host end of the
    /// tenants with it.
    #[debug_requires(
        le!(k * self.t.shape.m * self.t.shape.m, h.len())
            && le!(k * self.t.shape.m * self.t.shape.m, tau.len())
            && le!(k * self.t.shape.q * self.t.shape.m * self.t.shape.m, w.len())
            && le!(self.size(), v.len())
            && le!(k * self.size(), y.len()),
        "h, τ, W and y hold k coordinates and v a column"
    )]
    pub fn apply_integrals_along(
        &mut self,
        held: &mut Held<'_>,
        k: usize,
        (h, tau, w): (&Part<'_, f64>, &Part<'_, f64>, &Part<'_, f64>),
        v: &Part<'_, f64>,
        y: &mut PartMut<'_, f64>,
    ) -> Status {
        let s = self.t.shape;
        let (m, q) = (s.m, s.q);
        let (m2, qm2) = (m * m, q * m * m);
        let size = self.size();
        // The extents the BLAS takes, each within `new`'s contracts' i32.
        let (mi, qi) = (as_i32(m)?, as_i32(q)?);
        let qmi = as_i32(q * m)?;
        for col in 0..k {
            for upper in [true, false] {
                {
                    let gpu: &GpuResources = held.gpu(GPU0);
                    let Device {
                        one,
                        h_mo,
                        l: l_mo,
                        wx,
                        hw,
                        ..
                    } = &mut self.t.device;
                    if upper {
                        // h + h̃ and L + W̃, the connection on every index
                        // as `apply_integrals` takes it.
                        let tau_x = part(tau, col * m2, m2);
                        gpu.stream().copy_device(hw, &part(h, col * m2, m2))?;
                        gpu.gemm(
                            OP_N, OP_N, mi, mi, mi, 1.0, &tau_x, mi, &*h_mo, mi, 1.0, hw, mi,
                        )?;
                        gpu.gemm(
                            OP_N, OP_N, mi, mi, mi, 1.0, &*h_mo, mi, &tau_x, mi, 1.0, hw, mi,
                        )?;
                        gpu.stream().copy_device(wx, &part(w, col * qm2, qm2))?;
                        gpu.gemm(
                            OP_N, OP_N, qmi, mi, mi, 1.0, &*l_mo, qmi, &tau_x, mi, 1.0, wx, qmi,
                        )?;
                        gpu.gemm_strided_batched(
                            OP_N,
                            OP_N,
                            qi,
                            mi,
                            mi,
                            1.0,
                            &*l_mo,
                            qi,
                            i64::from(qmi),
                            &tau_x,
                            mi,
                            0,
                            1.0,
                            wx,
                            qi,
                            i64::from(qmi),
                            mi,
                        )?;
                        add(gpu, 1.0, &*h_mo, &*one, hw)?;
                        add(gpu, 1.0, &*l_mo, &*one, wx)?;
                    } else {
                        // h − h̃ and L − W̃, each 2 x − (x + x̃).
                        for (x, moved) in [(&*h_mo, &mut *hw), (&*l_mo, &mut *wx)] {
                            axpby(gpu, 2.0, &part(x, 0, moved.len()), -1.0, moved)?;
                        }
                    }
                }
                self.integrals(held, true)?;
                if upper {
                    self.columns(held, 1, v, Some(&mut part_mut(y, col * size, size)), true)?;
                } else {
                    self.columns(held, 1, v, None, true)?;
                }
            }
            // Half the difference of the two, exact: T is linear in h and
            // quadratic in L.
            let gpu: &GpuResources = held.gpu(GPU0);
            let minus = &mut self.t.device.minus;
            axpby(
                gpu,
                -0.5,
                &part(&*minus, 0, size),
                0.5,
                &mut part_mut(y, col * size, size),
            )?;
        }
        // The point's integrals back.
        self.integrals(held, false)
    }
}
