//! Computes the connection terms and, at a rotation, their derivative: the
//! one body of [`Tenants::build`] and [`Tenants::rotated`].

use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{GpuResources, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_recipes::Parity;

mod fock;
mod twice;

use super::{Connection, GPU0, Rotation, Shape, Tenants, occupied_rdms};
use crate::gradient::whole;
use crate::{OP_N, OP_T, as_i32, home};

/// The manager's transform as the terms run it: the manager, its
/// dimensions, the orbital set it was built for, and the guards.
pub(super) struct Transform<'p, 'h> {
    pub(super) manager: &'p EriManager,
    pub(super) dims: &'p EriDims,
    pub(super) basis: &'p BasisSet,
    pub(super) held: &'p mut Held<'h>,
}

/// The orbitals: C on gpu0, `n_ao × n_mo`, and its counts of core and
/// active columns.
#[derive(Clone, Copy)]
pub(super) struct Orbitals<'c> {
    pub(super) c: Part<'c, f64>,
    pub(super) n_mo: usize,
    pub(super) n_core: usize,
    pub(super) n_act: usize,
}

/// The functional `E_ω(γ, Γ)`: γ, Γ and the core's switch ω.
#[derive(Clone, Copy)]
pub(super) struct Functional<'f> {
    pub(super) gamma: &'f [f64],
    pub(super) gamma2: &'f [f64],
    pub(super) omega: f64,
}

/// The first derivatives the terms contract: h on gpu0, and on the host
/// S^x and F^\[x\] of every coordinate.
pub(super) struct First<'d> {
    pub(super) h: Part<'d, f64>,
    pub(super) s_x: &'d [f64],
    pub(super) fock_x: &'d [f64],
}

/// The call's sizes, `(n_ao, n_mo, n_occ, n_aux)`, the coordinates and a
/// chunk's aux functions, and the extents the BLAS takes of them, each
/// within the contracts' i32.
#[derive(Clone, Copy)]
struct Sizes {
    n: usize,
    m: usize,
    o: usize,
    q: usize,
    n3: usize,
    chunk: usize,
    ni: i32,
    mi: i32,
    oi: i32,
    qi: i32,
    n3i: i32,
    mmi: i32,
    ooi: i32,
}

/// The rotation's own tenants.
///
/// # Panics
/// If the spans were laid out without [`super::Spans::with_rotation`].
#[track_caller]
fn rotated_tenants<'r, 'a>(rotation: &'r mut Option<Rotation<'a>>) -> &'r mut Rotation<'a> {
    rotation
        .as_mut()
        .expect("the spans were laid out with the rotation")
}

impl<'a> Tenants<'a> {
    /// [`Self::build`] and [`Self::rotated`]: the connection terms, at
    /// `kappa` their derivative along C → C (1 + ε K).
    #[track_caller]
    pub(super) fn connection(
        &mut self,
        mut transform: Transform<'_, '_>,
        orbitals: Orbitals<'_>,
        functional: Functional<'_>,
        first: First<'_>,
        kappa: Option<Part<'_, f64>>,
        mut into: Connection<'_>,
    ) -> Status {
        let Shape {
            n, q, atoms, chunk, ..
        } = self.shape;
        let (c, m) = (orbitals.c, orbitals.n_mo);
        let o = orbitals.n_core + orbitals.n_act;
        let n3 = 3 * atoms;
        let (mm, oo) = (m * m, o * o);
        if kappa.is_some() {
            rotated_tenants(&mut self.rotation);
        }
        // The extents the BLAS takes, each within the contracts' i32.
        let (ni, mi, oi, qi) = (as_i32(n)?, as_i32(m)?, as_i32(o)?, as_i32(q)?);
        let (n3i, mmi, ooi) = (as_i32(n3)?, as_i32(mm)?, as_i32(oo)?);
        let sizes = Sizes {
            n,
            m,
            o,
            q,
            n3,
            chunk,
            ni,
            mi,
            oi,
            qi,
            n3i,
            mmi,
            ooi,
        };
        let (sizes, rotated) = (&sizes, kappa.is_some());
        let io = home(&mut self.h_io, "copies'");

        let io = self.mo_integrals(&mut transform, c, sizes, io)?;
        let gpu = &*transform.held.gpu(GPU0);
        let io = self.occupied_densities(gpu, &orbitals, &functional, sizes, io)?;
        self.generalized_fock(gpu, c, first.h, sizes, kappa)?;
        let io = self.ao_matrices(gpu, c, sizes, kappa, &mut into, io)?;
        let io = self.tau_stack(gpu, c, first.s_x, sizes, kappa, io)?;
        self.second_products(gpu, sizes)?;
        let io = self.fock_products(gpu, first.fock_x, sizes, io)?;
        self.twice_columns(gpu, sizes, rotated)?;
        self.twice_products(gpu, sizes, rotated)?;
        self.row_products(gpu, sizes, rotated)?;
        let io = self.pieces_down(gpu, sizes, rotated, &mut into, io)?;
        self.h_io = Some(io);
        Ok(())
    }

    /// Step 1: B over every MO pair, `(Q, p, r)` at `Q + n_aux (p + n_mo
    /// r)`, up to gpu0, then its occupied pairs, `(Q, i, j)` at `Q + n_aux
    /// (i + n_occ j)`.
    fn mo_integrals(
        &mut self,
        transform: &mut Transform<'_, '_>,
        c: Part<'_, f64>,
        sizes: &Sizes,
        mut io: PinnedScratch<'a, f64>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let Sizes { m, o, q, oi, .. } = *sizes;
        let mm = m * m;
        let (manager, dims, basis) = (transform.manager, transform.dims, transform.basis);
        let held = &mut *transform.held;
        let Tenants { b_all, b_oo, .. } = self;
        let (mut b_all, mut b_oo) = (whole(b_all), whole(b_oo));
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
        Ok(io)
    }

    /// Step 2: D and Γ over the occupied orbitals, then G = B_oo Γ.
    fn occupied_densities(
        &mut self,
        gpu: &GpuResources,
        orbitals: &Orbitals<'_>,
        functional: &Functional<'_>,
        sizes: &Sizes,
        mut io: PinnedScratch<'a, f64>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let Sizes { o, qi, ooi, .. } = *sizes;
        let oo = o * o;
        let (n_core, n_act) = (orbitals.n_core, orbitals.n_act);
        let Functional {
            gamma,
            gamma2,
            omega,
        } = *functional;
        let Tenants {
            d_occ,
            gamma_occ,
            b_oo,
            g_fit,
            h_raw,
            ..
        } = self;
        let (mut d_occ, mut gamma_occ) = (whole(d_occ), whole(gamma_occ));
        let (b_oo, mut g_fit) = (whole(b_oo), whole(g_fit));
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
        Ok(io)
    }

    /// Step 4: W = C sym(F) Cᵀ and D^AO = C_occ D C_occᵀ, at a rotation its
    /// derivative, down to the host.
    fn ao_matrices(
        &mut self,
        gpu: &GpuResources,
        c: Part<'_, f64>,
        sizes: &Sizes,
        kappa: Option<Part<'_, f64>>,
        into: &mut Connection<'_>,
        mut io: PinnedScratch<'a, f64>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let Sizes {
            n, o, ni, mi, oi, ..
        } = *sizes;
        let c_occ = part(&c, 0, n * o);
        let Tenants {
            d_occ,
            neg_sym,
            half,
            s_ao,
            d_ao,
            w_ao,
            rotation,
            ..
        } = self;
        let mut rotation = kappa.map(|k| (k, rotated_tenants(rotation)));
        let (d_occ, neg_sym, mut half) = (whole(d_occ), whole(neg_sym), whole(half));
        let (mut s_ao, mut d_ao, mut w_ao) = (whole(s_ao), whole(d_ao), whole(w_ao));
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
        Ok(io)
    }

    /// Step 5: τ^x = −½ Cᵀ S^x C, a coordinate at a time, and at a
    /// rotation τ′ = τ K − K τ over every x.
    fn tau_stack(
        &mut self,
        gpu: &GpuResources,
        c: Part<'_, f64>,
        s_x: &[f64],
        sizes: &Sizes,
        kappa: Option<Part<'_, f64>>,
        mut io: PinnedScratch<'a, f64>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let Sizes {
            n,
            m,
            n3,
            mi,
            n3i,
            mmi,
            ..
        } = *sizes;
        let mm = m * m;
        let Tenants {
            half,
            s_ao,
            tau,
            rotation,
            ..
        } = self;
        let mut rotation = kappa.map(|k| (k, rotated_tenants(rotation)));
        let (mut half, mut s_ao, mut tau) = (whole(half), whole(s_ao), whole(tau));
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
        Ok(io)
    }

    /// Step 6, the ⅜ part: −sym(F) τ over every x as one gemm, then
    /// `−6 ⟨−sym(F) τ^x, τ^y⟩`.
    fn second_products(&mut self, gpu: &GpuResources, sizes: &Sizes) -> Status {
        let Sizes {
            m,
            n3,
            mi,
            n3i,
            mmi,
            ..
        } = *sizes;
        let Tenants {
            neg_sym,
            tau,
            f_tau,
            products,
            ..
        } = self;
        let (neg_sym, tau) = (whole(neg_sym), whole(tau));
        let (mut f_tau, mut products) = (whole(f_tau), whole(products));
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
        Ok(())
    }

    /// Step 7: `⟨F^[x], τ^y⟩`, F^\[x\] up into the product's room.
    fn fock_products(
        &mut self,
        gpu: &GpuResources,
        fock_x: &[f64],
        sizes: &Sizes,
        mut io: PinnedScratch<'a, f64>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let Sizes {
            m, n3, n3i, mmi, ..
        } = *sizes;
        let (mm, nn) = (m * m, n3 * n3);
        let Tenants {
            tau,
            f_tau,
            products,
            ..
        } = self;
        let (tau, mut f_tau, mut products) = (whole(tau), whole(f_tau), whole(products));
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
        Ok(io)
    }

    /// Step 9: the four Gram matrices down, `(x, y)` at `x + 3 n_atom y`,
    /// into the pieces at `x · 3 n_atom + y`.
    fn pieces_down(
        &mut self,
        gpu: &GpuResources,
        sizes: &Sizes,
        rotated: bool,
        into: &mut Connection<'_>,
        mut io: PinnedScratch<'a, f64>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let n3 = sizes.n3;
        let nn = n3 * n3;
        let rotation = rotated.then_some(());
        let products = whole(&mut self.products);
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
        Ok(io)
    }
}
