//! `ccsd_response`'s body but the solve, the pieces of
//! [`CcsdResponseStep`]'s `compute` on either side of its J/K calls: the
//! carve with the constants ([`carve`]), the frozen-active block's left
//! factor and ℓ from its G, z's left factor, and the densities from z's G.

use fb_cc::ccsd::relaxation::{frozen_left, frozen_rhs, occupied_scaled, without_z};
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceBuf, DeviceScratch, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{OP_N, OP_T, Part, blas_extent, part, part_mut};
use fb_core_gpu::flow::{Held, Step};
use fb_core_gpu::turn_read;
use fb_mp2::relaxation::{Densities, Sources, Work};
use fb_mp2::relaxed_densities;
use fb_scf::System;

use super::super::CcsdDensityOutput;
use super::CcsdResponseStep;
use super::tenants::tenants;
use crate::steps::GPU0;
use crate::steps::ccsd::cut::Cut;
use crate::steps::scf::ScfOutput;

/// What [`carve`] hands the step: the CPHF's system, ℓ and z, the
/// solve's, and what the other pieces run over.
pub(super) struct Carved<'a, 'l> {
    pub(super) system: System<'l>,
    pub(super) l: DeviceScratch<'l, f64>,
    pub(super) z: DeviceScratch<'l, f64>,
    pub(super) run: Run<'a, 'l>,
}

/// What the pieces run over: the cut, C on gpu0 with its occupied and
/// virtual columns, the BLAS extents of the orbitals, the occupied and the
/// virtual, and the step's device tenants past the system, ℓ and z: x,
/// `G(D^x)`, X⁰, a working square, P in the AO basis, W, `C_occ diag ε`,
/// `C_occᵀ G C_occ` and `C_occ` times it; pinned, the spans of the three
/// that come down.
pub(super) struct Run<'a, 'l> {
    cut: Cut,
    c_device: &'a DeviceBuf<f64>,
    pub(super) c_o: Part<'a, f64>,
    pub(super) c_v: Part<'a, f64>,
    dn: i32,
    d_occ: i32,
    d_vir: i32,
    x: DeviceScratch<'l, f64>,
    pub(super) g_x: DeviceScratch<'l, f64>,
    x0: DeviceScratch<'l, f64>,
    half: DeviceScratch<'l, f64>,
    p_ao: DeviceScratch<'l, f64>,
    w_ao: DeviceScratch<'l, f64>,
    c_eps: DeviceScratch<'l, f64>,
    g_oo: DeviceScratch<'l, f64>,
    c_g: DeviceScratch<'l, f64>,
    h_z: Span<f64>,
    h_p_ao: Span<f64>,
    h_w_ao: Span<f64>,
}

/// The host ends of the three that came down: z, D_rel,AO and W.
pub(super) struct Down<'l> {
    pub(super) z: PinnedScratch<'l, f64>,
    pub(super) d_ao: PinnedScratch<'l, f64>,
    pub(super) w_ao: PinnedScratch<'l, f64>,
}

/// The tenants carved from `scratch`; ℓ, x, P⁰, X⁰ and `C_occ diag ε` up
/// from the host ([`without_z`], [`occupied_scaled`]); P⁰ in the AO basis;
/// the CPHF's system carved.
///
/// # Errors
/// `Unsupported` past the 32-bit extents; an upload's, a gemm's or the
/// system's carve's failure.
pub(super) fn carve<'a, 'l>(
    cut: Cut,
    scf: &'a ScfOutput,
    density: &CcsdDensityOutput,
    held: &mut Held<'_>,
    scratch: &'l Lease<'_>,
) -> Result<Carved<'a, 'l>> {
    let (f, v) = (cut.f, cut.v);
    let (n, o) = (f + cut.o + v, f + cut.o);
    let (c, eps) = (scf.c(), scf.epsilon());
    let c_device = scf.c_device();
    let (c_o, c_v) = (part(c_device, 0, n * o), part(c_device, n * o, n * v));
    let (dn, d_occ, d_vir) = (
        blas_extent("n", n)?,
        blas_extent("o", o)?,
        blas_extent("v", v)?,
    );

    let t = tenants(&cut);
    let mut h_l = scratch.pinned(GPU0, t.h_l);
    h_l.copy_from_slice(density.rhs());
    let mut h_x = scratch.pinned(GPU0, t.h_x);
    h_x.copy_from_slice(density.x());
    let mut h_p0 = scratch.pinned(GPU0, t.h_p0);
    let mut h_x0 = scratch.pinned(GPU0, t.h_x0);
    without_z(
        (f, cut.o),
        (density.d(), density.fock(), density.x(), eps),
        &mut h_p0,
        &mut h_x0,
    );
    let mut h_c_eps = scratch.pinned(GPU0, t.h_c_eps);
    occupied_scaled(n, c, eps, &mut h_c_eps);
    let mut l = scratch.device(GPU0, t.l);
    let z = scratch.device(GPU0, t.z);
    let mut x = scratch.device(GPU0, t.x);
    let mut p0 = scratch.device(GPU0, t.p0);
    let mut p_ao = scratch.device(GPU0, t.p_ao);
    let g_x = scratch.device(GPU0, t.g_x);
    let mut x0 = scratch.device(GPU0, t.x0);
    let mut half = scratch.device(GPU0, t.half);
    let w_ao = scratch.device(GPU0, t.w_ao);
    let mut c_eps = scratch.device(GPU0, t.c_eps);
    let g_oo = scratch.device(GPU0, t.g_oo);
    let c_g = scratch.device(GPU0, t.c_g);
    let system = {
        let gpu = held.gpu(GPU0);
        let stream = gpu.stream();
        // Nothing rewrites these host ends: the `Pending`s are
        // dropped, the bytes carved until the body returns.
        drop(stream.upload(&mut l, h_l)?);
        drop(stream.upload(&mut x, h_x)?);
        drop(stream.upload(&mut p0, h_p0)?);
        drop(stream.upload(&mut x0, h_x0)?);
        drop(stream.upload(&mut c_eps, h_c_eps)?);
        // P⁰ in the AO basis, (C P⁰) Cᵀ; congruence's C (P⁰ Cᵀ) rounds otherwise.
        gpu.gemm(
            OP_N, OP_N, dn, dn, dn, 1.0, c_device, dn, &p0, dn, 0.0, &mut half, dn,
        )?;
        gpu.gemm(
            OP_N, OP_T, dn, dn, dn, 1.0, &half, dn, c_device, dn, 0.0, &mut p_ao, dn,
        )?;
        t.cphf.carve(scratch, gpu, eps)?
    };
    let run = Run {
        cut,
        c_device,
        c_o,
        c_v,
        dn,
        d_occ,
        d_vir,
        x,
        g_x,
        x0,
        half,
        p_ao,
        w_ao,
        c_eps,
        g_oo,
        c_g,
        h_z: t.h_z,
        h_p_ao: t.h_p_ao,
        h_w_ao: t.h_w_ao,
    };
    Ok(Carved { system, l, z, run })
}

impl<'l> Run<'_, 'l> {
    /// The frozen-active block's left factor `C_frz x` into `system`'s.
    ///
    /// # Errors
    /// A gemm's or the zero's failure.
    pub(super) fn left_of_x(&self, held: &mut Held<'_>, system: &mut System<'_>) -> Status {
        let Cut { f, o, v, .. } = self.cut;
        let n = f + o + v;
        let c_f = part(self.c_device, 0, n * f);
        frozen_left(held.gpu(GPU0), (n, f, o), (&c_f, &self.x), &mut system.left)
    }

    /// `G(D^x)` out of `system`'s sums, and ℓ's two-electron part,
    /// `−2 C_virᵀ G(D^x) C_occ`, into `l`.
    ///
    /// # Errors
    /// The copy's or a gemm's failure.
    pub(super) fn rhs_of_x(
        &mut self,
        held: &mut Held<'_>,
        system: &System<'_>,
        l: &mut DeviceScratch<'_, f64>,
    ) -> Status {
        let Cut { f, o, v, .. } = self.cut;
        let (n, o) = (f + o + v, f + o);
        let gpu = held.gpu(GPU0);
        gpu.stream().copy_device(&mut self.g_x, &system.sums[0])?;
        frozen_rhs(
            gpu,
            (n, o, v),
            (&self.c_o, &self.c_v),
            &self.g_x,
            &mut self.c_g,
            l,
        )
    }

    /// z's block's left factor `C_vir z` into `system`'s.
    ///
    /// # Errors
    /// The gemm's failure.
    pub(super) fn left_of_z(
        &self,
        held: &mut Held<'_>,
        system: &mut System<'_>,
        z: &DeviceScratch<'_, f64>,
    ) -> Status {
        let (dn, d_occ, d_vir) = (self.dn, self.d_occ, self.d_vir);
        let gpu = held.gpu(GPU0);
        gpu.gemm(
            OP_N,
            OP_N,
            dn,
            d_occ,
            d_vir,
            1.0,
            &self.c_v,
            dn,
            z,
            d_vir,
            0.0,
            &mut system.left,
            dn,
        )
    }

    /// D_rel,AO and W from z's left factor and its G in `system`
    /// ([`relaxed_densities`]) with no read between, then z and the two
    /// read once.
    ///
    /// # Errors
    /// A gemm's or a copy's failure.
    pub(super) fn densities(
        self,
        held: &mut Held<'_>,
        scratch: &'l Lease<'_>,
        system: &mut System<'_>,
        z: &DeviceScratch<'_, f64>,
    ) -> Result<Down<'l>> {
        let Self {
            cut,
            c_device,
            x0,
            c_eps,
            g_x,
            mut p_ao,
            mut w_ao,
            mut half,
            mut g_oo,
            mut c_g,
            ..
        } = self;
        let (n, o) = (cut.f + cut.o + cut.v, cut.f + cut.o);
        let gpu = held.gpu(GPU0);
        relaxed_densities(
            gpu,
            CcsdResponseStep::NAME,
            n,
            o,
            &Sources {
                c: part(c_device, 0, n * n),
                left: part(&system.left, 0, n * o),
                g_z: part(&system.sums[0], 0, n * n),
                x_mo: part(&x0, 0, n * n),
                c_eps: part(&c_eps, 0, n * o),
                g_ao: part(&g_x, 0, n * n),
            },
            &mut Densities {
                p_ao: part_mut(&mut p_ao, 0, n * n),
                w_ao: part_mut(&mut w_ao, 0, n * n),
            },
            &mut Work {
                half: part_mut(&mut half, 0, n * n),
                g_half: part_mut(&mut system.half, 0, n * o),
                g_oo: part_mut(&mut g_oo, 0, o * o),
                c_g: part_mut(&mut c_g, 0, n * o),
            },
        )?;
        let stream = gpu.stream();
        let read = stream
            .download(scratch.pinned(GPU0, self.h_z), z)?
            .join(stream.download(scratch.pinned(GPU0, self.h_p_ao), &p_ao)?)?
            .join(stream.download(scratch.pinned(GPU0, self.h_w_ao), &w_ao)?)?;
        let ((z, d_ao), w_ao) = turn_read!(read)?;
        Ok(Down { z, d_ao, w_ao })
    }
}
