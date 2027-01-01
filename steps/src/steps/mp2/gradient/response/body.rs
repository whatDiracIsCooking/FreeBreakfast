//! Lays out the `mp2_response` step's scratch and holds the stages of its
//! body: the host ends filled and sent up, z's block's J/K call with the two
//! densities, and the one read at the end.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, OP_N, Part, part, part_mut};
use fb_core_gpu::flow::{Held, Step};
use fb_integrals::df_eri::EriManager;
use fb_mp2::relaxation::{self, Densities, Projections, Sources, Unrelaxed, Work};
use fb_mp2::{relaxed_densities, x_without_z};
use fb_scf::{Cphf, Dims, Fit, System};

use super::Mp2ResponseStep;
use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::mp2::gradient::Mp2LagrangianOutput;
use crate::steps::scf::ScfOutput;

/// `mp2_response`'s scratch on gpu0, one layout for `mem_budget`'s
/// declaration and the body's carving: the CPHF's system at one column
/// ([`Cphf::new`]); then ℓ and z, P_AO, `G(P⁰_AO)`, X's part that holds no
/// z, `C X`, W, `C_occ diag(ε)`, `C_occᵀ G C_occ` and `C_occ` times it on
/// the device; pinned, the host ends of the five that go up and the three
/// that come down.
pub(super) struct ResponseTenants {
    pub(super) device: Layout,
    pub(super) pinned: Layout,
    pub(super) cphf: Cphf,
    pub(super) ends: DeviceEnds<Span<f64>>,
    pub(super) up: Up<Span<f64>>,
    pub(super) down: Down<Span<f64>>,
}

/// The step's tenants on the device, each a span of the layout or its
/// carved scratch: ℓ and z, P_AO, `G(P⁰_AO)`, X's part that holds no z,
/// `C X`, W, `C_occ diag(ε)`, `C_occᵀ G C_occ` and `C_occ` times it.
pub(super) struct DeviceEnds<T> {
    pub(super) l: T,
    pub(super) z: T,
    p_ao: T,
    g_ao: T,
    x_mo: T,
    half: T,
    w_ao: T,
    c_eps: T,
    g_oo: T,
    c_g: T,
}

/// The host ends of the five that go up, each a span or its pinned
/// scratch: ℓ, P⁰_AO, `G(P⁰_AO)`, X's part that holds no z and `C_occ
/// diag(ε)`.
pub(super) struct Up<T> {
    l: T,
    p0: T,
    g_ao: T,
    x_mo: T,
    c_eps: T,
}

/// The host ends of what comes down, each a span or its pinned scratch: z,
/// P_AO, W and z's block's G.
pub(super) struct Down<T> {
    pub(super) z: T,
    pub(super) p_ao: T,
    pub(super) w_ao: T,
    pub(super) g_z: T,
}

/// The layout at `n` AOs and `o` occupied orbitals, frozen and active:
/// [`Cphf::new`]'s contracts are its own.
pub(super) fn response_tenants(n: usize, o: usize) -> ResponseTenants {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let vo = (n - o) * o;
    ResponseTenants {
        cphf: Cphf::new(&mut device, &mut pinned, Dims { n, o }, 1),
        ends: DeviceEnds {
            l: device.span(vo),
            z: device.span(vo),
            p_ao: device.span(n * n),
            g_ao: device.span(n * n),
            x_mo: device.span(n * n),
            half: device.span(n * n),
            w_ao: device.span(n * n),
            c_eps: device.span(n * o),
            g_oo: device.span(o * o),
            c_g: device.span(n * o),
        },
        up: Up {
            l: pinned.span(vo),
            p0: pinned.span(n * n),
            g_ao: pinned.span(n * n),
            x_mo: pinned.span(n * n),
            c_eps: pinned.span(n * o),
        },
        down: Down {
            z: pinned.span(vo),
            p_ao: pinned.span(n * n),
            w_ao: pinned.span(n * n),
            g_z: pinned.span(n * n),
        },
        device,
        pinned,
    }
}

/// The body's orbital counts: AOs, occupied orbitals, and the frozen ones
/// among them.
#[derive(Clone, Copy)]
pub(super) struct Counts {
    pub(super) n: usize,
    pub(super) o: usize,
    pub(super) frozen: usize,
}

/// A gemm's extents over the orbitals: AOs, occupied and virtual.
#[derive(Clone, Copy)]
pub(super) struct Extents {
    pub(super) n: i32,
    pub(super) o: i32,
    pub(super) v: i32,
}

/// The SCF's orbitals on gpu0 as the system reads them: all of C, its
/// occupied and its virtual columns, and one column's J/K weights.
pub(super) struct Orbitals<'a, C> {
    pub(super) c: &'a C,
    pub(super) occupied: Part<'a, f64>,
    pub(super) virtuals: Part<'a, f64>,
    pub(super) weights: &'a [f64],
}

/// Fills the host ends that go up: ℓ, P⁰_AO and `G(P⁰_AO)` as the
/// Lagrangian left them, and X's part that holds no z with `C_occ
/// diag(ε_occ)` ([`x_without_z`]).
pub(super) fn host_ends<'l>(
    scratch: &'l Lease<'_>,
    up: Up<Span<f64>>,
    counts: Counts,
    scf: &ScfOutput,
    lagrangian: &Mp2LagrangianOutput,
    p_ab: &[f64],
) -> Up<PinnedScratch<'l, f64>> {
    let Counts { n, o, frozen } = counts;
    let (c, eps) = (scf.c(), scf.epsilon());
    let p_occupied = lagrangian.p_occupied();
    let (y_oo, y_ov, y_vv) = (lagrangian.y_oo(), lagrangian.y_ov(), lagrangian.y_vv());
    // ℓ, P⁰_AO and G(P⁰_AO), as the Lagrangian left them.
    let mut h_l = scratch.pinned(GPU0, up.l);
    h_l.copy_from_slice(lagrangian.lagrangian());
    let mut h_p0 = scratch.pinned(GPU0, up.p0);
    h_p0.copy_from_slice(lagrangian.p_ao());
    let mut h_g_ao = scratch.pinned(GPU0, up.g_ao);
    h_g_ao.copy_from_slice(lagrangian.g_ao());
    // X's part that holds no z, and C_occ diag(ε_occ).
    let mut h_x_mo = scratch.pinned(GPU0, up.x_mo);
    let mut h_c_eps = scratch.pinned(GPU0, up.c_eps);
    x_without_z(
        relaxation::Counts { n, o, frozen },
        c,
        eps,
        Unrelaxed { p_occupied, p_ab },
        Projections {
            oo: y_oo,
            ov: y_ov,
            vv: y_vv,
        },
        &mut h_x_mo,
        &mut h_c_eps,
    );
    Up {
        l: h_l,
        p0: h_p0,
        g_ao: h_g_ao,
        x_mo: h_x_mo,
        c_eps: h_c_eps,
    }
}

/// The step's scratch on gpu0 carved for one body: the CPHF's system and
/// the device ends.
pub(super) struct Body<'l> {
    pub(super) system: System<'l>,
    pub(super) ends: DeviceEnds<DeviceScratch<'l, f64>>,
}

impl<'l> Body<'l> {
    /// Carves the device ends, sends the five host ends up and carves the
    /// CPHF's system at the orbital energies `eps`.
    ///
    /// # Errors
    /// An upload's failure, or the system's carve's.
    pub(super) fn up(
        held: &mut Held<'_>,
        scratch: &'l Lease<'_>,
        cphf: Cphf,
        ends: DeviceEnds<Span<f64>>,
        host: Up<PinnedScratch<'l, f64>>,
        eps: &[f64],
    ) -> Result<Self> {
        let mut l = scratch.device(GPU0, ends.l);
        let z = scratch.device(GPU0, ends.z);
        let mut p_ao = scratch.device(GPU0, ends.p_ao);
        let mut g_ao = scratch.device(GPU0, ends.g_ao);
        let mut x_mo = scratch.device(GPU0, ends.x_mo);
        let half = scratch.device(GPU0, ends.half);
        let w_ao = scratch.device(GPU0, ends.w_ao);
        let mut c_eps = scratch.device(GPU0, ends.c_eps);
        let g_oo = scratch.device(GPU0, ends.g_oo);
        let c_g = scratch.device(GPU0, ends.c_g);
        let system = {
            let gpu = held.gpu(GPU0);
            let stream = gpu.stream();
            // Nothing rewrites these host ends: the `Pending`s are
            // dropped, the bytes carved until the body returns.
            drop(stream.upload(&mut l, host.l)?);
            drop(stream.upload(&mut p_ao, host.p0)?);
            drop(stream.upload(&mut g_ao, host.g_ao)?);
            drop(stream.upload(&mut x_mo, host.x_mo)?);
            drop(stream.upload(&mut c_eps, host.c_eps)?);
            cphf.carve(scratch, gpu, eps)?
        };
        let ends = DeviceEnds {
            l,
            z,
            p_ao,
            g_ao,
            x_mo,
            half,
            w_ao,
            c_eps,
            g_oo,
            c_g,
        };
        Ok(Self { system, ends })
    }

    /// Makes z's block's J/K call, the left factor `C_vir z` against
    /// C_occ, then P_AO and W on gpu0 ([`relaxed_densities`]), with no read
    /// between.
    ///
    /// # Errors
    /// The gemm's, the manager's or [`relaxed_densities`]' failure.
    pub(super) fn assemble<C: DeviceSlice<f64>>(
        &mut self,
        held: &mut Held<'_>,
        manager: &EriManager,
        shared: &Shared,
        orbitals: &Orbitals<'_, C>,
        extents: Extents,
    ) -> Status {
        let dims = &shared.dims;
        let (n, o) = (dims.n_ao, dims.n_beta);
        let (dn, d_occ, d_vir) = (extents.n, extents.o, extents.v);
        let (c_o, c_v) = (orbitals.occupied, orbitals.virtuals);
        let (system, ends) = (&mut self.system, &mut self.ends);
        // G of z's block, `(C_vir z) C_occᵀ + C_occ (C_vir z)ᵀ`: the
        // system's left factor and its first sum.
        held.gpu(GPU0).gemm(
            OP_N,
            OP_N,
            dn,
            d_occ,
            d_vir,
            1.0,
            &c_v,
            dn,
            &ends.z,
            d_vir,
            0.0,
            &mut system.left,
            dn,
        )?;
        let (c, weights) = (orbitals.c, orbitals.weights);
        let eri = Fit {
            manager,
            dims: &dims.eri,
            basis: &shared.basis,
        };
        let jk = fb_scf::Orbitals { c_o, c_v, weights };
        system.two_electron(held, eri, jk, 1)?;
        let gpu = held.gpu(GPU0);
        relaxed_densities(
            gpu,
            Mp2ResponseStep::NAME,
            n,
            o,
            &Sources {
                c: part(c, 0, n * n),
                left: part(&system.left, 0, n * o),
                g_z: part(&system.sums[0], 0, n * n),
                x_mo: part(&ends.x_mo, 0, n * n),
                c_eps: part(&ends.c_eps, 0, n * o),
                g_ao: part(&ends.g_ao, 0, n * n),
            },
            &mut Densities {
                p_ao: part_mut(&mut ends.p_ao, 0, n * n),
                w_ao: part_mut(&mut ends.w_ao, 0, n * n),
            },
            &mut Work {
                half: part_mut(&mut ends.half, 0, n * n),
                g_half: part_mut(&mut system.half, 0, n * o),
                g_oo: part_mut(&mut ends.g_oo, 0, o * o),
                c_g: part_mut(&mut ends.c_g, 0, n * o),
            },
        )
    }

    /// Reads z, P_AO, W and z's block's G on the host, once, after the
    /// last enqueue.
    ///
    /// # Errors
    /// A download's failure, or a fault of the enqueued work the wait
    /// surfaces.
    pub(super) fn down(
        &self,
        held: &mut Held<'_>,
        scratch: &'l Lease<'_>,
        spans: Down<Span<f64>>,
    ) -> Result<Down<PinnedScratch<'l, f64>>> {
        let (system, ends) = (&self.system, &self.ends);
        let gpu = held.gpu(GPU0);
        let stream = gpu.stream();
        let read = stream
            .download(scratch.pinned(GPU0, spans.z), &ends.z)?
            .join(stream.download(scratch.pinned(GPU0, spans.p_ao), &ends.p_ao)?)?
            .join(stream.download(scratch.pinned(GPU0, spans.w_ao), &ends.w_ao)?)?
            .join(stream.download(scratch.pinned(GPU0, spans.g_z), &system.sums[0])?)?;
        #[expect(
            clippy::disallowed_methods,
            reason = "the mp2_response step reads z, the relaxed density and W on the host, its Output, after its last enqueue (docs/gpu_layer.md, \"The runtime\")"
        )]
        let (((z, p_ao), w_ao), g_z) = read.sync()?;
        Ok(Down { z, p_ao, w_ao, g_z })
    }
}
