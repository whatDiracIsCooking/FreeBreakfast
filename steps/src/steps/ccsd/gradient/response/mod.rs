//! The `ccsd_response` step (`docs/ccsd_gradient.md`, "The Z-vector",
//! "The relaxed densities and W", "Steps"): the DF-CCSD gradient's orbital
//! relaxation after `ccsd_density`, solved as `mp2_response` solves its
//! own: the CPHF's system (`Cphf`) at one column on gpu0, one J/K call
//! over the frozen-active block before it and one over z's block after,
//! then `fb_mp2::relaxed_densities` over `fb_cc::ccsd::relaxation`'s
//! parts, and Γ3z on the host.
//!
//! **Its files** (`docs/step_files.md`, "Files"), off by default, written
//! from its `Output` by the generic write at the step's end and read into
//! it by the generic load in place of the solve: `ccsd_response.json`,
//! whose `residual` and `sweeps` a load reads; `ccsd_response_z.npy` (z,
//! `n_vir × n_occ`, Fortran order); `ccsd_response_relaxed.npy` (D_rel in
//! the MO basis) and `ccsd_response_relaxed_ao.npy` (in the AO basis),
//! `ccsd_response_energy_weighted.npy` (W in the AO basis), each `n × n`;
//! and `ccsd_response_gamma3.npy` (Γ3_rel, `n_aux × n_mo × n_mo`), C order.

use fb_cc::ccsd::relaxation::{frozen_left, frozen_rhs, occupied_scaled, without_z};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, Lease};
use fb_core_gpu::device::{OP_N, OP_T, blas_extent, part};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::{scope, turn_read};
use fb_mp2::relaxed_densities;
use fb_scf::OrbitalHessian;

use super::CcsdDensityStep;
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::ccsd::cut::{Cut, cut_of};
use crate::steps::ccsd::options::CcsdResponseTable;
use crate::steps::eri::EriStep;
use crate::steps::mo_store::MoStoreStep;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, GPU0, StepKind, aux_basis, lock_eri_and_every_gpu};

mod record;
mod tenants;

use tenants::tenants;

/// The sweeps the solve is allowed, `[scf.response] max_iterations`'
/// default, as `mp2_response`'s: the system is the CPHF's at one column.
const MAX_SWEEPS: usize = 100;

/// The `ccsd_response` step: all-GPU under the manager's lock, its work on
/// gpu0, reading the manager, the SCF, the MO store and the unrelaxed
/// densities.
#[derive(Clone, Copy)]
pub struct CcsdResponseStep;

/// Holds the DF-CCSD gradient's relaxation and the densities it contracts
/// (`docs/ccsd_gradient.md`, "The Z-vector", "The relaxed densities and W").
///
/// The orbitals are frozen (c), active occupied (j) and virtual (a), `n_occ =
/// n_frz + n_act`, `n = n_occ + n_vir`:
///
/// ```text
/// ℓ_ai = −(F^g − F^gᵀ)_ai − 2 G(D^x)_ai          M z = ℓ, one column from zero
/// Dz = x + z + zᵀ       D_rel = D + Dz       Γ3_rel = Γ3 + Γ3z
/// W_pq = ½ (F^g_pq + F^g_qp) + ½ (ε_p + ε_q) Dz_pq + (O_pp + O_qq) G(Dz)_pq
/// ```
///
/// x the frozen-active block `ccsd_density` formed, D^x it alone. W's ov
/// block is the page's at the solution, `F^g_ia + ε_i z_ai`
/// (`fb_cc::ccsd::relaxation::without_z`), off by half the solve's
/// residual.
pub struct CcsdResponseOutput {
    z: HeapBuf<f64>,
    d_mo: HeapBuf<f64>,
    d_ao: HeapBuf<f64>,
    w_ao: HeapBuf<f64>,
    g3: HeapBuf<f64>,
    residual: f64,
    sweeps: usize,
    fp32_sweeps: usize,
    cut: Cut,
}

impl CcsdResponseOutput {
    /// z, `n_vir × n_occ` column-major over every occupied orbital, the
    /// frozen first: `z_ai` at `a + n_vir i`.
    #[must_use]
    pub fn z(&self) -> &[f64] {
        &self.z
    }

    /// D_rel in the MO basis, `n × n` and symmetric, the total: `tr D_rel`
    /// is the electron count.
    #[must_use]
    pub fn d_mo(&self) -> &[f64] {
        &self.d_mo
    }

    /// `D_rel,AO = C D_rel Cᵀ`, `n_ao × n_ao` and symmetric.
    #[must_use]
    pub fn d_ao(&self) -> &[f64] {
        &self.d_ao
    }

    /// `W_AO = C W Cᵀ`, the energy-weighted density in the AO basis, the
    /// SCF's part included, `n_ao × n_ao` and symmetric.
    #[must_use]
    pub fn w_ao(&self) -> &[f64] {
        &self.w_ao
    }

    /// Γ3_rel in `ccsd_density`'s aux rows, `Γ3_Q,pq` at `q + n (p + n
    /// Q)`, symmetric in p and q.
    #[must_use]
    pub fn gamma3(&self) -> &[f64] {
        &self.g3
    }

    /// The true residual `‖M z − ℓ‖` after the solve, at or under
    /// `[ccsd_response] tolerance` up to the recurrence's drift.
    #[must_use]
    pub fn residual(&self) -> f64 {
        self.residual
    }

    /// The sweeps the solve took; for a load, the record's.
    #[must_use]
    pub fn sweeps(&self) -> usize {
        self.sweeps
    }
}

impl Step<MainBus> for CcsdResponseStep {
    const NAME: &'static str = "ccsd_response";
    type Output = CcsdResponseOutput;
    type Reads = (EriStep, ScfStep, MoStoreStep, CcsdDensityStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CcsdResponseOutput> {
        &bus.ccsd_response
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// On gpu0 the CPHF's system at one column and the assembly's scratch
    /// (`tenants::Tenants`); the manager's lock and every GPU's, as any reader of
    /// the manager; on the heap z, D_rel twice, W and Γ3_rel, refused past
    /// the host cap beside `ccsd_density`'s Γ3.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri] aux_basis`; `Unsupported` past the
    /// 32-bit extents, and for Γ3_rel past the host cap, naming its bytes
    /// and the cap's.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CcsdResponseOutput> {
        aux_basis::<Self>(shared)?;
        let cut = cut_of(shared)?;
        let (n, o) = (cut.f + cut.o + cut.v, cut.f + cut.o);
        let t = tenants(&cut);
        budget.scratch(GPU0, Kind::Device, t.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.pinned.bytes());
        lock_eri_and_every_gpu(budget);
        let g3 = cut.q.saturating_mul(n).saturating_mul(n);
        // Γ3_rel beside the Γ3 it copies.
        let bytes = (g3 as u64).saturating_mul(16);
        if bytes > shared.host_cap {
            return Err(Error::unsupported(format!(
                "the ccsd_response step's Γ3_rel, {} bytes, beside ccsd_density's Γ3 takes \
                 {bytes} bytes of the host heap, past the host cap's {}",
                bytes / 2,
                shared.host_cap
            )));
        }
        Ok(CcsdResponseOutput {
            z: budget.heap(cut.v * o),
            d_mo: budget.heap(n * n),
            d_ao: budget.heap(n * n),
            w_ao: budget.heap(n * n),
            g3: budget.heap(g3),
            residual: f64::NAN,
            sweeps: 0,
            fp32_sweeps: 0,
            cut,
        })
    }

    /// P⁰ and X⁰ on the host ([`without_z`]); on gpu0 `G(D^x)` by one J/K
    /// call, the left factor `C_frz x` against C_occ, and ℓ from it;
    /// `M z = ℓ` from zero through the CPHF's system (`Cphf`), to
    /// `[ccsd_response] tolerance` within 100 sweeps; one J/K call over z's
    /// block, the left factor `C_vir z`; then [`relaxed_densities`] with no
    /// read between, z, D_rel,AO and W read once after the last enqueue;
    /// D_rel and Γ3_rel on the host (`record::relax`).
    ///
    /// # Errors
    /// The solve's: `MaxIterationsExceeded`, and `Divergence` for an
    /// unstable reference; the manager's, a gemm's or a copy's failure.
    #[expect(
        clippy::too_many_lines,
        reason = "the step's stages over one lease: ℓ, the Z-vector's sweeps, then the densities from z"
    )]
    fn compute(
        out: &mut CcsdResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let dims = &shared.dims;
        let cut = out.cut;
        let (f, v) = (cut.f, cut.v);
        let (n, o) = (f + cut.o + v, f + cut.o);
        let tolerance = shared.options::<Self>().tolerance;
        let (scf, density) = (view.read(ScfStep), view.read(CcsdDensityStep));
        let manager = view.read(EriStep);
        let manager = manager.fitted()?;
        let eri = fb_scf::Fit {
            manager,
            dims: &dims.eri,
            basis: &shared.basis,
        };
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
        let mut z = scratch.device(GPU0, t.z);
        let mut x = scratch.device(GPU0, t.x);
        let mut p0 = scratch.device(GPU0, t.p0);
        let mut p_ao = scratch.device(GPU0, t.p_ao);
        let mut g_x = scratch.device(GPU0, t.g_x);
        let mut x0 = scratch.device(GPU0, t.x0);
        let mut half = scratch.device(GPU0, t.half);
        let mut w_ao = scratch.device(GPU0, t.w_ao);
        let mut c_eps = scratch.device(GPU0, t.c_eps);
        let mut g_oo = scratch.device(GPU0, t.g_oo);
        let mut c_g = scratch.device(GPU0, t.c_g);
        let mut system = {
            let gpu = held.gpu(GPU0);
            let stream = gpu.stream();
            // Nothing rewrites these host ends: the `Pending`s are
            // dropped, the bytes carved to the step-end sync.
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
        let mut weights = [0.0; 2];
        OrbitalHessian::weights(&mut weights, 1);
        let orbitals = fb_scf::Orbitals {
            c_o,
            c_v,
            weights: &weights,
        };
        // G(D^x) and ℓ's two-electron part, `−2 C_virᵀ G(D^x) C_occ`.
        let stage = scope!("frozen");
        if f > 0 {
            let c_f = part(c_device, 0, n * f);
            frozen_left(held.gpu(GPU0), (n, f, cut.o), (&c_f, &x), &mut system.left)?;
            system.two_electron(held, eri, orbitals, 1)?;
            let gpu = held.gpu(GPU0);
            gpu.stream().copy_device(&mut g_x, &system.sums[0])?;
            frozen_rhs(gpu, (n, o, v), (&c_o, &c_v), &g_x, &mut c_g, &mut l)?;
        } else {
            held.gpu(GPU0).stream().zero(&mut g_x)?;
        }
        stage.end([held.gpu(GPU0).stream()])?;
        // The Z-vector's sweeps, each a J/K call of the manager's.
        let stage = scope!("solve");
        let fp32 = shared.options::<EriStep>().fp32_copy;
        (out.sweeps, out.fp32_sweeps) = system.solve(
            held,
            eri,
            orbitals,
            fb_scf::Columns {
                b: &l,
                x: &mut z,
                residuals: std::slice::from_mut(&mut out.residual),
            },
            fb_scf::Stop {
                step: Self::NAME,
                tolerance,
                max_iterations: MAX_SWEEPS,
                fp32,
            },
        )?;
        stage.end([held.gpu(GPU0).stream()])?;
        // z's block's J/K call, D_rel,AO and W, read once at the end.
        let stage = scope!("assembly");
        let gpu = held.gpu(GPU0);
        gpu.gemm(
            OP_N,
            OP_N,
            dn,
            d_occ,
            d_vir,
            1.0,
            &c_v,
            dn,
            &z,
            d_vir,
            0.0,
            &mut system.left,
            dn,
        )?;
        system.two_electron(held, eri, orbitals, 1)?;
        let gpu = held.gpu(GPU0);
        relaxed_densities(
            gpu,
            Self::NAME,
            (n, o),
            c_device,
            (&system.left, &system.sums[0]),
            (&x0, &c_eps, &g_x),
            (&mut p_ao, &mut w_ao),
            (&mut half, &mut system.half, &mut g_oo, &mut c_g),
        )?;
        let stream = gpu.stream();
        let read = stream
            .download(scratch.pinned(GPU0, t.h_z), &z)?
            .join(stream.download(scratch.pinned(GPU0, t.h_p_ao), &p_ao)?)?
            .join(stream.download(scratch.pinned(GPU0, t.h_w_ao), &w_ao)?)?;
        let ((h_z, h_p_ao), h_w_ao) = turn_read!(read)?;
        drop(stage);
        out.z.copy_from_slice(&h_z);
        out.d_ao.copy_from_slice(&h_p_ao);
        out.w_ao.copy_from_slice(&h_w_ao);
        record::relax(out, view);
        Ok(())
    }

    fn load(
        out: &mut CcsdResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &CcsdResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `ccsd_response.json` and the five arrays (the module doc's "Its
/// files"). Its report: the solve's sweeps, its true residual and z's
/// largest element.
impl Entry for CcsdResponseStep {
    type Options = CcsdResponseTable;
    const KIND: StepKind = StepKind::Intermediate;

    fn files(_: &Config, dims: &Dims) -> Vec<File<CcsdResponseOutput>> {
        record::files(dims)
    }

    fn lines(out: &CcsdResponseOutput, _: &Shared) -> Vec<String> {
        record::lines(out)
    }
}
