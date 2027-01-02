//! The `mp2_response` step (`docs/mp2_gradient.md`, "Steps"): the
//! Z-vector's solve through the CPHF's system (`Cphf`) and one more J/K
//! call over z's block, its `Output` z, the relaxed density and the
//! energy-weighted density.
//!
//! **Their files** (the parent's "Their files"): `mp2_z_vector.npy`, z,
//! `n_vir × n_occ`; `mp2_relaxed_density.npy`, P_AO, and
//! `mp2_energy_weighted_density.npy`, W, `n_ao × n_ao` each; and
//! `mp2_response.json`, `residual` and `sweeps`, which a load reads.

mod body;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, Lease};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_core_gpu::scope;
use fb_mp2::relaxation::Unrelaxed;
use fb_mp2::relaxed_mo;
#[cfg(doc)]
use fb_mp2::{relaxed_densities, x_without_z};
use fb_scf::OrbitalHessian;
use serde::Deserialize;
use serde_json::json;

use self::body::{Body, Counts, Extents, Orbitals, host_ends, response_tenants};
use super::{Mp2DensityStep, Mp2LagrangianStep, dim, orbitals_of};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray, read_back};
use crate::steps::eri::EriStep;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

/// The `mp2_response` step: all-GPU under the manager's lock, its work on
/// gpu0, reading the manager, the SCF, the density phase's `Output` and
/// the Lagrangian's.
#[derive(Clone, Copy)]
pub struct Mp2ResponseStep;

/// Holds the orbital relaxation of the DF-MP2 gradient and the two densities
/// it contracts (`docs/mp2_gradient.md`, "The Z-vector", "The energy-weighted
/// density").
///
/// z solves the CPHF's system at the Lagrangian, one column from zero:
///
/// ```text
/// M z = ℓ        (M z)_ai = (ε_a − ε_i) z_ai + [C_virᵀ G(2 (X + Xᵀ)) C_occ]_ai,  X = C_vir z C_occᵀ
/// P_ai = P_ia = z_ai                P_AO = C P Cᵀ
/// X_oo′ = Y^oo_oo′ + Y^oo_o′o + ½ (ε_o + ε_o′) P_oo′ + 2 [C_occᵀ G(P_AO) C_occ]_oo′
/// X_ab  = Y^vv_ab + Y^vv_ba + ½ (ε_a + ε_b) P_ab
/// X_ai  = X_ia = 2 Y^ov_ia + ε_i z_ai
/// W = 2 C_occ diag(ε_occ) C_occᵀ + C X Cᵀ
/// ```
///
/// P the relaxed density, the correction to the SCF's D with the factor
/// 1: P⁰, the Lagrangian's, plus z's block. `G(P_AO)` is at the relaxed
/// density, the Lagrangian's `G(P⁰_AO)` plus one J/K call over z's block.
/// W is the total, the HF gradient's energy-weighted density in its first
/// term.
pub struct Mp2ResponseOutput {
    z: HeapBuf<f64>,
    p_mo: HeapBuf<f64>,
    p_ao: HeapBuf<f64>,
    w_ao: HeapBuf<f64>,
    g_ao: HeapBuf<f64>,
    residual: f64,
    sweeps: usize,
    fp32_sweeps: usize,
}

impl Mp2ResponseOutput {
    /// z, `n_vir × n_occ` column-major over every occupied orbital, the
    /// frozen ones first: `z_ai` at `a + n_vir i`.
    #[must_use]
    pub fn z(&self) -> &[f64] {
        &self.z
    }

    /// The relaxed density P in the MO basis, `n_mo × n_mo` column-major,
    /// symmetric, the orbitals in the SCF's order: P⁰'s occupied block
    /// (the frozen-active block in it), P_ab, and z in the two
    /// occupied-virtual blocks. `½ D_rel` in the MO basis is this plus 1
    /// on each occupied diagonal element.
    #[must_use]
    pub fn p_mo(&self) -> &[f64] {
        &self.p_mo
    }

    /// `P_AO = C P Cᵀ`, the relaxed density's correction to D, `n_ao ×
    /// n_ao` column-major, symmetric: `D_rel = D + P_AO`.
    #[must_use]
    pub fn p_ao(&self) -> &[f64] {
        &self.p_ao
    }

    /// W, the energy-weighted density in the AO basis, the SCF's part
    /// included, `n_ao × n_ao` column-major, symmetric.
    #[must_use]
    pub fn w_ao(&self) -> &[f64] {
        &self.w_ao
    }

    /// `G(P_AO) = J − ½ K` at the relaxed density's correction, `n_ao ×
    /// n_ao` column-major, symmetric: the Lagrangian's `G(P⁰_AO)` plus z's
    /// block's, which W's occupied block reads. Kept when the plan has
    /// `mp2_hessian_response` (`docs/mp2_hessian.md`, "The Hessian");
    /// empty otherwise.
    #[must_use]
    pub fn g_ao(&self) -> &[f64] {
        &self.g_ao
    }

    /// The true residual `‖M z − ℓ‖`, at or under `[mp2_response]
    /// tolerance` up to the recurrence's drift.
    #[must_use]
    pub fn residual(&self) -> f64 {
        self.residual
    }

    /// The sweeps the solve took.
    #[must_use]
    pub fn sweeps(&self) -> usize {
        self.sweeps
    }

    /// The sweeps whose J/K call was fp32, before the solve's restart
    /// (`docs/mp2_gradient.md`, "The Z-vector"): none without `[eri]
    /// fp32_copy`, and none on a load.
    #[must_use]
    pub fn fp32_sweeps(&self) -> usize {
        self.fp32_sweeps
    }
}

/// The sweeps the Z-vector's solve is allowed, `[scf.response]
/// max_iterations`' default: the system is the CPHF's, at one column.
const MAX_SWEEPS: usize = 100;

/// `mp2_response.json`'s name.
const RESPONSE_RECORD: &str = "mp2_response.json";
/// z's file, `n_vir × n_occ`.
const Z_FILE: &str = "mp2_z_vector.npy";
/// P_AO's file, `n_ao × n_ao`.
const RELAXED_FILE: &str = "mp2_relaxed_density.npy";
/// W's file, `n_ao × n_ao`.
const W_FILE: &str = "mp2_energy_weighted_density.npy";

/// The fields of `mp2_response.json`, which a load reads: the solve's
/// record.
#[derive(Deserialize)]
struct ResponseRecord {
    residual: f64,
    sweeps: usize,
}

impl Step<MainBus> for Mp2ResponseStep {
    const NAME: &'static str = "mp2_response";
    type Output = Mp2ResponseOutput;
    type Reads = (EriStep, ScfStep, Mp2DensityStep, Mp2LagrangianStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<Mp2ResponseOutput> {
        &bus.mp2_response
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// On the heap z, the relaxed density in the MO and the AO basis, and
    /// W. On gpu0 the CPHF's system at one column and the assembly's
    /// scratch (`ResponseTenants`). The manager's lock and every GPU's,
    /// as any reader of the manager: each sweep's J/K call is over one
    /// shared-factor density, which the manager's least holds.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[mp2]` or no `[eri]`. `Unsupported` for an
    /// `n_ao²` past a 32-bit index.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Mp2ResponseOutput> {
        orbitals_of::<Self>(shared)?;
        aux_basis::<Self>(shared)?;
        let (n, o) = (shared.dims.n_ao, shared.dims.n_beta);
        let keeps_g = crate::steps::mp2::hessian::planned(&shared.config);
        // What `Cphf::new` and the gemms take as 32-bit extents.
        dim::<Self>(n.saturating_mul(n))?;
        let t = response_tenants(n, o);
        budget.scratch(GPU0, Kind::Device, t.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.pinned.bytes());
        lock_eri_and_every_gpu(budget);
        Ok(Mp2ResponseOutput {
            z: budget.heap((n - o) * o),
            p_mo: budget.heap(n * n),
            p_ao: budget.heap(n * n),
            w_ao: budget.heap(n * n),
            g_ao: budget.heap(if keeps_g { n * n } else { 0 }),
            residual: f64::NAN,
            sweeps: 0,
            fp32_sweeps: 0,
        })
    }

    /// [`x_without_z`] on the host; `M z = ℓ` from zero through the CPHF's
    /// system (`Cphf`), to `[mp2_response] tolerance` within 100 sweeps,
    /// `[scf.response] max_iterations`' default; one more J/K call over z's
    /// block, the left factor `C_vir z` against C_occ; then
    /// [`relaxed_densities`] on gpu0 with no read between. z, P_AO and W
    /// are read once after the last enqueue.
    ///
    /// # Errors
    /// The solve's (`Cphf`'s system's): `MaxIterationsExceeded`, and
    /// `Divergence` for an unstable reference; the manager's,
    /// [`relaxed_densities`]', a gemm's or a copy's failure; the wrapper names the step.
    fn compute(
        out: &mut Mp2ResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let dims = &shared.dims;
        let (frozen, _, v) = orbitals_of::<Self>(shared)?;
        let (n, o) = (dims.n_ao, dims.n_beta);
        let density = view.read(Mp2DensityStep);
        let lagrangian = view.read(Mp2LagrangianStep);
        let (p_occupied, p_ab) = (lagrangian.p_occupied(), density.p_ab());
        let tolerance = shared.options::<Self>().tolerance;
        let scf = view.read(ScfStep);
        let manager = view.read(EriStep);
        let manager = manager.fitted()?;
        let c_device = scf.c_device();
        let (c_o, c_v) = (part(c_device, 0, n * o), part(c_device, n * o, n * v));

        let t = response_tenants(n, o);
        let host = host_ends(
            scratch,
            t.up,
            Counts { n, o, frozen },
            &scf,
            &lagrangian,
            p_ab,
        );
        let extents = Extents {
            n: dim::<Self>(n)?,
            o: dim::<Self>(o)?,
            v: dim::<Self>(v)?,
        };
        let mut body = Body::up(held, scratch, t.cphf, t.ends, host, scf.epsilon())?;
        let mut weights = [0.0; 2];
        OrbitalHessian::weights(&mut weights, 1);
        let orbitals = Orbitals {
            c: c_device,
            occupied: c_o,
            virtuals: c_v,
            weights: &weights,
        };
        // The Z-vector's sweeps, each a J/K call of the manager's.
        let stage = scope!("solve");
        let fp32 = shared.options::<EriStep>().fp32_copy;
        (out.sweeps, out.fp32_sweeps) = body.system.solve(
            held,
            fb_scf::Fit {
                manager,
                dims: &dims.eri,
                basis: &shared.basis,
            },
            fb_scf::Orbitals {
                c_o,
                c_v,
                weights: &weights,
            },
            fb_scf::Columns {
                b: &body.ends.l,
                x: &mut body.ends.z,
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
        // z's block's J/K call, P_AO and W, read once at the end.
        let stage = scope!("assembly");
        body.assemble(held, manager, shared, &orbitals, extents)?;
        let host = body.down(held, scratch, t.down)?;
        drop(stage);
        if !out.g_ao.is_empty() {
            for ((g, p0), z) in out
                .g_ao
                .iter_mut()
                .zip(lagrangian.g_ao())
                .zip(host.g_z.iter())
            {
                *g = p0 + z;
            }
        }
        out.z.copy_from_slice(&host.z);
        out.p_ao.copy_from_slice(&host.p_ao);
        out.w_ao.copy_from_slice(&host.w_ao);
        relaxed_mo(n, o, Unrelaxed { p_occupied, p_ab }, &out.z, &mut out.p_mo);
        Ok(())
    }

    /// The files read, then the relaxed density in the MO basis formed
    /// from z and the blocks `mp2_lagrangian` and `mp2_density` hold
    /// ([`relaxed_mo`]), as a run forms it; G(P_AO) is in no file.
    fn load(
        out: &mut Mp2ResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)?;
        let (n, o) = (view.shared().dims.n_ao, view.shared().dims.n_beta);
        let (lagrangian, density) = (view.read(Mp2LagrangianStep), view.read(Mp2DensityStep));
        let (p_occupied, p_ab) = (lagrangian.p_occupied(), density.p_ab());
        relaxed_mo(n, o, Unrelaxed { p_occupied, p_ab }, &out.z, &mut out.p_mo);
        Ok(())
    }

    fn write(
        out: &Mp2ResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `mp2_response.json` and the three arrays' files (the module doc's
/// "Their files").
///
/// The solve's sweeps, its true residual and z's largest element.
impl Entry for Mp2ResponseStep {
    type Options = crate::Mp2ResponseTable;
    fn files(_: &Config, dims: &Dims) -> Vec<File<Mp2ResponseOutput>> {
        let (n, o) = (dims.n_ao, dims.n_beta);
        let z: HostArray<Mp2ResponseOutput> = (|out| &out.z, |out| &mut out.z);
        let p_ao: HostArray<Mp2ResponseOutput> = (|out| &out.p_ao, |out| &mut out.p_ao);
        let w_ao: HostArray<Mp2ResponseOutput> = (|out| &out.w_ao, |out| &mut out.w_ao);
        Vec::from([
            File::<Mp2ResponseOutput>::record(
                RESPONSE_RECORD,
                |out, _| json!({ "residual": out.residual, "sweeps": out.sweeps }),
                |out, _, record| {
                    let r: ResponseRecord = read_back::<Self, _>(RESPONSE_RECORD, record)?;
                    (out.residual, out.sweeps) = (r.residual, r.sweeps);
                    Ok(())
                },
            ),
            File::host(Z_FILE, Vec::from([n - o, o]), false, z),
            File::host(RELAXED_FILE, Vec::from([n, n]), false, p_ao),
            File::host(W_FILE, Vec::from([n, n]), false, w_ao),
        ])
    }

    fn lines(out: &Mp2ResponseOutput, _: &Shared) -> Vec<String> {
        let largest = fb_core::primitives::max_abs(&out.z);
        Vec::from([format!(
            "mp2_response: the Z-vector in {} sweeps ({} fp32), true residual {:.2e}; max |z| = \
             {largest:.6e}",
            out.sweeps, out.fp32_sweeps, out.residual
        )])
    }
}
