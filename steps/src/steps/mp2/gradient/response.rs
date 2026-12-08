//! The `mp2_response` step (`docs/mp2_gradient.md`, "Steps"): the
//! Z-vector's solve through the CPHF's system (`Cphf`) and one more J/K
//! pass over z's block, its `Output` z, the relaxed density and the
//! energy-weighted density.
//!
//! **Their files** (the parent's "Their files"): `mp2_z_vector.npy`, z,
//! `n_vir × n_occ`; `mp2_relaxed_density.npy`, P_AO, and
//! `mp2_energy_weighted_density.npy`, W, `n_ao × n_ao` each; and
//! `mp2_response.json`, `residual` and `sweeps`, which a load reads.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Layout, Lease, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_mp2::{relaxed_densities, x_without_z};
use fb_scf::{Cphf, OrbitalHessian};
use serde::Deserialize;
use serde_json::json;

use super::{Mp2DensityStep, Mp2LagrangianStep, dim, orbitals_of, write_files};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::eri::EriStep;
use crate::steps::mp2::Mp2Step;
use crate::steps::scf::ScfStep;
use crate::steps::{
    Files, GPU0, OP_N, Report, aux_basis, lock_eri_and_every_gpu, read_file, read_record, table,
};
use crate::write::write_json;

/// The `mp2_response` step: all-GPU under the manager's lock, its work on
/// gpu0, reading the manager, the SCF, the density phase's `Output` and
/// the Lagrangian's.
#[derive(Clone, Copy)]
pub struct Mp2ResponseStep;

/// The orbital relaxation of the DF-MP2 gradient and the two densities it
/// contracts (`docs/mp2_gradient.md`, "The Z-vector", "The
/// energy-weighted density"). z solves the CPHF's system at the
/// Lagrangian, one column from zero:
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
/// density, the Lagrangian's `G(P⁰_AO)` plus one J/K pass over z's block.
/// W is the total, the HF gradient's energy-weighted density in its first
/// term.
pub struct Mp2ResponseOutput {
    z: HeapSlab<f64>,
    p_mo: HeapSlab<f64>,
    p_ao: HeapSlab<f64>,
    w_ao: HeapSlab<f64>,
    g_ao: HeapSlab<f64>,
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

    /// The true residual `‖M z − ℓ‖`, at or under `[mp2]
    /// response_tolerance` up to the recurrence's drift.
    #[must_use]
    pub fn residual(&self) -> f64 {
        self.residual
    }

    /// The sweeps the solve took.
    #[must_use]
    pub fn sweeps(&self) -> usize {
        self.sweeps
    }

    /// The sweeps whose J/K pass was fp32, before the solve's restart
    /// (`docs/mp2_gradient.md`, "The Z-vector"): none without `[eri]
    /// fp32_copy`, and none on a load.
    #[must_use]
    pub fn fp32_sweeps(&self) -> usize {
        self.fp32_sweeps
    }
}

/// The sweeps the Z-vector's solve is allowed, `[hessian]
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

/// `mp2_response`'s array files at `dims`, each its name and its shape:
/// z, P_AO and W.
fn response_files(dims: &Dims) -> [(&'static str, Vec<usize>); 3] {
    let (n, o) = (dims.n_ao, dims.n_beta);
    [
        (Z_FILE, Vec::from([n - o, o])),
        (RELAXED_FILE, Vec::from([n, n])),
        (W_FILE, Vec::from([n, n])),
    ]
}

/// `mp2_response`'s files written at its end, when it writes: the three
/// arrays and the record. Nothing with `output` unset.
///
/// # Errors
/// `Io`, naming the file that cannot be written.
fn write_response(out: &Mp2ResponseOutput, shared: &Shared) -> Status {
    let config = &shared.config;
    let Some(dir) = config
        .output
        .as_ref()
        .filter(|_| config.writes(Mp2ResponseStep::NAME))
    else {
        return Ok(());
    };
    let [z, p_ao, w_ao] = response_files(&shared.dims);
    write_files::<Mp2ResponseStep>(
        shared,
        &[
            (z.0, z.1, &out.z),
            (p_ao.0, p_ao.1, &out.p_ao),
            (w_ao.0, w_ao.1, &out.w_ao),
        ],
    )?;
    write_json(
        &dir.join(RESPONSE_RECORD),
        &json!({ "residual": out.residual, "sweeps": out.sweeps }),
    )
}

/// The relaxed density in the MO basis into `into`, `n × n`: P⁰'s
/// occupied block `p_occupied`, `o × o`, the virtual one `p_ab`, and `z`,
/// `n_vir × o`, in the two blocks between them.
fn relaxed_mo(n: usize, o: usize, p_occupied: &[f64], p_ab: &[f64], z: &[f64], into: &mut [f64]) {
    let v = n - o;
    into.fill(0.0);
    for p in 0..o {
        into[n * p..n * p + o].copy_from_slice(&p_occupied[o * p..o * (p + 1)]);
        for b in 0..v {
            let element = z[b + v * p];
            into[o + b + n * p] = element;
            into[p + n * (o + b)] = element;
        }
    }
    for b in 0..v {
        into[n * (o + b) + o..n * (o + b + 1)].copy_from_slice(&p_ab[v * b..v * (b + 1)]);
    }
}

/// `mp2_response`'s scratch on gpu0, one layout for `mem_budget`'s
/// declaration and `run`'s carving: the CPHF's system at one column
/// ([`Cphf::new`]); then ℓ and z, P_AO, `G(P⁰_AO)`, X's part that holds no
/// z, `C X`, W, `C_occ diag(ε)`, `C_occᵀ G C_occ` and `C_occ` times it on
/// the device; pinned, the host ends of the five that go up and the three
/// that come down.
struct ResponseTenants {
    device: Layout,
    pinned: Layout,
    cphf: Cphf,
    l: Span<f64>,
    z: Span<f64>,
    p_ao: Span<f64>,
    g_ao: Span<f64>,
    x_mo: Span<f64>,
    half: Span<f64>,
    w_ao: Span<f64>,
    c_eps: Span<f64>,
    g_oo: Span<f64>,
    c_g: Span<f64>,
    h_l: Span<f64>,
    h_p0: Span<f64>,
    h_g_ao: Span<f64>,
    h_x_mo: Span<f64>,
    h_c_eps: Span<f64>,
    h_z: Span<f64>,
    h_p_ao: Span<f64>,
    h_w_ao: Span<f64>,
    h_g_z: Span<f64>,
}

/// The layout at `n` AOs and `o` occupied orbitals, frozen and active:
/// [`Cphf::new`]'s contracts are its own.
fn response_tenants(n: usize, o: usize) -> ResponseTenants {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let vo = (n - o) * o;
    ResponseTenants {
        cphf: Cphf::new(&mut device, &mut pinned, (n, o), 1),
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
        h_l: pinned.span(vo),
        h_p0: pinned.span(n * n),
        h_g_ao: pinned.span(n * n),
        h_x_mo: pinned.span(n * n),
        h_c_eps: pinned.span(n * o),
        h_z: pinned.span(vo),
        h_p_ao: pinned.span(n * n),
        h_w_ao: pinned.span(n * n),
        h_g_z: pinned.span(n * n),
        device,
        pinned,
    }
}

impl Step<MainBus> for Mp2ResponseStep {
    const NAME: &'static str = "mp2_response";
    type Output = Mp2ResponseOutput;
    type Reads = (EriStep, ScfStep, Mp2DensityStep, Mp2LagrangianStep);

    fn slot(bus: &MainBus) -> &Slot<Mp2ResponseOutput> {
        &bus.mp2_response
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// On the heap z, the relaxed density in the MO and the AO basis, and
    /// W. On gpu0 the CPHF's system at one column and the assembly's
    /// scratch (`ResponseTenants`). The manager's lock and every GPU's,
    /// as any reader of the manager: each sweep's J/K pass is over one
    /// shared-factor density, which the manager's least holds.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[mp2]` or no `[eri]`, and for a load whose
    /// `mp2_response.json` is not the record. `Unsupported` for an
    /// `n_ao²` past a 32-bit index.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Mp2ResponseOutput> {
        orbitals_of::<Self>(shared)?;
        aux_basis::<Self>(shared)?;
        if shared.config.loads(Self::NAME) {
            read_record::<Self, ResponseRecord>(shared, RESPONSE_RECORD)?;
        }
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
    /// system (`Cphf`), to `[mp2] response_tolerance` within 100 sweeps,
    /// `[hessian] max_iterations`' default; one more J/K pass over z's
    /// block, the left factor `C_vir z` against C_occ; then
    /// [`relaxed_densities`] on gpu0 with no read between. z, P_AO and W
    /// are read once after the last enqueue. Or, loading, the step's
    /// files in its place.
    ///
    /// # Errors
    /// The solve's (`Cphf`'s system's):
    /// `MaxIterationsExceeded`, and `Divergence` for an unstable
    /// reference; the manager's, [`relaxed_densities`]', a gemm's or a
    /// copy's failure; the wrapper names the step. A file's `Io`.
    fn run(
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
        if shared.loads(Self::NAME) {
            let [z, p_ao, w_ao] = response_files(dims);
            read_file::<Self>(shared, z.0, &z.1, &mut out.z)?;
            read_file::<Self>(shared, p_ao.0, &p_ao.1, &mut out.p_ao)?;
            read_file::<Self>(shared, w_ao.0, &w_ao.1, &mut out.w_ao)?;
            let record = read_record::<Self, ResponseRecord>(shared, RESPONSE_RECORD)?;
            (out.residual, out.sweeps) = (record.residual, record.sweeps);
            relaxed_mo(n, o, p_occupied, p_ab, &out.z, &mut out.p_mo);
            return write_response(out, shared);
        }
        let options = table::<Mp2Step, _>(shared.config.mp2.as_ref())?;
        let scf = view.read(ScfStep);
        let manager = view.read(EriStep);
        let manager = manager.fitted()?;
        let (c, eps) = (scf.c(), scf.epsilon());
        let c_device = scf.c_device();
        let (c_o, c_v) = (part(c_device, 0, n * o), part(c_device, n * o, n * v));
        let (y_oo, y_ov, y_vv) = (lagrangian.y_oo(), lagrangian.y_ov(), lagrangian.y_vv());

        let t = response_tenants(n, o);
        // ℓ, P⁰_AO and G(P⁰_AO), as the Lagrangian left them.
        let mut h_l = scratch.pinned(GPU0, t.h_l);
        h_l.copy_from_slice(lagrangian.lagrangian());
        let mut h_p0 = scratch.pinned(GPU0, t.h_p0);
        h_p0.copy_from_slice(lagrangian.p_ao());
        let mut h_g_ao = scratch.pinned(GPU0, t.h_g_ao);
        h_g_ao.copy_from_slice(lagrangian.g_ao());
        // X's part that holds no z, and C_occ diag(ε_occ).
        let mut h_x_mo = scratch.pinned(GPU0, t.h_x_mo);
        let mut h_c_eps = scratch.pinned(GPU0, t.h_c_eps);
        x_without_z(
            (n, o, frozen),
            (c, eps),
            (p_occupied, p_ab),
            (y_oo, y_ov, y_vv),
            &mut h_x_mo,
            &mut h_c_eps,
        );
        let (dn, d_occ, d_vir) = (dim::<Self>(n)?, dim::<Self>(o)?, dim::<Self>(v)?);
        let mut l = scratch.device(GPU0, t.l);
        let mut z = scratch.device(GPU0, t.z);
        let mut p_ao = scratch.device(GPU0, t.p_ao);
        let mut g_ao = scratch.device(GPU0, t.g_ao);
        let mut x_mo = scratch.device(GPU0, t.x_mo);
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
            drop(stream.upload(&mut p_ao, h_p0)?);
            drop(stream.upload(&mut g_ao, h_g_ao)?);
            drop(stream.upload(&mut x_mo, h_x_mo)?);
            drop(stream.upload(&mut c_eps, h_c_eps)?);
            t.cphf.carve(scratch, gpu, eps)?
        };
        let mut weights = [0.0; 2];
        OrbitalHessian::weights(&mut weights, 1);
        let orbitals = (c_o, c_v, &weights[..]);
        // The Z-vector's sweeps, each a J/K pass of the manager's.
        let stage = scope!("solve");
        let fp32 = shared.config.eri.as_ref().is_some_and(|e| e.fp32_copy);
        (out.sweeps, out.fp32_sweeps) = system.solve(
            held,
            Self::NAME,
            (manager, &dims.eri, &shared.basis),
            orbitals,
            (&l, &mut z),
            (options.response_tolerance, MAX_SWEEPS, fp32),
            std::slice::from_mut(&mut out.residual),
        )?;
        stage.end([held.gpu(GPU0).stream()])?;
        // z's block's J/K pass, P_AO and W, read once at the end.
        let stage = scope!("assembly");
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
            &z,
            d_vir,
            0.0,
            &mut system.left,
            dn,
        )?;
        system.two_electron(held, (manager, &dims.eri, &shared.basis), orbitals, 1)?;
        let gpu = held.gpu(GPU0);
        relaxed_densities(
            gpu,
            Self::NAME,
            (n, o),
            c_device,
            (&system.left, &system.sums[0]),
            (&x_mo, &c_eps, &g_ao),
            (&mut p_ao, &mut w_ao),
            (&mut half, &mut system.half, &mut g_oo, &mut c_g),
        )?;
        let stream = gpu.stream();
        let read = stream
            .download(scratch.pinned(GPU0, t.h_z), &z)?
            .join(stream.download(scratch.pinned(GPU0, t.h_p_ao), &p_ao)?)?
            .join(stream.download(scratch.pinned(GPU0, t.h_w_ao), &w_ao)?)?
            .join(stream.download(scratch.pinned(GPU0, t.h_g_z), &system.sums[0])?)?;
        #[allow(
            clippy::disallowed_methods,
            reason = "the mp2_response step reads z, the relaxed density and W on the host, its Output, after its last enqueue (docs/gpu_layer.md, \"The runtime\")"
        )]
        let (((h_z, h_p_ao), h_w_ao), h_g_z) = read.sync()?;
        drop(stage);
        if !out.g_ao.is_empty() {
            for ((g, p0), z) in out.g_ao.iter_mut().zip(lagrangian.g_ao()).zip(h_g_z.iter()) {
                *g = p0 + z;
            }
        }
        out.z.copy_from_slice(&h_z);
        out.p_ao.copy_from_slice(&h_p_ao);
        out.w_ao.copy_from_slice(&h_w_ao);
        relaxed_mo(n, o, p_occupied, p_ab, &out.z, &mut out.p_mo);
        write_response(out, shared)
    }
}

/// `mp2_response.json` and the three arrays' files (the module doc's
/// "Their files").
impl Files for Mp2ResponseStep {
    fn files(_: &Config, dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        let mut files = Vec::from([(RESPONSE_RECORD, Vec::new())]);
        files.extend(response_files(dims));
        files
    }
}

/// The solve's sweeps, its true residual and z's largest element.
impl Report for Mp2ResponseStep {
    const STEP: Self = Mp2ResponseStep;

    fn lines(out: &Mp2ResponseOutput, _: &Shared) -> Vec<String> {
        let largest = out.z.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        Vec::from([format!(
            "mp2_response: the Z-vector in {} sweeps ({} fp32), true residual {:.2e}; max |z| = \
             {largest:.6e}",
            out.sweeps, out.fp32_sweeps, out.residual
        )])
    }
}
