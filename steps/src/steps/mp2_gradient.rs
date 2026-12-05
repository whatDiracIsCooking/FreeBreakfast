//! The closed-shell DF-MP2 gradient's steps after `mp2_pairs`
//! (`docs/mp2_gradient.md`, "Steps"): `mp2_density`, `fb-mp2`'s density
//! phase over B_ia, its occupied blocks dealt across every GPU, its
//! `Output` Γ_ia on the host heap and the unrelaxed density's two blocks;
//! `mp2_lagrangian`, Γ against AO B in the manager's two passes, the
//! four projections, the frozen-active block and one J/K pass over the
//! unrelaxed density, its `Output` the Z-vector's right-hand side and what
//! the relaxed and the energy-weighted densities are formed from; and
//! `mp2_response`, the Z-vector's solve through the CPHF's system
//! (`Cphf`) and one more J/K pass over z's block, its `Output` z, the
//! relaxed density and the energy-weighted density.
//!
//! No `calculation` plans them yet: a caller adds them to its `Dag`, and
//! sets `[mp2_lagrangian]`, the table that tells `eri` its passes are
//! planned.
//!
//! **Their files** (`docs/step_files.md`, "Files"), off by default, each
//! written at the step's end when it writes, under a temporary name then
//! renamed, and read in place of the work by its load, which writes the
//! bytes it read; every array float64 in Fortran order, the slab's bytes
//! as they are:
//!
//! - `mp2_density`: `mp2_gamma.npy`, Γ_ia, `n_aux × n_vir × n_act`;
//!   `mp2_density_occupied.npy`, P_ij, `n_act × n_act`; and
//!   `mp2_density_virtual.npy`, P_ab, `n_vir × n_vir`.
//! - `mp2_lagrangian`: `mp2_lagrangian.npy`, ℓ, `n_vir × n_occ`;
//!   `mp2_unrelaxed_occupied.npy`, P⁰'s occupied block, `n_occ × n_occ`;
//!   `mp2_unrelaxed_density.npy`, P⁰_AO, and `mp2_unrelaxed_response.npy`,
//!   `G(P⁰_AO)`, `n_ao × n_ao` each; `mp2_y_oo.npy`, `n_occ × n_act`;
//!   `mp2_y_ov.npy`, `n_occ × n_vir`; and `mp2_y_vv.npy`, `n_vir × n_vir`.
//! - `mp2_response`: `mp2_z_vector.npy`, z, `n_vir × n_occ`;
//!   `mp2_relaxed_density.npy`, P_AO, and
//!   `mp2_energy_weighted_density.npy`, W, `n_ao × n_ao` each; and
//!   `mp2_response.json`, `residual` and `sweeps`, which a load reads.
//!
//! [`EriManager`]: crate::EriManager

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Layout, Lease, LockId, Span};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View, fan_out};
use fb_integrals::df_eri::{Density, EriManager, JkSum};
use fb_mp2::DensityPhase;
use fb_scf::OrbitalHessian;
use serde::Deserialize;
use serde_json::json;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::cphf::Cphf;
use crate::steps::eri::EriStep;
use crate::steps::mp2::{Mp2PairsStep, Mp2Step, orbitals};
use crate::steps::scf::ScfStep;
use crate::steps::{
    Files, GPU0, OP_N, OP_T, Report, aux_basis, lock_eri_and_every_gpu, read_file, table,
    write_file,
};
use crate::write::write_json;

/// Whether `config` plans the Lagrangian's passes over the ERI buffer, so
/// the `eri` step makes it at their least ([`EriManager::lambda_least`]):
/// `[mp2_lagrangian]` is set. A stand-in for `calculation =
/// "mp2_gradient"`, which plans the chain once its last steps are built.
pub(crate) fn planned(config: &Config) -> bool {
    config.mp2.is_some() && config.mp2_lagrangian.is_some()
}

/// The Lagrangian's two calls of [`EriManager::lambda`] at `n_act` active
/// occupied orbitals and `n_vir` virtuals, each `(n_r, n_l)`: Λ°, Γ's
/// virtual index back-transformed, and Λᵛ, its occupied one.
pub(crate) fn passes(n_act: usize, n_vir: usize) -> [(usize, usize); 2] {
    [(n_vir, n_act), (n_act, n_vir)]
}

/// The frozen, the active occupied and the virtual orbitals of step `S`'s
/// plan ([`orbitals`]).
///
/// # Errors
/// `InvalidConfig` with no `[mp2]`.
fn orbitals_of<S: Step<MainBus>>(shared: &Shared) -> Result<(usize, usize, usize)> {
    orbitals(&shared.config, &shared.dims)
        .ok_or_else(|| Error::config(format!("the {} step runs with [mp2]", S::NAME)))
}

/// The doubles of a slab laid out as B_ia, `n_aux × n_act × n_vir`, when
/// `copies` of it fit the host cap together: `what`, a step's own, beside
/// the ones the plan holds before it, B_ia the first. There is no
/// disk-backed slab.
///
/// # Errors
/// `Unsupported`, naming `what`, its bytes, the copies and the cap's
/// bytes, so `--budget-only` says so before the SCF.
fn slab_len(shared: &Shared, (o, v): (usize, usize), copies: usize, what: &str) -> Result<usize> {
    let q = shared.dims.eri.n_aux;
    let len = q.checked_mul(o).and_then(|len| len.checked_mul(v));
    let bytes = len.and_then(|len| len.checked_mul(size_of::<f64>()));
    let all = bytes.and_then(|bytes| bytes.checked_mul(copies));
    match (len, all) {
        (Some(len), Some(all)) if all as u64 <= shared.host_cap => Ok(len),
        _ => Err(Error::unsupported(format!(
            "[mp2]: {what}, {q} aux functions × {o} occupied × {v} virtual orbitals, takes {} \
             bytes of the host heap, the {copies} slabs of that size the plan then holds past \
             the host cap's {}; it has no disk-backed slab",
            bytes.map_or_else(|| "more than a usize of".to_owned(), |b| b.to_string()),
            shared.host_cap
        ))),
    }
}

/// `step`'s `files` into `output` when it writes, at its end, each an
/// array of its shape.
///
/// # Errors
/// `Io`, naming the file that cannot be written.
fn write_files<S: Step<MainBus>>(shared: &Shared, files: &[(&str, Vec<usize>, &[f64])]) -> Status {
    files
        .iter()
        .try_for_each(|(file, shape, data)| write_file::<S>(shared, file, shape, data))
}

/// The `mp2_density` step: all-GPU, reading B_ia and the SCF's orbital
/// energies.
#[derive(Clone, Copy)]
pub struct Mp2DensityStep;

/// The amplitude half of the DF-MP2 gradient (`docs/mp2_gradient.md`,
/// "The amplitudes and the densities"): with `t = (ia|jb) / Δ` and
/// `T̃_ij^ab = 2 t_ij^ab − t_ij^ba` over the active occupied orbitals i, j
/// and the virtuals a, b,
///
/// ```text
/// Γ_Q,ia = Σ_jb T̃_ij^ab B_Q,jb
/// P_ij = −2 Σ_kab t_ik^ab T̃_jk^ab        P_ab = 2 Σ_ijc t_ij^ac T̃_ij^bc
/// ```
///
/// Γ unfitted, `Σ Γ B = E_corr` with the factor 1, and P_ij and P_ab the
/// unrelaxed density, the correction to the SCF's, `tr P_ij + tr P_ab = 0`.
pub struct Mp2DensityOutput {
    gamma: HeapSlab<f64>,
    p_ij: HeapSlab<f64>,
    p_ab: HeapSlab<f64>,
    /// Every block's two shares of the density, until they are added.
    shares: HeapSlab<f64>,
    phase: DensityPhase,
}

impl Mp2DensityOutput {
    /// Γ_ia, laid out as B_ia: `n_aux × n_vir × n_act` column-major,
    /// `Γ_Q,ia` at `Q + n_aux (a + n_vir i)`.
    #[must_use]
    pub fn gamma(&self) -> &[f64] {
        &self.gamma
    }

    /// P_ij, `n_act × n_act` column-major, symmetric, negative
    /// semidefinite.
    #[must_use]
    pub fn p_ij(&self) -> &[f64] {
        &self.p_ij
    }

    /// P_ab, `n_vir × n_vir` column-major, symmetric, positive
    /// semidefinite.
    #[must_use]
    pub fn p_ab(&self) -> &[f64] {
        &self.p_ab
    }

    /// The occupied orbitals a block of the phase holds, chosen within
    /// `[mp2] mem_per_gpu`.
    #[must_use]
    pub fn block_width(&self) -> usize {
        self.phase.width()
    }

    /// Whether B_ia is held whole on each GPU through the phase; otherwise
    /// two blocks of it are uploaded in turn.
    #[must_use]
    pub fn resident(&self) -> bool {
        self.phase.resident()
    }
}

/// Γ_ia's file, `n_aux × n_vir × n_act`.
const GAMMA_FILE: &str = "mp2_gamma.npy";
/// P_ij's file, `n_act × n_act`.
const P_IJ_FILE: &str = "mp2_density_occupied.npy";
/// P_ab's file, `n_vir × n_vir`.
const P_AB_FILE: &str = "mp2_density_virtual.npy";

/// `mp2_density`'s scratch on each GPU, the same on every one, one layout
/// for `mem_budget`'s declaration and `run`'s carving: the active orbital
/// energies and the phase's scratch on the device; pinned, the energies'
/// host end and the phase's staging and landing.
struct DensityTenants {
    device: Layout,
    pinned: Layout,
    /// The active occupied orbitals' energies, then the virtuals'.
    eps: Span<f64>,
    scratch: Span<f64>,
    h_eps: Span<f64>,
    staging: Span<f64>,
    landing: Span<f64>,
}

/// The layout at `o` active occupied orbitals and `v` virtuals.
fn density_tenants(phase: &DensityPhase, o: usize, v: usize) -> DensityTenants {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    DensityTenants {
        eps: device.span(o + v),
        scratch: device.span(phase.device_len()),
        h_eps: pinned.span(o + v),
        staging: pinned.span(phase.staging_len()),
        landing: pinned.span(phase.landing_len()),
        device,
        pinned,
    }
}

/// `mp2_density`'s files under `config`, each its name and its shape.
fn density_files(config: &Config, dims: &Dims) -> [(&'static str, Vec<usize>); 3] {
    let (_, o, v) = orbitals(config, dims).unwrap_or_default();
    [
        (GAMMA_FILE, Vec::from([dims.eri.n_aux, v, o])),
        (P_IJ_FILE, Vec::from([o, o])),
        (P_AB_FILE, Vec::from([v, v])),
    ]
}

/// `mp2_density`'s files written at its end, when it writes.
///
/// # Errors
/// `Io`, naming the file that cannot be written.
fn write_density(out: &Mp2DensityOutput, shared: &Shared) -> Status {
    let [gamma, p_ij, p_ab] = density_files(&shared.config, &shared.dims);
    write_files::<Mp2DensityStep>(
        shared,
        &[
            (gamma.0, gamma.1, &out.gamma),
            (p_ij.0, p_ij.1, &out.p_ij),
            (p_ab.0, p_ab.1, &out.p_ab),
        ],
    )
}

impl Step<MainBus> for Mp2DensityStep {
    const NAME: &'static str = "mp2_density";
    /// The ring stream a GPU's share of the phase moves B_ia's blocks up
    /// and a row's results down on.
    const STREAMS: usize = 1;
    type Output = Mp2DensityOutput;
    type Reads = (ScfStep, Mp2PairsStep);

    fn slot(bus: &MainBus) -> &Slot<Mp2DensityOutput> {
        &bus.mp2_density
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The density phase cut from `[mp2] mem_per_gpu`
    /// ([`DensityPhase::new`]), the one limit every GPU is granted, unset
    /// the larger of the default and the phase's least: on every GPU its
    /// device scratch, with the orbital energies beside it, and its pinned
    /// staging and landing; every GPU's lock. On the heap Γ_ia, charged
    /// whole, P_ij, P_ab and every block's share of the two.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[mp2]`, and for a set `[mp2] mem_per_gpu`
    /// under the phase's least ([`DensityPhase::least_bytes`]), naming the
    /// key and the bytes. `Unsupported` for a Γ_ia that with B_ia is past
    /// the host cap, naming its bytes and the cap's: there is no
    /// disk-backed slab.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Mp2DensityOutput> {
        let (_, o, v) = orbitals_of::<Self>(shared)?;
        let options = table::<crate::steps::mp2::Mp2Step, _>(shared.config.mp2.as_ref())?;
        let q = shared.dims.eri.n_aux;
        let least = DensityPhase::least_bytes(q, o, v);
        let limit = options
            .mem_per_gpu
            .unwrap_or(crate::DEFAULT_MEM_PER_GPU.max(least as u64));
        let grant = usize::try_from(limit).unwrap_or(usize::MAX);
        let phase = DensityPhase::new(q, o, v, grant).ok_or_else(|| {
            Error::config(format!(
                "[mp2] mem_per_gpu = {limit} holds no block of the density phase: one orbital's \
                 Γ and row and two orbitals' blocks of B_ia, of {o} occupied and {v} virtual \
                 orbitals over {q} aux functions, need {least} bytes"
            ))
        })?;
        // B_ia and Γ_ia, the two slabs the plan holds from here on.
        let len = slab_len(shared, (o, v), 2, "Γ_ia")?;
        let t = density_tenants(&phase, o, v);
        for gpu in 0..budget.gpus() {
            budget.scratch(gpu, Kind::Device, t.device.bytes());
            budget.scratch(gpu, Kind::Pinned, t.pinned.bytes());
        }
        budget.locks((0..budget.gpus()).map(LockId::Gpu));
        Ok(Mp2DensityOutput {
            gamma: budget.heap(len),
            p_ij: budget.heap(o * o),
            p_ab: budget.heap(v * v),
            shares: budget.heap(phase.blocks() * phase.shares_len()),
            phase,
        })
    }

    /// The density phase over B_ia at the SCF's orbital energies, its
    /// blocks dealt across the GPUs ([`DensityPhase::deal`]), each GPU's
    /// share enqueued on its thread of the fan-out
    /// ([`DensityPhase::run_share`]), which leaves each block's Γ in its
    /// part of the host's Γ; then the blocks' shares of P_ij and P_ab
    /// added in block order ([`DensityPhase::add`]), whatever the GPU
    /// count. Or, loading, the step's files in its place.
    ///
    /// # Errors
    /// A share's or a copy's failure, the first GPU's in GPU order;
    /// `InvalidConfig` with no device. A file's `Io`.
    fn run(
        out: &mut Mp2DensityOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let (frozen, o, v) = orbitals_of::<Self>(shared)?;
        if shared.loads(Self::NAME) {
            let [gamma, p_ij, p_ab] = density_files(&shared.config, &shared.dims);
            read_file::<Self>(shared, gamma.0, &gamma.1, &mut out.gamma)?;
            read_file::<Self>(shared, p_ij.0, &p_ij.1, &mut out.p_ij)?;
            read_file::<Self>(shared, p_ab.0, &p_ab.1, &mut out.p_ab)?;
            return write_density(out, shared);
        }
        if streams.gpus().is_empty() {
            return Err(Error::config("the mp2_density step runs on a device"));
        }
        let scf = view.read(ScfStep);
        let pairs = view.read(Mp2PairsStep);
        let b_ia = pairs.b();
        let eps_host = &scf.epsilon()[frozen..frozen + o + v];
        let phase = out.phase;
        let gpus = held.all_gpus();
        let n = gpus.len();
        // A GPU's resources, its ring stream and the host ends of its
        // blocks, in GPU order.
        let dealt = phase.deal(n, &mut out.gamma[..], &mut out.shares[..]);
        let work: Vec<_> = (gpus.into_iter().zip(streams.gpus()).zip(dealt)).collect();
        fan_out(work, |((gpu, its), mut blocks)| {
            let k = gpu.gpu();
            // The layout is every GPU's; a lease carves a span once.
            let t = density_tenants(&phase, o, v);
            let ring = (its.streams().first())
                .ok_or_else(|| Error::config("the mp2_density step has a ring stream a GPU"))?;
            // The active orbital energies, from the SCF's host copy; the
            // `Pending` is dropped, its pinned end a tenant of the lease.
            let mut staged = scratch.pinned(k, t.h_eps);
            staged.copy_from_slice(eps_host);
            let mut eps = scratch.device(k, t.eps);
            drop(gpu.stream().upload(&mut eps, staged)?);
            // Both pinned buffers come home, their last copies waited for
            // by the phase.
            phase.run_share(
                (k, n),
                gpu,
                ring,
                scratch.pinned(k, t.staging),
                scratch.pinned(k, t.landing),
                b_ia,
                &part(&eps, 0, o),
                &part(&eps, o, v),
                &mut scratch.device(k, t.scratch),
                &mut blocks,
            )?;
            Ok(())
        })?;
        // Every block's shares, laid out by block: the sum's order holds
        // no trace of the deal.
        phase.add(&out.shares, &mut out.p_ij, &mut out.p_ab);
        write_density(out, shared)
    }
}

/// `mp2_gamma.npy`, `mp2_density_occupied.npy` and
/// `mp2_density_virtual.npy` (the module doc's "Their files").
impl Files for Mp2DensityStep {
    fn files(config: &Config, dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        Vec::from(density_files(config, dims))
    }
}

/// The phase's blocks and the two traces.
impl Report for Mp2DensityStep {
    const STEP: Self = Mp2DensityStep;

    fn lines(out: &Mp2DensityOutput, shared: &Shared) -> Vec<String> {
        let (_, o, v) = orbitals(&shared.config, &shared.dims).unwrap_or_default();
        let trace = |p: &[f64], n: usize| (0..n).map(|i| p[i + n * i]).sum::<f64>();
        Vec::from([format!(
            "mp2_density: blocks of {} occupied, B_ia {}; tr P_ij = {:.12}, tr P_ab = {:.12}",
            out.block_width(),
            if out.resident() {
                "resident"
            } else {
                "streamed"
            },
            trace(&out.p_ij, o),
            trace(&out.p_ab, v)
        )])
    }
}

/// The `mp2_lagrangian` step: all-GPU under the manager's lock, reading
/// the manager, the SCF and the density phase's `Output`.
#[derive(Clone, Copy)]
pub struct Mp2LagrangianStep;

/// The Z-vector's right-hand side and what it is formed from
/// (`docs/mp2_gradient.md`, "The Lagrangian"). With Λ° and Λᵛ, Γ against
/// AO B with its virtual and its occupied index back-transformed, o any
/// occupied orbital, frozen or active, c a frozen one and i, j active:
///
/// ```text
/// Y^vo = C_virᵀ Λ°    Y^oo = C_occᵀ Λ°    Y^ov = C_occᵀ Λᵛ    Y^vv = C_virᵀ Λᵛ
/// P_cj = P_jc = 2 Y^oo_cj / (ε_j − ε_c)
/// ℓ_ai = −2 Y^vo_ai + 2 Y^ov_ia − 2 [C_virᵀ G(P⁰_AO) C_occ]_ai
/// ```
///
/// P⁰ the unrelaxed density with the frozen-active block added,
/// `P⁰_AO = C P⁰ Cᵀ` and `G = J − ½ K` over the fit. ℓ's frozen columns
/// have no Y^vo term.
pub struct Mp2LagrangianOutput {
    lagrangian: HeapSlab<f64>,
    p_occupied: HeapSlab<f64>,
    p_ao: HeapSlab<f64>,
    g_ao: HeapSlab<f64>,
    y_oo: HeapSlab<f64>,
    y_ov: HeapSlab<f64>,
    y_vv: HeapSlab<f64>,
    /// Y^vo, `n_vir × n_act`: ℓ's alone.
    y_vo: HeapSlab<f64>,
    /// Γ with its indices exchanged, `(Q, j, a)` at `Q + n_aux (j + n_act a)`,
    /// for Λᵛ's pass.
    gamma_t: HeapSlab<f64>,
    /// Λ°, `n_ao × n_act`.
    lambda_o: HeapSlab<f64>,
    /// Λᵛ, `n_ao × n_vir`.
    lambda_v: HeapSlab<f64>,
    /// The aux batches Λ° and Λᵛ ran at.
    widths: [usize; 2],
}

impl Mp2LagrangianOutput {
    /// ℓ, the Z-vector's right-hand side, `n_vir × n_occ` column-major
    /// over every occupied orbital, the frozen ones first: `ℓ_ai` at
    /// `a + n_vir i`.
    #[must_use]
    pub fn lagrangian(&self) -> &[f64] {
        &self.lagrangian
    }

    /// P⁰'s occupied block, `n_occ × n_occ` column-major over every
    /// occupied orbital, symmetric: P_ij among the active ones, the
    /// frozen-active block `P_cj`, and zero among the frozen ones. Its
    /// virtual block is `mp2_density`'s P_ab.
    #[must_use]
    pub fn p_occupied(&self) -> &[f64] {
        &self.p_occupied
    }

    /// `P⁰_AO = C P⁰ Cᵀ`, `n_ao × n_ao` column-major, symmetric.
    #[must_use]
    pub fn p_ao(&self) -> &[f64] {
        &self.p_ao
    }

    /// `G(P⁰_AO) = J − ½ K`, `n_ao × n_ao` column-major, symmetric.
    #[must_use]
    pub fn g_ao(&self) -> &[f64] {
        &self.g_ao
    }

    /// Y^oo, `n_occ × n_act` column-major: every occupied orbital's row,
    /// an active one's column.
    #[must_use]
    pub fn y_oo(&self) -> &[f64] {
        &self.y_oo
    }

    /// Y^ov, `n_occ × n_vir` column-major.
    #[must_use]
    pub fn y_ov(&self) -> &[f64] {
        &self.y_ov
    }

    /// Y^vv, `n_vir × n_vir` column-major, `Y^vv_ba` at `b + n_vir a`.
    #[must_use]
    pub fn y_vv(&self) -> &[f64] {
        &self.y_vv
    }

    /// The aux batches Λ° and Λᵛ ran at, in rows of B: a measurement.
    #[must_use]
    pub fn aux_batch_widths(&self) -> [usize; 2] {
        self.widths
    }
}

/// ℓ's file, `n_vir × n_occ`.
const LAGRANGIAN_FILE: &str = "mp2_lagrangian.npy";
/// P⁰'s occupied block's file, `n_occ × n_occ`.
const P_OCCUPIED_FILE: &str = "mp2_unrelaxed_occupied.npy";
/// P⁰_AO's file, `n_ao × n_ao`.
const P_AO_FILE: &str = "mp2_unrelaxed_density.npy";
/// `G(P⁰_AO)`'s file, `n_ao × n_ao`.
const G_AO_FILE: &str = "mp2_unrelaxed_response.npy";
/// Y^oo's file, `n_occ × n_act`.
const Y_OO_FILE: &str = "mp2_y_oo.npy";
/// Y^ov's file, `n_occ × n_vir`.
const Y_OV_FILE: &str = "mp2_y_ov.npy";
/// Y^vv's file, `n_vir × n_vir`.
const Y_VV_FILE: &str = "mp2_y_vv.npy";

/// `mp2_lagrangian`'s files under `config`, each its name and its shape,
/// in the order [`lagrangian_arrays`] hands the arrays out.
fn lagrangian_files(config: &Config, dims: &Dims) -> [(&'static str, Vec<usize>); 7] {
    let (_, a, v) = orbitals(config, dims).unwrap_or_default();
    let (n, o) = (dims.n_ao, dims.n_beta);
    [
        (LAGRANGIAN_FILE, Vec::from([v, o])),
        (P_OCCUPIED_FILE, Vec::from([o, o])),
        (P_AO_FILE, Vec::from([n, n])),
        (G_AO_FILE, Vec::from([n, n])),
        (Y_OO_FILE, Vec::from([o, a])),
        (Y_OV_FILE, Vec::from([o, v])),
        (Y_VV_FILE, Vec::from([v, v])),
    ]
}

/// The arrays of `out` its files hold, in [`lagrangian_files`]' order.
fn lagrangian_arrays(out: &mut Mp2LagrangianOutput) -> [&mut [f64]; 7] {
    [
        &mut out.lagrangian,
        &mut out.p_occupied,
        &mut out.p_ao,
        &mut out.g_ao,
        &mut out.y_oo,
        &mut out.y_ov,
        &mut out.y_vv,
    ]
}

/// `mp2_lagrangian`'s files written at its end, when it writes.
///
/// # Errors
/// `Io`, naming the file that cannot be written.
fn write_lagrangian(out: &mut Mp2LagrangianOutput, shared: &Shared) -> Status {
    let files = lagrangian_files(&shared.config, &shared.dims);
    (files.iter().zip(lagrangian_arrays(out))).try_for_each(|((file, shape), data)| {
        write_file::<Mp2LagrangianStep>(shared, file, shape, data)
    })
}

/// `mp2_lagrangian`'s scratch on gpu0, one layout for `mem_budget`'s
/// declaration and `run`'s carving: P⁰ in the MO basis, `C P⁰` (then
/// `G C_occ` in its head), P⁰_AO, `G(P⁰_AO)` and `C_virᵀ G C_occ` on the
/// device; pinned, P⁰'s host end and the last three's.
struct LagrangianTenants {
    device: Layout,
    pinned: Layout,
    p_mo: Span<f64>,
    half: Span<f64>,
    p_ao: Span<f64>,
    g_ao: Span<f64>,
    g_vo: Span<f64>,
    h_p_mo: Span<f64>,
    h_p_ao: Span<f64>,
    h_g_ao: Span<f64>,
    h_g_vo: Span<f64>,
}

/// The layout at `n` AOs and `o` occupied orbitals, frozen and active.
fn lagrangian_tenants(n: usize, o: usize) -> LagrangianTenants {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let vo = (n - o) * o;
    LagrangianTenants {
        p_mo: device.span(n * n),
        half: device.span(n * n),
        p_ao: device.span(n * n),
        g_ao: device.span(n * n),
        g_vo: device.span(vo),
        h_p_mo: pinned.span(n * n),
        h_p_ao: pinned.span(n * n),
        h_g_ao: pinned.span(n * n),
        h_g_vo: pinned.span(vo),
        device,
        pinned,
    }
}

/// `Cᵀ Λ` on the host: `out`, `p × l` column-major, from the `p` columns
/// of `c` and the `l` of `lambda`, each `n` long.
fn project(n: usize, c: &[f64], lambda: &[f64], out: &mut [f64]) {
    let p = c.len() / n;
    for (l, column) in lambda.chunks_exact(n).enumerate() {
        for (orbital, y) in c.chunks_exact(n).zip(&mut out[p * l..p * (l + 1)]) {
            *y = orbital.iter().zip(column).map(|(c, x)| c * x).sum();
        }
    }
}

/// A gemm's dimension in step `S`.
///
/// # Errors
/// `Unsupported` past an `i32`, naming the step.
fn dim<S: Step<MainBus>>(n: usize) -> Result<i32> {
    i32::try_from(n)
        .map_err(|_| Error::unsupported(format!("{}: {n} is past a gemm's dimension", S::NAME)))
}

impl Step<MainBus> for Mp2LagrangianStep {
    const NAME: &'static str = "mp2_lagrangian";
    type Output = Mp2LagrangianOutput;
    type Reads = (EriStep, ScfStep, Mp2DensityStep);

    fn slot(bus: &MainBus) -> &Slot<Mp2LagrangianOutput> {
        &bus.mp2_lagrangian
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// On the heap: Γ transposed, charged whole, Λ° and Λᵛ, the four Y,
    /// P⁰'s occupied block, P⁰_AO, `G(P⁰_AO)` and ℓ. On gpu0 the scratch
    /// of the back-transforms beside the J/K pass. The manager's lock and
    /// every GPU's, as any reader of the manager; the passes' batches are
    /// tenants of the ERI buffer, which the `eri` step makes at
    /// [`EriManager::lambda_least`], and the J/K pass's one
    /// dense density is what the manager's least holds.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[mp2]` or no `[eri]`. `Unsupported`:
    /// [`EriManager::lambda_fits`]'s for either pass, a set `[eri]
    /// mem_per_gpu` under its least; and a transposed Γ that with B_ia and
    /// Γ_ia is past the host cap, naming its bytes and the cap's.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Mp2LagrangianOutput> {
        let (_, a, v) = orbitals_of::<Self>(shared)?;
        aux_basis::<Self>(shared)?;
        let eri = table::<EriStep, _>(shared.config.eri.as_ref())?;
        let dims = &shared.dims;
        let (n, o) = (dims.n_ao, dims.n_beta);
        for blocks in passes(a, v) {
            EriManager::lambda_fits(&dims.eri, blocks, eri.mem_per_gpu)?;
        }
        // B_ia, Γ_ia and the transposed Γ.
        let len = slab_len(shared, (a, v), 3, "Γ_ia transposed")?;
        let t = lagrangian_tenants(n, o);
        budget.scratch(GPU0, Kind::Device, t.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.pinned.bytes());
        lock_eri_and_every_gpu(budget);
        Ok(Mp2LagrangianOutput {
            lagrangian: budget.heap(v * o),
            p_occupied: budget.heap(o * o),
            p_ao: budget.heap(n * n),
            g_ao: budget.heap(n * n),
            y_oo: budget.heap(o * a),
            y_ov: budget.heap(o * v),
            y_vv: budget.heap(v * v),
            y_vo: budget.heap(v * a),
            gamma_t: budget.heap(len),
            lambda_o: budget.heap(n * a),
            lambda_v: budget.heap(n * v),
            widths: [0; 2],
        })
    }

    /// Λ° from Γ as it lies and Λᵛ from its transposed host copy
    /// ([`EriManager::lambda`], which leaves each on the host); the four
    /// projections and the frozen-active block on the host; then on gpu0
    /// `P⁰_AO = C P⁰ Cᵀ`, one [`EriManager::build_jk`] over it as a dense
    /// density, and `C_virᵀ G C_occ`, read once after the last enqueue;
    /// and ℓ. Or, loading, the step's files in its place.
    ///
    /// # Errors
    /// The manager's ([`EriManager::lambda`], [`EriManager::build_jk`]), a
    /// gemm's or a copy's failure; the wrapper names the step. A file's
    /// `Io`.
    fn run(
        out: &mut Mp2LagrangianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let dims = &shared.dims;
        let (frozen, a, v) = orbitals_of::<Self>(shared)?;
        if shared.loads(Self::NAME) {
            let files = lagrangian_files(&shared.config, dims);
            for ((file, shape), data) in files.iter().zip(lagrangian_arrays(out)) {
                read_file::<Self>(shared, file, shape, data)?;
            }
            return write_lagrangian(out, shared);
        }
        let (n, o, q) = (dims.n_ao, dims.n_beta, dims.eri.n_aux);
        let scf = view.read(ScfStep);
        let density = view.read(Mp2DensityStep);
        let manager = view.read(EriStep);
        let manager = manager.fitted()?;
        let (c, eps) = (scf.c(), scf.epsilon());
        let c_device = scf.c_device();
        let gamma = density.gamma();

        // Γ with its indices exchanged, each (j, a) column where Λᵛ's pass
        // reads it.
        for i in 0..a {
            for b in 0..v {
                out.gamma_t[q * (i + a * b)..][..q].copy_from_slice(&gamma[q * (b + v * i)..][..q]);
            }
        }
        let [lambda_o, lambda_v] = passes(a, v);
        out.widths[0] = manager.lambda(
            &dims.eri,
            &shared.basis,
            held,
            (gamma, lambda_o.1),
            (part(c_device, n * o, n * v), lambda_o.0),
            &mut out.lambda_o[..],
        )?;
        out.widths[1] = manager.lambda(
            &dims.eri,
            &shared.basis,
            held,
            (&out.gamma_t[..], lambda_v.1),
            (part(c_device, n * frozen, n * a), lambda_v.0),
            &mut out.lambda_v[..],
        )?;

        // The four projections, from the SCF's host copy of C.
        let (c_occ, c_vir) = c[..n * n].split_at(n * o);
        project(n, c_occ, &out.lambda_o, &mut out.y_oo);
        project(n, c_vir, &out.lambda_o, &mut out.y_vo);
        project(n, c_occ, &out.lambda_v, &mut out.y_ov);
        project(n, c_vir, &out.lambda_v, &mut out.y_vv);

        // P⁰'s occupied block: P_ij among the active orbitals and the
        // frozen-active block from Y^oo's frozen rows.
        out.p_occupied.fill(0.0);
        for j in 0..a {
            for i in 0..a {
                out.p_occupied[frozen + i + o * (frozen + j)] = density.p_ij()[i + a * j];
            }
            for core in 0..frozen {
                let p = 2.0 * out.y_oo[core + o * j] / (eps[frozen + j] - eps[core]);
                out.p_occupied[core + o * (frozen + j)] = p;
                out.p_occupied[frozen + j + o * core] = p;
            }
        }

        // P⁰ in the MO basis, its two diagonal blocks, on its way up.
        let t = lagrangian_tenants(n, o);
        let mut staged = scratch.pinned(GPU0, t.h_p_mo);
        staged.fill(0.0);
        for p in 0..o {
            staged[n * p..n * p + o].copy_from_slice(&out.p_occupied[o * p..o * (p + 1)]);
        }
        for b in 0..v {
            staged[n * (o + b) + o..n * (o + b + 1)]
                .copy_from_slice(&density.p_ab()[v * b..v * (b + 1)]);
        }
        let (dn, d_occ, d_vir) = (dim::<Self>(n)?, dim::<Self>(o)?, dim::<Self>(v)?);
        let mut p_mo = scratch.device(GPU0, t.p_mo);
        let mut half = scratch.device(GPU0, t.half);
        let mut p_ao = scratch.device(GPU0, t.p_ao);
        let mut g_ao = scratch.device(GPU0, t.g_ao);
        let mut g_vo = scratch.device(GPU0, t.g_vo);
        {
            let gpu = held.gpu(GPU0);
            drop(gpu.stream().upload(&mut p_mo, staged)?);
            // P⁰_AO = (C P⁰) Cᵀ.
            gpu.gemm(
                OP_N, OP_N, dn, dn, dn, 1.0, c_device, dn, &p_mo, dn, 0.0, &mut half, dn,
            )?;
            gpu.gemm(
                OP_N, OP_T, dn, dn, dn, 1.0, &half, dn, c_device, dn, 0.0, &mut p_ao, dn,
            )?;
        }
        // G(P⁰_AO) = J − ½ K: one pass, one dense density.
        manager.build_jk(
            &dims.eri,
            &shared.basis,
            held,
            (&[Density::Dense(part(&p_ao, 0, n * n))], false),
            &mut [JkSum {
                j: &[1.0],
                k: &[-0.5],
                into: part_mut(&mut g_ao, 0, n * n),
            }],
        )?;
        let gpu = held.gpu(GPU0);
        // C_virᵀ (G C_occ), `n_vir × n_occ`.
        gpu.gemm(
            OP_N,
            OP_N,
            dn,
            d_occ,
            dn,
            1.0,
            &g_ao,
            dn,
            &part(c_device, 0, n * o),
            dn,
            0.0,
            &mut part_mut(&mut half, 0, n * o),
            dn,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            d_vir,
            d_occ,
            dn,
            1.0,
            &part(c_device, n * o, n * v),
            dn,
            &part(&half, 0, n * o),
            dn,
            0.0,
            &mut g_vo,
            d_vir,
        )?;
        let stream = gpu.stream();
        let read = stream
            .download(scratch.pinned(GPU0, t.h_p_ao), &p_ao)?
            .join(stream.download(scratch.pinned(GPU0, t.h_g_ao), &g_ao)?)?
            .join(stream.download(scratch.pinned(GPU0, t.h_g_vo), &g_vo)?)?;
        #[allow(
            clippy::disallowed_methods,
            reason = "the mp2_lagrangian step reads P⁰_AO, G and its virtual-occupied block on the host, to form ℓ and hold them for the response, after its last enqueue (docs/gpu_layer.md, \"The runtime\")"
        )]
        let ((h_p_ao, h_g_ao), h_g_vo) = read.sync()?;
        out.p_ao.copy_from_slice(&h_p_ao);
        out.g_ao.copy_from_slice(&h_g_ao);

        // ℓ: a frozen column has no Y^vo term.
        for i in 0..o {
            for b in 0..v {
                let three_index = if i < frozen {
                    0.0
                } else {
                    -2.0 * out.y_vo[b + v * (i - frozen)]
                };
                out.lagrangian[b + v * i] =
                    three_index + 2.0 * out.y_ov[i + o * b] - 2.0 * h_g_vo[b + v * i];
            }
        }
        write_lagrangian(out, shared)
    }
}

/// The seven arrays' files (the module doc's "Their files").
impl Files for Mp2LagrangianStep {
    fn files(config: &Config, dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        Vec::from(lagrangian_files(config, dims))
    }
}

/// The passes' batches and ℓ's largest element.
impl Report for Mp2LagrangianStep {
    const STEP: Self = Mp2LagrangianStep;

    fn lines(out: &Mp2LagrangianOutput, _: &Shared) -> Vec<String> {
        let largest = out.lagrangian.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        Vec::from([format!(
            "mp2_lagrangian: Λ° and Λᵛ in aux batches of at most {} and {} rows; max |ℓ| = \
             {largest:.6e}",
            out.widths[0], out.widths[1]
        )])
    }
}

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
    residual: f64,
    sweeps: usize,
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

/// `mp2_response.json` from `input`, read as [`ResponseRecord`].
///
/// # Errors
/// `Io` for a file that cannot be read; `InvalidConfig`, naming
/// `[mp2_response]` and the file, for one that does not parse as the
/// record.
fn read_response_record(shared: &Shared) -> Result<ResponseRecord> {
    let refused = |why: String| Error::config(format!("[mp2_response] load = true: {why}"));
    let Some(input) = &shared.config.input else {
        return Err(refused("no input is set".to_owned()));
    };
    let path = input.join(RESPONSE_RECORD);
    let text = std::fs::read_to_string(&path)
        .map_err(|e| Error::io(format!("cannot read '{}': {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| refused(format!("'{}': {e}", path.display())))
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
            read_response_record(shared)?;
        }
        let (n, o) = (shared.dims.n_ao, shared.dims.n_beta);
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
            residual: f64::NAN,
            sweeps: 0,
        })
    }

    /// `M z = ℓ` from zero through the CPHF's system (`Cphf`), to
    /// `[mp2] response_tolerance` within 100 sweeps, `[hessian] max_iterations`' default; one more
    /// J/K pass over z's block, the left factor `C_vir z` against C_occ;
    /// then on gpu0, with no read between, `P_AO = P⁰_AO + (C_vir z)
    /// C_occᵀ + C_occ (C_vir z)ᵀ` and W, X's part that holds no z carried
    /// to the AO basis, `ε_i z_ai` as `(C_vir z) (C_occ diag ε)ᵀ` and its
    /// transpose, and `2 C_occ [C_occᵀ G(P_AO) C_occ] C_occᵀ` with G the
    /// Lagrangian's plus z's block's. z, P_AO and W are read once after
    /// the last enqueue. Or, loading, the step's files in its place.
    ///
    /// # Errors
    /// The solve's (`Cphf`'s system's):
    /// `MaxIterationsExceeded`, and `Divergence` for an unstable
    /// reference; the manager's, a gemm's or a copy's failure; the wrapper
    /// names the step. A file's `Io`.
    #[allow(
        clippy::too_many_lines,
        reason = "the solve, then the two densities' products, in order"
    )]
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
            let record = read_response_record(shared)?;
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
        // X's part that holds no z, in the MO basis, the SCF's
        // `2 diag(ε_occ)` on its occupied diagonal: Y^oo's frozen columns
        // are zero.
        let mut h_x_mo = scratch.pinned(GPU0, t.h_x_mo);
        h_x_mo.fill(0.0);
        let y = |row: usize, column: usize| {
            if column < frozen {
                0.0
            } else {
                y_oo[row + o * (column - frozen)]
            }
        };
        for p in 0..o {
            for r in 0..o {
                h_x_mo[r + n * p] =
                    y(r, p) + y(p, r) + 0.5 * (eps[r] + eps[p]) * p_occupied[r + o * p];
            }
            h_x_mo[p + n * p] += 2.0 * eps[p];
            for b in 0..v {
                let element = 2.0 * y_ov[p + o * b];
                h_x_mo[o + b + n * p] = element;
                h_x_mo[p + n * (o + b)] = element;
            }
        }
        for b in 0..v {
            for d in 0..v {
                h_x_mo[o + d + n * (o + b)] = y_vv[d + v * b]
                    + y_vv[b + v * d]
                    + 0.5 * (eps[o + d] + eps[o + b]) * p_ab[d + v * b];
            }
        }
        // C_occ diag(ε_occ), from the SCF's host copy of C.
        let mut h_c_eps = scratch.pinned(GPU0, t.h_c_eps);
        for (i, column) in h_c_eps.chunks_exact_mut(n).enumerate() {
            for (scaled, value) in column.iter_mut().zip(&c[n * i..n * (i + 1)]) {
                *scaled = eps[i] * value;
            }
        }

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
        out.sweeps = system.solve(
            held,
            Self::NAME,
            (manager, shared),
            orbitals,
            (&l, &mut z),
            (options.response_tolerance, MAX_SWEEPS),
            std::slice::from_mut(&mut out.residual),
        )?;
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
        system.two_electron(held, (manager, shared), orbitals, 1)?;
        let gpu = held.gpu(GPU0);
        let left = &system.left;
        // P_AO = P⁰_AO + (C_vir z) C_occᵀ + C_occ (C_vir z)ᵀ.
        gpu.gemm(
            OP_N, OP_T, dn, dn, d_occ, 1.0, left, dn, &c_o, dn, 1.0, &mut p_ao, dn,
        )?;
        gpu.gemm(
            OP_N, OP_T, dn, dn, d_occ, 1.0, &c_o, dn, left, dn, 1.0, &mut p_ao, dn,
        )?;
        // W: (C X) Cᵀ of the part that holds no z, then ε_i z_ai's.
        gpu.gemm(
            OP_N, OP_N, dn, dn, dn, 1.0, c_device, dn, &x_mo, dn, 0.0, &mut half, dn,
        )?;
        gpu.gemm(
            OP_N, OP_T, dn, dn, dn, 1.0, &half, dn, c_device, dn, 0.0, &mut w_ao, dn,
        )?;
        gpu.gemm(
            OP_N, OP_T, dn, dn, d_occ, 1.0, left, dn, &c_eps, dn, 1.0, &mut w_ao, dn,
        )?;
        gpu.gemm(
            OP_N, OP_T, dn, dn, d_occ, 1.0, &c_eps, dn, left, dn, 1.0, &mut w_ao, dn,
        )?;
        // 2 C_occ [C_occᵀ G(P_AO) C_occ] C_occᵀ, G the Lagrangian's plus
        // z's block's.
        gpu.gemm(
            OP_N,
            OP_N,
            dn,
            d_occ,
            dn,
            1.0,
            &g_ao,
            dn,
            &c_o,
            dn,
            0.0,
            &mut system.half,
            dn,
        )?;
        gpu.gemm(
            OP_N,
            OP_N,
            dn,
            d_occ,
            dn,
            1.0,
            &system.sums[0],
            dn,
            &c_o,
            dn,
            1.0,
            &mut system.half,
            dn,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            d_occ,
            d_occ,
            dn,
            1.0,
            &c_o,
            dn,
            &system.half,
            dn,
            0.0,
            &mut g_oo,
            d_occ,
        )?;
        gpu.gemm(
            OP_N, OP_N, dn, d_occ, d_occ, 1.0, &c_o, dn, &g_oo, d_occ, 0.0, &mut c_g, dn,
        )?;
        gpu.gemm(
            OP_N, OP_T, dn, dn, d_occ, 2.0, &c_g, dn, &c_o, dn, 1.0, &mut w_ao, dn,
        )?;
        let stream = gpu.stream();
        let read = stream
            .download(scratch.pinned(GPU0, t.h_z), &z)?
            .join(stream.download(scratch.pinned(GPU0, t.h_p_ao), &p_ao)?)?
            .join(stream.download(scratch.pinned(GPU0, t.h_w_ao), &w_ao)?)?;
        #[allow(
            clippy::disallowed_methods,
            reason = "the mp2_response step reads z, the relaxed density and W on the host, its Output, after its last enqueue (docs/gpu_layer.md, \"The runtime\")"
        )]
        let ((h_z, h_p_ao), h_w_ao) = read.sync()?;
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
            "mp2_response: the Z-vector in {} sweeps, true residual {:.2e}; max |z| = \
             {largest:.6e}",
            out.sweeps, out.residual
        )])
    }
}
