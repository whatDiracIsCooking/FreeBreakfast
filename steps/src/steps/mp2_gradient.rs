//! The closed-shell DF-MP2 gradient's steps after `mp2_pairs`
//! (`docs/mp2_gradient.md`, "Steps"): `mp2_density`, `fb-mp2`'s density
//! phase over B_ia, its occupied blocks dealt across every GPU, its
//! `Output` Γ_ia on the host heap and the unrelaxed density's two blocks;
//! and `mp2_lagrangian`, Γ against AO B in the manager's two passes, the
//! four projections, the frozen-active block and one J/K pass over the
//! unrelaxed density, its `Output` the Z-vector's right-hand side and what
//! the relaxed and the energy-weighted densities are formed from.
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
//!
//! [`EriManager`]: crate::EriManager

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Layout, Lease, LockId, Span};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View, fan_out};
use fb_integrals::df_eri::{Density, EriManager, JkSum};
use fb_mp2::DensityPhase;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::eri::EriStep;
use crate::steps::mp2::{Mp2PairsStep, orbitals};
use crate::steps::scf::ScfStep;
use crate::steps::{
    Files, GPU0, OP_N, OP_T, Report, aux_basis, lock_eri_and_every_gpu, read_file, table,
    write_file,
};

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

/// A gemm's dimension.
///
/// # Errors
/// `Unsupported` past an `i32`.
fn dim(n: usize) -> Result<i32> {
    i32::try_from(n)
        .map_err(|_| Error::unsupported(format!("mp2_lagrangian: {n} is past a gemm's dimension")))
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
        let (dn, d_occ, d_vir) = (dim(n)?, dim(o)?, dim(v)?);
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
