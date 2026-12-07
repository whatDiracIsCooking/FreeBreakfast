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
//! relaxed density and the energy-weighted density; `mp2_df_gradient`,
//! the store `L⁻ᵀ (T D̄ − 2 Γ)` from two transforms and one fit, its metric
//! weight, the two fitted Coulomb vectors and pass two once over the total
//! three-index density; and `mp2_gradient`, a host step, the one-electron
//! terms at the relaxed and the energy-weighted densities, the metric's
//! `Σ W d(P|Q)/dR`, the nuclear repulsion's and the sum.
//!
//! `calculation = "mp2_gradient"` plans the five after `mp2_pairs`, and
//! no `mp2`: `mp2_density`'s walk gives the pair energies too, and it
//! reports the energy (`planned`); the `eri` step then makes the ERI
//! buffer at the least of their calls (`least`).
//!
//! **Their files** (`docs/step_files.md`, "Files"), off by default, each
//! written at the step's end when it writes, under a temporary name then
//! renamed, and read in place of the work by its load, which writes the
//! bytes it read; every array float64 in Fortran order, the slab's bytes
//! as they are:
//!
//! - `mp2_density`: `mp2_gamma.npy`, Γ_ia, `n_aux × n_vir × n_act`;
//!   `mp2_density_occupied.npy`, P_ij, `n_act × n_act`; and
//!   `mp2_density_virtual.npy`, P_ab, `n_vir × n_vir`. And the energy's
//!   `mp2.json` and `pair_energies.npy`, as `mp2` writes them, under
//!   `[mp2] write`, on by default; its load reads all five.
//! - `mp2_lagrangian`: `mp2_lagrangian.npy`, ℓ, `n_vir × n_occ`;
//!   `mp2_unrelaxed_occupied.npy`, P⁰'s occupied block, `n_occ × n_occ`;
//!   `mp2_unrelaxed_density.npy`, P⁰_AO, and `mp2_unrelaxed_response.npy`,
//!   `G(P⁰_AO)`, `n_ao × n_ao` each; `mp2_y_oo.npy`, `n_occ × n_act`;
//!   `mp2_y_ov.npy`, `n_occ × n_vir`; and `mp2_y_vv.npy`, `n_vir × n_vir`.
//! - `mp2_response`: `mp2_z_vector.npy`, z, `n_vir × n_occ`;
//!   `mp2_relaxed_density.npy`, P_AO, and
//!   `mp2_energy_weighted_density.npy`, W, `n_ao × n_ao` each; and
//!   `mp2_response.json`, `residual` and `sweeps`, which a load reads.
//! - `mp2_df_gradient`: `mp2_three_center_gradient.npy`, `n_atom × 3`;
//!   `mp2_metric_weight.npy`, W_PQ, `n_aux × n_aux`; `mp2_fitted_store.npy`,
//!   the fitted store, `n_aux × n_occ × n_mo`; and `mp2_df_gradient.json`,
//!   `aux_batch_width`, which a load reads. A write or a load beside
//!   `[gradient] terms` is refused at setup, as `df_gradient`'s is.
//! - `mp2_gradient` (on by default under the calculation): `gradient.npy`,
//!   `n_atom × 3` in C order, and `gradient.json`, whose `residual` (the
//!   SCF's) and `response_residual` (the Z-vector's) a load reads, and whose
//!   `sum_over_atoms`, `max_abs`, `rms` and `terms` are a report's. A load
//!   beside `[gradient] terms` is refused at setup.
//!
//! [`EriManager`]: crate::EriManager

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Layout, Lease, LockId, Span, staging};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View, fan_out};
use fb_core_gpu::scope;
use fb_integrals::df_eri::{CoulombPair, Density, EriManager, JkSum, ResidentScratch};
use fb_integrals_host::df_metric_gradient::metric_gradient;
use fb_mp2::DensityPhase;
use fb_scf::OrbitalHessian;
use serde::Deserialize;
use serde_json::json;

use crate::bus::{Calculation, Config, Dims, MainBus, Shared};
use crate::steps::cphf::Cphf;
use crate::steps::eri::EriStep;
use crate::steps::gradient::{FILE, RECORD, TERMS, read_rows, write_record, write_rows};
use crate::steps::mp2::{Energy, Mp2PairsStep, Mp2Step, orbitals};
use crate::steps::mp2_hessian;
use crate::steps::scf::ScfStep;
use crate::steps::{
    Files, GPU0, OP_N, OP_T, Report, aux_basis, lock_eri_and_every_gpu, log_widths, read_file,
    read_record, table, write_file,
};
use crate::write::write_json;

/// Whether `config` plans the DF-MP2 gradient's calls over the ERI
/// buffer: `calculation = "mp2_gradient"`, and `"mp2_hessian"`, whose chain
/// holds the gradient's.
pub(crate) fn planned(config: &Config) -> bool {
    matches!(
        config.calculation,
        Some(Calculation::Mp2Gradient | Calculation::Mp2Hessian)
    )
}

/// The `(device, pinned)` bytes the ERI buffer and its staging hold at the
/// least, `least` raised to the least batch of every call the DF-MP2
/// gradient makes of the manager when the plan has it ([`planned`]), and
/// `least` as it is otherwise: the Lagrangian's two passes
/// ([`EriManager::lambda_least`]); the store's two transforms, the blocks
/// `n_mo` by `n_occ` ([`EriManager::transform_least`]); the fitted
/// Coulomb vector ([`EriManager::coulomb_vector_least`]); the fit, a
/// column of the store and of its partner, `2 n_aux` doubles; and pass two
/// at k = `n_mo` and two Coulomb pairs on `n_gpus` GPUs
/// ([`EriManager::three_center_least`]), for a basis the derivatives
/// reach. The `eri` step hands the result to [`EriManager::new`]
/// (`docs/mp2_gradient.md`, "What it holds").
pub(crate) fn least(shared: &Shared, n_gpus: usize, least: (usize, usize)) -> (usize, usize) {
    let d = &shared.dims;
    let (Some((_, a, v)), Some(aux)) = (orbitals(&shared.config, d), shared.aux.as_ref()) else {
        return least;
    };
    if !planned(&shared.config) {
        return least;
    }
    let (n, o) = (d.n_ao, d.n_beta);
    let fit = fit_least(d);
    let [lambda_o, lambda_v] = passes(a, v).map(|blocks| EriManager::lambda_least(&d.eri, blocks));
    let pass_two = if EriManager::derivatives_reach(&d.eri).is_ok() {
        EriManager::three_center_least(&d.eri, aux, (o, n), 2, n_gpus)
    } else {
        (0, 0)
    };
    [
        lambda_o,
        lambda_v,
        EriManager::transform_least(&d.eri, (n, o)),
        EriManager::coulomb_vector_least(&d.eri),
        (fit, fit),
        pass_two,
    ]
    .into_iter()
    .fold(least, |l, call| (l.0.max(call.0), l.1.max(call.1)))
}

/// The bytes of one column of a store and of its partner, `2 n_aux`
/// doubles: the least the ERI buffer and its staging hold for
/// [`EriManager::fit`].
fn fit_least(dims: &Dims) -> usize {
    2 * dims.eri.n_aux * size_of::<f64>()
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
/// energies. The gradient's chain plans no `mp2`: this step's walk gives
/// the pair energies too, and it reports the energy
/// (`docs/mp2_gradient.md`, "Steps").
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
/// Beside them the MP2 energy, as [`Mp2Output`](crate::Mp2Output) holds
/// it, from the pair energies of the same walk.
pub struct Mp2DensityOutput {
    energy: Energy,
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

    /// The pair energies, as [`Mp2Output::pair_energies`](crate::Mp2Output::pair_energies)
    /// lays them out.
    #[must_use]
    pub fn pair_energies(&self) -> &[f64] {
        self.energy.pair_energies()
    }

    /// E_os, the opposite-spin correlation energy.
    #[must_use]
    pub fn opposite_spin(&self) -> f64 {
        self.energy.opposite_spin()
    }

    /// E_ss, the same-spin correlation energy.
    #[must_use]
    pub fn same_spin(&self) -> f64 {
        self.energy.same_spin()
    }

    /// E_corr, `E_os + E_ss`.
    #[must_use]
    pub fn correlation(&self) -> f64 {
        self.energy.correlation()
    }

    /// The total energy, the SCF's plus E_corr.
    #[must_use]
    pub fn energy(&self) -> f64 {
        self.energy.energy()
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
/// energies, the phase's scratch and the pair energies on the device;
/// pinned, the energies' and the pair energies' host ends and the phase's
/// staging and landing.
struct DensityTenants {
    device: Layout,
    pinned: Layout,
    /// The active occupied orbitals' energies, then the virtuals'.
    eps: Span<f64>,
    scratch: Span<f64>,
    pairs: Span<f64>,
    h_eps: Span<f64>,
    h_pairs: Span<f64>,
    staging: Span<f64>,
    landing: Span<f64>,
}

/// The layout at `o` active occupied orbitals and `v` virtuals.
fn density_tenants(phase: &DensityPhase, o: usize, v: usize) -> DensityTenants {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    DensityTenants {
        eps: device.span(o + v),
        scratch: device.span(phase.device_len()),
        pairs: device.span(2 * o * o),
        h_eps: pinned.span(o + v),
        h_pairs: pinned.span(2 * o * o),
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

/// `mp2_density`'s files written at its end: its own three when it
/// writes, the energy's two when `[mp2]` does.
///
/// # Errors
/// `Io`, naming the file that cannot be written.
fn write_density(out: &Mp2DensityOutput, shared: &Shared) -> Status {
    let [gamma, p_ij, p_ab] = density_files(&shared.config, &shared.dims);
    out.energy
        .write(shared, out.block_width(), out.resident())?;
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
    /// the larger of the default and the phase's least, the default lowered
    /// under `"mp2_hessian"` where the device cap refuses the plan
    /// ([`run`](crate::run)): on every GPU its
    /// device scratch, with the orbital energies beside it, and its pinned
    /// staging and landing, and the pair energies and their pinned end;
    /// every GPU's lock. On the heap Γ_ia, charged whole, P_ij, P_ab,
    /// every block's share of the two and the pair energies.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[mp2]`, and for a set `[mp2] mem_per_gpu`
    /// under the phase's least ([`DensityPhase::least_bytes`]), naming the
    /// key and the bytes; for `[mp2] load = true`, the energy being this
    /// step's in the chain, which plans no `mp2`, so its load is
    /// `[mp2_density]`'s; and, loading, for an `mp2.json` that is not the
    /// record. `Unsupported` for a Γ_ia that with B_ia is past the host
    /// cap, naming its bytes and the cap's: there is no disk-backed slab.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Mp2DensityOutput> {
        let (_, o, v) = orbitals_of::<Self>(shared)?;
        let options = table::<Mp2Step, _>(shared.config.mp2.as_ref())?;
        if shared.config.loads(Mp2Step::NAME) {
            return Err(Error::config(
                "[mp2] load = true: the mp2 step is not planned beside the MP2 gradient, whose \
                 energy is mp2_density's; load [mp2_density] instead, which reads mp2.json and \
                 pair_energies.npy too",
            ));
        }
        if shared.config.loads(Self::NAME) {
            Energy::check_record::<Self>(shared)?;
        }
        let q = shared.dims.eri.n_aux;
        let least = DensityPhase::least_bytes(q, o, v);
        let limit = options.grant(least);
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
            energy: Energy::budget::<Self>(shared, budget)?,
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
    /// count; and each GPU's pair energies read once after its last
    /// enqueue, gathered by pair ([`DensityPhase::gather`]) and summed in
    /// the one order ([`fb_mp2::sum`]), as `mp2` sums its own. Or, loading,
    /// the step's files in its place.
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
            out.energy.load::<Self>(shared)?;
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
        let options = table::<Mp2Step, _>(shared.config.mp2.as_ref())?;
        let w = phase.width();
        log_widths::<Self>(
            format_args!(
                "blocks of {w} of the {o} active occupied, {} blocks, B_ia {}, within {} B \
                 ([mp2] mem_per_gpu{})",
                phase.blocks(),
                if phase.resident() {
                    "resident"
                } else {
                    "streamed"
                },
                options.grant(DensityPhase::least_bytes(shared.dims.eri.n_aux, o, v)),
                if options.mem_per_gpu.is_some() {
                    ""
                } else {
                    " unset: the larger of its default and the least"
                }
            ),
            w == 1 && w < o,
        );
        let gpus = held.all_gpus();
        let n = gpus.len();
        // A GPU's resources, its ring stream and the host ends of its
        // blocks, in GPU order.
        let dealt = phase.deal(n, &mut out.gamma[..], &mut out.shares[..]);
        let work: Vec<_> = (gpus.into_iter().zip(streams.gpus()).zip(dealt)).collect();
        let read = fan_out(work, |((gpu, its), mut blocks)| {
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
            let mut on_device = scratch.device(k, t.pairs);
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
                &mut on_device,
                &mut blocks,
            )?;
            let read = gpu
                .stream()
                .download(scratch.pinned(k, t.h_pairs), &on_device)?;
            #[allow(
                clippy::disallowed_methods,
                reason = "the mp2_density step reads each GPU's pair energies on the host, to gather, sum and write them, after that GPU's last enqueue (docs/gpu_layer.md, \"The runtime\")"
            )]
            let host = read.sync();
            host
        })?;
        // Every block's shares, laid out by block, and every pair from
        // the GPU whose block holds its row, laid out by pair: the sums'
        // orders hold no trace of the deal.
        phase.add(&out.shares, &mut out.p_ij, &mut out.p_ab);
        let read: Vec<&[f64]> = read.iter().map(|host| &host[..2 * o * o]).collect();
        phase.gather(&read, out.energy.pairs_mut());
        out.energy.finish(scf.energy());
        write_density(out, shared)
    }
}

/// `mp2_gamma.npy`, `mp2_density_occupied.npy` and
/// `mp2_density_virtual.npy`, and the energy's `mp2.json` and
/// `pair_energies.npy` (the module doc's "Their files").
impl Files for Mp2DensityStep {
    fn files(config: &Config, dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        let mut files = Vec::from(density_files(config, dims));
        files.extend(Energy::files(config, dims));
        files
    }
}

/// The phase's blocks and the two traces, then the energy as `mp2`
/// reports it.
impl Report for Mp2DensityStep {
    const STEP: Self = Mp2DensityStep;

    fn lines(out: &Mp2DensityOutput, shared: &Shared) -> Vec<String> {
        let (_, o, v) = orbitals(&shared.config, &shared.dims).unwrap_or_default();
        let trace = |p: &[f64], n: usize| (0..n).map(|i| p[i + n * i]).sum::<f64>();
        let [energies, total] = out.energy.lines(Self::NAME);
        Vec::from([
            format!(
                "mp2_density: blocks of {} occupied, B_ia {}; tr P_ij = {:.12}, tr P_ab = {:.12}",
                out.block_width(),
                if out.resident() {
                    "resident"
                } else {
                    "streamed"
                },
                trace(&out.p_ij, o),
                trace(&out.p_ab, v)
            ),
            energies,
            total,
        ])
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
        let stage = scope!("transpose");
        for i in 0..a {
            for b in 0..v {
                out.gamma_t[q * (i + a * b)..][..q].copy_from_slice(&gamma[q * (b + v * i)..][..q]);
            }
        }
        drop(stage);
        let [lambda_o, lambda_v] = passes(a, v);
        // Each call's Λ is on the host when it returns.
        let stage = scope!("lambda occupied");
        out.widths[0] = manager.lambda(
            &dims.eri,
            &shared.basis,
            held,
            (gamma, lambda_o.1),
            (part(c_device, n * o, n * v), lambda_o.0),
            &mut out.lambda_o[..],
        )?;
        drop(stage);
        let stage = scope!("lambda virtual");
        out.widths[1] = manager.lambda(
            &dims.eri,
            &shared.basis,
            held,
            (&out.gamma_t[..], lambda_v.1),
            (part(c_device, n * frozen, n * a), lambda_v.0),
            &mut out.lambda_v[..],
        )?;
        drop(stage);
        let [w_o, w_v] = out.widths;
        log_widths::<Self>(
            format_args!(
                "two passes, Λ°'s aux batches of at most {w_o} and Λᵛ's of {w_v} of the {q} rows"
            ),
            w_o.min(w_v) == 1 && 1 < q,
        );

        // The four projections, from the SCF's host copy of C.
        let stage = scope!("projections");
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

        drop(stage);

        // P⁰ in the MO basis, its two diagonal blocks, on its way up.
        let stage = scope!("separable");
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
        drop(stage);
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

/// With `[eri] fp32_copy`, the Z-vector's sweeps make fp32 J/K passes
/// until its recurrence residual is at or under this times `‖ℓ‖`, then
/// restart from z and finish in fp64 (`System::fp32_until`).
const FP32_UNTIL: f64 = 1e-7;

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
        let keeps_g = crate::steps::mp2_hessian::planned(&shared.config);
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
        if shared.config.eri.as_ref().is_some_and(|e| e.fp32_copy) {
            system.fp32_until = Some(FP32_UNTIL);
        }
        // The Z-vector's sweeps, each a J/K pass of the manager's.
        let stage = scope!("solve");
        out.sweeps = system.solve(
            held,
            Self::NAME,
            (manager, shared),
            orbitals,
            (&l, &mut z),
            (options.response_tolerance, MAX_SWEEPS),
            std::slice::from_mut(&mut out.residual),
        )?;
        out.fp32_sweeps = system.fp32_sweeps();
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

/// Whether the plan splits the gradient's terms: `[gradient] terms`, false
/// with no `[gradient]` (a caller's own `Dag`).
fn terms(config: &Config) -> bool {
    config.gradient.as_ref().is_some_and(|g| g.terms)
}

/// Setup's refusal of step `S`'s write (`writes`) or load beside
/// `[gradient] terms`: its files hold the fused terms alone.
///
/// # Errors
/// `InvalidConfig`, naming the step's table.
fn refuse_beside_terms<S: Step<MainBus>>(config: &Config, writes: bool) -> Status {
    if terms(config) && (config.loads(S::NAME) || (writes && config.writes(S::NAME))) {
        return Err(Error::config(format!(
            "[{}] load or write beside [gradient] terms = true: its files hold the fused \
             terms alone",
            S::NAME
        )));
    }
    Ok(())
}

/// The `mp2_df_gradient` step: all-GPU under the manager's lock, reading
/// the manager, the SCF, the density phase's Γ and the response's
/// densities.
#[derive(Clone, Copy)]
pub struct Mp2DfGradientStep;

/// The DF-MP2 gradient's two-electron part (`docs/mp2_gradient.md`, "The
/// store"). With `T_Q,ip = (C_occᵀ B_Q C)_ip` over every occupied orbital
/// i and every orbital p, `D̄` the unit matrix on the occupied block plus
/// the relaxed density P in the MO basis, and the fitted Coulomb vectors
/// `d = L⁻ᵀ B vec D` and `d_rel = L⁻ᵀ B vec D_rel`:
///
/// ```text
/// S⁰ = T D̄ − 2 Γ      S = L⁻ᵀ S⁰      Wᴷ = W[S⁰, T]
/// Γᴷ = −2 Σ_ip S_P,ip C_mi C_np      Γᴶ = d ⊗ vec D_rel + (d_rel − d) ⊗ vec D
/// Wᴶ = ½ d dᵀ − ½ (d_rel dᵀ + d d_relᵀ)
/// ```
///
/// Γ's term for i active and p virtual alone, and the three-center term
/// `Σ (Γᴷ + Γᴶ) d(mn|P)/dR` and `W_PQ = Wᴷ + Wᴶ` on the host, fused or,
/// under `[gradient] terms`, Coulomb's (Γᴶ's, Wᴶ) with exchange's (the
/// store's, Wᴷ, the MP2's Γ in it) apart.
///
/// When the plan has `mp2_df_hessian` (`calculation = "mp2_hessian"`) it
/// keeps what that step's cross terms read, each `n_aux × n_occ × n_mo`
/// fitted in the same call of [`EriManager::fit`] as S: `c = L⁻ᵀ T`, the
/// fitted pairs, and `L⁻ᵀ T D̄ = S + 2 L⁻ᵀ Γ`, the separable store without
/// the MP2 pair term (`docs/mp2_hessian.md`, "The Hessian").
pub struct Mp2DfGradientOutput {
    three_center: HeapSlab<f64>,
    w: HeapSlab<f64>,
    exchange: Option<(HeapSlab<f64>, HeapSlab<f64>)>,
    /// S⁰, then the fitted store S; for the Hessian `[S⁰ | T | Γ]`, then
    /// `[S | c | L⁻ᵀ Γ]`.
    store: HeapSlab<f64>,
    /// T, the store's partner in the fit; for the Hessian `[T | 0 | 0]`,
    /// then `L⁻ᵀ T D̄` in its first `n_aux n_occ n_mo`.
    partner: HeapSlab<f64>,
    /// The store's length, `n_aux n_occ n_mo`.
    len: usize,
    d: HeapSlab<f64>,
    /// `d_rel`, then `d_rel − d`.
    d_rel: HeapSlab<f64>,
    width: usize,
}

impl Mp2DfGradientOutput {
    /// The three-center term over `Γᴶ + Γᴷ`, `n_atom × 3`, or over `Γᴶ`
    /// alone under `[gradient] terms`.
    #[must_use]
    pub fn three_center(&self) -> &[f64] {
        &self.three_center
    }

    /// W_PQ, `n_aux × n_aux` column-major: `Wᴶ + Wᴷ`, or `Wᴶ` alone under
    /// `[gradient] terms`.
    #[must_use]
    pub fn w(&self) -> &[f64] {
        &self.w
    }

    /// Exchange's three-center term and `Wᴷ`, under `[gradient] terms`.
    pub(crate) fn exchange(&self) -> Option<(&[f64], &[f64])> {
        self.exchange.as_ref().map(|(g, w)| (&g[..], &w[..]))
    }

    /// The fitted store S, `n_aux × n_occ × n_mo` column-major, element
    /// `(Q, i, p)` at `Q + n_aux (i + n_occ p)`, over every occupied
    /// orbital i, the frozen ones first; empty under a dry budget.
    #[must_use]
    pub fn store(&self) -> &[f64] {
        self.store.get(..self.len).unwrap_or_default()
    }

    /// What `mp2_df_hessian`'s cross terms read, when the plan has it:
    /// `[c, L⁻ᵀ T D̄]`, each laid out as [`Self::store`].
    pub(crate) fn hessian_sides(&self) -> Option<[&[f64]; 2]> {
        (self.store.len() > self.len).then(|| {
            [
                &self.store[self.len..2 * self.len],
                &self.partner[..self.len],
            ]
        })
    }

    /// The fitted Coulomb vectors of pass two's pairs, `[d, d_rel − d]`,
    /// `n_aux` each.
    pub(crate) fn coulomb_vectors(&self) -> [&[f64]; 2] {
        [&self.d, &self.d_rel]
    }

    /// The widest aux batch of pass two, in rows: a measurement.
    #[must_use]
    pub fn aux_batch_width(&self) -> usize {
        self.width
    }
}

/// `mp2_df_gradient.json`'s name.
const DF_RECORD: &str = "mp2_df_gradient.json";
/// The three-center term's file, `n_atom × 3`.
const THREE_CENTER_FILE: &str = "mp2_three_center_gradient.npy";
/// W_PQ's file, `n_aux × n_aux`.
const METRIC_WEIGHT_FILE: &str = "mp2_metric_weight.npy";
/// The fitted store's file, `n_aux × n_occ × n_mo`.
const STORE_FILE: &str = "mp2_fitted_store.npy";

/// The field of `mp2_df_gradient.json` a load reads: pass two's widest aux
/// batch, in rows.
#[derive(Deserialize)]
struct DfRecord {
    aux_batch_width: usize,
}

/// `mp2_df_gradient`'s array files at `dims`, W_PQ's and the store's, each
/// its name and its shape; the three-center term's is `n_atom × 3`.
fn df_files(dims: &Dims) -> [(&'static str, Vec<usize>); 2] {
    let (q, o, n) = (dims.eri.n_aux, dims.n_beta, dims.n_ao);
    [
        (METRIC_WEIGHT_FILE, Vec::from([q, q])),
        (STORE_FILE, Vec::from([q, o, n])),
    ]
}

/// `mp2_df_gradient`'s files written at its end, when it writes.
///
/// # Errors
/// `Io`, naming the file that cannot be written.
fn write_df_gradient(out: &Mp2DfGradientOutput, shared: &Shared) -> Status {
    let config = &shared.config;
    let Some(dir) = config
        .output
        .as_ref()
        .filter(|_| config.writes(Mp2DfGradientStep::NAME))
    else {
        return Ok(());
    };
    let [w, store] = df_files(&shared.dims);
    write_rows::<Mp2DfGradientStep>(shared, THREE_CENTER_FILE, &out.three_center)?;
    write_files::<Mp2DfGradientStep>(
        shared,
        &[(w.0, w.1, &out.w), (store.0, store.1, out.store())],
    )?;
    write_json(
        &dir.join(DF_RECORD),
        &json!({ "aux_batch_width": out.width }),
    )
}

/// `scale` times Γ, laid out as B_ia (`n_aux × n_vir × n_act`), added
/// into the active-virtual block of `store`, `n_aux × n_occ × n_mo`, at
/// `(n_aux, frozen, n_act, n_vir)`.
fn av_add(
    store: &mut [f64],
    gamma: &[f64],
    (q, frozen, a, v): (usize, usize, usize, usize),
    scale: f64,
) {
    let o = frozen + a;
    for i in 0..a {
        for b in 0..v {
            let column = &mut store[q * (frozen + i + o * (o + b))..][..q];
            let of = &gamma[q * (b + v * i)..][..q];
            column.iter_mut().zip(of).for_each(|(s, g)| *s += scale * g);
        }
    }
}

/// `mp2_df_gradient`'s scratch on gpu0, one layout for `mem_budget`'s
/// declaration and `run`'s carving: the fit's and pass two's scratch at
/// the start of each kind ([`EriManager::three_center_scratch`] past
/// [`EriManager::fit_scratch`]), then D̄ in the MO basis, `C D̄` and D_rel
/// on the device; pinned, D̄'s and D_rel's host ends.
struct DfGradientTenants {
    device: Layout,
    pinned: Layout,
    /// The bytes every GPU declares: the fit's and pass two's.
    manager: (usize, usize),
    d_bar: Span<f64>,
    left: Span<f64>,
    d_rel: Span<f64>,
    h_d_bar: Span<f64>,
    h_d_rel: Span<f64>,
}

/// The layout at `dims`.
fn df_gradient_tenants(dims: &Dims) -> DfGradientTenants {
    let n2 = dims.n_ao * dims.n_ao;
    let manager = EriManager::three_center_scratch(
        &dims.eri,
        dims.n_atom,
        2,
        EriManager::fit_scratch(&dims.eri, (0, 0)),
    );
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _: Span<u8> = device.span(manager.0);
    let _: Span<u8> = pinned.span(manager.1);
    DfGradientTenants {
        manager,
        d_bar: device.span(n2),
        left: device.span(n2),
        d_rel: device.span(n2),
        h_d_bar: pinned.span(n2),
        h_d_rel: pinned.span(n2),
        device,
        pinned,
    }
}

impl Step<MainBus> for Mp2DfGradientStep {
    const NAME: &'static str = "mp2_df_gradient";
    type Output = Mp2DfGradientOutput;
    type Reads = (EriStep, ScfStep, Mp2DensityStep, Mp2ResponseStep);

    fn slot(bus: &MainBus) -> &Slot<Mp2DfGradientOutput> {
        &bus.mp2_df_gradient
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// On the heap S⁰ (then the store) and T, charged whole, the terms,
    /// W_PQ and the two Coulomb vectors. On every GPU the fit's and pass
    /// two's scratch, and on gpu0 beside them D̄, `C D̄` and D_rel
    /// (`DfGradientTenants`). The manager's lock and every GPU's; the
    /// transforms', the fit's and pass two's batches are tenants of the
    /// ERI buffer, which the `eri` step makes at their least (`mp2_gradient::least`).
    ///
    /// # Errors
    /// `InvalidConfig` with no `[mp2]` or no `[eri]`, for a write or a load
    /// beside `[gradient] terms`, and for a load whose
    /// `mp2_df_gradient.json` is not the record. `Unsupported`: a basis
    /// past the derivative kernels ([`EriManager::derivatives_reach`]); a
    /// set `[eri] mem_per_gpu` under the least batch of a transform
    /// ([`EriManager::transform_fits`]), of the Coulomb vector
    /// ([`EriManager::coulomb_vector_fits`]), of pass two
    /// ([`EriManager::three_center_fits`]) or of the fit, `2 n_aux`
    /// doubles; S⁰ and T that with B_ia, Γ_ia and its transposed copy pass
    /// the host cap, naming their bytes and the cap's, and naming
    /// `mp2_df_hessian` when they hold its kept sides
    /// (`calculation = "mp2_hessian"`: each slab `2 n_aux n_occ n_mo + n_aux
    /// n_act n_vir`).
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Mp2DfGradientOutput> {
        let (_, a, v) = orbitals_of::<Self>(shared)?;
        let config = &shared.config;
        refuse_beside_terms::<Self>(config, true)?;
        if config.loads(Self::NAME) {
            read_record::<Self, DfRecord>(shared, DF_RECORD)?;
        }
        let aux = aux_basis::<Self>(shared)?;
        let eri = table::<EriStep, _>(config.eri.as_ref())?;
        let dims = &shared.dims;
        let (n, o, q) = (dims.n_ao, dims.n_beta, dims.eri.n_aux);
        EriManager::derivatives_reach(&dims.eri)?;
        EriManager::transform_fits(&dims.eri, (n, o), eri.mem_per_gpu)?;
        EriManager::coulomb_vector_fits(&dims.eri, eri.mem_per_gpu)?;
        EriManager::three_center_fits(&dims.eri, aux, (o, n), 2, budget.gpus(), eri.mem_per_gpu)?;
        let fit = fit_least(dims);
        if let Some(limit) = eri.mem_per_gpu.filter(|&limit| limit < fit as u64) {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {limit}: the fit over the gradient's store takes {fit} \
                 bytes of the ERI buffer, a column of the store and of its partner; raise it"
            )));
        }
        // S⁰ and T beside B_ia, Γ_ia and Γ's transposed copy; for the
        // Hessian, each with T's (or zero's) slab and Γ's (`Mp2DfGradientOutput`).
        let gamma = q.saturating_mul(a).saturating_mul(v);
        let len = q.checked_mul(o).and_then(|len| len.checked_mul(n));
        let hessian = mp2_hessian::planned(config);
        let slab = len.and_then(|len| {
            if hessian {
                len.checked_mul(2).and_then(|l| l.checked_add(gamma))
            } else {
                Some(len)
            }
        });
        let bytes = slab
            .and_then(|slab| slab.checked_mul(2))
            .and_then(|all| all.checked_add(gamma.saturating_mul(3)))
            .and_then(|all| all.checked_mul(size_of::<f64>()));
        let (len, slab) = match (len, slab, bytes) {
            (Some(len), Some(slab), Some(bytes)) if bytes as u64 <= shared.host_cap => (len, slab),
            _ => {
                let kept = if hessian {
                    ", with c and L⁻ᵀ T D̄ kept for mp2_df_hessian,"
                } else {
                    ","
                };
                return Err(Error::unsupported(format!(
                    "[mp2]: the gradient's store and its partner{kept} {q} aux functions × {o} \
                     occupied × {n} orbitals each, take {} bytes of the host heap with B_ia, \
                     Γ_ia and its transposed copy, past the host cap's {}; there is no \
                     disk-backed slab",
                    bytes.map_or_else(|| "more than a usize of".to_owned(), |b| b.to_string()),
                    shared.host_cap
                )));
            }
        };
        let t = df_gradient_tenants(dims);
        budget.scratch(GPU0, Kind::Device, t.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.pinned.bytes());
        for gpu in 1..budget.gpus() {
            budget.scratch(gpu, Kind::Device, t.manager.0);
            budget.scratch(gpu, Kind::Pinned, t.manager.1);
        }
        lock_eri_and_every_gpu(budget);
        let atoms = 3 * dims.n_atom;
        Ok(Mp2DfGradientOutput {
            three_center: budget.heap(atoms),
            w: budget.heap(q * q),
            exchange: terms(config).then(|| (budget.heap(atoms), budget.heap(q * q))),
            store: budget.heap(slab),
            partner: budget.heap(slab),
            len,
            d: budget.heap(q),
            d_rel: budget.heap(q),
            width: 0,
        })
    }

    /// On gpu0, D̄ from the response's P and D_rel = D + P_AO up and
    /// `C D̄`; S⁰'s first term and T, two calls of
    /// [`EriManager::transform`], each against C_occ on the right; −2 Γ
    /// into S⁰'s active-virtual block on the host; the fit
    /// ([`EriManager::fit`]), S⁰ fitted in place and `Wᴷ = W[S⁰, T]`, and
    /// for `mp2_df_hessian` T and Γ in the same call against zeros, then
    /// `L⁻ᵀ T D̄ = S + 2 L⁻ᵀ Γ` into the partner; d and
    /// d_rel ([`EriManager::coulomb_vector`]) and Wᴶ; then pass two once
    /// ([`EriManager::three_center`]) over the store against C_occ and C at
    /// the scale −1 and the pairs `(d, D_rel)` and `(d_rel − d, D)`. Or,
    /// loading, the step's files in its place.
    ///
    /// # Errors
    /// The manager's, a gemm's or a copy's failure; the wrapper names the
    /// step. A file's `Io`.
    fn run(
        out: &mut Mp2DfGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let dims = &shared.dims;
        let (frozen, a, v) = orbitals_of::<Self>(shared)?;
        if shared.loads(Self::NAME) {
            let [w, store] = df_files(dims);
            read_rows::<Self>(shared, THREE_CENTER_FILE, &mut out.three_center)?;
            read_file::<Self>(shared, w.0, &w.1, &mut out.w)?;
            read_file::<Self>(shared, store.0, &store.1, &mut out.store[..out.len])?;
            out.width = read_record::<Self, DfRecord>(shared, DF_RECORD)?.aux_batch_width;
            return write_df_gradient(out, shared);
        }
        let aux = aux_basis::<Self>(shared)?;
        let (n, o, q) = (dims.n_ao, dims.n_beta, dims.eri.n_aux);
        let n2 = n * n;
        let scf = view.read(ScfStep);
        let density = view.read(Mp2DensityStep);
        let response = view.read(Mp2ResponseStep);
        let manager = view.read(EriStep);
        let manager = manager.fitted()?;
        let c_device = scf.c_device();
        let (c, c_occ) = (part(c_device, 0, n2), part(c_device, 0, n * o));
        let d_device = part(scf.d_device(), 0, n2);

        let t = df_gradient_tenants(dims);
        // D̄, the unit matrix on the occupied block plus P, and D_rel.
        let stage = scope!("densities");
        let mut h_d_bar = scratch.pinned(GPU0, t.h_d_bar);
        h_d_bar.copy_from_slice(response.p_mo());
        for i in 0..o {
            h_d_bar[i + n * i] += 1.0;
        }
        let mut h_d_rel = scratch.pinned(GPU0, t.h_d_rel);
        for ((x, d), p) in h_d_rel.iter_mut().zip(scf.d()).zip(response.p_ao()) {
            *x = d + p;
        }
        let mut d_bar = scratch.device(GPU0, t.d_bar);
        let mut left = scratch.device(GPU0, t.left);
        let mut d_rel = scratch.device(GPU0, t.d_rel);
        {
            let gpu = held.gpu(GPU0);
            let dn = dim::<Self>(n)?;
            // Nothing rewrites these host ends: the `Pending`s are
            // dropped, the bytes carved to the step's end.
            drop(gpu.stream().upload(&mut d_bar, h_d_bar)?);
            drop(gpu.stream().upload(&mut d_rel, h_d_rel)?);
            gpu.gemm(
                OP_N, OP_N, dn, dn, dn, 1.0, c_device, dn, &d_bar, dn, 0.0, &mut left, dn,
            )?;
        }
        stage.end([held.gpu(GPU0).stream()])?;
        // S⁰'s first term, Σ_q T_iq D̄_qp, and T: the k columns on the left.
        // Each call's slab is on the host when it returns.
        let len = out.len;
        let stage = scope!("transforms");
        let transform = manager.transform(
            &dims.eri,
            &shared.basis,
            held,
            (part(&left, 0, n2), n),
            (c_occ, o),
            &mut out.store[..len],
        )?;
        let partner = manager.transform(
            &dims.eri,
            &shared.basis,
            held,
            (c, n),
            (c_occ, o),
            &mut out.partner[..len],
        )?;
        drop(stage);
        // −2 Γ_Q,ia into the active-virtual block, Γ laid out as B_ia; for
        // the Hessian, T and Γ beside S⁰ against zeros, which add nothing
        // to the weight.
        let stage = scope!("gamma");
        let gamma = density.gamma();
        let hessian = out.store.len() > len;
        if hessian {
            let (store, partner) = (&mut out.store[len..], &mut out.partner[..]);
            store[..len].copy_from_slice(&partner[..len]);
            store[len..].copy_from_slice(gamma);
            partner[len..].fill(0.0);
        }
        av_add(&mut out.store[..len], gamma, (q, frozen, a, v), -2.0);
        drop(stage);
        // The fit: S = L⁻ᵀ S⁰ in place, Wᴷ = W[S⁰, T], the manager's `fit`.
        let w_k = match out.exchange.as_mut() {
            Some((_, w_k)) => &mut w_k[..],
            None => &mut out.w[..],
        };
        manager.fit(
            &dims.eri,
            held,
            &mut ResidentScratch::new(scratch, (0, 0)),
            usize::MAX,
            &mut out.store[..],
            &out.partner[..],
            w_k,
        )?;
        // L⁻ᵀ T D̄ = S + 2 L⁻ᵀ Γ into the partner's first slab.
        if hessian {
            let (fitted, fitted_gamma) = (&out.store[..len], &out.store[2 * len..]);
            out.partner[..len].copy_from_slice(fitted);
            av_add(
                &mut out.partner[..len],
                fitted_gamma,
                (q, frozen, a, v),
                2.0,
            );
        }
        // d and d_rel, then Wᴶ, then d_rel − d.
        let stage = scope!("coulomb");
        manager.coulomb_vector(&dims.eri, &shared.basis, held, d_device, &mut out.d[..])?;
        manager.coulomb_vector(
            &dims.eri,
            &shared.basis,
            held,
            part(&d_rel, 0, n2),
            &mut out.d_rel[..],
        )?;
        let fused = out.exchange.is_none();
        let (d, d_r) = (&out.d, &out.d_rel);
        for (col, w) in out.w.chunks_mut(q).enumerate() {
            for (row, x) in w.iter_mut().enumerate() {
                let w_j = 0.5 * d[row] * d[col] - 0.5 * (d_r[row] * d[col] + d[row] * d_r[col]);
                *x = if fused { *x + w_j } else { w_j };
            }
        }
        for (x, d) in out.d_rel.iter_mut().zip(out.d.iter()) {
            *x -= d;
        }
        drop(stage);
        // Pass two, the manager's `pass two`.
        let pairs: [CoulombPair<'_>; 2] = [
            (&out.d[..], part(&d_rel, 0, n2)),
            (&out.d_rel[..], d_device),
        ];
        manager.three_center(
            &dims.eri,
            (&shared.basis, aux),
            held,
            &mut ResidentScratch::new(scratch, EriManager::fit_scratch(&dims.eri, (0, 0))),
            &pairs,
            (&out.store[..len], c_occ, c, -1.0),
            &mut out.three_center[..],
            out.exchange.as_mut().map(|(g, _)| &mut g[..]),
        )?;
        out.width = manager.gradient_width();
        let w = out.width;
        log_widths::<Self>(
            format_args!(
                "two transforms, their aux batches of at most {transform} and {partner}, and \
                 pass two's of at most {w} of the {q} rows"
            ),
            transform.min(partner).min(w) == 1 && 1 < q,
        );
        write_df_gradient(out, shared)
    }
}

/// `mp2_df_gradient.json` and the three arrays' files (the module doc's
/// "Their files").
impl Files for Mp2DfGradientStep {
    fn files(_: &Config, dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        let mut files = Vec::from([
            (DF_RECORD, Vec::new()),
            (THREE_CENTER_FILE, Vec::from([dims.n_atom, 3])),
        ]);
        files.extend(df_files(dims));
        files
    }
}

/// Pass two's widest batch and whether the terms are apart.
impl Report for Mp2DfGradientStep {
    const STEP: Self = Mp2DfGradientStep;

    fn lines(out: &Mp2DfGradientOutput, shared: &Shared) -> Vec<String> {
        Vec::from([format!(
            "mp2_df_gradient: aux batches of at most {} of {} rows, {}",
            out.width,
            shared.dims.eri.n_aux,
            if out.exchange.is_some() {
                "Coulomb and exchange apart"
            } else {
                "fused"
            }
        )])
    }
}

/// The `mp2_gradient` step: a host step with no lock.
#[derive(Clone, Copy)]
pub struct Mp2GradientStep;

/// The DF-MP2 gradient on the host (`docs/mp2_gradient.md`, "The
/// gradient"), `n_atom × 3` at `3 A + k`, hartree/bohr,
///
/// ```text
/// dE/dR = Σ D_rel dT + Σ D_rel dV − Σ W dS + Σ Γ d(mn|P)/dR + Σ W_PQ d(P|Q)/dR + dV_nn
/// ```
///
/// D_rel the relaxed density and W the energy-weighted one, both whole;
/// its six terms under `[gradient] terms`; the SCF's final commutator and
/// the Z-vector's true residual, which `gradient.json` records beside it.
pub struct Mp2GradientOutput {
    total: HeapSlab<f64>,
    terms: Option<HeapSlab<f64>>,
    residual: f64,
    response_residual: f64,
}

impl Mp2GradientOutput {
    /// `dE/dR`, the sum of the six terms.
    #[must_use]
    pub fn total(&self) -> &[f64] {
        &self.total
    }

    /// Under `[gradient] terms`, each term by its name: `kinetic`
    /// (`Σ D_rel dT`), `potential` (`Σ D_rel dV`), `overlap` (`−Σ W dS`),
    /// `coulomb` (Γᴶ's three-center term and `Σ Wᴶ d(P|Q)`), `exchange`
    /// (the store's and `Σ Wᴷ d(P|Q)`, the MP2's Γ in it),
    /// `nuclear_repulsion`; none without, and none for a loaded step.
    pub fn terms(&self) -> impl Iterator<Item = (&'static str, &[f64])> {
        let len = self.total.len();
        self.terms
            .iter()
            .flat_map(move |t| TERMS.iter().zip(t.chunks_exact(len.max(1))))
            .map(|(name, term)| (*name, term))
    }

    /// The SCF's final commutator.
    #[must_use]
    pub fn residual(&self) -> f64 {
        self.residual
    }

    /// The Z-vector's true residual, `mp2_response`'s.
    #[must_use]
    pub fn response_residual(&self) -> f64 {
        self.response_residual
    }
}

/// The fields of `gradient.json` a load reads.
#[derive(Deserialize)]
struct GradientRecord {
    residual: f64,
    response_residual: f64,
}

/// `mp2_gradient`'s files into `output` when it writes, at its end,
/// through [`write_record`]: `gradient.json` holds the two residuals.
///
/// # Errors
/// `Io`, naming the file that cannot be written.
fn write_gradient(out: &Mp2GradientOutput, shared: &Shared) -> Status {
    write_record::<Mp2GradientStep>(
        shared,
        out.total(),
        out.terms.as_deref(),
        &[
            ("residual", out.residual),
            ("response_residual", out.response_residual),
        ],
    )
}

impl Step<MainBus> for Mp2GradientStep {
    const NAME: &'static str = "mp2_gradient";
    type Output = Mp2GradientOutput;
    type Reads = (ScfStep, Mp2ResponseStep, Mp2DfGradientStep);

    fn slot(bus: &MainBus) -> &Slot<Mp2GradientOutput> {
        &bus.mp2_gradient
    }

    /// The gradient on the heap, and the six terms under `[gradient]
    /// terms`; D_rel's `n_ao²` in the pinned scratch, the host's one
    /// scratch kind.
    ///
    /// # Errors
    /// `InvalidConfig` for a load beside `[gradient] terms`, and for a
    /// `gradient.json` that is not the record.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Mp2GradientOutput> {
        refuse_beside_terms::<Self>(&shared.config, false)?;
        if shared.config.loads(Self::NAME) {
            read_record::<Self, GradientRecord>(shared, RECORD)?;
        }
        let n = shared.dims.n_ao;
        budget.scratch(GPU0, Kind::Pinned, staging(n * n).0.bytes());
        let len = 3 * shared.dims.n_atom;
        Ok(Mp2GradientOutput {
            total: budget.heap(len),
            terms: terms(&shared.config).then(|| budget.heap(TERMS.len() * len)),
            residual: f64::NAN,
            response_residual: f64::NAN,
        })
    }

    /// D_rel = D + P_AO into the pinned scratch; inside the host pool
    /// `fb-integrals-host`'s kinetic and potential gradients at D_rel, the
    /// overlap's at W, and `Σ W_PQ d(P|Q)/dR` at each W of the pass; then
    /// each term and their sum. Or, loading, the step's files in its
    /// place.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`. A file's `Io`.
    fn run(
        out: &mut Mp2GradientOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let aux = aux_basis::<Self>(shared)?;
        if shared.loads(Self::NAME) {
            read_rows::<Self>(shared, FILE, &mut out.total)?;
            let record = read_record::<Self, GradientRecord>(shared, RECORD)?;
            (out.residual, out.response_residual) = (record.residual, record.response_residual);
            return write_gradient(out, shared);
        }
        let scf = view.read(ScfStep);
        let response = view.read(Mp2ResponseStep);
        let pass = view.read(Mp2DfGradientStep);
        let n = shared.dims.n_ao;
        let mut d_rel = scratch.pinned(GPU0, staging(n * n).1);
        for ((x, d), p) in d_rel.iter_mut().zip(scf.d()).zip(response.p_ao()) {
            *x = d + p;
        }
        let charges = fb_integrals_host::v_potential_en::point_charges(&shared.molecule);
        let basis = &shared.basis;
        let stage = scope!("one-electron terms");
        let (kinetic, potential, overlap) = shared.host_pool().install(|| {
            (
                fb_integrals_host::t_kinetic_gradient::kinetic_gradient(basis, &d_rel),
                fb_integrals_host::v_potential_en_gradient::potential_en_gradient(
                    basis, &charges, &d_rel,
                ),
                fb_integrals_host::s_overlap_gradient::overlap_gradient(basis, response.w_ao()),
            )
        });
        drop(stage);
        let stage = scope!("metric terms");
        let (metric, metric_k) = shared.host_pool().install(|| {
            (
                metric_gradient(aux, pass.w()),
                pass.exchange().map(|(_, w)| metric_gradient(aux, w)),
            )
        });
        drop(stage);
        let nuclear = fb_basis::molecule::nuclear_repulsion_gradient(&shared.molecule);
        let exchange = |i: usize| {
            pass.exchange()
                .zip(metric_k.as_deref())
                .map_or(0.0, |((g, _), m)| g[i] + m[i])
        };
        let term = |t: usize, i: usize| match t {
            0 => kinetic[i],
            1 => potential[i],
            2 => -overlap[i],
            3 => pass.three_center()[i] + metric[i],
            4 => exchange(i),
            _ => nuclear[i],
        };
        let len = out.total.len();
        for i in 0..len {
            out.total[i] = (0..TERMS.len()).map(|t| term(t, i)).sum();
        }
        if let Some(terms) = out.terms.as_mut() {
            for (t, row) in terms.chunks_exact_mut(len.max(1)).enumerate() {
                for (i, x) in row.iter_mut().enumerate() {
                    *x = term(t, i);
                }
            }
        }
        out.residual = scf.residual();
        out.response_residual = response.residual();
        write_gradient(out, shared)
    }
}

/// `gradient.json` and `gradient.npy` (the module doc's "Their files").
impl Files for Mp2GradientStep {
    fn files(_: &Config, dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        Vec::from([(RECORD, Vec::new()), (FILE, Vec::from([dims.n_atom, 3]))])
    }
}

/// The gradient's largest component and its root mean square.
impl Report for Mp2GradientStep {
    const STEP: Self = Mp2GradientStep;

    fn lines(out: &Mp2GradientOutput, _: &Shared) -> Vec<String> {
        let g = out.total();
        let largest = g.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let rms = (g.iter().map(|x| x * x).sum::<f64>() / g.len().max(1) as f64).sqrt();
        Vec::from([format!(
            "mp2_gradient: max |dE/dR| = {largest:.6e}, rms {rms:.6e} hartree/bohr"
        )])
    }
}
