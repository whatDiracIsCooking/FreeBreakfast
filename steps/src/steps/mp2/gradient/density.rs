//! The `mp2_density` step (`docs/mp2_gradient.md`, "Steps"): `fb-mp2`'s
//! density phase over B_ia, its occupied blocks dealt across every GPU,
//! its `Output` Γ_ia on the host heap and the unrelaxed density's two
//! blocks.
//!
//! **Their files** (the parent's "Their files"): `mp2_gamma.npy`, Γ_ia,
//! `n_aux × n_vir × n_act`; `mp2_density_occupied.npy`, P_ij,
//! `n_act × n_act`; and `mp2_density_virtual.npy`, P_ab, `n_vir × n_vir`.
//! And the energy's `mp2.json` and `pair_energies.npy`, as `mp2` writes
//! them, under `[mp2] write`, on by default; its load reads all five.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Layout, Lease, LockId, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View, fan_out};
use fb_mp2::DensityPhase;

use super::{orbitals_of, slab_len, write_files};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::mp2::{Energy, Mp2PairsStep, Mp2Step, orbitals};
use crate::steps::scf::ScfStep;
use crate::steps::{Files, Report, log_widths, read_file, table};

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
