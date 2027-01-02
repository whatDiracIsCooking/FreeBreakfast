//! The `mp2` step (`docs/mp2.md`, "Steps"): `fb-mp2`'s pair phase over
//! B_ia, its block pairs dealt across every GPU, its `Output` the pair
//! energies and their sums. Where the plan holds `mp2_density`, whose
//! walk yields the same pair energies, the step takes them from its
//! `Output` and walks no pairs (`docs/step.md`, "Reads and the
//! optional read").
//!
//! **Their files** are the energy's, `pair_energies.npy` and `mp2.json`
//! (the parent's "Their files"), which this step alone writes, in every
//! chain that holds it.

use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::triangle_len;
use fb_core_gpu::budget::{Budget, Kind, Layout, Lease, LockId, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View, WriteScratch, fan_out};
use fb_mp2::{PairPhase, Share, Sources};

use super::gradient::Mp2DensityStep;
use super::{Energy, Mp2PairsStep, PAIRS_FILE, RECORD, orbitals, orbitals_of};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, StepKind, log_widths};

/// The `mp2` step: all-GPU, reading B_ia and the SCF's orbital energies,
/// and `mp2_density`'s energy where it is planned.
#[derive(Clone, Copy)]
pub struct Mp2Step;

/// The closed-shell DF-MP2 energy: with
/// `(ia|jb) = Σ_Q B_Q,ia B_Q,jb` and `Δ = ε_i + ε_j − ε_a − ε_b` over the
/// active occupied orbitals i, j and the virtuals a, b,
///
/// ```text
/// E_os = Σ_ij Σ_ab (ia|jb)² / Δ
/// E_ss = Σ_ij Σ_ab (ia|jb) [(ia|jb) − (ib|ja)] / Δ
/// E_corr = E_os + E_ss            E = E_scf + E_corr
/// ```
///
/// in hartree, each spin part's pair energies beside their sums.
pub struct Mp2Output {
    energy: Energy,
    phase: PairPhase,
    /// Whether the last run took the energy from `mp2_density`'s walk.
    taken: bool,
}

impl Mp2Output {
    /// The pair energies, `n_occ × n_occ × 2` column-major over the active
    /// occupied orbitals: `e_os(i, j)` at `i + n_occ j` and `e_ss(i, j)`
    /// at `n_occ² + i + n_occ j`, each symmetric, an off-diagonal pair's
    /// energy in both its elements, so each spin part's elements sum to
    /// its energy.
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

    /// Grimme's spin-component-scaled correlation energy,
    /// `6/5 E_os + 1/3 E_ss`.
    #[must_use]
    pub fn scs_correlation(&self) -> f64 {
        self.energy.scs_correlation()
    }

    /// The total energy, the SCF's plus E_corr.
    #[must_use]
    pub fn energy(&self) -> f64 {
        self.energy.energy()
    }

    /// The occupied orbitals left out of the correlation.
    #[must_use]
    pub fn frozen(&self) -> usize {
        self.energy.frozen()
    }

    /// The occupied orbitals a pair block holds, chosen within `[mp2]
    /// mem_per_gpu`.
    #[must_use]
    pub fn block_width(&self) -> usize {
        self.phase.width()
    }

    /// Whether B_ia is held whole on each GPU through the pair phase;
    /// otherwise two blocks of it are uploaded in turn.
    #[must_use]
    pub fn resident(&self) -> bool {
        self.phase.resident()
    }
}

/// The step's scratch on each GPU, the same on every one, one layout for
/// `mem_budget`'s declaration and the body's carving: the active orbital energies, the phase's scratch
/// and the pair energies on the device; pinned, the energies' and the pair
/// energies' host ends and the phase's staging.
struct Tenants {
    device: Layout,
    pinned: Layout,
    /// The active occupied orbitals' energies, then the virtuals'.
    eps: Span<f64>,
    scratch: Span<f64>,
    pairs: Span<f64>,
    h_eps: Span<f64>,
    h_pairs: Span<f64>,
    staging: Span<f64>,
}

/// The layout at `o` active occupied orbitals and `v` virtuals.
fn tenants(phase: &PairPhase, o: usize, v: usize) -> Tenants {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    Tenants {
        eps: device.span(o + v),
        scratch: device.span(phase.device_len()),
        pairs: device.span(2 * o * o),
        h_eps: pinned.span(o + v),
        h_pairs: pinned.span(2 * o * o),
        staging: pinned.span(phase.staging_len()),
        device,
        pinned,
    }
}

impl Step<MainBus> for Mp2Step {
    const NAME: &'static str = "mp2";
    /// The ring stream a GPU's share of the pair phase uploads B_ia's
    /// blocks on.
    const STREAMS: usize = 1;
    type Output = Mp2Output;
    type Reads = (ScfStep, Mp2PairsStep, Option<Mp2DensityStep>);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<Mp2Output> {
        &bus.mp2
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The pair phase cut from `[mp2] mem_per_gpu` ([`PairPhase::new`]),
    /// the one limit every GPU is granted, so its block is the narrowest
    /// any GPU's grant allows: on every GPU its device scratch, B_ia whole
    /// or two blocks of it and V, declared at what the phase takes, with
    /// the orbital energies and that GPU's pair energies beside it and
    /// their pinned ends; every GPU's lock; the pair energies on the heap.
    /// The same bytes where the plan holds `mp2_density` and the phase
    /// never runs, since the budget does not learn whether it is planned
    /// (`docs/step.md`, "Reads and the optional read").
    ///
    /// # Errors
    /// `InvalidConfig` with no `[mp2]` and for a limit that holds no pair
    /// block, which setup refuses first.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Mp2Output> {
        let options = shared.options::<Self>();
        let (_, o, v) = orbitals_of::<Self>(shared)?;
        let dims = &shared.dims;
        let limit = options.limit(dims);
        let grant = usize::try_from(limit).unwrap_or(usize::MAX);
        let phase = PairPhase::new(dims.eri.n_aux, o, v, grant).ok_or_else(|| {
            Error::config(format!(
                "[mp2] mem_per_gpu = {limit} holds no pair block of {o} occupied and {v} virtual \
                 orbitals over {} aux functions",
                dims.eri.n_aux
            ))
        })?;
        let t = tenants(&phase, o, v);
        for gpu in 0..budget.gpus() {
            budget.scratch(gpu, Kind::Device, t.device.bytes());
            budget.scratch(gpu, Kind::Pinned, t.pinned.bytes());
        }
        budget.locks((0..budget.gpus()).map(LockId::Gpu));
        Ok(Mp2Output {
            energy: Energy::budget::<Self>(shared, budget)?,
            phase,
            taken: false,
        })
    }

    /// The pair phase over B_ia at the SCF's orbital energies, its block
    /// pairs dealt across the GPUs ([`PairPhase::run_share`]), each GPU's
    /// share enqueued on its thread of the fan-out and its pair energies
    /// read once after its last enqueue; the host gathers them by pair
    /// ([`PairPhase::gather`]) and sums them in the one order
    /// ([`fb_mp2::sum`]), whatever the GPU count. Where the plan holds
    /// `mp2_density` and it walked the pairs, its pair energies and sums in
    /// their place, its walk being the same pairs' in the same order; where
    /// it loaded, which reads no energy, the walk.
    ///
    /// # Errors
    /// A share's ([`PairPhase::run_share`]) or a copy's failure, the first
    /// GPU's in GPU order; `InvalidConfig` with no device.
    fn compute(
        out: &mut Mp2Output,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let (frozen, o, v) = orbitals_of::<Self>(shared)?;
        out.taken = false;
        if let Some(density) = view.read_optional(Mp2DensityStep).filter(|d| d.walked) {
            let (to, from) = (&mut out.energy, &density.energy);
            to.pairs.copy_from_slice(&from.pairs);
            (to.opposite_spin, to.same_spin, to.scf) =
                (from.opposite_spin, from.same_spin, from.scf);
            out.taken = true;
            return Ok(());
        }
        if streams.gpus().is_empty() {
            return Err(Error::config("the mp2 step runs on a device"));
        }
        let scf = view.read(ScfStep);
        let pairs = view.read(Mp2PairsStep);
        let b_ia = pairs.b();
        let eps_host = &scf.epsilon()[frozen..frozen + o + v];
        let phase = out.phase;
        let options = shared.options::<Self>();
        let (w, blocks) = (phase.width(), o.div_ceil(phase.width()));
        log_widths::<Self>(
            format_args!(
                "pair blocks of {w} of the {o} active occupied, {blocks} blocks and {} block \
                 pairs, B_ia {}, within {} B ([mp2] mem_per_gpu{})",
                triangle_len(blocks),
                if phase.resident() {
                    "resident"
                } else {
                    "streamed"
                },
                options.limit(&shared.dims),
                if options.mem_per_gpu.is_some() {
                    ""
                } else {
                    " unset: the larger of its default and the least"
                }
            ),
            w == 1 && w < o,
        );
        // A GPU's resources and its ring stream, in GPU order.
        let work: Vec<_> = held.all_gpus().into_iter().zip(streams.gpus()).collect();
        let n = work.len();
        let shares = fan_out(work, |(gpu, its)| {
            let k = gpu.gpu();
            // The layout is every GPU's; a lease carves a span once.
            let t = tenants(&phase, o, v);
            let ring = (its.streams().first())
                .ok_or_else(|| Error::config("the mp2 step has a ring stream a GPU"))?;
            // The active orbital energies, from the SCF's host copy; the
            // `Pending` is dropped, its pinned end a tenant of the lease.
            let mut staged = scratch.pinned(k, t.h_eps);
            staged.copy_from_slice(eps_host);
            let mut eps = scratch.device(k, t.eps);
            drop(gpu.stream().upload(&mut eps, staged)?);
            let mut on_device = scratch.device(k, t.pairs);
            // The staging comes home, its last copy waited for by the phase.
            phase.run_share(
                Share {
                    k,
                    n_gpus: n,
                    gpu,
                    ring,
                },
                scratch.pinned(k, t.staging),
                &Sources {
                    b_ia,
                    eps_occ: part(&eps, 0, o),
                    eps_vir: part(&eps, o, v),
                },
                &mut scratch.device(k, t.scratch),
                &mut on_device,
            )?;
            let read = gpu
                .stream()
                .download(scratch.pinned(k, t.h_pairs), &on_device)?;
            #[expect(
                clippy::disallowed_methods,
                reason = "the mp2 step reads each GPU's pair energies on the host, to gather, sum and write them, after that GPU's last enqueue (docs/gpu_layer.md, \"The runtime\")"
            )]
            let host = read.sync();
            host
        })?;
        // Every pair from the GPU that ran its block pair, laid out by
        // pair: the sum's order holds no trace of the deal.
        let shares: Vec<&[f64]> = shares.iter().map(|host| &host[..2 * o * o]).collect();
        phase.gather(&shares, out.energy.pairs_mut());
        out.energy.finish(scf.energy());
        Ok(())
    }

    fn load(
        out: &mut Mp2Output,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &Mp2Output,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `mp2.json` and `pair_energies.npy` (the module doc's "Their files"):
/// the record the energies, the SCS ones, the SCF's, and the orbitals and
/// the blocks the pair phase was cut at, of which a load reads the
/// energies' two parts and the SCF's.
///
/// The energies, the SCS one beside them, and the frozen orbitals.
impl Entry for Mp2Step {
    type Options = super::options::Mp2Table;
    const KIND: StepKind = StepKind::Energy;

    fn files(config: &Config, dims: &Dims) -> Vec<File<Mp2Output>> {
        let (_, o, _) = orbitals(config, dims).unwrap_or_default();
        let pairs: HostArray<Mp2Output> = (
            |out| out.energy.pair_energies(),
            |out| out.energy.pairs_mut(),
        );
        Vec::from([
            File::<Mp2Output>::record(
                RECORD,
                |out, shared| (out.energy).record(shared, out.block_width(), out.resident()),
                |out, _, record| out.energy.read(record),
            ),
            File::host(PAIRS_FILE, Vec::from([o, o, 2]), false, pairs),
        ])
    }

    fn lines(out: &Mp2Output, shared: &Shared) -> Vec<String> {
        let (_, o, v) = orbitals(&shared.config, &shared.dims).unwrap_or_default();
        let [energies, total] = out.energy.lines(Self::NAME);
        let walk = if out.taken {
            String::from("the energy taken from mp2_density's walk")
        } else {
            format!(
                "pair blocks of {} occupied, B_ia {}",
                out.block_width(),
                if out.resident() {
                    "resident"
                } else {
                    "streamed"
                }
            )
        };
        Vec::from([
            format!(
                "mp2: {} frozen, {o} active occupied and {v} virtual orbitals; {walk}",
                out.frozen(),
            ),
            energies,
            total,
        ])
    }
}
