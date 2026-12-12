//! The response groups of the closed-shell DF-RHF cubic force constants
//! that need no second-derivative integral (`docs/cubic.md`, "The four
//! groups", "The passes" items 4 and 5, "Steps"): E1's derivative J/K and
//! one-electron terms, and E0, each `(3 n_atom)³` in hartree/bohr³ at
//! `(x 3 n_atom + y) 3 n_atom + z`, `x = 3 A + k`, in the atoms' order,
//! symmetric by construction. On every GPU under the manager's lock, its
//! BLAS on gpu0.
//!
//! The body is `fb-integrals`' [`EriManager::rhf_cubic_response`]: its
//! module doc has E1 and E0, their passes and what they hold. This step
//! is its wrapper: the widths, the budget, its first line and the files.
//!
//! **The widths** are the step's own (`docs/cubic.md`, "What it holds"):
//! the run the widest, at most every atom, and at it the block of left
//! factors the widest, at most every one, whose buffers on gpu0, the run's
//! `v^z` (`n_aux n_occ²` a coordinate) the largest at scale, fit beside
//! the least of the calls a run makes within `[eri] mem_per_gpu`, as
//! `df_cubic`'s run is planned; unset, the Hessian's limit (the larger of
//! 2 GiB and the least a Hessian runs at) raised to a run of one atom at a
//! block of every left factor, one pass over B a run; a run of one atom
//! is logged at `warn`. The run is widened first, at a block of one and
//! `B^[z]` an atom at a time: a run half-transforms B by every left factor
//! again, a block only makes fewer passes. Then the block, and last the
//! slab of `B^[z]`, at most the run, since a narrower slab only walks the
//! derivative integrals' cells again.
//! The derivative J/K takes its own blocks within the run. A width changes
//! only the order of the sums. The run logs one line of its widths before
//! its first group, the run, the block, the slab and the bytes they were
//! sized within, at `info`, or at `warn` for a run of one atom short of
//! every one, as `hessian_response` logs its batch. At `debug` a line,
//! flushed, as the derivative J/K carries each run's block of left
//! factors: the stamps time its walk and sums.
//!
//! **Its files** ([`cube_files`]), each a group `(3 n_atom)³` in C order
//! as held, written by the generic write under `[cubic_response] write`
//! and read into the groups by the generic load, which makes no pass
//! over B.

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Lease, widest};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::{CubicResponseSpans, EriManager, FirstDerivatives};

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::cubes::{cube_files, extents_fit};
use crate::steps::eri::EriStep;
use crate::steps::hessian::eri_limit;
use crate::steps::hessian_response::HessianResponseStep;
use crate::steps::hessian_shell::{HessianShellStep, holds_first_derivatives};
use crate::steps::metric::MetricStep;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu, log_widths};

/// The step.
#[derive(Clone, Copy)]
pub struct CubicResponseStep;

/// The two groups on the host, each `(3 n_atom)³` at `(x 3 n_atom + y) 3
/// n_atom + z`, hartree/bohr³, symmetric under every permutation of its
/// indices; and what the run took.
pub struct CubicResponseOutput {
    e1: HeapSlab<f64>,
    e0: HeapSlab<f64>,
    atoms: usize,
    block: usize,
    slab: usize,
    passes: usize,
}

impl CubicResponseOutput {
    /// E1's terms this step takes, `Σ_(xy|z) [⟨D_2^xy, J_d^(z)⟩ + (C U^x_o
    /// | T^z | C U^y_o) · c + ⟨D_2^xy, h^z⟩]` (`docs/cubic.md`, "The passes",
    /// item 4); E1's fit terms are `df_cubic`'s.
    #[must_use]
    pub fn e1(&self) -> &[f64] {
        &self.e1
    }

    /// E0 whole (`docs/cubic.md`, "The four groups").
    #[must_use]
    pub fn e0(&self) -> &[f64] {
        &self.e0
    }

    /// The atoms a run: the widest whose buffers fit beside the run's
    /// calls' least within `[eri] mem_per_gpu` (the module doc's "The
    /// widths").
    #[must_use]
    pub fn atoms(&self) -> usize {
        self.atoms
    }

    /// The left factors a block of the fit terms' passes over B.
    #[must_use]
    pub fn block(&self) -> usize {
        self.block
    }

    /// The passes over B the run made: the derivative J/K's walk, a
    /// derivative transform a run, each orbital-block transform and each
    /// block's [`EriManager::lambda_stack`].
    #[must_use]
    pub fn passes(&self) -> usize {
        self.passes
    }
}

/// The run's widths, `(s, b, a)`, each the [`widest`]: the most atoms a
/// run, `s`, from one to `n_atom`, at a block of one left factor and
/// `B^[z]` an atom at a time; at it the most left factors a block, `b`, at
/// most `3 n_atom`; then the most atoms of `B^[z]` a slab, `a`, at most
/// `s`; each with every BLAS extent a 32-bit index and its [`run_bytes`],
/// the device's alone, within [`run_limit`]. `(0, 0, 0)` when a run of one
/// atom at a block of one does not fit, which `mem_budget` refuses.
fn widths(shared: &Shared) -> (usize, usize, usize) {
    let Some(aux) = shared.aux.as_ref() else {
        return (0, 0, 0);
    };
    let dims = &shared.dims;
    let limit = run_limit(shared, aux);
    let bytes = |w| (run_bytes(shared, aux, w) as usize, 0);
    let atoms: Vec<usize> = (1..=dims.n_atom)
        .filter(|&s| extents_fit(dims, s, 1))
        .collect();
    let Some(s) = widest(&atoms, (limit, limit), |s| bytes((s, 1, 1))) else {
        return (0, 0, 0);
    };
    let blocks: Vec<usize> = (1..=3 * dims.n_atom)
        .filter(|&b| extents_fit(dims, s, b))
        .collect();
    let b = widest(&blocks, (limit, limit), |b| bytes((s, b, 1))).unwrap_or(0);
    let a = widest(&Vec::from_iter(1..=s), (limit, limit), |a| bytes((s, b, a))).unwrap_or(0);
    (s, b, a)
}

/// The bytes a run of `s` atoms at blocks of `b` left factors is sized
/// within: `[eri] mem_per_gpu`, or unset the Hessian's limit
/// ([`eri_limit`], the larger of 2 GiB and the least a Hessian runs at)
/// raised to a run of one atom at a block of every left factor and
/// `B^[z]` an atom at a time, so an unset key runs a large molecule at the
/// narrowest run, one pass over B, rather than refusing it.
fn run_limit(shared: &Shared, aux: &BasisSet) -> u64 {
    match shared.options::<EriStep>().mem_per_gpu {
        Some(limit) => limit,
        None => {
            let every = 3 * shared.dims.n_atom;
            eri_limit(shared).max(run_bytes(shared, aux, (1, every, 1)))
        }
    }
}

/// A run's bytes at [`widths`]' `(s, b, a)`: the step's own buffers on
/// gpu0 ([`CubicResponseSpans::own`]) beside the least of the calls a run
/// makes of the ERI buffer ([`EriManager::rhf_cubic_response_least`]), as `df_cubic`'s run is sized beside
/// its call's.
fn run_bytes(shared: &Shared, aux: &BasisSet, (s, b, a): (usize, usize, usize)) -> u64 {
    let least =
        EriManager::rhf_cubic_response_least(&shared.dims.eri, aux, shared.dims.n_beta, (s, b)).0;
    (least + spans(shared, (s, b, a)).own()) as u64
}

/// The call's scratch at the widths `(s, b, a)` ([`CubicResponseSpans`]).
fn spans(shared: &Shared, widths: (usize, usize, usize)) -> CubicResponseSpans {
    let dims = &shared.dims;
    CubicResponseSpans::new(&dims.eri, (dims.n_atom, dims.n_beta), widths)
}

impl Step<MainBus> for CubicResponseStep {
    const NAME: &'static str = "cubic_response";
    type Output = CubicResponseOutput;
    type Reads = (
        EriStep,
        ScfStep,
        MetricStep,
        HessianShellStep,
        HessianResponseStep,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CubicResponseOutput> {
        &bus.cubic_response
    }

    /// Its calls' least of the ERI buffer at its widths, a run of one atom
    /// at a block of one left factor where none fits: the first-order
    /// derivative J/K, the derivative transform, the run's transform and
    /// the stack's (`calls_least`). And of `hessian_response`, S^x and
    /// `F^[x]` kept and the CPHF's tolerance tightened
    /// ([`ResponseRequest`](crate::ResponseRequest)).
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        let d = &shared.dims;
        let (Some(aux), Ok(())) = (&shared.aux, EriManager::derivatives_reach(&d.eri)) else {
            return;
        };
        let (s, b, _) = widths(shared);
        let (device, pinned) =
            EriManager::rhf_cubic_response_least(&d.eri, aux, d.n_beta, (s.max(1), b.max(1)));
        on.bytes(EriStep, device, pinned);
        on.request(HessianResponseStep, crate::steps::cubes::REQUEST);
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The two groups on the heap, `(3 n_atom)³` doubles each; its scratch
    /// on gpu0 (the derivative J/K's and the derivative transform's
    /// records, the left factors, the fit's constants, an atom's `B^[z]`, a
    /// run's `v^z`, a block's Λ, the occupied-column stacks, a run's S^x
    /// and κ^x and their accumulator) at the run's widths (the module
    /// doc's "The widths"), the pinned staging and the run's `ṽ^z` on the
    /// host; the manager's lock and every GPU's.
    ///
    /// # Errors
    /// `Unsupported` for an open shell, for a basis past the derivative
    /// kernels' reach ([`EriManager::derivatives_reach`]), and, naming
    /// `[eri] mem_per_gpu` and its value, when it holds no run of one atom
    /// at a block of one left factor beside the run's calls' least, or an
    /// extent passes a 32-bit index. `InvalidConfig` without `[eri]`.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CubicResponseOutput> {
        let dims = &shared.dims;
        if dims.n_alpha != dims.n_beta {
            return Err(Error::unsupported(format!(
                "the {} step takes a closed shell, not {} alpha and {} beta electrons",
                Self::NAME,
                dims.n_alpha,
                dims.n_beta
            )));
        }
        let aux = aux_basis::<Self>(shared)?;
        let eri = shared.options::<EriStep>();
        EriManager::derivatives_reach(&dims.eri)?;
        let o = dims.n_beta;
        let (s, b, a) = widths(shared);
        let fits = s > 0
            && EriManager::jk_derivative_fits(&dims.eri, aux, eri.mem_per_gpu, o, budget.gpus())
            && EriManager::transform_derivative_fits(&dims.eri, aux, (o, o), eri.mem_per_gpu)
                .is_ok();
        if !fits {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {}: it holds no {} run of one atom and block of one left \
                 factor beside its calls' least, or an extent passes a 32-bit index; raise it",
                run_limit(shared, aux),
                Self::NAME
            )));
        }
        let (device, pinned) = spans(shared, (s, b, a)).bytes();
        budget.scratch(GPU0, Kind::Device, device);
        budget.scratch(GPU0, Kind::Pinned, pinned);
        lock_eri_and_every_gpu(budget);
        let x = 3 * dims.n_atom;
        Ok(CubicResponseOutput {
            e1: budget.heap(x * x * x),
            e0: budget.heap(x * x * x),
            atoms: s,
            block: b,
            slab: a,
            passes: 0,
        })
    }

    /// The widths' line, then [`EriManager::rhf_cubic_response`]: the left
    /// factors and the MO stacks on gpu0, E0's MO products, E0's fit terms
    /// a run of atoms at a time, then E1's derivative J/K and one-electron
    /// terms.
    ///
    /// # Errors
    /// The manager's calls', a copy's, a gemm's or a trsm's failure.
    fn compute(
        out: &mut CubicResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let aux = aux_basis::<Self>(shared)?;
        let dims = &shared.dims;
        let (n, q) = (dims.n_ao, dims.eri.n_aux);
        let (s, b, a) = (out.atoms, out.block, out.slab);
        let key = match shared.options::<EriStep>().mem_per_gpu {
            Some(_) => "[eri] mem_per_gpu",
            None => "[eri] mem_per_gpu unset: the Hessian's limit raised to one pass over B a run",
        };
        let wider = if s < dims.n_atom {
            "; a larger [eri] mem_per_gpu widens them"
        } else {
            ""
        };
        log_widths::<Self>(
            format_args!(
                "runs of {s} of the {} atoms, blocks of {b} left factors and B^[z] {a} atoms a \
                 slab, the widest within {} B ({key}){wider}",
                dims.n_atom,
                run_limit(shared, aux)
            ),
            s == 1 && s < dims.n_atom,
        );
        let scf = view.read(ScfStep);
        let manager = view.read(EriStep);
        let manager = manager.fitted()?;
        let store = view.read(HessianShellStep);
        let response = view.read(HessianResponseStep);
        let [s_first, f_first] = response.first_order();
        let derivatives = if holds_first_derivatives(shared) {
            let stores = [
                store.overlap_first(),
                store.kinetic_first(),
                store.potential_first(),
            ];
            FirstDerivatives::Stored(store.layout(), stores)
        } else {
            FirstDerivatives::Built(&shared.molecule)
        };
        let mut passes = 0;
        manager.rhf_cubic_response(
            &dims.eri,
            (&shared.basis, aux, shared.host_pool()),
            held,
            (scratch, spans(shared, (s, b, a))),
            (part(scf.c_device(), 0, n * n), scf.epsilon()),
            (dims.n_atom, dims.n_beta),
            (s_first, f_first, response.u()),
            (
                store.metric_first(),
                part(&view.read(MetricStep).gpus()[GPU0], 0, q * q),
            ),
            derivatives,
            [&mut out.e1, &mut out.e0],
            &mut passes,
        )?;
        out.passes = passes;
        Ok(())
    }

    fn load(
        out: &mut CubicResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &CubicResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// Its two groups' files (the module doc's "Its files").
impl Entry for CubicResponseStep {
    type Options = crate::StepTable;
    fn files(_: &Config, dims: &Dims) -> Vec<File<CubicResponseOutput>> {
        let groups: [(&str, HostArray<CubicResponseOutput>); 2] = [
            ("cubic_response_e1.npy", (|o| &o.e1, |o| &mut o.e1)),
            ("cubic_response_e0.npy", (|o| &o.e0, |o| &mut o.e0)),
        ];
        cube_files(dims, groups)
    }
}
