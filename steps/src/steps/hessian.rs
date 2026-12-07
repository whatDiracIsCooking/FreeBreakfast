//! The closed-shell DF-RHF Hessian after the gradient (`docs/hessian.md`,
//! "Steps"): `df_hessian`, the [`EriManager`]'s explicit pass and cross
//! terms at the SCF's occupied C and the gradient pass's fitted pairs, and
//! `M¹`, the metric's first derivative, gathered from `hessian_shell`'s
//! store; and `hessian` on gpu0, the metric's `Σ W d²(P|Q)` at the pass's W, the sum
//! of the five terms, its symmetrized form, the dipole derivative and,
//! under `[hessian] moment_derivatives`, the quadrupole's and the
//! octupole's, the harmonic analysis with the IR intensities and the
//! products. Every term and the sum are `3 n_atom × 3 n_atom`, element
//! `(x, y)` at `x 3 n_atom + y` with `x = 3 A + k`, in hartree/bohr², in
//! the atoms' order.
//!
//! **Their files** (`docs/step_files.md`, "Files"), each written at the
//! step's end when it writes, under a temporary name then renamed, and
//! read in place of the work by its load, which writes the bytes it read:
//!
//! - `df_hessian` (off by default): `three_center_hessian.npy`, the
//!   explicit pass's three-center term, `coulomb_cross_hessian.npy` and
//!   `exchange_cross_hessian.npy`, the two cross terms, each
//!   `3 n_atom × 3 n_atom` in C order as it is held. Under `[hessian]
//!   terms` the three-center term holds Coulomb's alone, which no file
//!   says, so a write or a load beside it is refused at setup.
//! - `hessian` (on by default): `hessian.npy`, the symmetrized total, and
//!   `hessian.json`, whose `asymmetry`, `sum_rule` and `gradient_max_abs`
//!   a load reads and whose `cphf`, `frequencies`, `intensities`,
//!   `dipole_derivative`, `polarizability`, `quadrupole_derivative`,
//!   `octupole_derivative` and `terms` are a report's, never read back: a
//!   loaded step takes the CPHF's record, U, the moments' response terms
//!   and the polarizability from `hessian_response`, as a run does, and forms the moments' derivatives
//!   and runs the harmonic analysis again on the total it read. A load beside `[hessian] terms`
//!   is refused at setup: the terms are in no file a load reads.
//!
//! [`EriManager`]: crate::EriManager

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{
    Budget, DeviceBuf, DeviceScratch, HeapSlab, Kind, Layout, Lease, LockId, PinnedScratch, Span,
};
use fb_core_gpu::device::{GpuResources, part};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{
    DEFAULT_MEM_PER_GPU, EriManager, HessianInto, Localized, ResidentScratch,
};
use fb_integrals_host::df_metric_hessian::{metric_first_gather, metric_hessian};
use fb_integrals_host::r_moment::{components, moment_into};
use fb_integrals_host::r_moment_gradient::moment_gradient;
use fb_integrals_host::s_overlap_gradient::overlap_gradient;
use fb_integrals_host::v_potential_en::point_charges;
use fb_recipes::harmonic::Harmonic;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::bus::{Config, Dims, LocalizationTable, MainBus, Shared};
use crate::steps::df_cubic::DfCubicStep;
use crate::steps::eri::EriStep;
use crate::steps::gradient::{DfGradientStep, GradientStep};
use crate::steps::hessian_response::{HessianResponseStep, batch_least};
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::localization::{Block, BlockLayout, block_layout, localize_block};
use crate::steps::one_electron_hessian::OneElectronHessianStep;
use crate::steps::overlap::OverlapStep;
use crate::steps::scf::{ScfOutput, ScfStep};
use crate::steps::{
    Files, GPU0, OP_N, OP_T, Report, aux_basis, lock_eri_and_every_gpu, log_widths, read_file,
    read_record, table, write_file,
};
use crate::write::write_json;

/// Step `S`'s file `file`, a `3 n_atom × 3 n_atom` at `x 3 n_atom + y`,
/// written in C order as it is held when the step writes, at its end,
/// under a temporary name then renamed ([`fb_io::npy::write_npy_c`]).
/// Nothing with `output` unset (a test's).
///
/// # Errors
/// `Io`, naming the file that cannot be written.
pub(crate) fn write_square<S: Step<MainBus>>(shared: &Shared, file: &str, h: &[f64]) -> Status {
    let config = &shared.config;
    let x = 3 * shared.dims.n_atom;
    match &config.output {
        Some(dir) if config.writes(S::NAME) => fb_io::npy::write_npy_c(&dir.join(file), &[x, x], h),
        _ => Ok(()),
    }
}

/// Step `S`'s file `file` from `input`, a `3 n_atom × 3 n_atom`, into `h`
/// at `x 3 n_atom + y`, for its load; setup checked its shape.
///
/// # Errors
/// [`fb_io::npy::read_npy_c_into`]'s: `Io` for a file gone or cut short
/// since setup.
pub(crate) fn read_square<S: Step<MainBus>>(shared: &Shared, file: &str, h: &mut [f64]) -> Status {
    let input = shared
        .config
        .input
        .as_ref()
        .ok_or_else(|| Error::config(format!("[{}] load = true with no input", S::NAME)))?;
    let x = 3 * shared.dims.n_atom;
    fb_io::npy::read_npy_c_into(&input.join(file), &[x, x], h)
}

/// The three-center term's file.
const THREE_CENTER: &str = "three_center_hessian.npy";
/// The two cross terms' files, Coulomb's then exchange's.
const CROSS: [&str; 2] = ["coulomb_cross_hessian.npy", "exchange_cross_hessian.npy"];

/// The `df_hessian` step: the explicit pass and the cross terms of the
/// DF-RHF Hessian's two-electron explicit part (`docs/hessian.md`, "The
/// equations", "The passes", items 1 and 2), on every GPU under the
/// [`EriManager`]'s lock: [`EriManager::hessian`] at the SCF's occupied C
/// and the fitted occupied pairs `df_gradient` left, with M¹, the metric's
/// first derivative, gathered on the host pool from `hessian_shell`'s
/// store by aux shell pair into pinned scratch (bitwise the matrix
/// [`metric_derivative_into`] builds) and uploaded to gpu0 for the cross
/// terms. Under `[hessian] terms` the pass
/// is split into its Coulomb and exchange parts. The ERI buffer holds the
/// cross terms' batch of occupied columns: the `eri` step makes the
/// manager at the most columns `[eri] mem_per_gpu` holds. The pass and the cross terms span
/// every GPU of the run (`docs/hessian.md`, "Every GPU").
///
/// The store always holds M¹ where this step runs: `hessian_shell` drops
/// its second derivatives and then S's, T's and V's first past the host
/// cap, and refuses the plan when M¹ alone is past it.
///
/// [`EriManager`]: crate::EriManager
/// [`EriManager::hessian`]: crate::EriManager::hessian
/// [`metric_derivative_into`]: fb_integrals_host::df_metric_hessian::metric_derivative_into
#[derive(Clone, Copy)]
pub struct DfHessianStep;

/// The explicit pass's terms on the host, each `3 n_atom × 3 n_atom`: the
/// three-center term `Σ Γ d²(mn|P)` over `Γᴶ + Γᴷ`, or over `Γᴶ` with
/// exchange's apart under `[hessian] terms`; and the cross terms,
/// Coulomb's `g^xᵀ M⁻¹ g^y` and exchange's `−2 Σ_ij R^xᵀ_ij M⁻¹ R^y_ij`.
pub struct DfHessianOutput {
    three_center: HeapSlab<f64>,
    exchange: Option<HeapSlab<f64>>,
    cross: [HeapSlab<f64>; 2],
    pairs: usize,
}

impl DfHessianOutput {
    /// The three-center term `Σ Γ d²(mn|P)`: over `Γᴶ + Γᴷ`, or over `Γᴶ`
    /// alone under `[hessian] terms`.
    #[must_use]
    pub fn three_center(&self) -> &[f64] {
        &self.three_center
    }

    /// The cross terms, Coulomb's `g^xᵀ M⁻¹ g^y` and exchange's
    /// `−2 Σ_ij R^xᵀ_ij M⁻¹ R^y_ij`.
    #[must_use]
    pub fn cross(&self) -> [&[f64]; 2] {
        [&self.cross[0], &self.cross[1]]
    }

    /// The occupied pairs exchange's cross term was built over: `n_occ²`,
    /// or fewer under `[hessian] cross_pair_threshold`; 0 when loaded.
    #[must_use]
    pub fn cross_pairs(&self) -> usize {
        self.pairs
    }
}

/// The bytes the Hessian's batches are sized within, a GPU's: `[eri]
/// mem_per_gpu` when it is set; unset, the larger of
/// [`DEFAULT_MEM_PER_GPU`] and the least its steps run at, a response
/// batch of one atom, its derivative J/K run and its pass, device or
/// pinned ([`batch_least`]), a cross terms' batch of one occupied
/// column ([`EriManager::hessian_least`]), and with `[cubic]` within the
/// cubic kernels' reach `df_cubic`'s run of one coordinate beside its
/// first-order call's least, at one GPU or several
/// ([`DfCubicStep::mem_per_gpu`]).
/// So the unset key never refuses a Hessian for its batches: the `eri`
/// step makes the manager's buffer at least that run and that batch, and
/// the plan is accepted or refused on the device cap, as any charge is
/// (`docs/hessian.md`, "What it holds"). It is a function of the plan, so
/// the batches and accept or refuse need no device. Without an aux basis,
/// or past the derivative kernels, which the steps refuse, the key or the
/// default.
///
/// [`EriManager::hessian_least`]: crate::EriManager::hessian_least
pub(crate) fn eri_limit(shared: &Shared) -> u64 {
    let set = shared.config.eri.as_ref().and_then(|eri| eri.mem_per_gpu);
    let dims = &shared.dims;
    match (set, shared.aux.as_ref()) {
        (Some(limit), _) => limit,
        (None, Some(aux)) if EriManager::derivatives_reach(&dims.eri).is_ok() => {
            let run = batch_least(shared, aux, 1);
            let cross = EriManager::hessian_least(&dims.eri, aux, dims.n_beta, 1).0;
            // The several GPUs' copies are the same at any count past one.
            let cubic = (shared.config.cubic.is_some()
                && EriManager::cubic_reach(&dims.eri).is_ok())
            .then(|| [1, 2].map(|gpus| DfCubicStep::mem_per_gpu(dims, aux, gpus, 1)))
            .map_or(0, |[one, more]| one.max(more));
            DEFAULT_MEM_PER_GPU
                .max(run.0.max(run.1).max(cross) as u64)
                .max(cubic)
        }
        (None, _) => DEFAULT_MEM_PER_GPU,
    }
}

/// The occupied columns of the cross terms' batch the ERI buffer holds:
/// the most, from one to `n_occ`, whose [`EriManager::hessian_least`] is
/// within the Hessian's limit ([`eri_limit`]); 0 when not even one is,
/// which `df_hessian` refuses. The `eri` step makes the manager at this
/// many, so the two agree.
///
/// [`EriManager::hessian_least`]: crate::EriManager::hessian_least
pub(crate) fn cross_columns(shared: &Shared) -> usize {
    let (Some(aux), Some(_)) = (shared.aux.as_ref(), shared.config.eri.as_ref()) else {
        return 0;
    };
    let dims = &shared.dims;
    let limit = eri_limit(shared);
    (1..=dims.n_beta)
        .take_while(|&s| {
            EriManager::hessian_least(&dims.eri, aux, dims.n_beta, s).0 as u64 <= limit
        })
        .last()
        .unwrap_or(0)
}

/// `df_hessian`'s scratch on each GPU: [`EriManager::hessian_scratch`]'s
/// bytes at its one Coulomb pair at the start of each kind, then on gpu0
/// M¹, `3 n_aux²`, its pinned host end, and the pair's fitted vector d,
/// `n_aux` pinned; under `[hessian] cross_pair_threshold`, gpu0's
/// [`Localizing`] after them. One layout for `mem_budget`'s declaration
/// and `run`'s carving.
fn df_hessian_layout(
    shared: &Shared,
    gpu: usize,
) -> (Layout, Layout, Option<[Span<f64>; 3]>, Option<Localizing>) {
    let dims = &shared.dims;
    let (device_bytes, pinned_bytes) =
        EriManager::hessian_scratch(&dims.eri, dims.n_atom, 1, (0, 0));
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _: Span<u8> = device.span(device_bytes);
    let _: Span<u8> = pinned.span(pinned_bytes);
    let q = dims.eri.n_aux;
    let m1 = (gpu == GPU0).then(|| {
        [
            device.span(3 * q * q),
            pinned.span(3 * q * q),
            pinned.span(q),
        ]
    });
    let threshold = (shared.config.hessian.as_ref()).and_then(|h| h.cross_pair_threshold);
    let localizing = (gpu == GPU0 && threshold.is_some()).then(|| {
        let (n, o) = (dims.n_ao, dims.n_beta);
        Localizing {
            block: block_layout(&mut device, &mut pinned, n, dims.n_atom, o),
            c: device.span(n * o),
            w: device.span(n * o),
            u: device.span(o * o),
            h_c: pinned.span(n * o),
            h_w: pinned.span(n * o),
            h_u: pinned.span(o * o),
            h_sorted: pinned.span(o * o),
            h_centroids: pinned.span(4 * o),
            h_order: pinned.span(o),
        }
    });
    (device, pinned, m1, localizing)
}

/// gpu0's scratch for the cross terms' localized orbitals: the
/// localization's block ([`block_layout`] at `n_occ`), `C_loc` as it
/// leaves it and then `C_o U` (`n_ao × n_occ`), `W = S C_loc`, U
/// (`n_occ²`), and pinned, `C_loc`, W, U, U sorted, each orbital's
/// centroid and its place on the axis, and the order.
struct Localizing {
    block: BlockLayout,
    c: Span<f64>,
    w: Span<f64>,
    u: Span<f64>,
    h_c: Span<f64>,
    h_w: Span<f64>,
    h_u: Span<f64>,
    h_sorted: Span<f64>,
    h_centroids: Span<f64>,
    h_order: Span<i32>,
}

/// The cross terms' localized orbitals on gpu0 (`docs/hessian.md`, "The
/// passes", item 2): the SCF's occupied C localized by Pipek-Mezey at
/// the localization's defaults but a looser stop (any orthogonal U is
/// exact, a closer one only drops more pairs), then `U = C_oᵀ S C_loc`
/// and `W = S C_loc` down; each orbital's Mulliken centroid `Σ_A R_A
/// Σ_{μ ∈ A} C_μi W_μi`, U's columns sorted by the centroids' place along
/// their principal axis into `h_sorted`, and that U up and `C_o U` into
/// `c`, the cross terms' factors.
///
/// # Errors
/// An enqueue's, a copy's or the localization's failure
/// (`MaxIterationsExceeded` past its sweeps).
#[allow(clippy::too_many_lines, reason = "the localization, step for step")]
fn localize<'l>(
    gpu: &mut GpuResources,
    shared: &Shared,
    scratch: &'l Lease<'_>,
    spans: Localizing,
    (scf, s): (&ScfOutput, &DeviceBuf<f64>),
) -> Result<(DeviceScratch<'l, f64>, PinnedScratch<'l, f64>)> {
    let dims = &shared.dims;
    let (n, o) = (dims.n_ao, dims.n_beta);
    // In range: the localization's check and the ERI's sizing hold n o and
    // o² within i32.
    let (ni, oi) = (n as i32, o as i32);
    let mut options = LocalizationTable::default();
    (options.max_sweeps, options.functional_tolerance) = (1000, 1e-8);
    let mut staged = scratch.pinned(GPU0, spans.block.h_input);
    staged[..n * o].copy_from_slice(&scf.c()[..n * o]);
    staged[n * o..].copy_from_slice(&scf.epsilon()[..o]);
    let mut input = scratch.device(GPU0, spans.block.input);
    drop(gpu.stream().upload(&mut input, staged)?);
    let mut h_c = scratch.pinned(GPU0, spans.h_c);
    localize_block(
        gpu,
        shared,
        scratch,
        spans.block.spans,
        &Block {
            options: &options,
            s,
            input: &input,
            n,
            m: o,
        },
        &mut h_c,
    )?;
    let (mut c, mut w, mut u) = (
        scratch.device(GPU0, spans.c),
        scratch.device(GPU0, spans.w),
        scratch.device(GPU0, spans.u),
    );
    let c_o = part(scf.c_device(), 0, n * o);
    let h_c = turn_read!(gpu.stream().upload(&mut c, h_c)?)?;
    gpu.gemm(OP_N, OP_N, ni, oi, ni, 1.0, s, ni, &c, ni, 0.0, &mut w, ni)?;
    gpu.gemm(
        OP_T, OP_N, oi, oi, ni, 1.0, &c_o, ni, &w, ni, 0.0, &mut u, oi,
    )?;
    let on = gpu.stream();
    let downs = on
        .download(scratch.pinned(GPU0, spans.h_w), &w)?
        .join(on.download(scratch.pinned(GPU0, spans.h_u), &u)?)?;
    let (h_w, h_u) = turn_read!(downs)?;

    // Each orbital's Mulliken centroid, bohr, then its place along the
    // centroids' principal axis.
    let mut cent = scratch.pinned(GPU0, spans.h_centroids);
    let basis = &shared.basis;
    let (n_shells, atoms) = (basis.nshells(), shared.molecule.atoms());
    let start = |a: usize| {
        // In range: a is at most n_atom, a u32.
        let shell = if a < atoms.len() {
            basis.atom_shell_offset(a as u32)
        } else {
            n_shells
        };
        if shell < n_shells {
            basis.ao_offset_sphe(shell) as usize
        } else {
            n
        }
    };
    cent.fill(0.0);
    for (a, atom) in atoms.iter().enumerate() {
        let r = [atom.position.x, atom.position.y, atom.position.z];
        for i in 0..o {
            let q: f64 = (start(a)..start(a + 1))
                .map(|m| h_c[m + n * i] * h_w[m + n * i])
                .sum();
            for k in 0..3 {
                cent[3 * i + k] += q * r[k];
            }
        }
    }
    let mean: [f64; 3] =
        std::array::from_fn(|k| (0..o).map(|i| cent[3 * i + k]).sum::<f64>() / o as f64);
    let mut cov = [[0.0; 3]; 3];
    for i in 0..o {
        for (k, row) in cov.iter_mut().enumerate() {
            for (l, v) in row.iter_mut().enumerate() {
                *v += (cent[3 * i + k] - mean[k]) * (cent[3 * i + l] - mean[l]);
            }
        }
    }
    // The principal axis by power iteration from the widest coordinate.
    let widest = (0..3)
        .max_by(|&a, &b| cov[a][a].total_cmp(&cov[b][b]))
        .unwrap_or(0);
    let mut axis = [0.0; 3];
    axis[widest] = 1.0;
    for _ in 0..200 {
        let next: [f64; 3] = std::array::from_fn(|k| (0..3).map(|l| cov[k][l] * axis[l]).sum());
        let norm = next.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm == 0.0 {
            break;
        }
        axis = next.map(|v| v / norm);
    }
    for i in 0..o {
        cent[3 * o + i] = (0..3).map(|k| cent[3 * i + k] * axis[k]).sum();
    }
    let mut order = scratch.pinned(GPU0, spans.h_order);
    for (j, v) in order.iter_mut().enumerate() {
        // In range: j < n_occ, within i32.
        *v = j as i32;
    }
    // Unstable, ties broken by the index: a stable sort's buffer would be
    // an allocation in `run`.
    order.sort_unstable_by(|&a, &b| {
        (cent[3 * o + a as usize].total_cmp(&cent[3 * o + b as usize])).then(a.cmp(&b))
    });
    let mut sorted = scratch.pinned(GPU0, spans.h_sorted);
    for (j, &from) in order.iter().enumerate() {
        let from = from as usize;
        sorted[o * j..o * (j + 1)].copy_from_slice(&h_u[o * from..o * (from + 1)]);
    }
    let sorted = turn_read!(gpu.stream().upload(&mut u, sorted)?)?;
    gpu.gemm(
        OP_N, OP_N, ni, oi, oi, 1.0, &c_o, ni, &u, oi, 0.0, &mut c, ni,
    )?;
    Ok((c, sorted))
}

impl Step<MainBus> for DfHessianStep {
    const NAME: &'static str = "df_hessian";
    type Output = DfHessianOutput;
    type Reads = (
        EriStep,
        ScfStep,
        DfGradientStep,
        HessianShellStep,
        OverlapStep,
    );

    fn slot(bus: &MainBus) -> &Slot<DfHessianOutput> {
        &bus.df_hessian
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// [`EriManager::hessian_scratch`]'s bytes on every GPU at one Coulomb
    /// pair, at the start of each kind's region, then M¹, its host end and
    /// the pair's fitted vector on gpu0; the
    /// manager's lock and every GPU's; the terms on the heap.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[hessian]` or no `[eri]`, and for a write
    /// or a load beside `[hessian] terms`, whose three-center term no file
    /// tells from the fused one. `Unsupported` for a basis past the
    /// derivative kernels' momenta ([`EriManager::derivatives_reach`]: g
    /// orbitals, l = 8 aux), and,
    /// naming `[eri] mem_per_gpu` and its value, when it holds no batch of
    /// one occupied column of the cross terms, so `--budget-only` and the
    /// plan refuse what the pass would refuse after the gradient.
    ///
    /// [`EriManager::hessian_scratch`]: crate::EriManager::hessian_scratch
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<DfHessianOutput> {
        let options = table::<HessianStep, _>(shared.config.hessian.as_ref())?;
        let config = &shared.config;
        if options.terms && (config.writes(Self::NAME) || config.loads(Self::NAME)) {
            let key = if config.loads(Self::NAME) {
                "load"
            } else {
                "write"
            };
            return Err(Error::config(format!(
                "[{}] {key} = true: [hessian] terms = true splits the three-center term, and \
                 its file holds the fused one",
                Self::NAME
            )));
        }
        aux_basis::<Self>(shared)?;
        table::<EriStep, _>(shared.config.eri.as_ref())?;
        EriManager::derivatives_reach(&shared.dims.eri)?;
        if cross_columns(shared) == 0 {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {}: the ERI buffer it gives holds no batch of one occupied \
                 column of the {} cross terms; raise it",
                eri_limit(shared),
                Self::NAME
            )));
        }
        for gpu in 0..budget.gpus() {
            let (device, pinned, _, _) = df_hessian_layout(shared, gpu);
            budget.scratch(gpu, Kind::Device, device.bytes());
            budget.scratch(gpu, Kind::Pinned, pinned.bytes());
        }
        lock_eri_and_every_gpu(budget);
        let x = 3 * shared.dims.n_atom;
        Ok(DfHessianOutput {
            three_center: budget.heap(x * x),
            exchange: options.terms.then(|| budget.heap(x * x)),
            cross: [budget.heap(x * x), budget.heap(x * x)],
            pairs: 0,
        })
    }

    /// M¹ gathered from `hessian_shell`'s store on the host pool, uploaded
    /// to gpu0 (a tenant nothing rewrites, so
    /// its `Pending` is dropped: the bytes stay carved to the step-end
    /// sync), the fitted Coulomb vector `d = 2 Σ_i c_ii` of the gradient
    /// pass's pairs, then the pass with the cross terms over the DF-RHF
    /// store: the pairs against C on both sides at s = −1, `k = n_occ`,
    /// and the one pair `(d, D)`, D the SCF's, the cross terms' store its
    /// own partner; or, loading, the step's files in their place.
    ///
    /// # Errors
    /// The upload's and the pass's ([`EriManager::hessian`]), its
    /// `Unsupported`s refused already by `mem_budget`; the wrapper names the
    /// step. A file's `Io`.
    ///
    /// [`EriManager::hessian`]: crate::EriManager::hessian
    fn run(
        out: &mut DfHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        if shared.loads(Self::NAME) {
            read_square::<Self>(shared, THREE_CENTER, &mut out.three_center)?;
            for (file, term) in CROSS.into_iter().zip(&mut out.cross) {
                read_square::<Self>(shared, file, term)?;
            }
            return write_df_files(out, shared);
        }
        let dims = &shared.dims;
        let (n, o, q) = (dims.n_ao, dims.n_beta, dims.eri.n_aux);
        let aux = aux_basis::<Self>(shared)?;
        let scf = view.read(ScfStep);
        let pass = view.read(DfGradientStep);
        let manager = view.read(EriStep);
        let manager = manager.fitted()?;
        let (_, _, m1, localizing) = df_hessian_layout(shared, GPU0);
        let [m1, h_m1, h_d] = m1.ok_or_else(|| Error::config("df_hessian's M¹ is gpu0's"))?;
        let mut m1 = scratch.device(GPU0, m1);
        let mut h_m1 = scratch.pinned(GPU0, h_m1);
        let mut h_d = scratch.pinned(GPU0, h_d);
        let store = view.read(HessianShellStep);
        let metric = scope!("metric derivative");
        shared
            .host_pool()
            .install(|| metric_first_gather(aux, store.metric_first(), &mut h_m1));
        drop(held.gpu(GPU0).stream().upload(&mut m1, h_m1)?);
        drop(metric);
        let pairs = pass.pairs();
        for (row, v) in h_d.iter_mut().enumerate() {
            *v = 2.0 * (0..o).map(|i| pairs[q * (i + o * i) + row]).sum::<f64>();
        }
        let c = part(scf.c_device(), 0, n * o);
        let pair = (&h_d[..], part(scf.d_device(), 0, n * n));
        // The cross terms' factors: C, or localized, C U.
        let threshold = (shared.config.hessian.as_ref()).and_then(|h| h.cross_pair_threshold);
        let localized = match (localizing, threshold) {
            (Some(spans), Some(tau)) => {
                let _stage = scope!(info, "localization");
                let overlap = view.read(OverlapStep);
                Some((
                    localize(held.gpu(GPU0), shared, scratch, spans, (&scf, overlap.s()))?,
                    tau,
                ))
            }
            _ => None,
        };
        let side = match &localized {
            Some(((c_loc, _), _)) => {
                let c_loc = part(c_loc, 0, n * o);
                (pairs, c_loc, c_loc, pair)
            }
            None => (pairs, c, c, pair),
        };
        out.pairs = o * o;
        let _terms = scope!(info, "three-center and cross terms");
        let [cross_j, cross_k] = &mut out.cross;
        manager.hessian(
            &dims.eri,
            (&shared.basis, aux),
            held,
            &mut ResidentScratch::new(scratch, (0, 0)),
            &[pair],
            (pairs, c, c, -1.0),
            HessianInto {
                three_center: &mut out.three_center[..],
                exchange: out.exchange.as_mut().map(|h| &mut h[..]),
                gradient: None,
                cross: Some((
                    part(&m1, 0, 3 * q * q),
                    [side, side],
                    [&mut cross_j[..], &mut cross_k[..]],
                )),
                localized: localized.as_ref().map(|((_, u), tau)| Localized {
                    rotation: &u[..],
                    threshold: *tau,
                    kept: &mut out.pairs,
                }),
            },
        )?;
        let columns = manager.hessian_columns();
        log_widths::<Self>(
            format_args!(
                "the cross terms in {} batches of at most {columns} of the {o} occupied columns",
                o.div_ceil(columns.max(1))
            ),
            columns == 1 && 1 < o,
        );
        if localized.is_some() {
            log::info!(
                "df_hessian: the cross terms kept {} of {} occupied pairs",
                out.pairs,
                o * o
            );
        }
        write_df_files(out, shared)
    }
}

/// `df_hessian`'s files into `output` when it writes, at its end
/// (`docs/step_files.md`, "Writing"); setup refused a write beside
/// `[hessian] terms`.
///
/// # Errors
/// `Io`, naming the file that cannot be written.
fn write_df_files(out: &DfHessianOutput, shared: &Shared) -> Status {
    write_square::<DfHessianStep>(shared, THREE_CENTER, &out.three_center)?;
    for (file, term) in CROSS.into_iter().zip(&out.cross) {
        write_square::<DfHessianStep>(shared, file, term)?;
    }
    Ok(())
}

/// `three_center_hessian.npy`, `coulomb_cross_hessian.npy` and
/// `exchange_cross_hessian.npy` (the module doc's "Their files").
impl Files for DfHessianStep {
    fn files(_: &Config, dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        let x = 3 * dims.n_atom;
        std::iter::once(THREE_CENTER)
            .chain(CROSS)
            .map(|file| (file, Vec::from([x, x])))
            .collect()
    }
}

/// The `hessian` step, on gpu0 (`docs/hessian.md`, "Steps", "Frequencies",
/// "What a run writes"): `Σ W d²(P|Q)` at each W of the gradient pass in
/// the host pool, the five terms and their sum H, H's asymmetry, its
/// symmetrized form `(H + Hᵀ) / 2`, exactly symmetric, and the
/// translational sum rule over the first index; the dipole derivative
/// `∂μ/∂x` and under `[hessian] moment_derivatives` the quadrupole's and
/// the octupole's, each from U's stationary form with its own response
/// columns (`docs/hessian.md`, "Intensities"), on the host; then
/// the harmonic analysis of that form with the IR intensities, its one
/// `3 n_atom` eigensolve gpu0's. The run warns when
/// the gradient's largest component is above 1e-4 hartree/bohr, since the
/// frequencies are then not those of a stationary point; they are written
/// always.
#[derive(Clone, Copy)]
pub struct HessianStep;

/// The five terms by name, in the order [`HessianOutput::terms`] holds
/// them: `hessian.json`'s keys, and PySCF's `df.hessian.rhf`'s split.
const TERMS: [&str; 5] = [
    "one_electron",
    "nuclear_repulsion",
    "coulomb",
    "exchange",
    "response",
];

/// The gradient's largest component, hartree/bohr, above which the run
/// warns that the frequencies are not those of a stationary point.
const STATIONARY: f64 = 1e-4;

/// The Hessian on the host and what the run found of it: its terms under
/// `[hessian] terms`, its checks, the CPHF's record and the frequencies.
pub struct HessianOutput {
    total: HeapSlab<f64>,
    terms: Option<HeapSlab<f64>>,
    frequencies: HeapSlab<f64>,
    /// [`HessianOutput::moment_derivative`] of each order, 1 to 3, empty
    /// past `[hessian] moment_derivatives`.
    derivatives: [HeapSlab<f64>; 3],
    intensities: HeapSlab<f64>,
    modes: usize,
    projected: f64,
    asymmetry: f64,
    sum_rule: f64,
    gradient_max_abs: f64,
    sweeps: usize,
    passes: usize,
    residual: f64,
}

impl HessianOutput {
    /// `d²E/dx dy`, `3 n_atom × 3 n_atom` hartree/bohr², element `(x, y)`
    /// at `x 3 n_atom + y`: the five terms' sum symmetrized, exactly
    /// symmetric.
    #[must_use]
    pub fn total(&self) -> &[f64] {
        &self.total
    }

    /// Under `[hessian] terms`, each term by its name, as summed, before
    /// symmetrizing: `one_electron` (`Σ D d²(T + V) − Σ W d²S`),
    /// `nuclear_repulsion`, `coulomb` and `exchange` (each its three-center
    /// term, its cross term and its metric term, exchange's that of
    /// `−¼ tr(D K)`), `response`; none without.
    pub fn terms(&self) -> impl Iterator<Item = (&'static str, &[f64])> {
        let len = self.total.len();
        self.terms
            .iter()
            .flat_map(move |t| TERMS.iter().zip(t.chunks_exact(len.max(1))))
            .map(|(name, term)| (*name, term))
    }

    /// The internal modes' wavenumbers, cm⁻¹, ascending, an imaginary one
    /// negative: `3 n_atom − 6`, `3 n_atom − 5` for a linear molecule.
    #[must_use]
    pub fn frequencies(&self) -> &[f64] {
        &self.frequencies[..self.modes]
    }

    /// The dipole moment's derivative by the nuclei, `∂μ_c/∂x` in e (e bohr
    /// per bohr), `3 n_atom × 3` at `3 x + c`, about the origin of the xyz
    /// frame: the electrons' charge −1, the nuclei's Z.
    #[must_use]
    pub fn dipole_derivative(&self) -> &[f64] {
        &self.derivatives[0]
    }

    /// The derivative by the nuclei of the moments of `order` about the
    /// origin of the xyz frame, `∂M_e/∂x` for each Cartesian power `e` of
    /// [`components`]`(order)`, raw Cartesian in atomic units (e
    /// bohr^(order − 1)), `3 n_atom × n_c` at `n_c x + c`, the electrons'
    /// charge −1 and the nuclei's Z: order 1 is
    /// [`Self::dipole_derivative`], 2 the quadrupole's (`n_c` = 6) and 3
    /// the octupole's (10). Empty for an order past `[hessian]
    /// moment_derivatives` or outside 1 to 3.
    ///
    /// [`components`]: fb_integrals_host::r_moment::components
    #[must_use]
    pub fn moment_derivative(&self, order: usize) -> &[f64] {
        self.derivatives
            .get(order.wrapping_sub(1))
            .map_or(&[], |d| &d[..])
    }

    /// The internal modes' IR intensities, km/mol, in
    /// [`Self::frequencies`]' order.
    #[must_use]
    pub fn intensities(&self) -> &[f64] {
        &self.intensities[..self.modes]
    }

    /// The largest `|H − Hᵀ|` of the terms' sum, which symmetrizing
    /// discards.
    #[must_use]
    pub fn asymmetry(&self) -> f64 {
        self.asymmetry
    }

    /// The largest `|Σ_A H[3 A + k][y]|` of [`Self::total`].
    #[must_use]
    pub fn sum_rule(&self) -> f64 {
        self.sum_rule
    }

    /// The gradient's largest component, hartree/bohr.
    #[must_use]
    pub fn gradient_max_abs(&self) -> f64 {
        self.gradient_max_abs
    }
}

/// `hessian.json`'s name.
const RECORD: &str = "hessian.json";
/// The Hessian's file, `3 n_atom × 3 n_atom`.
const FILE: &str = "hessian.npy";

/// The fields of `hessian.json` a load reads. Its `cphf`, `frequencies`,
/// `intensities`, the moments' derivatives and `terms` are a report's,
/// never read back.
#[derive(Deserialize)]
struct Record {
    asymmetry: f64,
    sum_rule: f64,
    gradient_max_abs: f64,
}

/// The largest `|Σ_A h[3 A + k][y]|` of `h`, `x × x`.
fn sum_rule(h: &[f64], x: usize) -> f64 {
    let mut largest = 0.0_f64;
    for k in 0..3 {
        for y in 0..x {
            let sum: f64 = (k..x).step_by(3).map(|r| h[r * x + y]).sum();
            largest = largest.max(sum.abs());
        }
    }
    largest
}

/// The moments' derivatives' tenants of gpu0's pinned scratch, their host
/// work's, one order at a time: its moment integrals M_e, `n_c n_ao²` at
/// the highest order's `n_c`, 3, 6 or 10; a product T and `C_pᵀ M_e C_o`,
/// `n_ao n_occ` each; and `W_e = 2 C_o M_e,oo C_oᵀ`, `n_ao²`.
struct Infrared {
    mu: Span<f64>,
    t: Span<f64>,
    mu_po: Span<f64>,
    w: Span<f64>,
}

/// The harmonic analysis's tenants of gpu0's scratch at syevd's `lwork`,
/// then the moments' derivatives' through order `highest`.
fn harmonic_layout(
    dims: &Dims,
    lwork: usize,
    highest: usize,
) -> (Layout, Layout, Harmonic, Infrared) {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let harmonic = Harmonic::new(&mut device, &mut pinned, dims.n_atom, lwork);
    let (n, o) = (dims.n_ao, dims.n_beta);
    let infrared = Infrared {
        mu: pinned.span(components(highest).len() * n * n),
        t: pinned.span(n * o),
        mu_po: pinned.span(n * o),
        w: pinned.span(n * n),
    };
    (device, pinned, harmonic, infrared)
}

/// The origin the dipole is taken about, bohr: the xyz frame's, which
/// `hessian_response`'s dipole columns share. A neutral molecule's
/// derivative does not depend on it.
pub(crate) const ORIGIN: [f64; 3] = [0.0; 3];

/// The derivatives by the nuclei of the moments through order `highest`
/// into `out.derivatives` (`docs/hessian.md`, "Intensities"), on the
/// host: with the SCF's D and orbitals, `S^x_ij = (C_oᵀ S^x C_o)_ij`, the
/// moment integrals M_e of each power `e` of an order and, at `x = 3 A +
/// k`,
///
/// ```text
/// ∂M_e/∂x = Z_A e_k (R_A − O)^(e − 1_k) − Σ D ∂M_e/∂x − 4 d^x_e + 2 Σ_ij S^x_ij M_e,ij
/// ```
///
/// `d^x_e` standing for `Σ_ai U^x_ai M_e,ai`, read in the response's
/// stationary `M_e·U^x + Z^e·r^x` at every order, its own columns solved
/// beside the coordinates', second order in the CPHF's residuals
/// ([`HessianResponseOutput::moment_response`]). The last term is
/// `Σ S^x W_e` with `W_e = 2 C_o M_e,oo C_oᵀ`, the overlap's gradient at
/// `W_e`. The integrals run in the host pool; the products `C_pᵀ M_e C_o`
/// and `W_e` are loops on this thread, `n_ao² n_occ` each, into `spans`.
///
/// [`HessianResponseOutput::moment_response`]: crate::HessianResponseOutput::moment_response
fn moment_derivatives(
    out: &mut HessianOutput,
    view: &View<'_, MainBus, HessianStep>,
    scratch: &Lease<'_>,
    spans: Infrared,
    highest: usize,
) {
    let shared = view.shared();
    let scf = view.read(ScfStep);
    let response = view.read(HessianResponseStep);
    let (n, o) = (shared.dims.n_ao, shared.dims.n_beta);
    let n2 = n * n;
    let basis = &shared.basis;
    let c = scf.c();
    let mut moments = scratch.pinned(GPU0, spans.mu);
    let mut t = scratch.pinned(GPU0, spans.t);
    let mut mu_po = scratch.pinned(GPU0, spans.mu_po);
    let mut w = scratch.pinned(GPU0, spans.w);
    let charges = point_charges(&shared.molecule);
    for (order, derivative) in (1..=highest).zip(&mut out.derivatives) {
        let powers = components(order);
        let nc = powers.len();
        let explicit = shared.host_pool().install(|| {
            moment_into(basis, ORIGIN, order, &mut moments[..nc * n2]);
            moment_gradient(basis, ORIGIN, order, scf.d())
        });
        for (i, d) in derivative.iter_mut().enumerate() {
            let (coordinate, e) = (i / nc, powers[i % nc]);
            let (atom, k) = (charges[coordinate / 3], coordinate % 3);
            // Z_A e_k (R_A − O)^(e − 1_k), nothing where e_k is 0.
            let nucleus = if e[k] == 0 {
                0.0
            } else {
                let mut value = atom.charge * e[k] as f64;
                for q in 0..3 {
                    let power = e[q] - usize::from(q == k);
                    value *= (atom.position[q] - ORIGIN[q]).powi(power as i32);
                }
                value
            };
            *d = nucleus - explicit[i] - 4.0 * response.moment_response(order)[i];
        }
        for component in 0..nc {
            let m_e = &moments[component * n2..(component + 1) * n2];
            // T = M_e C_o, then C_pᵀ T.
            t.fill(0.0);
            for i in 0..o {
                for k in 0..n {
                    let ck = c[k + n * i];
                    for (tm, mk) in t[n * i..n * (i + 1)]
                        .iter_mut()
                        .zip(&m_e[n * k..n * (k + 1)])
                    {
                        *tm = mk.mul_add(ck, *tm);
                    }
                }
            }
            for i in 0..o {
                for p in 0..n {
                    mu_po[p + n * i] = c[n * p..n * (p + 1)]
                        .iter()
                        .zip(&t[n * i..n * (i + 1)])
                        .map(|(a, b)| a * b)
                        .sum();
                }
            }
            // T = C_o M_e,oo, then W_e = 2 T C_oᵀ.
            t.fill(0.0);
            for j in 0..o {
                for i in 0..o {
                    let m_ij = mu_po[i + n * j];
                    for (tm, cm) in t[n * j..n * (j + 1)].iter_mut().zip(&c[n * i..n * (i + 1)]) {
                        *tm = cm.mul_add(m_ij, *tm);
                    }
                }
            }
            w.fill(0.0);
            for l in 0..n {
                for j in 0..o {
                    let cl = 2.0 * c[l + n * j];
                    for (wm, tm) in w[n * l..n * (l + 1)].iter_mut().zip(&t[n * j..n * (j + 1)]) {
                        *wm = tm.mul_add(cl, *wm);
                    }
                }
            }
            let overlap = shared.host_pool().install(|| overlap_gradient(basis, &w));
            for (coordinate, s) in overlap.iter().enumerate() {
                derivative[nc * coordinate + component] += s;
            }
        }
    }
}

impl Step<MainBus> for HessianStep {
    const NAME: &'static str = "hessian";
    type Output = HessianOutput;
    type Reads = (
        ScfStep,
        GradientStep,
        DfGradientStep,
        OneElectronHessianStep,
        DfHessianStep,
        HessianResponseStep,
    );

    fn slot(bus: &MainBus) -> &Slot<HessianOutput> {
        &bus.hessian
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    /// The harmonic analysis's scratch on gpu0 (syevd's work at order
    /// `3 n_atom`), then the moments' derivatives' (the integrals of one
    /// order at a time, `n_c n_ao²` at `[hessian] moment_derivatives`'
    /// order), and gpu0's lock; the Hessian, the frequencies, each formed
    /// order's moment derivative and, under `[hessian] terms`, the five
    /// terms on the heap.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[hessian]`, and for a load beside
    /// `[hessian] terms` or a `hessian.json` that is not the record;
    /// syevd's size query's failure.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<HessianOutput> {
        let options = table::<Self, _>(shared.config.hessian.as_ref())?;
        if shared.config.loads(Self::NAME) {
            if options.terms {
                return Err(Error::config(
                    "[hessian] load = true: [hessian] terms = true splits terms no file a load \
                     reads holds; a load reads the total alone",
                ));
            }
            read_record::<Self, Record>(shared, RECORD)?;
        }
        let n_atom = shared.dims.n_atom;
        let x = 3 * n_atom;
        let highest = options.moment_derivatives;
        let lwork = shared.syevd_lwork(budget, x)?;
        let (device, pinned, _, _) = harmonic_layout(&shared.dims, lwork, highest);
        budget.scratch(GPU0, Kind::Device, device.bytes());
        budget.scratch(GPU0, Kind::Pinned, pinned.bytes());
        budget.locks([LockId::Gpu(GPU0)]);
        Ok(HessianOutput {
            total: budget.heap(x * x),
            terms: options.terms.then(|| budget.heap(TERMS.len() * x * x)),
            frequencies: budget.heap(x),
            derivatives: std::array::from_fn(|i| {
                let order = i + 1;
                budget.heap(if order <= highest {
                    components(order).len() * x
                } else {
                    0
                })
            }),
            intensities: budget.heap(x),
            modes: 0,
            projected: 0.0,
            asymmetry: 0.0,
            sum_rule: 0.0,
            gradient_max_abs: 0.0,
            sweeps: 0,
            passes: 0,
            residual: 0.0,
        })
    }

    /// The metric's terms in the host pool, the sum and its checks on the
    /// host, then the harmonic analysis on gpu0; or, loading, the total
    /// and its checks from the step's files in place of the sum, the
    /// CPHF's record and the harmonic analysis as a run's.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`; the analysis's failures, its
    /// eigensolve's `Numerical`; the wrapper names the step. A file's
    /// `Io`.
    fn run(
        out: &mut HessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let x = 3 * shared.dims.n_atom;
        let response = view.read(HessianResponseStep);
        if shared.loads(Self::NAME) {
            read_file::<Self>(shared, FILE, &[x, x], &mut out.total)?;
            let record: Record = read_record::<Self, _>(shared, RECORD)?;
            (out.asymmetry, out.sum_rule, out.gradient_max_abs) =
                (record.asymmetry, record.sum_rule, record.gradient_max_abs);
        } else {
            sum_terms(out, view)?;
        }
        if out.gradient_max_abs > STATIONARY {
            log::warn!(
                "step 'hessian': the gradient's largest component is {:.3e} hartree/bohr, above \
                 {STATIONARY:e}: the frequencies are not those of a stationary point",
                out.gradient_max_abs
            );
        }
        out.sweeps = response.sweeps();
        out.passes = response.passes();
        out.residual = response.residuals().iter().fold(0.0_f64, |m, r| m.max(*r));

        let highest = table::<Self, _>(shared.config.hessian.as_ref())?.moment_derivatives;
        let lwork = held.gpu(GPU0).syevd_lwork(x)?;
        let (_, _, harmonic, infrared) = harmonic_layout(&shared.dims, lwork, highest);
        let moments_scope = scope!("moment derivatives");
        moment_derivatives(out, view, scratch, infrared, highest);
        drop(moments_scope);
        let harmonic_scope = scope!(info, "harmonic analysis");
        let vibrations = harmonic.analyse(
            held.gpu(GPU0),
            scratch,
            (&shared.molecule.masses(), &shared.molecule.positions()),
            &out.total,
            &mut out.frequencies,
            Some((&out.derivatives[0], &mut out.intensities)),
            None,
        )?;
        (out.modes, out.projected) = (vibrations.modes, vibrations.projected);
        drop(harmonic_scope);
        write_hessian_files(out, response.polarizability(), shared)
    }
}

/// The metric's terms in the host pool, then the five terms' sum into
/// `out`, its terms under `[hessian] terms`, its asymmetry, its
/// symmetrized form, its sum rule and the gradient's largest component:
/// the `hessian` step's work before the harmonic analysis.
///
/// # Errors
/// `InvalidConfig` with no `[eri]`.
fn sum_terms(out: &mut HessianOutput, view: &View<'_, MainBus, HessianStep>) -> Status {
    let shared = view.shared();
    let aux = aux_basis::<HessianStep>(shared)?;
    let one = view.read(OneElectronHessianStep);
    let pass = view.read(DfGradientStep);
    let explicit = view.read(DfHessianStep);
    let response = view.read(HessianResponseStep);
    let metric_scope = scope!("metric terms");
    let (metric, metric_k) = shared.host_pool().install(|| {
        (
            metric_hessian(aux, pass.w()),
            pass.exchange().map(|(_, w)| metric_hessian(aux, w)),
        )
    });
    drop(metric_scope);
    let sum = scope!("sum and symmetrize");
    let [cross_j, cross_k] = &explicit.cross;
    let coulomb = |i: usize| explicit.three_center[i] + cross_j[i] + metric[i];
    let exchange = |i: usize| {
        explicit.exchange.as_ref().map_or(0.0, |h| h[i])
            + cross_k[i]
            + metric_k.as_ref().map_or(0.0, |m| m[i])
    };
    let term = |t: usize, i: usize| match t {
        0 => one.kinetic()[i] + one.potential()[i] + one.overlap()[i],
        1 => one.nuclear_repulsion()[i],
        2 => coulomb(i),
        3 => exchange(i),
        _ => response.response()[i],
    };
    let len = out.total.len();
    let x = 3 * shared.dims.n_atom;
    for i in 0..len {
        out.total[i] = (0..TERMS.len()).map(|t| term(t, i)).sum();
    }
    if let Some(terms) = out.terms.as_mut() {
        for (t, row) in terms.chunks_exact_mut(len.max(1)).enumerate() {
            for (i, v) in row.iter_mut().enumerate() {
                *v = term(t, i);
            }
        }
    }
    // The asymmetry, then the symmetrized form: each pair's mean, the
    // same sum on both sides.
    out.asymmetry = 0.0;
    for r in 0..x {
        for c in r + 1..x {
            let (a, b) = (out.total[r * x + c], out.total[c * x + r]);
            out.asymmetry = out.asymmetry.max((a - b).abs());
            let mean = 0.5 * (a + b);
            out.total[r * x + c] = mean;
            out.total[c * x + r] = mean;
        }
    }
    out.sum_rule = sum_rule(&out.total, x);
    out.gradient_max_abs = view
        .read(GradientStep)
        .total()
        .iter()
        .fold(0.0_f64, |m, g| m.max(g.abs()));
    drop(sum);
    Ok(())
}

/// `hessian.json` and `hessian.npy` (the module doc's "Their files").
impl Files for HessianStep {
    fn files(_: &Config, dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        let x = 3 * dims.n_atom;
        Vec::from([(RECORD, Vec::new()), (FILE, Vec::from([x, x]))])
    }
}

/// `h`, `x × x`, as rows.
fn rows(h: &[f64], x: usize) -> Value {
    Value::from(
        h.chunks_exact(x.max(1))
            .map(<[f64]>::to_vec)
            .collect::<Vec<_>>(),
    )
}

impl Report for HessianStep {
    const STEP: Self = HessianStep;

    fn lines(out: &HessianOutput, _: &Shared) -> Vec<String> {
        let largest = out.total.iter().fold(0.0_f64, |m, h| m.max(h.abs()));
        let modes = out.frequencies();
        Vec::from([format!(
            "hessian: max |H| = {largest:.6e} hartree/bohr², asymmetry {:.2e}, sum rule {:.2e}; \
             {} frequencies, {:.2} to {:.2} cm⁻¹, the rigid motions' eigenvalues {:.1e} of the \
             largest",
            out.asymmetry,
            out.sum_rule,
            modes.len(),
            modes.first().copied().unwrap_or(0.0),
            modes.last().copied().unwrap_or(0.0),
            out.projected
        )])
    }
}

/// `hessian`'s files into `output` when it writes, at its end
/// (`docs/step_files.md`, "Writing"): `hessian.npy`, `3 n_atom × 3 n_atom`
/// float64, symmetric, so its Fortran order is its rows'; and
/// `hessian.json`: `asymmetry`, `sum_rule`, `cphf` (`sweeps`, the most a
/// batch took; `passes`, the J/K passes; `residual`, the largest
/// column's), `frequencies` in cm⁻¹, `intensities`, each mode's in km/mol,
/// `dipole_derivative`, `3 n_atom` rows of three in e, `polarizability`,
/// `hessian_response`'s three rows of three in bohr³, `gradient_max_abs`,
/// and under `[hessian] moment_derivatives` `quadrupole_derivative` and
/// `octupole_derivative`, `3 n_atom` rows of six and ten in e bohr and e
/// bohr², and each term under `[hessian] terms`. Nothing with `output`
/// unset.
///
/// # Errors
/// `Io`, naming the file that cannot be written.
fn write_hessian_files(out: &HessianOutput, polarizability: &[f64], shared: &Shared) -> Status {
    let config = &shared.config;
    let Some(dir) = config
        .output
        .as_ref()
        .filter(|_| config.writes(HessianStep::NAME))
    else {
        return Ok(());
    };
    let x = 3 * shared.dims.n_atom;
    write_file::<HessianStep>(shared, FILE, &[x, x], out.total())?;
    let mut record = json!({
        "asymmetry": out.asymmetry,
        "sum_rule": out.sum_rule,
        "cphf": {
            "sweeps": out.sweeps,
            "passes": out.passes,
            "residual": out.residual,
        },
        "frequencies": out.frequencies(),
        "intensities": out.intensities(),
        "dipole_derivative": rows(out.dipole_derivative(), 3),
        "polarizability": rows(polarizability, 3),
        "gradient_max_abs": out.gradient_max_abs,
    });
    for (order, key) in [(2, "quadrupole_derivative"), (3, "octupole_derivative")] {
        let derivative = out.moment_derivative(order);
        if !derivative.is_empty() {
            record[key] = rows(derivative, components(order).len());
        }
    }
    if out.terms.is_some() {
        record["terms"] = out
            .terms()
            .map(|(name, t)| (name.to_owned(), rows(t, x)))
            .collect::<serde_json::Map<_, _>>()
            .into();
    }
    write_json(&dir.join(RECORD), &record)
}

#[cfg(test)]
mod tests {
    use super::sum_rule;

    /// The sum rule sums the first index over the atoms, per axis and
    /// column: a Hessian whose rows over the atoms cancel is 0, and one
    /// element off moves it by that element.
    #[test]
    fn the_sum_rule_sums_over_the_atoms() {
        let x = 6;
        let mut h: Vec<f64> = (0..x * x)
            .map(|i| {
                let (r, c) = (i / x, i % x);
                let sign = if r < 3 { 1.0 } else { -1.0 };
                sign * ((r % 3) * 10 + c) as f64
            })
            .collect();
        assert_eq!(sum_rule(&h, x), 0.0);
        h[4 * x + 2] += 0.5;
        assert_eq!(sum_rule(&h, x), 0.5);
    }
}
