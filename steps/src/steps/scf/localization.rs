//! Pipek-Mezey localization of the SCF's occupied orbitals, over Mulliken
//! populations or, as intrinsic bond orbitals, over the intrinsic atomic
//! orbitals' ([`iao`]): a gpu0 step under gpu0's lock, its sweeps the
//! kernels of `fb-localization-sys` and its products two gemms a turn, on
//! gpu0's guarded stream.
//!
//! **What it maximizes.** Over orthogonal `U` of one block of occupied
//! orbitals `C_b` (`n_ao × m`),
//!
//! ```text
//! L_p(U) = Σ_i Σ_A (Q^A_ii)^p
//! Q^A_ij = 1/2 Σ_{μ ∈ A} (C_μi W_μj + C_μj W_μi),   W = S C_b
//! ```
//!
//! the symmetrized Mulliken populations of atom A, which sum to `δ_ij`
//! over the atoms for S-orthonormal orbitals. `p = 2` is Pipek and Mezey's
//! (J. Chem. Phys. 90, 4916 (1989)), with an exact angle per pair; `p = 4`
//! is Knizia's IBO exponent (J. Chem. Theory Comput. 9, 4834 (2013), eq.
//! 4, the angle of Appendix D), a rotation kept only where it raises `L_4`.
//! An atom owns its shells' spherical AOs as one range, in atom order.
//! Under `mode = "ibo"` the populations are the IAOs' instead, over
//! `C_IAO = IAOᵀ S C_b`, atom A owning its MINAO functions' IAOs. Under
//! `livvo = true`, in either mode, the IAOs' span past the occupied
//! columns is localized too, after the blocks ([`livvo`]).
//!
//! **A sweep** visits every pair once, as `m - 1` rounds of disjoint pairs
//! of a round-robin tournament, each round three launches on the
//! population tensor and U ([`fb_localization_sys::pm_sweep`]).
//!
//! **One turn, a plain loop inside the body.** Turn 0 builds the populations
//! of `C_b` as given and `U = I`; each later turn is one sweep. Every turn
//! then enqueues `L`, the turn's orbitals `T = C_b U`, and the sort key,
//! the diagonal of `G = Uᵀ diag(ε_b) U`, and reads `L`, G and T on the host
//! through their downloads, joined in one `Pending`: the loop's turn read
//! (`docs/gpu_layer.md`, "The runtime"). Converged when a sweep
//! moves `L` by less than `functional_tolerance`; one orbital has no pair
//! and stops after turn 0.
//!
//! **The order.** `G_ii` is `⟨i|F|i⟩` of the localized orbital `i`: the
//! SCF's C diagonalizes the Fock matrix its last Roothaan step solved
//! within each block, `C_bᵀ F C_b = diag(ε_b)`, so `C_b U`'s is
//! `Uᵀ diag(ε_b) U`. The last turn's columns are stably sorted by it on
//! the host, copied into the host copy in that order, and on the device
//! from T into the `Output`'s block.
//!
//! **An open shell's key is the same diagonal.** ROHF's published C is
//! the eigenvectors of the effective Fock matrix it iterated on, its
//! singly occupied block rotated to diagonalize `Fc = (Fa + Fb)/2` there
//! with `ε` its eigenvalues (`ScfOutput`'s module doc), and PySCF's
//! Roothaan matrix ([`ScfOutput::fock`](crate::ScfOutput::fock)) is `Fc`
//! in both occupied diagonal blocks, so within each block `Uᵀ diag(ε_b) U`
//! is that matrix's `⟨i|F|i⟩`, to the residual's order, with no product
//! over F. It is also the order the C++ step holds the open shell to,
//! `Σ_k (C_bᵀ S C_local)_ki² ε_k`;
//! `open_localization_reference.py` sorts by nothing, its test matching
//! orbitals one to one.
//!
//! **A block is a run of C's columns**, `[b0, b1)`, with its own layout,
//! after the previous block's in the step's one: a closed shell's one
//! block is the doubly occupied `[0, n_beta)`; an open shell's are
//! `[0, n_beta)` and `[n_beta, n_alpha)`, each localized among itself and
//! the first left out when it is empty. Its arrays are sized by the
//! block's width (`docs/programming_model.md`, "The MainBus and its
//! steps"). `L` before and after and the sweeps are summed over the
//! blocks.
//!
//! **Inputs.** S, and each block's C and orbital energies, are the
//! overlap's and the SCF's on gpu0, read in place; under `"ibo"`, the
//! orthogonalizer's X too, and MINAO, placed over the atoms in
//! `mem_budget` and held in the `Output`; under `livvo`, those and every
//! column of C and its energies.
//!
//! **Its files** (`docs/step_files.md`, "Files"): `localization.json`,
//! `mode` and `exponent`, which are a report's, and `functional_before`,
//! `functional_after`, `sweeps` and `orbital_energies`, each column's
//! `G_ii` ([`record::Record`]), each double in its shortest round-trip form;
//! `localized_orbitals.npy`, `C_local`, `n_ao × n_alpha`, the host copy's
//! bytes; and `localization.molden`, a report ([`record::molden`]), the
//! localized orbitals then the SCF's virtuals, copied from its host copy
//! after the sweeps or the load ([`record::virtuals`]): one list, which
//! the generic write writes at the step's end when it writes (by default),
//! and the generic load reads in place of the sweeps, the report's fields
//! and the Molden text never read back. `mem_budget` refuses a `localization.json` that is not the
//! record, so a dry budget does too.
//!
//! | Step | Runs on | Locks | `Output` | Scratch |
//! |---|---|---|---|---|
//! | [`LocalizationStep`] | gpu0 | gpu0 | `C_local` (`n_ao × n_alpha`) and its columns' `⟨i\|F\|i⟩` on the host, where the step writes the SCF's virtuals and their ε after them, `L` before and after and the sweeps, summed over the blocks; under `livvo`, the LIVVOs' same, each canonical virtual's `t_val` and each LIVVO's populations by atom and l ([`Livvo`]) | under `"ibo"` or `livvo`, first, the IAOs' ([`iao`]); then each block's: `W`, the population tensor and U with their pongs, the angles, the tables, G and T; their pinned ends; under `livvo`, last, the VVOs', P's and G's eigensolves, `[V'; V'_IAO]` and their block's over `n_ao + m` rows, with Y's and the sorted `[L; L_IAO]`'s pinned ends ([`livvo`]) |

use contracts::requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Layout, Lease, LockId};
use fb_core_gpu::device::syevd_lwork;
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::turn_read;
use fb_localization_sys::{
    Angles, pm_functional, pm_identity, pm_populations, pm_schedule, pm_sweep,
};

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::orthogonalizer::OrthogonalizerStep;
use crate::steps::overlap::OverlapStep;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, GPU0, LEFT, OP_N, OP_T, StepKind, read_record};

mod blocks;
mod iao;
pub mod livvo;
pub mod options;
mod record;

pub(crate) use blocks::{Block, BlockInfo, BlockSpans, block_layout};
use blocks::{blocks, check_dims};
use iao::{Minimal, iao_layout, intrinsic_atomic_orbitals};
use livvo::{Livvo, livvo_layout, livvo_output, localize_virtuals};

use record::{LIVVO_MOLDEN, MOLDEN, ORBITALS, RECORD, Record};
use record::{livvo_molden, molden, record, set_record, virtuals};

/// The step.
#[derive(Clone, Copy)]
pub struct LocalizationStep;

/// The localized orbitals and what the loop measured.
pub struct LocalizationOutput {
    c_host: HeapSlab<f64>,
    energies: HeapSlab<f64>,
    before: f64,
    after: f64,
    sweeps: usize,
    n_cols: usize,
    /// MINAO over the atoms, under `mode = "ibo"` or `livvo`.
    minimal: Option<Minimal>,
    livvo: Option<Box<Livvo>>,
}

impl LocalizationOutput {
    /// `C_local` on the host, `n_ao × n_cols` column-major, each block's
    /// columns ascending in `⟨i|F|i⟩`.
    #[must_use]
    pub fn c(&self) -> &[f64] {
        &self.c_host[..self.c_host.len() / self.energies.len() * self.n_cols]
    }

    /// `⟨i|F|i⟩` of each localized orbital, hartree, in `C_local`'s column
    /// order: the sort key, ascending within each block.
    #[must_use]
    pub fn orbital_energies(&self) -> &[f64] {
        &self.energies[..self.n_cols]
    }

    /// The localized columns: `n_alpha`, a closed shell's `n_beta`.
    #[must_use]
    pub fn n_cols(&self) -> usize {
        self.n_cols
    }

    /// `L` of the orbitals as the SCF left them, summed over the blocks.
    #[must_use]
    pub fn functional_before(&self) -> f64 {
        self.before
    }

    /// `L` of the localized orbitals, summed over the blocks.
    #[must_use]
    pub fn functional_after(&self) -> f64 {
        self.after
    }

    /// The sweeps the last run took, summed over the blocks; 0 for one
    /// orbital in each.
    #[must_use]
    pub fn sweeps(&self) -> usize {
        self.sweeps
    }

    /// Under `livvo = true`, the LIVVOs and their valence characters.
    #[must_use]
    pub fn livvo(&self) -> Option<&Livvo> {
        self.livvo.as_deref()
    }
}

/// Localize one block of C, and write its sorted columns
/// into `c_host` (`n × m`), and their `⟨i|F|i⟩` into `energies` (`m`)
/// where it is given: the module doc's
/// loop, on gpu0's guarded stream.
///
/// # Errors
/// An enqueue's or a copy's failure; `MaxIterationsExceeded` when
/// `max_sweeps` sweeps have not converged.
#[requires(
    le!(block.n * block.m, c_host.len()),
    "localize_block: c_host holds n × m"
)]
#[debug_requires(
    energies.as_ref().is_none_or(|e| e.len() >= block.m),
    "localize_block: energies holds m"
)]
#[requires(
    le!(block.n * block.m, block.c.len()),
    "localize_block: c holds n × m"
)]
#[requires(le!(block.m, block.epsilon.len()), "localize_block: epsilon holds m")]
pub(crate) fn localize_block<S, I>(
    gpu: &mut GpuResources,
    shared: &Shared,
    scratch: &Lease<'_>,
    spans: BlockSpans,
    block: &Block<'_, S, I>,
    c_host: &mut [f64],
    energies: Option<&mut [f64]>,
) -> Result<BlockInfo>
where
    S: DeviceSlice<f64>,
    I: DeviceSlice<f64>,
{
    let over: Option<(&I, &BasisSet)> = None;
    localize_over(gpu, shared, scratch, spans, block, over, c_host, energies)
}

/// [`localize_block`] over the populations of `over`'s `C_IAO` (`m_min ×
/// m`, a function per MINAO function of its basis) where it is given, the
/// IBOs (`iao`'s module doc), and over Mulliken's where it is not.
#[allow(clippy::too_many_arguments, reason = "localize_block's, and the IAOs")]
#[requires(le!(block.n * block.m, c_host.len()), "localize_over: c_host holds n × m")]
#[requires(le!(block.n * block.m, block.c.len()), "localize_over: c holds n × m")]
#[requires(le!(block.m, block.epsilon.len()), "localize_over: epsilon holds m")]
fn localize_over<S, I, D>(
    gpu: &mut GpuResources,
    shared: &Shared,
    scratch: &Lease<'_>,
    spans: BlockSpans,
    block: &Block<'_, S, I>,
    over: Option<(&D, &BasisSet)>,
    c_host: &mut [f64],
    mut energies: Option<&mut [f64]>,
) -> Result<BlockInfo>
where
    S: DeviceSlice<f64>,
    I: DeviceSlice<f64>,
    D: DeviceSlice<f64>,
{
    let (n, m, n_atom) = (block.n, block.m, shared.dims.n_atom);
    let options = block.options;
    let exponent = options.exponent();
    // In range: check_dims refused an n m, an m² n_atom past i32.
    let (ni, mi) = (n as i32, m as i32);
    let dev = |span| scratch.device(GPU0, span);
    let (c_b, eps) = (part(block.c, 0, n * m), part(block.epsilon, 0, m));
    let (mut w, mut pops, mut pops_pong) = (dev(spans.w), dev(spans.pops), dev(spans.pops_pong));
    let (mut u, mut u_pong, mut v) = (dev(spans.u), dev(spans.u_pong), dev(spans.v));
    let (mut cos, mut sin) = (dev(spans.cos), dev(spans.sin));
    let mut partner = scratch.device(GPU0, spans.partner);
    let mut offsets_dev = scratch.device(GPU0, spans.offsets);
    let (mut scalars, mut t) = (dev(spans.scalars), dev(spans.t));

    // The atoms' function offsets in the populations' basis, straight into
    // their pinned end: atom A's start at its first shell's, the end at ld.
    let (basis, ld) = over.map_or((&shared.basis, n), |(_, b)| (b, b.nao_sphe() as usize));
    let mut h_offsets = scratch.pinned(GPU0, spans.h_offsets);
    let n_shells = basis.nshells();
    for (a, o) in h_offsets.iter_mut().enumerate() {
        // In range: a is at most n_atom, a u32, and the offsets at most n.
        let shell = if a < n_atom {
            basis.atom_shell_offset(a as u32)
        } else {
            n_shells
        };
        *o = if shell < n_shells {
            basis.ao_offset_sphe(shell) as i32
        } else {
            ld as i32
        };
    }
    // Each `Pending` is dropped: its pinned end is a tenant of the lease,
    // carved until the lease drops after the wrapper's step-end sync.
    let (schedule, uploaded) = pm_schedule(
        gpu.stream(),
        m,
        scratch.pinned(GPU0, spans.h_schedule),
        scratch.device(GPU0, spans.schedule),
    )?;
    drop(uploaded);
    let offsets = (h_offsets, &mut offsets_dev);
    if let Some((c_iao, _)) = over {
        // Over the orthonormal IAOs, C_IAO is its own W.
        let c_iao = part(c_iao, 0, ld * m);
        let (stream, (h, d)) = (gpu.stream(), offsets);
        drop(pm_populations(
            stream, m, ld, &c_iao, &c_iao, h, d, &mut pops,
        )?);
    } else {
        // W = S C_b.
        gpu.gemm(
            OP_N, OP_N, ni, mi, ni, 1.0, block.s, ni, &c_b, ni, 0.0, &mut w, ni,
        )?;
        let (stream, (h, d)) = (gpu.stream(), offsets);
        drop(pm_populations(stream, m, n, &c_b, &w, h, d, &mut pops)?);
    }
    pm_identity(gpu.stream(), m, &mut u)?;

    let (mut h_scalars, mut h_t) = (
        scratch.pinned(GPU0, spans.h_scalars),
        scratch.pinned(GPU0, spans.h_t),
    );
    let (mut before, mut last, mut sweeps) = (0.0, 0.0, 0);
    loop {
        if sweeps > 0 {
            pm_sweep(
                gpu.stream(),
                exponent,
                n_atom,
                &schedule,
                options.rotation_gain_threshold,
                (&mut pops, &mut pops_pong),
                (&mut u, &mut u_pong),
                Angles {
                    cos: &mut cos,
                    sin: &mut sin,
                    partner: &mut partner,
                },
            )?;
        }
        // L, T = C_b U, and G = Uᵀ (diag(ε_b) U) behind L.
        pm_functional(
            gpu.stream(),
            exponent,
            n_atom,
            m,
            &pops,
            &mut part_mut(&mut scalars, 0, 1),
        )?;
        gpu.gemm(
            OP_N, OP_N, ni, mi, mi, 1.0, &c_b, ni, &u, mi, 0.0, &mut t, ni,
        )?;
        gpu.dgmm(LEFT, mi, mi, &u, mi, &eps, &mut v, mi)?;
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            mi,
            mi,
            1.0,
            &u,
            mi,
            &v,
            mi,
            0.0,
            &mut part_mut(&mut scalars, 1, m * m),
            mi,
        )?;
        // The turn's read, after its last enqueue: both copies joined, one
        // wait.
        let on = gpu.stream();
        let (read_scalars, read_t) = (on.download(h_scalars, &scalars)?, on.download(h_t, &t)?);
        (h_scalars, h_t) = turn_read!(read_scalars.join(read_t)?)?;
        let l = h_scalars[0];
        if sweeps == 0 {
            (before, last) = (l, l);
            if m < 2 {
                break;
            }
        } else {
            let change = (l - last).abs();
            last = l;
            log::debug!("localization: sweep {sweeps:3}  L = {l:.12}  dL = {change:.3e}");
            if change < options.functional_tolerance {
                break;
            }
            if sweeps == options.max_sweeps {
                return Err(Error::max_iterations_exceeded(format!(
                    "localization: L still moved {change:e} in sweep {sweeps}"
                )));
            }
        }
        sweeps += 1;
    }

    // The last turn's columns, stably sorted by ⟨i|F|i⟩ = G_ii.
    let mut order = scratch.pinned(GPU0, spans.h_order);
    for (j, o) in order.iter_mut().enumerate() {
        // In range: j < m, which fits an i32.
        *o = j as i32;
    }
    let key = |j: i32| h_scalars[1 + j as usize * (m + 1)];
    order.sort_by(|&a, &b| key(a).total_cmp(&key(b)));
    for (j, &from) in order.iter().enumerate() {
        if let Some(energies) = energies.as_deref_mut() {
            energies[j] = key(from);
        }
        let from = from as usize;
        c_host[j * n..(j + 1) * n].copy_from_slice(&h_t[from * n..(from + 1) * n]);
    }
    log::info!("localization: converged in {sweeps} sweeps, L = {last:.12} (from {before:.12})");
    Ok(BlockInfo {
        before,
        after: last,
        sweeps,
    })
}

impl Step<MainBus> for LocalizationStep {
    const NAME: &'static str = "localization";
    type Output = LocalizationOutput;
    type Reads = (OverlapStep, OrthogonalizerStep, ScfStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<LocalizationOutput> {
        &bus.localization
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<LocalizationOutput> {
        let dims = &shared.dims;
        check_dims(dims)?;
        if shared.options::<Self>().load {
            // The record parses, at setup.
            read_record::<Self, Record>(shared, RECORD)?;
        }
        let n = dims.n_ao;
        let options = shared.options::<Self>();
        let ibo = options.mode == options::LocalizationMode::Ibo || options.livvo;
        let minimal = ibo.then(|| Minimal::place(shared)).transpose()?;
        let (mut dev, mut pin) = (Layout::new(), Layout::new());
        let mut lwork = 0;
        if let Some(minimal) = &minimal {
            let (m, k) = (minimal.n(), dims.n_alpha);
            lwork = syevd_lwork([k, m, m - k], |r| shared.syevd_lwork(budget, r))?;
            iao_layout(&mut dev, &mut pin, (n, m, k), lwork);
        }
        for (b0, b1) in blocks(dims) {
            block_layout(&mut dev, &mut pin, n, dims.n_atom, b1 - b0);
        }
        let livvo = match (&minimal, options.livvo) {
            (Some(minimal), true) => {
                let shape = (n, minimal.n(), dims.n_alpha, dims.n_atom);
                livvo_layout(&mut dev, &mut pin, shape, lwork);
                Some(livvo_output(shared, budget, minimal)?)
            }
            _ => None,
        };
        budget.scratch(GPU0, Kind::Device, dev.bytes());
        budget.scratch(GPU0, Kind::Pinned, pin.bytes());
        budget.locks([LockId::Gpu(GPU0)]);
        // Where it writes, the SCF's virtuals too, the Molden file's.
        let writes = shared.config.writes(Self::NAME);
        let cols = if writes { n } else { dims.n_alpha };
        Ok(LocalizationOutput {
            c_host: budget.heap(n * cols),
            energies: budget.heap(cols),
            before: 0.0,
            after: 0.0,
            sweeps: 0,
            n_cols: dims.n_alpha,
            minimal,
            livvo,
        })
    }

    fn compute(
        out: &mut LocalizationOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let options = shared.options::<Self>();
        let dims = &shared.dims;
        let n = dims.n_ao;
        let overlap = view.read(OverlapStep);
        let scf = view.read(ScfStep);
        let gpu = held.gpu(GPU0);
        (out.before, out.after, out.sweeps) = (0.0, 0.0, 0);
        let (mut dev, mut pin) = (Layout::new(), Layout::new());
        // Under "ibo" or livvo, the IAOs of every occupied column, first.
        let ibo = options.mode == options::LocalizationMode::Ibo;
        let mut lwork = 0;
        let iao = match &out.minimal {
            Some(minimal) => {
                let (m, k, x) = (minimal.n(), dims.n_alpha, view.read(OrthogonalizerStep));
                lwork = syevd_lwork([k, m, m - k], |r| gpu.syevd_lwork(r))?;
                let spans = iao_layout(&mut dev, &mut pin, (n, m, k), lwork);
                let (c, s) = (part(scf.c_device(), 0, n * k), overlap.s());
                let (a, c_iao) = intrinsic_atomic_orbitals(
                    gpu,
                    shared,
                    scratch,
                    spans,
                    minimal,
                    (s, x.x()),
                    &c,
                    (n, k),
                )?;
                Some((a, c_iao, minimal, m))
            }
            None => None,
        };
        for (b0, b1) in blocks(dims) {
            let m = b1 - b0;
            let spans = block_layout(&mut dev, &mut pin, n, dims.n_atom, m);
            let c_iao = (iao.as_ref().filter(|_| ibo))
                .map(|(_, c, min, k)| (part(c, k * b0, k * m), &min.basis));
            let info = localize_over(
                gpu,
                shared,
                scratch,
                spans,
                &Block {
                    options,
                    s: overlap.s(),
                    c: &part(scf.c_device(), n * b0, n * m),
                    epsilon: &part(scf.epsilon_device(), b0, m),
                    n,
                    m,
                },
                c_iao.as_ref().map(|(c, basis)| (c, *basis)),
                &mut out.c_host[n * b0..n * b1],
                Some(&mut out.energies[b0..b1]),
            )?;
            out.before += info.before;
            out.after += info.after;
            out.sweeps += info.sweeps;
        }
        if let (Some(livvo), Some((a, c_iao, minimal, m))) = (&mut out.livvo, &iao) {
            let shape = (n, *m, dims.n_alpha, dims.n_atom);
            let spans = livvo_layout(&mut dev, &mut pin, shape, lwork);
            let (c, epsilon) = (scf.c_device(), scf.epsilon_device());
            let (s, k) = (overlap.s(), dims.n_alpha);
            let block = Block {
                options,
                s,
                c,
                epsilon,
                n,
                m: k,
            };
            let iao = (*minimal, a, c_iao);
            localize_virtuals(gpu, shared, scratch, spans, iao, &block, livvo)?;
        }
        virtuals(out, &scf);
        Ok(())
    }

    fn load(
        out: &mut LocalizationOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)?;
        virtuals(out, &view.read(ScfStep));
        Ok(())
    }

    fn write(
        out: &LocalizationOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// The module doc's "Its files"; one line, L after and before and the
/// sweeps.
impl Entry for LocalizationStep {
    type Options = options::LocalizationTable;
    const KIND: StepKind = StepKind::Bound;
    const TABLE: &'static str = "scf.localization";

    fn files(config: &Config, dims: &Dims) -> Vec<File<LocalizationOutput>> {
        let shape = Vec::from([dims.n_ao, dims.n_alpha]);
        let get: HostArray<LocalizationOutput> = (|o| o.c(), LocalizationOutput::c_mut);
        let c = File::host(ORBITALS, shape, false, get);
        let mut files = Vec::from([
            File::record(RECORD, record, set_record),
            c,
            File::text(MOLDEN, molden),
        ]);
        if config.options::<Self>().livvo {
            files.push(File::text(LIVVO_MOLDEN, livvo_molden));
        }
        files
    }

    fn lines(out: &LocalizationOutput, _: &Shared) -> Vec<String> {
        Vec::from([format!(
            "localization: L = {:.12} from {:.12} in {} sweeps",
            out.functional_after(),
            out.functional_before(),
            out.sweeps()
        )])
    }
}

#[cfg(test)]
pub(crate) mod tests {
    //! The localization's numbers at its fixtures' bars (tier 4).
    //!
    //! **Pipek-Mezey over Mulliken populations.** The sweep body: PySCF's
    //! RHF S and occupied C of water (five orbitals, the schedule's
    //! padding) and borane (four) in cc-pVDZ, and PySCF's Pipek-Mezey of
    //! them over Mulliken populations at both exponents, `tests/data/pm_*.npy`,
    //! written by `tests/data/pm_reference.py`.
    //! A probe step on the MainBus uploads them and calls
    //! [`localize_block`], as [`LocalizationStep`] does with the SCF's.
    //!
    //! **The bars, by analysis, one run**: L before
    //! `1e-12` relative, `n_ao ε` on each population through a power of at
    //! most 4 and a sum of at most 15 terms, two decades over; L after
    //! `2e-12` absolute, both codes within their own last change of the
    //! maximum (here `functional_tolerance = 1e-13`, PySCF's `conv_tol =
    //! 1e-12`), each converging at least linearly.
    //!
    //! **The IBOs.** PySCF's RHF occupied C of water and ethylene (eight
    //! orbitals, a C=C double bond) in cc-pVDZ, in the tree's AO
    //! normalization, and PySCF's IAOs over MINAO and its IBOs of them at both
    //! exponents (`lo.iao.iao`, `lo.ibo.ibo` driven to a maximum),
    //! `tests/data/ibo_*`, written by `tests/data/ibo_reference.py`. The probe
    //! builds the IAOs from that C over the tree's own S, X and MINAO
    //! overlaps, as the step does, and localizes over them. The bars, by
    //! analysis, one run:
    //!
    //! - the fixture's guard: `Cᵀ S C = I` to `1e-10` under the tree's S, the
    //!   orbitals' own S-orthonormality at PySCF's convergence; a changed
    //!   basis document or geometry fails it, naming the command;
    //! - the IAO charges and L before, the IAOs alone, at `1e-10`
    //!   (absolute, relative): S1's condition `κ ≤ 1e3` here amplifies the
    //!   inverses' and the two Löwdin roots' rounding to `κ n ε`, about
    //!   `3e-12`, carried into sums of at most 48 populations;
    //! - L after: that, and `2 (τ_L + τ_ref)`, each code within its own last
    //!   change of the maximum (`functional_tolerance = 1e-13`, PySCF's
    //!   `conv_tol = 1e-12`);
    //! - each IBO's IAO population per atom at `1e-5`: a maximum missed by
    //!   `ΔL` is a rotation of `sqrt(2 ΔL / c)`, about `7e-6` at the
    //!   smallest curvature `c` of 0.1 between bonds, and a population moves
    //!   at most that. Orbitals on one atom (a population of 0.95 or more:
    //!   cores and water's lone pairs) rotate among themselves at no cost in
    //!   L, so only their set is fixed: they are compared by their summed
    //!   populations, atom by atom; the rest are matched one to one.
    //!
    //! **The LIVVOs.** PySCF's RHF C of water and ethylene in cc-pVDZ,
    //! every column, in the tree's AO normalization, and PySCF's VVOs of it
    //! (`lo.vvo.vvo` over `lo.iao.iao`) and their LIVVOs at exponent 4,
    //! driven to a maximum, `tests/data/livvo_*`, written by
    //! `tests/data/livvo_reference.py`. The probe builds the IAOs and the
    //! LIVVOs from that C and its energies, as the step does. The bars, by
    //! analysis, one run:
    //!
    //! - the guard, `Cᵀ S C = I` at `1e-10`, as for the IBOs; `LᵀSL = I` and
    //!   `C_occᵀ S L = 0` at `1e-10`, the IAOs' `κ n ε` and the products'
    //!   rounding two decades under;
    //! - L before, of the VVOs that diagonalize F in their span, at `1e-10`
    //!   relative, the IAOs' bar, plus `8 δG / gap`: G off by the IAOs'
    //!   `δG ≈ 3e-12` turns its eigenvectors by `δG / gap`, `gap` the
    //!   smallest between F's eigenvalues there (`2.3e-3` in ethylene), and
    //!   `L_4` moves by at most 8 a radian;
    //! - L after and the populations, the IBOs' bars;
    //! - each LIVVO's `⟨l|F|l⟩`, ascending, at `2 θ max|F_lk|`, `θ = 1e-5`
    //!   the rotation the populations' bar allows and `max|F_lk|` PySCF's
    //!   LIVVOs' largest coupling (0.07 to 0.09).
    //! - each canonical virtual's `t_val` at `2e-10`, and each LIVVO's
    //!   populations by angular momentum at the populations' bar and its
    //!   bond reading exactly (`livvo_extras_match`).
    #![allow(
        clippy::disallowed_methods,
        reason = "a test reads its fixtures on the host, outside any step's body"
    )]
    #![allow(
        clippy::disallowed_macros,
        reason = "a test's host data, outside any step's body"
    )]

    use super::iao::IaoSpans;
    use super::livvo::{LivvoSpans, MOMENTA};
    use super::*;
    use std::path::{Path, PathBuf};

    use fb_core_gpu::budget::{Backing, DeviceBuf, Span};
    use fb_core_gpu::flow::{Bus, Dag, Executor, unpack_lower_in_place};
    use serde_json::Value;

    use crate::bus::Config;

    /// The probe: the fixture's C uploaded, and S under Pipek-Mezey; one
    /// block localized, over the IAOs under `mode = "ibo"`.
    #[derive(Clone, Copy)]
    pub(crate) struct ProbeStep;

    /// The probe's result.
    pub(crate) struct ProbeOutput {
        s: DeviceBuf<f64>,
        c_host: HeapSlab<f64>,
        info: Option<BlockInfo>,
        minimal: Option<Minimal>,
        /// `C_IAO` of the fixture's C, `m_min × m`.
        c_iao: HeapSlab<f64>,
        /// Under `livvo`, the LIVVOs, and the IAOs, `n × m_min`.
        livvo: Option<Box<Livvo>>,
        iao: HeapSlab<f64>,
    }

    /// The probe's layout, the step's order: the IAOs' tenants under "ibo"
    /// or `livvo`, the block's, the LIVVOs' under `livvo`, the fixture's C
    /// and ε staged, S's staging, `C_IAO`'s, the IAOs'.
    #[allow(clippy::type_complexity, reason = "the step's spans, in its order")]
    fn probe_layout(
        shared: &Shared,
        minimal: Option<&Minimal>,
        lwork: usize,
    ) -> (
        Layout,
        Layout,
        Option<IaoSpans>,
        BlockSpans,
        Option<LivvoSpans>,
    ) {
        let dims = &shared.dims;
        let (n, m, mm) = (dims.n_ao, dims.n_beta, minimal.map_or(0, Minimal::n));
        let (mut dev, mut pin) = (Layout::new(), Layout::new());
        let iao = minimal.map(|_| iao_layout(&mut dev, &mut pin, (n, mm, m), lwork));
        let block = block_layout(&mut dev, &mut pin, n, dims.n_atom, m);
        let livvo = (minimal.is_some() && shared.options::<LocalizationStep>().livvo)
            .then(|| livvo_layout(&mut dev, &mut pin, (n, mm, m, dims.n_atom), lwork));
        (dev, pin, iao, block, livvo)
    }

    /// The fixture's columns: every one under `livvo`, else the occupied.
    fn columns(shared: &Shared) -> usize {
        let livvo = shared.options::<LocalizationStep>().livvo;
        if livvo {
            shared.dims.n_ao
        } else {
            shared.dims.n_beta
        }
    }

    fn data(file: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data")
            .join(file)
    }

    /// The case's name, from its XYZ file's stem.
    fn case(shared: &Shared) -> String {
        let xyz = &shared.config.molecule.xyz;
        xyz.file_stem().unwrap().to_string_lossy().into_owned()
    }

    fn fixture(file: &str) -> (Vec<f64>, Vec<usize>) {
        let a = fb_io::npy::read_npy(&data(&format!("{file}.npy"))).unwrap();
        (a.data, a.shape)
    }

    impl Step<MainBus> for ProbeStep {
        const NAME: &'static str = "localization probe";
        type Output = ProbeOutput;
        type Reads = (OverlapStep, OrthogonalizerStep);
        type Request = ();

        fn slot(bus: &MainBus) -> &Slot<ProbeOutput> {
            &bus.localization_probe
        }

        fn placement(_: &Shared) -> Placement {
            Placement::Gpu0
        }

        fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
            let dims = &shared.dims;
            let (n, m) = (dims.n_ao, dims.n_beta);
            let options = shared.options::<LocalizationStep>();
            let ibo = options.mode == options::LocalizationMode::Ibo || options.livvo;
            let minimal = ibo.then(|| Minimal::place(shared)).transpose()?;
            let mm = minimal.as_ref().map_or(0, Minimal::n);
            let lwork = syevd_lwork([m, mm, mm.saturating_sub(m)], |r| {
                shared.syevd_lwork(budget, r)
            })?;
            let (mut dev, mut pin, _, _, _) = probe_layout(shared, minimal.as_ref(), lwork);
            let cols = columns(shared);
            let _: (Span<f64>, Span<f64>) = (dev.span(n * cols + cols), pin.span(n * cols + cols));
            let _: (Span<f64>, Span<f64>) = (pin.span(n * n), pin.span(mm * m));
            let _: Span<f64> = pin.span(n * mm);
            let livvo = match &minimal {
                Some(minimal) if options.livvo => Some(livvo_output(shared, budget, minimal)?),
                _ => None,
            };
            budget.scratch(GPU0, Kind::Device, dev.bytes());
            budget.scratch(GPU0, Kind::Pinned, pin.bytes());
            budget.locks([LockId::Gpu(GPU0)]);
            Ok(ProbeOutput {
                s: budget.device(GPU0, n * n),
                c_host: budget.heap(n * m),
                info: None,
                c_iao: budget.heap(mm * m),
                iao: budget.heap(if livvo.is_some() { n * mm } else { 0 }),
                minimal,
                livvo,
            })
        }

        fn compute(
            out: &mut ProbeOutput,
            view: &View<'_, MainBus, Self>,
            held: &mut Held<'_>,
            _: &StepStreams,
            scratch: &Lease<'_>,
        ) -> Status {
            let shared = view.shared();
            let (n, m) = (shared.dims.n_ao, shared.dims.n_beta);
            let name = case(shared);
            let (ibo, mm) = (
                out.minimal.is_some(),
                out.minimal.as_ref().map_or(0, Minimal::n),
            );
            let (livvo, cols) = (out.livvo.is_some(), columns(shared));
            let prefix = match (livvo, ibo) {
                (true, _) => "livvo",
                (false, true) => "ibo",
                (false, false) => "pm",
            };
            let (c, shape) = fixture(&format!("{prefix}_{name}_c"));
            assert_eq!(shape, [n, cols], "{name}: the fixture's C");
            let gpu = held.gpu(GPU0);
            let lwork = syevd_lwork([m, mm, mm.saturating_sub(m)], |r| gpu.syevd_lwork(r))?;
            let (mut dev, mut pin, iao, spans, livvo_spans) =
                probe_layout(shared, out.minimal.as_ref(), lwork);
            // The fixture's C and its orbital energies, staged, S's staging,
            // C_IAO's and the IAOs', after the block's own tenants.
            let (input, h_input) = (dev.span::<f64>(n * cols + cols), pin.span(n * cols + cols));
            let (s_span, h_c_iao) = (pin.span::<f64>(n * n), pin.span::<f64>(mm * m));
            let h_iao = pin.span::<f64>(n * mm);
            if !ibo {
                let (s, _) = fixture(&format!("pm_{name}_s"));
                let mut staged_s = scratch.pinned(GPU0, s_span);
                staged_s.copy_from_slice(&s);
                drop(gpu.stream().upload(&mut out.s, staged_s)?);
            }
            // The IBO and PM fixtures have no orbital energies: zero keeps
            // the order.
            let mut staged = scratch.pinned(GPU0, h_input);
            staged[..n * cols].copy_from_slice(&c);
            staged[n * cols..].fill(0.0);
            if livvo {
                let energies = &reference("livvo")["cases"][&name]["orbital_energies"];
                for (to, e) in staged[n * cols..]
                    .iter_mut()
                    .zip(energies.as_array().unwrap())
                {
                    *to = e.as_f64().unwrap();
                }
            }
            let mut input = scratch.device(GPU0, input);
            drop(gpu.stream().upload(&mut input, staged)?);
            let overlap = view.read(OverlapStep);
            let c_iao = match (iao, &out.minimal) {
                (Some(spans), Some(minimal)) => {
                    let x = view.read(OrthogonalizerStep);
                    let (s, c) = ((overlap.s(), x.x()), part(&input, 0, n * m));
                    let (a, c_iao) = intrinsic_atomic_orbitals(
                        gpu,
                        shared,
                        scratch,
                        spans,
                        minimal,
                        s,
                        &c,
                        (n, m),
                    )?;
                    Some((c_iao, &minimal.basis, a, minimal))
                }
                _ => None,
            };
            let info = localize_over(
                gpu,
                shared,
                scratch,
                spans,
                &Block {
                    options: shared.options::<LocalizationStep>(),
                    s: if ibo { overlap.s() } else { &out.s },
                    c: &part(&input, 0, n * m),
                    epsilon: &part(&input, n * cols, m),
                    n,
                    m,
                },
                c_iao.as_ref().map(|(c, basis, _, _)| (c, *basis)),
                &mut out.c_host,
                None,
            )?;
            out.info = Some(info);
            if let (Some(spans), Some(livvo), Some((c_iao, _, a, minimal))) =
                (livvo_spans, &mut out.livvo, &c_iao)
            {
                let block = Block {
                    options: shared.options::<LocalizationStep>(),
                    s: overlap.s(),
                    c: &part(&input, 0, n * n),
                    epsilon: &part(&input, n * n, n),
                    n,
                    m,
                };
                localize_virtuals(
                    gpu,
                    shared,
                    scratch,
                    spans,
                    (*minimal, a, c_iao),
                    &block,
                    livvo,
                )?;
                let read = gpu.stream().download(scratch.pinned(GPU0, h_iao), a)?;
                out.iao.copy_from_slice(&read.sync()?);
            }
            if let Some((c_iao, _, _, _)) = &c_iao {
                let read = gpu
                    .stream()
                    .download(scratch.pinned(GPU0, h_c_iao), c_iao)?;
                out.c_iao.copy_from_slice(&read.sync()?);
            }
            Ok(())
        }
        fn load(
            _: &mut Self::Output,
            _: &View<'_, MainBus, Self>,
            _: &mut Held<'_>,
            _: &StepStreams,
            _: &Lease<'_>,
        ) -> Status {
            unreachable!("the bus never loads {}", Self::NAME)
        }
        fn write(
            _: &Self::Output,
            _: &View<'_, MainBus, Self>,
            _: &mut Held<'_>,
            _: &StepStreams,
            _: &Lease<'_>,
        ) -> Status {
            Ok(())
        }
    }

    /// `<kind>_reference.json` of the fixtures.
    fn reference(kind: &str) -> Value {
        let text = std::fs::read_to_string(data(&format!("{kind}_reference.json"))).unwrap();
        serde_json::from_str(&text).unwrap()
    }

    /// The probe over the case's fixture at `exponent` in `mode`, with the
    /// LIVVOs where `livvo`, read by `read`.
    fn probe<T>(
        case: &str,
        (exponent, mode, livvo): (i32, &str, bool),
        read: impl Fn(&ProbeOutput, &Shared) -> T,
    ) -> T {
        let text = format!(
            "[molecule]\nxyz = \"{case}.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
             [scf.localization]\nexponent = {exponent}\nfunctional_tolerance = 1e-13\n\
             mode = \"{mode}\"\nlivvo = {livvo}\n"
        );
        let config = Config::parse(
            &text,
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data"),
        )
        .unwrap();
        let mut dag = Dag::new();
        dag.add(OverlapStep);
        dag.add(OrthogonalizerStep);
        dag.add(ProbeStep);
        let plan = dag
            .build(MainBus::setup(config, Backing::Real).unwrap())
            .unwrap();
        let executor = Executor::new(2);
        plan.budget(&executor).unwrap();
        plan.execute(&executor).unwrap();
        read(&plan.output(ProbeStep), plan.bus().shared())
    }

    /// L before and after of the case's fixture at `exponent`.
    fn localize(case: &str, exponent: i32) -> (f64, f64, usize) {
        probe(case, (exponent, "pipek_mezey", false), |out, _| {
            let info = out.info.as_ref().unwrap();
            (info.before, info.after, info.sweeps)
        })
    }

    /// L before and after against PySCF's, for water's odd count and
    /// borane's even one at both exponents. Catches a wrong angle or sign
    /// in a rotation, the padding mishandled (water), a round that skips
    /// or repeats an orbital, and a sweep loop that stops short. Needs a
    /// GPU.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    fn the_sweeps_match_pyscf_at_both_exponents() {
        for case in ["h2o", "bh3"] {
            let (functional, _) = fixture(&format!("pm_{case}_functional"));
            for (k, p) in [2, 4].into_iter().enumerate() {
                let (before, after, sweeps) = localize(case, p);
                let (want_before, want_after) = (functional[2 * k], functional[2 * k + 1]);
                let miss_before = (before - want_before).abs() / want_before;
                let miss_after = (after - want_after).abs();
                println!(
                    "{case} p={p}: {sweeps} sweeps; |dL before| {miss_before:.1e} relative, \
                     |dL after| {miss_after:.1e}"
                );
                assert!(
                    miss_before <= 1e-12,
                    "{case} p={p}: L before {before} vs {want_before}"
                );
                assert!(
                    miss_after <= 2e-12,
                    "{case} p={p}: L after {after} vs {want_after}"
                );
                assert!(sweeps >= 1, "{case} p={p}: no sweep");
            }
        }
    }

    /// `a b`, `a` `r × k` and `b` `k × c`, column-major; `aᵀ b` with `t`.
    fn mul(a: &[f64], b: &[f64], (r, k, c): (usize, usize, usize), t: bool) -> Vec<f64> {
        let at = |i: usize, l: usize| if t { a[l + k * i] } else { a[i + r * l] };
        let mut out = vec![0.0; r * c];
        for j in 0..c {
            for i in 0..r {
                out[i + r * j] = (0..k).map(|l| at(i, l) * b[l + k * j]).sum();
            }
        }
        out
    }

    /// Each orbital's population on each atom, orbital by atom, of the
    /// columns of `c_iao` (`mm × m`) over the atoms' function `offsets`.
    fn populations(c_iao: &[f64], mm: usize, offsets: &[usize]) -> Vec<Vec<f64>> {
        let column = |i: usize| &c_iao[mm * i..mm * (i + 1)];
        let on = |i: usize, a: usize| {
            column(i)[offsets[a]..offsets[a + 1]]
                .iter()
                .map(|v| v * v)
                .sum()
        };
        (0..c_iao.len() / mm)
            .map(|i| (0..offsets.len() - 1).map(|a| on(i, a)).collect())
            .collect()
    }

    /// The largest elementwise difference of two population lists, orbitals
    /// on one atom summed atom by atom and the rest matched one to one, each
    /// to the nearest left.
    fn population_miss(ours: &[Vec<f64>], want: &[Vec<f64>]) -> f64 {
        let n_atom = want[0].len();
        let dominant = |q: &[f64]| (0..n_atom).find(|&a| q[a] >= 0.95);
        let split = |list: &[Vec<f64>]| {
            let mut sums = vec![vec![0.0; n_atom]; n_atom];
            let mut rest = Vec::new();
            for q in list {
                match dominant(q) {
                    Some(a) => sums[a].iter_mut().zip(q).for_each(|(s, v)| *s += v),
                    None => rest.push(q.clone()),
                }
            }
            (sums, rest)
        };
        let ((our_sums, mut ours), (sums, want)) = (split(ours), split(want));
        assert_eq!(ours.len(), want.len(), "the orbitals on two atoms or more");
        let diff = |a: &[f64], b: &[f64]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max)
        };
        let mut miss = (0..n_atom)
            .map(|a| diff(&our_sums[a], &sums[a]))
            .fold(0.0, f64::max);
        for q in &want {
            let (k, d) = (0..ours.len())
                .map(|k| (k, diff(&ours[k], q)))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            miss = miss.max(d);
            ours.swap_remove(k);
        }
        miss
    }

    /// The IAO charges, L before and after, and each IBO's IAO populations
    /// against PySCF's, for water and ethylene at both exponents: the
    /// module's bars. Catches an IAO construction off by a term or a
    /// normalization (the charges), populations over the wrong functions or
    /// atoms (L before), and the IBO sweep's objective (L after and the
    /// populations). Needs a GPU.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    fn the_ibos_match_pyscfs_over_minao() {
        let reference = reference("ibo");
        let command = reference["provenance"]["command"].as_str().unwrap();
        for case in ["h2o", "ethylene"] {
            let want = &reference["cases"][case];
            for record in want["exponents"].as_array().unwrap() {
                let p = record["exponent"].as_i64().unwrap() as i32;
                let floats = |v: &Value| -> Vec<f64> {
                    v.as_array()
                        .unwrap()
                        .iter()
                        .map(|x| x.as_f64().unwrap())
                        .collect()
                };
                let (guard, charges, before, after, pops) =
                    probe(case, (p, "ibo", false), |out, shared| {
                        let (n, m) = (shared.dims.n_ao, shared.dims.n_beta);
                        let minimal = out.minimal.as_ref().unwrap();
                        let mm = minimal.n();
                        let mut s = fb_integrals_host::s_overlap::overlap(&shared.basis);
                        s.resize(n * n, 0.0);
                        unpack_lower_in_place(n, &mut s);
                        let (c, _) = fixture(&format!("ibo_{case}_c"));
                        let gram = mul(&c, &mul(&s, &c, (n, n, m), false), (m, n, m), true);
                        let guard = (0..m * m)
                            .map(|k| (gram[k] - f64::from(u8::from(k % (m + 1) == 0))).abs())
                            .fold(0.0, f64::max);
                        let offsets = offsets(minimal, shared.dims.n_atom);
                        let q = populations(&out.c_iao, mm, &offsets);
                        let charges: Vec<f64> = shared
                            .molecule
                            .atoms()
                            .iter()
                            .enumerate()
                            .map(|(a, atom)| {
                                let z = fb_basis::molecule::nuclear_charge(atom);
                                f64::from(z) - 2.0 * q.iter().map(|row| row[a]).sum::<f64>()
                            })
                            .collect();
                        // U = Cᵀ S C_local, the localized C_IAO = C_IAO U.
                        let u = mul(&c, &mul(&s, &out.c_host, (n, n, m), false), (m, n, m), true);
                        let local = mul(&out.c_iao, &u, (mm, m, m), false);
                        let info = out.info.as_ref().unwrap();
                        (
                            guard,
                            charges,
                            info.before,
                            info.after,
                            populations(&local, mm, &offsets),
                        )
                    });
                assert!(
                    guard <= 1e-10,
                    "{case}: |Cᵀ S C - I| = {guard:e} under the tree's S; write the fixtures again: \
                     {command}"
                );
                let want_charges = floats(&want["iao_charges"]);
                let charge_miss = charges
                    .iter()
                    .zip(&want_charges)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                let (want_before, want_after) = (
                    record["functional_before"].as_f64().unwrap(),
                    record["functional_after"].as_f64().unwrap(),
                );
                let miss_before = (before - want_before).abs() / want_before;
                let miss_after = (after - want_after).abs();
                let want_pops: Vec<Vec<f64>> = record["populations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(floats)
                    .collect();
                let pop_miss = population_miss(&pops, &want_pops);
                println!(
                    "{case} p={p}: |dq| {charge_miss:.1e}, |dL before| {miss_before:.1e} relative, \
                     |dL after| {miss_after:.1e}, |dQ| {pop_miss:.1e}"
                );
                assert!(
                    charge_miss <= 1e-10,
                    "{case}: IAO charges {charges:?} vs {want_charges:?}"
                );
                assert!(
                    miss_before <= 1e-10,
                    "{case} p={p}: L before {before} vs {want_before}"
                );
                assert!(
                    miss_after <= 1e-10 + 2.0 * (1e-13 + 1e-12),
                    "{case} p={p}: L after {after} vs {want_after}"
                );
                assert!(
                    pop_miss <= 1e-5,
                    "{case} p={p}: populations {pops:?} vs {want_pops:?}"
                );
            }
        }
    }

    /// The functions' offsets of each atom in MINAO, and its count last.
    fn offsets(minimal: &Minimal, n_atom: usize) -> Vec<usize> {
        let basis = &minimal.basis;
        (0..=n_atom)
            .map(|a| {
                if a < n_atom {
                    basis.ao_offset_sphe(basis.atom_shell_offset(a as u32)) as usize
                } else {
                    minimal.n()
                }
            })
            .collect()
    }

    /// The largest `|aᵀ S b - δ|` of `a` (`n × ca`) and `b` (`n × cb`)
    /// under the host overlap `s`, `δ` the identity where `identity`.
    fn gram_miss(
        s: &[f64],
        (a, b): (&[f64], &[f64]),
        (n, ca, cb): (usize, usize, usize),
        identity: bool,
    ) -> f64 {
        let gram = mul(a, &mul(s, b, (n, n, cb), false), (ca, n, cb), true);
        let delta = |k: usize| f64::from(u8::from(identity && k.is_multiple_of(ca + 1)));
        (0..ca * cb)
            .map(|k| (gram[k] - delta(k)).abs())
            .fold(0.0, f64::max)
    }

    /// Water's two LIVVOs and ethylene's six against PySCF's: L before and
    /// after, each one's IAO populations and `⟨l|F|l⟩`, and that they are
    /// orthonormal and orthogonal to the occupied orbitals, at the module's
    /// bars. Catches a VVO space off the occupied orbitals' complement
    /// (the orthogonality), a VVO basis not F's (L before, the energies),
    /// the sweeps at the wrong exponent or over the wrong populations (L
    /// after, the populations) and a key off `⟨l|F|l⟩` (the energies).
    /// Needs a GPU.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    fn the_livvos_match_pyscfs_over_minao() {
        let reference = reference("livvo");
        let command = reference["provenance"]["command"].as_str().unwrap();
        let floats = |v: &Value| -> Vec<f64> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect()
        };
        for case in ["h2o", "ethylene"] {
            let want = &reference["cases"][case];
            let k = want["n_occ"].as_u64().unwrap() as usize;
            let ((guard, orthogonal, before, after, energies, pops), extras) =
                probe(case, (4, "ibo", true), |out, shared| {
                    let n = shared.dims.n_ao;
                    let extras = out.livvo.as_ref().unwrap();
                    let livvo = extras.orbitals();
                    let (v, l) = (livvo.n_cols(), livvo.c());
                    let minimal = out.minimal.as_ref().unwrap();
                    let mut s = fb_integrals_host::s_overlap::overlap(&shared.basis);
                    s.resize(n * n, 0.0);
                    unpack_lower_in_place(n, &mut s);
                    let (c, _) = fixture(&format!("livvo_{case}_c"));
                    let guard = gram_miss(&s, (&c, &c), (n, n, n), true);
                    let orthogonal = gram_miss(&s, (l, l), (n, v, v), true).max(gram_miss(
                        &s,
                        (&c[..n * k], l),
                        (n, k, v),
                        false,
                    ));
                    let mm = minimal.n();
                    let c_iao = mul(&out.iao, &mul(&s, l, (n, n, v), false), (mm, n, v), true);
                    let offsets = offsets(minimal, shared.dims.n_atom);
                    let n_atom = shared.dims.n_atom;
                    (
                        (
                            guard,
                            orthogonal,
                            livvo.functional_before(),
                            livvo.functional_after(),
                            livvo.orbital_energies().to_vec(),
                            populations(&c_iao, mm, &offsets),
                        ),
                        (
                            extras.valence_character().to_vec(),
                            extras.populations().to_vec(),
                            record::bonds(extras, n_atom),
                            n_atom,
                        ),
                    )
                });
            assert!(
                guard <= 1e-10,
                "{case}: |Cᵀ S C - I| = {guard:e} under the tree's S; write the fixtures again: \
                 {command}"
            );
            let vvo = floats(&want["vvo_energies"]);
            let gap = vvo
                .windows(2)
                .map(|w| w[1] - w[0])
                .fold(f64::INFINITY, f64::min);
            let want_before = want["functional_before"].as_f64().unwrap();
            let want_after = want["functional_after"].as_f64().unwrap();
            let miss_before = (before - want_before).abs() / want_before;
            let miss_after = (after - want_after).abs();
            let want_energies = floats(&want["orbital_energies_after"]);
            let energy_miss = energies
                .iter()
                .zip(&want_energies)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            let energy_bar = 1e-10 + 2.0 * 1e-5 * want["fock_offdiagonal"].as_f64().unwrap();
            let want_pops: Vec<Vec<f64>> = want["populations"]
                .as_array()
                .unwrap()
                .iter()
                .map(floats)
                .collect();
            let pop_miss = population_miss(&pops, &want_pops);
            println!(
                "{case}: {} LIVVOs, |LᵀSL - I|, |CᵀSL| {orthogonal:.1e}, |dL before| \
                 {miss_before:.1e} relative, |dL after| {miss_after:.1e}, |de| {energy_miss:.1e}, \
                 |dQ| {pop_miss:.1e}",
                energies.len()
            );
            assert_eq!(energies.len(), want_energies.len(), "{case}: the LIVVOs");
            assert!(
                orthogonal <= 1e-10,
                "{case}: LᵀSL - I or CᵀSL {orthogonal:e}"
            );
            assert!(
                miss_before <= 1e-10 + 8.0 * 3e-12 / gap,
                "{case}: L before {before} vs {want_before}"
            );
            assert!(
                miss_after <= 1e-10 + 2.0 * (1e-13 + 1e-12),
                "{case}: L after {after} vs {want_after}"
            );
            assert!(
                energy_miss <= energy_bar,
                "{case}: <l|F|l> {energies:?} vs {want_energies:?}"
            );
            assert!(
                pop_miss <= 1e-5,
                "{case}: populations {pops:?} vs {want_pops:?}"
            );
            livvo_extras_match(case, want, extras);
        }
    }

    /// The canonical virtuals' `t_val` and each LIVVO's populations by
    /// angular momentum and bond reading against the case's reference
    /// `want`, `(t_val, populations, bonds, n_atom)` the probe's: the
    /// module's bars (`livvo`'s "What they say about the virtuals").
    /// `t_val` at `2e-10`: V's span is PySCF's to the `1e-10` that
    /// `C_occᵀ S L` holds, and a squared projection on it moves by at most
    /// twice the angle. Each reference LIVVO is matched to the nearest of
    /// ours by its populations, at the populations' bar, `1e-5`, the
    /// sweeps' own (their `functional_tolerance`); the reading, its kind
    /// and its centers' atoms, is then the same, the reference standing
    /// `1e-3` clear of either threshold. Catches a `t_val` off Y's rows
    /// (another span, a column norm), populations over the wrong rows of
    /// `[L; L_IAO]` or the wrong function's l, and a reading's threshold
    /// or kind off the C++ step's.
    fn livvo_extras_match(
        case: &str,
        want: &Value,
        (t_val, pops, bonds, n_atom): (Vec<f64>, Vec<f64>, Value, usize),
    ) {
        let floats = |v: &Value| -> Vec<f64> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect()
        };
        let want_t = floats(&want["valence_character"]);
        let t_miss = (t_val.iter().zip(&want_t))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(
            t_val.len() == want_t.len() && t_miss <= 2e-10,
            "{case}: t_val {t_val:?} vs {want_t:?}"
        );
        let want_by_l: Vec<Vec<f64>> = (want["populations_by_l"].as_array().unwrap().iter())
            .map(|j| j.as_array().unwrap().iter().flat_map(&floats).collect())
            .collect();
        let ours: Vec<&[f64]> = pops.chunks(MOMENTA * n_atom).collect();
        let atoms = |bond: &Value| -> Vec<u64> {
            let mut a: Vec<u64> = (bond["centers"].as_array().unwrap().iter())
                .map(|c| c["atom"].as_u64().unwrap())
                .collect();
            a.sort_unstable();
            a
        };
        let mut left: Vec<usize> = (0..ours.len()).collect();
        let mut miss = 0.0_f64;
        assert_eq!(ours.len(), want_by_l.len(), "{case}: the LIVVOs");
        for (j, q) in want_by_l.iter().enumerate() {
            let diff = |k: usize| {
                (ours[k].iter().zip(q))
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max)
            };
            let at = (0..left.len())
                .min_by(|&a, &b| diff(left[a]).total_cmp(&diff(left[b])))
                .unwrap();
            let k = left.swap_remove(at);
            miss = miss.max(diff(k));
            let (ours, theirs) = (&bonds[k], &want["bonds"][j]);
            assert!(
                ours["kind"] == theirs["kind"] && atoms(ours) == atoms(theirs),
                "{case}: LIVVO {k} reads {ours}, PySCF's {j} {theirs}"
            );
        }
        println!("{case}: |dt_val| {t_miss:.1e}, |dQ by l| {miss:.1e}, bonds {bonds}");
        assert!(
            miss <= 1e-5,
            "{case}: populations by l {pops:?} vs {want_by_l:?}"
        );
    }

    /// The exponent each mode takes when the table writes none, 2 under
    /// `"pipek_mezey"` and Knizia's 4 under `"ibo"`, and one written kept
    /// under either: catches IBO silently run at Pipek-Mezey's default.
    #[test]
    fn an_unwritten_exponent_is_the_modes() {
        let exponent = |table: &str| {
            let text = format!(
                "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                 [scf.localization]\n{table}"
            );
            let config = Config::parse(&text, Path::new(".")).unwrap();
            config.options::<LocalizationStep>().exponent()
        };
        assert_eq!(exponent(""), 2, "pipek_mezey's default");
        assert_eq!(exponent("mode = \"ibo\"\n"), 4, "ibo's default");
        assert_eq!(
            exponent("mode = \"ibo\"\nexponent = 2\n"),
            2,
            "ibo at 2, as written"
        );
        assert_eq!(
            exponent("exponent = 4\n"),
            4,
            "pipek_mezey at 4, as written"
        );
    }

    /// MINAO carries no potassium: `mode = "ibo"` over KH is refused at its
    /// budget, `Unsupported`, naming the element, before anything runs.
    #[test]
    fn an_element_minao_lacks_is_refused_by_name() {
        let dir = std::env::temp_dir().join(format!("fb_ibo_potassium_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("kh.xyz"), "2\n\nK 0 0 0\nH 0 0 2.24\n").unwrap();
        let text = "[molecule]\nxyz = \"kh.xyz\"\n[basis]\nname = \"def2-svp\"\n\
                    [eri]\naux_basis = \"def2-universal-jkfit\"\n[scf]\n\
                    [scf.localization]\nmode = \"ibo\"\n";
        let config = Config::parse(text, &dir).unwrap();
        let plan = crate::plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap();
        let Err(error) = plan.budget(&Executor::new(2)) else {
            panic!("potassium is refused");
        };
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(
            error.kind,
            fb_core::error_handling::ErrorKind::Unsupported,
            "{}",
            error.message
        );
        assert!(
            error.message.contains("MINAO carries no K (Z = 19)"),
            "{}",
            error.message
        );
    }
}
