//! The DF-MP2 Hessian's amplitudes' part (`docs/mp2_hessian.md`, "The
//! Hessian"): `mp2_hessian_amplitudes`, the loop over batches of atoms from
//! the first-order `B_ia` to the response phase's densities and the rows of
//! the part. This module is private, so rustdoc publishes no page for this
//! header; the spec is on [`Mp2HessianAmplitudesStep`]'s page.
//!
//! `calculation = "mp2_hessian"` plans it ([`mp2_hessian::planned`]), and
//! `hessian_response` keeps its whole stacks for it; the `eri` step makes
//! the ERI buffer at the step's least ([`least`]).
//!
//! **Its files** (`docs/step_files.md`, "Files"), off by default, written
//! at the step's end when it writes, under a temporary name then renamed,
//! and read in place of the work by its load, which writes the bytes it
//! read; `x = 3 A + k` the coordinate:
//!
//! - `mp2_amplitudes_hessian.npy`, the part, `3 n_atom × 3 n_atom` in C
//!   order, row x the perturbation's;
//! - `mp2_first_order_occupied.npy`, P^(x)_ij, `n_act × n_act ×
//!   (3 n_atom + 3)`, `mp2_first_order_virtual.npy`, P^(x)_ab, `n_vir ×
//!   n_vir × (3 n_atom + 3)`, `mp2_first_order_y.npy`, the first-order Y,
//!   `n_mo × (n_act + n_vir) × (3 n_atom + 3)`, and
//!   `mp2_rotated_gamma.npy`, the rotated stack, `n_mo × n_vir ×
//!   (3 n_atom + 3)`, each with the field's three columns last, float64 in Fortran
//!   order, the stack's bytes as they are held.

use std::ops::Range;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{
    Budget, DeviceScratch, HeapSlab, Kind, Layout, Lease, Ledger, PinnedScratch, Span,
};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, Part, part, part_mut, wwr_blas_diag_type, wwr_blas_fill_mode,
};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View, fan_out};
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{CoulombPair, EriManager, ResidentScratch};
use fb_integrals_host::df_metric_gradient::metric_gradient;
use fb_integrals_host::df_metric_hessian::metric_first_gather;
use fb_mp2::{DensityPhase, ResponsePhase};

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::eri::EriStep;
use crate::steps::hessian_response::{DIPOLE, HessianResponseStep};
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::metric::MetricStep;
use crate::steps::mp2::{Mp2PairsStep, Mp2Step, orbitals};
use crate::steps::mp2_gradient::{Mp2DensityStep, Mp2ResponseStep};
use crate::steps::mp2_hessian;
use crate::steps::overlap::OverlapStep;
use crate::steps::scf::ScfStep;
use crate::steps::{
    Files, GPU0, LEFT, OP_N, OP_T, RIGHT, Report, aux_basis, lock_eri_and_every_gpu, read_file,
    table, write_file,
};

/// The metric factor's triangle.
const LOWER: wwr_blas_fill_mode = wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER;
/// The metric factor's diagonal, read.
const NON_UNIT: wwr_blas_diag_type = wwr_blas_diag_type::WWR_BLAS_DIAG_NON_UNIT;

/// The `(device, pinned)` bytes the ERI buffer and its staging hold at the
/// least, `least` raised to the least batch of every call the step makes
/// of the manager when the plan has it ([`mp2_hessian::planned`]) and the derivatives
/// reach its basis, `least` as it is otherwise: the fitted derivative
/// transform and the two rotations between the active occupied orbitals
/// and the virtuals ([`EriManager::transform_derivative_least`],
/// [`EriManager::transform_least`]), the three passes against B at either
/// block on the right ([`EriManager::lambda_least`]), and pass two over a
/// store of `n_vir` by
/// `n_act` with one Coulomb pair on `n_gpus` GPUs
/// ([`EriManager::three_center_least`]); and with `mp2_hessian_response`
/// planned, its two derivative calls' (`response_least`).
pub(crate) fn least(shared: &Shared, n_gpus: usize, least: (usize, usize)) -> (usize, usize) {
    let d = &shared.dims;
    let (Some((_, a, v)), Some(aux)) = (orbitals(&shared.config, d), shared.aux.as_ref()) else {
        return least;
    };
    if !mp2_hessian::planned(&shared.config) || EriManager::derivatives_reach(&d.eri).is_err() {
        return least;
    }
    [
        EriManager::transform_derivative_least(&d.eri, aux, (a, v)),
        EriManager::transform_least(&d.eri, (a, v)),
        EriManager::lambda_least(&d.eri, (v, a)),
        EriManager::lambda_least(&d.eri, (a, v)),
        EriManager::three_center_least(&d.eri, aux, (v, a), 1, n_gpus),
    ]
    .into_iter()
    .fold(response_least(shared, least), |l, call| {
        (l.0.max(call.0), l.1.max(call.1))
    })
}

/// The part's file, `3 n_atom × 3 n_atom` in C order.
const ROWS_FILE: &str = "mp2_amplitudes_hessian.npy";
/// P^(x)_ij's file.
const P_IJ_FILE: &str = "mp2_first_order_occupied.npy";
/// P^(x)_ab's file.
const P_AB_FILE: &str = "mp2_first_order_virtual.npy";
/// The first-order Y's file.
const Y_FILE: &str = "mp2_first_order_y.npy";
/// The rotated stack's file.
const ROTATED_FILE: &str = "mp2_rotated_gamma.npy";

/// The `mp2_hessian_amplitudes` step: all-GPU under the manager's lock,
/// reading the manager, the metric, the SCF, `hessian_shell`'s M¹,
/// `hessian_response`'s U and whole stacks, B_ia and Γ.
///
/// With x a nuclear coordinate `3 A + k`, U^x the orbitals' first-order
/// response over every orbital pair (`docs/mp2_hessian.md`, "The
/// first-order response": the CPHF's virtual-occupied block, `−U_voᵀ −
/// S^x_ov`, `−½ S^x` within the frozen, active and virtual blocks, and
/// `hessian_response`'s frozen-active block), `F̃^x = F^(x) + G(D^x) +
/// U^xᵀ ε + ε U^x`, `m^x = L⁻¹ M^x L⁻ᵀ` and B, Γ the gradient's, the step
/// forms for each coordinate
///
/// ```text
/// B̃^x   = B^[x] + U^xᵀ B + B U^x                     the half gauge, the ia block
/// R^x, P^(x)_ij, P^(x)_ab                            the response phase at B̃^x and F̃^x
/// Γ^(x) = R^x − ½ m^x Γ                               the r gauge
/// H_xy  = 4 Σ (L⁻ᵀ Γ^(x))·T^[y] + Σ_PQ M^y_PQ Ω^(x)_PQ
/// Ω^(x) = W[Γ^(x), −4 B] + W[R^x, 2 B] + W[Γ, −2 B̃^x],    W[A, B] = ½ L⁻ᵀ (A Bᵀ + B Aᵀ) L⁻¹
/// ```
///
/// Ω^(x) is the page's `L⁻ᵀ (−2 (Γ^(x) Bᵀ + B Γ^(x)ᵀ) + (B Γ_tᵀ + Γ_t Bᵀ))
/// L⁻¹` with `Γ_t = Σ T̃^x B`, which the phase does not give alone: since
/// `T̃_ij^ab = T̃_ji^ba`, `B (Σ T̃ B̃^x)ᵀ = Γ B̃^xᵀ`, so `B Γ_tᵀ = B R^xᵀ − Γ
/// B̃^xᵀ`. The part is not symmetric alone; with the response part it is
/// (`docs/mp2_hessian.md`, "The Hessian"). The step also keeps, for
/// `mp2_hessian_response`, the first-order Y, `Y^(x) = Cᵀ [Λ°^(x) Λᵛ^(x)]`,
/// the gradient's two back-transforms at Γ^(x), and the rotated stack
/// `K^x_sa = Σ_Q,i Γ_Q,ia (U^xᵀ B)_Q,is`, which gives the U^x U^y term
/// against the MP2 Γ as `K^x·U^y + K^y·U^x`.
///
/// **The field** (`docs/mp2_hessian.md`, "The dipole derivative", "The
/// polarizability"): after the last batch, each component F_c at
/// `hessian_response`'s U^F, `F^[F] = μ_c` and G(D^F)
/// ([`HessianResponseOutput::field`]) gets its K^F, then `B̃^F = U^Fᵀ B + B
/// U^F` (`B^[F]` zero) and F̃^F's blocks as a coordinate's, one response
/// phase over the three components, and each one's P^(F) and Y^(F) at
/// `Γ^(F) = R^F` (`m^F` zero), the last three columns of the stacks. With
/// `T^[F]` and `M^F` zero a field's row of this part is zero, so no fit,
/// pass two or Ω runs for it; its Y and P are read by the response part's
/// field-against-field block, the polarizability.
///
/// **A batch of atoms at a time**, s of them, `3 s` coordinates. A batch's
/// first-order `B_ia` on gpu0, `3 s n_aux n_act n_vir` doubles, and the
/// response phase share `[mp2] mem_per_gpu`, the phase cut from what the
/// batch leaves; unset, the limit is the 2 GiB default, lowered where the
/// device cap refuses the plan ([`run`]), raised to one atom's and the
/// phase's least ([`ResponsePhase::least_bytes`]). Of the
/// batches that fit, s is the one whose phases take the fewest
/// [`tasks`](ResponsePhase::tasks) over every batch, the wider on a tie:
/// a task recomputes every row of the zeroth-order amplitudes, which its
/// pass's perturbations share, while the rest of the phase's work goes
/// with the perturbations whatever the batch, so a batch too wide for
/// the phase to keep its width costs more than the extra batches of a
/// narrower one (`docs/mp2_hessian.md`, "What a run measured"). For each
/// batch:
///
/// 1. `B^[x]`, [`EriManager::transform_derivative`] over the batch's atoms
///    between C_act and C_vir, carried to the host;
/// 2. for each coordinate, `C U^x` on gpu0, then the two rotations, each an
///    [`EriManager::transform`] at a rotated factor, added on the host, the
///    rotated stack from [`EriManager::lambda`] over Γ with its indices
///    exchanged against `C U^x_act`, and F̃^x's two blocks on the host,
///    each symmetrised as the phase requires;
/// 3. the response phase ([`ResponsePhase::run_share`]) on every GPU, its
///    tasks dealt as `mp2_density`'s blocks are, P^(x) added in block
///    order;
/// 4. for each coordinate, `m^x Γ` on gpu0 (two gemms over M¹'s rows on A
///    and one trsm against L, the metric factored once by
///    `fb_recipes::cholesky`, against `c_Γ = L⁻ᵀ Γ` formed once), Γ^(x),
///    its two back-transforms ([`EriManager::lambda`]), the fit on gpu0
///    (`fit_coordinate`: `L⁻ᵀ Γ^(x)` and the weight Ω^(x)), `L⁻ᵀ Γ^(x)`
///    kept in the coordinate's slab of R^x, and `Σ M^y Ω^(x)` on the host
///    pool (`metric_gradient`);
/// 5. pass two once over the batch's `L⁻ᵀ Γ^(x)`, a density each
///    ([`EriManager::three_center`]'s several densities, the scale 2, one
///    Coulomb pair of zeros), so the derivative integrals are formed once
///    a launch for up to `FB_THREE_CENTER_GRADIENT_MAX_DENSITIES`
///    coordinates (#2780).
///
/// The batch's `B̃^x` and R^x are on the host heap and dropped with it;
/// nothing of `3 n_atom × n_aux n_act n_vir` is held (`docs/mp2_hessian.md`,
/// "What it holds").
///
/// [`HessianResponseOutput::field`]: crate::HessianResponseOutput::field
/// [`run`]: crate::run
#[derive(Clone, Copy)]
pub struct Mp2HessianAmplitudesStep;

/// The amplitudes' part and the first-order stacks on the host, and the
/// batch's working slabs.
pub struct Mp2HessianAmplitudesOutput {
    rows: HeapSlab<f64>,
    p_ij: HeapSlab<f64>,
    p_ab: HeapSlab<f64>,
    y: HeapSlab<f64>,
    rotated: HeapSlab<f64>,
    /// A batch's `B̃^x`, then the R^x the phase leaves, `3 s n_aux n_act
    /// n_vir` each.
    b_tilde: HeapSlab<f64>,
    gamma_x: HeapSlab<f64>,
    /// The phase's blocks' shares of P^(x).
    shares: HeapSlab<f64>,
    /// F̃^x's active blocks then its virtual blocks, a batch's.
    fock: HeapSlab<f64>,
    /// Γ^(x), then `L⁻ᵀ Γ^(x)`, `n_aux n_act n_vir`; and the two
    /// rotations.
    store: HeapSlab<f64>,
    partner: HeapSlab<f64>,
    /// Γ with its indices exchanged, and Γ^(x)'s.
    gamma_t: HeapSlab<f64>,
    gamma_x_t: HeapSlab<f64>,
    /// A back-transform's Λ, `n_ao × n_vir` at most.
    lambda: HeapSlab<f64>,
    /// Ω^(x), `n_aux²`.
    omega: HeapSlab<f64>,
    /// The Coulomb pair's vector, zeros, and the pass's terms, a batch's.
    zeros: HeapSlab<f64>,
    term: HeapSlab<f64>,
    sizing: Sizing,
}

impl Mp2HessianAmplitudesOutput {
    /// The amplitudes' part, `3 n_atom × 3 n_atom` hartree/bohr², element
    /// `(x, y)` at `x 3 n_atom + y`, row x the perturbation's: not
    /// symmetric alone.
    #[must_use]
    pub fn rows(&self) -> &[f64] {
        &self.rows
    }

    /// P^(x)_ij, `n_act n_act × (3 n_atom + 3)` column-major, `P^(x)_ij` at
    /// `i + n_act j` of column x, over the active occupied orbitals: the
    /// nuclear coordinates', then a field component's.
    #[must_use]
    pub fn p_ij(&self) -> &[f64] {
        &self.p_ij
    }

    /// P^(x)_ab, `n_vir n_vir × (3 n_atom + 3)` column-major, the field's
    /// three columns last.
    #[must_use]
    pub fn p_ab(&self) -> &[f64] {
        &self.p_ab
    }

    /// The first-order Y, `Cᵀ [Λ°^(x) Λᵛ^(x)]`, `n_mo (n_act + n_vir) ×
    /// (3 n_atom + 3)` column-major: `Y_pi = Σ_Q,a B_Q,pa Γ^(x)_Q,ia` at
    /// `p + n_mo i` and `Y_pa = Σ_Q,i B_Q,ip Γ^(x)_Q,ia` at
    /// `p + n_mo (n_act + a)` of column x, p over every orbital; the
    /// field's three columns last.
    #[must_use]
    pub fn y(&self) -> &[f64] {
        &self.y
    }

    /// The rotated stack `K^x_sa = Σ_Q,i Γ_Q,ia (U^xᵀ B)_Q,is`, `n_mo n_vir
    /// × (3 n_atom + 3)` column-major, `K^x_sa` at `s + n_mo a` of column x:
    /// the nuclear coordinates', then a field component's at
    /// `hessian_response`'s U^F ([`HessianResponseOutput::field`]).
    ///
    /// [`HessianResponseOutput::field`]: crate::HessianResponseOutput::field
    #[must_use]
    pub fn rotated(&self) -> &[f64] {
        &self.rotated
    }

    /// The atoms a batch.
    #[must_use]
    pub fn atoms(&self) -> usize {
        self.sizing.atoms
    }
}

/// The batch and the phases cut from `[mp2] mem_per_gpu`.
#[derive(Clone, Copy)]
struct Sizing {
    atoms: usize,
    /// The phase of a whole batch, of the last, and of the field's three
    /// components, each cut from the grant a whole batch's slab leaves.
    phases: [ResponsePhase; 3],
    /// The atoms of the last batch.
    last: usize,
}

impl Sizing {
    /// The most device, staging and landing doubles any phase takes, and
    /// the most host doubles of their shares.
    fn most(&self) -> (usize, usize, usize, usize) {
        let perturbations = [3 * self.atoms, 3 * self.last, DIPOLE];
        let most = |len: fn(&ResponsePhase) -> usize| self.phases.iter().map(len).max();
        (
            most(ResponsePhase::device_len).unwrap_or(0),
            most(ResponsePhase::staging_len).unwrap_or(0),
            most(ResponsePhase::landing_len).unwrap_or(0),
            self.phases
                .iter()
                .zip(perturbations)
                .map(|(phase, k)| shares_len(phase, k))
                .max()
                .unwrap_or(0),
        )
    }
}

/// The doubles of `phase`'s blocks' shares of every perturbation's
/// densities, what [`ResponsePhase::deal`] cuts.
fn shares_len(phase: &ResponsePhase, n_pert: usize) -> usize {
    n_pert * phase.blocks() * phase.shares_len()
}

/// The batch of the plan at `shared`: of the batches whose first-order
/// `B_ia` leaves the phase its least, the one of the fewest tasks over
/// every batch, the wider on a tie.
///
/// # Errors
/// `InvalidConfig` for a set `[mp2] mem_per_gpu` under one atom's
/// first-order `B_ia` and the phase's least, naming the key and the bytes.
/// `Unsupported` for a batch of one atom past the 32-bit extents.
fn sizing(shared: &Shared, (a, v): (usize, usize)) -> Result<Sizing> {
    let (q, n_atom) = (shared.dims.eri.n_aux, shared.dims.n_atom);
    let options = table::<Mp2Step, _>(shared.config.mp2.as_ref())?;
    let slab = |s: usize| 3 * s * q * a * v * size_of::<f64>();
    let phase = ResponsePhase::least_bytes(q, a, v);
    let least = slab(1).saturating_add(phase);
    let limit = usize::try_from(options.grant(least)).unwrap_or(usize::MAX);
    if limit < least {
        return Err(Error::config(format!(
            "[mp2] mem_per_gpu = {limit} holds no batch of the mp2_hessian_amplitudes step: one \
             atom's first-order B_ia, {q} aux functions × {a} occupied × {v} virtual orbitals \
             three times, and the response phase's least need {least} bytes"
        )));
    }
    let fits = |s: usize| i32::try_from(3 * s * a * v).is_ok() && slab(s) + phase <= limit;
    let widest = (1..=n_atom).rev().find(|&s| fits(s)).ok_or_else(|| {
        Error::unsupported(format!(
            "the mp2_hessian_amplitudes step: a batch of one atom's {} columns pass a 32-bit \
             extent",
            3 * a * v
        ))
    })?;
    // Each batch at s atoms, the phase cut from what its slab leaves, and
    // the walk's tasks over every batch.
    let at = |s: usize| {
        let grant = limit - slab(s);
        let last = n_atom - s * (n_atom.div_ceil(s) - 1);
        let cut = |k: usize| ResponsePhase::new(q, a, v, k, grant);
        let phases = [cut(3 * s)?, cut(3 * last)?, cut(DIPOLE)?];
        let tasks = (n_atom.div_ceil(s) - 1) * phases[0].tasks() + phases[1].tasks();
        Some((
            tasks,
            Sizing {
                atoms: s,
                phases,
                last,
            },
        ))
    };
    // The fewest tasks, the wider batch on a tie.
    (1..=widest)
        .rev()
        .filter_map(at)
        .min_by_key(|&(tasks, _)| tasks)
        .map(|(_, sizing)| sizing)
        .ok_or_else(|| Error::unsupported("the mp2_hessian_amplitudes step: no phase fits"))
}

/// The grant an unset `[mp2] mem_per_gpu` takes in the plan made again
/// after `ledger` refused the plan at `shared` ([`run`]): under
/// `calculation = "mp2_hessian"` with the key unset and a device cap
/// refused, the most of the grant the chain's MP2 phases take,
/// `mp2_density`'s phase or a batch of this step's first-order `B_ia` and
/// its phase, less the bytes the GPU furthest past its cap is over, so
/// the larger of the two takes at least that much less. `None` for any
/// other plan or refusal, and where that grant is no lower than the one
/// the plan had, each phase at its least.
///
/// [`run`]: crate::run
pub(crate) fn lowered_grant(shared: &Shared, ledger: &Ledger) -> Option<u64> {
    let (config, dims) = (&shared.config, &shared.dims);
    let options = config.mp2.as_ref().filter(|m| m.mem_per_gpu.is_none())?;
    let over = (0..ledger.gpus())
        .map(|gpu| {
            ledger
                .device_total(gpu)
                .saturating_sub(ledger.caps().device[gpu].used)
        })
        .max()
        .filter(|&over| over > 0 && mp2_hessian::planned(config))?;
    let (_, a, v) = orbitals(config, dims)?;
    let q = dims.eri.n_aux;
    let grant = options.grant(DensityPhase::least_bytes(q, a, v));
    let density = DensityPhase::new(q, a, v, usize::try_from(grant).unwrap_or(usize::MAX))?;
    let sizing = sizing(shared, (a, v)).ok()?;
    let batch = 3 * sizing.atoms * q * a * v + sizing.most().0;
    let taken = (density.device_len().max(batch) * size_of::<f64>()) as u64;
    taken
        .checked_sub(over)
        .filter(|&lowered| lowered < options.unset)
}

/// The step's scratch on GPU `gpu`, one layout for `mem_budget`'s
/// declaration and `run`'s carving: at the start of each kind pass two's,
/// then on gpu0 the transform's records; then the phase's
/// scratch and staging, the orbital energies and a batch's Fock blocks;
/// and on gpu0 M¹, L, the tile and flag of its factorization, `c_Γ`, Z,
/// U^x, `C U^x`, the first-order `B_ia` of a batch, whose room the fit
/// takes once the batch's has come down, and the fit's product, `n_aux²`,
/// with their host ends.
struct Tenants {
    device: Layout,
    pinned: Layout,
    /// The `past` of the transform.
    pass: (usize, usize),
    scratch: Span<f64>,
    eps: Span<f64>,
    fock: Span<f64>,
    staging: Span<f64>,
    landing: Span<f64>,
    h_eps: Span<f64>,
    h_fock: Span<f64>,
    gpu0: Option<Gpu0>,
}

/// gpu0's tenants past the others'.
struct Gpu0 {
    m1: Span<f64>,
    l: Span<f64>,
    tile: Span<f64>,
    flag: Span<i32>,
    c_gamma: Span<f64>,
    z: Span<f64>,
    u: Span<f64>,
    factors: Span<f64>,
    slab: Span<f64>,
    product: Span<f64>,
    h_m1: Span<f64>,
    h_z: Span<f64>,
    h_u: Span<f64>,
    h_slab: Span<f64>,
    h_y: Span<f64>,
}

/// The layout at `dims`, `(a, v)` orbitals and `sizing` on GPU `gpu`.
fn tenants(dims: &Dims, (a, v): (usize, usize), sizing: &Sizing, gpu: usize) -> Tenants {
    let (n, q) = (dims.n_ao, dims.eri.n_aux);
    let qav = q * a * v;
    let pass = EriManager::three_center_scratch(&dims.eri, dims.n_atom, 1, (0, 0));
    let transform = EriManager::transform_derivative_scratch(&dims.eri, pass);
    let ahead = if gpu == GPU0 { transform } else { pass };
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _: Span<u8> = device.span(ahead.0);
    let _: Span<u8> = pinned.span(ahead.1);
    let (d_len, s_len, l_len, _) = sizing.most();
    let fock = 3 * sizing.atoms * (a * a + v * v);
    let mut t = Tenants {
        pass,
        scratch: device.span(d_len),
        eps: device.span(a + v),
        fock: device.span(fock),
        staging: pinned.span(s_len),
        landing: pinned.span(l_len),
        h_eps: pinned.span(a + v),
        h_fock: pinned.span(fock),
        gpu0: None,
        device: Layout::new(),
        pinned: Layout::new(),
    };
    t.gpu0 = (gpu == GPU0).then(|| Gpu0 {
        m1: device.span(3 * q * q),
        l: device.span(q * q),
        tile: device.span(fb_recipes::CHOLESKY_TILE * fb_recipes::CHOLESKY_TILE),
        flag: device.span(1),
        c_gamma: device.span(qav),
        z: device.span(qav),
        u: device.span(n * n),
        factors: device.span(n * n),
        slab: device.span(3 * sizing.atoms * qav),
        product: device.span(q * q),
        h_m1: pinned.span(3 * q * q),
        h_z: pinned.span(qav),
        h_u: pinned.span(n * n),
        h_slab: pinned.span(3 * sizing.atoms * qav),
        h_y: pinned.span(q * q),
    });
    t.device = device;
    t.pinned = pinned;
    t
}

/// The step's files at `config` and `dims`, each its name and its shape.
fn files(config: &Config, dims: &Dims) -> [(&'static str, Vec<usize>); 5] {
    let (_, a, v) = orbitals(config, dims).unwrap_or_default();
    let (n, x) = (dims.n_ao, 3 * dims.n_atom);
    [
        (ROWS_FILE, Vec::from([x, x])),
        (P_IJ_FILE, Vec::from([a, a, x + DIPOLE])),
        (P_AB_FILE, Vec::from([v, v, x + DIPOLE])),
        (Y_FILE, Vec::from([n, a + v, x + DIPOLE])),
        (ROTATED_FILE, Vec::from([n, v, x + DIPOLE])),
    ]
}

/// The step's files written at its end, when it writes.
///
/// # Errors
/// `Io`, naming the file that cannot be written.
fn write(out: &Mp2HessianAmplitudesOutput, shared: &Shared) -> Status {
    let config = &shared.config;
    let [rows, p_ij, p_ab, y, rotated] = files(config, &shared.dims);
    if let Some(dir) = config
        .output
        .as_ref()
        .filter(|_| config.writes(Mp2HessianAmplitudesStep::NAME))
    {
        fb_io::npy::write_npy_c(&dir.join(rows.0), &rows.1, &out.rows)?;
    }
    for ((file, shape), data) in [p_ij, p_ab, y, rotated].into_iter().zip([
        &out.p_ij[..],
        &out.p_ab[..],
        &out.y[..],
        &out.rotated[..],
    ]) {
        write_file::<Mp2HessianAmplitudesStep>(shared, file, &shape, data)?;
    }
    Ok(())
}

/// A gemm's dimension.
///
/// # Errors
/// `Unsupported` past an `i32`.
fn dim(n: usize) -> Result<i32> {
    i32::try_from(n).map_err(|_| {
        Error::unsupported(format!(
            "mp2_hessian_amplitudes: {n} is past a gemm's dimension"
        ))
    })
}

/// A pinned host end, home while no copy holds it.
type Home<'a> = Option<PinnedScratch<'a, f64>>;

/// A coordinate's fit on gpu0 (`docs/mp2_hessian.md`, "The Hessian"):
/// `store`, Γ^(x) on the host, left as `L⁻ᵀ Γ^(x)`, and in `omega`,
/// `n_aux × n_aux`, the weight
///
/// ```text
/// Ω^(x) = ½ (X + Xᵀ),  X = L⁻ᵀ (P Bᵀ − 2 Γ B̃^xᵀ) L⁻¹,  P = 2 m^x Γ − 2 R
/// ```
///
/// the fit of the store `[Γ^(x), R, Γ]` against `[−4 B, 2 B, −2 B̃^x]`
/// with its six blocks of solves folded to two of `n_aux` columns on the
/// product and one on Γ^(x), since B and Γ are every coordinate's. P
/// comes in `h_p`, the host end of `p`, which then holds Γ^(x) for its
/// solve; B and Γ go up once a batch (`constants`), into the first two
/// thirds of the batch's first-order `B_ia` room, B̃^x into the last.
///
/// **Its stages**, under the caller's `fit`: `upload`, `product`, `trsm`
/// (the weight's two solves, then Γ^(x) up and its solve), `download` and
/// `weight`, each ended over gpu0's stream.
///
/// # Errors
/// A copy's, a gemm's or a trsm's failure.
#[allow(
    clippy::too_many_arguments,
    reason = "the fit's device rooms and host ends spelled out"
)]
fn fit_coordinate<'a>(
    gpu: &GpuResources,
    (dq, dav): (i32, i32),
    (l, p, slab, y): (
        &DeviceScratch<'a, f64>,
        &mut DeviceScratch<'a, f64>,
        &mut DeviceScratch<'a, f64>,
        &mut DeviceScratch<'a, f64>,
    ),
    (h_p, h_slab, h_y): (&mut Home<'a>, &mut Home<'a>, &mut Home<'a>),
    constants: Option<(&[f64], &[f64])>,
    b_tilde: &[f64],
    store: &mut [f64],
    omega: &mut [f64],
) -> Status {
    let qav = store.len();
    let q = omega.len().isqrt();
    let stage = scope!(trace, "upload");
    let up = |host: &[f64], at: usize, slab: &mut DeviceScratch<'a, f64>, h_slab: &mut Home<'a>| {
        let mut h: PinnedScratch<'a, f64> = h_slab.take().expect("the slab's host end is home");
        h[..qav].copy_from_slice(host);
        let pending = gpu.stream().upload(&mut part_mut(slab, at, qav), h)?;
        *h_slab = Some(turn_read!(pending)?);
        Status::Ok(())
    };
    if let Some((b, gamma)) = constants {
        up(b, 0, slab, h_slab)?;
        up(gamma, qav, slab, h_slab)?;
    }
    up(b_tilde, 2 * qav, slab, h_slab)?;
    let h = h_p.take().expect("P's host end is home");
    *h_p = Some(turn_read!(gpu.stream().upload(&mut *p, h)?)?);
    stage.end([gpu.stream()])?;
    // Y = P Bᵀ − 2 Γ B̃^xᵀ.
    let stage = scope!(trace, "product");
    gpu.gemm(
        OP_N,
        OP_T,
        dq,
        dq,
        dav,
        1.0,
        &*p,
        dq,
        &part(&*slab, 0, qav),
        dq,
        0.0,
        &mut *y,
        dq,
    )?;
    gpu.gemm(
        OP_N,
        OP_T,
        dq,
        dq,
        dav,
        -2.0,
        &part(&*slab, qav, qav),
        dq,
        &part(&*slab, 2 * qav, qav),
        dq,
        1.0,
        &mut *y,
        dq,
    )?;
    stage.end([gpu.stream()])?;
    // X = L⁻ᵀ Y L⁻¹, then L⁻ᵀ Γ^(x) in P's room.
    let stage = scope!(trace, "trsm");
    fb_recipes::trsm(
        gpu, LEFT, LOWER, OP_T, NON_UNIT, dq, dq, 1.0, l, dq, &mut *y, dq,
    )?;
    fb_recipes::trsm(
        gpu, RIGHT, LOWER, OP_N, NON_UNIT, dq, dq, 1.0, l, dq, &mut *y, dq,
    )?;
    let mut h = h_p.take().expect("P's host end is home");
    h[..qav].copy_from_slice(store);
    *h_p = Some(turn_read!(gpu.stream().upload(&mut *p, h)?)?);
    fb_recipes::trsm(
        gpu, LEFT, LOWER, OP_T, NON_UNIT, dq, dav, 1.0, l, dq, &mut *p, dq,
    )?;
    stage.end([gpu.stream()])?;
    let stage = scope!(trace, "download");
    let h = turn_read!(
        gpu.stream()
            .download(h_p.take().expect("P's host end is home"), &*p)?
    )?;
    store.copy_from_slice(&h[..qav]);
    *h_p = Some(h);
    let x = turn_read!(
        gpu.stream()
            .download(h_y.take().expect("Y's host end is home"), &*y)?
    )?;
    stage.end([gpu.stream()])?;
    let stage = scope!(trace, "weight");
    for (col, out) in omega.chunks_mut(q).enumerate() {
        for (row, w) in out.iter_mut().enumerate() {
            *w = 0.5 * (x[row + q * col] + x[col + q * row]);
        }
    }
    *h_y = Some(x);
    drop(stage);
    Ok(())
}

/// `Cᵀ Λ` on the host: `out`, `n × l` column-major, from the `n` columns
/// of `c` and the `l` of `lambda`, each `n` long.
fn carry_back(n: usize, c: &[f64], lambda: &[f64], out: &mut [f64]) {
    for (l, column) in lambda.chunks_exact(n).enumerate() {
        for (orbital, y) in c.chunks_exact(n).zip(&mut out[n * l..n * (l + 1)]) {
            *y = orbital.iter().zip(column).map(|(c, x)| c * x).sum();
        }
    }
}

/// U^x over every orbital pair into `u`, `n × n` column-major, from
/// `hessian_response`'s stacks at coordinate `x` (the module's
/// `docs/mp2_hessian.md`, "The first-order response"): `n_occ` occupied
/// orbitals, `nf` of them frozen.
#[allow(
    clippy::too_many_arguments,
    reason = "the response's arrays spelled out"
)]
fn orbital_response(
    (n, o, nf): (usize, usize, usize),
    x: usize,
    cphf: &[f64],
    s: &[f64],
    frozen_active: &[f64],
    u: &mut [f64],
) {
    let v = n - o;
    let s = &s[n * n * x..][..n * n];
    let at = |p: usize, q: usize| p + n * q;
    for q in 0..n {
        for p in 0..n {
            let both_occupied = p < o && q < o;
            u[at(p, q)] = if p >= o && q < o {
                cphf[(p - o) + v * q + v * o * x]
            } else if p < o && q >= o {
                -cphf[(q - o) + v * p + v * o * x] - s[at(p, q)]
            } else if both_occupied && p < nf && q >= nf {
                frozen_active[p + nf * (q - nf) + nf * (o - nf) * x]
            } else if both_occupied && q < nf && p >= nf {
                -frozen_active[q + nf * (p - nf) + nf * (o - nf) * x] - s[at(q, p)]
            } else {
                -0.5 * s[at(p, q)]
            };
        }
    }
}

/// F̃^x's block over the orbitals `range` into `out`, `m × m` with `m` the
/// range's length, symmetrised: `F̃_pq = F^(x)_pq + G(D^x)_pq + U_qp ε_q +
/// ε_p U_pq`, then `½ (F̃ + F̃ᵀ)`, which the response phase requires.
fn fock_block(
    n: usize,
    (f, g, u): (&[f64], &[f64], &[f64]),
    eps: &[f64],
    range: Range<usize>,
    out: &mut [f64],
) {
    let m = range.len();
    let tilde = |p: usize, q: usize| {
        let at = p + n * q;
        f[at] + g[at] + u[q + n * p] * eps[q] + eps[p] * u[at]
    };
    for (j, q) in range.clone().enumerate() {
        for (i, p) in range.clone().enumerate() {
            out[i + m * j] = 0.5 * (tilde(p, q) + tilde(q, p));
        }
    }
}

/// One GPU's carved tenants of the phase.
struct OnGpu<'a> {
    scratch: DeviceScratch<'a, f64>,
    eps: DeviceScratch<'a, f64>,
    fock: DeviceScratch<'a, f64>,
    staging: Option<PinnedScratch<'a, f64>>,
    landing: Option<PinnedScratch<'a, f64>>,
    h_fock: Option<PinnedScratch<'a, f64>>,
}

/// The response phase of `k` perturbations on every GPU (the struct's
/// step 3): their `B̃` in `b_x`, `k` of `n_aux n_act n_vir`, and F̃'s
/// active then virtual blocks in `fock`, `k` of each; R into `gamma_x` and
/// P^(x)_ij and P^(x)_ab added into `p_ij` and `p_ab`, `k` of each, from
/// the blocks' shares in `shares`, its head the phase's.
///
/// # Errors
/// The phase's or a copy's failure; a GPU with no ring stream.
#[allow(
    clippy::too_many_arguments,
    reason = "the phase's inputs and results spelled out"
)]
fn respond(
    held: &mut Held<'_>,
    streams: &StepStreams,
    ons: &mut [OnGpu<'_>],
    phase: &ResponsePhase,
    (a, v): (usize, usize),
    (b_ia, b_x): (&[f64], &[f64]),
    fock: &[f64],
    (gamma_x, shares): (&mut [f64], &mut [f64]),
    (p_ij, p_ab): (&mut [f64], &mut [f64]),
) -> Status {
    let k = b_x.len() / b_ia.len().max(1);
    let (h_oo, h_vv) = fock.split_at(k * a * a);
    let shares = &mut shares[..shares_len(phase, k)];
    {
        let gpus = held.all_gpus();
        let n_gpus = gpus.len();
        let dealt = phase.deal(n_gpus, gamma_x, shares);
        let work: Vec<_> = gpus
            .into_iter()
            .zip(streams.gpus())
            .zip(ons.iter_mut())
            .zip(dealt)
            .collect();
        fan_out(work, |(((gpu, its), on), mut tasks)| {
            let g = gpu.gpu();
            let ring = (its.streams().first()).ok_or_else(|| {
                Error::config("the mp2_hessian_amplitudes step has a ring stream a GPU")
            })?;
            let mut h = on.h_fock.take().expect("the Fock blocks' host end is home");
            h[..h_oo.len()].copy_from_slice(h_oo);
            h[h_oo.len()..h_oo.len() + h_vv.len()].copy_from_slice(h_vv);
            let len = h_oo.len() + h_vv.len();
            let up = gpu
                .stream()
                .upload(&mut part_mut(&mut on.fock, 0, len), h)?;
            on.h_fock = Some(turn_read!(up)?);
            let (staging, landing) = phase.run_share(
                (g, n_gpus),
                gpu,
                ring,
                on.staging.take().expect("the staging is home"),
                on.landing.take().expect("the landing is home"),
                b_ia,
                b_x,
                &part(&on.eps, 0, a),
                &part(&on.eps, a, v),
                &part(&on.fock, 0, h_oo.len()),
                &part(&on.fock, h_oo.len(), h_vv.len()),
                &mut on.scratch,
                &mut tasks,
            )?;
            on.staging = Some(staging);
            on.landing = Some(landing);
            Ok(())
        })?;
    }
    phase.add(shares, p_ij, p_ab);
    Ok(())
}

/// The first-order Y of Γ^(x) `gx`, `n_aux n_act n_vir`, into `y`,
/// `n_mo (n_act + n_vir)`: `Cᵀ Λ°` of `gx` against `C_vir`, then `Cᵀ Λᵛ`
/// of it exchanged (into `exchanged`) against `C_act`, each an
/// [`EriManager::lambda`] through `lambda`.
///
/// # Errors
/// The manager's failure.
#[allow(
    clippy::too_many_arguments,
    reason = "the two back-transforms' inputs spelled out"
)]
fn first_order_y(
    manager: &EriManager,
    shared: &Shared,
    held: &mut Held<'_>,
    (c, c_act, c_vir): (&[f64], Part<'_, f64>, Part<'_, f64>),
    (q, a, v): (usize, usize, usize),
    gx: &[f64],
    (exchanged, lambda): (&mut [f64], &mut [f64]),
    y: &mut [f64],
) -> Status {
    let (dims, n) = (&shared.dims, shared.dims.n_ao);
    for i in 0..a {
        for b in 0..v {
            exchanged[q * (i + a * b)..][..q].copy_from_slice(&gx[q * (b + v * i)..][..q]);
        }
    }
    manager.lambda(
        &dims.eri,
        &shared.basis,
        held,
        (gx, a),
        (c_vir, v),
        &mut lambda[..n * a],
    )?;
    carry_back(n, &c[..n * n], &lambda[..n * a], &mut y[..n * a]);
    manager.lambda(
        &dims.eri,
        &shared.basis,
        held,
        (exchanged, v),
        (c_act, a),
        &mut lambda[..n * v],
    )?;
    carry_back(n, &c[..n * n], &lambda[..n * v], &mut y[n * a..]);
    Ok(())
}

impl Step<MainBus> for Mp2HessianAmplitudesStep {
    const NAME: &'static str = "mp2_hessian_amplitudes";
    /// The ring stream a GPU's share of the response phase moves blocks up
    /// and results down on.
    const STREAMS: usize = 1;
    type Output = Mp2HessianAmplitudesOutput;
    type Reads = (
        EriStep,
        MetricStep,
        ScfStep,
        HessianShellStep,
        HessianResponseStep,
        Mp2PairsStep,
        Mp2DensityStep,
    );

    fn slot(bus: &MainBus) -> &Slot<Mp2HessianAmplitudesOutput> {
        &bus.mp2_hessian_amplitudes
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The batch and the phases cut from `[mp2] mem_per_gpu`, the field's
    /// within the grant a whole batch's leaves. On the heap the part and
    /// the four stacks, `(3 n_atom)² + (3 n_atom + 3) (n_act² + n_vir² +
    /// n_mo (n_act + 2 n_vir))` doubles, and a batch's slabs (`B̃^x` and
    /// R^x, `3 s n_aux n_act n_vir` each, Γ^(x), the two rotations and
    /// two exchanged copies, `n_aux n_act n_vir` each). On every GPU pass
    /// two's scratch, the phase's and a
    /// batch's Fock blocks; on gpu0 the transform's records, M¹, L, `c_Γ`,
    /// Z, U^x, `C U^x`, a batch's first-order `B_ia`, `3 s n_aux n_act
    /// n_vir`, and the fit's product, `n_aux²`, with their host ends
    /// (`Tenants`). The manager's lock and
    /// every GPU's; the manager's calls' batches are tenants of the ERI
    /// buffer, which the `eri` step makes at their least (`least`).
    ///
    /// # Errors
    /// `InvalidConfig` with no `[mp2]` or no `[eri]`, under a calculation
    /// other than `"mp2_hessian"` (`hessian_response` keeps no whole
    /// stacks); for a set `[mp2] mem_per_gpu` under a batch of one atom. `Unsupported`:
    /// a basis past the derivative kernels
    /// ([`EriManager::derivatives_reach`]); a set `[eri] mem_per_gpu` under
    /// the least batch of a call ([`EriManager::transform_derivative_fits`],
    /// [`EriManager::transform_fits`], [`EriManager::lambda_fits`],
    /// [`EriManager::three_center_fits`]); the
    /// step's slabs beside B_ia and Γ past the host cap, naming their bytes
    /// and the cap's.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Mp2HessianAmplitudesOutput> {
        let config = &shared.config;
        let dims = &shared.dims;
        let (_, a, v) = orbitals(config, dims)
            .ok_or_else(|| Error::config(format!("the {} step runs with [mp2]", Self::NAME)))?;
        if !mp2_hessian::planned(config) {
            return Err(Error::config(format!(
                "the {} step runs under calculation = \"mp2_hessian\", whose hessian_response \
                 keeps its whole stacks for it",
                Self::NAME
            )));
        }
        let aux = aux_basis::<Self>(shared)?;
        let eri = table::<EriStep, _>(config.eri.as_ref())?;
        let (n, q, x) = (dims.n_ao, dims.eri.n_aux, 3 * dims.n_atom);
        EriManager::derivatives_reach(&dims.eri)?;
        EriManager::transform_derivative_fits(&dims.eri, aux, (a, v), eri.mem_per_gpu)?;
        EriManager::transform_fits(&dims.eri, (a, v), eri.mem_per_gpu)?;
        for blocks in [(v, a), (a, v)] {
            EriManager::lambda_fits(&dims.eri, blocks, eri.mem_per_gpu)?;
        }
        EriManager::three_center_fits(&dims.eri, aux, (v, a), 1, budget.gpus(), eri.mem_per_gpu)?;
        let sizing = sizing(shared, (a, v))?;
        let s = sizing.atoms;
        // B_ia and Γ, then the batch's two slabs, the store, the two
        // rotations and the two exchanged copies.
        let qav = q * a * v;
        let slabs = 2 + 6 * s + 5;
        let bytes = qav
            .checked_mul(slabs)
            .and_then(|len| len.checked_mul(size_of::<f64>()));
        if !bytes.is_some_and(|b| b as u64 <= shared.host_cap) {
            return Err(Error::unsupported(format!(
                "[mp2]: the {} step's slabs, {slabs} of {q} aux functions × {a} occupied × {v} \
                 virtual orbitals with B_ia and Γ, take {} bytes of the host heap, past the host \
                 cap's {}; there is no disk-backed slab",
                Self::NAME,
                bytes.map_or_else(|| "more than a usize of".to_owned(), |b| b.to_string()),
                shared.host_cap
            )));
        }
        for gpu in 0..budget.gpus() {
            let t = tenants(dims, (a, v), &sizing, gpu);
            budget.scratch(gpu, Kind::Device, t.device.bytes());
            budget.scratch(gpu, Kind::Pinned, t.pinned.bytes());
        }
        lock_eri_and_every_gpu(budget);
        let (_, _, _, shares) = sizing.most();
        Ok(Mp2HessianAmplitudesOutput {
            rows: budget.heap(x * x),
            p_ij: budget.heap(a * a * (x + DIPOLE)),
            p_ab: budget.heap(v * v * (x + DIPOLE)),
            y: budget.heap(n * (a + v) * (x + DIPOLE)),
            rotated: budget.heap(n * v * (x + DIPOLE)),
            b_tilde: budget.heap(3 * s * qav),
            gamma_x: budget.heap(3 * s * qav),
            shares: budget.heap(shares),
            fock: budget.heap(3 * s * (a * a + v * v)),
            store: budget.heap(qav),
            partner: budget.heap(2 * qav),
            gamma_t: budget.heap(qav),
            gamma_x_t: budget.heap(qav),
            lambda: budget.heap(n * v.max(a)),
            omega: budget.heap(q * q),
            zeros: budget.heap(q),
            term: budget.heap(3 * s * x),
            sizing,
        })
    }

    /// The loop of the struct's doc, a batch of atoms at a time, each
    /// manager call's tenants carved by its first call and reused
    /// ([`ResidentScratch`]); before it, M¹ gathered on the host pool and
    /// uploaded, the metric factored on gpu0 and `c_Γ = L⁻ᵀ Γ`. Or,
    /// loading, the step's files in its place.
    ///
    /// # Errors
    /// The manager's, the phase's, a gemm's, a trsm's or a copy's failure;
    /// the wrapper names the step. A file's `Io`.
    #[allow(clippy::too_many_lines, reason = "the loop, in its order")]
    fn run(
        out: &mut Mp2HessianAmplitudesOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let dims = &shared.dims;
        let Some((nf, a, v)) = orbitals(&shared.config, dims) else {
            return Err(Error::config(format!(
                "the {} step runs with [mp2]",
                Self::NAME
            )));
        };
        if shared.loads(Self::NAME) {
            let read = files(&shared.config, dims);
            let into = [
                &mut out.rows[..],
                &mut out.p_ij[..],
                &mut out.p_ab[..],
                &mut out.y[..],
                &mut out.rotated[..],
            ];
            for ((file, shape), data) in read.iter().zip(into) {
                if *file == ROWS_FILE {
                    let path = shared.config.input.as_ref().map(|dir| dir.join(file));
                    let path = path.ok_or_else(|| {
                        Error::config(format!("[{}] load = true with no input", Self::NAME))
                    })?;
                    fb_io::npy::read_npy_c_into(&path, shape, data)?;
                } else {
                    read_file::<Self>(shared, file, shape, data)?;
                }
            }
            return write(out, shared);
        }
        let aux = aux_basis::<Self>(shared)?;
        let (n, o, q, n_atom) = (dims.n_ao, dims.n_beta, dims.eri.n_aux, dims.n_atom);
        let (qav, x_all) = (q * a * v, 3 * n_atom);
        let scf = view.read(ScfStep);
        let response = view.read(HessianResponseStep);
        let shell = view.read(HessianShellStep);
        let metric = view.read(MetricStep);
        let pairs = view.read(Mp2PairsStep);
        let density = view.read(Mp2DensityStep);
        let manager = view.read(EriStep);
        let manager = manager.fitted()?;
        let (c, eps) = (scf.c(), scf.epsilon());
        let c_device = scf.c_device();
        let c_act = part(c_device, n * nf, n * a);
        let c_vir = part(c_device, n * o, n * v);
        let (b_ia, gamma) = (pairs.b(), density.gamma());
        let [s_stack, f_stack, g_stack] = response.stacks();
        let sizing = out.sizing;
        let s = sizing.atoms;
        let (dn, dq, dav) = (dim(n)?, dim(q)?, dim(a * v)?);

        // The tenants, carved once.
        let gpus_n = held.all_gpus().len();
        let mut layouts: Vec<Tenants> = (0..gpus_n)
            .map(|g| tenants(dims, (a, v), &sizing, g))
            .collect();
        let pass_past = layouts[GPU0].pass;
        let g0 = layouts[GPU0].gpu0.take().expect("gpu0's tenants");
        let (h_eps, mut ons): (Vec<_>, Vec<OnGpu<'_>>) = layouts
            .into_iter()
            .enumerate()
            .map(|(g, t)| {
                let on = OnGpu {
                    scratch: scratch.device(g, t.scratch),
                    eps: scratch.device(g, t.eps),
                    fock: scratch.device(g, t.fock),
                    staging: Some(scratch.pinned(g, t.staging)),
                    landing: Some(scratch.pinned(g, t.landing)),
                    h_fock: Some(scratch.pinned(g, t.h_fock)),
                };
                (scratch.pinned(g, t.h_eps), on)
            })
            .unzip();
        let mut m1 = scratch.device(GPU0, g0.m1);
        let mut l = scratch.device(GPU0, g0.l);
        let mut tile = scratch.device(GPU0, g0.tile);
        let mut flag = scratch.device(GPU0, g0.flag);
        let mut c_gamma = scratch.device(GPU0, g0.c_gamma);
        let mut z = scratch.device(GPU0, g0.z);
        let mut u = scratch.device(GPU0, g0.u);
        let mut factors = scratch.device(GPU0, g0.factors);
        let mut slab = scratch.device(GPU0, g0.slab);
        let mut product = scratch.device(GPU0, g0.product);
        let mut h_z = Some(scratch.pinned(GPU0, g0.h_z));
        let mut h_u = Some(scratch.pinned(GPU0, g0.h_u));
        let mut h_slab = Some(scratch.pinned(GPU0, g0.h_slab));
        let mut h_y = Some(scratch.pinned(GPU0, g0.h_y));
        let mut h_m1 = scratch.pinned(GPU0, g0.h_m1);
        let mut pass_scratch = ResidentScratch::new(scratch, (0, 0));
        let mut transform_scratch = ResidentScratch::new(scratch, pass_past);

        // The constants: the active energies on every GPU, M¹ on gpu0, L
        // and c_Γ = L⁻ᵀ Γ; Γ with its indices exchanged on the host.
        let stage = scope!("constants");
        {
            let mut gpus = held.all_gpus();
            for ((gpu, on), mut h) in gpus.iter_mut().zip(ons.iter_mut()).zip(h_eps) {
                h.copy_from_slice(&eps[nf..n]);
                // Nothing rewrites the host end: the `Pending` is dropped,
                // its bytes carved to the step's end.
                drop(gpu.stream().upload(&mut on.eps, h)?);
            }
        }
        shared
            .host_pool()
            .install(|| metric_first_gather(aux, shell.metric_first(), &mut h_m1));
        let mut staged = h_z.take().expect("Z's host end is home");
        staged.copy_from_slice(gamma);
        {
            let gpu = held.gpu(GPU0);
            drop(gpu.stream().upload(&mut m1, h_m1)?);
            let up = gpu.stream().upload(&mut c_gamma, staged)?;
            gpu.stream().copy_device(&mut l, &metric.gpus()[GPU0])?;
            // The manager factored this metric at its build and refused one
            // not positive definite: the flag is not read again.
            fb_recipes::cholesky(gpu, q, &mut l, &mut tile, &mut flag)?;
            fb_recipes::trsm(
                gpu,
                LEFT,
                LOWER,
                OP_T,
                NON_UNIT,
                dq,
                dav,
                1.0,
                &l,
                dq,
                &mut c_gamma,
                dq,
            )?;
            h_z = Some(turn_read!(up)?);
        }
        for i in 0..a {
            for b in 0..v {
                out.gamma_t[q * (i + a * b)..][..q].copy_from_slice(&gamma[q * (b + v * i)..][..q]);
            }
        }
        out.zeros.fill(0.0);
        // Each aux atom's functions.
        let aux_rows: Vec<Range<usize>> = (0..n_atom as u32)
            .map(|atom| {
                let first = aux.atom_shell_offset(atom);
                let end = first + aux.atom_shell_count(atom);
                let at = |shell: u32| {
                    if shell < aux.nshells() {
                        aux.ao_offset_sphe(shell) as usize
                    } else {
                        q
                    }
                };
                at(first)..at(end)
            })
            .collect();
        drop(stage);

        let batches = n_atom.div_ceil(s);
        for batch in 0..batches {
            let atoms = batch * s..((batch + 1) * s).min(n_atom);
            let (x0, k) = (3 * atoms.start, 3 * atoms.len());
            let phase = sizing.phases[usize::from(atoms.len() < s)];

            // 1. B^[x] of the batch's coordinates, carried to the host.
            let stage = scope!("first-order B_ia");
            let blocks = &mut out.b_tilde[..];
            manager.transform_derivative(
                &dims.eri,
                (&shared.basis, aux),
                held,
                &mut transform_scratch,
                atoms.clone(),
                (c_act, a),
                (c_vir, v),
                part(&m1, 0, 3 * q * q),
                (&mut slab, s),
                |gpu, run, of| {
                    let len = 3 * run.len() * qav;
                    let at = 3 * (run.start - atoms.start) * qav;
                    let h = h_slab.take().expect("the slab's host end is home");
                    let h = turn_read!(gpu.stream().download(h, &of)?)?;
                    blocks[at..at + len].copy_from_slice(&h[..len]);
                    h_slab = Some(h);
                    Ok(())
                },
            )?;
            // 2. The rotations, the rotated stack and F̃^x's blocks.
            for c_at in 0..k {
                let x = x0 + c_at;
                let mut staged = h_u.take().expect("U's host end is home");
                orbital_response(
                    (n, o, nf),
                    x,
                    response.u(),
                    s_stack,
                    response.frozen_active(),
                    &mut staged,
                );
                let (f_x, g_x) = (
                    &f_stack[n * n * x..][..n * n],
                    &g_stack[n * n * x..][..n * n],
                );
                let (oo, vv) = out.fock.split_at_mut(k * a * a);
                fock_block(
                    n,
                    (f_x, g_x, &staged),
                    eps,
                    nf..o,
                    &mut oo[a * a * c_at..][..a * a],
                );
                fock_block(
                    n,
                    (f_x, g_x, &staged),
                    eps,
                    o..n,
                    &mut vv[v * v * c_at..][..v * v],
                );
                {
                    let gpu = held.gpu(GPU0);
                    let up = gpu.stream().upload(&mut u, staged)?;
                    // C U^x over the active and the virtual columns.
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        dn,
                        dim(a + v)?,
                        dn,
                        1.0,
                        c_device,
                        dn,
                        &part(&u, n * nf, n * (a + v)),
                        dn,
                        0.0,
                        &mut part_mut(&mut factors, 0, n * (a + v)),
                        dn,
                    )?;
                    h_u = Some(turn_read!(up)?);
                }
                let factor_o = part(&factors, 0, n * a);
                let factor_v = part(&factors, n * a, n * v);
                let (one, rest) = out.partner.split_at_mut(qav);
                manager.transform(
                    &dims.eri,
                    &shared.basis,
                    held,
                    (factor_o, a),
                    (c_vir, v),
                    one,
                )?;
                manager.transform(
                    &dims.eri,
                    &shared.basis,
                    held,
                    (c_act, a),
                    (factor_v, v),
                    &mut rest[..qav],
                )?;
                let bt = &mut out.b_tilde[qav * c_at..][..qav];
                for ((b, r1), r2) in bt.iter_mut().zip(&*one).zip(&rest[..qav]) {
                    *b += r1 + r2;
                }
                manager.lambda(
                    &dims.eri,
                    &shared.basis,
                    held,
                    (&out.gamma_t[..], v),
                    (factor_o, a),
                    &mut out.lambda[..n * v],
                )?;
                carry_back(
                    n,
                    &c[..n * n],
                    &out.lambda[..n * v],
                    &mut out.rotated[n * v * x..][..n * v],
                );
            }
            drop(stage);

            // 3. The response phase on every GPU.
            let stage = scope!("response phase");
            respond(
                held,
                streams,
                &mut ons,
                &phase,
                (a, v),
                (b_ia, &out.b_tilde[..k * qav]),
                &out.fock[..k * (a * a + v * v)],
                (&mut out.gamma_x[..k * qav], &mut out.shares[..]),
                (
                    &mut out.p_ij[a * a * x0..][..a * a * k],
                    &mut out.p_ab[v * v * x0..][..v * v * k],
                ),
            )?;
            drop(stage);

            // 4. Each coordinate's Γ^(x), its Y, its fit and its row.
            for c_at in 0..k {
                let x = x0 + c_at;
                let (atom, axis) = (x / 3, x % 3);
                let rows = aux_rows[atom].clone();
                let stage = scope!("metric response");
                {
                    let gpu = held.gpu(GPU0);
                    gpu.stream().zero(&mut z)?;
                    if !rows.is_empty() {
                        let (p0, na) = (rows.start, dim(rows.len())?);
                        let m1_rows = part(&m1, axis * q * q + p0, q * q - p0);
                        // Z's rows on A += M¹_k[A, :] c_Γ, then Z += M¹_k[A, :]ᵀ c_Γ[A, :].
                        gpu.gemm(
                            OP_N,
                            OP_N,
                            na,
                            dav,
                            dq,
                            1.0,
                            &m1_rows,
                            dq,
                            &c_gamma,
                            dq,
                            1.0,
                            &mut part_mut(&mut z, p0, qav - p0),
                            dq,
                        )?;
                        gpu.gemm(
                            OP_T,
                            OP_N,
                            dq,
                            dav,
                            na,
                            1.0,
                            &m1_rows,
                            dq,
                            &part(&c_gamma, p0, qav - p0),
                            dq,
                            1.0,
                            &mut z,
                            dq,
                        )?;
                    }
                    fb_recipes::trsm(
                        gpu, LEFT, LOWER, OP_N, NON_UNIT, dq, dav, 1.0, &l, dq, &mut z, dq,
                    )?;
                    let h = h_z.take().expect("Z's host end is home");
                    let mut h = turn_read!(gpu.stream().download(h, &z)?)?;
                    // Γ^(x) = R − ½ m^x Γ, and in Z's host end the fit's
                    // left factor P = 2 m^x Γ − 2 R.
                    let r = &out.gamma_x[qav * c_at..][..qav];
                    for ((g, r), z) in out.store.iter_mut().zip(r).zip(h.iter_mut()) {
                        *g = r - 0.5 * *z;
                        *z = 2.0 * (*z - r);
                    }
                    h_z = Some(h);
                }
                drop(stage);
                // The first-order Y: Γ^(x) as it lies and exchanged.
                let stage = scope!("first-order Y");
                first_order_y(
                    manager,
                    shared,
                    held,
                    (c, c_act, c_vir),
                    (q, a, v),
                    &out.store[..qav],
                    (&mut out.gamma_x_t[..], &mut out.lambda[..]),
                    &mut out.y[n * (a + v) * x..][..n * (a + v)],
                )?;
                drop(stage);
                // The fit, L⁻ᵀ Γ^(x) and Ω^(x); pass two over L⁻ᵀ Γ^(x).
                let stage = scope!("fit");
                {
                    let gpu = held.gpu(GPU0);
                    fit_coordinate(
                        gpu,
                        (dq, dav),
                        (&l, &mut z, &mut slab, &mut product),
                        (&mut h_z, &mut h_slab, &mut h_y),
                        (c_at == 0).then_some((b_ia, gamma)),
                        &out.b_tilde[qav * c_at..][..qav],
                        &mut out.store[..],
                        &mut out.omega[..],
                    )?;
                }
                drop(stage);
                // L⁻ᵀ Γ^(x) kept in the coordinate's slab of R^x, which
                // the phase left and Γ^(x) has read, for the batch's pass
                // two; the metric's term into the row meanwhile.
                out.gamma_x[qav * c_at..][..qav].copy_from_slice(&out.store[..qav]);
                let stage = scope!("metric");
                let weight = shared
                    .host_pool()
                    .install(|| metric_gradient(aux, &out.omega));
                out.rows[x_all * x..][..x_all].copy_from_slice(&weight);
                drop(stage);
            }
            // 5. Pass two once over the batch's k fitted Γ^(x), the
            // derivative integrals shared by its densities.
            let pairs: [CoulombPair<'_>; 1] = [(&out.zeros[..], part(scf.d_device(), 0, n * n))];
            let terms = &mut out.term[..k * x_all];
            manager.three_center(
                &dims.eri,
                (&shared.basis, aux),
                held,
                &mut pass_scratch,
                &pairs,
                (&out.gamma_x[..k * qav], c_vir, c_act, 2.0),
                terms,
                None,
            )?;
            for (row, t) in out.rows[x_all * x0..][..k * x_all].iter_mut().zip(&*terms) {
                *row += t;
            }
        }

        // The field's three components (`docs/mp2_hessian.md`, "The
        // polarizability"): at `hessian_response`'s U^F, `F^[F] = μ_c` and
        // G(D^F), the rotated stack K^F, `B̃^F = U^Fᵀ B + B U^F` and F̃^F's
        // blocks; then one response phase over the three, and each one's Y
        // at Γ^(F) = R^F, `T^[F]` and `M^F` being zero.
        let stage = scope!("the field's first-order amplitudes");
        let [u_field, mu_field, g_field] = response.field();
        for component in 0..DIPOLE {
            let at = n * n * component;
            let mut staged = h_u.take().expect("U's host end is home");
            staged.copy_from_slice(&u_field[at..][..n * n]);
            let (oo, vv) = out.fock.split_at_mut(DIPOLE * a * a);
            for (range, block) in [
                (nf..o, &mut oo[a * a * component..][..a * a]),
                (o..n, &mut vv[v * v * component..][..v * v]),
            ] {
                fock_block(
                    n,
                    (&mu_field[at..][..n * n], &g_field[at..][..n * n], &staged),
                    eps,
                    range,
                    block,
                );
            }
            {
                let gpu = held.gpu(GPU0);
                let up = gpu.stream().upload(&mut u, staged)?;
                // C U^F over the active and the virtual columns.
                gpu.gemm(
                    OP_N,
                    OP_N,
                    dn,
                    dim(a + v)?,
                    dn,
                    1.0,
                    c_device,
                    dn,
                    &part(&u, n * nf, n * (a + v)),
                    dn,
                    0.0,
                    &mut part_mut(&mut factors, 0, n * (a + v)),
                    dn,
                )?;
                h_u = Some(turn_read!(up)?);
            }
            let factor_o = part(&factors, 0, n * a);
            let factor_v = part(&factors, n * a, n * v);
            let bt = &mut out.b_tilde[qav * component..][..qav];
            manager.transform(
                &dims.eri,
                &shared.basis,
                held,
                (factor_o, a),
                (c_vir, v),
                bt,
            )?;
            let rest = &mut out.partner[..qav];
            manager.transform(
                &dims.eri,
                &shared.basis,
                held,
                (c_act, a),
                (factor_v, v),
                rest,
            )?;
            for (b, r) in bt.iter_mut().zip(&*rest) {
                *b += r;
            }
            manager.lambda(
                &dims.eri,
                &shared.basis,
                held,
                (&out.gamma_t[..], v),
                (factor_o, a),
                &mut out.lambda[..n * v],
            )?;
            carry_back(
                n,
                &c[..n * n],
                &out.lambda[..n * v],
                &mut out.rotated[n * v * (x_all + component)..][..n * v],
            );
        }
        respond(
            held,
            streams,
            &mut ons,
            &sizing.phases[2],
            (a, v),
            (b_ia, &out.b_tilde[..DIPOLE * qav]),
            &out.fock[..DIPOLE * (a * a + v * v)],
            (&mut out.gamma_x[..DIPOLE * qav], &mut out.shares[..]),
            (
                &mut out.p_ij[a * a * x_all..],
                &mut out.p_ab[v * v * x_all..],
            ),
        )?;
        for component in 0..DIPOLE {
            first_order_y(
                manager,
                shared,
                held,
                (c, c_act, c_vir),
                (q, a, v),
                &out.gamma_x[qav * component..][..qav],
                (&mut out.gamma_x_t[..], &mut out.lambda[..]),
                &mut out.y[n * (a + v) * (x_all + component)..][..n * (a + v)],
            )?;
        }
        drop(stage);
        write(out, shared)
    }
}

/// The part's and the four stacks' files (the module doc's "Its files").
impl Files for Mp2HessianAmplitudesStep {
    fn files(config: &Config, dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        Vec::from(files(config, dims))
    }
}

/// The batch, the phase's regime and the part's largest element.
impl Report for Mp2HessianAmplitudesStep {
    const STEP: Self = Mp2HessianAmplitudesStep;

    fn lines(out: &Mp2HessianAmplitudesOutput, shared: &Shared) -> Vec<String> {
        let largest = out.rows.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let phase = out.sizing.phases[0];
        Vec::from([format!(
            "mp2_hessian_amplitudes: batches of {} of {} atoms, the phase {} in blocks of {}, \
             {} perturbations a pass; max |amplitudes' part| = {largest:.6e} hartree/bohr²",
            out.sizing.atoms,
            shared.dims.n_atom,
            if phase.resident() {
                "resident"
            } else {
                "streamed"
            },
            phase.width(),
            phase.pass()
        )])
    }
}

/// The `(device, pinned)` bytes the ERI buffer and its staging hold for
/// `mp2_hessian_response`'s two calls when the plan has it
/// ([`mp2_hessian::planned`]): the store of Γ alone against the derivative
/// integrals ([`EriManager::lambda_derivative_least`], `n_vir × n_act`, one
/// pair of zeros), its fit, a column of the store and of its partner, and
/// the derivative J/K at P's two factors of `n_mo`
/// columns each, a run of one atom at one column of each, the least block
/// its walk takes them in ([`EriManager::jk_derivative_least`]).
fn response_least(shared: &Shared, least: (usize, usize)) -> (usize, usize) {
    let d = &shared.dims;
    let (Some((_, a, v)), Some(aux)) = (orbitals(&shared.config, d), shared.aux.as_ref()) else {
        return least;
    };
    if !mp2_hessian::planned(&shared.config) || EriManager::derivatives_reach(&d.eri).is_err() {
        return least;
    }
    let fit = 2 * d.eri.n_aux * size_of::<f64>();
    [
        EriManager::lambda_derivative_least(&d.eri, aux, (a, v), 1),
        (fit, fit),
        EriManager::jk_derivative_least(&d.eri, aux, 2, 1),
    ]
    .into_iter()
    .fold(least, |l, call| (l.0.max(call.0), l.1.max(call.1)))
}

/// The response part's terms' names, in [`Mp2HessianResponseOutput::terms`]'
/// order.
const RESPONSE_TERMS: [&str; 8] = [
    "first_order_y",
    "first_order_fock",
    "energies_and_w",
    "skeleton_fock",
    "derivative_jk_p",
    "store_of_gamma",
    "rotated_gamma",
    "response_densities",
];

/// The step's file, the terms `8 × 3 n_atom × 3 n_atom` in C order.
const RESPONSE_FILE: &str = "mp2_response_hessian.npy";
/// The field's file, its terms `8 × (3 n_atom + 3) × 3` in C order.
const RESPONSE_FIELD_FILE: &str = "mp2_response_field.npy";

/// The `mp2_hessian_response` step: all-GPU under the manager's lock,
/// reading the manager, the SCF, the overlap, `hessian_shell`'s
/// M¹, `hessian_response`'s U and whole stacks, Γ, the relaxed density, W
/// and `G(P_AO)` of `mp2_response`, and `mp2_hessian_amplitudes`'
/// first-order stacks. It solves no linear system.
///
/// With x and y nuclear coordinates `3 A + k`, U^x over every orbital pair
/// (as `mp2_hessian_amplitudes` forms it), `δ^x X = U^x X + X U^xᵀ`,
/// `δ^xy X = U^x X U^yᵀ + U^y X U^xᵀ`, D = 2·1_occ, P the relaxed
/// density's correction and D̄ = D + P in the MO basis, W the
/// energy-weighted density, E = diag ε, the part is
/// (`docs/mp2_hessian.md`, "The Hessian"):
///
/// ```text
/// first_order_y        4 Y^(x)·[U^y]_{:,act+vir}
/// first_order_fock     P^(x)_ij·F̃^y_ij + P^(x)_ab·F̃^y_ab
/// energies_and_w       δ^xy D̄·E − δ^x W·S^y − δ^y W·S^x − δ^xy W·1
/// skeleton_fock        δ^y D̄·F^[x] + δ^x D̄·F^[y]
/// derivative_jk_p      δ^y D·G^[x](P) + δ^x D·G^[y](P)
/// store_of_gamma       4 U^x·Zns^y + 4 U^y·Zns^x
/// rotated_gamma        4 (K^x·U^y_v + K^y·U^x_v)
/// response_densities   δ^x D̄·G(D^y) + δ^y P·G(D^x) + δ^xy D·G(P)
/// ```
///
/// with S^y, the skeleton `F^[y]` and G(D^y) `hessian_response`'s stacks,
/// `F̃^y = F^[y] + G(D^y) + U^yᵀ E + E U^y`, `G^[x](P)` the fixed-orbital
/// derivative of `J − ½ K` over the fit at P, `Zns^y_rp = Σ_Q,q (L⁻¹
/// T^[y])_Q,rq Λns_Q,pq` the store of Γ alone against the derivative
/// integrals with one orbital index open, `Λns` Γ on the `ia` and `ai`
/// blocks, and Y^(x), K^x and P^(x) `mp2_hessian_amplitudes`'. The part is
/// not symmetric alone; with the amplitudes' part it is.
///
/// The step makes three calls of the manager, then the products:
///
/// 1. `Zns`: [`EriManager::lambda_derivative`] over the store
///    `(L⁻ᵀ Γ, C_vir, C_act, 1)` with one Coulomb pair of zeros, L⁻ᵀ Γ by
///    [`EriManager::fit`] against a partner of zeros; each run's matrices carried to the MO basis on
///    gpu0, `Cᵀ Z (S C)`, the store's index a density's;
/// 2. `G^[x](P)`: one [`EriManager::jk_derivative`] at `P_AO = 2 L Rᵀ`,
///    `L = C` and `R = ½ C P`, every run's `Cᵀ (J − ½ K) C` on gpu0;
/// 3. for each coordinate, U^x up to gpu0 and `U^x D̄`, `U^x W`, `U^x P`
///    and `G(P) U^x` by gemms against the MO-basis densities, made there
///    once (`W_MO = (S C)ᵀ W (S C)`, `G(P)_MO = Cᵀ G(P_AO) C`);
/// 4. on the host, each element the sum of the terms' traces of two
///    `n_mo²` matrices, the factor 2 of `δ^x X·M = 2 (U^x X)·M` and
///    `δ^xy X·M = 2 (U^x X)·(M U^y)` (X and M symmetric) taken in.
///
/// **The field's column** (`docs/mp2_hessian.md`, "The dipole
/// derivative", "The polarizability"): the same eight terms at y a field
/// component F_c, the second perturbation, whose U^F, `F^[F] = μ_c` and
/// G(D^F) are `hessian_response`'s ([`HessianResponseOutput::field`]), K^F
/// `mp2_hessian_amplitudes`', and `S^[F]`, `Zns^F` and `G^[F](P)` zero;
/// x a nuclear coordinate, or a field component F_d with its own Y^(F),
/// P^(F)_ij and P^(F)_ab from `mp2_hessian_amplitudes`. Step 3 runs over
/// the field's three columns after the coordinates', and the terms'
/// `(3 n_atom + 3) × 3` are [`Mp2HessianResponseOutput::field`]'s.
///
/// [`HessianResponseOutput::field`]: crate::HessianResponseOutput::field
#[derive(Clone, Copy)]
pub struct Mp2HessianResponseStep;

/// The response part's terms and their sum on the host, each
/// `3 n_atom × 3 n_atom`, element `(x, y)` at `x 3 n_atom + y`; and the
/// per-coordinate stacks the products read.
pub struct Mp2HessianResponseOutput {
    terms: HeapSlab<f64>,
    total: HeapSlab<f64>,
    /// [`Mp2HessianResponseOutput::field`] by term, `8 × (3 n_atom + 3) ×
    /// 3`, and their sum.
    field_terms: HeapSlab<f64>,
    field: HeapSlab<f64>,
    /// U^x, `U^x D̄`, `U^x W`, `U^x P` and `G(P) U^x`, `n_mo² × (3 n_atom +
    /// 3)` each, the field's three columns last; Zns^x and `G^[x](P)`,
    /// `n_mo² × 3 n_atom` each, a field's being zero.
    stacks: [HeapSlab<f64>; 7],
    /// F̃^x's active and virtual blocks, `(n_act² + n_vir²) × (3 n_atom +
    /// 3)`.
    fock: HeapSlab<f64>,
    /// `L⁻ᵀ Γ`, `n_aux n_act n_vir`, and the fit's partner of zeros and its
    /// weight, unread.
    c_gamma: HeapSlab<f64>,
    zeros: HeapSlab<f64>,
    omega: HeapSlab<f64>,
    /// The run width of the two derivative calls.
    atoms: usize,
}

impl Mp2HessianResponseOutput {
    /// The response part, the terms' sum: not symmetric alone.
    #[must_use]
    pub fn total(&self) -> &[f64] {
        &self.total
    }

    /// Each term by name: `first_order_y`, `first_order_fock`,
    /// `energies_and_w`, `skeleton_fock`, `derivative_jk_p`,
    /// `store_of_gamma`, `rotated_gamma` and `response_densities`.
    pub fn terms(&self) -> impl Iterator<Item = (&'static str, &[f64])> {
        let len = self.total.len().max(1);
        RESPONSE_TERMS.into_iter().zip(self.terms.chunks_exact(len))
    }

    /// The part with a field component F_c the second perturbation,
    /// `H_response(x, F_c)`, `(3 n_atom + 3) × 3` at `3 x + c`: below
    /// `3 n_atom` rows, x a nuclear coordinate, in e (`docs/mp2_hessian.md`,
    /// "The dipole derivative"); the last three, x the field component F_d,
    /// in bohr³ ("The polarizability"). The amplitudes' part with the field
    /// second is zero. The terms' sum as [`Self::terms`] name them, at the
    /// field's U^F, `F^[F] = μ_c`, G(D^F), K^F and its own Y^(F), P^(F)_ij
    /// and P^(F)_ab, and a zero S, Zns and `G^[F](P)`.
    #[must_use]
    pub fn field(&self) -> &[f64] {
        &self.field
    }
}

/// One perturbation's matrices the terms read, `n_mo²` each but the
/// noted: a nuclear coordinate's, or a field component's, whose S^[F],
/// Zns^F and `G^[F](P)` are zero (`None`).
struct Column<'a> {
    u: &'a [f64],
    ud: &'a [f64],
    uw: &'a [f64],
    up: &'a [f64],
    gu: &'a [f64],
    f: &'a [f64],
    gd: &'a [f64],
    s: Option<&'a [f64]>,
    zns: Option<&'a [f64]>,
    gp: Option<&'a [f64]>,
    /// K, `n_mo n_vir`.
    k: &'a [f64],
    /// F̃'s active and virtual blocks, `n_act²` and `n_vir²`.
    ft: (&'a [f64], &'a [f64]),
}

/// The first perturbation's own first-order quantities, a nuclear
/// coordinate's or a field component's: Y^(x), P^(x)_ij and P^(x)_ab.
type Own<'a> = (&'a [f64], &'a [f64], &'a [f64]);

/// The eight terms of the response part at `(x, y)` (the step's doc), at
/// `(n_mo, n_occ, n_frozen)` and the orbital energies: x's matrices and
/// its own first-order Y, P^(x)_ij and P^(x)_ab, and y's. A `None` of
/// either is a zero matrix's trace.
fn element(
    (n, o, nf): (usize, usize, usize),
    eps: &[f64],
    (x, (y_x, pij_x, pab_x)): (&Column<'_>, Own<'_>),
    y: &Column<'_>,
) -> [f64; 8] {
    let opt = |a: &[f64], b: Option<&[f64]>| b.map_or(0.0, |b| dot(a, b));
    let no = n * o;
    [
        4.0 * dot(y_x, &y.u[n * nf..]),
        dot(pij_x, y.ft.0) + dot(pab_x, y.ft.1),
        2.0 * dot_rows(n, eps, x.ud, y.u)
            - 2.0 * opt(x.uw, y.s)
            - 2.0 * opt(y.uw, x.s)
            - 2.0 * dot(x.uw, y.u),
        2.0 * dot(y.ud, x.f) + 2.0 * dot(x.ud, y.f),
        4.0 * opt(&y.u[..no], x.gp.map(|g| &g[..no]))
            + 4.0 * opt(&x.u[..no], y.gp.map(|g| &g[..no])),
        4.0 * opt(x.u, y.zns) + 4.0 * opt(y.u, x.zns),
        4.0 * dot(x.k, &y.u[no..]) + 4.0 * dot(y.k, &x.u[no..]),
        2.0 * dot(x.ud, y.gd) + 2.0 * dot(y.up, x.gd) + 4.0 * dot(&x.u[..no], &y.gu[..no]),
    ]
}

/// The step's scratch on gpu0, one layout for `mem_budget`'s declaration
/// and `run`'s carving: `lambda_derivative`'s records at the start of
/// each kind ([`EriManager::gradient_scratch`]), then the fit's
/// ([`EriManager::fit_scratch`]) and the derivative J/K's
/// ([`EriManager::transform_derivative_scratch`]); then M¹, `R = ½ C P`, `S C`, four
/// MO-basis matrices (D̄, W, P, `G(P)`), U^x, a matrix of work and the
/// four products, a run's `3 s` slabs and their MO images; pinned, the
/// host ends of what goes up and comes down. On every other GPU the fit's
/// alone, at the same place.
struct ResponseTenants {
    device: Layout,
    pinned: Layout,
    /// The `past` of `lambda_derivative`'s records and of the fit's.
    records: (usize, usize),
    fit: (usize, usize),
    m1: Span<f64>,
    r: Span<f64>,
    sc: Span<f64>,
    mats: Span<f64>,
    u: Span<f64>,
    work: Span<f64>,
    products: Span<f64>,
    slab: Span<f64>,
    mo: Span<f64>,
    h_m1: Span<f64>,
    h_mats: Span<f64>,
    h_u: Span<f64>,
    h_products: Span<f64>,
    h_mo: Span<f64>,
}

/// The layout at `dims` and runs of `s` atoms.
fn response_tenants(dims: &Dims, s: usize) -> ResponseTenants {
    let (n, q) = (dims.n_ao, dims.eri.n_aux);
    let n2 = n * n;
    let records = EriManager::gradient_scratch(&dims.eri, dims.n_atom);
    let fit = EriManager::fit_scratch(&dims.eri, records);
    let jk = EriManager::transform_derivative_scratch(&dims.eri, fit);
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _: Span<u8> = device.span(jk.0);
    let _: Span<u8> = pinned.span(jk.1);
    ResponseTenants {
        records,
        fit,
        m1: device.span(3 * q * q),
        r: device.span(n2),
        sc: device.span(n2),
        mats: device.span(4 * n2),
        u: device.span(n2),
        work: device.span(n2),
        products: device.span(4 * n2),
        slab: device.span(3 * s * n2),
        mo: device.span(3 * s * n2),
        h_m1: pinned.span(3 * q * q),
        h_mats: pinned.span(4 * n2),
        h_u: pinned.span(n2),
        h_products: pinned.span(4 * n2),
        h_mo: pinned.span(3 * s * n2),
        device,
        pinned,
    }
}

/// The run width of the two derivative calls at `shared` on `n_gpus`:
/// `hessian_response`'s atom batch, one at the least.
fn response_atoms(shared: &Shared, n_gpus: usize) -> usize {
    crate::steps::hessian_response::atom_batch(shared, n_gpus).max(1)
}

/// The sum of the elementwise products of `a` and `b`.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `Σ_pq a_pq ε_p b_pq`, `a` and `b` `n × n` column-major.
fn dot_rows(n: usize, eps: &[f64], a: &[f64], b: &[f64]) -> f64 {
    a.chunks_exact(n)
        .zip(b.chunks_exact(n))
        .map(|(a, b)| {
            a.iter()
                .zip(b)
                .zip(eps)
                .map(|((x, y), e)| x * e * y)
                .sum::<f64>()
        })
        .sum()
}

/// `out += scale Aᵀ X B` on gpu0 for each of `count` `n × n` matrices of
/// `x`, `(A, B)` the factors `(c, right)`, through `work`: two gemms a
/// matrix.
fn to_mo(
    gpu: &GpuResources,
    n: usize,
    (c, right): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    (x, count): (Part<'_, f64>, usize),
    work: &mut DeviceScratch<'_, f64>,
    out: &mut DeviceScratch<'_, f64>,
    scale: f64,
) -> Status {
    let dn = dim(n)?;
    let n2 = n * n;
    for k in 0..count {
        gpu.gemm(
            OP_N,
            OP_N,
            dn,
            dn,
            dn,
            1.0,
            &part(&x, k * n2, n2),
            dn,
            right,
            dn,
            0.0,
            work,
            dn,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            dn,
            dn,
            dn,
            scale,
            c,
            dn,
            &*work,
            dn,
            1.0,
            &mut part_mut(out, k * n2, n2),
            dn,
        )?;
    }
    Ok(())
}

impl Step<MainBus> for Mp2HessianResponseStep {
    const NAME: &'static str = "mp2_hessian_response";
    type Output = Mp2HessianResponseOutput;
    type Reads = (
        EriStep,
        ScfStep,
        OverlapStep,
        HessianShellStep,
        HessianResponseStep,
        Mp2DensityStep,
        Mp2ResponseStep,
        Mp2HessianAmplitudesStep,
    );

    fn slot(bus: &MainBus) -> &Slot<Mp2HessianResponseOutput> {
        &bus.mp2_hessian_response
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// On the heap the terms and their sum, `8 (3 n_atom)²` doubles, the
    /// seven stacks, `7 n_mo² 3 n_atom` and the field's three columns of
    /// the first five, `15 n_mo²`, F̃'s two blocks, `(n_act² + n_vir²)
    /// (3 n_atom + 3)`, the field's terms and their sum, `9 · 3 (3 n_atom +
    /// 3)`,
    /// `L⁻ᵀ Γ` and the fit's partner, `n_aux n_act n_vir`
    /// each, and its weight, `n_aux²`; on gpu0 the
    /// tenants of `ResponseTenants`, the run `s` `hessian_response`'s atom
    /// batch. The manager's lock and every GPU's; the two derivative calls'
    /// batches are tenants of the ERI buffer, which the `eri` step makes at
    /// their least (`response_least`).
    ///
    /// # Errors
    /// `InvalidConfig` with no `[mp2]` or `[eri]`, under a calculation
    /// other than `"mp2_hessian"`, or with `mp2_response` loaded, which
    /// keeps no `G(P_AO)`.
    /// `Unsupported`: a basis past the derivative kernels
    /// ([`EriManager::derivatives_reach`]); a set `[eri] mem_per_gpu` under
    /// a call's least ([`EriManager::lambda_derivative_fits`],
    /// [`EriManager::jk_derivative_fits`]).
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Mp2HessianResponseOutput> {
        let config = &shared.config;
        let dims = &shared.dims;
        let (_, a, v) = orbitals(config, dims)
            .ok_or_else(|| Error::config(format!("the {} step runs with [mp2]", Self::NAME)))?;
        if !mp2_hessian::planned(config) {
            return Err(Error::config(format!(
                "the {} step runs under calculation = \"mp2_hessian\"",
                Self::NAME
            )));
        }
        if config.loads(Mp2ResponseStep::NAME) {
            return Err(Error::config(format!(
                "[mp2_response] load = true: the {} step reads G(P_AO), which a loaded \
                 mp2_response does not keep",
                Self::NAME
            )));
        }
        let aux = aux_basis::<Self>(shared)?;
        let eri = table::<EriStep, _>(config.eri.as_ref())?;
        let (n, x) = (dims.n_ao, 3 * dims.n_atom);
        EriManager::derivatives_reach(&dims.eri)?;
        EriManager::lambda_derivative_fits(&dims.eri, aux, (a, v), 1, eri.mem_per_gpu)?;
        if !EriManager::jk_derivative_fits(&dims.eri, aux, eri.mem_per_gpu, 2, budget.gpus()) {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {}: the {} step's derivative J/K at P's two factors of {n} \
                 columns holds no run of one atom at one column of each; raise it",
                eri.mem_per_gpu
                    .map_or_else(|| "unset".to_owned(), |m| m.to_string()),
                Self::NAME
            )));
        }
        let s = response_atoms(shared, budget.gpus());
        let t = response_tenants(dims, s);
        budget.scratch(GPU0, Kind::Device, t.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.pinned.bytes());
        // The fit runs on every GPU, in the same place past the records.
        for gpu in 1..budget.gpus() {
            budget.scratch(gpu, Kind::Device, t.fit.0);
            budget.scratch(gpu, Kind::Pinned, t.fit.1);
        }
        lock_eri_and_every_gpu(budget);
        Ok(Mp2HessianResponseOutput {
            terms: budget.heap(RESPONSE_TERMS.len() * x * x),
            total: budget.heap(x * x),
            field_terms: budget.heap(RESPONSE_TERMS.len() * (x + DIPOLE) * DIPOLE),
            field: budget.heap((x + DIPOLE) * DIPOLE),
            stacks: std::array::from_fn(|k| {
                budget.heap(n * n * (x + if k < 5 { DIPOLE } else { 0 }))
            }),
            fock: budget.heap((a * a + v * v) * (x + DIPOLE)),
            c_gamma: budget.heap(dims.eri.n_aux * a * v),
            zeros: budget.heap(dims.eri.n_aux * a * v),
            omega: budget.heap(dims.eri.n_aux * dims.eri.n_aux),
            atoms: s,
        })
    }

    /// The calls and products of the struct's doc. Or, loading, the
    /// step's file in their place.
    ///
    /// # Errors
    /// The manager's, a gemm's, a trsm's or a copy's failure. A file's
    /// `Io`.
    #[allow(
        clippy::too_many_lines,
        reason = "the calls and products, in their order"
    )]
    fn run(
        out: &mut Mp2HessianResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let dims = &shared.dims;
        let Some((nf, a, v)) = orbitals(&shared.config, dims) else {
            return Err(Error::config(format!(
                "the {} step runs with [mp2]",
                Self::NAME
            )));
        };
        let x_all = 3 * dims.n_atom;
        if shared.loads(Self::NAME) {
            let input = shared.config.input.as_ref().ok_or_else(|| {
                Error::config(format!("[{}] load = true with no input", Self::NAME))
            })?;
            let shape = [RESPONSE_TERMS.len(), x_all, x_all];
            fb_io::npy::read_npy_c_into(&input.join(RESPONSE_FILE), &shape, &mut out.terms)?;
            let shape = [RESPONSE_TERMS.len(), x_all + DIPOLE, DIPOLE];
            fb_io::npy::read_npy_c_into(
                &input.join(RESPONSE_FIELD_FILE),
                &shape,
                &mut out.field_terms,
            )?;
            return sum_and_write_response(out, shared);
        }
        let aux = aux_basis::<Self>(shared)?;
        let (n, o, q) = (dims.n_ao, dims.n_beta, dims.eri.n_aux);
        let n2 = n * n;
        let dn = dim(n)?;
        let scf = view.read(ScfStep);
        let overlap = view.read(OverlapStep);
        let shell = view.read(HessianShellStep);
        let response = view.read(HessianResponseStep);
        let density = view.read(Mp2DensityStep);
        let relaxed = view.read(Mp2ResponseStep);
        let amplitudes = view.read(Mp2HessianAmplitudesStep);
        let manager = view.read(EriStep);
        let manager = manager.fitted()?;
        let eps = scf.epsilon();
        let c_device = scf.c_device();
        let c = part(c_device, 0, n2);
        let c_act = part(c_device, n * nf, n * a);
        let c_vir = part(c_device, n * o, n * v);
        let [s_stack, f_stack, g_stack] = response.stacks();
        let s = out.atoms;
        let t = response_tenants(dims, s);
        let mut m1 = scratch.device(GPU0, t.m1);
        let mut r = scratch.device(GPU0, t.r);
        let mut sc = scratch.device(GPU0, t.sc);
        let mut mats = scratch.device(GPU0, t.mats);
        let mut u = scratch.device(GPU0, t.u);
        let mut work = scratch.device(GPU0, t.work);
        let mut products = scratch.device(GPU0, t.products);
        let mut slab = scratch.device(GPU0, t.slab);
        let mut mo = scratch.device(GPU0, t.mo);
        let mut h_u = Some(scratch.pinned(GPU0, t.h_u));
        let mut h_products = Some(scratch.pinned(GPU0, t.h_products));
        let mut h_mo = Some(scratch.pinned(GPU0, t.h_mo));
        let [
            u_stack,
            ud_stack,
            uw_stack,
            up_stack,
            gu_stack,
            zns_stack,
            gp_stack,
        ] = &mut out.stacks;

        // The constants on gpu0: L⁻ᵀ Γ, M¹, R = ½ C P, and D̄, W, P and
        // G(P) in the MO basis.
        let stage = scope!("constants");
        let p_mo = relaxed.p_mo();
        let mut h_m1 = scratch.pinned(GPU0, t.h_m1);
        shared
            .host_pool()
            .install(|| metric_first_gather(aux, shell.metric_first(), &mut h_m1));
        // D̄, P, W_AO and G(P_AO), then W and G(P) carried to the MO basis
        // in their slots.
        let mut h_mats = scratch.pinned(GPU0, t.h_mats);
        {
            let (d_bar, rest) = h_mats.split_at_mut(n2);
            d_bar.copy_from_slice(p_mo);
            for i in 0..o {
                d_bar[i + n * i] += 2.0;
            }
            rest[..n2].copy_from_slice(relaxed.w_ao());
            rest[n2..2 * n2].copy_from_slice(p_mo);
            rest[2 * n2..].copy_from_slice(relaxed.g_ao());
        }
        {
            let gpu = held.gpu(GPU0);
            drop(gpu.stream().upload(&mut m1, h_m1)?);
            let up_mats = gpu.stream().upload(&mut products, h_mats)?;
            // D̄ and P as they are; S C, then W_MO = (S C)ᵀ W (S C) and
            // G(P)_MO = Cᵀ G(P_AO) C.
            gpu.stream()
                .copy_device(&mut part_mut(&mut mats, 0, n2), &part(&products, 0, n2))?;
            gpu.stream().copy_device(
                &mut part_mut(&mut mats, 2 * n2, n2),
                &part(&products, 2 * n2, n2),
            )?;
            gpu.gemm(
                OP_N,
                OP_N,
                dn,
                dn,
                dn,
                1.0,
                overlap.s(),
                dn,
                &c,
                dn,
                0.0,
                &mut sc,
                dn,
            )?;
            gpu.stream().zero(&mut mo)?;
            to_mo(
                gpu,
                n,
                (&sc, &sc),
                (part(&products, n2, n2), 1),
                &mut work,
                &mut mo,
                1.0,
            )?;
            gpu.stream()
                .copy_device(&mut part_mut(&mut mats, n2, n2), &part(&mo, 0, n2))?;
            gpu.stream().zero(&mut mo)?;
            to_mo(
                gpu,
                n,
                (&c, &c),
                (part(&products, 3 * n2, n2), 1),
                &mut work,
                &mut mo,
                1.0,
            )?;
            gpu.stream()
                .copy_device(&mut part_mut(&mut mats, 3 * n2, n2), &part(&mo, 0, n2))?;
            // R = ½ C P.
            gpu.gemm(
                OP_N,
                OP_N,
                dn,
                dn,
                dn,
                0.5,
                &c,
                dn,
                &part(&products, 2 * n2, n2),
                dn,
                0.0,
                &mut r,
                dn,
            )?;
            let _: PinnedScratch<'_, f64> = turn_read!(up_mats)?;
        }
        drop(stage);

        // 1. Zns: the store of Γ alone against the derivative integrals.
        let stage = scope!(info, "store of Γ against the derivative integrals");
        // L⁻ᵀ Γ by the fit, against a partner of zeros.
        let gamma = density.gamma();
        for i in 0..a {
            for b in 0..v {
                out.c_gamma[q * (i + a * b)..][..q].copy_from_slice(&gamma[q * (b + v * i)..][..q]);
            }
        }
        out.zeros.fill(0.0);
        manager.fit(
            &dims.eri,
            held,
            &mut ResidentScratch::new(scratch, t.records),
            usize::MAX,
            &mut out.c_gamma[..],
            &out.zeros[..],
            &mut out.omega[..],
        )?;
        manager.lambda_derivative(
            &dims.eri,
            (&shared.basis, aux),
            held,
            scratch,
            &[(&out.zeros[..q], part(scf.d_device(), 0, n2))],
            (&out.c_gamma[..], c_act, c_vir, 1.0),
            (&mut slab, s),
            |gpu, run, z| {
                let len = 3 * run.len();
                gpu.stream().zero(&mut mo)?;
                // The store's index is a density's: `S C` carries it.
                to_mo(gpu, n, (&c, &sc), (z, len), &mut work, &mut mo, 1.0)?;
                let h = h_mo.take().expect("the MO stack's host end is home");
                let h = turn_read!(gpu.stream().download(h, &mo)?)?;
                zns_stack[3 * run.start * n2..][..len * n2].copy_from_slice(&h[..len * n2]);
                h_mo = Some(h);
                Ok(())
            },
        )?;
        drop(stage);

        // 2. G^[x](P): one derivative J/K at P_AO = 2 C (½ C P)ᵀ.
        let stage = scope!(info, "derivative J/K at P");
        manager.jk_derivative(
            &dims.eri,
            (&shared.basis, aux),
            held,
            &mut ResidentScratch::new(scratch, t.fit),
            0..dims.n_atom,
            (c, Some(part(&r, 0, n2)), n),
            part(&m1, 0, 3 * q * q),
            s,
            |gpu, run, j_x, k_x| {
                let len = 3 * run.len();
                gpu.stream().zero(&mut mo)?;
                to_mo(gpu, n, (&c, &c), (j_x, len), &mut work, &mut mo, 1.0)?;
                to_mo(gpu, n, (&c, &c), (k_x, len), &mut work, &mut mo, -0.5)?;
                let h = h_mo.take().expect("the MO stack's host end is home");
                let h = turn_read!(gpu.stream().download(h, &mo)?)?;
                gp_stack[3 * run.start * n2..][..len * n2].copy_from_slice(&h[..len * n2]);
                h_mo = Some(h);
                Ok(())
            },
        )?;
        drop(stage);

        // 3. Each coordinate's U^x and its four products on gpu0; F̃^x's
        // blocks on the host.
        let stage = scope!("products");
        let [u_field, mu_field, g_field] = response.field();
        for x in 0..x_all + DIPOLE {
            let mut staged = h_u.take().expect("U's host end is home");
            let (f_x, g_x) = if x < x_all {
                orbital_response(
                    (n, o, nf),
                    x,
                    response.u(),
                    s_stack,
                    response.frozen_active(),
                    &mut staged,
                );
                (&f_stack[n2 * x..][..n2], &g_stack[n2 * x..][..n2])
            } else {
                // A field component: `hessian_response`'s U^F, μ and G(D^F).
                let at = n2 * (x - x_all);
                staged.copy_from_slice(&u_field[at..][..n2]);
                (&mu_field[at..][..n2], &g_field[at..][..n2])
            };
            u_stack[n2 * x..][..n2].copy_from_slice(&staged);
            let (oo, vv) = out.fock.split_at_mut((x_all + DIPOLE) * a * a);
            fock_block(
                n,
                (f_x, g_x, &staged),
                eps,
                nf..o,
                &mut oo[a * a * x..][..a * a],
            );
            fock_block(
                n,
                (f_x, g_x, &staged),
                eps,
                o..n,
                &mut vv[v * v * x..][..v * v],
            );
            let gpu = held.gpu(GPU0);
            let up = gpu.stream().upload(&mut u, staged)?;
            // U D̄, U W, U P, then G(P) U.
            for k in 0..3 {
                gpu.gemm(
                    OP_N,
                    OP_N,
                    dn,
                    dn,
                    dn,
                    1.0,
                    &u,
                    dn,
                    &part(&mats, k * n2, n2),
                    dn,
                    0.0,
                    &mut part_mut(&mut products, k * n2, n2),
                    dn,
                )?;
            }
            gpu.gemm(
                OP_N,
                OP_N,
                dn,
                dn,
                dn,
                1.0,
                &part(&mats, 3 * n2, n2),
                dn,
                &u,
                dn,
                0.0,
                &mut part_mut(&mut products, 3 * n2, n2),
                dn,
            )?;
            h_u = Some(turn_read!(up)?);
            let h = h_products.take().expect("the products' host end is home");
            let h = turn_read!(gpu.stream().download(h, &products)?)?;
            for (k, stack) in [
                &mut *ud_stack,
                &mut *uw_stack,
                &mut *up_stack,
                &mut *gu_stack,
            ]
            .into_iter()
            .enumerate()
            {
                stack[n2 * x..][..n2].copy_from_slice(&h[k * n2..][..n2]);
            }
            h_products = Some(h);
        }
        drop(stage);

        // 4. The terms, each element the traces of the stacks' matrices.
        let stage = scope!("terms");
        let (p_ij, p_ab) = (amplitudes.p_ij(), amplitudes.p_ab());
        let (y_stack, k_stack) = (amplitudes.y(), amplitudes.rotated());
        let (ft_oo, ft_vv) = out.fock.split_at((x_all + DIPOLE) * a * a);
        // Perturbation x's matrices, a nuclear coordinate's below `x_all`,
        // then a field component's, whose S, Zns and G^[F](P) are zero.
        let column = |x: usize| {
            let m = n2 * x..n2 * (x + 1);
            let nuclear = (x < x_all).then(|| m.clone());
            let (f, gd) = match &nuclear {
                Some(m) => (&f_stack[m.clone()], &g_stack[m.clone()]),
                None => {
                    let at = n2 * (x - x_all)..n2 * (x - x_all + 1);
                    (&mu_field[at.clone()], &g_field[at])
                }
            };
            Column {
                u: &u_stack[m.clone()],
                ud: &ud_stack[m.clone()],
                uw: &uw_stack[m.clone()],
                up: &up_stack[m.clone()],
                gu: &gu_stack[m],
                f,
                gd,
                s: nuclear.clone().map(|m| &s_stack[m]),
                zns: nuclear.clone().map(|m| &zns_stack[m]),
                gp: nuclear.map(|m| &gp_stack[m]),
                k: &k_stack[n * v * x..][..n * v],
                ft: (&ft_oo[a * a * x..][..a * a], &ft_vv[v * v * x..][..v * v]),
            }
        };
        // Rows x of every perturbation; a field component's against the
        // field's columns alone, the polarizability's block.
        let (xx, xf) = (x_all * x_all, (x_all + DIPOLE) * DIPOLE);
        for x in 0..x_all + DIPOLE {
            let own = (
                &y_stack[n * (a + v) * x..][..n * (a + v)],
                &p_ij[a * a * x..][..a * a],
                &p_ab[v * v * x..][..v * v],
            );
            let cx = column(x);
            let first = if x < x_all { 0 } else { x_all };
            for y in first..x_all + DIPOLE {
                let values = element((n, o, nf), eps, (&cx, own), &column(y));
                for (term, value) in values.into_iter().enumerate() {
                    if y < x_all {
                        out.terms[term * xx + x * x_all + y] = value;
                    } else {
                        out.field_terms[term * xf + DIPOLE * x + y - x_all] = value;
                    }
                }
            }
        }
        drop(stage);
        sum_and_write_response(out, shared)
    }
}

/// The terms' sum, then the step's file when it writes.
///
/// # Errors
/// `Io`, naming the file that cannot be written.
fn sum_and_write_response(out: &mut Mp2HessianResponseOutput, shared: &Shared) -> Status {
    for (sum, terms) in [
        (&mut out.total, &out.terms),
        (&mut out.field, &out.field_terms),
    ] {
        let len = sum.len().max(1);
        sum.fill(0.0);
        for term in terms.chunks_exact(len) {
            sum.iter_mut().zip(term).for_each(|(s, t)| *s += t);
        }
    }
    let config = &shared.config;
    match &config.output {
        Some(dir) if config.writes(Mp2HessianResponseStep::NAME) => {
            let x = 3 * shared.dims.n_atom;
            fb_io::npy::write_npy_c(
                &dir.join(RESPONSE_FILE),
                &[RESPONSE_TERMS.len(), x, x],
                &out.terms,
            )?;
            fb_io::npy::write_npy_c(
                &dir.join(RESPONSE_FIELD_FILE),
                &[RESPONSE_TERMS.len(), x + DIPOLE, DIPOLE],
                &out.field_terms,
            )
        }
        _ => Ok(()),
    }
}

/// `mp2_response_hessian.npy`, the terms, and `mp2_response_field.npy`,
/// the field's.
impl Files for Mp2HessianResponseStep {
    fn files(_: &Config, dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        let x = 3 * dims.n_atom;
        Vec::from([
            (RESPONSE_FILE, Vec::from([RESPONSE_TERMS.len(), x, x])),
            (
                RESPONSE_FIELD_FILE,
                Vec::from([RESPONSE_TERMS.len(), x + DIPOLE, DIPOLE]),
            ),
        ])
    }
}

/// The run width and the part's largest element.
impl Report for Mp2HessianResponseStep {
    const STEP: Self = Mp2HessianResponseStep;

    fn lines(out: &Mp2HessianResponseOutput, shared: &Shared) -> Vec<String> {
        let largest = out.total().iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        Vec::from([format!(
            "mp2_hessian_response: derivative runs of {} of {} atoms; max |response part| = \
             {largest:.6e} hartree/bohr²",
            out.atoms, shared.dims.n_atom
        )])
    }
}
