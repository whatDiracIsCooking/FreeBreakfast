//! The DF-MP2 Hessian's steps (`docs/mp2_hessian.md`, "Steps"), one a
//! file: `mp2_df_hessian`, the explicit part ([`df`]);
//! `mp2_hessian_amplitudes`, the amplitudes' part ([`amplitudes`]);
//! `mp2_hessian_response`, the response part ([`response`]); and
//! `mp2_hessian`, their sum ([`sum`]).
//!
//! What the files share is here: whether the plan has them ([`planned`]),
//! the CPHF's tolerance under it ([`CPHF_TOLERANCE`]), the ERI buffer's
//! least for the amplitudes' and the response's calls ([`least`]), the
//! amplitudes' batch (`sizing`) and the `[mp2] mem_per_gpu` a device
//! cap's refusal names ([`fitting_mem_per_gpu`]), and the orbital response
//! and Fock blocks both parts form.

pub mod amplitudes;
pub mod df;
pub mod response;
pub mod sum;

use std::ops::Range;

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::Ledger;
use fb_integrals::df_eri::EriManager;
use fb_mp2::{DensityPhase, PairPhase, ResponsePhase};

use crate::bus::{Calculation, Config, Shared};
use crate::steps::hessian_response::DIPOLE;
use crate::steps::mp2::{Mp2Step, orbitals};
use crate::steps::table;

/// Whether `config` plans the DF-MP2 Hessian's steps: `calculation =
/// "mp2_hessian"`, the one calculation that does.
pub(crate) fn planned(config: &Config) -> bool {
    config.calculation == Some(Calculation::Mp2Hessian)
}

/// The CPHF's tolerance `[hessian] tolerance` takes under `calculation =
/// "mp2_hessian"` when the table does not set it: the 2n+1 form drops z^x,
/// so the Hessian is first order in the CPHF's residual, 2.9e-2 τ an
/// element and 0.12 τ on the dipole derivative at a residual of norm τ on
/// each column (`docs/mp2_hessian.md`, "The bars"), 3e-12 hartree/bohr²
/// here.
pub(crate) const CPHF_TOLERANCE: f64 = 1e-10;

/// The `(device, pinned)` bytes the ERI buffer and its staging hold at the
/// least, `least` raised to the least batch of every call the step makes
/// of the manager when the plan has it ([`planned`]) and the derivatives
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
    if !planned(&shared.config) || EriManager::derivatives_reach(&d.eri).is_err() {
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

/// The `(device, pinned)` bytes the ERI buffer and its staging hold for
/// `mp2_hessian_response`'s two calls when the plan has it
/// ([`planned`]): the store of Γ alone against the derivative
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
    if !planned(&shared.config) || EriManager::derivatives_reach(&d.eri).is_err() {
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

/// The `[mp2] mem_per_gpu` the device cap's refusal of the plan at
/// `shared` names ([`run`]): under `calculation = "mp2_hessian"` with the
/// key unset and a device cap refused in `ledger`, the lesser of the
/// default grant's two MP2 phases, `mp2_density`'s phase and a batch of
/// this step's first-order `B_ia` and its phase, less the bytes the GPU
/// furthest past its cap is over, so each of the two takes at least that
/// much less, whichever is on the peak: `mp2`'s pair phase sits beside
/// the batch. A plan at it may still be refused. `None` for any other
/// plan or refusal, where that grant is no lower than the default, and
/// where it is under a phase's least: the pair phase's, the density
/// phase's, or one atom's batch and the response phase's.
///
/// [`run`]: crate::run
pub(crate) fn fitting_mem_per_gpu(shared: &Shared, ledger: &Ledger) -> Option<u64> {
    let (config, dims) = (&shared.config, &shared.dims);
    let options = config.mp2.as_ref().filter(|m| m.mem_per_gpu.is_none())?;
    let over = (0..ledger.gpus())
        .map(|gpu| {
            ledger
                .device_total(gpu)
                .saturating_sub(ledger.caps().device[gpu].used)
        })
        .max()
        .filter(|&over| over > 0 && planned(config))?;
    let (_, a, v) = orbitals(config, dims)?;
    let q = dims.eri.n_aux;
    let grant = options.grant(DensityPhase::least_bytes(q, a, v));
    let density = DensityPhase::new(q, a, v, usize::try_from(grant).unwrap_or(usize::MAX))?;
    let sizing = sizing(shared, (a, v)).ok()?;
    let batch = 3 * sizing.atoms * q * a * v + sizing.most().0;
    let taken = (density.device_len().min(batch) * size_of::<f64>()) as u64;
    let least = [
        PairPhase::least_bytes(q, a, v),
        DensityPhase::least_bytes(q, a, v),
        3 * q * a * v * size_of::<f64>() + ResponsePhase::least_bytes(q, a, v),
    ]
    .into_iter()
    .max()
    .unwrap_or(0) as u64;
    taken
        .checked_sub(over)
        .filter(|&fits| fits < crate::DEFAULT_MEM_PER_GPU && fits >= least)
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
