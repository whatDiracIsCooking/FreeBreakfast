//! The DF-MP2 Hessian's steps (`docs/mp2_hessian.md`, "Steps"), one a
//! file: `mp2_df_hessian`, the explicit part ([`df`]);
//! `mp2_hessian_amplitudes`, the amplitudes' part ([`amplitudes`]);
//! `mp2_hessian_response`, the response part ([`response`]); and
//! `mp2_hessian`, their sum ([`sum`]).
//!
//! What the files share is here: whether the plan has them ([`planned`]),
//! what its readers request of `hessian_response` ([`REQUEST`]), the
//! amplitudes' batch (`sizing`) and the `[mp2] mem_per_gpu` a device
//! cap's refusal names ([`fitting_mem_per_gpu`]), and the orbital response
//! and Fock blocks both parts form.

pub mod amplitudes;
pub mod df;
pub mod response;
pub mod sum;

use std::ops::Range;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::Ledger;
use fb_core_gpu::device::Part;
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::EriManager;
use fb_mp2::{DensityPhase, PairPhase, ResponsePhase};

use crate::bus::{Calculation, Config, Shared};
use crate::steps::hessian::ResponseRequest;
use crate::steps::hessian_response::DIPOLE;
use crate::steps::mp2::{Mp2Step, orbitals};

/// Whether `config` plans the DF-MP2 Hessian's steps: `calculation =
/// "mp2_hessian"`, the one calculation that does.
pub(crate) fn planned(config: &Config) -> bool {
    config.calculation == Some(Calculation::Mp2Hessian)
}

/// What the amplitudes' and the response's steps request of
/// `hessian_response`: the whole stacks, U's frozen-active block and the
/// field's columns kept, and the CPHF's tolerance at most 1e-10 where
/// `[scf.response] tolerance` is not set: the 2n+1 form drops z^x, so the
/// Hessian is first order in the CPHF's residual, 2.9e-2 τ an element and
/// 0.12 τ on the dipole derivative at a residual of norm τ on each column
/// (`docs/mp2_hessian.md`, "The bars"), 3e-12 hartree/bohr² here.
pub(crate) const REQUEST: ResponseRequest = ResponseRequest {
    stacks: true,
    first_order: false,
    tolerance: Some(1e-10),
};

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
    let options = shared.options::<Mp2Step>();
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
    let options = config.options::<Mp2Step>();
    if options.mem_per_gpu.is_some() {
        return None;
    }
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
pub(super) fn first_order_y(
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

/// `Cᵀ Λ` on the host: `out`, `n × l` column-major, from the `n` columns
/// of `c` and the `l` of `lambda`, each `n` long.
pub(super) fn carry_back(n: usize, c: &[f64], lambda: &[f64], out: &mut [f64]) {
    for (l, column) in lambda.chunks_exact(n).enumerate() {
        for (orbital, y) in c.chunks_exact(n).zip(&mut out[n * l..n * (l + 1)]) {
            *y = orbital.iter().zip(column).map(|(c, x)| c * x).sum();
        }
    }
}

/// The run width of the two derivative calls at `shared` on `n_gpus`:
/// `hessian_response`'s atom batch, one at the least.
pub(super) fn response_atoms(shared: &Shared, n_gpus: usize) -> usize {
    crate::steps::hessian_response::atom_batch(shared, &REQUEST, n_gpus).max(1)
}

/// The sum of the elementwise products of `a` and `b`.
pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `Σ_pq a_pq ε_p b_pq`, `a` and `b` `n × n` column-major.
pub(super) fn dot_rows(n: usize, eps: &[f64], a: &[f64], b: &[f64]) -> f64 {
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
