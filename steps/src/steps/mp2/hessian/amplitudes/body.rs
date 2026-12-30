//! `mp2_hessian_amplitudes`' body: what [`Mp2HessianAmplitudesStep`]'s
//! `mem_budget` checks and allocates ([`budget`]), and its `compute`
//! ([`compute`]) over the step's guards, its ring streams, its lease and its
//! readers' outputs.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Lease};
use fb_core_gpu::device::ForkStream;
use fb_core_gpu::flow::{Held, Step, StepStreams, View};
use fb_integrals::df_eri::{Columns, EriManager};
use fb_mp2::hessian::{self, Buffers};
use fb_mp2::lagrangian::Integrals;

use super::super::sizing;
use super::{Mp2HessianAmplitudesOutput, Mp2HessianAmplitudesStep};
use crate::bus::{MainBus, Shared};
use crate::steps::eri::EriStep;
use crate::steps::hessian_response::{DIPOLE, HessianResponseStep};
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::metric::MetricStep;
use crate::steps::mp2::gradient::Mp2DensityStep;
use crate::steps::mp2::{Mp2PairsStep, orbitals};
use crate::steps::scf::ScfStep;
use crate::steps::{GPU0, aux_basis, lock_eri_and_every_gpu};

/// The step's output at `shared`, its scratch and its locks asked of `budget`.
///
/// # Errors
/// As [`Mp2HessianAmplitudesStep`]'s `mem_budget`.
pub(super) fn budget(shared: &Shared, budget: &Budget<'_>) -> Result<Mp2HessianAmplitudesOutput> {
    let config = &shared.config;
    let dims = &shared.dims;
    let (_, a, v) = orbitals(config, dims).ok_or_else(|| {
        Error::config(format!(
            "the {} step runs with [mp2]",
            Mp2HessianAmplitudesStep::NAME
        ))
    })?;
    let aux = aux_basis::<Mp2HessianAmplitudesStep>(shared)?;
    let eri = config.options::<EriStep>();
    let (n, q, x) = (dims.n_ao, dims.eri.n_aux, 3 * dims.n_atom);
    EriManager::derivatives_reach(&dims.eri)?;
    EriManager::transform_derivative_fits(&dims.eri, aux, (a, v), eri.mem_per_gpu)?;
    EriManager::transform_fits(&dims.eri, (a, v), eri.mem_per_gpu)?;
    for blocks in [(v, a), (a, v)] {
        EriManager::lambda_fits(&dims.eri, blocks, eri.mem_per_gpu)?;
    }
    let store = Columns::new(v, a);
    EriManager::three_center_fits(&dims.eri, aux, store, 1, budget.gpus(), eri.mem_per_gpu)?;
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
            Mp2HessianAmplitudesStep::NAME,
            bytes.map_or_else(|| "more than a usize of".to_owned(), |b| b.to_string()),
            shared.host_cap
        )));
    }
    for gpu in 0..budget.gpus() {
        let t = hessian::tenants(&dims.eri, dims.n_atom, a, v, &sizing, gpu);
        budget.scratch(gpu, Kind::Device, t.device.bytes());
        budget.scratch(gpu, Kind::Pinned, t.pinned.bytes());
    }
    lock_eri_and_every_gpu(budget);
    let (_, _, _, shares) = sizing.most();
    Ok(Mp2HessianAmplitudesOutput {
        b: Buffers {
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
        },
        sizing,
    })
}

/// The loop of the step's doc into `out`.
///
/// # Errors
/// As [`Mp2HessianAmplitudesStep`]'s `compute`.
pub(super) fn compute(
    out: &mut Mp2HessianAmplitudesOutput,
    view: &View<'_, MainBus, Mp2HessianAmplitudesStep>,
    held: &mut Held<'_>,
    streams: &StepStreams,
    scratch: &Lease<'_>,
) -> Status {
    let shared = view.shared();
    let dims = &shared.dims;
    let Some((nf, a, v)) = orbitals(&shared.config, dims) else {
        return Err(Error::config(format!(
            "the {} step runs with [mp2]",
            Mp2HessianAmplitudesStep::NAME
        )));
    };
    let aux = aux_basis::<Mp2HessianAmplitudesStep>(shared)?;
    let scf = view.read(ScfStep);
    let response = view.read(HessianResponseStep);
    let shell = view.read(HessianShellStep);
    let metric = view.read(MetricStep);
    let pairs = view.read(Mp2PairsStep);
    let density = view.read(Mp2DensityStep);
    let manager = view.read(EriStep);
    let manager = manager.fitted()?;
    let rings: Vec<&ForkStream> = (streams.gpus().iter())
        .map(|its| {
            (its.streams().first()).ok_or_else(|| {
                Error::config("the mp2_hessian_amplitudes step has a ring stream a GPU")
            })
        })
        .collect::<Result<_>>()?;
    let [u_field, mu_field, g_field] = response.field();
    hessian::amplitudes_part(
        &hessian::Engine {
            eri: Integrals {
                manager,
                dims: &dims.eri,
                basis: &shared.basis,
            },
            aux,
            pool: shared.host_pool(),
        },
        hessian::Gpus {
            held,
            rings: &rings,
        },
        scratch,
        hessian::Spaces { nf, a, v },
        &out.sizing,
        &hessian::Inputs {
            c: scf.c(),
            eps: scf.epsilon(),
            c_device: scf.c_device(),
            d_device: scf.d_device(),
            metric: &metric.gpus()[GPU0],
            metric_first: shell.metric_first(),
            u: response.u(),
            frozen_active: response.frozen_active(),
            stacks: response.stacks(),
            field: [u_field, mu_field, g_field],
            b_ia: pairs.b(),
            gamma: density.gamma(),
        },
        &mut out.b,
    )
}
