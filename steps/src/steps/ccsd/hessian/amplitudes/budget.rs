//! `ccsd_hessian_amplitudes`' `mem_budget`: its scratch on every GPU, its
//! locks and its `Output` on the heap, as [`CcsdHessianAmplitudesStep`]'s
//! `mem_budget` documents them.

use fb_cc::ccsd::hessian::store;
use fb_cc::eom::solve::{Work, zeta};
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Budget, Kind};
use fb_core_gpu::flow::Step;
use fb_integrals::df_eri::{Columns, EriManager, Past};

use super::cut::{layout, manager, sizing};
use super::{CcsdHessianAmplitudesOutput, CcsdHessianAmplitudesStep};
use crate::bus::Shared;
use crate::steps::ccsd::CcsdStep;
use crate::steps::ccsd::cut::cut_of;
use crate::steps::eri::EriStep;
use crate::steps::mp2::gradient::fit_least;
use crate::steps::{aux_basis, lock_eri_and_every_gpu};

/// The step's `mem_budget`.
///
/// # Errors
/// As [`CcsdHessianAmplitudesStep`]'s `mem_budget`.
pub(super) fn mem_budget(
    shared: &Shared,
    budget: &Budget<'_>,
) -> Result<CcsdHessianAmplitudesOutput> {
    let dims = &shared.dims;
    let aux = aux_basis::<CcsdHessianAmplitudesStep>(shared)?;
    let (n, q, n_atom) = (dims.n_ao, dims.eri.n_aux, dims.n_atom);
    EriManager::derivatives_reach(&dims.eri)?;
    let (eri, store) = (shared.options::<EriStep>(), Columns::new(n, n));
    EriManager::transform_derivative_fits(&dims.eri, aux, (n, n), eri.mem_per_gpu)?;
    EriManager::three_center_fits(&dims.eri, aux, store, 0, budget.gpus(), eri.mem_per_gpu)?;
    let fit = fit_least(dims);
    if let Some(limit) = eri.mem_per_gpu.filter(|&limit| limit < fit as u64) {
        return Err(Error::unsupported(format!(
            "[eri] mem_per_gpu = {limit}: the {} step's fit takes {fit} bytes of the ERI \
             buffer, a column of its stores and of their partner; raise it",
            CcsdHessianAmplitudesStep::NAME
        )));
    }
    let cut = cut_of(shared)?;
    let z = sizing(shared, &cut)?;
    let s = z.atoms;
    let space = shared.options::<CcsdStep>().diis_space;
    let (l, _, _, _) = layout(&cut, &z, space, (q, n));
    let past: Past = (l.tenants.device.bytes(), l.tenants.pinned.bytes()).into();
    let [_, _, Past { device, pinned }] = manager(&dims.eri, n_atom, past);
    for gpu in 0..budget.gpus() {
        budget.scratch(gpu, Kind::Device, device);
        budget.scratch(gpu, Kind::Pinned, pinned);
    }
    lock_eri_and_every_gpu(budget);
    let [oo, vo, vv, _] =
        EriManager::mo_store_lens(q, (dims.n_beta, n - dims.n_beta)).ok_or_else(|| {
            Error::unsupported(format!(
                "the {} step's MO store is past a usize",
                CcsdHessianAmplitudesStep::NAME
            ))
        })?;
    let store = [oo, vo, vv];
    let lens = Work::lens(&cut, &z.sigma);
    let zeta_lens = zeta::Work::lens(&cut, &z.zeta);
    let [d_x, g3_x, g3_beta, found @ ..] = store::lens(&cut, &z.densities);
    let (column, coords, blk) = (cut.column(), 3 * n_atom, q * n * n);
    let words = [
        (coords + 3) * column,
        column,
        3 * s * blk,
        store.iter().sum(),
        6 * s * n * n,
        7 * n * n,
        lens.iter().sum(),
        zeta_lens.iter().sum(),
        found.iter().sum(),
        d_x + g3_x + g3_beta,
        3 * blk,
        coords + 2 * q * q,
        2 * coords * coords + 6 * coords + 2 * n * n * (coords + 3),
    ]
    .iter()
    .try_fold(0_usize, |sum, len| sum.checked_add(*len));
    let bytes = words.and_then(|w| w.checked_mul(size_of::<f64>()));
    if !bytes.is_some_and(|b| b as u64 <= shared.host_cap) {
        return Err(Error::unsupported(format!(
            "the {} step's t^x and host buffers take {} bytes of the host heap, past the \
             host cap's {}",
            CcsdHessianAmplitudesStep::NAME,
            bytes.map_or_else(|| "more than a usize of".to_owned(), |b| b.to_string()),
            shared.host_cap
        )));
    }
    let [oo, vo, ov, vv, shares, vv_x, lad, lad_x] = found.map(|len| budget.heap(len));
    Ok(CcsdHessianAmplitudesOutput {
        t_x: budget.heap((coords + 3) * column),
        xi: budget.heap(column),
        fixed: budget.heap(3 * s * blk),
        first: store.map(|len| budget.heap(len)),
        one: [budget.heap(3 * s * n * n), budget.heap(3 * s * n * n)],
        squares: [(); 7].map(|()| budget.heap(n * n)),
        work: Work::budget(lens, budget),
        zeta: zeta::Work::budget(zeta_lens, budget),
        densities: store::Work {
            oo,
            vo,
            ov,
            vv,
            shares,
            vv_x,
            lad,
            lad_x,
        },
        found: [d_x, g3_x, g3_beta].map(|len| budget.heap(len)),
        stores: budget.heap(2 * blk),
        partner: budget.heap(blk),
        three_center: budget.heap(coords),
        w: budget.heap(2 * q * q),
        rows: budget.heap(coords * coords),
        quadratic: budget.heap(coords * coords),
        field: [(); 2].map(|()| budget.heap(3 * coords)),
        stacks: [(); 2].map(|()| budget.heap(n * n * (coords + 3))),
        cut,
        sizing: z,
        iterations: 0,
        update: 0.0,
    })
}
