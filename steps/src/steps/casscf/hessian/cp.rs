//! `casscf_hessian_response`'s batch of CP columns ([`cp_columns`]) and
//! its block's J/K call ([`block_pass_least`]), the step's: they read
//! `Shared`. The layout they size is `fb_mcscf::df_hessian::cp_layout`.

use fb_core_gpu::budget::Layout;
use fb_integrals::df_eri::{DEFAULT_MEM_PER_GPU, EriManager, PassSize};
use fb_mcscf::df_hessian::{CpRun, cp_layout};

use super::tenants::{atoms, layout_weights, own};
use super::{beside_qd, stack_columns};
use crate::bus::{Dims, Shared};
use crate::steps::casscf::gradient::space_of;
use crate::steps::eri::EriStep;
use crate::steps::selection::Space;

/// The CP columns a batch of the block solve takes: the widest, from one to
/// the stacks' [`stack_columns`], whose `fb_mcscf::df_hessian::CpTenants`
/// for `run` are within `[eri] mem_per_gpu` (unset, the manager's default),
/// device and pinned, as the derivative's runs are ([`atoms`]), and whose
/// block's J/K call ([`block_pass_least`]) the same limit holds in the ERI
/// buffer; 1 when none is, the least, which the device cap then accepts or
/// refuses. None before setup's refusals of the space or the weights.
pub(crate) fn cp_columns(shared: &Shared, run: CpRun) -> Option<usize> {
    let (space, sets) = space_of(shared).ok()?;
    let (weights, dynamic) = layout_weights(shared).ok()?;
    let dims = &shared.dims;
    let most = atoms(shared);
    let own = own(shared, most);
    let eri = shared.options::<EriStep>();
    let limit = eri.mem_per_gpu.unwrap_or(DEFAULT_MEM_PER_GPU);
    let widths: Vec<usize> = (1..=stack_columns(dims.n_atom))
        .filter(|&k| block_pass_least(dims, &space, k, eri.ring).0 as u64 <= limit)
        .collect();
    let bytes = |k| {
        let orbitals = (dims.n_ao, space.n_core, space.n_act);
        cp_layout(
            (&mut Layout::new(), &mut Layout::new()),
            &dims.eri,
            orbitals,
            &sets,
            (&weights, dynamic, run),
            (k, (most, own), dims.n_atom),
        )
        .map_or((usize::MAX, usize::MAX), |t| {
            (t.device.bytes(), t.pinned.bytes())
        })
    };
    Some(fb_core_gpu::budget::widest(&widths, (limit, limit), bytes).unwrap_or(1))
}

/// What `casscf_hessian_response` lays its scratch out for: beside a QD
/// `[nevpt2]` ([`beside_qd`]) the CP columns alone.
pub(super) fn cp_run(shared: &Shared) -> CpRun {
    if beside_qd(&shared.config) {
        CpRun::Columns
    } else {
        CpRun::Terms
    }
}

/// The `(device, pinned)` bytes of the ERI buffer a product of H̃ over a
/// block of `k` CP columns takes at its least ([`EriManager::jk_least`]):
/// H's one pass of `2 k` densities, a left factor of `n_occ` columns
/// each with its own sum ([`hessian::Hessian::block`]), which the step
/// demands of the `eri` step at its batch.
pub(crate) fn block_pass_least(
    dims: &Dims,
    space: &Space,
    k: usize,
    ring: usize,
) -> (usize, usize) {
    let n_occ = space.n_core + space.n_act;
    EriManager::jk_least(&dims.eri, (Some(n_occ), 1), PassSize::new(2 * k, ring))
}
