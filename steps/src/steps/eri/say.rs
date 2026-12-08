//! The `eri` step's lines at `info`, once its build or load has filled
//! the manager.

use super::{Eri, EriStep};
use crate::bus::{ACCD, Shared};

/// The manager's resident rows and dropped shell pairs at `info`, and
/// with a generated aux set (`[eri] aux_basis = "acCD"`) the spread of
/// its metric's Cholesky pivots, a lower bound on the metric's condition
/// number
/// ([`EriManager::metric_pivots`](fb_integrals::df_eri::EriManager::metric_pivots)).
pub(super) fn say(eri: &Eri, shared: &Shared) {
    match eri {
        Eri::Df(m) => {
            log::info!(
                "step 'eri': {} of B's {} rows resident on the GPUs, {:?}",
                m.resident_rows().iter().sum::<usize>(),
                m.n_aux(),
                m.resident_rows()
            );
            if m.dropped_pairs() > 0 {
                log::info!(
                    "step 'eri': [eri] schwarz_threshold drops {} of {} shell pairs",
                    m.dropped_pairs(),
                    shared.dims.eri.n_shell_pair
                );
            }
            if shared.options::<EriStep>().aux_basis.as_deref() == Some(ACCD) {
                let (least, greatest) = m.metric_pivots();
                log::info!(
                    "step 'eri': [eri] aux_basis = \"{ACCD}\": the metric's Cholesky pivots L_ii² \
                     run from {least:.3e} to {greatest:.3e}; their ratio {:.3e} is a lower bound \
                     on cond(M), not cond(M)",
                    greatest / least
                );
            }
        }
        Eri::Conventional(m) => log::info!(
            "step 'eri': the conventional ERI's {} of {} pair rows resident on the GPUs, {:?}",
            m.resident_rows().iter().sum::<usize>(),
            m.n_pp(),
            m.resident_rows()
        ),
    }
}
