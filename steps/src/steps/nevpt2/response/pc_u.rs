//! `nevpt2_response`'s span for PC's U, laid past the tenants.

use fb_core_gpu::budget::{Layout, Span};

use super::tenants::functional;
use crate::bus::Shared;
use crate::steps::casscf::CasscfStep;
use crate::steps::selection::Space;

/// PC's U past `pinned`'s tenants, one class's at a time
/// ([`pc_effective_hamiltonian_host`](fb_mcscf::nevpt2::qd::pc_effective_hamiltonian_host)),
/// the QD walks' `perturbers` in place of SC's span, which PC leaves
/// empty; none under SC or at one root.
pub(super) fn span(shared: &Shared, space: &Space, pc: bool, pinned: &mut Layout) -> Span<f64> {
    let qd = pc && shared.options::<CasscfStep>().nroots > 1;
    let counts = functional(shared, space).counts;
    pinned.span(usize::from(qd) * fb_mcscf::nevpt2::qd::pc_effective_hamiltonian_host(&counts))
}
