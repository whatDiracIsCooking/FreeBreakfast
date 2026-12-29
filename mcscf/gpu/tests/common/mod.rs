//! What `fb-mcscf`'s tests share: `fb_mcscf::testing`'s helpers, under
//! their names there, and the NEVPT2 and CASPT2 tests' own: the manager's
//! locks ([`lock_eri_and_every_gpu`]), the NEVPT2 Hessian's carried references
//! ([`nevpt2_hessian`]), the NEVPT2 Lagrangian's point
//! ([`point_lagrangian`]), E_cas's one-root Hessian at the reference point
//! ([`point_casscf_hessian`]), the QD-NEVPT2 couplings' points
//! ([`qd_point`]), and the NEVPT2 cubic's physical-point harness
//! ([`nevpt2_cubic`]).

#![allow(
    dead_code,
    unused_imports,
    reason = "each test binary uses its own part of the shared helpers"
)]
#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_core_gpu::budget::{Budget, LockId, ManagerId};
pub use fb_mcscf::testing::{
    Carved, Tables, corrected, fd, kappa_of, pass, pyscf_rows, reference_point, rotated, singlet,
    spin_square, water,
};

pub mod nevpt2_cubic;
pub mod nevpt2_hessian;
pub mod point_casscf_hessian;
pub mod point_lagrangian;
pub mod qd_point;

/// The manager's lock and every GPU's.
pub fn lock_eri_and_every_gpu(budget: &Budget<'_>) {
    budget.locks(
        std::iter::once(LockId::Manager(ManagerId::Eri)).chain((0..budget.gpus()).map(LockId::Gpu)),
    );
}
