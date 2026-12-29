//! What `fb-mcscf`'s tests share. The neutral part, which names neither
//! `fb_mcscf::nevpt2` nor `fb_mcscf::caspt2`: `fb_mcscf::testing`'s
//! helpers under their names there, its finite-difference references at
//! this package's name ([`fd`]), the manager's locks
//! ([`lock_eri_and_every_gpu`]), and the NEVPT2 Hessian's carried
//! references, files alone ([`nevpt2_hessian`]). The NEVPT2 and CASPT2
//! tests' own, each a module declared below: the water point's NEVPT2 side
//! ([`nevpt2_water`]), the physical tangents at a carried golden's point
//! ([`nevpt2_reference_point`]), the NEVPT2 Lagrangian's point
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
    Carved, Tables, corrected, kappa_of, pass, pyscf_rows, reference_point, rotated, singlet,
    spin_square, water,
};

pub mod nevpt2_hessian;

// The NEVPT2 and CASPT2 tests' own: nothing else in this file, and no test
// file that stays with `fb-mcscf`, uses one of these six.
pub mod nevpt2_cubic;
pub mod nevpt2_reference_point;
pub mod nevpt2_water;
pub mod point_casscf_hessian;
pub mod point_lagrangian;
pub mod qd_point;

/// `fb_mcscf::testing::fd` with the functions that name the writing
/// command taken at this package, the one the test binary is built in.
pub mod fd {
    use std::collections::BTreeMap;

    pub use fb_mcscf::testing::fd::*;

    const PACKAGE: &str = env!("CARGO_PKG_NAME");

    /// `fb_mcscf::testing::fd::command` for this package.
    pub fn command(test: &str) -> String {
        fb_mcscf::testing::fd::command(PACKAGE, test)
    }

    /// `fb_mcscf::testing::fd::read` for this package.
    pub fn read(test: &str, taken: &Taken, key: &str) -> Case {
        fb_mcscf::testing::fd::read(PACKAGE, test, taken, key)
    }

    /// `fb_mcscf::testing::fd::guard` for this package.
    pub fn guard(test: &str, reference: &Case, got: &[f64], bar: f64) -> f64 {
        fb_mcscf::testing::fd::guard(PACKAGE, test, reference, got, bar)
    }

    /// `fb_mcscf::testing::fd::guard_each` for this package.
    pub fn guard_each(test: &str, reference: &Case, got: &[f64], bars: &[f64]) -> f64 {
        fb_mcscf::testing::fd::guard_each(PACKAGE, test, reference, got, bars)
    }

    /// `fb_mcscf::testing::fd::write` for this package.
    pub fn write(test: &str, taken: &Taken, cases: &BTreeMap<String, Case>) {
        fb_mcscf::testing::fd::write(PACKAGE, test, taken, cases);
    }
}

/// The manager's lock and every GPU's.
pub fn lock_eri_and_every_gpu(budget: &Budget<'_>) {
    budget.locks(
        std::iter::once(LockId::Manager(ManagerId::Eri)).chain((0..budget.gpus()).map(LockId::Gpu)),
    );
}
