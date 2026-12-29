//! What `fb-mcscf`'s tests share, none of it naming a perturbation theory
//! of `fb-mrpt`: `fb_mcscf::testing`'s helpers under their names there,
//! its finite-difference references at this package's name ([`fd`]), the
//! manager's locks ([`lock_eri_and_every_gpu`]), and the NEVPT2 Hessian's
//! carried references, files alone ([`nevpt2_hessian`]).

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
        fb_mcscf::testing::fd::read(PACKAGE, &fb_mcscf::testing::data_dir(), test, taken, key)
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
        fb_mcscf::testing::fd::write(PACKAGE, &fb_mcscf::testing::data_dir(), test, taken, cases);
    }
}

/// The manager's lock and every GPU's.
pub fn lock_eri_and_every_gpu(budget: &Budget<'_>) {
    budget.locks(
        std::iter::once(LockId::Manager(ManagerId::Eri)).chain((0..budget.gpus()).map(LockId::Gpu)),
    );
}
