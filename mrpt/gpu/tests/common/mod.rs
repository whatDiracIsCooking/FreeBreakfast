//! What `fb-mrpt`'s tests share: `fb_mcscf::testing`'s helpers under
//! their names there, its finite-difference references at this package's
//! name ([`fd`]), the fixtures' directories ([`data_dir`], [`mcscf_data_dir`],
//! [`fixture`]), the manager's
//! locks ([`lock_eri_and_every_gpu`]), the water point's NEVPT2 side
//! ([`nevpt2_water`]), the physical tangents at a carried golden's point
//! ([`nevpt2_reference_point`]), the NEVPT2 Lagrangian's point
//! ([`point_lagrangian`]), E_cas's one-root Hessian at the reference point
//! ([`point_casscf_hessian`]), the QD-NEVPT2 couplings' points
//! ([`qd_point`]), the NEVPT2 cubic's physical-point harness
//! ([`nevpt2_cubic`]), and the CASPT2 gradient's converged CASSCF points
//! with the entry from a Lagrangian to a nuclear gradient
//! ([`caspt2_point`]) and the references of the multistate Lagrangians'
//! stationarity there ([`caspt2_stationarity`]).

#![expect(
    dead_code,
    unused_imports,
    reason = "each test binary uses its own part of the shared helpers"
)]
#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_core_gpu::budget::{Budget, LockId, ManagerId};
pub(crate) use fb_integrals::df_eri::PassSize;
pub(crate) use fb_mcscf::testing::{
    Carved, Tables, corrected, kappa_of, pass, pyscf_rows, reference_point, rotated, singlet,
    spin_square, water,
};

pub(crate) mod caspt2_point;
pub(crate) mod caspt2_stationarity;
// `fb-mcscf`'s dynamic-weights plan, a source file of its device binary
// that cases here are built on too ([`nevpt2_cubic::qd::dynamic_side`]):
// no crate holds it, so each binary compiles it, over its own `common`.
#[path = "../../../../mcscf/gpu/tests/device/casscf_dw_plan.rs"]
pub(crate) mod casscf_dw_plan;
pub(crate) mod nevpt2_cubic;
pub(crate) mod nevpt2_reference_point;
pub(crate) mod nevpt2_water;
pub(crate) mod point_casscf_hessian;
pub(crate) mod point_lagrangian;
pub(crate) mod qd_point;

/// This package's committed fixtures, its `tests/data`: the ones no case
/// of `fb-mcscf` reads.
pub(crate) fn data_dir() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

/// `fb-mcscf`'s committed fixtures, its `tests/data`: the ones its cases
/// and its `testing` helpers read too.
pub(crate) fn mcscf_data_dir() -> std::path::PathBuf {
    fb_mcscf::testing::data_dir()
}

/// `path`, as a reader of both kinds names it from `tests/data`, under the
/// directory that holds its first component: [`data_dir`] if it is there,
/// else [`mcscf_data_dir`]. For the readers a case hands a directory's name
/// (`nevpt2_reference`'s `json` and `npy`, a CASPT2 case's `dir`); a site
/// that names its directory itself calls the one it means.
pub(crate) fn fixture(path: &str) -> std::path::PathBuf {
    let first = path.split('/').next().unwrap_or(path);
    let own = data_dir();
    if own.join(first).exists() {
        own.join(path)
    } else {
        mcscf_data_dir().join(path)
    }
}

/// `fb_mcscf::testing::fd` with the functions that name the writing
/// command taken at this package, the one the test binary is built in.
pub(crate) mod fd {
    use std::collections::BTreeMap;

    pub(crate) use fb_mcscf::testing::fd::*;

    const PACKAGE: &str = env!("CARGO_PKG_NAME");

    /// `fb_mcscf::testing::fd::command` for this package.
    pub(crate) fn command(test: &str) -> String {
        fb_mcscf::testing::fd::command(PACKAGE, test)
    }

    /// `fb_mcscf::testing::fd::read` for this package.
    pub(crate) fn read(test: &str, taken: &Taken, key: &str) -> Case {
        fb_mcscf::testing::fd::read(PACKAGE, &super::data_dir(), test, taken, key)
    }

    /// `fb_mcscf::testing::fd::guard` for this package.
    pub(crate) fn guard(test: &str, reference: &Case, got: &[f64], bar: f64) -> f64 {
        fb_mcscf::testing::fd::guard(PACKAGE, test, reference, got, bar)
    }

    /// `fb_mcscf::testing::fd::guard_each` for this package.
    pub(crate) fn guard_each(test: &str, reference: &Case, got: &[f64], bars: &[f64]) -> f64 {
        fb_mcscf::testing::fd::guard_each(PACKAGE, test, reference, got, bars)
    }

    /// `fb_mcscf::testing::fd::write` for this package.
    pub(crate) fn write(test: &str, taken: &Taken, cases: &BTreeMap<String, Case>) {
        fb_mcscf::testing::fd::write(PACKAGE, &super::data_dir(), test, taken, cases);
    }
}

/// The manager's lock and every GPU's.
pub(crate) fn lock_eri_and_every_gpu(budget: &Budget<'_>) {
    budget.locks(
        std::iter::once(LockId::Manager(ManagerId::Eri)).chain((0..budget.gpus()).map(LockId::Gpu)),
    );
}
