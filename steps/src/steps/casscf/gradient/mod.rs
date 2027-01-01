//! The DF-CASSCF gradient and coupling after `casscf`
//! (`docs/casscf_gradient.md`, "Steps"): the CASSCF's own impls of the
//! gradient's property steps (`docs/derivatives.md`, "What a method
//! implements with its own body"), `DfGradient<Casscf>` ([`df`]), the
//! densities at the solution and the [`EriManager`]'s one derivative
//! pass, and `Gradient<Casscf>` ([`sum`]), the metric's term and the sum
//! of the one-electron terms `OneElectronGradient<Casscf>` takes at
//! `Densities<Casscf>`' D and W. `[casscf]` with `[gradient]` plans the
//! four after `casscf`, and not the DF-RHF gradient's. NEVPT2's gradient
//! is the same four behind `nevpt2_response`, CASPT2's behind
//! `caspt2_response`. `[casscf]` with `[nac]`
//! plans `casscf_response`, `df_gradient` and `Nac<Casscf>` ([`nac`]): the
//! two shared steps build the coupling's numerator in place of a root's
//! functional, by the plan ([`nac`]'s `[nac] states`), not by a key of
//! their own. Every term and the sum are `n_atom × 3` at `3 A + k` in
//! hartree/bohr, in the atoms' order.
//!
//! **Their files** (`docs/step_files.md`, "Files"), each step's one
//! declared list, written from its `Output` at the step's end when it
//! writes and read into the same `Output` by its load in place of the
//! work; each module lists its own. The tables are the properties',
//! `[df_gradient]` and `[gradient]`, and a load beside `[gradient] terms`
//! is refused at setup.
//!
//! [`EriManager`]: crate::EriManager

pub(in crate::steps) mod combined;
mod coupled;
mod coupling;
pub(crate) mod df;
mod dynamic;
mod files;
pub(crate) mod nac;
pub(in crate::steps) mod passes;
pub(in crate::steps) mod record;
pub(crate) mod response;
pub(in crate::steps) mod shared;
pub(crate) mod sum;
pub(in crate::steps) mod tenants;

pub(in crate::steps) use files::root;

/// Switches a test build's pass, for the crate's own device case alone
/// (feature `test-support`, `qd_nevpt2_shared_pass_device.rs`).
///
/// When set, `DfGradient<Casscf>` takes beside `nevpt2_response` one
/// `with_adjoint` pass an adjoint in place of their one shared
/// `with_adjoints` pass, the comparison's other side. Without the feature it
/// does not exist and the pass is always shared.
#[cfg(feature = "test-support")]
pub static PASS_AN_ADJOINT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Sets the orbital rows of `DfGradient<Casscf>`'s stores and partner that
/// its claim on gpu0 asks for beside `nevpt2_response`, for the crate's own
/// tests alone (feature `test-support`).
///
/// The values are `usize::MAX`, the default, every row; 0 none, the stores
/// all on the host; fewer, the pass cut at that row. Without the feature it
/// does not exist and the claim asks for every row.
#[cfg(feature = "test-support")]
pub static STORE_ROWS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);
pub(in crate::steps::casscf) use tenants::{pass_store_len, space_of};

/// The five terms by name, in the order `Gradient<Casscf>`'s
/// [`GradientOutput::terms`](crate::GradientOutput::terms) holds them:
/// `gradient.json`'s keys under `[gradient] terms`, and PySCF's
/// `df.grad.casscf` split as `casscf_gradient.json` records it.
pub(crate) const TERMS: [&str; 5] = [
    "kinetic",
    "potential",
    "overlap",
    "two_electron",
    "nuclear_repulsion",
];
