//! The DF-CASSCF gradient and coupling after `casscf`
//! (`docs/casscf_gradient.md`, "Steps"): `casscf_df_gradient` ([`df`]),
//! the densities at the solution and the [`EriManager`]'s one derivative
//! pass, and `casscf_gradient` ([`sum`]), the host's one-electron and
//! metric terms and their sum. `[casscf]` with `[gradient]` plans the two
//! after `casscf`, and not the DF-RHF gradient's steps. `[casscf]` with
//! `[nac]` plans `casscf_response`, `casscf_df_gradient` and `casscf_nac`
//! ([`nac`]): the two shared steps build the coupling's numerator in place
//! of a root's functional, by the plan ([`nac`]'s `[nac] states`), not by
//! a key of their own. Every term and the sum are `n_atom × 3` at `3 A +
//! k` in hartree/bohr, in the atoms' order.
//!
//! **Their files** (`docs/step_files.md`, "Files"), each step's one
//! declared list, written from its `Output` at the step's end when it
//! writes and read into the same `Output` by its load in place of the
//! work; each module lists its own. `[gradient]` gives `terms` alone:
//! the files are each step's own table's, `[casscf_df_gradient]` and
//! `[casscf_gradient]`, as the DF-MP2 gradient's are, and a load beside
//! `[gradient] terms` is refused at setup.
//!
//! [`EriManager`]: crate::EriManager

mod coupling;
pub mod df;
mod dynamic;
mod files;
pub mod nac;
mod passes;
pub mod response;
pub mod sum;
mod tenants;

pub(in crate::steps::casscf) use files::root;
pub(in crate::steps::casscf) use tenants::{pass_store_len, space_of};

/// The five terms by name, in the order
/// [`CasscfGradientOutput::terms`](sum::CasscfGradientOutput::terms) holds
/// them: `gradient.json`'s keys under `[gradient] terms`, and PySCF's
/// `df.grad.casscf` split as `casscf_gradient.json` records it.
pub(crate) const TERMS: [&str; 5] = [
    "kinetic",
    "potential",
    "overlap",
    "two_electron",
    "nuclear_repulsion",
];
