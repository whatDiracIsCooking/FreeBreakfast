//! The DF-CASSCF Hessian's body (`docs/casscf_hessian.md`, "Steps"), the
//! `casscf_df_hessian` step's pieces moved from `fb-steps`'
//! `casscf/hessian/` (#3661): a state average's root, its tenants and its
//! passes after the derivative's walk ([`RootSpans`], [`Root`]); and what
//! dynamic weights add to `casscf_hessian_response`'s terms, the mix's
//! columns, its roots' products and H′ and H″ ([`MixSpans`], [`Mix`],
//! #3790); where the derivative's runs write ([`Targets`] over the step's
//! [`HessianStacks`], [`Which`]) and the field's columns and connection
//! ([`FieldSpans`], [`Field`], [`stack_columns`], #3791); and the dynamic
//! weights' fold of each root's stacks, their combination and the mix's
//! RDMs ([`fold_run`], [`combine`], [`mix_rdms`], #3685); and
//! `casscf_hessian`'s host total, its parts, checks and dipole derivative
//! ([`total`](total()), [`dipole_derivative`], #3688). The step
//! declares the tenants in its `mem_budget`, carves its lease and calls
//! them in sequence.

#![forbid(unsafe_code)]

mod dynamic;
mod field;
mod mix;
mod root;
mod total;
mod walk;

pub use dynamic::{combine, fold_run, mix_rdms};
pub use field::{Field, FieldSpans, stack_columns};
pub use mix::{DYNAMIC_TERMS, Mix, MixSpans};
pub use root::{PointRdms, Root, RootSpans, matrices};
pub use total::{dipole_derivative, total};
pub use walk::{HessianStacks, Targets, Which};

/// gpu0, where the root's passes run and the mix's tenants sit.
const GPU0: usize = 0;
