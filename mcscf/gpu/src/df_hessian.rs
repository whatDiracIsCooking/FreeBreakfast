//! The DF-CASSCF Hessian's body (`docs/casscf_hessian.md`, "Steps"), the
//! `casscf_df_hessian` step's pieces moved from `fb-steps`'
//! `casscf/hessian/` (#3661): a state average's root, its tenants and its
//! passes after the derivative's walk ([`RootSpans`], [`Root`]); and what
//! dynamic weights add to `casscf_hessian_response`'s terms, the mix's
//! columns, its roots' products and H′ and H″ ([`MixSpans`], [`Mix`],
//! #3790). The step
//! declares the tenants in its `mem_budget`, carves its lease and calls
//! them in sequence.

#![forbid(unsafe_code)]

mod mix;
mod root;

pub use mix::{DYNAMIC_TERMS, Mix, MixSpans};
pub use root::{PointRdms, Root, RootSpans, matrices};

/// gpu0, where the root's passes run and the mix's tenants sit.
const GPU0: usize = 0;
