//! The DF-CASSCF Hessian's body (`docs/casscf_hessian.md`, "Steps"), the
//! `casscf_df_hessian` step's pieces moved from `fb-steps`'
//! `casscf/hessian/` (#3661): a state average's root, its tenants and its
//! passes after the derivative's walk ([`RootSpans`], [`Root`]). The step
//! declares the tenants in its `mem_budget`, carves its lease and calls
//! them in sequence.

#![forbid(unsafe_code)]

mod root;

pub use root::{PointRdms, Root, RootSpans, matrices};

/// gpu0, where the root's passes run.
const GPU0: usize = 0;
