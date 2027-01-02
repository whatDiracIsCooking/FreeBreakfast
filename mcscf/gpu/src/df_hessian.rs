//! Holds the DF-CASSCF Hessian's body (`docs/casscf_hessian.md`, "Steps"),
//! the pieces of the CASSCF's `df_hessian` step.
//!
//! They are a state average's root, its tenants and its passes after the
//! derivative's walk ([`RootSpans`], [`Root`]); and what dynamic weights add
//! to `casscf_hessian_response`'s terms, the mix's columns, its roots'
//! products and H′ and H″ ([`MixSpans`], [`Mix`]); where the derivative's
//! runs write ([`Targets`] over the step's [`HessianStacks`], [`Which`]) and
//! the field's columns and connection ([`FieldSpans`], [`Field`],
//! [`stack_columns`]); and the dynamic weights' fold of each root's stacks,
//! their combination and the mix's RDMs ([`fold_run`], [`combine`],
//! [`mix_rdms`]); in `casscf_hessian_response` a state average's root past
//! the CP columns, its four response terms and its field block ([`SaSpans`],
//! [`Sa`], [`FIELD_TERMS`]); with dynamic weights its CP solve's Woodbury
//! term from λ₀^x and each root's g_s·λ^x ([`WoodburySpans`], [`Woodbury`],
//! [`g_lambda`]); with dynamic weights each root's path Hessian and its ε
//! derivatives, the cubic's per-root scalars, from its root terms along
//! given columns ([`root_path`], [`path_hessian`]); and `Hessian<Casscf>`'s
//! host total, its parts, checks and dipole derivative ([`total`](total()),
//! [`dipole_derivative`]). The step declares the tenants in its
//! `mem_budget`, carves its lease and calls them in sequence.

#![forbid(unsafe_code)]

mod body;
mod cp;
mod dynamic;
mod field;
mod mix;
mod path;
mod root;
mod sa;
mod total;
mod walk;
mod woodbury;

pub use body::{
    BodyInputs, BodyOut, BodySpans, BodyTenants, FirstDerivatives, ResponseZ, ZetaOut, body,
    body_with_zeta,
};
pub use cp::{
    CpInputs, CpOutput, CpRun, CpStacks, CpTenants, CpZ, cp_columns, cp_layout, cp_pair_columns,
    cp_response, cp_response_with,
};
pub(crate) use cp::{Cubic, Mode, cp_pass};
pub use dynamic::{combine, fold_run, mix_rdms};
pub use field::{Field, FieldAt, FieldSpans, FieldWalk, stack_columns};
pub use mix::{DYNAMIC_TERMS, Mix, MixSpans};
pub use path::{path_hessian, root_path};
pub use root::{
    PassInputs, PointRdms, PointsScratch, Root, RootAt, RootShape, RootSpans, RootWalk, SetsAt,
    matrices,
};
pub use sa::{
    ColumnBlock, ColumnBlockSpans, FIELD_TERMS, OperatorAt, OperatorTerms, RootColumns, RotationAt,
    Sa, SaShape, SaSpans,
};
pub use total::{dipole_derivative, total};
pub use walk::{HessianStacks, Targets, Which};
pub use woodbury::{Woodbury, WoodburySpans, g_lambda};

/// gpu0, where the root's passes run and the mix's tenants sit.
const GPU0: usize = 0;
