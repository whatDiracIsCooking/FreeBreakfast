//! Runs the einsum and the intermediates written in it backwards, for both
//! theories' reverse walks.
//!
//! - `einsum_bars`: one term's adjoint, under "The einsum's adjoint".
//! - `sweep`: a class's intermediates backwards, row by row of their
//!   tables.
//! - `helpers`: the parts, offsets and extents the reverse walks share.

mod einsum_bars;
mod helpers;
mod sweep;

pub(crate) use einsum_bars::{
    einsum_adjoint, einsum_adjoint_scratch, swapped, term_adjoint, term_adjoint_scratch,
};
pub(crate) use helpers::{dispatch, offsets, whole_mut};
pub(crate) use sweep::{builds_adjoint, rows_adjoint_scratch};
