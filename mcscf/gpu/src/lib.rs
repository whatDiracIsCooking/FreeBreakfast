//! The CASSCF's orbital side on one GPU's guard, gpu0's in a run, from
//! plain device arrays: the packed
//! order of the non-redundant orbital pairs, pack and unpack between it
//! and the full `nmo × nmo` matrix ([`orbital_pairs`]), and the rotation
//! `exp(κ)` of a full real antisymmetric κ ([`rotation`]). The orbitals
//! are rotated as `C exp(κ)`, κ unpacked from the step the optimiser takes
//! over the pairs.
//!
//! **It knows nothing of a basis, the CI or a step**: it takes device
//! slices and the dimensions of the three spaces, and allocates nothing.
//! **One crate, not a module of a neighbour** (`docs/testing.md`,
//! "Selection: the workspace graph is the selection graph"): it links,
//! through `fb-core-gpu`, where `fb-core` beside it does not, and
//! `fb-orbital-opt`, the SCF's optimiser, which it shares no code with,
//! has a different set of dependents (`fb-scf`).

#![forbid(unsafe_code)]

pub mod orbital_pairs;
pub mod rotation;

use fb_core_gpu::device::{wwr_blas_operation, wwr_blas_side_mode};

/// BLAS's untransposed operand.
const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
/// BLAS's transposed operand.
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
/// `dgmm`'s diagonal on the right: `A diag(x)`.
const RIGHT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_RIGHT;
