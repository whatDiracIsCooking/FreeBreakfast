//! The CASSCF's orbital side on one GPU's guard, gpu0's in a run: the
//! packed order of the non-redundant orbital pairs, pack and unpack
//! between it and the full `nmo × nmo` matrix ([`orbital_pairs`]), the
//! rotation `exp(κ)` of a full real antisymmetric κ ([`rotation`]), and
//! the energy, the Fock matrices and the orbital gradient at fixed
//! orbitals and RDMs ([`fock`]), whose one J/K pass is the SCF's
//! `EriManager`'s, and the orbital Hessian at fixed CI, its product a
//! `fb_recipes::LinearOperator` with a J/K pass a column ([`hessian`]),
//! and the orbital Hessian with the CI relaxed, H's product plus the CI's
//! response through `fb-ci`'s sigma and RDMs ([`relaxed_hessian`]); and
//! the two-step, state-averaged CASSCF loop over them ([`solve`]), its
//! step `fb-orbital-opt`'s TRAH over the CI-relaxed Hessian; and one
//! root's Lagrange multipliers over that Hessian, the Z-vector
//! ([`zvector`]). The orbitals are rotated as `C exp(κ)`, κ unpacked from
//! the step TRAH takes over the pairs.
//!
//! **It knows nothing of a step of the run's graph**: it takes device
//! slices, the dimensions of the three spaces and, for the Fock, the
//! manager and its active-space integrals, and for the relaxed Hessian
//! and the loop the CI's sigmas, string sets and roots, and allocates
//! nothing: its scratch is the caller's lease, laid out in `mem_budget`.
//! **One crate, not a module of a neighbour** (`docs/testing.md`,
//! "Selection: the workspace graph is the selection graph"): it links,
//! through `fb-core-gpu`, where `fb-core` beside it does not, and
//! `fb-orbital-opt`, the SCF's optimiser, which it shares no code with,
//! has a different set of dependents (`fb-scf`).

#![forbid(unsafe_code)]

pub mod fock;
pub mod gradient;
pub mod hessian;
pub mod orbital_pairs;
pub mod relaxed_hessian;
pub mod rotation;
pub mod solve;
pub mod zvector;

use fb_core_gpu::device::{wwr_blas_operation, wwr_blas_side_mode};

/// BLAS's untransposed operand.
const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
/// BLAS's transposed operand.
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
/// `dgmm`'s diagonal on the right: `A diag(x)`.
const RIGHT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_RIGHT;
