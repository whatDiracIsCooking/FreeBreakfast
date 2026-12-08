//! The orbitals' second-order and direct optimisation on gpu0: geometric
//! direct minimisation ([`gdm`]), its rotation `C = C_ref exp(K)`, its
//! pseudo-canonical frame, its L-BFGS history and its line search, and
//! `[scf] algorithm` ([`gdm::Algorithm`]), which selects it or the
//! trust-region augmented Hessian ([`trah`]); and `[scf]
//! follow_instability`'s Davidson for the orbital Hessian's lowest pairs
//! ([`follow`]), with the start and block the stability check shares. The
//! SCF's loop in `fb-scf` drives them turn by turn, with the energy, the
//! Fock matrix and the orbitals of its own J/K pass, and hands TRAH and
//! the follow the orbital Hessian's product as a
//! [`LinearOperator`](fb_recipes::LinearOperator); this crate runs no J/K
//! pass and knows nothing of the loop, the bus or a step.
//!
//! **One crate, not a module of `fb-scf`** (`docs/testing.md`,
//! "Selection: the workspace graph is the selection graph"): its link
//! footprint differs, since `fb-scf` reaches the integral kernel library
//! through `fb-integrals` and this crate does not. So it never depends on
//! `fb-integrals`, by any edge (`docs/design.md`, "What it depends on, and
//! what depends on it").

#![forbid(unsafe_code)]

pub mod follow;
pub mod gdm;
pub mod trah;

use fb_core_gpu::device::{wwr_blas_operation, wwr_blas_side_mode};

/// A pair `ε_a − ε_i` at or under this is left unscaled by the
/// preconditioner `(ε_a − ε_i)⁻¹`: above an aufbau RHF's gap it guards
/// only a non-aufbau one (`cpp-final:src/response/cphf`'s
/// `kCphfDenominatorFloor`).
pub const DENOMINATOR_FLOOR: f64 = 1e-8;

/// The GPU the minimisation runs on: the loop's privileged one.
const GPU0: usize = 0;

/// BLAS's untransposed operand.
const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
/// BLAS's transposed operand.
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
/// `dgmm`'s diagonal on the left: `diag(x) A`.
const LEFT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT;
/// `dgmm`'s diagonal on the right: `A diag(x)`.
const RIGHT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_RIGHT;
