//! DIIS on the GPU: the cursor and ring an SCF loop extrapolates its Fock
//! matrix over, and the solves over the ring's history. [`DiisRing`] holds
//! the pairs, [`Diis`] the cursor over them, and a solve is a function of
//! the ring's Gram, not a type of its own: [`diis_solve`], the bordered
//! coefficient solve, and [`ediis_solve`], the EDIIS solve and its blend
//! with the CDIIS coefficients, both launches of the recipes library kept
//! in the crate's `launch` module (`docs/programming_model.md`,
//! "Capabilities are enforced by lints").
//!
//! | C++ (`cpp-final:src/recipes/diis`, `cpp-final:src/scf`) | Here |
//! |---|---|
//! | `diis_solve(stream, m, ld, newest, gram, coeff, singular_out)`, `kDiisSolveMaxDim` | [`fb_diis_solve`](crate::fb_diis_solve), the C++ doc comment's bounds and null pointers refused; [`FB_DIIS_SOLVE_MAX_DIM`]; the safe call is [`diis_solve`] |
//! | the SCF driver's DIIS history and its extrapolation | [`Diis`], the host cursor, and [`DiisRing`], the device ring of a step's scratch, whose [`DiisRing::extrapolate`] is one turn's step |
//! | nothing: the C++ SCF had CDIIS alone | [`fb_ediis_solve`](crate::fb_ediis_solve) and [`FB_EDIIS_SOLVE_MAX_HISTORY`], the EDIIS solve and its blend with the CDIIS coefficients; the safe call is [`ediis_solve`], [`EnergyRing`] the ring's half it solves over, and [`Spins`] what a turn files in it, a closed shell's D or an open shell's spin densities and Fock matrices |

#![forbid(unsafe_code)]

mod ring;

pub use crate::bindings::{FB_DIIS_SOLVE_MAX_DIM, FB_EDIIS_SOLVE_MAX_HISTORY};
pub use crate::launch::diis::{diis_solve, ediis_solve};
pub use ring::{Diis, DiisRing, DiisTurn, EnergyRing, Spins};
