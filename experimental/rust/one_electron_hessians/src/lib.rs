//! `one_electron_hessians`: the analytic second nuclear derivatives of the
//! one-electron tensors, the overlap S, the kinetic energy T, the nuclear
//! attraction V, the dipole and the quadrupole, and of the density-fitting
//! Coulomb metric `(P|Q)`, each contracted with a caller's matrix, on
//! rayon's threads. Plain Rust, no device.
//! `one_electron_gradients`, one order up.
//!
//! One function per tensor, each `3 n_atom × 3 n_atom` and symmetric,
//! times the tensor's components:
//!
//! | Function | Returns |
//! |---|---|
//! | [`overlap_hessian`] | `Σ M d²S/dR dR'` |
//! | [`kinetic_hessian`] | `Σ M d²T/dR dR'` |
//! | [`potential_hessian`] | `Σ M d²V/dR dR'`, the nuclei's own motion included |
//! | [`dipole_hessian`] | `Σ M d²μ_c/dR dR'`, 3 components, x, y, z |
//! | [`quadrupole_hessian`] | `Σ M d²Q_cd/dR dR'`, 6 components, xx, xy, xz, yy, yz, zz |
//! | [`metric_hessian`] | `Σ M d²(P\|Q)/dR dR'` over an aux basis |
//!
//! A tensor with `n` components has component `c` of the pair `(A k, B l)`
//! at `[((3 A + k) 3 n_atom + (3 B + l)) n + c]`.
//!
//! Every matrix is spherical, `nao_sphe²` column-major, and need not be
//! symmetric: each tensor is, so only `(M + Mᵀ) / 2` reaches it. The
//! basis is placed `primitive_normalized()`, as `fb-integrals-host`'s. The
//! moments are those of the position operator about a fixed origin, with
//! no charge, and the quadrupole is the plain second moment.
//!
//! **The Gaussian rule, twice.** A primitive's axis factor differentiates
//! by its own centre into the factors one power up and one down
//! (`shell::by_centre`), so a second derivative reads two powers up on
//! the bra, two on the ket, or one on each. The shell loop, the Cartesian
//! block of the matrix and the rayon fold are `one_electron_gradients`'s:
//! `src/shell.rs` and `src/hermite.rs` are symlinks to its files. The
//! metric needs no such rule: its Hermite Gaussians differentiate into
//! the next ones up (`metric`).

// The linked files carry what only their own crates read.
#[allow(dead_code)]
mod boys;
mod hermite;
mod kinetic;
mod metric;
mod multipole;
mod overlap;
mod potential;
mod second;
#[allow(dead_code)]
mod shell;

pub use kinetic::kinetic_hessian;
pub use metric::metric_hessian;
pub use multipole::{dipole_hessian, moments_hessian, quadrupole_hessian};
pub use overlap::overlap_hessian;
pub use potential::potential_hessian;
