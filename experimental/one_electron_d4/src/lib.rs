//! `one_electron_d4`: the analytic fourth nuclear derivatives of the
//! one-electron tensors, the overlap S, the kinetic energy T, the nuclear
//! attraction V, the dipole and the quadrupole, each contracted with a
//! caller's matrix, on rayon's threads. Plain Rust, no device.
//! `one_electron_d3`, one order up.
//!
//! One function per tensor, each `(3 n_atom)⁴` and symmetric under every
//! exchange of its four coordinates, times the tensor's components:
//!
//! | Function | Returns |
//! |---|---|
//! | [`overlap_fourth`] | `Σ M d⁴S/dR dR' dR'' dR'''` |
//! | [`kinetic_fourth`] | `Σ M d⁴T/dR dR' dR'' dR'''` |
//! | [`potential_fourth`] | `Σ M d⁴V/dR dR' dR'' dR'''`, the nuclei's own motion included |
//! | [`dipole_fourth`] | `Σ M d⁴μ_c/dR dR' dR'' dR'''`, 3 components, x, y, z |
//! | [`quadrupole_fourth`] | `Σ M d⁴Q_cd/dR dR' dR'' dR'''`, 6 components, xx, xy, xz, yy, yz, zz |
//!
//! With `r = 3 atom + axis` for each of the four coordinates and `N = 3
//! n_atom`, a tensor with `nc` components has component `c` at
//! `[(((r1 N + r2) N + r3) N + r4) nc + c]`.
//!
//! Every matrix is spherical, `nao_sphe²` column-major, and need not be
//! symmetric: each tensor is, so only `(M + Mᵀ) / 2` reaches it. The
//! basis is placed `primitive_normalized()`, as `fb-integrals-host`'s. The
//! moments are those of the position operator about a fixed origin, with
//! no charge, and the quadrupole is the plain second moment.
//!
//! **The Gaussian rule, four times.** A primitive's axis factor
//! differentiates by its own centre into the factors one power up and one
//! down (`shell::by_centre`), so a fourth derivative reads up to four
//! powers up on the bra, on the ket, or split between them. The shells
//! and the Cartesian block of the matrix are `one_electron_gradients`'s:
//! `src/shell.rs` and `src/hermite.rs` are symlinks to its files.

// The linked files carry what only their own crates read.
#[allow(dead_code)]
mod boys;
mod fourth;
mod hermite;
mod kinetic;
mod multipole;
mod overlap;
mod potential;
#[allow(dead_code)]
mod shell;

pub use kinetic::kinetic_fourth;
pub use multipole::{dipole_fourth, moments_fourth, quadrupole_fourth};
pub use overlap::overlap_fourth;
pub use potential::potential_fourth;
