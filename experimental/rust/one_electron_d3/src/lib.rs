//! `one_electron_d3`: the analytic third nuclear derivatives of the
//! one-electron tensors, the overlap S, the kinetic energy T, the nuclear
//! attraction V, the dipole and the quadrupole, each contracted with a
//! caller's matrix, on rayon's threads. Plain Rust, no device.
//! `one_electron_hessians`, one order up.
//!
//! One function per tensor, each `(3 n_atom)³` and symmetric under every
//! exchange of its three coordinates, times the tensor's components:
//!
//! | Function | Returns |
//! |---|---|
//! | [`overlap_third`] | `Σ M d³S/dR dR' dR''` |
//! | [`kinetic_third`] | `Σ M d³T/dR dR' dR''` |
//! | [`potential_third`] | `Σ M d³V/dR dR' dR''`, the nuclei's own motion included |
//! | [`dipole_third`] | `Σ M d³μ_c/dR dR' dR''`, 3 components, x, y, z |
//! | [`quadrupole_third`] | `Σ M d³Q_cd/dR dR' dR''`, 6 components, xx, xy, xz, yy, yz, zz |
//!
//! A tensor with `n` components has component `c` of the triple
//! `(A k, B l, C m)` at
//! `[(((3 A + k) 3 n_atom + (3 B + l)) 3 n_atom + (3 C + m)) n + c]`.
//!
//! Every matrix is spherical, `nao_sphe²` column-major, and need not be
//! symmetric: each tensor is, so only `(M + Mᵀ) / 2` reaches it. The
//! basis is placed `primitive_normalized()`, as `fb-integrals-host`'s. The
//! moments are those of the position operator about a fixed origin, with
//! no charge, and the quadrupole is the plain second moment.
//!
//! **The Gaussian rule, three times.** A primitive's axis factor
//! differentiates by its own centre into the factors one power up and one
//! down (`shell::by_centre`), so a third derivative reads up to three
//! powers up on the bra, on the ket, or split between them. The shells
//! and the Cartesian block of the matrix are `one_electron_gradients`'s:
//! `src/shell.rs` and `src/hermite.rs` are symlinks to its files.

// The linked files carry what only their own crates read.
#[allow(dead_code)]
mod boys;
mod hermite;
mod kinetic;
mod multipole;
mod overlap;
mod potential;
#[allow(dead_code)]
mod shell;
mod third;

pub use kinetic::kinetic_third;
pub use multipole::{dipole_third, moments_third, quadrupole_third};
pub use overlap::overlap_third;
pub use potential::potential_third;
