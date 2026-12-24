//! Per-atom DFT grids on the host: PySCF's default scheme (Treutler-Ahlrichs
//! radial rule, Lebedev angular rules, NWChem pruning, levels 0 to 9) and
//! the Stratmann-Scuseria-Frisch partition with Treutler's radius
//! adjustment, PySCF's `gen_grid.stratmann` (or the original Becke one,
//! the reference), with each point's neighbour list and the partition's
//! nuclear derivatives through third order over those lists, fused into a
//! model functional's gradient, Hessian product and cubic; and on that grid
//! a real functional, an LDA, a GGA or a hybrid: the self-consistent
//! density-fitted Kohn-Sham energy, its gradient, polarizability and singlet
//! excitations, and its nuclear Hessian (README.md).
//!
//! Each module is its own file, so the milestone's issues never edit the
//! same one; `tests/data/` holds the PySCF goldens they compare against.

#![forbid(unsafe_code)]

/// The Lebedev angular rules.
pub mod lebedev;

/// The Treutler-Ahlrichs radial rule.
pub mod radial;

/// The Becke partition weights.
pub mod becke;

/// The spherically averaged SAD density of an atom, and its superposition.
pub mod density;

/// One element's pruned atomic grid, keyed by (Z, level).
pub mod atomic;

/// A molecule's grid: the atomic stamps placed and partitioned.
pub mod molecule;

/// The Becke weights' first nuclear derivatives.
pub mod becke_d1;

/// The Becke weights' second nuclear derivatives.
pub mod becke_d2;

/// The Becke weights' third nuclear derivatives.
pub mod becke_d3;

/// The Stratmann-Scuseria-Frisch pair factor and its derivatives through
/// the third.
pub mod ssf;

/// The grid response of a model functional: its gradient, Hessian and cubic.
pub mod response;

/// Each point's neighbour list under SSF, and the local derivatives' layout.
pub mod neighbours;

/// Exchange-correlation functionals at one point, and their first and second
/// partials.
pub mod xc;

/// Every AO of a placed basis at points, with its first to fourth
/// derivatives.
pub mod ao;

/// A closed-shell density, its gradient and σ at points from an AO density
/// matrix.
pub mod ks_density;

/// The exchange-correlation energy and Kohn-Sham matrix of an LDA, a GGA or
/// a hybrid's semilocal part at a fixed density matrix.
pub mod ks;

/// The exchange-correlation energy and both spins' Kohn-Sham matrices at
/// fixed spin-density matrices.
pub mod uks;

/// The self-consistent closed-shell Kohn-Sham energy, density-fitted, with
/// its nuclear gradient, Hessian and cubic and its static polarizability.
pub mod ks_scf;

/// The self-consistent open-shell Kohn-Sham energy, density-fitted.
pub mod uks_scf;

/// The nuclear gradient of an LDA's or a GGA's exchange-correlation energy
/// at a fixed density matrix, every grid-response term included.
pub mod ks_gradient;

/// The nuclear gradient of an LDA's or a GGA's exchange-correlation energy
/// at fixed spin-density matrices, every grid-response term included.
pub mod uks_gradient;

/// The exchange-correlation response matrix of a trial density at a fixed
/// ground-state density matrix.
pub mod ks_kernel;

/// The exchange-correlation response matrices of a pair of trial densities at
/// fixed ground-state spin-density matrices.
pub mod uks_kernel;

/// The nuclear Hessian of an LDA's or a GGA's exchange-correlation energy at
/// a fixed density matrix times a direction, every grid-response term
/// included.
pub mod ks_hessian;

/// The third nuclear derivative of an LDA's or a GGA's exchange-correlation
/// energy at a fixed density matrix contracted with two directions, every
/// grid-response term included.
pub mod ks_cubic;

/// The nuclear Hessian of an LDA's or a GGA's exchange-correlation energy at
/// fixed spin-density matrices times a direction, every grid-response term
/// included.
pub mod uks_hessian;

/// The nuclear derivative of an LDA's or a GGA's Kohn-Sham matrix at a fixed
/// density matrix, with the grid's whole response.
pub mod vxc_derivative;

/// The nuclear derivative of both spins' Kohn-Sham matrices at fixed
/// spin-density matrices, with the grid's whole response.
pub mod uks_vxc_derivative;

/// The singlet excitation energies of a converged Kohn-Sham SCF: TDA and
/// full TDDFT, dense over the occupied-virtual pairs.
pub mod ks_excitations;

/// The spin-conserving excitation energies of a converged open-shell
/// Kohn-Sham SCF: TDA and full TDDFT, dense over both spins' pairs.
pub mod uks_excitations;

/// Grimme's D3 dispersion energy with Becke-Johnson damping and its gradient,
/// of the nuclei alone.
pub mod dispersion;

/// The inputs of the unit tests, the ones `tests/` takes.
#[cfg(test)]
#[path = "../tests/common/fixed_density.rs"]
mod fixed_density;
