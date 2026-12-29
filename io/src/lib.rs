//! `cpp-final:src/io`: the tree's file formats and compiled-in data, one
//! module per C++ module. Host code that links nothing.
//!
//! | Module | What it reads or writes |
//! |---|---|
//! | [`xyz`] | an XYZ geometry, in Angstrom, read into a `Molecule` in bohr |
//! | [`npy`] | NumPy's `.npy` format, float64 held column-major, both directions |
//! | [`molden`] | a molecule's atoms, its spherical basis and a set of orbitals as Molden text, write-only |
//! | [`basis`] | the BSE JSON reader, and the compiled-in sets of `data/basis/` and `data/aux_basis/` by name |
//! | [`sad`] | the SAD stamps of `data/sad/` compiled in, found by basis-set name and atomic number |
//!
//! Each item has one path, through its module (`fb_io::basis::resolve_basis`);
//! nothing is re-exported at the root.

#![forbid(unsafe_code)]
#![expect(
    clippy::cast_sign_loss,
    reason = "style milestone: casts not yet converted"
)]

pub mod basis;
pub mod molden;
pub mod npy;
pub mod sad;
pub mod xyz;
