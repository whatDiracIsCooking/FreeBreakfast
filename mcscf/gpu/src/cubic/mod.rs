//! The CASSCF cubic force constants' passes, the third derivative of the
//! CASSCF energy along the nuclear coordinates (`docs/casscf_cubic.md`,
//! "The equations"): each tensor `(3 n_atom)³` in hartree/bohr³ at
//! `(x 3 n_atom + y) 3 n_atom + z`, `x = 3 A + k`, the DF-RHF cubic's
//! layout.
//!
//! - [`explicit`]: the third-derivative integrals at a gradient's fixed
//!   densities and fitted store, `⟨I^(xyz), d⟩`.

#![forbid(unsafe_code)]

pub mod explicit;
