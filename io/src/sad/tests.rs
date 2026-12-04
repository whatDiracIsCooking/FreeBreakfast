//! `cpp-final:test/io/sad_host.cpp`'s fast cases that need no SCF, one test
//! per case, each named after it, and the configure check the C++ build
//! makes by construction: every `data/sad/` directory names a compiled-in
//! basis set. Unit tests, so the table stays private. The cases that
//! recompute a stamp, `baked_matches_computed_for_hco` among them, are
//! `fb-stamps`' `tests/baked_stamps.rs`: they need its SCF.

use crate::basis::resolve_basis;

use super::*;

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): reads compiled-in basis sets"
)]
fn every_directory_names_a_compiled_in_basis() {
    // The C++ configure's refusal: a directory naming no data/basis set
    // could never be found, so it is not baked in as dead weight.
    // Each directory's basis parsed once, not once per element.
    let mut seen = std::collections::BTreeSet::new();
    for &(basis, z, _) in &BUILTIN {
        if !seen.insert(basis) {
            continue;
        }
        let stamp = resolve_basis(basis)
            .unwrap_or_else(|e| panic!("data/sad/{basis}/{z:03}.npy: {}", e.message));
        assert_eq!(
            stamp.name(),
            basis,
            "data/sad/{basis}/{z:03}.npy: {basis} is not the name of any data/basis set; \
             regenerate data/sad with tools/stamps"
        );
    }
}

#[test]
fn nothing_else_is_baked() {
    // The canonical name, not a spelling: only a basis resolved from the
    // binary carries a name, and it carries this one. cc-pVDZ has no
    // potassium, and nothing has element 0.
    for (basis, z) in [("cc-pvdz", 8), ("", 8), ("cc-pVDZ", 19), ("STO-3G", 0)] {
        assert!(builtin_sad_density(basis, z).is_none(), "{basis} Z={z}");
    }
}
