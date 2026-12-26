//! The names of the NEVPT2 cubic's terms under `[cubic] terms`
//! (`docs/nevpt2_cubic.md`, "One root, assembled", "A QD state", "Dynamic
//! weights") and of their files, at one root, at a QD state and at one at
//! dynamic weights.

/// The terms of "One root, assembled", in the order the `Output` holds
/// them under `[cubic] terms`: `cubic.json`'s `terms` keys.
pub(crate) const TERMS: [&str; 10] = [
    "e3",
    "skeleton",
    "cas",
    "z_terms",
    "skeleton_second",
    "rotation",
    "product",
    "koo_rows",
    "multiplier_z",
    "multiplier_zc",
];

/// [`TERMS`]' files, `cubic_<term>.npy`.
pub(crate) const FILES: [&str; 10] = [
    "cubic_e3.npy",
    "cubic_skeleton.npy",
    "cubic_cas.npy",
    "cubic_z_terms.npy",
    "cubic_skeleton_second.npy",
    "cubic_rotation.npy",
    "cubic_product.npy",
    "cubic_koo_rows.npy",
    "cubic_multiplier_z.npy",
    "cubic_multiplier_zc.npy",
];

/// A QD state's terms ("A QD state"), in the same order: `term_eigen` eq.
/// qd3's terms past term (i).
pub(crate) const QD_TERMS: [&str; 15] = [
    "e3",
    "skeleton",
    "e_rho_2",
    "e_rho_1",
    "e_rho_0",
    "z_terms",
    "koo_rows",
    "multiplier_z",
    "zeta_hessian",
    "zeta_third",
    "skeleton_second",
    "rotation",
    "product",
    "multiplier_zc",
    "term_eigen",
];

/// [`QD_TERMS`]' files.
pub(crate) const QD_FILES: [&str; 15] = [
    "cubic_e3.npy",
    "cubic_skeleton.npy",
    "cubic_e_rho_2.npy",
    "cubic_e_rho_1.npy",
    "cubic_e_rho_0.npy",
    "cubic_z_terms.npy",
    "cubic_koo_rows.npy",
    "cubic_multiplier_z.npy",
    "cubic_zeta_hessian.npy",
    "cubic_zeta_third.npy",
    "cubic_skeleton_second.npy",
    "cubic_rotation.npy",
    "cubic_product.npy",
    "cubic_multiplier_zc.npy",
    "cubic_term_eigen.npy",
];

/// A QD state's at dynamic weights ("Dynamic weights"): ζ's two places
/// eq. dw3's products.
pub(crate) const QD_DYNAMIC_TERMS: [&str; 15] = [
    "e3",
    "skeleton",
    "e_rho_2",
    "e_rho_1",
    "e_rho_0",
    "z_terms",
    "koo_rows",
    "multiplier_z",
    "dynamic_cross",
    "dynamic_third",
    "skeleton_second",
    "rotation",
    "product",
    "multiplier_zc",
    "term_eigen",
];

/// [`QD_DYNAMIC_TERMS`]' files.
pub(crate) const QD_DYNAMIC_FILES: [&str; 15] = [
    "cubic_e3.npy",
    "cubic_skeleton.npy",
    "cubic_e_rho_2.npy",
    "cubic_e_rho_1.npy",
    "cubic_e_rho_0.npy",
    "cubic_z_terms.npy",
    "cubic_koo_rows.npy",
    "cubic_multiplier_z.npy",
    "cubic_dynamic_cross.npy",
    "cubic_dynamic_third.npy",
    "cubic_skeleton_second.npy",
    "cubic_rotation.npy",
    "cubic_product.npy",
    "cubic_multiplier_zc.npy",
    "cubic_term_eigen.npy",
];
