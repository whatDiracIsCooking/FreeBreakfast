//! The SC- or PC-NEVPT2 Hessian of a one-root CASSCF after `nevpt2_response`
//! (`docs/nevpt2_hessian.md`, "Steps", "The single-state assembly"), in
//! the coordinates `[hessian] coordinates` gives, the Cartesians without
//! it, and reported in Cartesians: E_cas's share is the state-specific
//! CASSCF Hessian's steps as they stand, `casscf_df_hessian` and
//! `casscf_hessian_response` at one root, with its CP columns λ^x kept;
//! then `nevpt2_hessian_response` ([`response`]), on gpu0 under the
//! manager's lock, every NEVPT2 part but the skeleton (the Z terms at
//! `nevpt2_response`'s (Z, z), the total tangent t_i of each coordinate,
//! SC's mixing refusal, Σ ⟨t_A, HVP t_B⟩ with SC's partners or PC's at
//! `[hessian] pc_floor`, τκ, κκ, the κ_oo rows and PC's degenerate
//! inactive pairs' own terms);
//! `nevpt2_hessian_skeleton` ([`skeleton`]), the skeleton at
//! `nevpt2_response`'s adjoint, a step of its own since its explicit pass
//! lays its tenants from the region's start as the Z terms' does; and
//! `nevpt2_hessian` ([`sum`]), the sum, its asymmetry and symmetrized
//! form, its sum rule and the frequencies. `[hessian]` beside `[nevpt2]`
//! plans the sum, which reads the rest, and no `nevpt2` energy step and no
//! `casscf_hessian`. At a QD state it plans as far as
//! `nevpt2_hessian_response`, beside `nevpt2_eigenvector_response`'s
//! term (ii), whose parts are reported and not summed until the state's
//! sum is built (#3368).
//!
//! **The coordinates.** Every part is bilinear in the Cartesian tangents
//! but the product: an SC perturber empty by symmetry that a direction
//! populates takes the ray's limit at that direction's η, so the product
//! is not linear in the direction. The product is taken along each
//! coordinate's own t_i = Σ_x Q_ix t_x, and with it the mixing refusal,
//! the partners and the rotation terms, whose stacks are the same; each
//! of those parts comes back to Cartesians as Qᵀ P Q. The Z terms, the
//! skeleton and E_cas's share are taken in Cartesians, where Qᵀ (Q P Qᵀ) Q
//! is P. So every step's part, and the sum, is Cartesian.
//!
//! **Its files** (`docs/step_files.md`, "Files"), each step's one list,
//! the first two off by default: `nevpt2_hessian_response.json`, the
//! report (`defect`, `pairs`, `mix_step`, `max_kappa_oo`, and under PC
//! `kept`, `lift_step`, `degenerate_pairs` and `rotation_shift`), and
//! `nevpt2_hessian_parts.npy`, the parts in [`files::PARTS`]' order,
//! `8 × 3 n_atom × 3 n_atom` in C order; `nevpt2_hessian_skeleton.npy`,
//! `3 n_atom × 3 n_atom` in C order; and the sum's `hessian.json` and
//! `hessian.npy`, on by default, as the CASSCF Hessian's, `hessian.json`
//! with `contraction`, `e_casscf`, `e_corr`, `max_zc`,
//! `min_inactive_gap`, the Z-vector's `residual`, SC's `defect`, `pairs`
//! and `mix_step` or PC's `pc_floor`, `kept`, `lift_step`,
//! `degenerate_pairs` and `rotation_shift`, Q's rows `coordinates` under
//! `[hessian] coordinates`, and `terms` under `[hessian] terms`, PC's
//! with `degenerate`.

pub mod eigenvector;
pub mod files;
pub mod response;
pub mod skeleton;
pub mod sum;

mod body;
mod coordinates;
mod product;
mod qd;
mod qd_product;
mod tenants;
mod terms;

use fb_basis::BasisSet;
use fb_integrals_host::df_metric_hessian::metric_first_gather;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::v_potential_en::point_charges;

use crate::bus::Shared;
use crate::steps::hessian::sum::Hessian;
use crate::steps::hessian_shell::{HessianShellOutput, holds_first_derivatives};

/// `[hessian] pc_floor`'s default: kept modes just above the round-off
/// cut make PC's second derivative not smooth, and at 1e-10 of each
/// metric's largest eigenvalue it is clean (`docs/nevpt2_hessian.md`,
/// "PC").
pub(crate) const PC_FLOOR: f64 = 1e-10;

impl crate::HessianTable {
    /// The floor PC's walks take in a run of `config`: `[hessian]
    /// pc_floor`, absent 1e-10, where `[hessian]` is written, so a
    /// `[gradient]` beside it shares it; without it 0, the energy's
    /// round-off cut.
    ///
    /// ```
    /// use std::path::Path;
    /// use fb_steps::{Config, HessianTable};
    ///
    /// let base = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
    ///             [eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
    ///             [casscf]\nncas = 4\nnelecas = 4\n[nevpt2]\n";
    /// let floor = |tables: &str| {
    ///     HessianTable::floor(&Config::parse(&format!("{base}{tables}"), Path::new(".")).unwrap())
    /// };
    /// assert_eq!(floor("[gradient]\n"), 0.0);
    /// assert_eq!(floor("[hessian]\n"), 1e-10);
    /// assert_eq!(floor("[gradient]\n[hessian]\npc_floor = 1e-8\n"), 1e-8);
    /// ```
    #[must_use]
    pub fn floor(config: &crate::Config) -> f64 {
        match config.written::<Hessian<crate::Scf>>() {
            true => (config.options::<Hessian<crate::Scf>>().pc_floor).unwrap_or(PC_FLOOR),
            false => 0.0,
        }
    }
}

/// What `[hessian]` beside `[nevpt2]` does not build yet, at `at`,
/// `[hessian]`'s line, each `Unsupported` naming its issue: with dynamic
/// weights a QD state's (#3371); a PC-QD state's (#3370), whose term (ii)
/// couplings run at `[hessian] pc_floor`; a QD state's `terms`, its sum's (#3368),
/// whose chain plans as far as `nevpt2_hessian_response`'s parts, in
/// Cartesians alone, a `coordinates` key refused there (#3368).
pub(crate) fn nevpt2_unbuilt(
    t: &crate::HessianTable,
    c: &crate::Config,
    at: &str,
) -> fb_core::error_handling::Result<()> {
    let qd = c.options::<crate::Nevpt2Step>().quasi_degenerate;
    let unbuilt = match () {
        () if qd
            && c.options::<crate::CasscfStep>()
                .dynamic_weights_beta
                .is_some() =>
        {
            "beside [nevpt2] quasi_degenerate with [casscf] dynamic_weights_beta: the \
             dynamically weighted QD Hessian is not built (#3371)"
        }
        () if qd && c.options::<crate::Nevpt2Step>().contraction == crate::Contraction::Pc => {
            "beside [nevpt2] quasi_degenerate at contraction = \"pc\": a PC-QD state's \
             Hessian is not built (#3370); set contraction = \"sc\""
        }
        () if qd && t.terms => {
            "terms beside [nevpt2] quasi_degenerate: a QD state's sum, whose terms they are, \
             is not built (#3368); the chain plans as far as nevpt2_hessian_response's \
             parts without the key"
        }
        () if qd && t.coordinates.is_some() => {
            "coordinates beside [nevpt2] quasi_degenerate: a QD state's chain in coordinates \
             is not built (#3368); remove the key for the Cartesian one"
        }
        () => return Ok(()),
    };
    Err(fb_core::error_handling::Error::unsupported(format!(
        "{at}: [hessian] {unbuilt}"
    )))
}

/// M¹ and every coordinate's S^x and h^x = T^x + V^x into `(m1, s_x, h_x,
/// v_x)`, `3 n_aux²` and `3 n_atom n_ao²` each, on the host pool: gathered
/// from `hessian_shell`'s store, or built where it holds M¹ alone, past
/// its host cap.
pub(super) fn first_derivatives(
    shared: &Shared,
    aux: &BasisSet,
    store: &HessianShellOutput,
    (m1, s_x, h_x, v_x): (&mut [f64], &mut [f64], &mut [f64], &mut [f64]),
) {
    let (basis, atoms) = (&shared.basis, 0..shared.dims.n_atom);
    shared.host_pool().install(|| {
        metric_first_gather(aux, store.metric_first(), m1);
        if holds_first_derivatives(shared) {
            let layout = store.layout();
            layout.gather_invariant(store.overlap_first(), atoms.clone(), s_x);
            layout.gather_invariant(store.kinetic_first(), atoms.clone(), h_x);
            layout.gather_potential_en(store.potential_first(), atoms, v_x);
        } else {
            let charges = point_charges(&shared.molecule);
            overlap_derivative_into(basis, atoms.clone(), s_x);
            kinetic_derivative_into(basis, atoms.clone(), h_x);
            potential_en_derivative_into(basis, &charges, atoms, v_x);
        }
        h_x.iter_mut().zip(v_x.iter()).for_each(|(t, v)| *t += v);
    });
}
