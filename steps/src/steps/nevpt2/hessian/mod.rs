//! The SC- or PC-NEVPT2 Hessian of a one-root CASSCF after `nevpt2_response`
//! (`docs/nevpt2_hessian.md`, "Steps", "The single-state assembly"), in
//! the coordinates `[hessian] coordinates` gives, the Cartesians without
//! it, and reported in Cartesians: E_cas's share is the state-specific
//! CASSCF Hessian's steps as they stand, `casscf_df_hessian` and
//! `casscf_hessian_response` at one root, with its CP columns λ^x kept;
//! then `nevpt2_hessian_response` ([`response`]), on gpu0 under the
//! manager's lock, every NEVPT2 part but the skeleton (the Z terms at
//! `nevpt2_response`'s (Z, z), the total tangent t_i of each coordinate,
//! SC's mixing refusal, Σ ⟨t_A, HVP t_B⟩ with SC's partners and its
//! conditioning refusal or PC's at
//! `[hessian] pc_floor`, τκ, κκ, the κ_oo rows and PC's degenerate
//! inactive pairs' own terms);
//! `nevpt2_hessian_skeleton` ([`skeleton`]), the skeleton at
//! `nevpt2_response`'s adjoint, a step of its own since its explicit pass
//! lays its tenants from the region's start as the Z terms' does; and
//! `nevpt2_hessian` ([`sum`]), the sum, its asymmetry and symmetrized
//! form, its sum rule and the frequencies. `[hessian]` beside `[nevpt2]`
//! plans the sum, which reads the rest, and no `nevpt2` energy step and no
//! `casscf_hessian`. At a QD state the sum takes
//! `nevpt2_eigenvector_response`'s term (ii) beside the rest
//! (`docs/nevpt2_hessian.md`, "The QD Hessian").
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
//! report (`defect`, `pairs`, `mix_step`, `max_kappa_oo`, under SC
//! `rounding`, under PC `kept`, `lift_step`, a PC-QD state's `ket_kept`
//! and `ket_lift_step`, `degenerate_pairs`, `degenerate_clusters` and
//! `rotation_shift`, and of a QD state `max_theta` and `zeta_shares`), and `nevpt2_hessian_parts.npy`, the parts in
//! [`files::PARTS`]' order, `13 × 3 n_atom × 3 n_atom` in C order; `nevpt2_hessian_skeleton.npy`,
//! `3 n_atom × 3 n_atom` in C order; and the sum's `hessian.json` and
//! `hessian.npy`, on by default, as the CASSCF Hessian's, `hessian.json`
//! with `contraction`, `e_casscf`, `e_corr`, `max_zc`,
//! `min_inactive_gap`, the Z-vector's `residual`, SC's `defect`, `pairs`,
//! `mix_step` and `rounding` or PC's `pc_floor`, `kept`, `lift_step`, a QD state's
//! `ket_kept` and `ket_lift_step`, `degenerate_pairs`, `degenerate_clusters` and `rotation_shift`, Q's rows `coordinates` under
//! `[hessian] coordinates`, of a QD state `state`, `w`, `rho`,
//! `eigenvalues`, `max_theta`, `max_kappa_oo`, `max_zeta` and
//! `term_ii_share`, with dynamic weights `dynamic_weights_beta`,
//! `weights` and `mix`, and `terms` under `[hessian] terms`, PC's with
//! `degenerate`, a QD state's with `root_hessian`, `zeta` and `term_ii`,
//! and with dynamic weights `dynamic_first` and `dynamic_second`.

pub mod eigenvector;
pub mod files;
pub mod response;
pub mod skeleton;
pub mod sum;

mod body;
mod coordinates;
mod dynamic;
mod e_rho;
mod pc_qd;
mod product;
mod qd;
mod qd_product;
mod refusals;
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

/// The least Schur-lift step t\* the one-root PC Hessian takes along a
/// coordinate, bohr (`docs/nevpt2_hessian.md`, "PC"): a stated
/// convention, not a measurement. Closer than this a lifted null mode of a
/// class's metric crosses the cut inside a vibrational or
/// finite-difference step, where the PC surface switches branch and one
/// analytic Hessian does not represent it, so a coordinate and class with
/// t\* under it are refused.
pub(crate) const LIFT_BOUND: f64 = 1e-3;

impl crate::HessianTable {
    /// The floor PC's walks take in a run of `config`: `[hessian]
    /// pc_floor`, absent 1e-10, where `[hessian]` is written, so a
    /// `[gradient]` beside it shares it; without it 0, the energy's
    /// round-off cut. At a QD state (`[nevpt2] quasi_degenerate` over two
    /// or more roots) 0 too: its Lagrangian's and term (ii)'s walks run
    /// at the energy's cut, so its product does, a ket kept under 1e-10
    /// refused (`docs/nevpt2_hessian.md`, "PC"; the floor there is
    /// #4214's).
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
        let qd = config.options::<crate::Nevpt2Step>().quasi_degenerate
            && config.options::<crate::CasscfStep>().nroots > 1;
        match config.written::<Hessian<crate::Scf>>() && !qd {
            true => (config.options::<Hessian<crate::Scf>>().pc_floor).unwrap_or(PC_FLOOR),
            false => 0.0,
        }
    }
}

/// What `[hessian]` beside `[nevpt2]` does not build yet, at `at`,
/// `[hessian]`'s line, each `Unsupported` naming its issue: a PC-QD
/// state's at a written `[hessian] pc_floor` other than 0 (#4214), whose
/// Lagrangian and term (ii) couplings run at the energy's cut. A
/// dynamically weighted PC-QD state's is [`dynamic_pc_unbuilt`]'s, refused
/// when the plan is budgeted, so a plan that reaches only
/// `nevpt2_eigenvector_response` runs.
pub(crate) fn nevpt2_unbuilt(
    _: &crate::HessianTable,
    c: &crate::Config,
    at: &str,
) -> fb_core::error_handling::Result<()> {
    let qd = c.options::<crate::Nevpt2Step>().quasi_degenerate;
    let unbuilt = match () {
        () if qd
            && c.options::<crate::Nevpt2Step>().contraction == crate::Contraction::Pc
            && (c.options::<Hessian<crate::Scf>>().pc_floor).is_some_and(|f| f != 0.0) =>
        {
            "pc_floor beside [nevpt2] quasi_degenerate at contraction = \"pc\": a PC-QD \
             state's Hessian runs at the energy's cut, 0, and at another floor is not built \
             (#4214); leave pc_floor out"
        }
        () => return Ok(()),
    };
    Err(fb_core::error_handling::Error::unsupported(format!(
        "{at}: [hessian] {unbuilt}"
    )))
}

/// A PC-QD state's Hessian at dynamic weights, not built: beside
/// `[nevpt2] quasi_degenerate` at `contraction = "pc"` with `[casscf]
/// dynamic_weights_beta`, `Unsupported` naming #3371, from
/// `nevpt2_hessian_response`'s `mem_budget`, so the whole Hessian is
/// refused before anything runs and `nevpt2_eigenvector_response`, which
/// it reads, is built at dynamic weights (#4230). SC's is built (#4158).
pub(super) fn dynamic_pc_unbuilt(c: &crate::Config) -> fb_core::error_handling::Result<()> {
    let nevpt2 = c.options::<crate::Nevpt2Step>();
    if !(nevpt2.quasi_degenerate
        && nevpt2.contraction == crate::Contraction::Pc
        && c.options::<crate::CasscfStep>()
            .dynamic_weights_beta
            .is_some())
    {
        return Ok(());
    }
    let at = c
        .tables
        .at(<Hessian<crate::Scf> as crate::steps::Entry>::TABLE)
        .unwrap_or_default();
    Err(fb_core::error_handling::Error::unsupported(format!(
        "{at}: [hessian] beside [nevpt2] quasi_degenerate at contraction = \"pc\" with \
         [casscf] dynamic_weights_beta: the dynamically weighted PC-QD Hessian is not built \
         (#3371)"
    )))
}

/// The dynamically weighted QD Hessian's weight-slot control, for the
/// crate's own tests alone (feature `test-support`): set, the product
/// takes its directions and partners without their weight slot ẇ, its
/// corrections and κ_oo's slot kept. It misses the reference by more than
/// ten times its bar, the chain's one check of the slot
/// (`docs/nevpt2_hessian.md`, "The bars"). Without the feature it does not
/// exist and the slot is always taken.
#[cfg(feature = "test-support")]
pub static WEIGHT_SLOT_OFF: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Whether `WEIGHT_SLOT_OFF` is set; false in every build without the
/// feature.
fn weight_slot_off() -> bool {
    #[cfg(feature = "test-support")]
    return WEIGHT_SLOT_OFF.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "test-support"))]
    false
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
