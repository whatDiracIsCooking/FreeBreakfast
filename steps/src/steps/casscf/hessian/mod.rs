//! The DF-CASSCF Hessian after `casscf` (`docs/casscf_hessian.md`,
//! "Steps"): `casscf_df_hessian` ([`df`]), the fixed-parameter second
//! derivative's device pieces and the first-order stacks the response
//! reads; `casscf_hessian_response` ([`response`]), the CP-CASSCF columns
//! and the response; and `casscf_hessian` ([`sum`]), the host's terms, the
//! sum and the frequencies. `[casscf]` with `[hessian]` plans the three
//! after `casscf` and `hessian_shell`, and not the DF-RHF Hessian's steps;
//! a `[casscf]` of more than one root or with `dynamic_weights_beta` is
//! refused at setup, `Unsupported` naming the key, until a state
//! average's root is built.
//!
//! **Its files** (`docs/step_files.md`, "Files"), each step's one declared
//! list, written from its `Output` at the step's end when it writes and
//! read into the same `Output` by its load in place of the work; each
//! module lists its own but `casscf_df_hessian`'s, here. `[hessian]` gives
//! `terms` alone: the files are each step's own table's, as the
//! gradient's are. `casscf_df_hessian`'s, off by default: `casscf_explicit_hessian.npy`, the pieces in
//! [`CasscfDfHessianOutput::terms`]' order, `7 × 3 n_atom × 3 n_atom` in C
//! order; `casscf_hessian_metric_weight.npy`, W_PQ, `n_aux × n_aux`;
//! `casscf_hessian_densities.npy`, D then W, `n_ao × n_ao × 2`;
//! `casscf_fock_derivative.npy`, F^\[x\], `n_mo × n_mo × 3 n_atom`;
//! `casscf_rhs_orbital.npy`, the packed pairs × `3 n_atom`;
//! `casscf_rhs_ci.npy`, `dim × nroots × 3 n_atom`; and
//! `casscf_hamiltonian_derivative.npy`, H̃^x, `nroots × nroots × 3 n_atom`,
//! each Fortran. The store and its partner are in no file.

pub mod df;
mod files;
pub mod response;
pub mod sum;
mod tenants;

use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::HeapSlab;
use fb_mcscf::orbital_pairs::Pairs;

use crate::bus::{Config, Dims};
use crate::files::{File, HostArray};
use crate::registry::Entry;
use crate::steps::casscf::CasscfStep;
use crate::steps::hessian::HessianTable;

/// `[hessian]` beside `[casscf]`, at `at`, `[hessian]`'s line: `terms`
/// alone, its `load` and `write` refused, `InvalidConfig`, the files being
/// `[casscf_hessian]`'s, and its `cross_pair_threshold`, `Unsupported`,
/// the DF-RHF's cross terms' screen; a `[casscf]` of more than one root or
/// with `dynamic_weights_beta`, `Unsupported` naming the key at
/// `[casscf]`'s line: a state average's root has no Hessian yet.
///
/// # Errors
/// Those refusals.
pub(crate) fn refused(table: &HessianTable, config: &Config, at: &str) -> Result<()> {
    if table.load || table.write.is_some() {
        return Err(Error::config(format!(
            "{at}: [hessian] load or write beside [casscf], whose Hessian's files are \
             [casscf_hessian]'s"
        )));
    }
    if table.cross_pair_threshold.is_some() {
        return Err(Error::unsupported(format!(
            "{at}: [hessian] cross_pair_threshold beside [casscf]: it screens the DF-RHF's \
             cross terms, and the CASSCF's take every pair"
        )));
    }
    let casscf = config.options::<CasscfStep>();
    let line = config.tables.at(CasscfStep::TABLE).unwrap_or_default();
    let key = match (casscf.nroots, casscf.dynamic_weights_beta) {
        (1, None) => return Ok(()),
        (1, Some(beta)) => format!("dynamic_weights_beta = {beta}"),
        (roots, _) => format!("nroots = {roots}"),
    };
    Err(Error::unsupported(format!(
        "{line}: [casscf] {key} beside [hessian]: a state average's root has no Hessian yet, \
         only a single root's"
    )))
}

/// The pieces by name, in [`CasscfDfHessianOutput::terms`]' order: the
/// explicit pass's four ([`fb_mcscf::hessian_explicit::Pieces`]) and the
/// connection's three ([`fb_mcscf::exy::Connection`]).
pub(crate) const TERMS: [&str; 7] = [
    "three_center",
    "coulomb_cross",
    "exchange_cross",
    "active_cross",
    "connection_second",
    "connection_fock",
    "connection_twice",
];

/// The CASSCF Hessian's fixed-parameter second derivative at one root's
/// functional `E_1(γ, Γ)`, its device pieces on the host
/// (`docs/casscf_hessian.md`, "E_xy"), each `3 n_atom × 3 n_atom` at
/// `x · 3 n_atom + y`, hartree/bohr²:
///
/// ```text
/// three_center        Σ Γ_P,mn (mn|P)^xy over the gradient's store and pairs
/// coulomb_cross       the cross term's J piece, r^x the whole-response gauge
/// exchange_cross      its core-exchange piece
/// active_cross        Σ Γ_tuvw r^x_tu r^y_vw
/// connection_second   the ⅜ part of 2 Σ F τ^xy, 6 ⟨sym(F) τ^x, τ^y⟩
/// connection_fock     2 Σ (F^[x] τ^y + F^[y] τ^x)
/// connection_twice    E^(2)[τ^x, τ^y]
/// ```
///
/// and what the host contracts the rest of E_xy with: W_PQ (`Σ W_PQ
/// (P|Q)^xy`), D^AO (`Σ D h^xy`) and W = C sym(F) Cᵀ (`−Σ W S^xy`);
/// E_xy is their sum with V_nn^xy. Beside them the first-order stacks of
/// [`fb_mcscf::derivative`] at the root's weights, a coordinate each in
/// `x` order: F^\[x\], the orbital and CI right-hand sides and H̃^x. The
/// gradient's store and its partner, `n_aux × n_occ × n_occ` each, are
/// charged on the heap and in no file.
pub struct CasscfDfHessianOutput {
    pub(super) terms: HeapSlab<f64>,
    pub(super) w_pq: HeapSlab<f64>,
    /// D at `[0, n_ao²)`, W at `[n_ao², 2 n_ao²)`.
    pub(super) densities: HeapSlab<f64>,
    pub(super) fock: HeapSlab<f64>,
    pub(super) rhs_orbital: HeapSlab<f64>,
    pub(super) rhs_ci: HeapSlab<f64>,
    pub(super) hamiltonian: HeapSlab<f64>,
    pub(super) store: HeapSlab<f64>,
    pub(super) partner: HeapSlab<f64>,
    /// The atoms a run of the derivative takes.
    pub(super) atoms: usize,
    /// The active space's strings, α then β.
    pub(super) sets: (StringSet, StringSet),
}

impl CasscfDfHessianOutput {
    /// Each piece by name, the struct doc's order, `3 n_atom × 3 n_atom`.
    pub fn terms(&self) -> impl Iterator<Item = (&'static str, &[f64])> {
        let len = (self.terms.len() / TERMS.len()).max(1);
        TERMS.into_iter().zip(self.terms.chunks_exact(len))
    }

    /// W_PQ, `n_aux × n_aux`, which the metric's second derivative
    /// contracts.
    #[must_use]
    pub fn w(&self) -> &[f64] {
        &self.w_pq
    }

    /// D^AO, `n_ao × n_ao`, which the one-electron second derivatives
    /// contract.
    #[must_use]
    pub fn d(&self) -> &[f64] {
        &self.densities[..self.densities.len() / 2]
    }

    /// W = C sym(F) Cᵀ, `n_ao × n_ao`, which the overlap's second
    /// derivative contracts with a minus sign.
    #[must_use]
    pub fn energy_weighted(&self) -> &[f64] {
        &self.densities[self.densities.len() / 2..]
    }

    /// F^\[x\], `n_mo²` a coordinate ([`fb_mcscf::derivative::Stacks`]).
    #[must_use]
    pub fn fock(&self) -> &[f64] {
        &self.fock
    }

    /// The orbital right-hand side, the packed pairs a coordinate.
    #[must_use]
    pub fn rhs_orbital(&self) -> &[f64] {
        &self.rhs_orbital
    }

    /// The CI right-hand side, `dim × nroots` a coordinate.
    #[must_use]
    pub fn rhs_ci(&self) -> &[f64] {
        &self.rhs_ci
    }

    /// H̃^x, `nroots²` a coordinate: its diagonal each root's E_r^(x).
    #[must_use]
    pub fn hamiltonian(&self) -> &[f64] {
        &self.hamiltonian
    }

    /// The atoms a run of the derivative took: the widest the ERI buffer
    /// holds ([`CasscfDfHessianStep`](df::CasscfDfHessianStep)'s doc).
    #[must_use]
    pub fn atoms(&self) -> usize {
        self.atoms
    }
}

/// The pieces' file, `7 × 3 n_atom × 3 n_atom` in C order.
const TERMS_FILE: &str = "casscf_explicit_hessian.npy";
/// W_PQ's file, `n_aux × n_aux`.
const METRIC_WEIGHT: &str = "casscf_hessian_metric_weight.npy";
/// D and W's file, `n_ao × n_ao × 2`.
const DENSITIES: &str = "casscf_hessian_densities.npy";
/// F^[x]'s file, `n_mo × n_mo × 3 n_atom`.
const FOCK: &str = "casscf_fock_derivative.npy";
/// The orbital right-hand sides' file, the pairs × `3 n_atom`.
const RHS_ORBITAL: &str = "casscf_rhs_orbital.npy";
/// The CI right-hand sides' file, `dim × nroots × 3 n_atom`.
const RHS_CI: &str = "casscf_rhs_ci.npy";
/// H̃^x's file, `nroots × nroots × 3 n_atom`.
const HAMILTONIAN: &str = "casscf_hamiltonian_derivative.npy";

/// The step's files (the module doc's "Its files"), none where `[casscf]`
/// names no space, which setup refuses first.
fn hessian_files(config: &Config, dims: &Dims) -> Vec<File<CasscfDfHessianOutput>> {
    let casscf = config.options::<CasscfStep>();
    let Ok(space) = casscf.space(config, dims) else {
        return Vec::new();
    };
    let (n, q, x, r) = (dims.n_ao, dims.eri.n_aux, 3 * dims.n_atom, casscf.nroots);
    let (na, nb) = space.electrons;
    let dim = [na, nb]
        .map(|e| StringSet::new(space.n_act, e).map_or(0, |s| s.count()))
        .iter()
        .product();
    let count = Pairs::new(n, space.n_core, space.n_act).map_or(0, |p| p.count());
    let array = |name, shape: &[usize], c_order, held: HostArray<CasscfDfHessianOutput>| {
        File::host(name, shape.to_vec(), c_order, held)
    };
    Vec::from([
        array(
            TERMS_FILE,
            &[TERMS.len(), x, x],
            true,
            (|o| &o.terms, |o| &mut o.terms),
        ),
        array(
            METRIC_WEIGHT,
            &[q, q],
            false,
            (|o| &o.w_pq, |o| &mut o.w_pq),
        ),
        array(
            DENSITIES,
            &[n, n, 2],
            false,
            (|o| &o.densities, |o| &mut o.densities),
        ),
        array(FOCK, &[n, n, x], false, (|o| &o.fock, |o| &mut o.fock)),
        array(
            RHS_ORBITAL,
            &[count, x],
            false,
            (|o| &o.rhs_orbital, |o| &mut o.rhs_orbital),
        ),
        array(
            RHS_CI,
            &[dim, r, x],
            false,
            (|o| &o.rhs_ci, |o| &mut o.rhs_ci),
        ),
        array(
            HAMILTONIAN,
            &[r, r, x],
            false,
            (|o| &o.hamiltonian, |o| &mut o.hamiltonian),
        ),
    ])
}
