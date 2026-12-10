//! The DF-CASSCF Hessian after `casscf` (`docs/casscf_hessian.md`,
//! "Steps"): `casscf_df_hessian` ([`df`]), the fixed-parameter second
//! derivative's device pieces and the first-order stacks the response
//! reads; `casscf_hessian_response` ([`response`]), the CP-CASSCF columns
//! and the response; and `casscf_hessian` ([`sum`]), the host's terms, the
//! sum and the frequencies. `[casscf]` with `[hessian]` plans the three
//! after `casscf` and `hessian_shell`, and not the DF-RHF Hessian's steps,
//! and beside a `[casscf]` of more than one root `casscf_response` before
//! them; `dynamic_weights_beta` and two weights that agree are refused at
//! setup, `Unsupported` naming the key, until those roots are built
//! (#3111, #3299).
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
//! `casscf_hamiltonian_derivative.npy`, H̃^x, `nroots × nroots × 3 n_atom`;
//! and of a state average `casscf_rhs_theta.npy`, the rotating pairs × `3
//! n_atom`, and the root's own `casscf_root_rhs_orbital.npy`,
//! `casscf_root_rhs_ci.npy` and `casscf_root_rhs_theta.npy`, as the
//! average's; each Fortran. The store and its partner are in no file.

mod body;
mod cp;
mod cp_body;
pub mod df;
mod files;
pub mod response;
mod root;
mod sa_response;
pub mod sum;
mod tenants;

use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::HeapSlab;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::solve::resolved;
use fb_mcscf::zvector::rotating_pairs;

use crate::bus::{Config, Dims};
use crate::files::{File, HostArray};
use crate::registry::Entry;
use crate::steps::casscf::CasscfStep;
use crate::steps::gradient::sum::GradientStep;
use crate::steps::hessian::HessianTable;

/// `[hessian]` beside `[casscf]`, at `at`, `[hessian]`'s line: `terms`
/// and `root` alone, its `load` and `write` refused, `InvalidConfig`, the
/// files being `[casscf_hessian]`'s, and its `cross_pair_threshold`,
/// `Unsupported`, the DF-RHF's cross terms' screen; a `root` past the last
/// root, or other than a `[gradient] root` beside it, `InvalidConfig` at
/// `[hessian]`'s line, since `casscf_response` solves one root's z; and at
/// `[casscf]`'s line, `Unsupported` naming the key, `dynamic_weights_beta`
/// (#3111) and two weights that agree, a pair `rotating_pairs` eliminates
/// (#3299): those roots have no Hessian yet.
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
    let root = table.root.unwrap_or(0);
    if root >= casscf.nroots {
        return Err(Error::config(format!(
            "{at}: [hessian] root = {root}: past the last of [casscf]'s {} roots, 0-based",
            casscf.nroots
        )));
    }
    let gradient = config.options::<GradientStep>().root.unwrap_or(0);
    if config.written::<GradientStep>() && gradient != root {
        return Err(Error::config(format!(
            "{at}: [hessian] root = {root} beside [gradient] root = {gradient}: casscf_response \
             solves one root's z, so the two are one root"
        )));
    }
    let line = config.tables.at(CasscfStep::TABLE).unwrap_or_default();
    if let Some(beta) = casscf.dynamic_weights_beta {
        return Err(Error::unsupported(format!(
            "{line}: [casscf] dynamic_weights_beta = {beta} beside [hessian]: a dynamically \
             weighted root has no Hessian yet"
        )));
    }
    if casscf.nroots == 1 {
        return Ok(());
    }
    let weights = resolved(&casscf.weights, casscf.nroots, None)?;
    let pairs = (0..weights.len()).flat_map(|r| (r + 1..weights.len()).map(move |s| (r, s)));
    let Some((r, s)) = pairs
        .zip(rotating_pairs(&weights))
        .find_map(|(pair, rotates)| (!rotates).then_some(pair))
    else {
        return Ok(());
    };
    Err(Error::unsupported(format!(
        "{line}: [casscf] weights = {weights:?} beside [hessian]: roots {r} and {s} are \
         weighted alike, a pair whose Hessian term is not built yet; give them distinct weights"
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
/// functional `E_1(γ, Γ)`, of a state average's root I at its Lagrangian's,
/// E_xy at `(γ_I + γ_T, Γ_I + Γ_T)` with z_o's part along K in
/// (`docs/casscf_hessian.md`, "The state-averaged Hessian": the explicit
/// pass's one call takes both, so its z part has no piece of its own, and
/// the connection's pieces are E_xy's there plus z_o's), its device pieces
/// on the host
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
/// [`fb_mcscf::derivative`], a coordinate each in `x` order: the CP
/// right-hand sides at the average's weights (the root's alone), the
/// orbital, CI and Θ ones and H̃^x; and at the root's one-hot weights
/// F^\[x\] and, of a state average, its own orbital, CI and Θ right-hand
/// sides ([`Self::root_rhs`]). The gradient's store and its partner,
/// `n_aux × n_occ × n_occ` each, are charged on the heap and in no file;
/// a state average's are the explicit pass's own scratch.
pub struct CasscfDfHessianOutput {
    pub(super) terms: HeapSlab<f64>,
    pub(super) w_pq: HeapSlab<f64>,
    /// D at `[0, n_ao²)`, W at `[n_ao², 2 n_ao²)`.
    pub(super) densities: HeapSlab<f64>,
    pub(super) fock: HeapSlab<f64>,
    pub(super) rhs_orbital: HeapSlab<f64>,
    pub(super) rhs_ci: HeapSlab<f64>,
    pub(super) rhs_theta: HeapSlab<f64>,
    pub(super) hamiltonian: HeapSlab<f64>,
    /// The one-hot run's orbital, CI and Θ right-hand sides; empty for one
    /// root, whose are the average's.
    pub(super) root_rhs: [HeapSlab<f64>; 3],
    /// Root I's one-hot weights.
    pub(super) one_hot: HeapSlab<f64>,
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

    /// F^\[x\] at the root's one-hot weights, `n_mo²` a coordinate
    /// ([`fb_mcscf::derivative::Stacks`]).
    #[must_use]
    pub fn fock(&self) -> &[f64] {
        &self.fock
    }

    /// The orbital right-hand side at the average's weights, the packed
    /// pairs a coordinate.
    #[must_use]
    pub fn rhs_orbital(&self) -> &[f64] {
        &self.rhs_orbital
    }

    /// The CI right-hand side at the average's weights, `dim × nroots` a
    /// coordinate.
    #[must_use]
    pub fn rhs_ci(&self) -> &[f64] {
        &self.rhs_ci
    }

    /// The Θ right-hand side at the average's weights, one a pair that
    /// rotates at them ([`fb_mcscf::zvector::rotating_pairs`]) a
    /// coordinate; empty for one root.
    #[must_use]
    pub fn rhs_theta(&self) -> &[f64] {
        &self.rhs_theta
    }

    /// H̃^x, `nroots²` a coordinate: its diagonal each root's E_r^(x).
    #[must_use]
    pub fn hamiltonian(&self) -> &[f64] {
        &self.hamiltonian
    }

    /// The root's own orbital, CI and Θ right-hand sides at its one-hot
    /// weights, laid out as the average's, the Θ ones over the pairs that
    /// rotate at the one-hot weights; for one root the average's.
    #[must_use]
    pub fn root_rhs(&self) -> [&[f64]; 3] {
        match &self.root_rhs {
            [o, ..] if o.is_empty() => [&self.rhs_orbital, &self.rhs_ci, &self.rhs_theta],
            [o, c, t] => [o, c, t],
        }
    }

    /// The root's one-hot weights, a weight a root.
    #[must_use]
    pub fn one_hot(&self) -> &[f64] {
        &self.one_hot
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
/// A state average's Θ right-hand sides' file, the rotating pairs × `3
/// n_atom`.
const RHS_THETA: &str = "casscf_rhs_theta.npy";
/// A state average's root's own right-hand sides' files, as the
/// average's.
const ROOT_RHS: [&str; 3] = [
    "casscf_root_rhs_orbital.npy",
    "casscf_root_rhs_ci.npy",
    "casscf_root_rhs_theta.npy",
];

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
    let mut files = Vec::from([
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
    ]);
    if r > 1 {
        let Ok(weights) = resolved(&casscf.weights, r, None) else {
            return files;
        };
        let theta = rotating_pairs(&weights).filter(|&p| p).count();
        // One-hot, root I's pair with each other root rotates.
        let root_theta = r - 1;
        files.extend([
            array(
                RHS_THETA,
                &[theta, x],
                false,
                (|o| &o.rhs_theta, |o| &mut o.rhs_theta),
            ),
            array(
                ROOT_RHS[0],
                &[count, x],
                false,
                (|o| &o.root_rhs[0], |o| &mut o.root_rhs[0]),
            ),
            array(
                ROOT_RHS[1],
                &[dim, r, x],
                false,
                (|o| &o.root_rhs[1], |o| &mut o.root_rhs[1]),
            ),
            array(
                ROOT_RHS[2],
                &[root_theta, x],
                false,
                (|o| &o.root_rhs[2], |o| &mut o.root_rhs[2]),
            ),
        ]);
    }
    files
}
