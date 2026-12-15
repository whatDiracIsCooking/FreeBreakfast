//! The DF-CASSCF Hessian after `casscf` (`docs/casscf_hessian.md`,
//! "Steps"): `casscf_df_hessian` ([`df`]), the fixed-parameter second
//! derivative's device pieces and the first-order stacks the response
//! reads; `casscf_hessian_response` ([`response`]), the CP-CASSCF columns
//! and the response; and `casscf_hessian` ([`sum`]), the host's terms, the
//! sum and the frequencies. `[casscf]` with `[hessian]` plans the three
//! after `casscf` and `hessian_shell`, and not the DF-RHF Hessian's steps,
//! and beside a `[casscf]` of more than one root `casscf_response` before
//! them; with `dynamic_weights_beta` the same chain, its dynamic work in
//! each step (`docs/casscf_hessian.md`, "Dynamic weights"), and at one root
//! the key changes nothing.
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
//! `casscf_fock_derivative.npy`, F^\[x\], `n_mo × n_mo × n_x`;
//! `casscf_rhs_orbital.npy`, the packed pairs × `n_x`;
//! `casscf_rhs_ci.npy`, `dim × nroots × n_x`; and
//! `casscf_hamiltonian_derivative.npy`, H̃^x, `nroots × nroots × n_x`,
//! `n_x` the stacks' columns (`stack_columns`), `3 n_atom + 3`, the
//! field's three last; `casscf_field_connection.npy`, the
//! field's connection, `3 n_atom × 3` in C order;
//! and of a state average `casscf_rhs_theta.npy`, the rotating pairs × `3
//! n_atom`, and the root's own `casscf_root_rhs_orbital.npy`,
//! `casscf_root_rhs_ci.npy` and `casscf_root_rhs_theta.npy`, as the
//! average's; with dynamic weights every root's one-hot stacks,
//! `casscf_roots_fock_derivative.npy`, `casscf_roots_rhs_orbital.npy`,
//! `casscf_roots_rhs_ci.npy` and `casscf_roots_rhs_theta.npy`, as the
//! root's with a root the last axis, where the step held them all (not
//! walked a root at a time), `casscf_energy_derivative.npy`, E_s^(x) +
//! V_nn^x (the field's E_s^(F) past it), and `casscf_roots_z_rhs.npy`,
//! z·G_s^x, `nroots × n_x` each; each Fortran. The store and its
//! partner are in no file.

mod body;
mod cp;
mod cp_body;
pub mod df;
mod dynamic;
mod files;
mod hessian_files;
pub mod response;
pub mod sum;
mod tenants;
mod total;

pub(crate) use fb_mcscf::df_hessian::stack_columns;

use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::HeapSlab;

use crate::bus::Config;
use crate::steps::casci::CasciStep;
use crate::steps::casscf::CasscfStep;
use crate::steps::densities::Scf;
use crate::steps::gradient::sum::Gradient;
use crate::steps::hessian::HessianTable;
use crate::{Contraction::Sc, Nevpt2Step};

/// `[hessian]` beside `[casscf]`, at `at`, `[hessian]`'s line: `terms`
/// and `root` alone, its `load` and `write` refused, `InvalidConfig`, the
/// files being `[casscf_hessian]`'s; a `root` past the last
/// root, or other than a `[gradient] root` beside it, `InvalidConfig` at
/// `[hessian]`'s line, since `casscf_response` solves one root's z.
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
    let casscf = config.options::<CasscfStep>();
    let root = table.root.unwrap_or(0);
    if root >= casscf.nroots {
        return Err(Error::config(format!(
            "{at}: [hessian] root = {root}: past the last of [casscf]'s {} roots, 0-based",
            casscf.nroots
        )));
    }
    let gradient = config.options::<Gradient<Scf>>().root.unwrap_or(0);
    if config.written::<Gradient<Scf>>() && gradient != root {
        return Err(Error::config(format!(
            "{at}: [hessian] root = {root} beside [gradient] root = {gradient}: casscf_response \
             solves one root's z, so the two are one root"
        )));
    }
    Ok(())
}

/// `[hessian]` beside `[nevpt2]`, at `at`, `[hessian]`'s line
/// (`docs/nevpt2_hessian.md`, "Config"), in order, each `InvalidConfig`
/// naming the keys: a `[casci]`; `frozen_core` but `false` or 0; a
/// `pc_floor` negative, not finite or under SC; two or more roots without
/// `quasi_degenerate`; [`refused`]'s, past the last root at one, not 0.
pub(crate) fn nevpt2_refused(t: &HessianTable, c: &Config, at: &str) -> Result<()> {
    let (nevpt2, roots) = (c.options::<Nevpt2Step>(), c.options::<CasscfStep>().nroots);
    let head = format!("{at}: [hessian] beside [nevpt2]");
    let no = |why: &str| Err(Error::config(format!("{head} {why}")));
    let floor = (t.pc_floor).filter(|f| !f.is_finite() || *f < 0.0 || nevpt2.contraction.eq(&Sc));
    match () {
        () if c.written::<CasciStep>() => no("over a [casci]: its reference is a [casscf]"),
        () if nevpt2.frozen_core != Some(0) => no("with [nevpt2] frozen_core: the tangent and \
            the products are all-electron; set frozen_core = false"),
        () if let Some(f) = floor => no(&format!(
            "with [hessian] pc_floor = {f}: PC's floor, finite and 0 or more, under [nevpt2] \
             contraction = \"pc\" alone"
        )),
        () if !nevpt2.quasi_degenerate && roots > 1 => no(&format!(
            "over [casscf] nroots = {roots} without quasi_degenerate: a state average's root's \
             NEVPT2 Hessian is the QD Hessian's"
        )),
        () => refused(t, c, at),
    }
}

/// The dynamically weighted Hessian's control, for the crate's own tests
/// alone (feature `test-support`): set, the chain runs with its
/// corrections off, W′ = W″ = 0, the fixed-weight Hessian at the converged
/// weights: `casscf_response`'s u zero, so v = e_I and z root I's own;
/// `casscf_df_hessian`'s average's right-hand sides without the W′ term;
/// `casscf_hessian_response`'s CP solve without the Woodbury step and
/// `dynamic_first` and `dynamic_second` zero. It misses the reference by
/// more than ten times its bar, which shows the corrections are what the
/// case tests (`docs/casscf_hessian.md`, "The bars"). Without the feature
/// it does not exist and the corrections are always on.
#[cfg(feature = "test-support")]
pub static DYNAMIC_CORRECTIONS_OFF: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// The bytes `casscf_df_hessian`'s dynamically weighted stacks are held
/// against in place of the host cap, for the crate's own tests alone
/// (feature `test-support`); 0, the default, the host cap. The stacks of a
/// small case are far under the host cap's MiB, so the walk a root at a
/// time is reached through this cap of their own. Without the feature it
/// does not exist and the host cap holds them.
#[cfg(feature = "test-support")]
pub static DERIVATIVE_STACKS_CAP: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// The bytes the dynamically weighted stacks are held against: the host
/// cap `host_cap`, or a test build's `DERIVATIVE_STACKS_CAP` where set.
pub(crate) fn stacks_cap(host_cap: u64) -> u64 {
    #[cfg(feature = "test-support")]
    {
        let cap = DERIVATIVE_STACKS_CAP.load(std::sync::atomic::Ordering::Relaxed);
        if cap > 0 {
            return cap;
        }
    }
    host_cap
}

/// Whether `DYNAMIC_CORRECTIONS_OFF` is set; false in every build without
/// the feature.
pub(crate) fn corrections_off() -> bool {
    #[cfg(feature = "test-support")]
    return DYNAMIC_CORRECTIONS_OFF.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "test-support"))]
    false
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
/// [`fb_mcscf::derivative`], a coordinate each in `x` order, then of one
/// root the field's three components (`stack_columns`): the CP
/// right-hand sides at the average's weights (the root's alone), the
/// orbital, CI and Θ ones and H̃^x; and at the root's one-hot weights
/// F^\[x\] and, of a state average, its own orbital, CI and Θ right-hand
/// sides ([`Self::root_rhs`]); with dynamic weights F^\[x\] and the
/// root's own are the mix v's, the average's right-hand sides carry the
/// W′ term, every root's E_s^(x) and z·G_s^x are kept ([`Self::energy_x`],
/// [`Self::z_g_x`]), and every root's one-hot stacks where the host cap
/// holds them all ([`Self::roots`]); past it the walk takes the roots one
/// at a time through one root's stacks ([`Self::walked`]). The field's
/// connection beside them ([`Self::field_connection`]). The gradient's store and its partner,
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
    /// With dynamic weights every root's one-hot F^\[x\], orbital, CI and
    /// Θ stacks, root s's at `s` times one's length, or walked one root's,
    /// each root's in turn; empty otherwise.
    pub(super) roots: [HeapSlab<f64>; 4],
    /// Whether the roots' stacks were walked a root at a time, past the
    /// host cap.
    pub(super) walked: bool,
    /// With dynamic weights z·G_s^x at `s + nroots x`; empty otherwise.
    pub(super) z_g_x: HeapSlab<f64>,
    /// With dynamic weights E_s^(x) + V_nn^x at `s + nroots x`; empty
    /// otherwise.
    pub(super) energy_x: HeapSlab<f64>,
    /// −Σ W^F S^x at `3 x + c`.
    pub(super) field_connection: HeapSlab<f64>,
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

    /// F^\[x\] at the root's one-hot weights, with dynamic weights at the
    /// mix v's, `n_mo²` a coordinate ([`fb_mcscf::derivative::Stacks`]).
    #[must_use]
    pub fn fock(&self) -> &[f64] {
        &self.fock
    }

    /// The orbital right-hand side at the average's weights, the packed
    /// pairs a coordinate; with dynamic weights with Σ_rs W′_rs E_s^(x) g_r
    /// in ([`fb_mcscf::dynamic_hessian::right_hand_side`]).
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
    /// rotate at the one-hot weights; with dynamic weights the mix v's, Θ
    /// over every pair; for one root the average's.
    #[must_use]
    pub fn root_rhs(&self) -> [&[f64]; 3] {
        match &self.root_rhs {
            [o, ..] if o.is_empty() => [&self.rhs_orbital, &self.rhs_ci, &self.rhs_theta],
            [o, c, t] => [o, c, t],
        }
    }

    /// With dynamic weights every root's own stacks at its one-hot
    /// weights (`docs/casscf_hessian.md`, "Dynamic weights"), F^\[x\]_s,
    /// the orbital, CI and Θ right-hand sides, each laid out as
    /// [`Self::fock`] and [`Self::root_rhs`]' at fixed weights, root s's
    /// block at `s` times one root's length, its Θ rows the `nroots − 1`
    /// pairs holding s; empty at fixed weights and where the walk took
    /// the roots one at a time ([`Self::walked`]).
    #[must_use]
    pub fn roots(&self) -> [&[f64]; 4] {
        if self.walked {
            return [&[]; 4];
        }
        self.roots.each_ref().map(|slab| &slab[..])
    }

    /// Whether the walk took the roots one at a time: with dynamic weights
    /// every root's stacks past the host cap, one root's held and each
    /// folded into the sums and z·G_s^x as its run ends
    /// (`docs/casscf_hessian.md`, "What it holds").
    #[must_use]
    pub fn walked(&self) -> bool {
        self.walked
    }

    /// With dynamic weights z·G_s^x at `s + nroots x`, x over the stacks'
    /// columns (the field's three last), the mix's z
    /// (`casscf_response`'s) against root s's one-hot right-hand sides,
    /// what `casscf_hessian_response`'s corrections read in place of the
    /// stacks; empty at fixed weights.
    #[must_use]
    pub fn z_g_x(&self) -> &[f64] {
        &self.z_g_x
    }

    /// With dynamic weights each root's energy derivative at fixed
    /// parameters, E_s^(x) + V_nn^x at `s + nroots x`, H̃^x's diagonal and
    /// the nuclei's, then the field's E_s^(F), H̃^F's diagonal (the nuclei
    /// see no field); empty at fixed weights.
    #[must_use]
    pub fn energy_x(&self) -> &[f64] {
        &self.energy_x
    }

    /// The field's connection, `−Σ_μν W^F_μν S^x_μν` with
    /// `W^F = C sym(F^[F]) Cᵀ`, F^\[F\] the field's stack, element `(x, c)`
    /// at `3 x + c` in e (`docs/casscf_hessian.md`, "The dipole
    /// derivative": 2 Σ F^\[F\] τ^x at τ^x = −½ S^x), of a state average's
    /// root at the Lagrangian's relaxed F^\[F\].
    #[must_use]
    pub fn field_connection(&self) -> &[f64] {
        &self.field_connection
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
