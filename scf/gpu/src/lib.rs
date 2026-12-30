//! The SCF's loop on the GPUs: RHF, and ROHF at `n_alpha > n_beta`, with
//! Pulay DIIS on the Fock matrix (EDIIS blended in with
//! [`Accelerator::EdiisCdiis`]), over a J/K call its caller hands it, its
//! eigensolve and everything else on gpu0's stream. The `scf` step of
//! `fb-steps` is a thin wrapper over it, as `core_hamiltonian` is over
//! `fb-integrals-host` (`docs/programming_model.md`, "The MainBus and its
//! steps"): the step reads its table into [`Options`], declares the
//! [`layout()`]'s bytes in its `mem_budget`, and in its body carves a
//! [`Loop`] from its scratch and runs it; this crate knows nothing of the
//! bus, the config or another step. It ports `cpp-final:src/pipeline/scf`'s
//! loop, its open-shell steps among them.
//!
//! **What it takes.** Device buffers on gpu0 (S, H, X; C, ε and D, which
//! it leaves; an open shell's published Fock matrix), the guards of the
//! run's GPUs ([`Held`](fb_core_gpu::flow::Held)), the step's scratch
//! ([`Lease`](fb_core_gpu::budget::Lease)), the [`Options`], where the
//! loop starts ([`Start`]), and the J/K call as a function: its densities,
//! whether fp32, the sums to fill and the pass's stage times, the same
//! call in either ERI mode (`EriManager::build_jk` or
//! `ConventionalManager::build_jk`, which the caller picks). What it
//! leaves is an [`Outcome`], with C, ε and D on gpu0 and on the host.
//!
//! **One crate, not a module of `fb-steps`** (`docs/testing.md`,
//! "Selection: the workspace graph is the selection graph"): its link
//! footprint differs from `fb-steps`', which also reaches the
//! localization's library, and from `fb-integrals`', which does not reach
//! DIIS's. Its modules are the loop's pieces: the driver (the loop and its
//! turn's host decisions), the turn on gpu0, the open shell's equations,
//! the Roothaan step, the DIIS wiring and the layout; and the X the loop
//! reads, S^(-1/2), the `orthogonalizer` step's body ([`Orthogonalizer`]).
//!
//! One iteration, a plain loop inside [`Loop::run`]: J and K of the carried D by
//! the manager, `F = H + J - K/2`, `E = tr(D (H + F))/2`, the residual
//! `e = Xᵀ (F D S - S D F) X` and its norm, the DIIS step over a slice of
//! the step's scratch, and the Roothaan step on the extrapolated F, which
//! leaves the next D. Then the loop reads E, `‖e‖` and the two flags on the
//! host, through their downloads' joined `Pending`, and goes on or stops: the one
//! host read of a turn (`docs/gpu_layer.md`, "The runtime"). On
//! convergence it solves once more on F as built, so the orbitals are
//! those of the density the energy belongs to.
//!
//! **The turn, timed by stage.** The loop is a scope of the step,
//! `loop`, and a DIIS turn's stages are its children, consecutive
//! (`docs/diagnostics.md`, "Scopes"): the pass's `broadcast`, `contract`
//! and `reduce`, `fock` (F with its energy and residual), `diis`,
//! `eigensolve` (the Roothaan step), `density` (the next one), `read` (the
//! turn's read and the host's decisions on it), and once a loop
//! `publish`. Under the run's `sync_stages`, a measurement off by
//! default, each stage on the GPUs ends in a sync of the streams it ran
//! on, so its time is the device's; without it the loop adds no sync.
//!
//! **K from a factor, every pass.** Every Roothaan step leaves the
//! orbitals C of its `D = 2 C Cᵀ`, so every J/K call is given C's occupied
//! columns but a fresh run's first, whose D is the guess. That one is given
//! the guess's factor: `D = U diag(w) Uᵀ` by syevd on gpu0, and
//! `Y = U diag((w/2)^(1/2))` over the eigenvalues above 1e-12 (`GUESS_FLOOR`) of
//! the largest, so `D = 2 Y Yᵀ` less the dropped eigenvalues, and the pass
//! costs `rank / n_ao` of one from D. The rank, the width of that pass's
//! GEMMs, is read on the host once, before the loop's first turn, through
//! the eigenvalues' download: the loop's turn read, its turn the factor's
//! (`docs/gpu_layer.md`, "The runtime"). The SAD guess is a sum of
//! atomic densities, so its rank is about its molecule's minimal basis:
//! gly10's is 237 of 734 AOs, beside 155 occupied orbitals. The energy is
//! still `tr(D (H + F))/2` of the guess's D.
//!
//! **An open shell** (`n_alpha > n_beta`, ROHF) changes the iteration's
//! J/K call, F and its energy, and the density, and its published
//! orbitals' open block; the module `open` has its equations. Its
//! J/K call is given C's first `n_alpha` and first `n_beta` columns at
//! once, F is the Roothaan effective Fock matrix of the two spin Fock
//! matrices, and the residual, the DIIS step and the Roothaan step are the
//! closed shell's on it. Seeded from orbitals (`[guess] type =
//! "orbitals"`, [`Start::Orbitals`]) its fresh run starts as a replay
//! does, from the guess's C and its two spins, not from a
//! factor of the spinless D, whose even split loses the open shell
//! (`docs/step_files.md`, "The guess's paths"). Its scratch, the spin matrices, the second
//! density's J and K, the identity and the open block, follows the closed
//! shell's in the one layout, and it publishes PySCF's effective Fock
//! matrix besides (the `fock` [`Loop::carve`] is given).
//!
//! **Mixed precision: fp32 passes, then fp64 to convergence.** With
//! `[eri] fp32_copy`, and only with it, the loop's first turns build J and
//! K by the manager's fp32 pass (`EriManager`, "The fp32 pass"), and the
//! first turn whose DIIS error `‖e‖` is under `[scf] fp32_until`, or the
//! `[scf] max_fp32_iterations`-th fp32 turn if it comes first (the cap),
//! switches: the DIIS subspace is reset at the residual's scale and every
//! later pass is fp64. The loop is never declared converged on an
//! fp32 turn, so its converged orbitals, density and energy are the fp64
//! loop's, to its `[scf]` tolerances; the log names the switch's iteration
//! and its rule, and [`Outcome::fp32_iterations`] counts the fp32
//! turns. Without the key the loop is the fp64 one, unchanged.
//!
//! The bar's default, 1e-3, is three to five times the fp32 pass's floor
//! in `‖e‖`: with fp32 passes alone the residual stops falling at a few
//! 1e-4 from benzene to gly10, a floor that does not grow with the
//! molecule (`docs/measured/scf.md`, "The fp32 pass's
//! floor and what it bought", has the table). A bar under the floor is never reached, and the cap
//! switches instead. Its default, 20, is twice the turns gly10 takes to
//! reach the default bar, a count that grows with the molecule: an fp32
//! turn costs about an eighth of an fp64 one, so ten turns at the floor
//! cost about one fp64 turn, while an early switch forgoes cheap turns.
//! A switch early or late costs speed, never the converged result: only
//! fp64 turns converge.
//!
//! **`[scf] accelerator = "ediis+cdiis"`: EDIIS blended with CDIIS.** Off
//! by default (`"cdiis"`), RHF and ROHF. The DIIS ring gains an energy
//! half ([`EnergyRing`](fb_recipes::diis::EnergyRing)): beside each pair the density its F was built
//! from, its electronic energy and the new row and column of `tr(F_i D_j)`,
//! and each turn the EDIIS solve minimises the model energy
//! `E(c) = Σ cᵢEᵢ − ¼ Σ cᵢcⱼ tr[(Fᵢ−Fⱼ)(Dᵢ−Dⱼ)]` over the simplex, exact
//! for RHF at `D = Σ cᵢDᵢ` (`D = 2CCᵀ`, `E = ½ tr D(H+F)`, quadratic in
//! D; the papers' ½ is per spin), then blends it into the CDIIS
//! coefficients by the turn's `‖e‖` before `F* = Σ cᵢFᵢ`: EDIIS's above
//! `[scf] ediis_above`, CDIIS's below `[scf] cdiis_below`, and between
//! `w c^E + (1 − w) c^C` at `w = ‖e‖ / ediis_above` (Garza and Scuseria
//! 2012's `10 ε` at their 1e-1). Both solves run on gpu0's stream inside
//! the DIIS step, so the turn and its one host read are unchanged. On a
//! fresh run from the guess's factor, the guess's pair is dropped after
//! the first turn: the SAD density's energy is no upper bound (gly10's is
//! −2164.2 Eh against a converged −2144.3 Eh), and EDIIS would weigh that
//! vertex and stall. The ring's history is at most 16 with it, the EDIIS
//! solve's `2^m − 1` faces; its energy half is `cap × n²` doubles more,
//! counted by the [`layout()`] only with the option on. It is orthogonal to
//! `[eri] fp32_copy`: the switch's reset empties the one ring.
//!
//! **EDIIS at an open shell** takes its model energy over the spin
//! densities and the UHF-like spin Fock matrices of each build,
//! `Fσ = H + J − K(Dσ)`, not over the Roothaan matrix the ring
//! extrapolates: `E = ½ tr(D H + Dα Fα + Dβ Fβ)` is quadratic in
//! `(Dα, Dβ)` with gradient `(Fα, Fβ)`, so
//! `E(c) = Σ cᵢEᵢ − ¼ Σ cᵢcⱼ tr[(Fαᵢ−Fαⱼ)(Dαᵢ−Dαⱼ) + (Fβᵢ−Fβⱼ)(Dβᵢ−Dβⱼ)]`
//! is the energy of `(Σ cᵢDαᵢ, Σ cᵢDβᵢ)` exactly (Kudin, Scuseria and
//! Cancès 2002's model, its quadratic expansion, over the stacked pair; at
//! `Dα = Dβ = D/2` and `Fα = Fβ = F` it is the closed shell's). The
//! Roothaan matrix is no gradient of E (its projectors are the build's
//! own), so the one EDIIS solve reads `tr(Fαᵢ Dαⱼ) + tr(Fβᵢ Dβⱼ)` and the
//! half keeps the four matrices a build, `4 cap × n²` doubles. The blended
//! coefficients then extrapolate the ring's iterates, the Roothaan matrix,
//! as CDIIS's alone do: `F* = Σ cᵢ Fᵢ` of the effective Fock matrices, the
//! Roothaan step on it unchanged.
//!
//! **The orbital Hessian, and a Davidson over it.** Beside the loop, the
//! closed shell's orbital Hessian M at converged orbitals, applied to a
//! block of `n_vir × n_occ` columns by one J/K call over their left
//! factors ([`OrbitalHessian`], the pass a function of the same shape as
//! the loop's), and a block Davidson for the lowest eigenpairs of any
//! symmetric operator given as a function, preconditioned by a device
//! diagonal ([`Davidson`], its vectors the caller's step scratch). The
//! Hessian's CPHF and the stability check ([`stability`]) both apply M
//! through it; the check runs the Davidson on it, preconditioned by
//! `(ε_a − ε_i)⁻¹` above [`DENOMINATOR_FLOOR`](fb_orbital_opt::DENOMINATOR_FLOOR). At
//! [`OrbitalHessian::triplet_weights`] the same product is the real
//! triplet Hessian `M_T`, the RHF → UHF instability operator, whose G has
//! no Coulomb term (`G_T = −½ K`); the check's `[scf.stability] kind =
//! "triplet"` (or `"both"`) runs the Davidson on that, by the same
//! preconditioner.
//! At an open shell, [`OrbitalHessian::open`] is ROHF's Hessian, the
//! check's there, preconditioned by [`open_gaps`]' estimate, and
//! [`OrbitalHessian::external`] UHF's at the same orbitals, the ROHF → UHF
//! check's, by [`external_gaps`]'. They are the products an open shell's
//! GDM, TRAH and follow would take, which `[scf]` refuses there; there is
//! no UHF SCF to check. The check itself, the `stability` step's body, is
//! [`stability::check`], its layout beside it.
//!
//! **The CPHF's system over it**, `M U = B` on gpu0 ([`Cphf`], RHF's
//! model of [`LinearOperator`](fb_recipes::LinearOperator)): M's product
//! the fitted J/K call of the manager it is handed, or the MO store's or
//! the explicit triangle's ([`Product`]), preconditioned by
//! `(ε_a − ε_i)⁻¹` and solved by `fb_recipes::pcg`, its scratch a step's;
//! `fb-steps`' `hessian_response` and Z-vector equations solve through it.
//! The Hessian's right-hand sides beside it, the MO stacks inside the
//! derivative J/K call and a batch's G and B, are [`hessian_response`]'s.

//! **`[scf] algorithm`: GDM, from the guess or after DIIS.** Off by
//! default (`"diis"`, the loop above, unchanged). `"diis+gdm"` runs the
//! DIIS turns until the residual `‖e‖` is under `[scf] switch_below` or
//! for `[scf] max_diis_iterations` turns, whichever comes first, and then
//! geometric direct minimisation ([`fb_orbital_opt::gdm`]) to convergence, never
//! back; `"gdm"` switches after the first turn, the guess's Roothaan step.
//! A GDM turn rotates the reference orbitals, `C = C_ref exp(K)` in the
//! occupied-virtual rotation κ, and runs one J/K call at C: F, its energy
//! and residual as a DIIS turn's, then F's occupied and virtual blocks
//! diagonalised, which give the gradient `4 F_ai` and the L-BFGS initial
//! inverse Hessian `1 / 4(ε_a − ε_i)` of the pseudo-canonical orbitals.
//! On the host, after the turn's one read, a backtracking line search on
//! the energy accepts the trial, which becomes the reference, or shortens
//! its step; every accepted step lowers the energy, to the pass's
//! rounding. The convergence tests are the loop's, `|ΔE|` against the
//! last accepted energy, and the converged orbitals are published as a
//! DIIS run's, from F as built. GDM turns are fp64: the switch ends an
//! fp32 phase, and GDM's are not timed by stage. RHF only; its tenants
//! are in the [`layout()`] only with the option on.
//!
//! **`"trah"` and `"diis+trah"`: the trust-region augmented Hessian**
//! (Helmich-Paris, J. Chem. Phys. 154, 164104 (2021);
//! [`fb_orbital_opt::trah`]) in GDM's place, after the same hand-off. A
//! macro-iteration at a reference, GDM's pseudo-canonical orbitals of its
//! Fock build, finds
//! the lowest eigenpair of the augmented Hessian `[[0, fᵀ], [f, M]]`,
//! `f = F_ai` and M the [`OrbitalHessian`] there, by the [`Davidson`]
//! (each product one J/K call; its tolerance a tenth of the turn's
//! `‖e‖`, at most 16 products), preconditioned by the gaps' floored
//! inverse `(ε_a − ε_i)⁻¹`, formed here on gpu0, and takes the step it
//! gives, scaled into the trust radius, by GDM's exact rotation: one J/K
//! call a trial. A trial whose energy rises above the reference's by more
//! than the pass's rounding is rejected and the same step shortened; an
//! accepted one sets the radius by the ratio of the actual to the model's
//! energy change, `4 q` of TRAH's model q, unless `4 q` is within the
//! pass's rounding, where the ratio is noise and the radius stays,
//! and is the next reference. The convergence tests are the loop's, and the
//! converged orbitals are published as GDM's. Its macro-iterations are
//! kept in [`Outcome::macro_iterations`], and every run's J/K calls in
//! [`Outcome::jk_passes`]. fp64, RHF only; its tenants, GDM's and the
//! augmented Davidson's, are in the [`layout()`] only with the option on.
//!
//! **`[scf] follow_instability`: from a saddle point to the lower
//! solution.** Off by default (the loop unchanged). With it, a converged
//! loop publishes its orbitals on gpu0 and finds the lowest eigenpairs of
//! the [`OrbitalHessian`] there by the [`Davidson`], as the stability
//! check does ([`Follow`] has its settings, `[scf.stability]`'s). A lowest
//! eigenvalue λ below `−tolerance` is a rotation that lowers the energy:
//! the orbitals are rotated along its eigenvector x by GDM's exact
//! rotation, `C = C_conv exp(t K(x))`, one J/K call a trial, and the
//! line search is GDM's backtracking on `½ tr D (H + F)` in `u = t²`, the
//! variable in which the energy along x is a quadratic at a stationary
//! point, `E(u) ≈ E₀ + 2λu` (the energy's Hessian in κ is `4M`), from `t`
//! at GDM's largest rotation: a trial lower than the converged energy by
//! more than the pass's rounding is kept and the step doubled while the
//! energy falls (to π/2), any other shortened by the quadratic's minimum.
//! From the lowest trial the loop resumes by GDM, its history reset,
//! whatever `[scf] algorithm`: an energy descent, which cannot climb back
//! to the saddle point it left; DIIS can, and does at F2 at 3.0 Å (6 mEh
//! under the saddle point's energy, then back up to it). Its convergence
//! tests are the loop's. At most
//! [`MAX_FOLLOWS`](fb_orbital_opt::follow::MAX_FOLLOWS) follows; a line search
//! that finds no lower energy ends them (the loop resumes by `[scf]
//! algorithm` from the converged orbitals and publishes them), and so
//! does a follow whose converged energy is not lower by more than
//! `energy_tolerance`. Each follow, its eigenvalue and its energy drop
//! are logged and kept in [`Outcome`]. A Davidson that does not converge
//! never ends a converged loop in an error: the follow is skipped with a
//! warning and the converged solution published, its stability unchecked
//! ([`Outcome::follow_unconverged`]). RHF only; its tenants, the
//! Davidson's at one root and the product's at one left factor, and GDM's for the rotation and the descent, are in the
//! [`layout()`] only with the option on.
//!
//! [`Davidson`]: fb_recipes::davidson::Davidson

#![forbid(unsafe_code)]

/// A solver's flag read: its download's `Pending` (joined with the
/// results the flag vouches for) synced, after the step's last enqueue,
/// which waits for no part of the step still to come; the host copies, or
/// the sync's failure.
macro_rules! solver_flag {
    ($e:expr) => {{
        #[expect(
            clippy::disallowed_methods,
            reason = "a step reading a solver's flag after its last enqueue (docs/gpu_layer.md, \"The runtime\")"
        )]
        let host = $e.sync();
        host
    }};
}

mod cphf;
pub mod cubic;
mod diis;
mod driver;
mod gaps;
pub mod hessian_response;
mod layout;
mod open;
mod orbital_hessian;
mod orthogonalizer;
mod roothaan;
pub mod stability;
mod turn;

pub use cphf::{Columns, Cphf, Dims, Fit, Operators, Orbitals, Product, Stop, System};
pub use cubic::density::energy_weighted_density;
pub use diis::{DIIS_HISTORY_MAX, EDIIS_HISTORY_MAX};
pub use driver::{Loop, Outcome, Results, Start};
use fb_core::error_handling::Result;
use fb_core_gpu::device::{LEFT, OP_N, OP_T, RIGHT, blas_extent};
use fb_orbital_opt::follow::Follow;
use fb_orbital_opt::gdm::Algorithm;
pub use gaps::{external_gaps, gaps, open_gaps};
pub use layout::{ScfLayout, layout};
pub use open::{Occupations, Open, OpenSpans, spin_densities};
pub use orbital_hessian::{OpenOrbitals, OrbitalHessian, SpinFock};
pub use orthogonalizer::{EIGENVALUE_FLOOR, Orthogonalizer};
pub use roothaan::closed_density;
use serde::Deserialize;

/// The GPU the loop runs on, but for its J/K calls: the privileged one.
const GPU0: usize = 0;

/// `extents` as the `i32`s a BLAS call takes its dimensions in, each by
/// [`blas_extent`].
///
/// # Errors
/// `Unsupported` for an extent past the `i32`.
fn blas_dims<const K: usize>(extents: [usize; K]) -> Result<[i32; K]> {
    let mut dims = [0; K];
    for (dim, extent) in dims.iter_mut().zip(extents) {
        *dim = blas_extent("scf: an extent", extent)?;
    }
    Ok(dims)
}

/// What the loop is run with: the `[scf]` table's keys it reads, checked
/// by the table's parser, and whether its first passes are fp32 (`[eri]
/// fp32_copy`).
///
/// Each field's range and default are its key's, documented
/// on `fb_steps::ScfTable`.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// `[scf] max_iterations`: the most Fock builds.
    pub max_iterations: usize,
    /// `[scf] energy_tolerance`: `|ΔE|` between two builds under which the
    /// energy has converged, hartree.
    pub energy_tolerance: f64,
    /// `[scf] commutator_tolerance`: `‖Xᵀ (F D S - S D F) X‖_F` under
    /// which the density has converged.
    pub commutator_tolerance: f64,
    /// `[scf] diis_history`: the DIIS subspace's size.
    pub diis_history: usize,
    /// `[scf] accelerator`: which solves extrapolate the Fock matrix.
    pub accelerator: Accelerator,
    /// `[scf] cdiis_below`: the residual under which the blend is CDIIS's
    /// alone.
    pub cdiis_below: f64,
    /// `[scf] ediis_above`: the residual above which the blend is EDIIS's
    /// alone.
    pub ediis_above: f64,
    /// `[scf] fp32_until`: the residual under which the fp32 passes end.
    pub fp32_until: f64,
    /// `[scf] max_fp32_iterations`: the most fp32 turns.
    pub max_fp32_iterations: usize,
    /// `[eri] fp32_copy`: the first passes fp32, until `fp32_until` or
    /// `max_fp32_iterations` ("Mixed precision").
    pub fp32: bool,
    /// `[scf] algorithm`: DIIS, GDM, or DIIS then GDM.
    pub algorithm: Algorithm,
    /// `[scf] switch_below`: under `"diis+gdm"`, the residual under which
    /// the DIIS phase ends.
    pub switch_below: f64,
    /// `[scf] max_diis_iterations`: under `"diis+gdm"`, the most DIIS
    /// turns.
    pub max_diis_iterations: usize,
    /// `[scf] follow_instability`: with it, the follow's Davidson.
    pub follow: Option<Follow>,
}

/// `[scf] accelerator`: which solves over the DIIS history extrapolate the
/// SCF's Fock matrix.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
pub enum Accelerator {
    /// `"cdiis"`: Pulay's DIIS, minimising the extrapolated residual.
    #[default]
    #[serde(rename = "cdiis")]
    Cdiis,
    /// `"ediis+cdiis"`: EDIIS (Kudin, Scuseria and Cancès 2002), minimising
    /// the model energy over the simplex, an open shell's over its spin
    /// densities and Fock matrices, blended with CDIIS by the residual's
    /// norm (Garza and Scuseria 2012) between `[scf] cdiis_below` and
    /// `ediis_above`. RHF and ROHF; setup refuses a `diis_history` past
    /// 16.
    #[serde(rename = "ediis+cdiis")]
    EdiisCdiis,
}
