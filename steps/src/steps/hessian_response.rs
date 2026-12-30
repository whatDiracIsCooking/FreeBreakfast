//! The response part of the closed-shell DF-RHF Hessian, the
//! `hessian_response` step (`docs/hessian.md`, "Steps"). This module is
//! private, so rustdoc publishes no page for this header; the spec is on
//! [`HessianResponseStep`]'s page.
//!
//! **Its files** (`docs/step_files.md`, "Files"), off by default, written
//! at the step's end when it writes, each under a temporary name then
//! renamed, and read in place of the work by its load, which writes the
//! bytes it read. Each array is in C order as the `Output` holds it, with
//! `x = 3 A + k` the coordinate and the slowest index:
//!
//! - `orbital_response.npy`, the CPHF's solutions U,
//!   `cphf_right_hand_side.npy`, B, and
//!   `cphf_stationary_right_hand_side.npy`, `B̃ = B + r`, the closing
//!   products' left factor, which `response_hessian` reads from a loaded
//!   step as from a run, each `3 n_atom × n_occ × n_vir`,
//!   element `[x][i][a]` the `(a, i)` of coordinate x. U is solved to
//!   `[scf.response] tolerance`, which the stationary forms let stay loose
//!   (default 1e-6): a step that loads U and reads it at first order
//!   carries that residual over M's smallest eigenvalue;
//! - `cphf_residuals.npy`, each coordinate column's true residual,
//!   `3 n_atom`;
//! - `overlap_derivative_mo.npy`, `fock_derivative_mo.npy` and
//!   `overlap_density_two_electron_mo.npy`, the MO stacks `C_pᵀ X C_o` of
//!   S^x, F^(x) and G(D_S^x), each `3 n_atom × n_occ × n_ao`, element
//!   `[x][i][p]` the `(p, i)` of coordinate x;
//! - `hessian_response.json`, `sweeps` and `passes`, the dipole's
//!   response term `dipole_response` (`3 n_atom` rows of three), its
//!   three columns' true residuals `dipole_residuals` and the static
//!   polarizability `polarizability` (three rows of three), and under
//!   `[scf.response] moment_derivatives` 2 or 3 the quadrupole's and the
//!   octupole's `quadrupole_response` and `octupole_response` (`3 n_atom`
//!   rows of six and of ten) and `quadrupole_residuals` and
//!   `octupole_residuals`, which a load reads;
//! - where the DF-MP2 Hessian's chain requests them
//!   ([`ResponseRequest::stacks`]), the whole MO stacks of S^x, F^(x) and G(D^x),
//!   `overlap_derivative_whole_mo.npy`, `fock_derivative_whole_mo.npy`
//!   and `first_order_two_electron_whole_mo.npy`, each `3 n_atom × n_mo ×
//!   n_mo`, element `[x][q][p]` the `(p, q)` of coordinate x; U's
//!   frozen-active block, `frozen_active_orbital_response.npy`, `3 n_atom
//!   × n_act × n_frozen`, element `[x][j][c]` the `(c, n_frozen + j)` of
//!   coordinate x, empty with no orbital frozen; and the field's U^F, μ
//!   and G(D^F), `field_orbital_response.npy`, `dipole_whole_mo.npy` and
//!   `field_two_electron_whole_mo.npy`, each `3 × n_mo × n_mo`, element
//!   `[c][q][p]` the `(p, q)` of component c;
//! - where the cubic requests them ([`ResponseRequest::first_order`]), S^x and
//!   the first-order Fock matrix `F^[x] = F^(x) + G(D^x)` whole in the MO
//!   basis, `overlap_derivative_whole_mo.npy` and
//!   `first_order_fock_whole_mo.npy`, each `3 n_atom × n_mo × n_mo`,
//!   element `[x][q][p]` the `(p, q)` of coordinate x.
//!
//! Every other run's set is the eight above. H_resp, the closing
//! products, is `response_hessian`'s, a step of its own.
//!
//! The batch width and the J/K weights are rebuilt, as a run makes them.
//! No option changes what the files hold beyond what a stale config
//! loads: `[hessian] terms` leaves the response part whole, and
//! `tolerance` and `max_iterations` only bound the solve; the cubic's
//! request adds its two files beside the rest.

mod kept;
pub mod options;
mod record;

pub(crate) use kept::kept_beside_the_cap;
use options::store_len;
pub(crate) use options::triangle;

use std::ops::Range;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, Lease, widest};
use fb_core_gpu::device::{ForkStream, part};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::{DEFAULT_MEM_PER_GPU, EriManager};
use fb_recipes::pcg::FlexibleCounts;

use fb_scf::OrbitalHessian;
use fb_scf::hessian_response::{
    FirstDerivatives, Options, ResponseHeap, ResponseSpans, columns, run,
};
use serde_json::json;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray, read_back};
use crate::steps::eri::{EriStep, densities};
use crate::steps::hessian::{ORIGIN, ResponseRequest, eri_limit};
use crate::steps::hessian_shell::{HessianShellStep, holds_first_derivatives};
use crate::steps::mo_store::{self, MoStoreStep};
use crate::steps::overlap::OverlapStep;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu, read_record};
use record::{MOMENTS, RECORD, Record};

/// Forms the response part of the closed-shell DF-RHF Hessian
/// (`docs/hessian.md`, "The equations", "Steps").
///
/// The step is `hessian_response`, after the SCF, on gpu0 under the
/// [`EriManager`]'s lock, every GPU of the run taking its share of the
/// derivative J/K and each J/K call. Its body, the equations and the three
/// phases, is [`fb_scf::hessian_response::run`]; the step is the wrapper
/// (`docs/step.md`, "The step's side and the method crate's"):
/// `[scf.response]`, the batch's width and the budget, the files and the
/// progress lines. Its stage 4, the closing products and H_resp, is
/// `response_hessian`'s, the SCF's own step on gpu0
/// ([`ResponseHessianStep`](crate::ResponseHessianStep)).
///
/// **A batch of atoms at a time.** The batch axis is atoms, `s` of them,
/// `3 s` coordinates: the widest whose derivative J/K run, and with
/// `[scf.response] mo_store_product` off or the whole stacks kept its pass of
/// `3 s` response densities at one aux row, the ERI buffer `[eri]
/// mem_per_gpu` gives holds, which the `eri` step makes the manager for.
/// The whole stacks, B and U are on the host heap; a batch of them is on
/// the device (`docs/memory.md`, "Batched only").
///
/// **The CPHF a block of coordinates at a time.** The block is the
/// batch's `3 s` coordinates, but over the explicit orbital Hessian's
/// triangle with no fitted pass (`[scf.response] explicit_orbital_hessian`
/// on, `mo_store_product` on, no whole stack requested), where every
/// batch's B lands on the host first and the CPHF then runs in blocks as
/// wide as their own room holds, so a product
/// streams the triangle once for a block's columns, not a batch's
/// (`docs/hessian.md`, "The CPHF's column block").
#[derive(Clone, Copy)]
pub struct HessianResponseStep;

/// What the CPHF left, on the host, and the MO stacks over every
/// coordinate, which the closing products read (`response_hessian`).
pub struct HessianResponseOutput {
    /// U, `n_vir n_occ × 3 n_atom`, `U^x_ai` at `a + n_vir i` of column x.
    u: HeapBuf<f64>,
    /// Each column's true residual `‖M U^x − B^x‖`, the `3 n_atom`
    /// coordinates' then the moments' ([`columns`]).
    residuals: HeapBuf<f64>,
    /// The MO stacks `C_pᵀ X C_o` of S^x, F^(x) and G(D_S^x), `n_ao n_occ`
    /// a coordinate, `X_pi` at `p + n_ao i`, which `response_hessian`
    /// reads; and B, as U.
    pub(crate) s_po: HeapBuf<f64>,
    pub(crate) f_po: HeapBuf<f64>,
    pub(crate) g_po: HeapBuf<f64>,
    b: HeapBuf<f64>,
    /// `B̃ = B + r`, as U: the closing products' left factor.
    pub(crate) stationary: HeapBuf<f64>,
    /// [`HessianResponseOutput::moment_response`] of each order, one
    /// after the other.
    moment_response: HeapBuf<f64>,
    /// `[scf.response] moment_derivatives`, the highest order solved.
    highest: usize,
    /// [`HessianResponseOutput::polarizability`].
    polarizability: [f64; DIPOLE * DIPOLE],
    /// The J/K weights of a pass of `3 s + m` densities, m the moments'
    /// columns ([`columns`]), each its own sum:
    /// the identity, then it times −½.
    weights: HeapBuf<f64>,
    atoms: usize,
    /// The coordinates a CPHF block ([`block`]).
    block: usize,
    /// [`HessianResponseOutput::batch`].
    batch: String,
    /// The explicit orbital Hessian's two-electron part, its lower
    /// triangle in packed rows over the rotations `i + n_occ a`, with
    /// `[scf.response] explicit_orbital_hessian` ([`EriManager::orbital_hessian`]);
    /// empty without it.
    store: HeapBuf<f64>,
    /// [`HessianResponseOutput::stacks`]: S^x, F^(x) and G(D^x), `n_ao²` a
    /// coordinate, when the plan keeps them; empty otherwise.
    whole: [HeapBuf<f64>; 3],
    /// [`HessianResponseOutput::frozen_active`].
    frozen_active: HeapBuf<f64>,
    /// [`HessianResponseOutput::field`]: U^F, `Cᵀ μ C` and G(D^F),
    /// `n_ao² × 3` each, when the plan keeps the stacks; empty otherwise.
    field: [HeapBuf<f64>; 3],
    /// [`HessianResponseOutput::first_order`]: S^x and `F^[x]`, `n_ao²` a
    /// coordinate, where the cubic requests them; empty otherwise.
    first_order: [HeapBuf<f64>; 2],
    sweeps: usize,
    fp32_sweeps: usize,
    passes: usize,
    /// The products M's solves took, each a pass over the triangle where
    /// the step holds it and the ERI buffer a block's columns.
    products: usize,
    /// [`HessianResponseOutput::inner_outer`].
    inner_outer: FlexibleCounts,
    /// The readers' folded request the step was budgeted at.
    request: ResponseRequest,
}

impl HessianResponseOutput {
    /// The CPHF's solutions U, `n_vir n_occ × 3 n_atom` column-major,
    /// `U^x_ai` at `a + n_vir i` of column `x`, solved to `[scf.response]
    /// tolerance`: off the exact solution by `M⁻¹` of its residual, which
    /// a reader at first order carries.
    #[must_use]
    pub fn u(&self) -> &[f64] {
        &self.u
    }

    /// Each coordinate column's true residual `‖M U^x − B^x‖`, `3 n_atom`,
    /// at or under `[scf.response] tolerance` up to the recurrence's drift.
    #[must_use]
    pub fn residuals(&self) -> &[f64] {
        &self.residuals[..self.coordinates()]
    }

    /// The true residuals `‖M Z^e − M_e,vo‖` of the columns of the
    /// moments of `order`, one a Cartesian power e in [`components`]'
    /// order, as [`HessianResponseOutput::residuals`]: three at the
    /// dipole, six at the quadrupole, ten at the octupole; empty past
    /// `[scf.response] moment_derivatives` or outside 1 to 3.
    ///
    /// [`components`]: fb_integrals_host::r_moment::components
    #[must_use]
    pub fn moment_residuals(&self, order: usize) -> &[f64] {
        let x = self.coordinates();
        self.order_range(order)
            .map_or(&[], |r| &self.residuals[x + r.start..x + r.end])
    }

    /// The response term of the derivative of the moments of `order` in
    /// its stationary form, `d^x_e = M_e·U^x + Z^e·r^x` (`M Z^e =
    /// M_e,vo`, `r^x = B^x − M U^x`), `3 n_atom` rows of the order's
    /// Cartesian powers in [`components`]' order, `d^x_e` at `n_c x + e`,
    /// in the derivative's units: `−4 d^x_e` is what the response density
    /// adds to `∂M_e/∂x` (`docs/hessian.md`, "Intensities"), off its exact
    /// value by `−r_Z^e·M⁻¹ r^x`, second order in the two solves'
    /// residuals. The dipole's at order 1, `3 n_atom` rows of three; empty
    /// past `[scf.response] moment_derivatives` or outside 1 to 3.
    ///
    /// [`components`]: fb_integrals_host::r_moment::components
    #[must_use]
    pub fn moment_response(&self, order: usize) -> &[f64] {
        let x = self.coordinates();
        self.order_range(order)
            .map_or(&[], |r| &self.moment_response[x * r.start..x * r.end])
    }

    /// The `3 n_atom` coordinates, the residuals' columns before the
    /// moments'.
    fn coordinates(&self) -> usize {
        self.residuals.len() - columns(self.highest)
    }

    /// The highest order of the moments whose columns the run solved,
    /// `[scf.response] moment_derivatives`: 1 the dipole's, 2 the
    /// quadrupole's too, 3 the octupole's.
    #[must_use]
    pub fn highest(&self) -> usize {
        self.highest
    }

    /// The columns of the moments of `order` among the run's
    /// ([`columns`]); `None` past its highest order or at 0.
    fn order_range(&self, order: usize) -> Option<Range<usize>> {
        (1..=self.highest)
            .contains(&order)
            .then(|| columns(order - 1)..columns(order))
    }

    /// The static polarizability in its stationary form, `α_cd = 4
    /// (μ_c·Z^d + Z^c·r_Z^d)` (`M Z^c = μ_c,vo`, `r_Z^d = μ_d,vo − M Z^d`),
    /// symmetrized, three rows of three, `α_cd` at `3 c + d`, in bohr³
    /// (e² bohr² / hartree) (`docs/hessian.md`, "Intensities"): off its
    /// exact value by `4 r_Z^c·M⁻¹ r_Z^d`, second order in the dipole's
    /// columns' residuals.
    #[must_use]
    pub fn polarizability(&self) -> &[f64] {
        &self.polarizability
    }

    /// S^x, the skeleton F^(x) and G(D^x) at the total first-order density
    /// `D^x = D_U^x − D_S^x`, whole in the MO basis: each `n_mo n_mo × 3
    /// n_atom` column-major, `X^x_pq = C_pᵀ X C_q` at `p + n_mo q` of column
    /// x. Kept under `[mp2]` with `[hessian]`, the DF-MP2 Hessian's
    /// chain (`docs/mp2_hessian.md`, "What it holds"); empty otherwise.
    #[must_use]
    pub fn stacks(&self) -> [&[f64]; 3] {
        self.whole.each_ref().map(|s| &s[..])
    }

    /// U's frozen-active block, `U^x_cj = (F^(x)_cj + G(D^x)_cj − ε_j
    /// S^x_cj) / (ε_j − ε_c)` (`docs/mp2_hessian.md`, "The first-order
    /// response"), `n_frozen n_act × 3 n_atom` column-major, `U^x_cj` at
    /// `c + n_frozen (j − n_frozen)` of column x, with the run's method's
    /// `frozen_core`, `[ccsd]`'s or `[mp2]`'s, `n_frozen` orbitals and the
    /// `n_act` other occupied ones. Empty unless the stacks are kept ([`Self::stacks`]) and an
    /// orbital is frozen.
    #[must_use]
    pub fn frozen_active(&self) -> &[f64] {
        &self.frozen_active
    }

    /// A field component's first-order quantities whole in the MO basis,
    /// `[U^F, μ, G(D^F)]` (`docs/mp2_hessian.md`, "The dipole
    /// derivative"): U^F the orbitals' response to the field F_c over every
    /// orbital pair, `U^F_vo = −Z^c`; `μ_c` the dipole integrals about the
    /// xyz frame's origin, the field's `F^[F]`; and `G(D^F)` at its
    /// first-order density. Each `n_mo n_mo × 3` column-major, element
    /// `(p, q)` at `p + n_mo q` of column c: with `S^[F] = 0`, a nuclear
    /// coordinate's U^x, F^(x) and G(D^x) of [`Self::stacks`]. Kept with
    /// the stacks; empty otherwise.
    #[must_use]
    pub fn field(&self) -> [&[f64]; 3] {
        self.field.each_ref().map(|s| &s[..])
    }

    /// `[S^x, F^[x]]` whole in the MO basis: the overlap derivative and
    /// the first-order Fock matrix `F^[x] = F^(x) + G(D^x)` at the total
    /// first-order density `D^x = D_U^x − D_S^x`, every block, its
    /// diagonal blocks as they come (no canonical condition), each `n_mo
    /// n_mo × 3 n_atom` column-major, `X^x_pq = C_pᵀ X C_q` at `p + n_mo
    /// q` of column x. On the vir-occ block `F^[x]_ai − ε_i S^x_ai + (ε_a
    /// − ε_i) U^x_ai` is the CPHF's residual `−r^x_ai`, `r^x = B^x − M
    /// U^x`. Kept where the cubic requests it (`docs/hessian.md`,
    /// "What it holds"); empty otherwise.
    #[must_use]
    pub fn first_order(&self) -> [&[f64]; 2] {
        self.first_order.each_ref().map(|s| &s[..])
    }

    /// The most sweeps a CPHF block took.
    #[must_use]
    pub fn sweeps(&self) -> usize {
        self.sweeps
    }

    /// The most sweeps of a CPHF block whose product was fp32, before
    /// the solve's restart: none without `[eri] fp32_copy` and on a load.
    #[must_use]
    pub fn fp32_sweeps(&self) -> usize {
        self.fp32_sweeps
    }

    /// What the inner-outer CPHF did with `[scf.response]
    /// kept_pair_threshold` (`docs/hessian.md`, "The solver"), summed over
    /// the blocks: the most outer sweeps a block, the inner sweeps, the
    /// outer's exact fp64 product-columns and the inner's fp32 ones; zero
    /// without the key and on a load.
    #[must_use]
    pub fn inner_outer(&self) -> FlexibleCounts {
        self.inner_outer
    }

    /// The J/K calls the step made: on the fitted passes (`[scf.response]
    /// mo_store_product` off), one a batch for G(D_S^x), and one a sweep
    /// and one for the true residuals for each block's CPHF; keeping the
    /// stacks or the first-order Fock matrix, one more a batch for
    /// G(D^x). The MO store's products are no J/K call.
    #[must_use]
    pub fn passes(&self) -> usize {
        self.passes
    }

    /// The atoms a batch: the widest whose derivative J/K run and pass of
    /// its `3 s` response densities the ERI buffer `[eri] mem_per_gpu`
    /// gives holds; unset, the buffer is never under a run of one atom
    /// (`docs/hessian.md`, "What it holds").
    #[must_use]
    pub fn atoms(&self) -> usize {
        self.atoms
    }

    /// The line the run logs at `info` before its first batch, made with
    /// the plan: the atoms a batch of the molecule's, the batches, the bytes the batch
    /// was sized within, the key's value or, unset, the larger of the
    /// 2 GiB default and the plan's least; where the CPHF's block is wider
    /// than the batch, its coordinates and blocks (`docs/hessian.md`, "The
    /// CPHF's column block"); short of every atom, that a larger `[eri]
    /// mem_per_gpu` widens the batch and the value that holds every atom
    /// in one (`docs/measured/hessian.md`, "The atom batch's width"); and, where
    /// `hessian_shell` holds `M¹` alone of the first
    /// derivatives, that the run builds S^x, T^x and V^x a batch at a time
    /// (`docs/hessian.md`, "The one-electron store"). The width is never
    /// read off what the card has left (`docs/memory.md`, "Batched only"),
    /// so an unset key runs a large molecule at the narrowest batch, and
    /// this line says so.
    #[must_use]
    pub fn batch(&self) -> &str {
        &self.batch
    }
}

/// The frozen orbitals of U's frozen-active block under `config`: the
/// run's method's `frozen_core` count, `[ccsd]`'s under `[ccsd]` and
/// `[mp2]`'s otherwise, when a reader requests the stacks, else none.
fn frozen(config: &Config, dims: &Dims, request: &ResponseRequest) -> usize {
    if !request.stacks {
        0
    } else if config.written::<crate::CcsdStep>() {
        config.options::<crate::CcsdStep>().frozen(dims)
    } else {
        config.options::<crate::Mp2Step>().frozen(dims)
    }
}

pub(crate) use fb_scf::hessian_response::DIPOLE;

/// The highest order of the moments whose columns the run solves:
/// `[scf.response] moment_derivatives`, 1 without the table; the
/// `hessian` step's budget reads it too.
pub(crate) fn highest(config: &Config) -> usize {
    config.options::<HessianResponseStep>().moment_derivatives
}

/// Whether a batch of the run makes fitted J/K calls over its response
/// densities: `[scf.response] mo_store_product` off, whose G(D_S^x) and CPHF
/// products are such passes, or the whole stacks or the first-order Fock
/// matrix requested ([`ResponseRequest`]), whose G(D^x) is one. Otherwise both are the MO
/// store's (`docs/hessian.md`, "The CPHF's product from the MO store"),
/// the derivative J/K run is the batch's one call over the fitted tensor,
/// and nothing of the batch is sized for a pass's `n_ao²` J and K.
fn fitted_passes(config: &Config, request: &ResponseRequest) -> bool {
    !mo_store::product(config) || request.stacks || request.first_order
}

/// The `(device, pinned)` bytes of a `hessian_response` batch of `s`
/// atoms at aux batches of one row, what the step demands of the `eri`
/// step, which hands it [`EriManager::new`] as its `least`: the batch's derivative J/K run
/// ([`EriManager::jk_derivative_least`]), and, where the batch makes
/// fitted passes ([`fitted_passes`]), the larger, each, of it and its pass
/// of `3 s` response densities and the moments' ([`columns`])
/// ([`EriManager::jk_least`], each a left factor of `n_occ` columns with
/// its own sum). So the buffer's staging is
/// sized to the pass too, and a larger `[eri] mem_per_gpu` widens the
/// batch (`docs/measured/hessian.md`, "The atom batch's width").
///
/// [`EriManager::new`]: crate::EriManager::new
/// [`EriManager::jk_derivative_least`]: crate::EriManager::jk_derivative_least
/// [`EriManager::jk_least`]: crate::EriManager::jk_least
pub(crate) fn batch_least(
    shared: &Shared,
    request: &ResponseRequest,
    aux: &fb_basis::BasisSet,
    s: usize,
) -> (usize, usize) {
    let dims = &shared.dims;
    let ring = shared.options::<EriStep>().ring;
    let run = EriManager::jk_derivative_least(&dims.eri, aux, dims.n_beta, s);
    if !fitted_passes(&shared.config, request) {
        return run;
    }
    let m = columns(highest(&shared.config));
    let pass = EriManager::jk_least(&dims.eri, (Some(dims.n_beta), 1), (3 * s + m, ring));
    (run.0.max(pass.0), run.1.max(pass.1))
}

/// The atoms a batch of `hessian_response` takes: the widest admissible
/// `s` ([`widest`]) whose
/// [`batch_least`], its derivative J/K run and, making fitted passes
/// ([`fitted_passes`]), its pass of `3 s + m` response densities, m the
/// moments' ([`columns`]), at one
/// aux row, is within the Hessian's limit ([`eri_limit`]: the key, or
/// unset at least a batch of one atom), device and pinned; admissible,
/// every extent of the batch a 32-bit index and its pass, if it makes
/// one, held by the ERI buffer when the manager is made with its least
/// ([`EriManager::jk_densities`]); 0 when no batch of one atom fits,
/// which the step refuses. The step demands this batch's least of the
/// `eri` step, which makes the manager at it, so the two agree. The widest is the fastest: a response
/// pass costs by its densities, not by itself, and the derivative J/K
/// walks the aux atoms once a batch (`docs/measured/hessian.md`, "The atom batch's
/// width").
///
/// [`EriManager::jk_densities`]: crate::EriManager::jk_densities
pub(crate) fn atom_batch(shared: &Shared, request: &ResponseRequest, n_gpus: usize) -> usize {
    let (Some(aux), eri) = (shared.aux.as_ref(), shared.options::<EriStep>()) else {
        return 0;
    };
    let dims = &shared.dims;
    let (n, o) = (dims.n_ao, dims.n_beta);
    let (v, coordinates) = (n.saturating_sub(o), 3 * dims.n_atom);
    let limit = eri_limit(shared);
    let fitted = fitted_passes(&shared.config, request);
    let m = columns(highest(&shared.config));
    let fits_i32 = |e: Option<usize>| e.is_some_and(|e| i32::try_from(e).is_ok());
    let admissible: Vec<usize> = (1..=dims.n_atom)
        .filter(|&s| {
            let w = 3 * s;
            fits_i32(w.checked_mul(n * n))
                && fits_i32(coordinates.checked_mul(coordinates))
                && fits_i32((w + m).checked_mul(n * o.max(v)))
                && (!fitted
                    || EriManager::jk_densities(
                        &dims.eri,
                        (Some(o), 1),
                        (densities(dims), eri.ring),
                        eri.mem_per_gpu,
                        batch_least(shared, request, aux, s),
                        n_gpus,
                    ) >= w + m)
        })
        .collect();
    widest(&admissible, (limit, limit), |s| {
        batch_least(shared, request, aux, s)
    })
    .unwrap_or(0)
}

/// The step's scratch on gpu0 for batches of `atoms` atoms and CPHF
/// blocks of `block` coordinates, at what its readers requested
/// ([`ResponseSpans`]): one layout for `mem_budget`'s declaration, the
/// block's width ([`block`]) and the body's carving.
fn spans(
    shared: &Shared,
    request: &ResponseRequest,
    (atoms, block): (usize, usize),
) -> ResponseSpans {
    let dims = &shared.dims;
    ResponseSpans::new(
        &dims.eri,
        (dims.n_atom, dims.n_beta),
        (atoms, block, highest(&shared.config)),
        fitted_passes(&shared.config, request),
    )
}

/// The coordinates a CPHF block takes beside batches of `atoms` atoms
/// (`docs/hessian.md`, "The CPHF's column block"): over the triangle with
/// no fitted pass ([`fitted_passes`]) [`ResponseSpans::widest_block`],
/// else the batch's `3 atoms`.
fn block(shared: &Shared, request: &ResponseRequest, atoms: usize) -> usize {
    let (config, dims) = (&shared.config, &shared.dims);
    let explicit = config
        .options::<HessianResponseStep>()
        .explicit_orbital_hessian;
    if explicit != Some(true) || fitted_passes(config, request) {
        return 3 * atoms;
    }
    let (n_atom, o) = (dims.n_atom, dims.n_beta);
    ResponseSpans::widest_block(&dims.eri, (n_atom, o), (atoms, highest(config)))
}

impl Step<MainBus> for HessianResponseStep {
    const NAME: &'static str = "hessian_response";
    type Output = HessianResponseOutput;
    type Reads = (
        EriStep,
        ScfStep,
        Option<MoStoreStep>,
        HessianShellStep,
        OverlapStep,
    );
    type Request = ResponseRequest;

    fn slot(bus: &MainBus) -> &Slot<HessianResponseOutput> {
        &bus.hessian_response
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// Its calls' least of the ERI buffer: a batch of `atom_batch`'s atoms
    /// (`batch_least`) at what its readers requested of it; the explicit
    /// orbital Hessian's and the products from the MO store where
    /// `[scf.response]`'s keys ask for them.
    fn demands(shared: &Shared, gpus: usize, on: &mut Demands<'_, MainBus, Self>) {
        let (config, d, r) = (&shared.config, &shared.dims, on.requested());
        let Some(aux) = shared.aux.as_ref() else {
            return;
        };
        // Past the derivative kernels no batch: the step refuses the basis.
        let run = (EriManager::derivatives_reach(&d.eri).is_ok())
            .then(|| atom_batch(shared, &r, gpus))
            .filter(|&s| s > 0)
            .map_or((0, 0), |s| batch_least(shared, &r, aux, s));
        let orbitals = mo_store::orbitals(shared).ok();
        let explicit = config
            .options::<HessianResponseStep>()
            .explicit_orbital_hessian
            == Some(true);
        let ring = config.options::<EriStep>().ring;
        let hessian = orbitals
            .filter(|_| explicit)
            .map_or((0, 0), |o| EriManager::orbital_hessian_least(o, ring));
        let products = orbitals
            .filter(|_| mo_store::product(config))
            .map_or((0, 0), EriManager::mo_product_least);
        let kept = (orbitals.filter(|_| kept::threshold(shared).is_some()))
            .map_or((0, 0), |o| EriManager::kept_exchange_least(d.eri.n_aux, o));
        let (device, pinned) = [run, hessian, products, kept]
            .into_iter()
            .fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)));
        on.bytes(EriStep, device, pinned);
    }

    /// Its scratch on gpu0 (the gradient pass's records
    /// first, which the derivative J/K reads, then M¹, a batch's AO stacks,
    /// MO blocks, B and U, the solver's vectors and the pinned staging);
    /// the manager's lock and every GPU's; and on the heap U, B and `B̃`, the residuals, the moments'
    /// response terms and the MO stacks over every coordinate; with
    /// `[scf.response] explicit_orbital_hessian` the explicit orbital Hessian's
    /// triangle, `n_vo (n_vo + 1) / 2` doubles at `n_vo = n_vir n_occ`;
    /// keeping the stacks ([`HessianResponseOutput::stacks`]), the three whole MO stacks,
    /// `n_ao² × 3 n_atom` each, and U's frozen-active block, `n_frozen
    /// n_act × 3 n_atom`, and the field's U^F, μ and G(D^F)
    /// ([`HessianResponseOutput::field`]), `n_ao² × 3` each, on the heap
    /// alone; with the first-order Fock matrix requested, S^x and `F^[x]`
    /// ([`HessianResponseOutput::first_order`]), `n_ao² × 3 n_atom` each,
    /// on the heap alone.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, first.
    /// `InvalidConfig` with no `[eri]`, both stacks requested at once, and,
    /// loading, for a `hessian_response.json` that is not the record and a
    /// file the request keeps missing or misshapen. `Unsupported`
    /// for a basis past the derivative kernels' momenta
    /// ([`EriManager::derivatives_reach`]: g orbitals, l = 8 aux), with no
    /// virtual orbital, and, naming `[eri] mem_per_gpu` and its value, when the
    /// ERI buffer it gives holds no batch of one atom; with `[scf.response]
    /// explicit_orbital_hessian`, the triangle and the MO store past the
    /// host cap, naming their bytes and the cap's. So
    /// `--budget-only` and the plan refuse what the run would refuse after
    /// the SCF.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<HessianResponseOutput> {
        shared.config.refuse_conventional(Self::NAME)?;
        let request = budget.request::<ResponseRequest>();
        let (keep, first) = (request.stacks, request.first_order);
        if keep && first {
            return Err(Error::config(
                "hessian_response: the DF-MP2 Hessian's request keeps S^x, F^(x) and G(D^x) \
                 whole and apart, and the cubic's their sum F^[x]: one plan holds one",
            ));
        }
        if shared.options::<Self>().load {
            let record = read_record::<Self, Record>(shared, RECORD)?;
            record.check(highest(&shared.config), shared.dims.n_atom)?;
        }
        let aux = aux_basis::<Self>(shared)?;
        let dims = &shared.dims;
        EriManager::derivatives_reach(&dims.eri)?;
        let (n, o, x) = (dims.n_ao, dims.n_beta, 3 * dims.n_atom);
        if o >= n {
            return Err(Error::unsupported(format!(
                "{}: {o} occupied orbitals of {n} leave no virtual one to respond",
                Self::NAME
            )));
        }
        let atoms = atom_batch(shared, &request, budget.gpus());
        if atoms == 0
            || !EriManager::jk_derivative_fits(
                &dims.eri,
                aux,
                Some(eri_limit(shared)),
                o,
                budget.gpus(),
            )
        {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {}: the ERI buffer it gives holds no {} batch of one atom, \
                 its derivative J/K run and a pass of its three response densities at one aux \
                 row; raise it",
                eri_limit(shared),
                Self::NAME
            )));
        }
        let store = store_len(shared, (o, n - o))?;
        let block = block(shared, &request, atoms);
        let gpus = budget.gpus();
        let (spans, kept) = kept::plan(shared, spans(shared, &request, (atoms, block)), gpus)?;
        kept::declare(budget, kept.as_ref());
        budget.scratch(GPU0, Kind::Device, spans.device_bytes());
        budget.scratch(GPU0, Kind::Pinned, spans.pinned_bytes());
        lock_eri_and_every_gpu(budget);
        let highest = highest(&shared.config);
        let m = columns(highest);
        let (vo, k) = ((n - o) * o, 3 * atoms + m);
        let nf = frozen(&shared.config, &shared.dims, &request);
        let whole = if keep { n * n * x } else { 0 };
        let out = HessianResponseOutput {
            u: budget.heap(vo * x),
            residuals: budget.heap(x + m),
            s_po: budget.heap(n * o * x),
            f_po: budget.heap(n * o * x),
            g_po: budget.heap(n * o * x),
            b: budget.heap(vo * x),
            stationary: budget.heap(vo * x),
            moment_response: budget.heap(m * x),
            highest,
            polarizability: [0.0; DIPOLE * DIPOLE],
            weights: budget.heap(2 * k * k),
            atoms,
            block,
            batch: batch_line(shared, &request, (atoms, block)),
            store: budget.heap(store),
            whole: std::array::from_fn(|_| budget.heap(whole)),
            frozen_active: budget.heap(nf * o.saturating_sub(nf) * x),
            field: std::array::from_fn(|_| budget.heap(if keep { n * n * DIPOLE } else { 0 })),
            first_order: std::array::from_fn(|_| budget.heap(if first { n * n * x } else { 0 })),
            sweeps: 0,
            fp32_sweeps: 0,
            passes: 0,
            products: 0,
            inner_outer: FlexibleCounts::default(),
            request,
        };
        files::check_kept::<Self>(&out, shared)?;
        Ok(out)
    }

    /// [`fb_scf::hessian_response::run`], at the plan's batch, after its
    /// line.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`; the body's.
    fn compute(
        out: &mut HessianResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let side = side(streams, Self::NAME)?;
        let table = shared.options::<HessianResponseStep>();
        let aux = aux_basis::<Self>(shared)?;
        let (dims, n) = (&shared.dims, shared.dims.n_ao);
        let (scf, manager) = (view.read(ScfStep), view.read(EriStep));
        let manager = manager.fitted()?;
        let store = view.read(HessianShellStep);
        let derivatives = if holds_first_derivatives(shared) {
            let stores = [
                store.overlap_first(),
                store.kinetic_first(),
                store.potential_first(),
            ];
            FirstDerivatives::Stored(store.layout(), stores)
        } else {
            FirstDerivatives::Built(&shared.molecule)
        };
        // The MO store, which this step's options ask the plan for, and
        // the inner-outer CPHF's kept exchange over it.
        let mo = view.read_optional(MoStoreStep);
        let mo = mo.as_ref().map(|mo| (mo.oo(), mo.vo(), mo.vv()));
        let gpus = streams.gpus().len();
        let request = (out.atoms, out.block);
        let (spans, kept) = kept::plan(shared, spans(shared, &out.request, request), gpus)?;
        let s = view.read(OverlapStep);
        let scratches = (scratch, kept, gpus);
        let inner = kept::build(held, shared, scratches, (&scf, s.s()), manager, mo)?;
        let options = Options {
            tolerance: out.request.tolerance(table.tolerance),
            max_iterations: table.max_iterations,
            fp32: shared.options::<EriStep>().fp32_copy,
            mo_store_product: mo_store::product(&shared.config),
            origin: ORIGIN,
        };
        let heap = ResponseHeap {
            s_po: &mut out.s_po,
            f_po: &mut out.f_po,
            g_po: &mut out.g_po,
            b: &mut out.b,
            u: &mut out.u,
            stationary: &mut out.stationary,
            residuals: &mut out.residuals,
            moment_response: &mut out.moment_response,
            polarizability: &mut out.polarizability,
            whole: out.whole.each_mut().map(|s| &mut s[..]),
            frozen_active: &mut out.frozen_active,
            field: out.field.each_mut().map(|s| &mut s[..]),
            first_order: out.first_order.each_mut().map(|s| &mut s[..]),
        };
        progress(format_args!("{}", out.batch));
        let counts = &mut out.inner_outer;
        (
            out.sweeps,
            out.fp32_sweeps,
            out.passes,
            out.products,
            *counts,
        ) = run(
            held,
            side,
            (spans, scratch),
            (manager, &dims.eri, &shared.basis, aux),
            shared.host_pool(),
            (part(scf.c_device(), 0, n * n), scf.epsilon()),
            (store.metric_first(), derivatives),
            mo,
            inner,
            (dims.n_atom, frozen(&shared.config, dims, &out.request)),
            (Self::NAME, &options),
            (heap, &mut out.store, &mut out.weights),
            progress,
        )?;
        Ok(())
    }

    /// The step's files in place of the work (the generic load), and the
    /// J/K weights rebuilt, as a run makes them.
    ///
    /// # Errors
    /// The generic load's.
    fn load(
        out: &mut HessianResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        OrbitalHessian::weights(&mut out.weights, 3 * out.atoms + columns(out.highest));
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &HessianResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// One line of the step's progress at `info`, flushed at once, so a run
/// stopped part way (a time cap's SIGTERM skips the logger's flush at
/// exit) says how far it got.
fn progress(args: std::fmt::Arguments<'_>) {
    log::info!("hessian_response: {args}");
    fb_core::log::flush();
}

/// [`HessianResponseOutput::batch`] at batches of `atoms` atoms and CPHF
/// blocks of `block` coordinates. The
/// bytes that hold every atom are the larger, device or pinned, of a batch
/// of them all's [`batch_least`], the least `[eri] mem_per_gpu` at which
/// [`atom_batch`] takes one batch, and the path of the first derivatives
/// ([`holds_first_derivatives`]).
fn batch_line(
    shared: &Shared,
    request: &ResponseRequest,
    (atoms, block): (usize, usize),
) -> String {
    let n_atom = shared.dims.n_atom;
    let set = shared.options::<EriStep>().mem_per_gpu;
    let key = match set {
        Some(_) => String::from("[eri] mem_per_gpu"),
        None => format!(
            "[eri] mem_per_gpu unset: the larger of {} GiB and the plan's least",
            DEFAULT_MEM_PER_GPU >> 30
        ),
    };
    let wider = match shared.aux.as_ref() {
        Some(aux) if atoms < n_atom => {
            let whole = batch_least(shared, request, aux, n_atom);
            format!(
                "; a larger [eri] mem_per_gpu widens the batch, and {} holds every atom",
                whole.0.max(whole.1)
            )
        }
        _ => String::new(),
    };
    let built = if holds_first_derivatives(shared) {
        ""
    } else {
        "; S^x, T^x and V^x built a batch at a time, past the host cap or [hessian_shell] \
         one_electron_bytes, where hessian_shell holds M¹ alone of the first derivatives"
    };
    let x = 3 * n_atom;
    let wide = if block > 3 * atoms {
        format!(
            "; the CPHF over the explicit orbital Hessian in blocks of {block} of the {x} \
             coordinates, {} blocks, the widest {} B more of the step's scratch holds",
            x.div_ceil(block),
            ResponseSpans::BLOCK_ROOM
        )
    } else {
        String::new()
    };
    format!(
        "{x} coordinates in batches of {atoms} of the {n_atom} atoms, {} batches, the widest the \
         ERI buffer holds within {} B ({key}){wide}{wider}{built}",
        n_atom.div_ceil(atoms.max(1)),
        eri_limit(shared)
    )
}

/// The stream on gpu0 of the step named `step`, which its copies run on:
/// forked from gpu0's stream behind the work a copy must follow, and
/// joined into it ahead of the work that reads an upload, so a copy's
/// `Pending` borrows no BLAS handle's stream. `response_hessian`'s too.
///
/// # Errors
/// `InvalidConfig` when the step has no stream on gpu0: a plan with no
/// device.
pub(crate) fn side<'s>(streams: &'s StepStreams, step: &str) -> Result<&'s ForkStream> {
    streams
        .gpus()
        .iter()
        .find(|g| g.gpu() == GPU0)
        .and_then(|g| g.streams().first())
        .ok_or_else(|| Error::config(format!("the {step} step runs on a device")))
}

/// `hessian_response.json` and the arrays' files, each in C order as the
/// `Output` holds it (the module doc's "Its files"): the seven of every
/// plan; the seven more the DF-MP2 Hessian's chain reads, kept where the
/// readers' request keeps the stacks; and S^x and `F^[x]` whole, kept
/// where it asks the first-order Fock matrix, S^x's file the first of the
/// stacks' where those are kept instead.
impl Entry for HessianResponseStep {
    type Options = options::HessianResponseTable;
    const TABLE: &'static str = "scf.response";
    #[expect(
        clippy::too_many_lines,
        reason = "a table of the step's files, one entry a file with its shape and its home"
    )]
    fn files(config: &Config, dims: &Dims) -> Vec<File<HessianResponseOutput>> {
        type O = HessianResponseOutput;
        type Kept = Option<fn(&O) -> bool>;
        let (n, o, x) = (dims.n_ao, dims.n_beta, 3 * dims.n_atom);
        let (v, nf) = (
            n.saturating_sub(o),
            config.options::<crate::Mp2Step>().frozen(dims),
        );
        let record = File::<O>::record(
            RECORD,
            |out, _| {
                let mut record = json!({
                    "sweeps": out.sweeps,
                    "passes": out.passes,
                    "dipole_response": out.moment_response(1),
                    "dipole_residuals": out.moment_residuals(1),
                    "polarizability": out.polarizability(),
                });
                for (order, name) in (2..=out.highest).zip(&MOMENTS[1..]) {
                    record[format!("{name}_response")] = json!(out.moment_response(order));
                    record[format!("{name}_residuals")] = json!(out.moment_residuals(order));
                }
                record
            },
            |out, shared, record| {
                let record: Record = read_back::<HessianResponseStep, _>(RECORD, record)?;
                record.check(out.highest, shared.dims.n_atom)?;
                (out.sweeps, out.passes) = (record.sweeps, record.passes);
                let x = out.coordinates();
                for order in 1..=out.highest {
                    let (response, residuals) = record.order(order);
                    let (start, end) = (columns(order - 1), columns(order));
                    out.moment_response[x * start..x * end].copy_from_slice(response);
                    out.residuals[x + start..x + end].copy_from_slice(residuals);
                }
                out.polarizability = record.polarizability;
                Ok(())
            },
        );
        let names = [
            ("orbital_response.npy", Vec::from([x, o, v])),
            ("cphf_residuals.npy", Vec::from([x])),
            ("overlap_derivative_mo.npy", Vec::from([x, o, n])),
            ("fock_derivative_mo.npy", Vec::from([x, o, n])),
            ("overlap_density_two_electron_mo.npy", Vec::from([x, o, n])),
            ("cphf_right_hand_side.npy", Vec::from([x, o, v])),
            ("cphf_stationary_right_hand_side.npy", Vec::from([x, o, v])),
            ("overlap_derivative_whole_mo.npy", Vec::from([x, n, n])),
            ("fock_derivative_whole_mo.npy", Vec::from([x, n, n])),
            (
                "first_order_two_electron_whole_mo.npy",
                Vec::from([x, n, n]),
            ),
            (
                "frozen_active_orbital_response.npy",
                Vec::from([x, o.saturating_sub(nf), nf]),
            ),
            ("field_orbital_response.npy", Vec::from([DIPOLE, n, n])),
            ("dipole_whole_mo.npy", Vec::from([DIPOLE, n, n])),
            ("field_two_electron_whole_mo.npy", Vec::from([DIPOLE, n, n])),
            ("first_order_fock_whole_mo.npy", Vec::from([x, n, n])),
        ];
        // Held always, the seven; S^x whole, the stacks' or the first-order
        // pair's; the six more of the stacks; and `F^[x]`.
        let stacks: Kept = Some(|o| o.request.stacks);
        let first: Kept = Some(|o| o.request.first_order);
        let arrays: [(HostArray<O>, Kept); 15] = [
            ((|o| &o.u, |o| &mut o.u), None),
            (
                (
                    |o| &o.residuals[..o.coordinates()],
                    |o| {
                        let x = o.coordinates();
                        &mut o.residuals[..x]
                    },
                ),
                None,
            ),
            ((|o| &o.s_po, |o| &mut o.s_po), None),
            ((|o| &o.f_po, |o| &mut o.f_po), None),
            ((|o| &o.g_po, |o| &mut o.g_po), None),
            ((|o| &o.b, |o| &mut o.b), None),
            ((|o| &o.stationary, |o| &mut o.stationary), None),
            (
                (
                    |o| {
                        if o.request.stacks {
                            &o.whole[0]
                        } else {
                            &o.first_order[0]
                        }
                    },
                    |o| {
                        if o.request.stacks {
                            &mut o.whole[0]
                        } else {
                            &mut o.first_order[0]
                        }
                    },
                ),
                Some(|o| o.request.stacks || o.request.first_order),
            ),
            ((|o| &o.whole[1], |o| &mut o.whole[1]), stacks),
            ((|o| &o.whole[2], |o| &mut o.whole[2]), stacks),
            ((|o| &o.frozen_active, |o| &mut o.frozen_active), stacks),
            ((|o| &o.field[0], |o| &mut o.field[0]), stacks),
            ((|o| &o.field[1], |o| &mut o.field[1]), stacks),
            ((|o| &o.field[2], |o| &mut o.field[2]), stacks),
            ((|o| &o.first_order[1], |o| &mut o.first_order[1]), first),
        ];
        let mut files = Vec::from([record]);
        files.extend(
            names
                .into_iter()
                .zip(arrays)
                .map(|((name, shape), (a, kept))| {
                    let file = File::host(name, shape, true, a);
                    match kept {
                        Some(held) => file.kept(held),
                        None => file,
                    }
                }),
        );
        files
    }

    /// The MO store where its options ask for it ([`mo_store::wanted`]).
    fn requests(shared: &Shared) -> Vec<&'static str> {
        let wanted = mo_store::wanted(&shared.config);
        Vec::from_iter(wanted.then_some(MoStoreStep::NAME))
    }

    fn lines(out: &HessianResponseOutput, shared: &Shared) -> Vec<String> {
        let largest = out.residuals.iter().fold(0.0_f64, |m, r| m.max(*r));
        Vec::from([format!(
            "hessian_response: {} coordinates in batches of {} atoms, CPHF in blocks of {} \
             coordinates at most {} sweeps a block ({} fp32), largest residual {largest:.2e}, {} \
             J/K calls{}{}",
            3 * shared.dims.n_atom,
            out.atoms,
            out.block,
            out.sweeps,
            out.fp32_sweeps,
            out.passes,
            if out.store.is_empty() {
                String::new()
            } else {
                format!(
                    ", {} products over an explicit orbital Hessian of {} bytes",
                    out.products,
                    8 * out.store.len()
                )
            },
            kept::line(shared, out.inner_outer)
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fb_core::error_handling::ErrorKind;
    use fb_core::primitives::triangle_len;

    /// A batch's least in cc-pVDZ / cc-pVDZ-JKFIT, water at one atom and
    /// at every atom: with the products from the MO store, the default,
    /// its derivative J/K run alone; with `[scf.response] mo_store_product =
    /// false`, and with the whole stacks requested beside `[mp2]`, the larger,
    /// device and pinned each, of the run and its pass of `3 s + 3`
    /// response densities at one aux row (`docs/hessian.md`, "What it
    /// holds"). Here the run is the larger of the two, so the three agree.
    #[test]
    fn a_batch_s_least_holds_a_pass_only_where_the_batch_makes_one() {
        use fb_core_gpu::budget::Backing;
        use fb_core_gpu::flow::Bus;

        let least = |hessian: &str, mp2: bool, s: usize| {
            let text = format!(
                "[scf]\n[hessian]\n[molecule]\nxyz = \"benzene.xyz\"\n[basis]\n\
                 name = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n{hessian}"
            );
            let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
            let mut config = Config::parse(&text, &dir).unwrap();
            config.output = None;
            if mp2 {
                config.set_table("mp2", "").unwrap();
            }
            let bus = MainBus::setup(config, Backing::Dry).unwrap();
            let shared = bus.shared();
            let (dims, aux) = (&shared.dims, shared.aux.as_ref().unwrap());
            let run = EriManager::jk_derivative_least(&dims.eri, aux, dims.n_beta, s);
            let pass = EriManager::jk_least(&dims.eri, (Some(dims.n_beta), 1), (3 * s + DIPOLE, 2));
            let request = if mp2 {
                ResponseRequest::FITTED
            } else {
                ResponseRequest::default()
            };
            (batch_least(shared, &request, aux, s), run, pass)
        };
        for s in [1, 3] {
            let (store, run, pass) = least("", false, s);
            println!("water, {s} atom(s): the run {run:?}, the pass {pass:?}");
            assert_eq!(store, run, "at {s} atoms");
            let fitted = (run.0.max(pass.0), run.1.max(pass.1));
            let off = "[scf.response]\nmo_store_product = false\n";
            assert_eq!(least(off, false, s).0, fitted, "the key off, at {s} atoms");
            assert_eq!(
                least("", true, s).0,
                fitted,
                "the stacks kept, at {s} atoms"
            );
        }
    }

    /// `[scf.response] explicit_orbital_hessian` unset is on under `[scf]`
    /// and `[mp2]` with `[hessian]` where the triangle and the MO store fit
    /// the host cap, to the byte, and off a byte under it; set, it is kept;
    /// under `[cubic]` alone it stays unset, off (`docs/hessian.md`, "The
    /// explicit orbital Hessian").
    #[test]
    fn the_hessian_takes_the_triangle_where_the_host_holds_it() {
        use fb_core_gpu::budget::Backing;
        use fb_core_gpu::flow::Bus;

        let setup = |method: &str, property: &str, keys: &str| {
            let text = format!(
                "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\n\
                 name = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n[{method}]\n\
                 [{property}]\n{keys}"
            );
            let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
            let mut config = Config::parse(&text, &dir).unwrap();
            config.output = None;
            MainBus::setup(config, Backing::Dry).unwrap()
        };
        let key = |bus: &MainBus| {
            let hessian = bus.shared().config.options::<HessianResponseStep>();
            hessian.explicit_orbital_hessian
        };
        let bus = setup("scf", "hessian", "");
        assert_eq!(key(&bus), Some(true), "[scf] with [hessian]");
        assert_eq!(key(&setup("mp2", "hessian", "")), Some(true), "[mp2]");
        assert_eq!(key(&setup("scf", "cubic", "")), None, "[cubic]");
        let off = "[scf.response]\nexplicit_orbital_hessian = false\n";
        for method in ["scf", "mp2"] {
            let held = key(&setup(method, "hessian", off));
            assert_eq!(held, Some(false), "false kept under [{method}]");
        }

        let shared = bus.shared();
        let dims = &shared.dims;
        let (o, v) = (dims.n_beta, dims.n_ao - dims.n_beta);
        let [_, store, blocks] = triangle(dims.eri.n_aux, (o, v)).map(Option::unwrap);
        let both = (store + blocks) as u64;
        for (cap, on) in [(both, true), (both - 1, false)] {
            let mut config = shared.config.clone();
            config
                .options_mut::<HessianResponseStep>()
                .explicit_orbital_hessian = None;
            options::resolve_explicit(&mut config, dims, cap);
            let held = config
                .options::<HessianResponseStep>()
                .explicit_orbital_hessian;
            assert_eq!(
                held,
                Some(on),
                "at a host cap of {cap} bytes, {both} wanted"
            );
        }
    }

    /// `[scf]` with `[hessian]` over `xyz` in cc-pVDZ / cc-pVDZ-JKFIT, its
    /// `[scf.response]` and `[eri] mem_per_gpu` as given, budgeted dry by
    /// the step alone: the atoms a batch and the coordinates a CPHF block.
    fn batch_and_block(xyz: &str, keys: &str, mem: Option<u64>) -> (usize, usize) {
        use fb_core_gpu::budget::Backing;
        use fb_core_gpu::flow::Bus;

        let text = format!(
            "[scf]\n[hessian]\n[molecule]\nxyz = \"{xyz}\"\n[basis]\nname = \"cc-pvdz\"\n\
             [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf.response]\n{keys}"
        );
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
        let mut config = Config::parse(&text, &dir).unwrap();
        config.output = None;
        config.options_mut::<EriStep>().mem_per_gpu = mem;
        let bus = MainBus::setup(config, Backing::Dry).unwrap();
        let budget = bus.ledger().budget(HessianResponseStep::NAME);
        let out = HessianResponseStep::mem_budget(bus.shared(), &budget).unwrap();
        (out.atoms, out.block)
    }

    /// The least `[eri] mem_per_gpu` at which water's batch is one atom:
    /// the larger kind of a one-atom batch's least ([`batch_least`]).
    fn one_atom(keys: &str) -> u64 {
        use fb_core_gpu::budget::Backing;
        use fb_core_gpu::flow::Bus;

        let text = format!(
            "[scf]\n[hessian]\n[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
             [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf.response]\n{keys}"
        );
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
        let mut config = Config::parse(&text, &dir).unwrap();
        config.output = None;
        let bus = MainBus::setup(config, Backing::Dry).unwrap();
        let shared = bus.shared();
        let least = batch_least(
            shared,
            &ResponseRequest::default(),
            shared.aux.as_ref().unwrap(),
            1,
        );
        least.0.max(least.1) as u64
    }

    /// The CPHF's block (`docs/hessian.md`, "The CPHF's column block"):
    /// under the triangle, water's Hessian at the `[eri] mem_per_gpu` of
    /// a one-atom batch solves its nine coordinates in one block, wider
    /// than the batch's three, where the step's scratch at that width
    /// fits the same bytes; the MO store's products and the fitted passes
    /// keep the batch's block at the same limit, so their plans are
    /// unchanged. Unset, every atom is one batch and one block; gly10's
    /// unset is a batch of one atom and a block past it.
    #[test]
    fn the_triangle_s_cphf_block_is_wider_than_a_one_atom_batch() {
        let triangle = "explicit_orbital_hessian = true\n";
        let store = "explicit_orbital_hessian = false\n";
        let fitted = "explicit_orbital_hessian = true\nmo_store_product = false\n";
        let mem = one_atom(triangle);
        println!("water at a one-atom batch's {mem} B");
        assert_eq!(batch_and_block("h2o.xyz", triangle, Some(mem)), (1, 9));
        assert_eq!(batch_and_block("h2o.xyz", store, Some(mem)), (1, 3));
        let fitted_mem = one_atom(fitted);
        assert_eq!(batch_and_block("h2o.xyz", fitted, Some(fitted_mem)), (1, 3));
        assert_eq!(batch_and_block("h2o.xyz", triangle, None), (3, 9));
        // gly10 at the defaults: the narrowest batch, and a block of a
        // third of its 219 coordinates (`docs/hessian.md`, "The CPHF's
        // column block").
        let (atoms, block) = batch_and_block("gly10.xyz", triangle, None);
        println!("gly10: batches of {atoms} atoms, CPHF blocks of {block} coordinates");
        assert!(atoms == 1 && block > 3, "{atoms} atoms, a block of {block}");
    }

    /// Benzene's DF-MP2 Hessian in cc-pVDZ / cc-pVDZ-JKFIT at the
    /// defaults, writing nothing.
    fn mp2_benzene_config() -> Config {
        let text = "[mp2]\n[hessian]\n[molecule]\nxyz = \"benzene.xyz\"\n[basis]\n\
                    name = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
        let mut config = Config::parse(text, &dir).unwrap();
        config.output = None;
        config
    }

    /// Benzene's DF-MP2 Hessian in cc-pVDZ / cc-pVDZ-JKFIT, `[scf.response]
    /// explicit_orbital_hessian` (absent for `None`) and `mo_store_product`
    /// as given, at a host cap of `cap_mib`, through [`crate::run`] dry:
    /// its host heap and the `explicit_orbital_hessian` the plan holds, or
    /// the refusal.
    fn mp2_benzene(
        (explicit, product): (Option<bool>, bool),
        cap_mib: Option<u64>,
    ) -> Result<(u64, Option<bool>)> {
        use fb_core_gpu::budget::Backing;
        use fb_core_gpu::flow::Bus;

        let mut config = mp2_benzene_config();
        let hessian = config.options_mut::<HessianResponseStep>();
        (hessian.explicit_orbital_hessian, hessian.mo_store_product) = (explicit, product);
        config.resources.host_cap_mib = cap_mib;
        let run = crate::run(config, Backing::Dry)?;
        let shared = run.plan.bus().shared();
        let held = shared.config.options::<HessianResponseStep>();
        Ok((
            run.plan.bus().ledger().heap_total(),
            held.explicit_orbital_hessian,
        ))
    }

    /// The check of `docs/rules/scf.md`'s row of `[scf.response] mo_store_product`
    /// under `[mp2]` with `[hessian]`: at the defaults, a host cap a MiB under the
    /// least that holds benzene's plan, where the unset triangle is on and
    /// the store with it, is refused at planning time, `Allocation`, the
    /// message naming both keys, the store's bytes and the cap, and that
    /// the two off take the fitted passes, whose plan that cap holds; at
    /// the least the plan is the triangle's. No plan is made again.
    /// Benzene, not water: water's triangle, `(n_occ n_vir)²` halves, is
    /// tens of KiB, and both plans land in one whole MiB.
    ///
    /// The least is bisected from the heap's MiB, under which no plan fits,
    /// to a cap that holds it, doubled from twice that.
    #[test]
    fn the_mp2_hessian_s_store_past_the_host_cap_is_refused_by_name() {
        let defaults = (None, true);
        let (with, held) = mp2_benzene(defaults, None).unwrap();
        assert_eq!(held, Some(true), "the triangle, unset and roomy");
        let mib = |bytes: u64| bytes.div_ceil(1 << 20);
        let mut hi = 2 * mib(with);
        while mp2_benzene(defaults, Some(hi)).is_err() {
            hi *= 2;
        }
        let mut lo = mib(with);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if mp2_benzene(defaults, Some(mid)).is_ok() {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        assert_eq!(
            mp2_benzene(defaults, Some(lo)).unwrap(),
            (with, Some(true)),
            "at the least, the triangle"
        );
        let under = lo - 1;
        let error = mp2_benzene(defaults, Some(under)).unwrap_err();
        let text = error.to_string();
        assert_eq!(error.kind, ErrorKind::Allocation, "{text}");
        let bus = MainBus::setup(mp2_benzene_config(), fb_core_gpu::budget::Backing::Dry).unwrap();
        let d = &fb_core_gpu::flow::Bus::shared(&*bus).dims;
        let [oo, vo, vv, chunk] =
            EriManager::mo_store_lens(d.eri.n_aux, (d.n_beta, d.n_ao - d.n_beta)).unwrap();
        let store = 8 * (oo + vo + vv + chunk);
        for named in [
            "[scf.response] mo_store_product = true".to_owned(),
            format!("takes {store} bytes"),
            format!("host cap's {} bytes", under << 20),
            "mo_store_product = false and explicit_orbital_hessian = false take the fitted \
             passes"
                .to_owned(),
        ] {
            assert!(text.contains(&named), "{named:?} in {text}");
        }
        assert!(
            mp2_benzene((Some(false), false), Some(under)).is_ok(),
            "the cap holds the fitted passes' plan"
        );
    }

    /// The cubic's request (`docs/hessian.md`, "What it holds"): its two
    /// whole stacks' files held after the record and the seven, and two
    /// more heap stacks of `n_ao² × 3 n_atom` on the budget; none without
    /// it.
    #[test]
    fn the_first_order_request_adds_its_two_stacks() {
        use fb_core_gpu::budget::Backing;
        use fb_core_gpu::flow::Bus;

        let text = "[scf]\n[hessian]\n[molecule]\nxyz = \"h2o.xyz\"\n[basis]\n\
                    name = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
        let mut config = Config::parse(text, &dir).unwrap();
        config.output = None;
        let bus = MainBus::setup(config.clone(), Backing::Dry).unwrap();
        let shared = bus.shared();
        let (n, x) = (shared.dims.n_ao, 3 * shared.dims.n_atom);
        let first = ResponseRequest {
            first_order: true,
            ..ResponseRequest::default()
        };
        let files = |r: &ResponseRequest| {
            let budget = bus
                .ledger()
                .budget(HessianResponseStep::NAME)
                .with_request(r);
            let out = HessianResponseStep::mem_budget(shared, &budget).unwrap();
            (HessianResponseStep::files(&shared.config, &shared.dims).into_iter())
                .filter(|f| f.held(&out))
                .map(|f| (f.name, f.shape))
                .collect::<Vec<_>>()
        };
        let (before, after) = (files(&ResponseRequest::default()), files(&first));
        assert_eq!(before.len(), 8, "the record and the seven arrays");
        assert_eq!(after[..8], before[..]);
        assert_eq!(
            after[8..],
            [
                ("overlap_derivative_whole_mo.npy", Vec::from([x, n, n])),
                ("first_order_fock_whole_mo.npy", Vec::from([x, n, n])),
            ]
        );
        let heap = |r: &ResponseRequest| {
            let bus = MainBus::setup(config.clone(), Backing::Dry).unwrap();
            let budget = bus
                .ledger()
                .budget(HessianResponseStep::NAME)
                .with_request(r);
            HessianResponseStep::mem_budget(bus.shared(), &budget).unwrap();
            bus.ledger().heap_total()
        };
        assert_eq!(
            heap(&first) - heap(&ResponseRequest::default()),
            (2 * n * n * x * size_of::<f64>()) as u64,
            "the two stacks on the heap"
        );
    }

    /// `[scf]` with `[hessian]` on water in cc-pVDZ / cc-pVDZ-JKFIT with
    /// `keys` under `[scf.response]` and `[resources]`'s written device
    /// cap: the setup, or its refusal.
    fn kept_water(keys: &str, device_mib: Option<u64>) -> Result<crate::Run> {
        kept_run("h2o.xyz", keys, device_mib)
    }

    /// [`kept_water`] on the molecule `xyz`.
    fn kept_run(xyz: &str, keys: &str, device_mib: Option<u64>) -> Result<crate::Run> {
        use fb_core_gpu::budget::Backing;

        let text = format!(
            "[scf]\n[hessian]\n[molecule]\nxyz = \"{xyz}\"\n[basis]\nname = \"cc-pvdz\"\n\
             [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf.response]\n{keys}"
        );
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
        let mut config = Config::parse(&text, &dir)?;
        config.output = None;
        config.resources.device_cap_mib = device_mib;
        crate::run(config, Backing::Dry)
    }

    use fb_core_gpu::flow::Bus as _;

    /// The check of `docs/rules/scf.md`'s row of `[scf.response]
    /// kept_pair_threshold`'s refusals: not positive and finite, and beside
    /// `explicit_orbital_hessian = true` or `mo_store_product = false`,
    /// `InvalidConfig` naming both keys, and `max_kept_pairs` at 0 or
    /// without it, naming it; set, an unset `explicit_orbital_hessian`
    /// resolves off.
    #[test]
    fn the_kept_pair_threshold_refuses_its_pairs_by_name() {
        for (keys, named) in [
            (
                "kept_pair_threshold = 0.0\n",
                "not a positive finite number",
            ),
            (
                "kept_pair_threshold = -1e-4\n",
                "not a positive finite number",
            ),
            (
                "kept_pair_threshold = 1e-4\nexplicit_orbital_hessian = true\n",
                "kept_pair_threshold = 0.0001 beside explicit_orbital_hessian = true",
            ),
            (
                "kept_pair_threshold = 1e-4\nmo_store_product = false\n",
                "kept_pair_threshold = 0.0001 beside mo_store_product = false",
            ),
            (
                "kept_pair_threshold = 1e-4\nmax_kept_pairs = 0\n",
                "max_kept_pairs is at least 1",
            ),
            (
                "max_kept_pairs = 10\n",
                "max_kept_pairs = 10 without kept_pair_threshold",
            ),
        ] {
            let error = kept_water(keys, None).err().expect(keys);
            assert_eq!(error.kind, ErrorKind::InvalidConfig, "{keys}: {error}");
            assert!(error.message.contains(named), "{named:?} in {error}");
        }
        let run = kept_water("kept_pair_threshold = 1e-4\n", None).unwrap();
        let held = run
            .plan
            .bus()
            .shared()
            .config
            .options::<HessianResponseStep>();
        assert_eq!(held.explicit_orbital_hessian, Some(false), "unset, off");
    }

    /// The check of `docs/rules/scf.md`'s row of the kept exchange's
    /// tenant: with `[scf.response] kept_pair_threshold` the plan charges
    /// gpu0 at least the blocks' bytes at the all-pairs bound,
    /// `EriManager::kept_exchange_len` of `n_occ (n_occ + 1) / 2` pairs, more
    /// than without it; and a device cap the plan passes is refused,
    /// `Allocation`, its context naming the key and those bytes.
    #[test]
    fn the_kept_blocks_are_charged_at_the_all_pairs_bound_and_refused_by_name() {
        let gpu0 = |run: &crate::Run| run.plan.bus().ledger().device_total(0);
        let off = gpu0(&kept_water("", None).unwrap());
        let run = kept_water("kept_pair_threshold = 1e-4\n", None).unwrap();
        let on = gpu0(&run);
        let d = &run.plan.bus().shared().dims;
        let (o, v) = (d.n_beta, d.n_ao - d.n_beta);
        let len = EriManager::kept_exchange_len(d.eri.n_aux, (o, v), triangle_len(o), 1).unwrap();
        let bytes = (len * size_of::<f32>()) as u64;
        println!("water: gpu0 {off} B without the key, {on} B with it, the blocks {bytes} B");
        assert!(on >= off + bytes, "{on} against {off} + {bytes}");

        let error = kept_water("kept_pair_threshold = 1e-4\n", Some(1))
            .err()
            .expect("a 1 MiB cap refuses the plan");
        assert_eq!(error.kind, ErrorKind::Allocation, "{error}");
        let named = format!(
            "[scf.response] kept_pair_threshold = 0.0001: each GPU holds {bytes} bytes of the \
             kept exchange's blocks at the all-pairs bound, {} occupied pairs",
            triangle_len(o)
        );
        assert!(error.context.iter().any(|c| c.contains(&named)), "{error}");
        let plain = kept_water("", Some(1))
            .err()
            .expect("refused without the key too");
        let silent = plain
            .context
            .iter()
            .all(|c| !c.contains("kept_pair_threshold"));
        assert!(silent, "no key, no clause: {plain}");
    }

    /// The check of `docs/rules/scf.md`'s row of `[scf.response]
    /// max_kept_pairs`: gly10's kept exchange at τ = 1e-4 on a 16 GiB card,
    /// where the plan at the all-pairs bound is refused, fits at the pairs
    /// of the blocks' 7.4 GB the norms keep at most (`docs/hessian.md`,
    /// "The kept exchange"), charged at those pairs; on a 12 GiB card its
    /// refusal names the key and the blocks' bytes; and the run's refusal
    /// where the norms keep more names the key.
    #[test]
    fn the_kept_blocks_are_planned_at_max_kept_pairs_and_refused_by_name() {
        let tau = "kept_pair_threshold = 1e-4\n";
        let all = kept_run("gly10.xyz", tau, None).unwrap();
        let d = all.plan.bus().shared().dims.clone();
        let (o, v, q) = (d.n_beta, d.n_ao - d.n_beta, d.eri.n_aux);
        let cap = 7_400_000_000 / (v * v * size_of::<f32>());
        let bytes = |pairs: usize| {
            EriManager::kept_exchange_len(q, (o, v), pairs, 1).unwrap() * size_of::<f32>()
        };
        let gpu0 = |run: &crate::Run| run.plan.bus().ledger().device_total(0);
        let keys = format!("{tau}max_kept_pairs = {cap}\n");
        let capped = kept_run("gly10.xyz", &keys, None).unwrap();
        println!(
            "gly10: {} of {} pairs, {} B of blocks against {} B; gpu0 {} B against {} B",
            cap,
            triangle_len(o),
            bytes(cap),
            bytes(triangle_len(o)),
            gpu0(&capped),
            gpu0(&all)
        );
        let fewer = (bytes(triangle_len(o)) - bytes(cap)) as u64;
        let charged = gpu0(&all) - gpu0(&capped);
        assert!(
            charged.abs_diff(fewer) < 64,
            "{charged} B fewer, the blocks {fewer} B"
        );
        let card = Some(16 << 10);
        let error = kept_run("gly10.xyz", tau, card)
            .err()
            .expect("16 GiB refuses the all-pairs bound");
        assert_eq!(error.kind, ErrorKind::Allocation, "{error}");
        kept_run("gly10.xyz", &keys, card).expect("16 GiB holds the capped plan");
        let error = kept_run("gly10.xyz", &keys, Some(12 << 10))
            .err()
            .expect("12 GiB refuses the capped plan");
        let named = format!(
            "each GPU holds {} bytes of the kept exchange's blocks at max_kept_pairs = {cap}, \
             {cap} occupied pairs",
            bytes(cap)
        );
        assert!(error.context.iter().any(|c| c.contains(&named)), "{error}");

        let refused = Error::unsupported("the kept exchange keeps more pairs than its buffer");
        let error = kept::past_the_cap(capped.plan.bus().shared(), refused.clone());
        let named = format!("[scf.response] max_kept_pairs = {cap}: the plan holds");
        assert!(error.context.iter().any(|c| c.contains(&named)), "{error}");
        let error = kept::past_the_cap(all.plan.bus().shared(), refused);
        assert!(error.context.is_empty(), "no key, no clause: {error}");
    }

    /// The report line names the inner-outer's counts with the key, and
    /// nothing of it without.
    #[test]
    fn the_report_line_counts_the_inner_outers_product_columns() {
        let counts = FlexibleCounts {
            sweeps: 3,
            inner_sweeps: 17,
            exact: 456,
            inner_fp64: 0,
            inner_fp32: 1663,
        };
        let run = kept_water("kept_pair_threshold = 1e-4\n", None).unwrap();
        let line = kept::line(run.plan.bus().shared(), counts);
        assert_eq!(
            line,
            ", inner-outer at kept_pair_threshold 1e-4: 456 exact fp64 and 1663 inner fp32 \
             product-columns, 17 inner sweeps"
        );
        let run = kept_water("", None).unwrap();
        assert_eq!(kept::line(run.plan.bus().shared(), counts), "");
    }
}
