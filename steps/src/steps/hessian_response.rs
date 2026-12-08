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
//! - `response_hessian.npy`, H_resp, `3 n_atom × 3 n_atom`;
//! - `orbital_response.npy`, the CPHF's solutions U, and
//!   `cphf_right_hand_side.npy`, B, each `3 n_atom × n_occ × n_vir`,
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
//! Every other calculation's set is the eight above.
//!
//! The batch width and the J/K weights are rebuilt, as a run makes them.
//! No option changes what the files hold beyond what a stale config
//! loads: `[hessian] terms` leaves the response part whole, and
//! `tolerance` and `max_iterations` only bound the solve; the cubic's
//! request adds its two files beside the rest.

pub mod options;

use std::ops::Range;

use fb_core::error_handling::{Error, ErrorKind, Result, Status};
use fb_core_gpu::budget::{Budget, DeviceScratch, HeapSlab, Kind, Layout, Lease, Span};
use fb_core_gpu::device::{
    DeviceSlice, ForkStream, GpuResources, Part, part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{DEFAULT_MEM_PER_GPU, EriManager};
use fb_integrals_host::df_metric_hessian::metric_first_gather;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::r_moment::{components, moment_into};
use fb_integrals_host::v_potential_en::point_charges;

use fb_scf::{Cphf, OrbitalHessian, Product};
use serde::Deserialize;
use serde_json::json;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray, read_back};
use crate::steps::eri::{EriStep, densities};
use crate::steps::hessian::pieces::{field_frozen_active, field_rotations};
use crate::steps::hessian::{ORIGIN, ResponseRequest, eri_limit};
use crate::steps::hessian_shell::{HessianShellStep, holds_first_derivatives};
use crate::steps::mo_store::{self, MoStoreStep};
use crate::steps::scf::ScfStep;
use crate::steps::{
    Entry, GPU0, LEFT, OP_N, OP_T, RIGHT, aux_basis, lock_eri_and_every_gpu, read_record,
};

/// The response part of the closed-shell DF-RHF Hessian (`docs/hessian.md`,
/// "The equations", "Steps"): `hessian_response`, after the SCF, on gpu0
/// under the [`EriManager`]'s lock. With `x = 3 A + k` a nuclear
/// coordinate, `X_pi = C_pᵀ X C_i` an MO block, the skeleton Fock
/// derivative `F^(x) = T^x + V^x + J^(x) − ½ K^(x)` at the SCF's D,
/// `D_S^x = 2 C_o S^x_oo C_oᵀ` and `G = J − ½ K` over the fit:
///
/// ```text
/// B^x_ai = −F^(x)_ai + ε_i S^x_ai + G(D_S^x)_ai
/// M U^x  = B^x,      (M U)_ai = (ε_a − ε_i) U_ai + [C_vᵀ G(D_U) C_o]_ai
/// H_resp = −2 (B̃^x·U^y + B̃^y·U^x) − 2 (Σ_xy + Σ_yx) + 2 Ω_xy + Θ_xy
/// B̃^x = B^x + r^x,  r^x = B^x − M U^x
/// Σ_xy = Σ_ij S^x_ij F^(y)_ij,  Ω_xy = Σ_ij S^x_ij S^y_ij (ε_i + ε_j),
/// Θ_xy = 2 Σ_ij S^x_ij G(D_S^y)_ij
/// M Z^e = M_e,vo,   d^x_e = M_e·U^x + Z^e·r^x
/// ```
///
/// with `D_U = 2 (C_v U C_oᵀ + C_o Uᵀ C_vᵀ)` and M_e the moment integrals
/// of each Cartesian power e about the xyz frame's origin, the dipole's
/// three and, under `[scf.response] moment_derivatives` 2 or 3, the
/// quadrupole's six and the octupole's ten. `B̃^x·U^y + B̃^y·U^x` is the
/// symmetrized form stationary in both solutions, and `d^x_e`, the moment
/// derivative's response term (`docs/hessian.md`, "Intensities"), in U
/// and Z: each is off its exact value at second order in the solves'
/// errors, `−r^x·M⁻¹ r^y` and `−r_Z^e·M⁻¹ r^x`, so `[scf.response] tolerance`
/// is set from that bound (`docs/hessian.md`, "The equations", "The
/// bars"). The moments' columns, 3, 9 or 19, join the last batch's CPHF. Both
/// response densities are
/// a left factor against C_o (`Density::Shared`): `C_o S^x_oo` for D_S^x,
/// `2 C_v U` for D_U. A port of `cpp-final:src/hessian`'s
/// `df_rhf_response` over `cpp-final:src/response/cphf`, batched.
///
/// **A batch of atoms at a time.** The batch axis is atoms, `s` of them,
/// `3 s` coordinates: the widest whose derivative J/K run, and with
/// `[scf.response] mo_store_product` off or the whole stacks kept its pass of
/// `3 s` response densities at one aux row, the ERI buffer `[eri]
/// mem_per_gpu` gives holds, which the `eri` step makes the manager for. The run is four phases, every one on gpu0's stream:
///
/// 1. **The MO stacks S_po and F_po**, inside the one
///    [`EriManager::jk_derivative`] of the run, a lease's records being
///    carved once a run: each run of atoms' S^x, T^x and V^x are gathered
///    from `hessian_shell`'s store, built beside the SCF, on the host pool
///    into pinned scratch and uploaded, as M¹ is once a run (past the
///    host cap, where the store holds M¹ alone, built there instead by
///    `one_electron_derivative`'s contracted forms, `docs/hessian.md`,
///    "The one-electron store"),
///    `T^x + V^x + J^(x) − ½ K^(x)` formed, and both carried to `Cᵀ X C_o`, which come down to
///    the host heap.
/// 2. **G and B, a batch at a time**: the batch's `C_o S^x_oo` against C_o
///    through one [`EriManager::build_jk`], or with `[scf.response]
///    mo_store_product` (the default) `S^x_oo` through
///    [`EriManager::mo_occupied_product`] over the MO store's blocks,
///    `G_po = Cᵀ G C_o` to the heap, and B, one geam, one dgmm and one geam.
/// 3. **The CPHF of the batch**, at once, by the lockstep preconditioned
///    conjugate gradient, the preconditioner `(ε_a − ε_i)⁻¹`, each sweep's
///    product [`EriManager::mo_rotation_product`] over the MO store's
///    blocks, or with the key off one `build_jk` over the active columns'
///    `2 C_v U` (`docs/hessian.md`, "The CPHF's product from the MO
///    store"), fp32 in the early sweeps with `[eri] fp32_copy` until the
///    solve restarts from U in fp64 (`docs/hessian.md`, "The solver"), the last
///    batch's with the moments' columns `M_e,vo` beside its coordinates
///    (carried to the MO basis once before the first batch, an order at a
///    time); U and `B̃ = B − (M U − B)`, from the solve's final residual
///    vectors, to the heap. A direction with `p·Mp ≤ 0` is an unstable
///    reference. After the last batch, `d^x_e` on the host from U, `B̃ −
///    B`, Z and `M_e,vo`.
/// 4. **The closing products**, a pair of batches at a time over the
///    heap's stacks: `P = B̃ᵀ U + S_ooᵀ F_oo` and `Q = S_ooᵀ (G_oo + S_oo ∘
///    E)`, `E_ij = ε_i + ε_j`, then `H_resp = R + Rᵀ` with `R = −2 P + Q`,
///    symmetric by construction.
///
/// **The whole stacks, when the plan asks** (`calculation =
/// "mp2_hessian"`, the DF-MP2 Hessian's chain, `docs/mp2_hessian.md`,
/// "The first-order response"): S^x, F^(x) and G(D^x) carried to
/// `Cᵀ X C`, `n_mo × n_mo` a coordinate, `D^x = D_U^x − D_S^x` the total
/// first-order density, and U's frozen-active block
///
/// ```text
/// U^x_cj = (F^(x)_cj + G(D^x)_cj − ε_j S^x_cj) / (ε_j − ε_c)
/// ```
///
/// for each frozen orbital c and active occupied j, `[mp2] frozen_core`'s.
/// In phase 1 each batch's AO S^x and F^(x) are carried in place a second
/// time, against C, after the `C_o` blocks come down; after a batch's
/// CPHF one more `build_jk`, over the left factors `2 C_v U − C_o S^x_oo`,
/// gives G(D^x), carried likewise; and the frozen-active block is formed
/// on the host from the stacks after the last batch. Each is its own
/// turn, and no device or pinned byte is added: the carries go through
/// the AO stacks' space and a pass's sums. Any other calculation charges
/// and computes none of it.
///
/// **The first-order Fock matrix, where the cubic requests it**
/// (`docs/hessian.md`, "What it holds"): S^x and `F^[x] = F^(x) +
/// G(D^x)` whole in the MO basis, every block, by the same carries as the
/// whole stacks': S^x and F^(x) against C in phase 1, and G(D^x) from one
/// `build_jk` a batch over `2 C_v U − C_o S^x_oo` after its CPHF, added
/// to F^(x) on the host. No canonical condition is imposed, so the
/// occupied and virtual diagonal blocks hold what `F^[x]` holds there. On
/// the vir-occ block it meets the CPHF: `F^[x]_ai − ε_i S^x_ai + (ε_a −
/// ε_i) U^x_ai = −r^x_ai`, `r^x = B^x − M U^x`. The field's columns are
/// not its.
///
/// **The field's three columns, with the stacks** (`docs/mp2_hessian.md`,
/// "The dipole derivative"): a field component F_c perturbs `h` by
/// `h^[F] = μ_c`, with no overlap, three-center or metric derivative, so
/// its right-hand side is `−μ_c,vo` and its solution `U^F_vo = −Z^c`, the
/// dipole's own column. The step keeps, whole in the MO basis, U^F over
/// every orbital pair (`U^F_ov = Z^cᵀ`, the frozen-active block
/// `U^F_kj = (μ_c + G(D^F))_kj / (ε_j − ε_k)`, `U^F_jk = −U^F_kj`, zero
/// within the frozen, active and virtual blocks), `Cᵀ μ_c C` and
/// `G(D^F)` at `D^F = −2 (C_v Z C_oᵀ + C_o Zᵀ C_vᵀ)`: μ carried beside
/// its vo blocks before the first batch, and the field's three densities
/// joining the last batch's pass for G(D^x), its left factors `−2 C_v
/// Z^c`.
///
/// Each batch's host round trip is a turn of a loop deciding on the host:
/// its copies' `Pending` joined and read once, after the turn's last
/// enqueue (`turn_read!`); its copies run on the step's own stream, forked
/// from gpu0's behind the work they follow and joined back ahead of the
/// work that reads them. The whole stacks, B and U are on the host heap;
/// a batch of them is on the device (`docs/memory.md`, "Batched only").
/// Every GPU of the run takes its share of B's rows in the derivative J/K
/// and each J/K pass (`docs/hessian.md`, "Every GPU"); the rest is gpu0's.
///
/// [`EriManager::jk_derivative`]: crate::EriManager::jk_derivative
/// [`EriManager::build_jk`]: crate::EriManager::build_jk
/// [`EriManager::mo_occupied_product`]: crate::EriManager::mo_occupied_product
/// [`EriManager::mo_rotation_product`]: crate::EriManager::mo_rotation_product
#[derive(Clone, Copy)]
pub struct HessianResponseStep;

/// The response part and what the CPHF left, on the host; and the MO
/// stacks over every coordinate, the run's own.
pub struct HessianResponseOutput {
    /// `H_resp`, `3 n_atom × 3 n_atom`, element `(x, y)` at `x 3 n_atom + y`.
    response: HeapSlab<f64>,
    /// U, `n_vir n_occ × 3 n_atom`, `U^x_ai` at `a + n_vir i` of column x.
    u: HeapSlab<f64>,
    /// Each column's true residual `‖M U^x − B^x‖`, the `3 n_atom`
    /// coordinates' then the moments' ([`columns`]).
    residuals: HeapSlab<f64>,
    /// The MO stacks `C_pᵀ X C_o` of S^x, F^(x) and G(D_S^x), `n_ao n_occ`
    /// a coordinate; and B, as U.
    s_po: HeapSlab<f64>,
    f_po: HeapSlab<f64>,
    g_po: HeapSlab<f64>,
    b: HeapSlab<f64>,
    /// `B̃ = B + r`, as U: the closing products' left factor, the run's
    /// own (a load reads the response part whole).
    stationary: HeapSlab<f64>,
    /// [`HessianResponseOutput::moment_response`] of each order, one
    /// after the other.
    moment_response: HeapSlab<f64>,
    /// `[scf.response] moment_derivatives`, the highest order solved.
    highest: usize,
    /// [`HessianResponseOutput::polarizability`].
    polarizability: [f64; DIPOLE * DIPOLE],
    /// The J/K weights of a pass of `3 s + m` densities, m the moments'
    /// columns ([`columns`]), each its own sum:
    /// the identity, then it times −½.
    weights: HeapSlab<f64>,
    atoms: usize,
    /// [`HessianResponseOutput::batch`].
    batch: String,
    /// The explicit orbital Hessian's two-electron part, its lower
    /// triangle in packed rows over the rotations `i + n_occ a`, with
    /// `[scf.response] explicit_orbital_hessian` ([`EriManager::orbital_hessian`]);
    /// empty without it.
    store: HeapSlab<f64>,
    /// [`HessianResponseOutput::stacks`]: S^x, F^(x) and G(D^x), `n_ao²` a
    /// coordinate, when the plan keeps them; empty otherwise.
    whole: [HeapSlab<f64>; 3],
    /// [`HessianResponseOutput::frozen_active`].
    frozen_active: HeapSlab<f64>,
    /// [`HessianResponseOutput::field`]: U^F, `Cᵀ μ C` and G(D^F),
    /// `n_ao² × 3` each, when the plan keeps the stacks; empty otherwise.
    field: [HeapSlab<f64>; 3],
    /// [`HessianResponseOutput::first_order`]: S^x and `F^[x]`, `n_ao²` a
    /// coordinate, where the cubic requests them; empty otherwise.
    first_order: [HeapSlab<f64>; 2],
    sweeps: usize,
    fp32_sweeps: usize,
    passes: usize,
    /// The readers' folded request the step was budgeted at.
    request: ResponseRequest,
}

impl HessianResponseOutput {
    /// `H_resp`, `3 n_atom × 3 n_atom` hartree/bohr², element `(x, y)` at
    /// `x 3 n_atom + y`, exactly symmetric.
    #[must_use]
    pub fn response(&self) -> &[f64] {
        &self.response
    }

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
    /// x. Kept under `calculation = "mp2_hessian"`, the DF-MP2 Hessian's
    /// chain (`docs/mp2_hessian.md`, "What it holds"); empty otherwise.
    #[must_use]
    pub fn stacks(&self) -> [&[f64]; 3] {
        self.whole.each_ref().map(|s| &s[..])
    }

    /// U's frozen-active block, `U^x_cj = (F^(x)_cj + G(D^x)_cj − ε_j
    /// S^x_cj) / (ε_j − ε_c)` (`docs/mp2_hessian.md`, "The first-order
    /// response"), `n_frozen n_act × 3 n_atom` column-major, `U^x_cj` at
    /// `c + n_frozen (j − n_frozen)` of column x, with `[mp2]
    /// frozen_core`'s `n_frozen` orbitals and the `n_act` other occupied
    /// ones. Empty unless the stacks are kept ([`Self::stacks`]) and an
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

    /// The most sweeps a batch's CPHF took.
    #[must_use]
    pub fn sweeps(&self) -> usize {
        self.sweeps
    }

    /// The most sweeps of a batch's CPHF whose J/K pass was fp32, before
    /// the solve's restart: none without `[eri] fp32_copy`, on products
    /// that make no J/K pass, and on a load.
    #[must_use]
    pub fn fp32_sweeps(&self) -> usize {
        self.fp32_sweeps
    }

    /// The J/K passes the step made: on the fitted passes (`[scf.response]
    /// mo_store_product` off), one a batch for G(D_S^x), and one a sweep
    /// and one for the true residuals for each batch's CPHF; keeping the
    /// stacks or the first-order Fock matrix, one more a batch for
    /// G(D^x). The MO store's products are no J/K pass.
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
    /// 2 GiB default and the plan's least, and, short of every atom, that
    /// a larger `[eri] mem_per_gpu` widens the batch and the value that
    /// holds every atom in one (`docs/hessian.md`, "The atom batch's
    /// width"); and, where `hessian_shell` holds `M¹` alone of the first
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

/// The explicit orbital Hessian's triangle at `(n_occ, n_vir)` orbitals
/// over `n_aux` aux functions: its doubles, `n_vo (n_vo + 1) / 2` at `n_vo
/// = n_vir n_occ`, its bytes and the bytes of the MO store it is built
/// from ([`EriManager::mo_store_lens`]), each `None` past a `usize`.
fn triangle(n_aux: usize, (o, v): (usize, usize)) -> [Option<usize>; 3] {
    let n_vo = o * v;
    let len = n_vo.checked_mul(n_vo + 1).map(|t| t / 2);
    let mo_store = EriManager::mo_store_lens(n_aux, (o, v))
        .and_then(|l| l.iter().try_fold(0usize, |sum, len| sum.checked_add(*len)));
    let bytes = |len: Option<usize>| len.and_then(|l| l.checked_mul(size_of::<f64>()));
    [len, bytes(len), bytes(mo_store)]
}

/// Whether the triangle and the MO store it is built from fit the host
/// cap together: where `[scf.response] explicit_orbital_hessian` takes the
/// sweeps' products under `calculation = "mp2_hessian"` with the key
/// unset ([`resolve_explicit`]), and past which the key set refuses.
fn triangle_fits([_, store, blocks]: [Option<usize>; 3], host_cap: u64) -> bool {
    store
        .zip(blocks)
        .and_then(|(s, b)| s.checked_add(b))
        .is_some_and(|both| both as u64 <= host_cap)
}

/// `[scf.response] explicit_orbital_hessian` unset under `calculation =
/// "mp2_hessian"`, set by setup at `(n_occ, n_vir, n_aux)` and the host
/// cap: on where the triangle and the MO store fit the cap, else off and
/// the CPHF's products are `mo_store_product`'s (`docs/mp2_hessian.md`,
/// "Config"). The chain's CPHF stops at 1e-10 in half again the DF-RHF
/// Hessian's sweeps, and a sweep over the triangle streams it where one
/// from the store contracts every aux row. A key set, and any other
/// calculation's, is left as it is: unset is off there.
pub(crate) fn resolve_explicit(config: &mut Config, dims: &Dims, host_cap: u64) {
    if !crate::steps::mp2::hessian::planned(config) {
        return;
    }
    let (o, v) = (dims.n_beta, dims.n_ao.saturating_sub(dims.n_beta));
    let fits = triangle_fits(triangle(dims.eri.n_aux, (o, v)), host_cap);
    if config.requests::<crate::HessianStep>() {
        (config
            .options_mut::<HessianResponseStep>()
            .explicit_orbital_hessian)
            .get_or_insert(fits);
    }
}

/// The explicit orbital Hessian's triangle's doubles, with `[scf.response]
/// explicit_orbital_hessian` on; 0 with it off.
///
/// # Errors
/// `Unsupported` for a triangle, with the MO store it is built from,
/// past the host cap, naming the bytes of each and the cap's, so
/// `--budget-only` refuses it before the SCF.
fn store_len(shared: &Shared, (o, v): (usize, usize)) -> Result<usize> {
    if shared
        .options::<HessianResponseStep>()
        .explicit_orbital_hessian
        != Some(true)
    {
        return Ok(0);
    }
    let sizes = triangle(shared.dims.eri.n_aux, (o, v));
    match sizes[0] {
        Some(len) if triangle_fits(sizes, shared.host_cap) => Ok(len),
        _ => Err(Error::unsupported(format!(
            "[scf.response] explicit_orbital_hessian: the explicit orbital Hessian of {o} occupied \
             and {v} virtual orbitals takes {} bytes of the host heap and the MO store it is \
             built from {} more, past the host cap's {}; turn the key off, and the CPHF runs \
             over the fitted tensor",
            sizes[1].map_or_else(|| "more than a usize of".to_owned(), |b| b.to_string()),
            sizes[2].map_or_else(|| "more than a usize of".to_owned(), |b| b.to_string()),
            shared.host_cap
        ))),
    }
}

/// The frozen orbitals of U's frozen-active block under `config`: `[mp2]
/// frozen_core`'s count when a reader requests the stacks, else none.
fn frozen(config: &Config, dims: &Dims, request: &ResponseRequest) -> usize {
    if request.stacks {
        config.options::<crate::Mp2Step>().frozen(dims)
    } else {
        0
    }
}

/// The dipole's right-hand sides, one a Cartesian component, the first
/// of the moments' columns ([`columns`]).
pub(crate) const DIPOLE: usize = 3;

/// The moments' right-hand sides `M_e,vo` the last batch's CPHF solves
/// beside its coordinates through order `highest`, one a Cartesian power
/// of each order (`docs/hessian.md`, "Intensities"): the dipole's three,
/// then the quadrupole's six and the octupole's ten, so 3, 9 or 19.
fn columns(highest: usize) -> usize {
    (1..=highest).map(|order| components(order).len()).sum()
}

/// The highest order of the moments whose columns the run solves:
/// `[scf.response] moment_derivatives`, 1 without the table; the
/// `hessian` step's budget reads it too.
pub(crate) fn highest(config: &Config) -> usize {
    config.options::<HessianResponseStep>().moment_derivatives
}

/// Whether a batch of the run makes fitted J/K passes over its response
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
/// batch (`docs/hessian.md`, "The atom batch's width").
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

/// The atoms a batch of `hessian_response` takes: the most, `s`, whose
/// [`batch_least`], its derivative J/K run and, making fitted passes
/// ([`fitted_passes`]), its pass of `3 s + m` response densities, m the
/// moments' ([`columns`]), at one
/// aux row, is within the Hessian's limit ([`eri_limit`]: the key, or
/// unset at least a batch of one atom), device and pinned, and whose pass,
/// if it makes one, the ERI buffer holds when the manager is made with it
/// as its `least` ([`EriManager::jk_densities`]), every extent of the
/// batch a 32-bit index; 0 when no batch of one atom fits,
/// which the step refuses. The step demands this batch's least of the
/// `eri` step, which makes the manager at it, so the two agree. The widest is the fastest: a response
/// pass costs by its densities, not by itself, and the derivative J/K
/// walks the aux atoms once a batch (`docs/hessian.md`, "The atom batch's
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
    (1..=dims.n_atom)
        .filter(|&s| {
            let w = 3 * s;
            let least = batch_least(shared, request, aux, s);
            fits_i32(w.checked_mul(n * n))
                && fits_i32(coordinates.checked_mul(coordinates))
                && fits_i32((w + m).checked_mul(n * o.max(v)))
                && least.0 as u64 <= limit
                && least.1 as u64 <= limit
                && (!fitted
                    || EriManager::jk_densities(
                        &dims.eri,
                        (Some(o), 1),
                        (densities(dims), eri.ring),
                        eri.mem_per_gpu,
                        least,
                        n_gpus,
                    ) >= w + m)
        })
        .max()
        .unwrap_or(0)
}

/// The step's scratch on gpu0: the gradient pass's at the start of each
/// kind (the derivative J/K's records), then its own, for batches of `w`
/// coordinates. One layout for `mem_budget`'s declaration and `run`'s
/// carving.
struct Tenants {
    device: Layout,
    pinned: Layout,
    /// M¹, `3 n_aux²`, and its host end.
    m1: Span<f64>,
    h_m1: Span<f64>,
    /// The run's constants side by side ([`small`]'s order): ε_o tiled
    /// `w` times and `E_ij = ε_i + ε_j`; and their host end.
    small: Span<f64>,
    h_small: Span<f64>,
    /// The moments' right-hand sides `M_e,vo`, `n_vir n_occ` each, m of
    /// them ([`columns`]).
    mu_vo: Span<f64>,
    /// A batch's AO stacks S^x and h^x → F^(x), `w n_ao²` each, S^x's
    /// wide enough for the highest order's moment integrals, `n_c n_ao²`.
    sx: Span<f64>,
    hx: Span<f64>,
    /// A batch's MO blocks, `n_ao n_occ w` each: S_po, F_po and G_po; the
    /// half-transformed `X C_o` and the left factors are the CPHF's.
    s_mo: Span<f64>,
    f_mo: Span<f64>,
    g_mo: Span<f64>,
    /// A batch's B and U, `n_vir n_occ (w + m)` each: its coordinates'
    /// columns, then the last batch's moments'.
    b: Span<f64>,
    u: Span<f64>,
    /// The closing products' packed occupied blocks, `n_occ² w` each: a
    /// row batch's S_oo; a column batch's S_oo, F_oo, G_oo, `S_oo ∘ E` and
    /// W = `G_oo + S_oo ∘ E`.
    oo: [Span<f64>; 6],
    /// P, Q and R, `(3 n_atom)²` each; the response part's host end.
    products: [Span<f64>; 3],
    h_products: Span<f64>,
    /// The pinned staging: three AO stacks, `w n_ao²` each, or the
    /// highest order's moment integrals, `n_c n_ao²`, or a last batch's U,
    /// `n_vir n_occ (w + m)`, if longer, which the later phases' MO blocks
    /// reuse; and one block of `n_ao n_occ w`, or of a batch's B and U if
    /// longer.
    stage: [Span<f64>; 3],
    stage_mo: Span<f64>,
    /// The CPHF's system: its product's left factors, half-transformed
    /// block and a pass's sums, `n_ao²` each, one per density where the
    /// batch makes fitted passes ([`fitted_passes`]) and else one, which
    /// the other phases borrow; its diagonal; and the solver's vectors: for
    /// `w + m` columns.
    cphf: Cphf,
}

/// The lengths of the run's constants in [`Tenants`]' `small`, in order,
/// at `n_occ` and `w`: ε_o tiled, E.
fn small(o: usize, w: usize) -> [usize; 2] {
    [o * w, o * o]
}

impl Tenants {
    /// The layout at `shared`'s dimensions and batches of `atoms` atoms.
    fn new(shared: &Shared, request: &ResponseRequest, atoms: usize) -> Tenants {
        let dims = &shared.dims;
        let (n, o, q, x) = (dims.n_ao, dims.n_beta, dims.eri.n_aux, 3 * dims.n_atom);
        let (v, w, n2) = (n - o, 3 * atoms, n * n);
        let highest = highest(&shared.config);
        let (k, nc) = (w + columns(highest), components(highest).len());
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The derivative J/K's records: the gradient pass's scratch, at the
        // start of each kind.
        let (records, h_records) = EriManager::gradient_scratch(&dims.eri, dims.n_atom);
        let _: Span<u8> = device.span(records);
        let _: Span<u8> = pinned.span(h_records);
        let constants: usize = small(o, w).iter().sum();
        let (m1, h_m1) = (device.span(3 * q * q), pinned.span(3 * q * q));
        let (small, h_small) = (device.span(constants), pinned.span(constants));
        let mu_vo = device.span((k - w) * v * o);
        let (sx, hx) = (device.span(w.max(nc) * n2), device.span(w * n2));
        let mut mo = || device.span(n * o * w);
        let (s_mo, f_mo, g_mo) = (mo(), mo(), mo());
        let (b, u) = (device.span(v * o * k), device.span(v * o * k));
        let oo = std::array::from_fn(|_| device.span(o * o * w));
        let products = std::array::from_fn(|_| device.span(x * x));
        let h_products = pinned.span(x * x);
        let stage = std::array::from_fn(|_| pinned.span((w.max(nc) * n2).max(v * o * k)));
        let stage_mo = pinned.span((n * o * w).max(v * o * k));
        let cphf = if fitted_passes(&shared.config, request) {
            Cphf::new(&mut device, &mut pinned, (n, o), k)
        } else {
            Cphf::for_store(&mut device, &mut pinned, (n, o), k)
        };
        Tenants {
            device,
            pinned,
            m1,
            h_m1,
            small,
            h_small,
            mu_vo,
            sx,
            hx,
            s_mo,
            f_mo,
            g_mo,
            b,
            u,
            oo,
            products,
            h_products,
            stage,
            stage_mo,
            cphf,
        }
    }
}

impl Step<MainBus> for HessianResponseStep {
    const NAME: &'static str = "hessian_response";
    type Output = HessianResponseOutput;
    type Reads = (EriStep, ScfStep, Option<MoStoreStep>, HessianShellStep);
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
        let (device, pinned) = [run, hessian, products]
            .into_iter()
            .fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)));
        on.bytes(EriStep, device, pinned);
    }

    /// Its scratch on gpu0 (the gradient pass's records
    /// first, which the derivative J/K reads, then M¹, a batch's AO stacks,
    /// MO blocks, B and U, the solver's vectors, the closing products and
    /// the pinned staging); the manager's lock and every GPU's; and on the
    /// heap the response part, U, B and `B̃`, the residuals, the moments'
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
        let tenants = Tenants::new(shared, &request, atoms);
        budget.scratch(GPU0, Kind::Device, tenants.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, tenants.pinned.bytes());
        lock_eri_and_every_gpu(budget);
        let highest = highest(&shared.config);
        let m = columns(highest);
        let (vo, k) = ((n - o) * o, 3 * atoms + m);
        let nf = frozen(&shared.config, &shared.dims, &request);
        let whole = if keep { n * n * x } else { 0 };
        let out = HessianResponseOutput {
            response: budget.heap(x * x),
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
            batch: batch_line(shared, &request, atoms),
            store: budget.heap(store),
            whole: std::array::from_fn(|_| budget.heap(whole)),
            frozen_active: budget.heap(nf * o.saturating_sub(nf) * x),
            field: std::array::from_fn(|_| budget.heap(if keep { n * n * DIPOLE } else { 0 })),
            first_order: std::array::from_fn(|_| budget.heap(if first { n * n * x } else { 0 })),
            sweeps: 0,
            fp32_sweeps: 0,
            passes: 0,
            request,
        };
        files::check_kept::<Self>(&out, shared)?;
        Ok(out)
    }

    /// The four phases of the module's header.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`; the manager's calls'
    /// and the copies' failures; the CPHF's `MaxIterationsExceeded` after
    /// `[scf.response] max_iterations` sweeps of a batch, and its `Divergence`
    /// for a direction with `p·Mp ≤ 0`, worded as an unstable reference;
    /// the wrapper names the step.
    #[allow(clippy::too_many_lines, reason = "the four phases, in order")]
    fn compute(
        out: &mut HessianResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let w = 3 * out.atoms;
        let m = columns(out.highest);
        OrbitalHessian::weights(&mut out.weights, w + m);
        let side = side(streams)?;
        let options = shared.options::<HessianResponseStep>();
        let aux = aux_basis::<Self>(shared)?;
        let dims = &shared.dims;
        let basis = &shared.basis;
        let (n, o, q, x) = (dims.n_ao, dims.n_beta, dims.eri.n_aux, 3 * dims.n_atom);
        let (v, n2, no) = (n - o, n * n, n * o);
        let vo = v * o;
        let scf = view.read(ScfStep);
        let manager = view.read(EriStep);
        let manager = manager.fitted()?;
        let eps = scf.epsilon();
        let c_all = part(scf.c_device(), 0, n2);
        let c_o = part(scf.c_device(), 0, no);
        let c_v = part(scf.c_device(), no, n * v);
        // In range: `atom_batch` held every extent of a batch to i32.
        let (ni, oi, vi, vo_i, xi) = (n as i32, o as i32, v as i32, vo as i32, x as i32);

        progress(format_args!("{}", out.batch));
        let t = Tenants::new(shared, &out.request, out.atoms);
        let mut m1 = scratch.device(GPU0, t.m1);
        let mut h_m1 = scratch.pinned(GPU0, t.h_m1);
        let mut constants = scratch.device(GPU0, t.small);
        let mut h_small = scratch.pinned(GPU0, t.h_small);
        let mut mu_vo = scratch.device(GPU0, t.mu_vo);
        let mut sx = scratch.device(GPU0, t.sx);
        let mut hx = scratch.device(GPU0, t.hx);
        let mut s_mo = scratch.device(GPU0, t.s_mo);
        let mut f_mo = scratch.device(GPU0, t.f_mo);
        let mut g_mo = scratch.device(GPU0, t.g_mo);
        let mut b_dev = scratch.device(GPU0, t.b);
        let mut u_dev = scratch.device(GPU0, t.u);
        let [oo_sa, oo_sc, oo_fc, oo_gc, oo_t, oo_wc] = t.oo.map(|s| scratch.device(GPU0, s));
        let (mut oo_sa, mut oo_sc, mut oo_fc, mut oo_gc, mut oo_t, mut oo_wc) =
            (oo_sa, oo_sc, oo_fc, oo_gc, oo_t, oo_wc);
        let [p_acc, q_acc, r_acc] = t.products.map(|s| scratch.device(GPU0, s));
        let (mut p_acc, mut q_acc, mut r_acc) = (p_acc, q_acc, r_acc);
        let mut h_products = Some(scratch.pinned(GPU0, t.h_products));
        let [s0, s1, s2] = t.stage.map(|s| scratch.pinned(GPU0, s));
        let mut stage = [Some(s0), Some(s1), Some(s2)];
        let mut stage_mo = Some(scratch.pinned(GPU0, t.stage_mo));

        let constants_scope = scope!("constants");
        // The run's constants: M¹, ε_o tiled and E, then the CPHF's
        // diagonal (`Cphf::carve`); uploaded once from tenants nothing
        // rewrites, so their `Pending`s are dropped (the bytes stay carved
        // to the step-end sync).
        // M¹ and the derivative matrices are hessian_shell's store's,
        // gathered; past the host cap it holds M¹ alone, and each run's
        // S^x, T^x and V^x are built here.
        let store = view.read(HessianShellStep);
        let layout = store.layout();
        let charges = (!holds_first_derivatives(shared)).then(|| point_charges(&shared.molecule));
        let gather = scope!("first-derivative gathers");
        shared
            .host_pool()
            .install(|| metric_first_gather(aux, store.metric_first(), &mut h_m1));
        drop(gather);
        {
            let (tiled, weights) = h_small.split_at_mut(o * w);
            for (j, value) in tiled.iter_mut().enumerate() {
                *value = eps[j % o];
            }
            for i in 0..o {
                for j in 0..o {
                    weights[i + o * j] = eps[i] + eps[j];
                }
            }
        }
        let gpu = held.gpu(GPU0);
        drop(gpu.stream().upload(&mut m1, h_m1)?);
        drop(gpu.stream().upload(&mut constants, h_small)?);
        let mut cphf = t.cphf.carve(scratch, gpu, eps)?;
        let fp32 = shared.options::<EriStep>().fp32_copy;
        let [l_eps, l_e] = small(o, w);
        let d_eps = part(&constants, 0, l_eps);
        let e = part(&constants, l_eps, l_e);
        // What the CPHF's products read beside the diagonal.
        let orbitals = (c_o, c_v, &out.weights[..]);
        drop(constants_scope);

        // 1. S_po and F_po, a run of atoms at a time, inside the one
        // derivative J/K.
        let phase = scope!(info, "derivative J/K");
        let (s_po, f_po) = (&mut out.s_po, &mut out.f_po);
        let keep = !out.whole[0].is_empty();
        let [s_whole, f_whole, g_whole] = &mut out.whole;
        // The first-order Fock matrix takes the same carries as the whole
        // stacks: S^x and F^(x) here, G(D^x) added after each CPHF.
        let first = !out.first_order[0].is_empty();
        let carry = keep || first;
        let [s_first, f_first] = &mut out.first_order;
        let pool = shared.host_pool();
        manager.jk_derivative(
            &dims.eri,
            (basis, aux),
            held,
            &mut fb_integrals::df_eri::ResidentScratch::new(scratch, (0, 0)),
            0..dims.n_atom,
            (c_o, None, o),
            part(&m1, 0, 3 * q * q),
            out.atoms,
            |gpu, atoms, j_x, k_x| {
                let len = 3 * atoms.len();
                let (stack, nob) = (len * n2, len * no);
                let [h_s, h_t, h_v] = stage.each_mut().map(|s| s.take().expect("staged"));
                let (mut h_s, mut h_t, mut h_v) = (h_s, h_t, h_v);
                if let Some(charges) = &charges {
                    let _build = scope!("first-derivative builds");
                    pool.install(|| {
                        overlap_derivative_into(basis, atoms.clone(), &mut h_s[..stack]);
                        kinetic_derivative_into(basis, atoms.clone(), &mut h_t[..stack]);
                        potential_en_derivative_into(
                            basis,
                            charges,
                            atoms.clone(),
                            &mut h_v[..stack],
                        );
                    });
                } else {
                    let _gather = scope!("first-derivative gathers");
                    pool.install(|| {
                        layout.gather_invariant(
                            store.overlap_first(),
                            atoms.clone(),
                            &mut h_s[..stack],
                        );
                        layout.gather_invariant(
                            store.kinetic_first(),
                            atoms.clone(),
                            &mut h_t[..stack],
                        );
                        layout.gather_potential_en(
                            store.potential_first(),
                            atoms.clone(),
                            &mut h_v[..stack],
                        );
                    });
                }
                for (t, v) in h_t[..stack].iter_mut().zip(&h_v[..stack]) {
                    *t += *v;
                }
                side.fork_from(gpu.stream())?;
                let up_s = side
                    .stream()
                    .upload(&mut part_mut(&mut sx, 0, stack), h_s)?;
                let up_h = side
                    .stream()
                    .upload(&mut part_mut(&mut hx, 0, stack), h_t)?;
                side.record_join()?;
                side.join_into(gpu.stream())?;
                // F^(x) = h^x + J^(x) − ½ K^(x), a coordinate at a time
                // through the first sum's space.
                let tmp = &mut cphf.sums[0];
                for c in 0..len {
                    let at = c * n2;
                    gpu.geam(
                        OP_N,
                        OP_N,
                        ni,
                        ni,
                        1.0,
                        &part(&hx, at, n2),
                        ni,
                        1.0,
                        &part(&j_x, at, n2),
                        ni,
                        &mut *tmp,
                        ni,
                    )?;
                    gpu.geam(
                        OP_N,
                        OP_N,
                        ni,
                        ni,
                        1.0,
                        &*tmp,
                        ni,
                        -0.5,
                        &part(&k_x, at, n2),
                        ni,
                        &mut part_mut(&mut hx, at, n2),
                        ni,
                    )?;
                }
                to_mo(
                    gpu,
                    (n, o, len),
                    &c_all,
                    (&sx, n2),
                    &mut cphf.half,
                    &mut s_mo,
                )?;
                to_mo(
                    gpu,
                    (n, o, len),
                    &c_all,
                    (&hx, n2),
                    &mut cphf.half,
                    &mut f_mo,
                )?;
                side.fork_from(gpu.stream())?;
                let down_s = side.stream().download(h_v, &part(&s_mo, 0, nob))?;
                let mo_f = stage_mo.take().expect("staged");
                let down_f = side.stream().download(mo_f, &part(&f_mo, 0, nob))?;
                let (((h_s, h_t), h_v), mo_f) =
                    turn_read!(up_s.join(up_h)?.join(down_s)?.join(down_f)?)?;
                let at = 3 * atoms.start * no;
                s_po[at..at + nob].copy_from_slice(&h_v[..nob]);
                f_po[at..at + nob].copy_from_slice(&mo_f[..nob]);
                // Keeping the stacks or `F^[x]`: S^x and F^(x) carried again,
                // against C, in place through a sum's space, and brought
                // down.
                let (h_s, h_t) = if carry {
                    let _whole = scope!("whole stacks");
                    for (c, tmp) in cphf.sums.iter_mut().enumerate().take(len) {
                        let at = c * n2;
                        for ao in [&mut sx, &mut hx] {
                            gpu.gemm(
                                OP_N,
                                OP_N,
                                ni,
                                ni,
                                ni,
                                1.0,
                                &part(ao, at, n2),
                                ni,
                                &c_all,
                                ni,
                                0.0,
                                tmp,
                                ni,
                            )?;
                            gpu.gemm(
                                OP_T,
                                OP_N,
                                ni,
                                ni,
                                ni,
                                1.0,
                                &c_all,
                                ni,
                                &*tmp,
                                ni,
                                0.0,
                                &mut part_mut(ao, at, n2),
                                ni,
                            )?;
                        }
                    }
                    side.fork_from(gpu.stream())?;
                    let down_s = side.stream().download(h_s, &part(&sx, 0, stack))?;
                    let down_f = side.stream().download(h_t, &part(&hx, 0, stack))?;
                    let (h_s, h_t) = turn_read!(down_s.join(down_f)?)?;
                    let at = 3 * atoms.start * n2;
                    for (whole, from) in [(&mut *s_whole, &h_s), (&mut *f_whole, &h_t)]
                        .into_iter()
                        .chain([(&mut *s_first, &h_s), (&mut *f_first, &h_t)])
                        .filter(|(whole, _)| !whole.is_empty())
                    {
                        whole[at..at + stack].copy_from_slice(&from[..stack]);
                    }
                    (h_s, h_t)
                } else {
                    (h_s, h_t)
                };
                stage = [Some(h_s), Some(h_t), Some(h_v)];
                stage_mo = Some(mo_f);
                progress(format_args!(
                    "derivative J/K of atoms {}..{} of {} done",
                    atoms.start, atoms.end, dims.n_atom
                ));
                Ok(())
            },
        )?;

        drop(phase);

        // 2 and 3, a batch at a time: G and B, then the batch's CPHF.
        let phase = scope!(info, "response");
        // The moments' right-hand sides M_e,vo = C_vᵀ M_e C_o, once, an
        // order at a time: M_e on the host pool into a stack's staging,
        // carried as S^x is through the CPHF's left factors, its vo blocks
        // packed after the order below's.
        {
            let mut h_mu = stage[0].take().expect("staged");
            let mut at = 0;
            for order in 1..=out.highest {
                let nc = components(order).len();
                pool.install(|| moment_into(basis, ORIGIN, order, &mut h_mu[..nc * n2]));
                let gpu = held.gpu(GPU0);
                side.fork_from(gpu.stream())?;
                let up_mu = side
                    .stream()
                    .upload(&mut part_mut(&mut sx, 0, nc * n2), h_mu)?;
                side.record_join()?;
                side.join_into(gpu.stream())?;
                to_mo(
                    gpu,
                    (n, o, nc),
                    &c_all,
                    (&sx, n2),
                    &mut cphf.half,
                    &mut cphf.left,
                )?;
                // In range: `atom_batch` held `(w + m) n_ao n_occ` to i32.
                let blocks = part(&cphf.left, o, nc * no - o);
                gpu.geam(
                    OP_N,
                    OP_N,
                    vi,
                    oi * nc as i32,
                    1.0,
                    &blocks,
                    ni,
                    0.0,
                    &blocks,
                    ni,
                    &mut part_mut(&mut mu_vo, at * vo, nc * vo),
                    vi,
                )?;
                at += nc;
                // Keeping the stacks: `Cᵀ μ_c C` whole, the field's F^[F],
                // through the AO stacks' space, brought down after the
                // upload's turn.
                let field = keep && order == 1;
                if field {
                    let dipole = DIPOLE as i32;
                    gpu.gemm_strided_batched(
                        OP_N, OP_N, ni, ni, ni, 1.0, &sx, ni, n2 as i64, &c_all, ni, 0, 0.0,
                        &mut hx, ni, n2 as i64, dipole,
                    )?;
                    gpu.gemm(
                        OP_T,
                        OP_N,
                        ni,
                        ni * dipole,
                        ni,
                        1.0,
                        &c_all,
                        ni,
                        &part(&hx, 0, DIPOLE * n2),
                        ni,
                        0.0,
                        &mut part_mut(&mut sx, 0, DIPOLE * n2),
                        ni,
                    )?;
                }
                h_mu = turn_read!(up_mu)?;
                if field {
                    let gpu = held.gpu(GPU0);
                    let down = gpu.stream().download(h_mu, &part(&sx, 0, DIPOLE * n2))?;
                    h_mu = turn_read!(down)?;
                    out.field[1].copy_from_slice(&h_mu[..DIPOLE * n2]);
                }
            }
            stage[0] = Some(h_mu);
        }
        // The MO store, which this step's options ask the plan for.
        let mo = view.read_optional(MoStoreStep);
        let found = mo.as_ref().map(|mo| (mo.oo(), mo.vo(), mo.vv()));
        let blocks = || found.ok_or_else(|| Error::config("the plan does not hold the MO store"));
        // The explicit orbital Hessian, once before the first batch, from
        // the MO store `mo_store` built.
        let store = if out.store.is_empty() {
            None
        } else {
            let _build = scope!(info, "orbital Hessian");
            let width =
                manager.orbital_hessian(&dims.eri, held, (o, v), blocks()?, &mut out.store)?;
            progress(format_args!(
                "explicit orbital Hessian of {} bytes built at aux batches of {width} rows",
                8 * out.store.len()
            ));
            Some(&out.store[..])
        };
        // The CPHF's products and G(D_S^x) from the MO store, with
        // `[scf.response] mo_store_product`.
        let mo_blocks = mo_store::product(&shared.config).then(blocks).transpose()?;
        let product = match (store, mo_blocks) {
            (Some(store), _) => Product::Triangle(store),
            (None, Some(blocks)) => Product::MoStore(blocks),
            (None, None) => Product::Fitted,
        };
        let passes = manager.passes();
        (out.sweeps, out.fp32_sweeps) = (0, 0);
        let batches = batches(dims.n_atom, out.atoms);
        for atoms in batches.clone() {
            let _batch = scope!(trace, "batch");
            let g_and_b = scope!("G and B");
            let (x0, len) = (3 * atoms.start, 3 * atoms.len());
            let (nob, vob) = (len * no, len * vo);
            let li = len as i32;
            // The last batch solves the moments' columns beside its own.
            let k = if atoms.end == dims.n_atom {
                len + m
            } else {
                len
            };
            let [h_a, h_b, h_c] = stage.each_mut().map(|s| s.take().expect("staged"));
            let (mut h_a, mut h_b) = (h_a, h_b);
            h_a[..nob].copy_from_slice(&out.s_po[x0 * no..x0 * no + nob]);
            h_b[..nob].copy_from_slice(&out.f_po[x0 * no..x0 * no + nob]);
            let gpu = held.gpu(GPU0);
            side.fork_from(gpu.stream())?;
            let up_s = side
                .stream()
                .upload(&mut part_mut(&mut s_mo, 0, nob), h_a)?;
            let up_f = side
                .stream()
                .upload(&mut part_mut(&mut f_mo, 0, nob), h_b)?;
            side.record_join()?;
            side.join_into(gpu.stream())?;
            // The left factors C_o S^x_oo.
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                ni,
                oi,
                oi,
                1.0,
                &c_o,
                ni,
                0,
                &s_mo,
                ni,
                no as i64,
                0.0,
                &mut cphf.left,
                ni,
                no as i64,
                li,
            )?;
            if let Some((oo, vo, _)) = mo_blocks {
                // G(D_S^x) from the MO store: T = S^x_oo of each
                // coordinate, n_occ² apart, into the left factors' space;
                // its products' occ-occ and vir-occ blocks into the
                // half-transformed block's, then laid into G_po's rows.
                let gpu = held.gpu(GPU0);
                gpu.geam(
                    OP_N,
                    OP_N,
                    oi,
                    oi * li,
                    1.0,
                    &part(&s_mo, 0, nob),
                    ni,
                    0.0,
                    &part(&s_mo, 0, nob),
                    ni,
                    &mut cphf.left,
                    oi,
                )?;
                let (mut g_oo, mut g_vo) = split_at_mut(&mut cphf.half, len * o * o);
                manager.mo_occupied_product(
                    held,
                    (o, v, q),
                    (oo, vo),
                    (&part(&cphf.left, 0, len * o * o), len),
                    (&mut g_oo, &mut g_vo),
                )?;
                let gpu = held.gpu(GPU0);
                gpu.geam(
                    OP_N,
                    OP_N,
                    oi,
                    oi * li,
                    1.0,
                    &g_oo,
                    oi,
                    0.0,
                    &g_oo,
                    oi,
                    &mut g_mo,
                    ni,
                )?;
                gpu.geam(
                    OP_N,
                    OP_N,
                    vi,
                    oi * li,
                    1.0,
                    &g_vo,
                    vi,
                    0.0,
                    &g_vo,
                    vi,
                    &mut part_mut(&mut g_mo, o, nob - o),
                    ni,
                )?;
            } else {
                cphf.two_electron(held, (manager, &dims.eri, &shared.basis), orbitals, len)?;
                let gpu = held.gpu(GPU0);
                let (half, sums) = (&mut cphf.half, &cphf.sums);
                for (c, sum) in sums.iter().take(len).enumerate() {
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        ni,
                        oi,
                        ni,
                        1.0,
                        sum,
                        ni,
                        &c_o,
                        ni,
                        0.0,
                        &mut part_mut(half, c * no, no),
                        ni,
                    )?;
                }
                gpu.gemm(
                    OP_T,
                    OP_N,
                    ni,
                    oi * li,
                    ni,
                    1.0,
                    &c_all,
                    ni,
                    &*half,
                    ni,
                    0.0,
                    &mut g_mo,
                    ni,
                )?;
            }
            let gpu = held.gpu(GPU0);
            let half = &mut cphf.half;
            // B = (−F_vo + G_vo) + S_vo diag(ε_o), the vo blocks rows o.. of
            // the MO blocks at leading dimension n.
            gpu.geam(
                OP_N,
                OP_N,
                vi,
                oi * li,
                -1.0,
                &part(&f_mo, o, nob - o),
                ni,
                1.0,
                &part(&g_mo, o, nob - o),
                ni,
                half,
                vi,
            )?;
            gpu.dgmm(
                RIGHT,
                vi,
                oi * li,
                &part(&s_mo, o, nob - o),
                ni,
                &part(&d_eps, 0, o * len),
                &mut u_dev,
                vi,
            )?;
            gpu.geam(
                OP_N,
                OP_N,
                vi,
                oi * li,
                1.0,
                &part(&*half, 0, vob),
                vi,
                1.0,
                &part(&u_dev, 0, vob),
                vi,
                &mut b_dev,
                vi,
            )?;
            side.fork_from(gpu.stream())?;
            let down_g = side.stream().download(h_c, &part(&g_mo, 0, nob))?;
            let mo_b = stage_mo.take().expect("staged");
            let down_b = side.stream().download(mo_b, &part(&b_dev, 0, vob))?;
            let (((h_a, h_b), h_c), mo_b) =
                turn_read!(up_s.join(up_f)?.join(down_g)?.join(down_b)?)?;
            out.g_po[x0 * no..x0 * no + nob].copy_from_slice(&h_c[..nob]);
            out.b[x0 * vo..x0 * vo + vob].copy_from_slice(&mo_b[..vob]);

            drop(g_and_b);
            let _cphf = scope!("cphf");
            if k > len {
                let gpu = held.gpu(GPU0);
                gpu.stream().copy_device(
                    &mut part_mut(&mut b_dev, vob, m * vo),
                    &part(&mu_vo, 0, m * vo),
                )?;
            }
            // The batch's CPHF (`Cphf`): M's product is (ε_a − ε_i) ∘ U plus
            // C_vᵀ G(D_U) C_o, D_U against C_o with the left factor 2 C_v U.
            // The last batch's columns run on into the moments' residuals.
            let residuals = &mut out.residuals[x0..x0 + k];
            let (sweeps, fp32_sweeps) = cphf
                .solve_with(
                    held,
                    Self::NAME,
                    (manager, &dims.eri, &shared.basis),
                    orbitals,
                    (
                        &part(&b_dev, 0, k * vo),
                        &mut part_mut(&mut u_dev, 0, k * vo),
                    ),
                    (
                        out.request.tolerance(options.tolerance),
                        options.max_iterations,
                        fp32,
                    ),
                    residuals,
                    product,
                )
                .map_err(unstable_reference)?;
            out.sweeps = out.sweeps.max(sweeps);
            out.fp32_sweeps = out.fp32_sweeps.max(fp32_sweeps);
            progress(format_args!(
                "CPHF of atoms {}..{} of {} in {sweeps} sweeps ({fp32_sweeps} fp32)",
                atoms.start, atoms.end, dims.n_atom,
            ));
            // B̃ = B − (M U − B), from the solve's residual vectors, into
            // the spent G block.
            let gpu = held.gpu(GPU0);
            gpu.geam(
                OP_N,
                OP_N,
                vo_i,
                li,
                1.0,
                &part(&b_dev, 0, vob),
                vo_i,
                -1.0,
                &cphf.residual(len),
                vo_i,
                &mut g_mo,
                vo_i,
            )?;
            let down_u = gpu.stream().download(h_b, &part(&u_dev, 0, k * vo))?;
            let down_b = gpu.stream().download(mo_b, &part(&g_mo, 0, vob))?;
            let (h_a, h_b, mo_b, h_c) = if k > len {
                // M_vo and the moments' residual vectors `M Z − M_vo`, into
                // the stages spent since the upload's turn.
                let down_mu = gpu.stream().download(h_c, &part(&mu_vo, 0, m * vo))?;
                let residual = cphf.residual(k);
                let down_r = gpu.stream().download(h_a, &part(&residual, vob, m * vo))?;
                let (((h_b, mo_b), h_c), h_a) =
                    turn_read!(down_u.join(down_b)?.join(down_mu)?.join(down_r)?)?;
                (h_a, h_b, mo_b, h_c)
            } else {
                let (h_b, mo_b) = turn_read!(down_u.join(down_b)?)?;
                (h_a, h_b, mo_b, h_c)
            };
            out.u[x0 * vo..x0 * vo + vob].copy_from_slice(&h_b[..vob]);
            out.stationary[x0 * vo..x0 * vo + vob].copy_from_slice(&mo_b[..vob]);
            if k > len {
                // Every coordinate's U and B̃ are on the host now, and Z is
                // beside the last batch's U, the dipole's columns first.
                let (z, mu) = (&h_b[vob..k * vo], &h_c[..m * vo]);
                moment_response(
                    &mut out.moment_response,
                    (&out.u, &out.b, &out.stationary),
                    (z, mu),
                    (vo, out.highest),
                );
                let dipole = DIPOLE * vo;
                out.polarizability = polarizability(&z[..dipole], &mu[..dipole], &h_a[..dipole]);
                if keep {
                    field_rotations(&mut out.field[0], &z[..dipole], (n, o));
                }
            }
            // Keeping the stacks or `F^[x]`: G(D^x) at the total first-order
            // density, one pass over the left factors 2 C_v U − C_o S^x_oo,
            // carried to Cᵀ G C through the spent AO stacks and brought
            // down; `F^[x]` adds it to F^(x).
            let h_a = if carry {
                let _whole = scope!("G of the response density");
                let gpu = held.gpu(GPU0);
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    ni,
                    oi,
                    oi,
                    -1.0,
                    &c_o,
                    ni,
                    0,
                    &s_mo,
                    ni,
                    no as i64,
                    0.0,
                    &mut cphf.left,
                    ni,
                    no as i64,
                    li,
                )?;
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    ni,
                    oi,
                    vi,
                    2.0,
                    &c_v,
                    ni,
                    0,
                    &u_dev,
                    vi,
                    vo as i64,
                    1.0,
                    &mut cphf.left,
                    ni,
                    no as i64,
                    li,
                )?;
                // The field's densities, the dipole's alone, join the pass
                // when the plan keeps the stacks.
                let k = if keep { k.min(len + DIPOLE) } else { len };
                if k > len {
                    // The field's three densities join the pass: their left
                    // factors −2 C_v Z^c, U^F_vo being −Z^c.
                    gpu.gemm_strided_batched(
                        OP_N,
                        OP_N,
                        ni,
                        oi,
                        vi,
                        -2.0,
                        &c_v,
                        ni,
                        0,
                        &part(&u_dev, vob, DIPOLE * vo),
                        vi,
                        vo as i64,
                        0.0,
                        &mut part_mut(&mut cphf.left, len * no, DIPOLE * no),
                        ni,
                        no as i64,
                        DIPOLE as i32,
                    )?;
                }
                cphf.two_electron(held, (manager, &dims.eri, &shared.basis), orbitals, k)?;
                let gpu = held.gpu(GPU0);
                for (c, sum) in cphf.sums.iter().take(len).enumerate() {
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        ni,
                        ni,
                        ni,
                        1.0,
                        sum,
                        ni,
                        &c_all,
                        ni,
                        0.0,
                        &mut part_mut(&mut hx, c * n2, n2),
                        ni,
                    )?;
                }
                let stack = len * n2;
                gpu.gemm(
                    OP_T,
                    OP_N,
                    ni,
                    ni * li,
                    ni,
                    1.0,
                    &c_all,
                    ni,
                    &part(&hx, 0, stack),
                    ni,
                    0.0,
                    &mut part_mut(&mut sx, 0, stack),
                    ni,
                )?;
                side.fork_from(gpu.stream())?;
                let down = side.stream().download(h_a, &part(&sx, 0, stack))?;
                let h_a = turn_read!(down)?;
                let at = x0 * n2..x0 * n2 + stack;
                if keep {
                    g_whole[at.clone()].copy_from_slice(&h_a[..stack]);
                }
                if first {
                    for (f, g) in f_first[at].iter_mut().zip(&h_a[..stack]) {
                        *f += *g;
                    }
                }
                if k > len {
                    // The field's G(D^F), carried as the batch's were.
                    for c in 0..DIPOLE {
                        gpu.gemm(
                            OP_N,
                            OP_N,
                            ni,
                            ni,
                            ni,
                            1.0,
                            &cphf.sums[len + c],
                            ni,
                            &c_all,
                            ni,
                            0.0,
                            &mut part_mut(&mut hx, c * n2, n2),
                            ni,
                        )?;
                    }
                    gpu.gemm(
                        OP_T,
                        OP_N,
                        ni,
                        ni * DIPOLE as i32,
                        ni,
                        1.0,
                        &c_all,
                        ni,
                        &part(&hx, 0, DIPOLE * n2),
                        ni,
                        0.0,
                        &mut part_mut(&mut sx, 0, DIPOLE * n2),
                        ni,
                    )?;
                    let down = gpu.stream().download(h_a, &part(&sx, 0, DIPOLE * n2))?;
                    let h_a = turn_read!(down)?;
                    out.field[2].copy_from_slice(&h_a[..DIPOLE * n2]);
                    h_a
                } else {
                    h_a
                }
            } else {
                h_a
            };
            stage = [Some(h_a), Some(h_b), Some(h_c)];
            stage_mo = Some(mo_b);
        }
        out.passes = manager.passes() - passes;
        if keep {
            field_frozen_active(
                &mut out.field,
                eps,
                (n, o, frozen(&shared.config, &shared.dims, &out.request)),
            );
        }
        if !out.frozen_active.is_empty() {
            frozen_active(
                &mut out.frozen_active,
                [&*s_whole, &*f_whole, &*g_whole],
                eps,
                (n, o, frozen(&shared.config, &shared.dims, &out.request)),
            );
        }
        drop(phase);

        // 4. P = Bᵀ U + S_ooᵀ F_oo and Q = S_ooᵀ W, a column batch then
        // each row batch against it.
        let _products = scope!(info, "products");
        let o2 = o * o;
        let oo_i = o2 as i32;
        for cols in batches.clone() {
            let (c0, wc) = (3 * cols.start, 3 * cols.len());
            let wci = wc as i32;
            let [h_u, h_s, h_f] = stage.each_mut().map(|s| s.take().expect("staged"));
            let (mut h_u, mut h_s, mut h_f) = (h_u, h_s, h_f);
            let mut h_g = stage_mo.take().expect("staged");
            h_u[..wc * vo].copy_from_slice(&out.u[c0 * vo..(c0 + wc) * vo]);
            pack_oo(&out.s_po, (n, o), c0..c0 + wc, &mut h_s);
            pack_oo(&out.f_po, (n, o), c0..c0 + wc, &mut h_f);
            pack_oo(&out.g_po, (n, o), c0..c0 + wc, &mut h_g);
            let gpu = held.gpu(GPU0);
            side.fork_from(gpu.stream())?;
            let up = side.stream();
            let ups = up
                .upload(&mut part_mut(&mut u_dev, 0, wc * vo), h_u)?
                .join(up.upload(&mut part_mut(&mut oo_sc, 0, wc * o2), h_s)?)?
                .join(up.upload(&mut part_mut(&mut oo_fc, 0, wc * o2), h_f)?)?
                .join(up.upload(&mut part_mut(&mut oo_gc, 0, wc * o2), h_g)?)?;
            side.record_join()?;
            side.join_into(gpu.stream())?;
            gpu.dgmm(LEFT, oo_i, wci, &oo_sc, oo_i, &e, &mut oo_t, oo_i)?;
            gpu.geam(
                OP_N, OP_N, oo_i, wci, 1.0, &oo_gc, oo_i, 1.0, &oo_t, oo_i, &mut oo_wc, oo_i,
            )?;
            let (((h_u, h_s), h_f), h_g) = turn_read!(ups)?;
            stage_mo = Some(h_g);
            let (mut h_b, mut h_sa) = (h_u, h_s);
            for rows in batches.clone() {
                let (a0, wa) = (3 * rows.start, 3 * rows.len());
                let wai = wa as i32;
                h_b[..wa * vo].copy_from_slice(&out.stationary[a0 * vo..(a0 + wa) * vo]);
                pack_oo(&out.s_po, (n, o), a0..a0 + wa, &mut h_sa);
                let gpu = held.gpu(GPU0);
                side.fork_from(gpu.stream())?;
                let up = side.stream();
                let ups = up
                    .upload(&mut part_mut(&mut b_dev, 0, wa * vo), h_b)?
                    .join(up.upload(&mut part_mut(&mut oo_sa, 0, wa * o2), h_sa)?)?;
                side.record_join()?;
                side.join_into(gpu.stream())?;
                let at = a0 + x * c0;
                let block = (wc - 1) * x + wa;
                gpu.gemm(
                    OP_T,
                    OP_N,
                    wai,
                    wci,
                    vo_i,
                    1.0,
                    &b_dev,
                    vo_i,
                    &u_dev,
                    vo_i,
                    0.0,
                    &mut part_mut(&mut p_acc, at, block),
                    xi,
                )?;
                gpu.gemm(
                    OP_T,
                    OP_N,
                    wai,
                    wci,
                    oo_i,
                    1.0,
                    &oo_sa,
                    oo_i,
                    &oo_fc,
                    oo_i,
                    1.0,
                    &mut part_mut(&mut p_acc, at, block),
                    xi,
                )?;
                gpu.gemm(
                    OP_T,
                    OP_N,
                    wai,
                    wci,
                    oo_i,
                    1.0,
                    &oo_sa,
                    oo_i,
                    &oo_wc,
                    oo_i,
                    0.0,
                    &mut part_mut(&mut q_acc, at, block),
                    xi,
                )?;
                (h_b, h_sa) = turn_read!(ups)?;
            }
            stage = [Some(h_b), Some(h_sa), Some(h_f)];
        }
        // H_resp = R + Rᵀ, R = −2 P + Q: exactly symmetric.
        let gpu = held.gpu(GPU0);
        gpu.geam(
            OP_N, OP_N, xi, xi, -2.0, &p_acc, xi, 1.0, &q_acc, xi, &mut r_acc, xi,
        )?;
        gpu.geam(
            OP_N, OP_T, xi, xi, 1.0, &r_acc, xi, 1.0, &r_acc, xi, &mut p_acc, xi,
        )?;
        let h = h_products.take().expect("staged");
        let h = turn_read!(gpu.stream().download(h, &p_acc)?)?;
        out.response.copy_from_slice(&h[..x * x]);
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

/// `hessian_response.json`'s name.
const RECORD: &str = "hessian_response.json";

/// The fields of `hessian_response.json` a load reads: the CPHF's record,
/// the dipole's response term, its columns' residuals and the
/// polarizability; and under `[scf.response] moment_derivatives` 2 or 3 the
/// quadrupole's and the octupole's response terms and residuals, which a
/// record written at a lower order leaves empty.
#[derive(Deserialize)]
struct Record {
    sweeps: usize,
    passes: usize,
    dipole_response: Vec<f64>,
    dipole_residuals: [f64; DIPOLE],
    polarizability: [f64; DIPOLE * DIPOLE],
    #[serde(default)]
    quadrupole_response: Vec<f64>,
    #[serde(default)]
    quadrupole_residuals: Vec<f64>,
    #[serde(default)]
    octupole_response: Vec<f64>,
    #[serde(default)]
    octupole_residuals: Vec<f64>,
}

/// The record's names of the moments of each order, 1 to 3, the prefix of
/// its `_response` and `_residuals` fields.
const MOMENTS: [&str; 3] = ["dipole", "quadrupole", "octupole"];

impl Record {
    /// The response term and the residuals of the moments of `order`, 1 to
    /// 3, as the record holds them.
    fn order(&self, order: usize) -> (&[f64], &[f64]) {
        match order {
            1 => (&self.dipole_response, &self.dipole_residuals),
            2 => (&self.quadrupole_response, &self.quadrupole_residuals),
            _ => (&self.octupole_response, &self.octupole_residuals),
        }
    }

    /// The record's moments against the config's `highest` order and
    /// `n_atom`.
    ///
    /// # Errors
    /// `InvalidConfig`, naming `[scf.response]` and the file, for a
    /// response term of an order through `highest` that is not `3 n_atom`
    /// rows of its Cartesian powers, or its residuals not one a power: a
    /// record written at a lower order.
    fn check(&self, highest: usize, n_atom: usize) -> Result<()> {
        for (order, name) in (1..=highest).zip(MOMENTS) {
            let nc = components(order).len();
            let (response, residuals) = self.order(order);
            let expected = nc * 3 * n_atom;
            if response.len() != expected || residuals.len() != nc {
                return Err(Error::config(format!(
                    "[scf.response] load = true: '{RECORD}': {name}_response holds {} \
                     values, not {expected}, or {name}_residuals {}, not {nc}",
                    response.len(),
                    residuals.len()
                )));
            }
        }
        Ok(())
    }
}

/// One line of the step's progress at `info`, flushed at once, so a run
/// stopped part way (a time cap's SIGTERM skips the logger's flush at
/// exit) says how far it got.
fn progress(args: std::fmt::Arguments<'_>) {
    log::info!("hessian_response: {args}");
    fb_core::log::flush();
}

/// [`HessianResponseOutput::batch`] at batches of `atoms` atoms. The
/// bytes that hold every atom are the larger, device or pinned, of a batch
/// of them all's [`batch_least`], the least `[eri] mem_per_gpu` at which
/// [`atom_batch`] takes one batch, and the path of the first derivatives
/// ([`holds_first_derivatives`]).
fn batch_line(shared: &Shared, request: &ResponseRequest, atoms: usize) -> String {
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
    format!(
        "{} coordinates in batches of {atoms} of the {n_atom} atoms, {} batches, the widest the \
         ERI buffer holds within {} B ({key}){wider}{built}",
        3 * n_atom,
        n_atom.div_ceil(atoms.max(1)),
        eri_limit(shared)
    )
}

/// The step's stream on gpu0, which its copies run on: forked from gpu0's
/// stream behind the work a copy must follow, and joined into it ahead of
/// the work that reads an upload, so a copy's `Pending` borrows no BLAS
/// handle's stream.
///
/// # Errors
/// `InvalidConfig` when the step has no stream on gpu0: a plan with no
/// device.
fn side(streams: &StepStreams) -> Result<&ForkStream> {
    streams
        .gpus()
        .iter()
        .find(|g| g.gpu() == GPU0)
        .and_then(|g| g.streams().first())
        .ok_or_else(|| Error::config("the hessian_response step runs on a device"))
}

/// The batches of `atoms` atoms a batch over `n_atom`, the last shorter.
fn batches(n_atom: usize, atoms: usize) -> impl Iterator<Item = Range<usize>> + Clone {
    (0..n_atom)
        .step_by(atoms)
        .map(move |a| a..(a + atoms).min(n_atom))
}

/// The CPHF's `Divergence`, `p·Mp ≤ 0`, worded as what it means here: the
/// orbital Hessian is not positive definite, so the SCF found an unstable
/// reference, not a minimum, and the solver did not fail. Every other
/// error passes unchanged.
fn unstable_reference(mut error: Error) -> Error {
    if error.kind == ErrorKind::Divergence {
        error.message = format!(
            "{}: the RHF solution is an unstable reference (the orbital Hessian M has a \
             direction of non-positive curvature), so it has no Hessian of a minimum",
            error.message
        );
    }
    error
}

/// `out[.., c] = Cᵀ X_c C_o` for the first `len` matrices `X_c` of `x`, at
/// a stride of `stride`, `half` taking each `X_c C_o`: `n_ao × n_occ len`.
fn to_mo(
    gpu: &mut GpuResources,
    (n, o, len): (usize, usize, usize),
    c: &Part<'_, f64>,
    (x, stride): (&impl DeviceSlice<f64>, usize),
    half: &mut DeviceScratch<'_, f64>,
    out: &mut DeviceScratch<'_, f64>,
) -> Status {
    // In range: `atom_batch` held a batch's extents to i32.
    let (ni, oi, li) = (n as i32, o as i32, len as i32);
    gpu.gemm_strided_batched(
        OP_N,
        OP_N,
        ni,
        oi,
        ni,
        1.0,
        x,
        ni,
        stride as i64,
        c,
        ni,
        0,
        0.0,
        half,
        ni,
        (n * o) as i64,
        li,
    )?;
    gpu.gemm(
        OP_T,
        OP_N,
        ni,
        oi * li,
        ni,
        1.0,
        c,
        ni,
        &*half,
        ni,
        0.0,
        out,
        ni,
    )
}

/// `d^x_e = M_e·U^x + Z^e·r^x` into `into`, an order after the other
/// through `highest`, each `3 n_atom` rows of its `n_c` powers, from the
/// heap's U, B and `B̃`, columns of `vo`, `r^x = B̃^x − B^x`, and the
/// moments' solutions `z` and right-hand sides `mu`, [`columns`] of `vo`
/// each in the same order: `3 n_atom vo` products a power, on the step's
/// thread.
fn moment_response(
    into: &mut [f64],
    (u, b, stationary): (&[f64], &[f64], &[f64]),
    (z, mu): (&[f64], &[f64]),
    (vo, highest): (usize, usize),
) {
    let x = u.len() / vo;
    for order in 1..=highest {
        let (start, nc) = (columns(order - 1), components(order).len());
        let block = &mut into[x * start..x * (start + nc)];
        let coordinates = u.chunks_exact(vo).zip(b.chunks_exact(vo));
        for ((d, (u, b)), stationary) in block
            .chunks_exact_mut(nc)
            .zip(coordinates)
            .zip(stationary.chunks_exact(vo))
        {
            for (c, d) in d.iter_mut().enumerate() {
                let column = (start + c) * vo..(start + c + 1) * vo;
                let (z, mu) = (&z[column.clone()], &mu[column]);
                *d = (0..vo)
                    .map(|e| mu[e] * u[e] + z[e] * (stationary[e] - b[e]))
                    .sum();
            }
        }
    }
}

/// The polarizability's stationary form from the dipole's solutions `z`,
/// right-hand sides `mu` and residual vectors `r = M Z − μ_vo`, three
/// columns of `vo` each: `α_cd = 4 (μ_c·Z^d − Z^c·r^d)`, each pair's mean,
/// `3 · 3 · 2 vo` products on the step's thread.
fn polarizability(z: &[f64], mu: &[f64], r: &[f64]) -> [f64; DIPOLE * DIPOLE] {
    let vo = z.len() / DIPOLE;
    // The dot of column c of `a` with column d of `b`.
    let dot = |a: &[f64], c: usize, b: &[f64], d: usize| -> f64 {
        let (a, b) = (&a[c * vo..(c + 1) * vo], &b[d * vo..(d + 1) * vo]);
        a.iter().zip(b).map(|(a, b)| a * b).sum()
    };
    let one = |c: usize, d: usize| 4.0 * (dot(mu, c, z, d) - dot(z, c, r, d));
    let mut alpha = [0.0; DIPOLE * DIPOLE];
    for c in 0..DIPOLE {
        for d in c..DIPOLE {
            let mean = 0.5 * (one(c, d) + one(d, c));
            alpha[DIPOLE * c + d] = mean;
            alpha[DIPOLE * d + c] = mean;
        }
    }
    alpha
}

/// U's frozen-active block into `into`, `n_frozen n_act` a coordinate,
/// `U^x_cj = (F_cj + G_cj − ε_j S_cj) / (ε_j − ε_c)` at `c + n_frozen (j −
/// n_frozen)`, from the whole stacks `[S, F, G]`, `n_ao²` a coordinate, and
/// the orbital energies `eps`, at `(n_ao, n_occ, n_frozen)`: a few products
/// an element, on the step's thread.
fn frozen_active(
    into: &mut [f64],
    [s, f, g]: [&[f64]; 3],
    eps: &[f64],
    (n, o, nf): (usize, usize, usize),
) {
    let n2 = n * n;
    for (x, block) in into.chunks_exact_mut(nf * (o - nf)).enumerate() {
        for j in nf..o {
            for c in 0..nf {
                let at = x * n2 + c + n * j;
                block[c + nf * (j - nf)] = (f[at] + g[at] - eps[j] * s[at]) / (eps[j] - eps[c]);
            }
        }
    }
}

/// The occupied blocks of coordinates `range` of `stack` (each `n_ao ×
/// n_occ`, its first `n_occ` rows the block), packed `n_occ × n_occ` side
/// by side into the head of `into`.
fn pack_oo(stack: &[f64], (n, o): (usize, usize), range: Range<usize>, into: &mut [f64]) {
    for (c, x) in range.enumerate() {
        for j in 0..o {
            let from = x * n * o + n * j;
            into[c * o * o + o * j..c * o * o + o * j + o].copy_from_slice(&stack[from..from + o]);
        }
    }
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
            ("response_hessian.npy", Vec::from([x, x])),
            ("orbital_response.npy", Vec::from([x, o, v])),
            ("cphf_residuals.npy", Vec::from([x])),
            ("overlap_derivative_mo.npy", Vec::from([x, o, n])),
            ("fock_derivative_mo.npy", Vec::from([x, o, n])),
            ("overlap_density_two_electron_mo.npy", Vec::from([x, o, n])),
            ("cphf_right_hand_side.npy", Vec::from([x, o, v])),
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
            ((|o| &o.response, |o| &mut o.response), None),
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
            "hessian_response: {} coordinates in batches of {} atoms, CPHF at most {} sweeps a \
             batch ({} fp32), largest residual {largest:.2e}, {} J/K passes{}",
            3 * shared.dims.n_atom,
            out.atoms,
            out.sweeps,
            out.fp32_sweeps,
            out.passes,
            if out.store.is_empty() {
                String::new()
            } else {
                format!(
                    ", products over an explicit orbital Hessian of {} bytes",
                    8 * out.store.len()
                )
            }
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A divergence is worded as an unstable reference and keeps the
    /// solver's message; any other error passes unchanged.
    #[test]
    fn a_divergence_is_an_unstable_reference() {
        let error = unstable_reference(Error::divergence(
            "hessian_response: p·Ap = -1.0e-3 in column 2 at sweep 1",
        ));
        assert_eq!(error.kind, ErrorKind::Divergence);
        assert!(
            error
                .message
                .starts_with("hessian_response: p·Ap = -1.0e-3")
                && error.message.contains("unstable reference"),
            "{}",
            error.message
        );
        let other = unstable_reference(Error::max_iterations_exceeded("hessian_response: 3"));
        assert_eq!(other.message, "hessian_response: 3");
    }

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
                "calculation = \"hessian\"\n[molecule]\nxyz = \"benzene.xyz\"\n[basis]\n\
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

    /// `[scf.response] explicit_orbital_hessian` unset is on under `calculation
    /// = "mp2_hessian"` where the triangle and the MO store fit the host
    /// cap, to the byte, and off a byte under it; set, it is kept; under
    /// `"hessian"` it stays unset, off (`docs/mp2_hessian.md`, "Config").
    #[test]
    fn the_mp2_hessian_takes_the_triangle_where_the_host_holds_it() {
        use fb_core_gpu::budget::Backing;
        use fb_core_gpu::flow::Bus;

        let setup = |calculation: &str, hessian: &str| {
            let text = format!(
                "calculation = \"{calculation}\"\n[molecule]\nxyz = \"benzene.xyz\"\n[basis]\n\
                 name = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n{hessian}"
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
        let bus = setup("mp2_hessian", "");
        assert_eq!(key(&bus), Some(true));
        assert_eq!(key(&setup("hessian", "")), None);
        let off = "[scf.response]\nexplicit_orbital_hessian = false\n";
        assert_eq!(key(&setup("mp2_hessian", off)), Some(false));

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
            resolve_explicit(&mut config, dims, cap);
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

    /// Benzene's DF-MP2 Hessian in cc-pVDZ / cc-pVDZ-JKFIT at the
    /// defaults, writing nothing.
    fn mp2_benzene_config() -> Config {
        let text = "calculation = \"mp2_hessian\"\n[molecule]\nxyz = \"benzene.xyz\"\n[basis]\n\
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

    /// The check of `docs/rules.md`'s row of `[scf.response] mo_store_product`
    /// under `"mp2_hessian"`: at the defaults, a host cap a MiB under the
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

        let text = "calculation = \"hessian\"\n[molecule]\nxyz = \"h2o.xyz\"\n[basis]\n\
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

    /// The batches cover every atom once, in order, the last shorter.
    #[test]
    fn the_batches_cover_every_atom() {
        let cut: Vec<_> = batches(7, 3).collect();
        assert_eq!(cut, [0..3, 3..6, 6..7]);
        let whole: Vec<_> = batches(4, 4).map(|r| (r.start, r.end)).collect();
        assert_eq!(whole, [(0, 4)]);
    }
}
