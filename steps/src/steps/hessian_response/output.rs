//! What `hessian_response` leaves: its `Output` and the readers' views of it.

use std::ops::Range;

use fb_core_gpu::budget::HeapBuf;
#[cfg(doc)]
use fb_integrals::df_eri::EriManager;
use fb_recipes::pcg::FlexibleCounts;
use fb_scf::hessian_response::{Outputs, ResponseHeap, columns};

use super::DIPOLE;
#[cfg(doc)]
use super::batch::block;
use crate::steps::hessian::ResponseRequest;

/// What the CPHF left, on the host, and the MO stacks over every
/// coordinate, which the closing products read (`response_hessian`).
pub struct HessianResponseOutput {
    /// U, `n_vir n_occ × 3 n_atom`, `U^x_ai` at `a + n_vir i` of column x.
    pub(super) u: HeapBuf<f64>,
    /// Each column's true residual `‖M U^x − B^x‖`, the `3 n_atom`
    /// coordinates' then the moments' ([`columns`]).
    pub(super) residuals: HeapBuf<f64>,
    /// The MO stacks `C_pᵀ X C_o` of S^x, F^(x) and G(D_S^x), `n_ao n_occ`
    /// a coordinate, `X_pi` at `p + n_ao i`, which `response_hessian`
    /// reads; and B, as U.
    pub(crate) s_po: HeapBuf<f64>,
    pub(crate) f_po: HeapBuf<f64>,
    pub(crate) g_po: HeapBuf<f64>,
    pub(super) b: HeapBuf<f64>,
    /// `B̃ = B + r`, as U: the closing products' left factor.
    pub(crate) stationary: HeapBuf<f64>,
    /// [`HessianResponseOutput::moment_response`] of each order, one
    /// after the other.
    pub(super) moment_response: HeapBuf<f64>,
    /// `[scf.response] moment_derivatives`, the highest order solved.
    pub(super) highest: usize,
    /// [`HessianResponseOutput::polarizability`].
    pub(super) polarizability: [f64; DIPOLE * DIPOLE],
    /// The J/K weights of a pass of `3 s + m` densities, m the moments'
    /// columns ([`columns`]), each its own sum:
    /// the identity, then it times −½.
    pub(super) weights: HeapBuf<f64>,
    pub(super) atoms: usize,
    /// The coordinates a CPHF block ([`block`]).
    pub(super) block: usize,
    /// [`HessianResponseOutput::batch`].
    pub(super) batch: String,
    /// The explicit orbital Hessian's two-electron part, its lower
    /// triangle in packed rows over the rotations `i + n_occ a`, with
    /// `[scf.response] explicit_orbital_hessian` ([`EriManager::orbital_hessian`]);
    /// empty without it.
    pub(super) store: HeapBuf<f64>,
    /// [`HessianResponseOutput::stacks`]: S^x, F^(x) and G(D^x), `n_ao²` a
    /// coordinate, when the plan keeps them; empty otherwise.
    pub(super) whole: [HeapBuf<f64>; 3],
    /// [`HessianResponseOutput::frozen_active`].
    pub(super) frozen_active: HeapBuf<f64>,
    /// [`HessianResponseOutput::field`]: U^F, `Cᵀ μ C` and G(D^F),
    /// `n_ao² × 3` each, when the plan keeps the stacks; empty otherwise.
    pub(super) field: [HeapBuf<f64>; 3],
    /// [`HessianResponseOutput::first_order`]: S^x and `F^[x]`, `n_ao²` a
    /// coordinate, where the cubic requests them; empty otherwise.
    pub(super) first_order: [HeapBuf<f64>; 2],
    pub(super) sweeps: usize,
    pub(super) fp32_sweeps: usize,
    pub(super) passes: usize,
    /// The products M's solves took, each a pass over the triangle where
    /// the step holds it and the ERI buffer a block's columns.
    pub(super) products: usize,
    /// [`HessianResponseOutput::inner_outer`].
    pub(super) inner_outer: FlexibleCounts,
    /// The readers' folded request the step was budgeted at.
    pub(super) request: ResponseRequest,
}

impl HessianResponseOutput {
    /// The heap [`fb_scf::hessian_response::run`] fills: the stacks, the
    /// explicit orbital Hessian's triangle and the J/K weights.
    pub(super) fn heap(&mut self) -> Outputs<'_> {
        let heap = ResponseHeap {
            s_po: &mut self.s_po,
            f_po: &mut self.f_po,
            g_po: &mut self.g_po,
            b: &mut self.b,
            u: &mut self.u,
            stationary: &mut self.stationary,
            residuals: &mut self.residuals,
            moment_response: &mut self.moment_response,
            polarizability: &mut self.polarizability,
            whole: self.whole.each_mut().map(|s| &mut s[..]),
            frozen_active: &mut self.frozen_active,
            field: self.field.each_mut().map(|s| &mut s[..]),
            first_order: self.first_order.each_mut().map(|s| &mut s[..]),
        };
        Outputs {
            heap,
            store: &mut self.store,
            weights: &mut self.weights,
        }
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
    pub(super) fn coordinates(&self) -> usize {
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
