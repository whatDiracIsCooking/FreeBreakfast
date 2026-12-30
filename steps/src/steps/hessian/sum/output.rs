//! [`HessianOutput`], every `Hessian<M>`'s `Output` and its accessors (the
//! parent's module doc), in a module of its own beside the step, which
//! would pass the step files' length cap with it; the CASSCF's record in
//! it is `casscf::hessian`'s ([`CasscfHessianRecord`]).

use fb_core_gpu::budget::HeapBuf;

use crate::steps::casscf::hessian::sum::CasscfHessianRecord;

/// Holds the Hessian on the host and what the run found of it.
///
/// Beside it are its terms under `[hessian] terms`, its checks, the CPHF's
/// record, the frequencies and the method's hook's fields, each where the
/// method has it; of `Hessian<Casscf>`, the CASSCF's record in place of the
/// CPHF's ([`CasscfHessianRecord`]).
pub struct HessianOutput {
    pub(crate) total: HeapBuf<f64>,
    pub(crate) terms: Option<HeapBuf<f64>>,
    /// The terms' names, in [`HessianOutput::terms`]' order, the hook's.
    pub(crate) names: &'static [&'static str],
    pub(crate) frequencies: HeapBuf<f64>,
    /// [`HessianOutput::moment_derivative`] of each order, 1 to 3, empty
    /// past `[scf.response] moment_derivatives`.
    pub(crate) derivatives: [HeapBuf<f64>; 3],
    pub(crate) intensities: HeapBuf<f64>,
    pub(crate) polarizability: [f64; 9],
    /// The method's heap ([`HessianHook::heap`](super::HessianHook::heap)): MP2's relaxed density
    /// `D_rel = D + P_AO`, `n_ao²`; empty under the SCF.
    pub(crate) d_rel: HeapBuf<f64>,
    pub(crate) modes: usize,
    pub(crate) projected: f64,
    pub(crate) asymmetry: f64,
    pub(crate) sum_rule: f64,
    pub(crate) gradient_max_abs: f64,
    pub(crate) sweeps: usize,
    pub(crate) passes: usize,
    pub(crate) residual: f64,
    /// MP2's Z-vector's sweeps and true residual; none under the SCF.
    pub(crate) z_vector: Option<(usize, f64)>,
    /// CCSD's solves: Λ's last update's largest element, `ccsd_response`'s
    /// true residual and the first-order amplitudes' largest last update,
    /// `hessian.json`'s `lambda_update`, `response_residual` and
    /// `first_order_update`; none under the others.
    pub(crate) ccsd: Option<[f64; 3]>,
    /// The CASSCF's record, `Hessian<Casscf>`'s; none under the others.
    pub(crate) casscf: Option<CasscfHessianRecord>,
}

impl HessianOutput {
    /// `d²E/dx dy`, `3 n_atom × 3 n_atom` hartree/bohr², element `(x, y)`
    /// at `x 3 n_atom + y`: the terms' sum symmetrized, exactly symmetric.
    #[must_use]
    pub fn total(&self) -> &[f64] {
        &self.total
    }

    /// Under `[hessian] terms`, each term by its name, as summed, before
    /// symmetrizing: the SCF's `one_electron` (`Σ D d²(T + V) − Σ W d²S`),
    /// `nuclear_repulsion`, `coulomb` and `exchange` (each its
    /// three-center term, its cross term and its metric term, exchange's
    /// that of `−¼ tr(D K)`) and `response`; MP2's `explicit`,
    /// `amplitudes` and `response`; CCSD's the same three; the CASSCF's of one root `explicit`
    /// (E_xy's one-electron, nuclear, three-center, metric and three cross
    /// terms), `connection` (E_xy's connection terms, `−Σ W S^xy` among
    /// them) and `response` (E_xλ λ^y), of a state average's root `exy`
    /// (E_xy at the Lagrangian, z's part folded in), `lxlambda_lambda`
    /// (L_xλ λ^y, which the total takes with its transpose),
    /// `root_hessian` (λ^x · ∇²E_I λ^y), `third` (λ^x · T(·, λ^y, z)) and
    /// `rotation` (the eliminated pairs'), with dynamic weights those five
    /// at the mix v and the dynamic z, then `dynamic_first` (H′, the W′
    /// cross terms) and `dynamic_second` (H″, the W″ term); none without.
    pub fn terms(&self) -> impl Iterator<Item = (&'static str, &[f64])> {
        let len = self.total.len().max(1);
        let names = self.names;
        self.terms
            .iter()
            .flat_map(move |t| names.iter().copied().zip(t.chunks_exact(len)))
    }

    /// The internal modes' wavenumbers, cm⁻¹, ascending, an imaginary one
    /// negative: `3 n_atom − 6`, `3 n_atom − 5` for a linear molecule.
    #[must_use]
    pub fn frequencies(&self) -> &[f64] {
        &self.frequencies[..self.modes]
    }

    /// The dipole moment's derivative by the nuclei, `∂μ_c/∂x` in e (e bohr
    /// per bohr), `3 n_atom × 3` at `3 x + c`, about the origin of the xyz
    /// frame: the electrons' charge −1, the nuclei's Z; the CASSCF's the
    /// root's (`docs/casscf_hessian.md`, "The dipole derivative").
    #[must_use]
    pub fn dipole_derivative(&self) -> &[f64] {
        &self.derivatives[0]
    }

    /// The derivative by the nuclei of the moments of `order` about the
    /// origin of the xyz frame, `∂M_e/∂x` for each Cartesian power `e` of
    /// [`components`]`(order)`, raw Cartesian in atomic units (e
    /// bohr^(order − 1)), `3 n_atom × n_c` at `n_c x + c`, the electrons'
    /// charge −1 and the nuclei's Z: order 1 is
    /// [`Self::dipole_derivative`], 2 the quadrupole's (`n_c` = 6) and 3
    /// the octupole's (10), the SCF's alone. Empty for an order past
    /// `[scf.response] moment_derivatives` or outside 1 to 3.
    ///
    /// [`components`]: fb_integrals_host::r_moment::components
    #[must_use]
    pub fn moment_derivative(&self, order: usize) -> &[f64] {
        self.derivatives
            .get(order.wrapping_sub(1))
            .map_or(&[], |d| &d[..])
    }

    /// The static polarizability, `α_cd = ∂μ_c/∂F_d` in bohr³, `3 × 3` at
    /// `3 c + d`: the SCF's `hessian_response`'s, MP2's the relaxed
    /// dipole's response, each pair the mean of the part's two.
    #[must_use]
    pub fn polarizability(&self) -> &[f64] {
        &self.polarizability
    }

    /// The internal modes' IR intensities, km/mol, in
    /// [`Self::frequencies`]' order.
    #[must_use]
    pub fn intensities(&self) -> &[f64] {
        &self.intensities[..self.modes]
    }

    /// The largest `|H − Hᵀ|` of the terms' sum, which symmetrizing
    /// discards.
    #[must_use]
    pub fn asymmetry(&self) -> f64 {
        self.asymmetry
    }

    /// The largest `|Σ_A H[3 A + k][y]|` of [`Self::total`].
    #[must_use]
    pub fn sum_rule(&self) -> f64 {
        self.sum_rule
    }

    /// The gradient's largest component, hartree/bohr.
    #[must_use]
    pub fn gradient_max_abs(&self) -> f64 {
        self.gradient_max_abs
    }

    /// The CASSCF's record, `Hessian<Casscf>`'s; none under the others.
    #[must_use]
    pub fn casscf(&self) -> Option<&CasscfHessianRecord> {
        self.casscf.as_ref()
    }
}
