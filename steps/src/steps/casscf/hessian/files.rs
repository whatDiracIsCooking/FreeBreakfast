//! `casscf_hessian_response`'s `Output` and `Hessian<Casscf>`'s record
//! and their accessors, in a module of their own beside the steps, which
//! would pass their length's cap with them; `Hessian<Casscf>`'s file list
//! is `total`'s and `casscf_hessian_response`'s `hessian_files`'.

use fb_ci::strings::StringSet;
use fb_core_gpu::budget::{Budget, HeapBuf};
use fb_mcscf::df_hessian::DYNAMIC_TERMS;
use fb_mcscf::hessian_response::RESPONSE_TERMS;

use crate::bus::Shared;
use crate::steps::nevpt2::hessian::sum::Nevpt2HessianRecord;

/// The CP-CASSCF columns of one root (`docs/casscf_hessian.md`, "The
/// state-specific Hessian", "The state-averaged Hessian"),
///
/// ```text
/// A λ^x = −∂_x g        E_xλ λ^y = G^x_o · λ^y_o + G^x_c · λ^y_c
/// ```
///
/// λ^x a column a coordinate on the host, the field's three
/// λ^F last (`docs/casscf_hessian.md`, "The dipole derivative"), λ_o over
/// the packed pairs, λ_c
/// unweighted in PySCF's `gen_g_hop` coordinates (`dim` a root, root r's
/// from `r dim`) and at a state average Θ, a pair that rotates at its
/// weights a column; G^x the energy's rows of `DfHessian<Casscf>`'s
/// right-hand sides. The response, `3 n_atom × 3 n_atom` at
/// `x · 3 n_atom + y` in hartree/bohr², as formed, before any
/// symmetrizing: of one root
/// E_xλ λ^y, of a state average's root its four terms (`terms`, each
/// laid out as the response) summed, L_xλ Λ twice, once transposed. Each
/// column's products of H̃ and unreduced residual, and the probe column's
/// Rayleigh quotient ρ ≥ λ_min(H̃). With dynamic weights (`docs/casscf_hessian.md`,
/// "Dynamic weights") λ^x solves `(A + G W′ Gᵀ) λ^x = −∂_x F` by Woodbury,
/// and each root's g_s·λ^x is kept.
pub struct CasscfHessianResponseOutput {
    pub(super) lambda_orbital: HeapBuf<f64>,
    pub(super) lambda_ci: HeapBuf<f64>,
    pub(super) lambda_theta: HeapBuf<f64>,
    pub(super) response: HeapBuf<f64>,
    /// The field block at `3 x + c`.
    pub(super) field: HeapBuf<f64>,
    /// A state average's field block's terms, [`FIELD_TERMS`]' order, each
    /// laid out as `field`; empty for one root.
    pub(super) field_terms: HeapBuf<f64>,
    pub(super) terms: HeapBuf<f64>,
    pub(super) products: HeapBuf<usize>,
    pub(super) residuals: HeapBuf<f64>,
    /// With dynamic weights g_s·λ^x at `s + nroots x`, and beside a QD
    /// `[nevpt2]` each root's D_x a_r past it, laid out the same; empty at
    /// fixed.
    pub(super) g_lambda: HeapBuf<f64>,
    /// Under [`CouplingPairs`](super::CouplingPairs) each coupling pair's
    /// z·H_r·λ^x, then the state's own through the same columns, each
    /// laid out as D_x a_r; empty otherwise.
    pub(super) pairs_h_lambda: HeapBuf<f64>,
    pub(super) rho: f64,
    /// The columns a batch of the solve takes.
    pub(super) columns: usize,
    pub(super) sets: (StringSet, StringSet),
}

impl CasscfHessianResponseOutput {
    /// The response, `3 n_atom × 3 n_atom` at `x · 3 n_atom + y`: `E_xλ
    /// λ^y` of one root, the [`Self::terms`] summed of a state average's,
    /// `lxlambda_lambda` with its transpose.
    #[must_use]
    pub fn response(&self) -> &[f64] {
        &self.response
    }

    /// The field's response (`docs/casscf_hessian.md`, "The dipole
    /// derivative"), element `(x, c)` at `3 x + c` in e: of one root `E_xλ
    /// λ^F = G^x_o · λ^F_o + G^x_c · λ^F_c`; of a state average's root at
    /// any weights its [`Self::field_terms`] summed.
    #[must_use]
    pub fn field(&self) -> &[f64] {
        &self.field
    }

    /// A state average's root's field terms by name, each laid out as
    /// [`Self::field`], each the coordinates' term at y = F_c:
    /// `lxlambda_lambda`, L_xλ λ^F, x's own stack against λ^F;
    /// `lambda_lxf`, λ^xᵀ L_λF ([`fb_mcscf::sa_terms::Tenants::lxf`]);
    /// `root_hessian`, λ^x · ∇²E_I λ^F; `third`, λ^x · T(·, λ^F, z);
    /// `rotation`, the eliminated pairs' 2 ℋ^x_Is ℋ^F_Is / (E_I − E_s)
    /// ([`fb_mcscf::root_rotation::term`]), zero when no pair holding root
    /// I has equal weights. With dynamic weights the first four are at the
    /// mix v and the dynamic z, `rotation` zero, and two more follow,
    /// `dynamic_first` and `dynamic_second`, H′ and H″'s field block
    /// (`docs/casscf_hessian.md`, "The dipole derivative", its dynamic
    /// weights). None for one root.
    pub fn field_terms(&self) -> impl Iterator<Item = (&'static str, &[f64])> {
        let len = self.field.len().max(1);
        (FIELD_TERMS.into_iter().chain(DYNAMIC_TERMS)).zip(self.field_terms.chunks_exact(len))
    }

    /// A state average's root's response terms by name, each laid out as
    /// [`Self::response`]: `lxlambda_lambda`, L_xλ λ^y; `root_hessian`,
    /// λ^x · ∇²E_I λ^y; `third`, λ^x · T(·, λ^y, z); `rotation`, the
    /// eliminated pairs' 2 ℋ^x_Is ℋ^y_Is / (E_I − E_s), zero when no pair
    /// holding root I has equal weights. With dynamic weights the first
    /// three are at the mix v = e_I + u and the dynamic z, `root_hessian`
    /// λ^x · Σ_s v_s ∇²E_s λ^y and `rotation` zero (every pair rotates),
    /// and two more follow: `dynamic_first`, H′, the W′ cross terms, and
    /// `dynamic_second`, H″, the W″ term
    /// ([`fb_mcscf::dynamic_hessian::corrections`]). None for one root.
    pub fn terms(&self) -> impl Iterator<Item = (&'static str, &[f64])> {
        let len = self.response.len().max(1);
        (RESPONSE_TERMS.into_iter().chain(DYNAMIC_TERMS)).zip(self.terms.chunks_exact(len))
    }

    /// λ_o, the packed pairs a column; λ_c, `dim × nroots` a column; and
    /// Θ, a rotating pair a column, empty for one root.
    #[must_use]
    pub fn lambda(&self) -> (&[f64], &[f64], &[f64]) {
        (&self.lambda_orbital, &self.lambda_ci, &self.lambda_theta)
    }

    /// Each column's products of H̃, its true residual's among them.
    #[must_use]
    pub fn products(&self) -> &[usize] {
        &self.products
    }

    /// Each column's unreduced residual, in the solve's rows.
    #[must_use]
    pub fn residuals(&self) -> &[f64] {
        &self.residuals
    }

    /// With dynamic weights each root's g_s·λ^x at `s + nroots x`, g_s its
    /// orbital gradient (`casscf_response`'s): the parameters' part of
    /// dE_s/dx = E_s^(x) + V_nn^x + g_s·λ^x. Empty at fixed weights.
    #[must_use]
    pub fn g_lambda(&self) -> &[f64] {
        self.g_lambda_and_d_a().0
    }

    /// Beside a QD `[nevpt2]` with dynamic weights, each root's D_x a_r =
    /// z·g_r^(x) + z·H_r·λ^x at `r + nroots x`, a_r = z·g_r against NEVPT2's
    /// z, the total derivative `dynamic_first` takes
    /// (`docs/nevpt2_hessian.md`, "Dynamic weights"): z·g_r^(x)
    /// `DfHessian<Casscf>`'s and z·H_r·λ^x a one-hot product a root over Λ
    /// and z. Empty otherwise.
    #[must_use]
    pub fn d_a(&self) -> &[f64] {
        self.g_lambda_and_d_a().1
    }

    /// Under [`CouplingPairs`](super::CouplingPairs), with dynamic weights
    /// beside a QD `[nevpt2]`: each coupling pair's z·H_r·λ^x at its kept
    /// (Z, z, Θ) (`nevpt2_eigenvector_response`'s
    /// [`CouplingPair`](crate::CouplingPair)), `nroots × n_x` a pair at `r
    /// + nroots x`, pairs P < Q in row order, a pair after another; and the
    /// state's own z·H_r·λ^x rebuilt as a further column, which with
    /// z·g_r^(x) is [`Self::d_a`]. `None` without the request.
    #[must_use]
    pub fn pairs_h_lambda(&self) -> Option<(&[f64], &[f64])> {
        let one = self.d_a().len();
        let at = self.pairs_h_lambda.len().checked_sub(one)?;
        (one > 0).then(|| self.pairs_h_lambda.split_at(at))
    }

    /// [`Self::g_lambda`] and [`Self::d_a`]: the slab's halves beside a
    /// QD `[nevpt2]`, its whole and nothing elsewhere, `nroots × n_x` each,
    /// which λ_c's `dim × nroots × n_x` gives.
    fn g_lambda_and_d_a(&self) -> (&[f64], &[f64]) {
        let dim = self.sets.0.count() * self.sets.1.count();
        let half = self.lambda_ci.len() / dim.max(1);
        self.g_lambda.split_at(half.min(self.g_lambda.len()))
    }

    /// The probe column's Rayleigh quotient, a bound above H̃'s least
    /// eigenvalue.
    #[must_use]
    pub fn rho(&self) -> f64 {
        self.rho
    }

    /// The CP columns a batch of the solve took: the widest whose scratch
    /// is within `[eri] mem_per_gpu`, unset the manager's default.
    #[must_use]
    pub fn columns(&self) -> usize {
        self.columns
    }
}

/// A state average's field terms by name, in the order
/// [`CasscfHessianResponseOutput::field_terms`] holds them,
/// `fb_mcscf::df_hessian`'s.
pub(super) use fb_mcscf::df_hessian::FIELD_TERMS;

/// One root's three parts by name, in the order
/// [`HessianOutput::terms`](crate::HessianOutput::terms) holds them:
/// `hessian.json`'s `terms` keys.
pub(super) const TERMS: [&str; 3] = ["explicit", "connection", "response"];

/// A state average's root's five parts by name, in the order
/// [`HessianOutput::terms`](crate::HessianOutput::terms) holds them: E_xy
/// at the Lagrangian, its z part folded in (the explicit pass takes root I's densities and z's in
/// one call, so the z part has no piece of its own), then the response's
/// four ([`super::sa_response`]'s): `hessian.json`'s `terms` keys.
pub(super) const SA_TERMS: [&str; 5] = [
    "exy",
    "lxlambda_lambda",
    "root_hessian",
    "third",
    "rotation",
];

/// A dynamically weighted root's seven parts by name, in the order
/// [`HessianOutput::terms`](crate::HessianOutput::terms) holds them:
/// [`SA_TERMS`], each at the mix v, then the W′ and W″ corrections, `dynamic_first` and
/// `dynamic_second`: `hessian.json`'s `terms` keys.
pub(super) const DW_TERMS: [&str; 7] = [
    SA_TERMS[0],
    SA_TERMS[1],
    SA_TERMS[2],
    SA_TERMS[3],
    SA_TERMS[4],
    DYNAMIC_TERMS[0],
    DYNAMIC_TERMS[1],
];

/// Holds the CASSCF's part of [`HessianOutput`], `Hessian<Casscf>`'s.
///
/// It is the root and the weights, with dynamic weights β and the mix v, of a
/// state average z's record, the root's energy, the CASSCF's ‖g‖ and the CP
/// columns' record, which `hessian.json` records beside the total in place of
/// the CPHF's. The total, its parts under `[hessian] terms`
/// ([`HessianOutput::terms`](crate::HessianOutput::terms)), its checks, the
/// root's dipole derivative (`docs/casscf_hessian.md`, "The dipole
/// derivative": `∂μ_c/∂x = Z_A δ_kc − d²E/dx dF_c`, E_xF at
/// `DfHessian<Casscf>`'s D^AO and its field connection plus
/// `casscf_hessian_response`'s field block), the frequencies and the
/// intensities are the output's own.
///
/// [`HessianOutput`]: crate::HessianOutput
pub struct CasscfHessianRecord {
    pub(super) root: usize,
    pub(super) weights: HeapBuf<f64>,
    /// `[casscf] dynamic_weights_beta` past one root; none otherwise.
    pub(super) beta: Option<f64>,
    /// With dynamic weights the mix v = e_I + u, a weight a root; empty
    /// otherwise.
    pub(super) mix: HeapBuf<f64>,
    /// `casscf_response`'s largest true residual and its products, all of
    /// them; none for one root.
    pub(super) z: Option<(f64, usize)>,
    pub(super) energy: f64,
    pub(super) gradient_norm: f64,
    /// The CP columns' products, all of them, largest unreduced residual
    /// and the probe's ρ.
    pub(super) cp: (usize, f64, f64),
    /// Beside `[nevpt2]`, the NEVPT2 Hessian's record, which `hessian.json`
    /// holds in place of the CASSCF's fields.
    pub(crate) nevpt2: Option<Nevpt2HessianRecord>,
}

impl CasscfHessianRecord {
    /// The record beside `[nevpt2]`: the root and `nevpt2`, the CASSCF's
    /// fields unset, none of them written.
    pub(crate) fn beside_nevpt2(
        shared: &Shared,
        budget: &Budget<'_>,
        nevpt2: Nevpt2HessianRecord,
    ) -> Self {
        Self {
            root: crate::steps::casscf::gradient::root(&shared.config),
            weights: budget.heap(0),
            beta: None,
            mix: budget.heap(0),
            z: None,
            energy: f64::NAN,
            gradient_norm: f64::NAN,
            cp: (0, f64::NAN, f64::NAN),
            nevpt2: Some(nevpt2),
        }
    }

    /// Beside `[nevpt2]`, the NEVPT2 Hessian's record; none beside
    /// `[casscf]` alone.
    #[must_use]
    pub fn nevpt2(&self) -> Option<&Nevpt2HessianRecord> {
        self.nevpt2.as_ref()
    }

    /// The root, 0-based, and `[casscf]`'s weights.
    #[must_use]
    pub fn root(&self) -> (usize, &[f64]) {
        (self.root, &self.weights)
    }

    /// With dynamic weights `[casscf] dynamic_weights_beta` and the mix
    /// v = e_I + u (`docs/casscf_hessian.md`, "Dynamic weights"), a weight
    /// a root; none at fixed weights or one root.
    #[must_use]
    pub fn dynamic(&self) -> Option<(f64, &[f64])> {
        self.beta.map(|beta| (beta, &self.mix[..]))
    }

    /// Of a state average's root, `casscf_response`'s largest true
    /// residual `‖H̃ z_o + g_I‖` and its products of H̃, all of them; none
    /// for one root.
    #[must_use]
    pub fn z(&self) -> Option<(f64, usize)> {
        self.z
    }

    /// The root's energy, hartree, and the CASSCF's ‖g‖, to which the
    /// Hessian is first order.
    #[must_use]
    pub fn energy(&self) -> (f64, f64) {
        (self.energy, self.gradient_norm)
    }
}
