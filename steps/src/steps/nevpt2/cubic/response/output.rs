//! `nevpt2_cubic_response`'s `Output` and its accessors, in a module of
//! its own beside the step, which would pass its length's cap with them.

use fb_core::primitives::max_abs;
use fb_core_gpu::budget::HeapBuf;
use fb_mrpt::nevpt2::cubic::{qd_response, response};
use fb_mrpt::nevpt2::pc_adjoint::HeldPool;
use serde::{Deserialize, Serialize};

use crate::files::HostArray;

/// b^A, z^c,A and (Z, z)^A over the k coordinates of
/// `nevpt2_hessian_response`, a coordinate's column after another, and the
/// parts past k = 3: one root's eight, or a QD state's twelve.
pub struct Nevpt2CubicResponseOutput {
    pub(super) b: HeapBuf<f64>,
    pub(super) zc: HeapBuf<f64>,
    pub(super) z: HeapBuf<f64>,
    /// The parts past k = 3, `(3 n_atom)³` each, in `names`' order,
    /// [`PARTS`], [`QD_PARTS`] or [`QD_DYNAMIC_PARTS`]; those past them empty.
    pub(super) parts: [HeapBuf<f64>; 12],
    pub(super) names: &'static [&'static str],
    pub(super) report: Report,
    /// The products', the solve's and the parts' host work, and the
    /// parts' host arrays.
    pub(super) work: HeapBuf<f64>,
    pub(super) host: Host,
    /// Under PC, the heap slabs the products' base walks report on; none
    /// under SC.
    pub(super) pool: HeldPool,
}

/// The parts' host arrays, the body's.
pub(super) enum Host {
    One(response::Host),
    Qd(qd_response::Host),
}

/// One root's parts' names, in `cubic.json`'s `terms` order.
pub(super) const PARTS: [&str; 8] = [
    "cas",
    "z_terms",
    "skeleton_second",
    "rotation",
    "product",
    "koo_rows",
    "multiplier_z",
    "multiplier_zc",
];

/// A QD state's, in [`qd_body`](fb_mrpt::nevpt2::cubic::qd_body::qd_body())'s
/// order: E_ρ's k = 2, 1 and 0 in E_cas's place, ζ's Hessian shares at ζ^C
/// and its third share.
pub(super) const QD_PARTS: [&str; 12] = [
    "e_rho_2",
    "e_rho_1",
    "e_rho_0",
    "z_terms",
    "koo_rows",
    "multiplier_z",
    "zeta_hessian",
    "zeta_third",
    "skeleton_second",
    "rotation",
    "product",
    "multiplier_zc",
];

/// [`PARTS`]' files.
const FILES: [&str; 8] = [
    "nevpt2_cubic_response_cas.npy",
    "nevpt2_cubic_response_z_terms.npy",
    "nevpt2_cubic_response_skeleton_second.npy",
    "nevpt2_cubic_response_rotation.npy",
    "nevpt2_cubic_response_product.npy",
    "nevpt2_cubic_response_koo_rows.npy",
    "nevpt2_cubic_response_multiplier_z.npy",
    "nevpt2_cubic_response_multiplier_zc.npy",
];

/// A QD state's at dynamic weights, in
/// [`qd_dynamic::body`](fb_mrpt::nevpt2::cubic::qd_dynamic::body())'s
/// order: E_ρ's at the mix, and in ζ's two places the products of ẇ with
/// D g_r and eq. dw3's rank-`nroots` ones.
pub(super) const QD_DYNAMIC_PARTS: [&str; 12] = [
    "e_rho_2",
    "e_rho_1",
    "e_rho_0",
    "z_terms",
    "koo_rows",
    "multiplier_z",
    "dynamic_cross",
    "dynamic_third",
    "skeleton_second",
    "rotation",
    "product",
    "multiplier_zc",
];

/// [`QD_PARTS`]' files.
const QD_FILES: [&str; 12] = [
    "nevpt2_cubic_response_e_rho_2.npy",
    "nevpt2_cubic_response_e_rho_1.npy",
    "nevpt2_cubic_response_e_rho_0.npy",
    "nevpt2_cubic_response_z_terms.npy",
    "nevpt2_cubic_response_koo_rows.npy",
    "nevpt2_cubic_response_multiplier_z.npy",
    "nevpt2_cubic_response_zeta_hessian.npy",
    "nevpt2_cubic_response_zeta_third.npy",
    "nevpt2_cubic_response_skeleton_second.npy",
    "nevpt2_cubic_response_rotation.npy",
    "nevpt2_cubic_response_product.npy",
    "nevpt2_cubic_response_multiplier_zc.npy",
];

/// [`QD_DYNAMIC_PARTS`]' files.
const QD_DYNAMIC_FILES: [&str; 12] = [
    "nevpt2_cubic_response_e_rho_2.npy",
    "nevpt2_cubic_response_e_rho_1.npy",
    "nevpt2_cubic_response_e_rho_0.npy",
    "nevpt2_cubic_response_z_terms.npy",
    "nevpt2_cubic_response_koo_rows.npy",
    "nevpt2_cubic_response_multiplier_z.npy",
    "nevpt2_cubic_response_dynamic_cross.npy",
    "nevpt2_cubic_response_dynamic_third.npy",
    "nevpt2_cubic_response_skeleton_second.npy",
    "nevpt2_cubic_response_rotation.npy",
    "nevpt2_cubic_response_product.npy",
    "nevpt2_cubic_response_multiplier_zc.npy",
];

/// Part `I`, for its file.
fn part<const I: usize>(out: &Nevpt2CubicResponseOutput) -> &[f64] {
    &out.parts[I]
}

/// Part `I`, for its file's load.
fn part_mut<const I: usize>(out: &mut Nevpt2CubicResponseOutput) -> &mut [f64] {
    &mut out.parts[I]
}

/// The parts' files by name and place, one root's or a QD state's
/// (`quasi`) at fixed weights or `dynamic` ones.
pub(super) fn part_files(
    (quasi, dynamic): (bool, bool),
) -> impl Iterator<Item = (&'static str, HostArray<Nevpt2CubicResponseOutput>)> {
    let arrays: [HostArray<Nevpt2CubicResponseOutput>; 12] = [
        (part::<0>, part_mut::<0>),
        (part::<1>, part_mut::<1>),
        (part::<2>, part_mut::<2>),
        (part::<3>, part_mut::<3>),
        (part::<4>, part_mut::<4>),
        (part::<5>, part_mut::<5>),
        (part::<6>, part_mut::<6>),
        (part::<7>, part_mut::<7>),
        (part::<8>, part_mut::<8>),
        (part::<9>, part_mut::<9>),
        (part::<10>, part_mut::<10>),
        (part::<11>, part_mut::<11>),
    ];
    let names: &[_] = match (quasi, dynamic) {
        (false, _) => &FILES,
        (true, false) => &QD_FILES,
        (true, true) => &QD_DYNAMIC_FILES,
    };
    names.iter().copied().zip(arrays)
}

/// The solves' scalars, the record's.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(super) struct Report {
    /// The largest |z^c,A|.
    pub(super) max_zc: f64,
    /// Each column's unreduced residual and products of H̃.
    pub(super) residuals: Vec<f64>,
    pub(super) products: Vec<usize>,
    /// The cubic product's raw asymmetry, max |T_ABC − T_BAC| over max
    /// |T|.
    pub(super) asymmetry: f64,
    /// ‖(Z, z)‖, `nevpt2_response`'s multipliers' norm.
    #[serde(default)]
    pub(super) z_norm: f64,
    /// The largest |Θ^A| at a QD state with a rotating pair of roots, and
    /// the largest |ζ^A| at one with an equal pair; none otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) max_theta: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) max_zeta: Option<f64>,
    /// μ^A, a root a coordinate, at a QD state at dynamic weights; none
    /// otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) mu: Option<Vec<f64>>,
    /// [`Nevpt2CubicResponseOutput::weights_residual`]; none where it is 0
    /// by its definition.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) weights_residual: Option<f64>,
}

impl Nevpt2CubicResponseOutput {
    /// b^A, `count + n_det + n_mo²` a coordinate: the (κ_nr, c) rows,
    /// `Pairs`' packed order then the root's full layout, and the κ_oo
    /// rows, `n_mo²` column-major (`Source`'s); at a QD state every
    /// root's c and the pairs r < s, s inner, before the κ_oo rows.
    #[must_use]
    pub fn b(&self) -> &[f64] {
        &self.b
    }

    /// z^c,A, `n_mo²` column-major a coordinate.
    #[must_use]
    pub fn zc(&self) -> &[f64] {
        &self.zc
    }

    /// (Z, z)^A, `count + n_det` a coordinate: Z over `Pairs`' packed
    /// order, then z over the root's full layout; at a QD state every
    /// root's, then the pairs r < s, s inner: Θ^A at one of unequal
    /// weights, ζ^A at one of equal.
    #[must_use]
    pub fn z(&self) -> &[f64] {
        &self.z
    }

    /// Each column's unreduced residual and its products of H̃.
    #[must_use]
    pub fn residuals(&self) -> (&[f64], &[usize]) {
        (&self.report.residuals, &self.report.products)
    }

    /// The largest |z^c,A|.
    #[must_use]
    pub fn max_zc(&self) -> f64 {
        self.report.max_zc
    }

    /// The parts past k = 3 by name, in `cubic.json`'s `terms` order,
    /// each `(3 n_atom)³` at `(x n + y) n + z` over the Cartesians
    /// projected onto the coordinates' span: one root's eight, a QD
    /// state's twelve.
    pub fn parts(&self) -> impl Iterator<Item = (&'static str, &[f64])> {
        (self.names.iter().copied()).zip(self.parts.iter().map(|part| &part[..]))
    }

    /// The largest |Θ^A| at a QD state with a pair of roots of unequal
    /// weights, none otherwise.
    #[must_use]
    pub fn max_theta(&self) -> Option<f64> {
        self.report.max_theta
    }

    /// The largest |ζ^A| at a QD state with a pair of roots of equal
    /// weights, none otherwise.
    #[must_use]
    pub fn max_zeta(&self) -> Option<f64> {
        self.report.max_zeta
    }

    /// The largest |μ^A| at a QD state at dynamic weights, none otherwise.
    #[must_use]
    pub fn max_mu(&self) -> Option<f64> {
        self.report.mu.as_deref().map(max_abs)
    }

    /// The cubic product's raw asymmetry.
    #[must_use]
    pub fn asymmetry(&self) -> f64 {
        self.report.asymmetry
    }

    /// ‖(Z, z)‖, the gradient's multipliers' norm the parts took.
    #[must_use]
    pub fn z_norm(&self) -> f64 {
        self.report.z_norm
    }

    /// At a QD state at dynamic weights `‖Σ_r (w_r(E) − w_r) g_r‖`, what
    /// the weights the CASSCF held, `w_r`, leave of the orbital gradient at
    /// its energies' own, `w_r(E)` (`docs/nevpt2_cubic.md`, "The
    /// residuals"); 0 at fixed weights.
    #[must_use]
    pub fn weights_residual(&self) -> f64 {
        self.report.weights_residual.unwrap_or(0.0)
    }
}
