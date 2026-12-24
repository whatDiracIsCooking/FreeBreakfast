//! `nevpt2_cubic_response`'s `Output` and its accessors, in a module of
//! its own beside the step, which would pass its length's cap with them.

use fb_core_gpu::budget::HeapBuf;
use fb_mcscf::nevpt2::cubic::response::Host;
use fb_mcscf::nevpt2::pc_adjoint::HeldPool;
use serde::{Deserialize, Serialize};

/// b^A, z^c,A and (Z, z)^A over the k coordinates of
/// `nevpt2_hessian_response`, a coordinate's column after another, and the
/// eight parts past k = 3.
pub struct Nevpt2CubicResponseOutput {
    pub(super) b: HeapBuf<f64>,
    pub(super) zc: HeapBuf<f64>,
    pub(super) z: HeapBuf<f64>,
    /// The eight parts past k = 3, `(3 n_atom)³` each, in `PARTS`' order.
    pub(super) parts: [HeapBuf<f64>; 8],
    pub(super) report: Report,
    /// The products', the solve's and the parts' host work, and the
    /// parts' host arrays.
    pub(super) work: HeapBuf<f64>,
    pub(super) host: Host,
    /// Under PC, the heap slabs the products' base walks report on; none
    /// under SC.
    pub(super) pool: HeldPool,
}

/// The parts' names, in `cubic.json`'s `terms` order.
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
}

impl Nevpt2CubicResponseOutput {
    /// b^A, `count + n_det + n_mo²` a coordinate: the (κ_nr, c) rows,
    /// `Pairs`' packed order then the root's full layout, and the κ_oo
    /// rows, `n_mo²` column-major (`Source`'s).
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
    /// order, then z over the root's full layout.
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

    /// The eight parts past k = 3 by name, in `cubic.json`'s `terms`
    /// order, each `(3 n_atom)³` at `(x n + y) n + z` over the Cartesians
    /// projected onto the coordinates' span.
    #[must_use]
    pub fn parts(&self) -> [(&'static str, &[f64]); 8] {
        std::array::from_fn(|i| (PARTS[i], &self.parts[i][..]))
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
}
