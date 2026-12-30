//! Computes the second line tangent of the gradient's adjoint, forward
//! over forward over the reverse pass (`docs/nevpt2_cubic.md`, "The second
//! line tangent").
//!
//! It is, along a line I + s d of the functional's inputs, the second
//! derivative at s = 0 of E_corr + Φ's adjoint at fixed multipliers z^c
//! and of the orbital source term, one order past
//! [`super::hessian_product`], for the cubic's N‴ by polarization.
//! [`sc_cubic_product`] is SC's, over [`sc_cubic_product_scratch`]'s
//! scratch, and [`pc_cubic_product`] PC's, over
//! [`pc_cubic_product_scratch`]'s and [`pc_cubic_product_pool`]'s;
//! [`qd_sc_cubic_product`] and [`qd_pc_cubic_product`] a QD state's.
//!
//! The line, its stencil and the orbital source term's second derivative
//! are `line`'s ("The line on the bars", "X and A"), which holds the single
//! state's body; the sphere's terms and what a call reports of its empty
//! perturbers are `sc`'s ("On the sphere", "Empty perturbers"), and PC's
//! walks `pc`'s ("PC"). A QD state's body is `qd_line`'s, its line, its
//! weight slot and p̈ `qd_sc`'s ("A QD state"), and PC-QD's walks and the
//! lifts a refusal reads `qd_pc`'s ("PC-QD").

mod line;
mod pc;
mod qd_line;
mod qd_pc;
mod qd_sc;
mod sc;

pub use pc::{PcCubicProduct, pc_cubic_product, pc_cubic_product_pool, pc_cubic_product_scratch};
pub use qd_pc::{
    QdPcCubicProduct, qd_pc_cubic_product, qd_pc_cubic_product_pool, qd_pc_cubic_product_scratch,
};
pub use qd_sc::{QdScCubicProduct, qd_sc_cubic_product, qd_sc_cubic_product_scratch};
pub use sc::{ScCubicProduct, sc_cubic_product, sc_cubic_product_scratch};
