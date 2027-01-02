//! Computes the tangent of the functional E(h, B, c)'s adjoint at a point
//! along directions of its integrals, forward over the reverse pass
//! (`docs/nevpt2_hessian.md`, "The Hessian-vector product").
//!
//! It is the core of the port of
//! `cpp-final:src/nevpt2/gradient/hessian_product.cpp`'s `hessian_product`
//! and `bars_tangent` (its README, "The SC Hessian-vector product in (h,
//! B, c)"). [`adjoint_tangent`] takes the class walk backwards and its
//! second order as two closures, so SC's walk and PC's feed the one body:
//! [`sc_hessian_product`] and [`pc_hessian_product`] (its README's "The PC
//! Hessian-vector product in (h, B, c)").
//!
//! # The modules
//!
//! Each holds one piece of the product, and its header the sections an
//! item's comment cites as the module's:
//!
//! - `body`: [`adjoint_tangent`] and its scratch. "Forward over reverse",
//!   "The CI slot", "What it holds".
//! - `back`: the stages of a sweep's reverse pass the bodies share.
//! - `qd_body`: [`qd_adjoint_tangent`] and its scratch. "The QD body".
//! - `qd_sweep`: one direction's QD sweep, and the structs the QD sweeps
//!   share.
//! - `qd_uniform_body`: [`qd_uniform_adjoint_tangent`] and its scratch.
//!   "The QD body", the uniform pairs.
//! - `uniform_fold`: [`uniform_pair_fold_tangent`].
//! - `phi`: [`phi_tangent`] and [`qd_phi_tangent`]. "Φ's share".
//! - `source`: [`source_tangent`]. "X and A".
//! - `sc`: [`sc_hessian_product`], its scratch and [`product_len`]. "The
//!   product on the sphere", "Partners", "Batched from the budget", "The
//!   even carve".
//! - `qd_sc`: [`qd_sc_hessian_product`] and its scratch. "The QD product".
//! - `qd_chunk`: a QD product's chunk of directions and the root set's
//!   terms, which the three QD products share.
//! - `pc`: [`pc_hessian_product`], its scratch and the products' pools. "PC".
//! - `qd_pc`: [`qd_pc_hessian_product`] and its scratch. "PC-QD".
//! - `qd_pc_uniform`: [`qd_pc_uniform_hessian_product`], its scratch and
//!   its pool. "Uniform PC-QD".

mod back;
mod body;
mod pc;
mod phi;
mod qd_body;
mod qd_chunk;
mod qd_pc;
mod qd_pc_uniform;
mod qd_sc;
mod qd_sweep;
mod qd_uniform_body;
mod sc;
mod source;
mod uniform_fold;

pub use body::adjoint_tangent;
pub use pc::{
    PcHessianProduct, pc_hessian_product, pc_hessian_product_pool, pc_hessian_product_scratch,
    qd_sc_hessian_product_pool,
};
pub(super) use pc::{class_lifts, pc_walks, store_len};
pub use phi::{phi_tangent, phi_tangent_scratch, qd_phi_tangent, qd_phi_tangent_scratch};
pub use qd_body::{qd_adjoint_tangent, qd_adjoint_tangent_scratch};
pub(super) use qd_chunk::qd_orthonormal;
pub(super) use qd_pc::pc_qd_walk_back;
pub use qd_pc::{
    QdPcHessianProduct, QdPcLifted, block_refusal, qd_pc_hessian_product,
    qd_pc_hessian_product_scratch,
};
pub use qd_pc_uniform::{
    QdPcUniformHessianProduct, qd_pc_uniform_hessian_product, qd_pc_uniform_hessian_product_pool,
    qd_pc_uniform_hessian_product_scratch,
};
pub use qd_sc::{QdScHessianProduct, qd_sc_hessian_product, qd_sc_hessian_product_scratch};
pub use qd_uniform_body::{qd_uniform_adjoint_tangent, qd_uniform_adjoint_tangent_scratch};
pub use sc::{ScHessianProduct, product_len, sc_hessian_product, sc_hessian_product_scratch};
pub use source::source_tangent;
pub use uniform_fold::uniform_pair_fold_tangent;
