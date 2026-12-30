//! Tensors in device memory and the pairwise contraction a tensor
//! method's equations are written in, spelled as numpy's einsum spells it.
//!
//! The coupled-cluster methods' (`fb-cc`) and NEVPT2's (`fb_mcscf`), one
//! layer for both, hoisted from `fb-cc`.
//!
//! - **The block** ([`Block`]): where a tensor of rank at most
//!   [`FB_RECIPES_PERMUTE_MAX_RANK`] lies in a slice, dense row-major, a
//!   block of a larger tensor, or either with its axes in another order.
//! - **The permute-add** ([`permute`]): `out = alpha · input + beta · out`
//!   element by element over two blocks of one shape. It is how an operand
//!   is laid out for a gemm, how a product is added into a target in
//!   another index order, and how a tensor is assembled from its blocks,
//!   at `beta = 1` added into a block of a larger one in place.
//! - **The contraction** ([`contract`]): `out = alpha · Σ a·b + beta · out`
//!   for a pairwise contraction, `"kcld,ilcd->ki"`, an outer product
//!   (`"ia,jb->ijab"`, no index summed) among them: each operand laid out
//!   `[M, K]` and `[K, N]` by the permute unless it already lies so, one
//!   gemm, and the product added into the target in the target's order, by
//!   the gemm itself when that order is the product's. Its scratch is the
//!   caller's, sized by [`contract_bytes`] at budgeting, and by
//!   [`most_bytes`] for a list of contractions run in turn in one scratch.
//!
//! Every call runs on the caller's guard and its stream, over
//! `fb_core_gpu::budget`'s buffers or slices cut from them, and only
//! enqueues; the permute's launch is the crate's `launch` module's
//! (`docs/programming_model.md`, "Capabilities are enforced by lints").
//!
//! | The CCSD prototype (`experimental/ccsd`) | Here |
//! |---|---|
//! | `ccsd.cu`'s permute functor | [`fb_recipes_permute`](crate::fb_recipes_permute), one thread an element, between strided blocks; the safe call is [`permute`] |
//! | `Gpu::add_permuted` (`src/gpu.rs`) | [`permute`] over two [`Block`]s |
//! | `Gpu::einsum` (`src/gpu.rs`), its own stream, handle and allocations | [`contract`] on the caller's guard and scratch, [`contract_bytes`] its scratch |

#![forbid(unsafe_code)]

mod block;
mod contraction;

pub use block::Block;
pub use contraction::{contract, contract_bytes, most_bytes};

pub use crate::bindings::FB_RECIPES_PERMUTE_MAX_RANK;
pub use crate::launch::einsum::permute;
