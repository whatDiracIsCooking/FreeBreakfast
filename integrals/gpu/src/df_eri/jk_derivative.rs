//! The derivative J/K across a run of atoms: [`EriManager::jk_derivative`]
//! (and [`EriManager::jk_derivative_densities`], several densities over one
//! walk),
//! J^(x) and K^(x) at a fixed density given as factors over the fit, and its
//! plan's question, [`EriManager::jk_derivative_fits`]
//! (`docs/hessian.md`, "The passes", item 3).

mod blocks;
mod call;
mod contract;
mod first_order;
mod fit;
mod plan;
mod three_center_walk;
mod walk;

pub(super) use blocks::{
    CELL_FIELDS, Sizing, atom_blocks, block_sizes, bra_work, derivative_block, kept_on, kept_pairs,
};
pub(super) use fit::{sum_onto_gpu0, walk_b};

#[cfg(doc)]
use super::EriManager;
