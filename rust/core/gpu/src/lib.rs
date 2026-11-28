//! `core/gpu`: the core that links the wwr library, the v0.0.4 layer's
//! three parts, each a module, each on the one before it. `fb-core` is the
//! core that links nothing, and depends on no part of this crate
//! (`docs/testing.md`, "Selection: the workspace graph is the selection
//! graph").
//!
//! - [`device`]: the runtime over the C ABI: the current device, streams,
//!   events, copies, device slices, and a GPU's guarded BLAS and solver
//!   handles with the recipes over them.
//! - [`budget`]: the memory budget: the ledger, the caps, the buffers, step
//!   scratch and the final node.
//! - [`flow`]: the steps, their slots and declared Views, and the one step
//!   DAG built twice on rustflow, budget mode and execute mode, inside the
//!   step wrapper. This crate is the one member that names rustflow.
//!
//! `device` and `budget` are the crate's modules allowed `unsafe`, the FFI
//! and the raw allocations; `flow` forbids it (`docs/programming_model.md`,
//! "Capabilities are enforced by lints").

pub mod budget;
pub mod device;
pub mod flow;
