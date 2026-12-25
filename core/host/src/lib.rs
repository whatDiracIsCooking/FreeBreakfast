//! `core/host`: the core that links nothing, so every link-free crate above
//! it stays link-free, and depends on no handle crate, so a crate that only
//! logs reaches no handle type (`docs/testing.md`, "Selection: the workspace
//! graph is the selection graph"). The core that links the wwr library is
//! `fb-core-gpu`, at `core/gpu`.
//!
//! - [`log`]: the logger behind the `log` facade, its [`critical!`] line, the
//!   panic hook, and the value checks a contract is written with,
//!   [`le!`], [`lt!`], [`eq!`] and [`fits_i32!`] ([`log::check`]). The
//!   macros are exported here, at the crate root, and imported from here:
//!   `use fb_core::{critical, le};`.
//! - [`error_handling`]: [`Error`](error_handling::Error), its
//!   [`ErrorKind`](error_handling::ErrorKind), the `Result` aliases, and the
//!   abort tier.
//! - [`types`]: [`Double3`](types::Double3), the backend's `double3`.
//! - [`constants`]: the physical constants the readers convert with.
//! - [`primitives`]: the combinatorics a Gaussian basis is normalized with,
//!   and the packed lower triangle.
//! - [`dense`]: the small dense linear algebra on the host: the cyclic
//!   Jacobi eigensolver, a product and a pivoted solve.
//! - [`stencil`]: the central-difference stencils, exact rationals, and
//!   their host accumulate.
//! - [`pack`]: step scratch packed into one slab by the step DAG's
//!   transitive closure.
//! - `testing`, in a test build alone (`cfg(test)`, or the crate's
//!   `test-support` feature): the tests' seeded streams and fills, their
//!   comparers, the finite-difference ladder, and the gates' fast switch,
//!   `fast_tests`.
//!
//! `log` is the crate's one module allowed `unsafe`, for its two `libc`
//! calls; every other module forbids it (`docs/programming_model.md`,
//! "Capabilities are enforced by lints").

pub mod constants;
pub mod dense;
pub mod error_handling;
pub mod log;
pub mod pack;
pub mod primitives;
pub mod stencil;
#[cfg(any(test, feature = "test-support"))]
pub mod testing;
pub mod types;
