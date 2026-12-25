# The crates: core

The rows of the core crates under `core/`, the recipes and the kernel libraries' checks. [`crates.md`](../crates.md) is the index: what the
workspace depends on, the other areas, and the crate graph.

## What is here

One row for each crate or module of one: what it is, and for a crate why
it is its own. The reference is each item's doc comment.

| Crate or module | What |
|---|---|
| `fb_core_gpu` | The core that links the wwr library, the step layer's three parts, over its own kernel library `libfb_core_kernels.so`; its own crate because it links |
| `fb_core_gpu::device` | The runtime over the C ABI: devices, streams, events, copies, device slices, a GPU's guarded BLAS and solver, its mode constants and `blas_extent`, and the collectives' sum |
| `fb_core_gpu::budget` | The memory budget: the ledger, the caps, the buffers, step scratch and finish |
| `fb_core_gpu::launch` | The runtime's own kernel launches: a packed lower triangle unpacked into its square |
| `fb_core_gpu::flow` | The steps, their slots and declared views, and the step DAG on rustflow inside the step wrapper |
| `fb_core_gpu::testing` | A test build's real ledger and its device round trips, whole or at an offset (feature `test-support`) |
| `fb_core` | The core that links nothing; its own crate because every member but the two test crates reaches its logger and error value, where each link-free neighbour has its own domain's few readers |
| `fb_core::log` | The logger behind the `log` facade, the panic hook, and the value checks a contract is written with |
| `fb_core::error_handling` | The error value, the `Result` aliases over it and the abort tier |
| `fb_core::types` | The point in space the host modules share |
| `fb_core::primitives` | The exact-in-double combinatorics and the packed lower triangle's index |
| `fb_core::constants` | The physical constants and isotope masses the host modules convert with |
| `fb_core::dense` | The small dense linear algebra on the host, column-major: the cyclic Jacobi eigensolver and its eigenvalues' order, a product and a pivoted solve |
| `fb_core::stencil` | The central-difference stencils' weights as exact rationals, and their host accumulate |
| `fb_core::pack` | Step scratch packed by the DAG and the locks |
| `fb_core::testing` | What the crates' tests share, behind the `test-support` feature: the seeded streams and fills, the comparers and the gates' fast switch |
| `fb_core::testing::fd` | The finite-difference references' Richardson ladder: its value, its bar and its ratio check |
| `fb_recipes` | The kernels and algorithms more than one method calls, as functions over a GPU's guard, the two-gemm `congruence` and `symmetrize` and `transpose` over `geam` among them, over its own kernel library `libfb_recipes_kernels.so`; its own crate because it links that library |
| `fb_recipes::symmetric` | The symmetric matrix functions over the guard's eigensolver: the inverse square root with its floor or drop of the small eigenvalues, Löwdin's orthonormalization and the generalized eigenproblem |
| `fb_kernel_abi` | The launch statuses and the load check every kernel library shares above its binding crate; its own crate because only the crates over a kernel library read it, not `fb-core`'s many readers |
| `fb_device_check` | The tier-3 checks on the kernel libraries' launch wrappers, header sources and committed bindings; its own crate because it is selected by `devtools/rust-bindings.py`'s paths and links nothing |

What `core/` holds is not copied outside it: a `const` of a BLAS
enum is `fb_core_gpu::device`'s, an `x * (x + 1) / 2` is `triangle_len`
or `lower_index`, a test's splitmix64 or congruential stream is
`Seeded`'s and its `max_abs_diff` `fb_core::testing`'s, and a
central-difference weight is `fb_core::stencil`'s. A copy that differs on
purpose says so above it, in one line, `// Not <item>: <why>` or
`// Stays: <why>`, naming the item.
