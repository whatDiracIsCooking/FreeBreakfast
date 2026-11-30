//! A symmetric eigensolver over two GPUs with `dsyevd`'s output: eigenvalues
//! ascending and orthonormal eigenvectors, host to host. [`solver`] has the
//! algorithm, [`device`] the GPU calls it is made of (through WarpWraps' C
//! ABI, so the backend is whichever the linked libraries were built for),
//! [`check`] the residual and orthogonality of a result, and [`host`] the
//! test matrices.

pub mod check;
pub mod device;
pub mod host;
pub mod solver;
