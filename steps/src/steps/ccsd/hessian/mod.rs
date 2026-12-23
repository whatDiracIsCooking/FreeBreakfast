//! The DF-CCSD Hessian's steps (`docs/ccsd_hessian.md`, "Steps"), one a
//! file: CCSD's hook of `df_hessian`, `DfHessian<Ccsd>` (`df.rs`), the
//! explicit pass at the gradient's store; `ccsd_hessian_amplitudes`
//! ([`amplitudes`]); `ccsd_hessian_response` ([`response`]); and CCSD's
//! hook of the sum, `Hessian<Ccsd>` (`sum.rs`). `one_electron_hessian`
//! over CCSD is the blanket impl at `Densities<Ccsd>`' D_rel and W.

pub(crate) mod amplitudes;
mod df;
pub(crate) mod response;
mod sum;
