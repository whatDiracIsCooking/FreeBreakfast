//! The CASSCF cubic's step bodies (`docs/casscf_cubic.md`, "Steps"), each
//! the method crate's side of a step whose wrapper is `fb-steps`'
//! (`docs/step.md`, "The step's side and the method crate's"): the
//! `df_cubic` step's group k = 3, eq. exyz at a root's density less the
//! moved term ([`k3`](k3()), its layout [`K3Spans`], its inputs
//! [`K3Inputs`] and the ERI buffer its calls take, [`k3_least`]).

#![forbid(unsafe_code)]

mod k3;

pub use k3::{K3Inputs, K3Spans, k3, k3_least};
