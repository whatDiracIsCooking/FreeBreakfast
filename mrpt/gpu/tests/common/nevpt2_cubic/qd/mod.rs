//! The NEVPT2 cubic harness's quasi-degenerate points (`docs/nevpt2_cubic.md`,
//! "A QD state"): one file a set, shared by the regimes, a set's regime in
//! its name, `qd_<unequal|equal|dynamic|doublet>_<set>` (the parent's
//! [`super::Manifest`] and [`super::path`]). The mod lines are a registry.

pub(crate) mod b;
pub(crate) mod b_shares;
pub(crate) mod body;
pub(crate) mod body_casscf;
pub(crate) mod body_functional;
pub(crate) mod body_probe;
pub(crate) mod card;
pub(crate) mod couplings;
pub(crate) mod dynamic_side;
pub(crate) mod invariant_n;
pub(crate) mod lx;
pub(crate) mod multiplier;
pub(crate) mod point;
pub(crate) mod responses;
pub(crate) mod rows_bar;
pub(crate) mod scalars;
pub(crate) mod second;
pub(crate) mod share;
pub(crate) mod skeleton;
pub(crate) mod straight;
pub(crate) mod third;
pub(crate) mod total;
pub(crate) mod zc;
