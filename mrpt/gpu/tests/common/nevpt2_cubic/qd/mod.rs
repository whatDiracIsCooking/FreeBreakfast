//! The NEVPT2 cubic harness's quasi-degenerate points (`docs/nevpt2_cubic.md`,
//! "A QD state"): one file a set, shared by the regimes, a set's regime in
//! its name, `qd_<unequal|equal|dynamic|doublet>_<set>` (the parent's
//! [`super::Manifest`] and [`super::path`]). The mod lines are a registry.

pub mod b;
pub mod b_shares;
pub mod body;
pub mod body_casscf;
pub mod body_functional;
pub mod body_probe;
pub mod card;
pub mod couplings;
pub mod dynamic_side;
pub mod lx;
pub mod multiplier;
pub mod point;
pub mod responses;
pub mod rows_bar;
pub mod scalars;
pub mod share;
pub mod skeleton;
pub mod straight;
pub mod third;
pub mod total;
pub mod zc;
