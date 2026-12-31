//! Computes the SC-NEVPT2 correlation energy as a function E(h, B, c) of
//! the MO-basis integrals and the CI vector (`docs/nevpt2_gradient.md`,
//! "The functional E(h, B, c)").
//!
//! It is the port of `cpp-final:src/nevpt2/gradient/builders.cppm`'s
//! forward half and its README's "The functional" and "The frozen core".
//! [`builders`] builds every array the class walks read from `(h, B, c)`,
//! and [`sc_energy`] runs them through
//! [`class_energies`](super::sc::class_energies); [`sc_adjoint`]
//! runs them backwards from a class walk's bars onto h̄, Λ, y and ε, and
//! [`orbital_source`] carries h̄ and Λ onto the orbitals, X and A.
//!
//! Each section is the header of the module that holds its code, and
//! every item is named from here:
//!
//! | module | its sections | holds |
//! |---|---|---|
//! | `tile` | | the tile cap and the tiles under it |
//! | `functional` | "The functional", "The frozen core" | [`Functional`] and its lengths |
//! | `table` | "The builders" | the arrays' fields and the builds' table |
//! | `layout` | | the arrays' extents and runs, [`Built`], the host end's copies |
//! | `b_read` | | B's readers: [`BMo`], [`BPieces`], [`BRead`] |
//! | `lambda` | | Λ's targets and readers, [`LambdaMo`], and Λ by its rows |
//! | `runs` | "Streamed" | the streamed terms over B_cv and B_cc, a run of core rows at a time |
//! | `stage` | | the streamed walk's slots and ends, [`WalkStage`] |
//! | `forward` | | [`builders`], [`builders_streamed`], [`sc_energy`] |
//! | `reverse` | "The reverse pass" | [`sc_adjoint`] and its forms by Λ's and B's place |
//! | `backward` | | the builders backwards after the walk |
//! | `orbital` | "The orbital source term" | [`orbital_source`] |

mod b_read;
mod backward;
mod forward;
mod functional;
mod lambda;
mod layout;
mod orbital;
mod reverse;
mod runs;
mod stage;
mod table;
mod tile;

pub use b_read::{BMo, BPieces, BRead};
pub(super) use backward::builders_backward;
pub(super) use forward::build;
pub use forward::{builders, builders_streamed, sc_energy};
pub use functional::Functional;
pub(super) use lambda::{LambdaAt, WalkOnto, frame_bars, other_target};
pub use lambda::{LambdaMo, LambdaRead};
pub use layout::Built;
pub(super) use layout::{Dims, Holds, Shape, cut, put, read, split};
pub use orbital::orbital_source;
pub(crate) use reverse::symmetrize;
pub(super) use reverse::{lent, read_write, reverse, source, whole};
pub use reverse::{sc_adjoint, sc_adjoint_rows, sc_adjoint_streamed};
pub(super) use runs::{runs_forward, terms};
pub use stage::WalkStage;
pub(super) use stage::{StreamedSeed, over_stage};
pub(super) use table::{BUILDS, Build, Field, From, Space, Term};
pub use tile::TILE_BYTES;
pub(crate) use tile::rows;
pub(super) use tile::{capped, tile_of};
