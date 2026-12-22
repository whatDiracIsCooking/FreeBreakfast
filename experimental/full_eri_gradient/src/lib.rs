//! The full-ERI RHF gradient's two-electron term, a tile at a time on one
//! GPU (milestone 69). On the host, the pair tables as
//! `fb_integrals_sys::pass_tasks` takes them ([`records`]), the row blocks
//! and each layout's tiles ([`cuts`]), and a tile's tasks per pass, with
//! where each task's elements go ([`tasks`]); and the device half, the
//! screen ([`screen`]), the tile loop and its lines
//! ([`gradient::two_electron`]) and the fold on the host ([`fold`]). The
//! conventions are `reference/README.md`'s.

pub mod cuts;
pub mod fold;
pub mod gradient;
pub mod launch;
pub mod records;
pub mod screen;
pub mod tasks;

pub use gradient::{TwoElectron, two_electron};
