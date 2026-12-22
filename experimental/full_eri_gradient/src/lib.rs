//! The full-ERI RHF gradient's two-electron term, a tile at a time on one
//! GPU (milestone 69): the host half. The pair tables as
//! `fb_integrals_sys::pass_tasks` takes them ([`records`]), the row blocks
//! and each layout's tiles ([`cuts`]), and a tile's tasks per pass, with
//! where each task's elements go ([`tasks`]). The conventions are
//! `reference/README.md`'s.

pub mod cuts;
pub mod launch;
pub mod records;
pub mod tasks;
