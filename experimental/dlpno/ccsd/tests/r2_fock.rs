//! The term `fock` in the PNO spaces (#5738) against the oracle's
//! `dense::fock_term`: seeded random singles and doubles, the blocks cut
//! from the oracle's dressed integrals, every pair in a basis of its own.

mod common;

use common::check_term;
use fb_dlpno_ccsd::dense;
use fb_dlpno_ccsd::r2_fock::{fock_term, hole_fock, parts};

#[test]
fn the_term_is_the_oracles() {
    check_term("fock", |s| {
        let parts = s.each(|_, blocks, fock, t| parts(blocks, fock, t));
        let g = hole_fock(&s.bases, &parts);
        let term = |p| fock_term(&s.bases, p, &parts, &g, &s.t2, 0.0);
        let got: Vec<_> = (0..s.bases.pairs.len()).map(term).collect();
        s.doubles_error(&got, &dense::fock_term(&s.dressed, &s.t))
    });
}
