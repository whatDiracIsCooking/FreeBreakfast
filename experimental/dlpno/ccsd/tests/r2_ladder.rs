//! The term `ladder` in the PNO spaces (#5739) against the oracle's
//! `dense::ladder_term`: seeded random singles and doubles, the blocks cut
//! from the oracle's dressed integrals, every pair in a basis of its own.

mod common;

use common::check_term;
use fb_dlpno_ccsd::dense;
use fb_dlpno_ccsd::r2_ladder::ladder_term;

#[test]
fn the_term_is_the_oracles() {
    check_term("ladder", |s| {
        let got = s.each(|_, blocks, _, t| ladder_term(blocks, t));
        s.doubles_error(&got, &dense::ladder_term(&s.dressed, &s.t))
    });
}
