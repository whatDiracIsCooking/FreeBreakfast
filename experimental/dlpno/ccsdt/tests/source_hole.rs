//! `source_hole` against the dense oracle's term, each triple in a
//! complete random basis of its own.

use fb_dlpno_ccsdt::dense;
use fb_dlpno_ccsdt::source_hole::source_hole_term;

mod common;
use common::check_term;

#[test]
fn matches_the_oracle() {
    check_term("source_hole", |s| {
        let overlaps = s.overlaps();
        let got = s.each(|t, blocks, fock| {
            let doubles = overlaps.doubles_in(t, &overlaps.target(t), &s.t2);
            dense::remove_symmetric(&source_hole_term(blocks, fock, &doubles), blocks.n)
        });
        s.triples_error(&got, &dense::source_hole_term(&s.dressed, &s.t))
    });
}
