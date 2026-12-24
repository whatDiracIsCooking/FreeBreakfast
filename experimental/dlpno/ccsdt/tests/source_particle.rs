//! `source_particle` against the dense oracle's term, each triple in a
//! complete random basis of its own.

use fb_dlpno_ccsdt::dense;
use fb_dlpno_ccsdt::source_particle::source_particle_term;

mod common;
use common::check_term;

#[test]
fn matches_the_oracle() {
    check_term("source_particle", |s| {
        let overlaps = s.overlaps();
        let got = s.each(|t, blocks, _| {
            let doubles = overlaps.doubles_in(t, &overlaps.target(t), &s.t2);
            dense::remove_symmetric(&source_particle_term(blocks, &doubles), blocks.n)
        });
        s.triples_error(&got, &dense::source_particle_term(&s.dressed, &s.t))
    });
}
