//! The term `ring` in the PNO spaces (#5740) against the oracle's
//! `dense::ring_term`: seeded random singles and doubles, the blocks cut
//! from the oracle's dressed integrals, every pair in a basis of its own.

mod common;

use common::check_term;
use fb_dlpno_ccsd::dense;
use fb_dlpno_ccsd::linalg::add;
use fb_dlpno_ccsd::r2_ring::{exchange_part, parts, ring_term};
use rayon::prelude::*;

#[test]
fn the_term_is_the_oracles() {
    check_term("ring", |s| {
        let (own, parts): (Vec<_>, Vec<_>) = s
            .each(|p, blocks, _, _| (exchange_part(&s.bases, p, blocks, &s.t2), parts(blocks)))
            .into_iter()
            .unzip();
        let got: Vec<_> = own
            .into_par_iter()
            .enumerate()
            .map(|(p, mut term)| {
                add(&mut term, 1.0, &ring_term(&s.bases, p, &parts, &s.t2));
                term
            })
            .collect();
        s.doubles_error(&got, &dense::ring_term(&s.dressed, &s.t))
    });
}
