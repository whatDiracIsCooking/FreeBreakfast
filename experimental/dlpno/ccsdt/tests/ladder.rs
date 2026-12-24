//! The term `pp` in the TNO spaces (#6249) against the oracle's
//! `dense::pp_term`: seeded random amplitudes, the blocks cut from the
//! oracle's dressed integrals, every space in a basis of its own. Any slab
//! width gives the whole integral's result to rounding.

mod common;

use common::ccsd::{Basis, random, relative, rng};
use common::{Setting, check_term};
use fb_dlpno_ccsdt::blocks::TripleBlocks;
use fb_dlpno_ccsdt::dense;
use fb_dlpno_ccsdt::ladder::{pp_term, pp_term_in_slabs};
use fb_dlpno_ccsdt::overlaps::Doubles;

#[test]
fn the_term_is_the_oracles() {
    check_term("pp", |s| {
        let x = s.overlaps();
        let got = s.each(|t, blocks, _| {
            let doubles = x.doubles_in(t, &x.target(t), &s.t2);
            dense::remove_symmetric(&pp_term(blocks, &doubles, &s.t3[t]), blocks.n)
        });
        s.triples_error(&got, &dense::pp_term(&s.dressed, &s.t, &s.t_dense))
    });
}

#[test]
fn a_slab_at_a_time_is_the_whole() {
    let s = Setting::new("h2o_dimer", Basis::Random(6249));
    let x = s.overlaps();
    let n = s.t.v;
    // One of each kind: iik, ikk and ijk.
    let kinds = [[0, 0, 5], [1, 6, 6], [0, 3, 7]];
    let kinds = kinds.map(|lmos| s.triples.find(lmos).unwrap().0);
    let mut worst: f64 = 0.0;
    for t in kinds {
        let (blocks, _) = s.blocks(t);
        let doubles = x.doubles_in(t, &x.target(t), &s.t2);
        let whole = pp_term_in_slabs(&blocks, &doubles, &s.t3[t], n);
        // One, a last slab that is short, and more than there are.
        for width in [1, 5, n + 1] {
            let slabs = pp_term_in_slabs(&blocks, &doubles, &s.t3[t], width);
            worst = worst.max(relative(&slabs, &whole));
        }
    }
    println!("h2o_dimer: slabs against the whole {worst:.2e} relative, bar 1e-13");
    assert!(worst <= 1e-13);
}

/// Seconds a call at each width, one thread, on random blocks.
#[test]
#[ignore = "a timing, by hand"]
fn what_a_width_costs() {
    use std::hint::black_box;
    use std::time::Instant;
    let mut seed = rng(6249);
    let mut draw = |n: usize| random(&mut seed, n, 1.0);
    for (n, naux, no) in [(20, 250, 13), (30, 300, 13), (45, 400, 13), (60, 500, 13)] {
        let blocks = TripleBlocks {
            pair: [0, 1, 2],
            ends: [0, 1, 2],
            occ: (0..no).collect(),
            aux: (0..naux).collect(),
            n,
            metric: Vec::new(),
            ov: draw(naux * n * no),
            oo: Vec::new(),
            eo: Vec::new(),
            vv: draw(naux * n * n),
            vo: Vec::new(),
        };
        let values = draw(n * n * no * no);
        let doubles = Doubles { n, no, values };
        let t = draw(n.pow(3));
        for width in [1, 4, 16, n] {
            let seconds = (0..3).map(|_| {
                let start = Instant::now();
                drop(black_box(pp_term_in_slabs(&blocks, &doubles, &t, width)));
                start.elapsed().as_secs_f64()
            });
            let best = seconds.fold(f64::INFINITY, f64::min);
            let megabytes = 8e-6 * (n.pow(3) * width.min(n)) as f64;
            println!("n {n}, naux {naux}, width {width}: {best:.4} s, {megabytes:.1} MB");
        }
    }
}
