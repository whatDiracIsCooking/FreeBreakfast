//! The term `ring` (#6250) against the oracle's, on `h2o` and `h2o_dimer`,
//! and a measurement, by hand, of its one projection that has an
//! alternative: the summed virtual d of a T3 in `ljk`'s TNOs is projected into
//! `ijk`'s. It prints what the term does to `h2o_dimer`'s energy at the
//! default spaces, to first order (`first_order`), with that projection and
//! without it, and asserts nothing about them (`notes/ring.md`).

mod common;
mod first_order;

use common::ccsd::{diagonal, oracle_blocks_in};
use common::check_term;
use fb_dlpno_ccsdt::blocks::TripleBlocks;
use fb_dlpno_ccsdt::dense::{remove_symmetric, ring_term as dense_ring_term};
use fb_dlpno_ccsdt::overlaps::Target;
use fb_dlpno_ccsdt::ring::ring_term;
use first_order::FirstOrder;
use rayon::prelude::*;

#[test]
fn the_term_is_the_oracles() {
    check_term("ring", |s| {
        let x = s.overlaps();
        let got = s.each(|t, blocks, _| {
            let to = x.target(t);
            let doubles = x.doubles_in(t, &to, &s.t2);
            let summed = doubles.spin_summed();
            let raw = ring_term(&x, t, &to, blocks, &doubles, &summed, &s.t3);
            remove_symmetric(&raw, blocks.n)
        });
        s.triples_error(&got, &dense_ring_term(&s.dressed, &s.t, &s.t_dense))
    });
}

#[test]
#[ignore = "a measurement, by hand"]
fn what_projecting_the_summed_virtual_moves() {
    let mut s = FirstOrder::new();
    let v = s.case.dense.v;
    let exact = s.dense_energy(&dense_ring_term(&s.dressed, &s.t, &s.t_dense));
    println!(
        "h2o_dimer: (T0) {:.3e} Eh, {} of {} triples strong, ring's first order {exact:.6e} Eh in \
         the whole space",
        s.e_t0,
        s.strong.iter().filter(|&&s| s).count(),
        s.strong.len()
    );
    // The default cutoffs, with a tenth and ten times them for the trend.
    for scale in [0.1, 1.0, 10.0] {
        s.cut(scale);
        let (x, whole) = (s.defaults.overlaps(), s.whole());
        let free = Target::new(x.paos, &whole);
        let energies: Vec<[f64; 2]> = (0..x.spaces.len())
            .into_par_iter()
            .map(|t| {
                // Everything over the whole space's v orbitals. A target
                // projected onto the TNOs gives the sums over the TNOs.
                let lmos = x.triples.triples[t].lmos;
                let one = diagonal(&vec![1.0; v]);
                let blocks: TripleBlocks = oracle_blocks_in(&s.dressed, lmos, &one).0;
                assert_eq!(blocks.occ, x.occ[t]);
                let tnos = Target::new(x.paos, &s.projected(&whole, t));
                let doubles = x.doubles_in(t, &tnos, &s.t2);
                let summed = doubles.spin_summed();
                let t_ijk = x.carried3(&s.t3, lmos, &free).unwrap();
                // Only the T3's virtuals differ. The two open ones meet
                // t_ijk, which is in the TNOs, so d alone is seen.
                [&tnos, &free].map(|to| {
                    let term = ring_term(&x, t, to, &blocks, &doubles, &summed, &s.t3);
                    s.energy(t, &term, &t_ijk)
                })
            })
            .collect();
        let sum = |at: usize| energies.iter().map(|e| e[at]).sum::<f64>();
        let [projected, free] = [sum(0), sum(1)];
        println!(
            "TNO cutoffs × {scale}: ring's first order {projected:.6e} Eh with d projected, \
             {free:.6e} without, {:.2e} apart; from the whole space's {:.2e} and {:.2e}",
            (projected - free).abs(),
            (projected - exact).abs(),
            (free - exact).abs()
        );
    }
}
