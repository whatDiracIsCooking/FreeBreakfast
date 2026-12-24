//! The term `quadratic` (#6251) against the oracle's, on `h2o` and
//! `h2o_dimer`, and what it costs that `V^ab_d,j` lives in j's singles space:
//! the energy it moves on `h2o_dimer` at the default spaces, to first order
//! (`first_order`), against the same with the whole virtual space in its
//! place. The singles space stays while that is below [`SPACE_BAR`] of the
//! triples energy.

mod common;
mod first_order;

use common::check_term;
use fb_dlpno_ccsd::dense::Block::{Occ, Vir};
use fb_dlpno_ccsd::pno_integrals::Bases;
use fb_dlpno_ccsdt::dense::{quadratic_term as dense_quadratic_term, remove_symmetric};
use fb_dlpno_ccsdt::overlaps::Overlaps;
use fb_dlpno_ccsdt::quadratic::{intermediates, quadratic_term};
use first_order::{FirstOrder, into_space};
use rayon::prelude::*;

/// Of the (T0) energy, #6251's.
const SPACE_BAR: f64 = 0.01;

#[test]
fn the_term_is_the_oracles() {
    check_term("quadratic", |s| {
        let x = s.overlaps();
        let exchange: Vec<Vec<f64>> = (0..s.bases.pairs.len())
            .into_par_iter()
            .map(|p| s.pair_blocks(p).0.exchange())
            .collect();
        let of = intermediates(&x, &exchange, &s.t3);
        let got: Vec<Vec<f64>> = (0..x.spaces.len())
            .into_par_iter()
            .map(|t| {
                let to = x.target(t);
                let doubles = x.doubles_in(t, &to, &s.t2);
                let raw = quadratic_term(&x, t, &to, &doubles, &s.t2, &of);
                remove_symmetric(&raw, to.len())
            })
            .collect();
        s.triples_error(&got, &dense_quadratic_term(&s.dressed, &s.t, &s.t_dense))
    });
}

#[test]
fn the_singles_space_holds_the_particle_intermediate() {
    let mut s = FirstOrder::new();
    let (o, v) = (s.case.dense.o, s.case.dense.v);
    let exact = s.dense_energy(&dense_quadratic_term(&s.dressed, &s.t, &s.t_dense));
    println!(
        "h2o_dimer: (T0) {:.3e} Eh, quadratic's first order {exact:.6e} Eh in the whole space",
        s.e_t0
    );
    let k = s.case.dense.four_index([Occ, Vir, Occ, Vir]);
    let pairs = &s.defaults.bases;
    let exchange: Vec<Vec<f64>> = pairs
        .pairs
        .iter()
        .zip(&pairs.pair)
        .map(|(&[i, j], space)| {
            let element = |at: usize| k[i + o * (at % v + v * (j + o * (at / v)))];
            let block: Vec<f64> = (0..v * v).map(element).collect();
            into_space::<2>(&s.case.in_canonical(space), &block, v)
        })
        .collect();
    let whole = vec![s.whole(); o];
    // The default cutoffs, and ten times them to see the trend.
    for scale in [1.0, 10.0] {
        s.cut(scale);
        let of = &s.defaults;
        let paos = &of.orbitals.paos;
        let wide = Bases::new(
            paos,
            of.bases.pairs.clone(),
            of.bases.pair.clone(),
            whole.clone(),
        );
        let [cut, uncut] = [&of.bases, &wide].map(|bases| {
            let x = Overlaps::new(paos, bases, &of.triples, &of.spaces);
            let v = intermediates(&x, &exchange, &s.t3);
            (0..x.spaces.len())
                .into_par_iter()
                .map(|t| {
                    let to = x.target(t);
                    let doubles = x.doubles_in(t, &to, &s.t2);
                    let term = quadratic_term(&x, t, &to, &doubles, &s.t2, &v);
                    s.energy(t, &term, &s.t3[t])
                })
                .collect::<Vec<f64>>()
                .iter()
                .sum::<f64>()
        });
        let moved = (cut - uncut).abs() / s.e_t0.abs();
        let sizes: Vec<usize> = of.bases.single.iter().map(|s| s.len()).collect();
        println!(
            "TNO cutoffs × {scale}, singles spaces of {sizes:?}: quadratic's first order {cut:.6e} \
             Eh, {uncut:.6e} with the whole space: {moved:.2e} of (T0), bar {SPACE_BAR}"
        );
        assert!(moved <= SPACE_BAR);
    }
}

#[test]
fn the_intermediates_do_not_depend_on_the_threads() {
    let s = common::Setting::new("h2o", common::ccsd::Basis::Random(3));
    let x = s.overlaps();
    let exchange: Vec<Vec<f64>> = (0..s.bases.pairs.len())
        .map(|p| s.pair_blocks(p).0.exchange())
        .collect();
    let [one, four] = [1, 4].map(|threads| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
        pool.unwrap()
            .install(|| intermediates(&x, &exchange, &s.t3))
    });
    assert!(one == four);
}
