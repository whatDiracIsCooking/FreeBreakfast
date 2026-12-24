//! The triples in the singles and doubles residuals (#6253) against the
//! oracle's `feedback`, on `h2o` and `h2o_dimer` at zero thresholds and
//! seeded random amplitudes, every space the oracle's or a random complete
//! basis of its own, to `TERM_BAR` relative to the worst orbital's or pair's
//! norm.
//!
//! The sum has the same bits on one thread and on four, and a weak pair gets
//! nothing while the others' parts do not change.

mod common;

use common::ccsd::Basis;
use common::{Setting, check_term};
use fb_dlpno_ccsd::energy::Amplitudes;
use fb_dlpno_ccsdt::dense;
use fb_dlpno_ccsdt::feedback::{Parts, parts};

/// Every triple's parts, in the triples' order.
fn all(s: &Setting, strong: &[bool]) -> Vec<Parts> {
    let x = s.overlaps();
    s.each(|t, blocks, fock| parts(&x, t, &x.target(t), blocks, fock, &s.t3[t], strong))
}

/// Their sum over every pair and orbital.
fn summed(s: &Setting, parts: &[Parts]) -> Amplitudes {
    let zeros = |x: &[Vec<f64>]| x.iter().map(|x| vec![0.0; x.len()]).collect();
    let mut r = Amplitudes {
        t1: zeros(&s.t1),
        t2: zeros(&s.t2),
    };
    for part in parts {
        part.add_to(&mut r);
    }
    r
}

#[test]
fn the_feedback_is_the_oracles() {
    check_term("feedback", |s| {
        assert!(s.case.pairs.strong.iter().all(|&strong| strong));
        let want = dense::feedback(&s.dressed, &s.t_dense);
        let got = summed(s, &all(s, &s.case.pairs.strong));
        let errors = [
            s.singles_error(&got.t1, &want.t1),
            s.doubles_error(&got.t2, &want.t2),
        ];
        println!("singles {:.2e}, doubles {:.2e}", errors[0], errors[1]);
        errors[0].max(errors[1])
    });
}

#[test]
fn the_sum_is_the_same_at_any_number_of_threads() {
    let s = Setting::new("h2o", Basis::Random(6253));
    let strong = &s.case.pairs.strong;
    let on = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
        pool.build()
            .unwrap()
            .install(|| summed(&s, &all(&s, strong)))
    };
    let (one, four) = (on(1), on(4));
    assert!(one.t1 == four.t1 && one.t2 == four.t2);
}

#[test]
fn a_weak_pair_gets_nothing() {
    let s = Setting::new("h2o", Basis::Random(6253));
    let mut strong = s.case.pairs.strong.clone();
    let weak = s.bases.find(0, 1).unwrap().0;
    let before = all(&s, &strong);
    strong[weak] = false;
    let after = all(&s, &strong);
    let mut dropped = 0;
    for (before, after) in before.iter().zip(&after) {
        let mut want = before.clone();
        want.doubles.retain(|(p, _)| *p != weak);
        dropped += before.doubles.len() - want.doubles.len();
        assert_eq!(after, &want);
    }
    assert!(dropped > 0);
}
