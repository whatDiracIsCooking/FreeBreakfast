//! The κ_oo rows' bar at a QD point (`docs/nevpt2_cubic.md`, "The κ_oo
//! rows at third order", "The bars"): b^A's shares' bars carried through
//! `fb_mrpt::nevpt2::cubic::cas_parts::rows`, which is linear in them.

#![expect(clippy::disallowed_macros, reason = "a test's host arrays")]

use std::ops::Range;

use fb_mcscf::orbital_pairs::Pairs;
use fb_mrpt::nevpt2::cubic::cas_parts;

use super::super::assembly::split;
use super::b_shares;
use super::point::Point;

/// The bar tensor (`n³`, as `koo_rows` lays it) of `cas_parts::rows` at
/// `p`'s contraction `k` from the b^A shares' bars of `set`'s `parts`
/// (`b_shares::PARTS`' indices; the orbital rows, summed):
/// `rows` is linear in the shares, so each element takes
/// Σ |∂ row / ∂ share| × the share's bar, `Term::propagated`'s |·|
/// propagation. ∂ row / ∂ share is ¼ ⟨[κ_nr^B, E_pq − E_qp], κ_oo^C⟩ on its
/// orderings, checked against `rows` itself at seeded shares.
pub(crate) fn rows_bar(set: &str, p: &Point, k: usize, parts: Range<usize>) -> Vec<f64> {
    let shares = b_shares::read(set, p.qd[k].contraction);
    assert_eq!(
        shares.shape[1],
        p.coordinates(),
        "{set}: a column a coordinate"
    );
    rows_bar_of(p, k, &shares.bar[parts])
}

/// [`rows_bar`] from the shares' bars themselves, a parameter's row a
/// coordinate each, their orbital rows summed.
pub(crate) fn rows_bar_of(p: &Point, k: usize, bars: &[Vec<f64>]) -> Vec<f64> {
    let w = &p.water;
    let (m, nc, a) = (w.n_mo, w.n_core, w.n_act);
    let pairs = Pairs::new(m, nc, a).expect("the pairs");
    let (n, count) = (p.coordinates(), pairs.count());
    let contraction = p.qd[k].contraction;
    let mut bar = vec![0.0; n * count];
    for c in 0..n {
        for at in 0..count {
            bar[c * count + at] = bars.iter().map(|b| b[at * n + c]).sum();
        }
    }
    let (nr, oo) = split(&p.tangents.kappa, &pairs, m);
    let m2 = m * m;
    // J[(B n + C) count + at], the ordered row (·, B, C)'s share at `at`.
    let mut j = vec![0.0; n * n * count];
    for q in 0..m {
        for pp in q + 1..m {
            let Some(at) = pairs.position(pp, q) else {
                continue;
            };
            for bb in 0..n {
                let nb = &nr[bb * m2..(bb + 1) * m2];
                for cc in 0..n {
                    let oc = &oo[cc * m2..(cc + 1) * m2];
                    let (x, y) = (
                        |i: usize, l: usize| nb[i + m * l],
                        |i: usize, l: usize| oc[i + m * l],
                    );
                    let v: f64 = (0..m)
                        .map(|i| {
                            x(i, pp) * y(i, q) - x(i, q) * y(i, pp) - x(q, i) * y(pp, i)
                                + x(pp, i) * y(q, i)
                        })
                        .sum();
                    j[(bb * n + cc) * count + at] = 0.25 * v;
                }
            }
        }
    }
    let orderings = |e: usize| {
        let (x, y, z) = (e / (n * n), (e / n) % n, e % n);
        [
            (x, y, z),
            (x, z, y),
            (y, x, z),
            (y, z, x),
            (z, x, y),
            (z, y, x),
        ]
    };
    // ∂ rows[e] / ∂ share (a', at), each a' its orderings' sum.
    let jacobian = |e: usize, a_: usize, at: usize| -> f64 {
        orderings(e)
            .iter()
            .filter(|o| o.0 == a_)
            .map(|o| j[(o.1 * n + o.2) * count + at])
            .sum()
    };
    let seeded: Vec<f64> = (0..n * count)
        .map(|e| ((e as f64 + 1.0) * 0.37).sin())
        .collect();
    let zero = vec![0.0; n * count];
    let x_n = &p.qd[k].x;
    let (with, without) = (
        cas_parts::rows(&pairs, m, x_n, (&nr, &oo), (&seeded, &zero)),
        cas_parts::rows(&pairs, m, x_n, (&nr, &oo), (&zero, &zero)),
    );
    let (mut off, mut largest) = (0.0_f64, 0.0_f64);
    for e in 0..n * n * n {
        let want = with[e] - without[e];
        let got: f64 = (0..n)
            .map(|a_| {
                (0..count)
                    .map(|at| jacobian(e, a_, at) * seeded[a_ * count + at])
                    .sum::<f64>()
            })
            .sum();
        off = off.max((got - want).abs());
        largest = largest.max(want.abs());
    }
    assert!(
        off <= 1e-10 * largest,
        "{contraction:?}: the rows' Jacobian is {off:e} off rows' own, of {largest:e}"
    );
    (0..n * n * n)
        .map(|e| {
            (0..n)
                .map(|a_| {
                    (0..count)
                        .map(|at| jacobian(e, a_, at).abs() * bar[a_ * count + at])
                        .sum::<f64>()
                })
                .sum()
        })
        .collect()
}
