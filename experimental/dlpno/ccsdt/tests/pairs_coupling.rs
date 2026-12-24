//! The terms `fock` and `hh` in the TNO spaces (#6248).
//!
//! - **Zero thresholds**: each equals the oracle's same-named term, and
//!   [`term`] their sum, on seeded random amplitudes and the oracle's dressed
//!   blocks, every space in a basis of its own.
//! - **The defaults**, `h2o_dimer`: with truncated spaces and `f_cut` on, the
//!   sums over other triples equal the same sums written out, one
//!   `carried3` an element.
//! - **The counts** of the note, on butane at the defaults.

mod common;

use std::collections::BTreeSet;

use common::ccsd::{random, relative, rng};
use common::{Defaults, Setting, check_term};
use fb_dlpno_ccsd::dress::FockBlocks;
use fb_dlpno_ccsd::linalg::add;
use fb_dlpno_ccsd::r2_fock::{FockParts, hole_fock, parts};
use fb_dlpno_ccsd::transform_vv::transform_vv;
use fb_dlpno_ccsdt::blocks::{TripleBlocks, blocks};
use fb_dlpno_ccsdt::dense;
use fb_dlpno_ccsdt::overlaps::{Doubles, Overlaps, Target};
use fb_dlpno_ccsdt::pairs_coupling::{Iterate, fock_term, hh_term, hole_ladder, term};
use fb_dlpno_ccsdt::thresholds::CcsdtThresholds;
use rayon::prelude::*;

/// The worst of the three functions against the oracle's `want`s.
fn error(s: &Setting) -> f64 {
    let overlaps = s.overlaps();
    let parts: Vec<FockParts> = (0..s.bases.pairs.len())
        .into_par_iter()
        .map(|p| {
            let (blocks, fock) = s.pair_blocks(p);
            parts(&blocks, &fock, &s.t2[p])
        })
        .collect();
    let hole = hole_fock(&s.bases, &parts);
    let x = Iterate {
        t3: &s.t3,
        parts: &parts,
        hole: &hole,
        f_cut: 0.0,
    };
    let got = s.each(|t, blocks, fock| {
        let (to, n) = (overlaps.target(t), blocks.n);
        let doubles = overlaps.doubles_in(t, &to, &s.t2);
        [
            fock_term(&overlaps, t, &to, fock, &x),
            hh_term(&overlaps, t, &to, blocks, &doubles, &x),
            term(&overlaps, t, &to, blocks, fock, &doubles, &x),
        ]
        .map(|r| dense::remove_symmetric(&r, n))
    });
    let fock = dense::fock_term(&s.dressed, &s.t, &s.t_dense);
    let hh = dense::hh_term(&s.dressed, &s.t, &s.t_dense);
    let mut both = fock.clone();
    add(&mut both.t3, 1.0, &hh.t3);
    let errors = [("fock", fock), ("hh", hh), ("both", both)];
    errors
        .iter()
        .enumerate()
        .fold(0.0, |worst, (at, (name, want))| {
            let got: Vec<Vec<f64>> = got.iter().map(|g| g[at].clone()).collect();
            let error = s.triples_error(&got, want);
            println!("  {name}: {error:.2e}");
            f64::max(worst, error)
        })
}

#[test]
fn the_terms_are_the_oracles() {
    check_term("fock and hh", error);
}

/// A molecule at the defaults over its SC-LMP2 doubles, without singles.
struct Undressed {
    defaults: Defaults,
    parts: Vec<FockParts>,
    hole: Vec<f64>,
    f_cut: f64,
}

/// What one triple's terms take.
struct Own {
    to: Target,
    blocks: TripleBlocks,
    fock: FockBlocks,
    doubles: Doubles,
}

impl Undressed {
    fn new(name: &str) -> Undressed {
        let defaults = Defaults::new(name);
        let (bases, lmo_fock) = (&defaults.bases, &defaults.orbitals.lmos.fock);
        let like = transform_vv(&defaults.orbitals, &defaults.pairs.domains);
        let source = defaults.source(&like);
        let parts: Vec<FockParts> = (0..bases.pairs.len())
            .into_par_iter()
            .map(|p| {
                let aux = defaults.pairs.domains.pair_aux.row(p);
                let space = &bases.pair[p];
                let own = source.blocks(bases.pairs[p], space, &bases.occ[p], aux);
                let own = own.unwrap();
                let fock = FockBlocks::scf(&own, space, lmo_fock);
                parts(&own, &fock, &defaults.t2[p])
            })
            .collect();
        let hole = hole_fock(bases, &parts);
        Undressed {
            defaults,
            parts,
            hole,
            f_cut: CcsdtThresholds::default().ccsd.mp2.f_cut,
        }
    }

    /// `f` of every triple.
    fn each<T: Send>(&self, f: impl Fn(&Overlaps<'_>, usize, &Own) -> T + Sync) -> Vec<T> {
        let d = &self.defaults;
        let like = transform_vv(&d.orbitals, &d.pairs.domains);
        let (source, overlaps) = (d.source(&like), d.overlaps());
        let one = |t: usize| {
            let (blocks, fock) = blocks(&source, &overlaps, t, &d.orbitals.lmos.fock).unwrap();
            let to = overlaps.target(t);
            let doubles = overlaps.doubles_in(t, &to, &d.t2);
            let own = Own {
                to,
                blocks,
                fock,
                doubles,
            };
            f(&overlaps, t, &own)
        };
        (0..d.triples.len()).into_par_iter().map(one).collect()
    }

    /// `(l, m, n, coefficient)` of every element of the two sums over other
    /// triples, kept triples alone: `−G_li` with l ≠ i, then `W_lm,ij`.
    fn elements(&self, x: &Overlaps<'_>, t: usize, own: &Own) -> [Vec<([usize; 3], f64)>; 2] {
        let (list, lmos) = (&x.occ[t], x.triples.triples[t].lmos);
        let (no, n_lmo) = (list.len(), x.bases.n_lmo);
        let (mut g, mut w) = (Vec::new(), Vec::new());
        for end in 0..3 {
            for (at, _) in x.one_replaced(t, end) {
                let mut other = lmos;
                other[end] = list[at];
                let value = own.fock.oo[at + no * end] + self.hole[list[at] + n_lmo * lmos[end]];
                if list[at] != lmos[end] {
                    g.push((other, -value));
                }
            }
            // The end that stays.
            let ends = [[1, 2], [0, 2], [0, 1]][end];
            let ladder = hole_ladder(&own.blocks, &own.doubles, ends);
            for ([l, m], _) in x.two_replaced(t, end) {
                let mut other = lmos;
                other[ends[0]] = list[l];
                other[ends[1]] = list[m];
                w.push((other, ladder[l + no * m]));
            }
        }
        [g, w]
    }
}

/// Seeded random T3 in the triples' spaces, unchanged when the virtuals of
/// two equal orbitals are exchanged.
fn random_t3(x: &Overlaps<'_>) -> Vec<Vec<f64>> {
    let mut seed = rng(6248);
    let triples = x.triples.triples.iter().zip(x.spaces);
    triples
        .map(|(triple, space)| {
            let n = space.len();
            let r = random(&mut seed, n.pow(3), 0.05);
            let [i, j, k] = triple.lmos;
            let partner = |at: usize| {
                let (a, b, c) = (at % n, at / n % n, at / (n * n));
                match (i == j, j == k) {
                    (true, _) => b + n * (a + n * c),
                    (_, true) => a + n * (c + n * b),
                    _ => at,
                }
            };
            (0..r.len()).map(|at| r[at] + r[partner(at)]).collect()
        })
        .collect()
}

#[test]
fn the_sums_are_explicit_ones_at_the_defaults() {
    let s = Undressed::new("h2o_dimer");
    let t3 = random_t3(&s.defaults.overlaps());
    // Between the elements' magnitudes, so that both sides skip some.
    for f_cut in [s.f_cut, 1e-3] {
        let x = Iterate {
            t3: &t3,
            parts: &s.parts,
            hole: &s.hole,
            f_cut,
        };
        let found = s.each(|overlaps, t, own| {
            let mut skipped = 0;
            let [g, w] = s.elements(overlaps, t, own).map(|elements| {
                let mut sum = vec![0.0; own.to.len().pow(3)];
                for (lmos, c) in elements {
                    if c.abs() >= f_cut {
                        let t_lmn = overlaps.carried3(&t3, lmos, &own.to).unwrap();
                        add(&mut sum, c, &t_lmn);
                    } else {
                        skipped += 1;
                    }
                }
                sum
            });
            // With every off-diagonal element skipped, all but G's sum.
            let none = Iterate {
                f_cut: f64::INFINITY,
                ..x
            };
            let mut want = fock_term(overlaps, t, &own.to, &own.fock, &none);
            add(&mut want, 1.0, &g);
            let got = fock_term(overlaps, t, &own.to, &own.fock, &x);
            let hh = hh_term(overlaps, t, &own.to, &own.blocks, &own.doubles, &x);
            (relative(&got, &want).max(relative(&hh, &w)), skipped)
        });
        let error = found.iter().fold(0.0, |m, f| f64::max(m, f.0));
        let skipped: usize = found.iter().map(|f| f.1).sum();
        println!("h2o_dimer, f_cut {f_cut:e}: {error:.2e} relative, {skipped} elements skipped");
        assert!(error <= 1e-10);
        assert!(f_cut < 1e-3 || skipped > 0);
    }
}

#[test]
fn butane_reads_few_triples_twice() {
    let s = Undressed::new("butane");
    let counts = s.each(|x, t, own| {
        let [g, w] = s.elements(x, t, own);
        let live = |all: &[([usize; 3], f64)], cut: f64| {
            let live = all.iter().filter(|(_, c)| c.abs() >= cut);
            live.map(|(lmos, _)| *lmos).collect::<Vec<_>>()
        };
        let stored = |lmos: &[usize; 3]| x.triples.find(*lmos).unwrap().0;
        let carries = |cut: f64| {
            let all = [live(&g, cut), live(&w, cut)].concat();
            let distinct: BTreeSet<usize> = all.iter().map(stored).filter(|&u| u != t).collect();
            distinct.len()
        };
        [
            g.len(),
            live(&g, s.f_cut).len(),
            w.len(),
            live(&w, s.f_cut).len(),
            live(&w, 1e-4).len(),
            live(&w, 1e-3).len(),
            carries(0.0),
            carries(s.f_cut),
        ]
    });
    let sum = |at: usize| counts.iter().map(|c| c[at]).sum::<usize>();
    println!(
        "butane, {} triples: G {} of {} over f_cut {:e}; W {} of {} ({} over 1e-4, {} over \
         1e-3); carries {} of {} with none skipped",
        counts.len(),
        sum(1),
        sum(0),
        s.f_cut,
        sum(3),
        sum(2),
        sum(4),
        sum(5),
        sum(7),
        sum(6)
    );
    assert!(sum(3) < sum(2) && sum(7) < sum(3));
}
