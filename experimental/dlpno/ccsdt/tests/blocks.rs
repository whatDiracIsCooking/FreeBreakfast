//! A triple's blocks (#6241).
//!
//! - **Zero thresholds**, `h2o_dimer`, each triple in its own random complete
//!   basis: `Bᵀ B` of every two blocks equals the oracle's four-index
//!   integrals and the Fock blocks the oracle's, to [`BAR`] absolute, as a
//!   pair's in `../ccsd`: O(1) integrals fitted through a metric of condition
//!   about 1e6. `(ac|bd)` is compared for five d of each triple.
//! - **The defaults**, butane, a triple of each kind: the same integrals from
//!   the dense `(μν|K)` over the triple's fitting domain, `V⁻¹` applied to one
//!   side by an unblocked solve, to the same bar.
//! - **The cover**: every list of a triple's integrals is in the stored ones.
//! - **The fixture** every residual term is compared in, `common::Setting`:
//!   its amplitudes in the oracle's basis are the oracle's, and a one-index
//!   term written with its blocks, amplitudes and lists is the dense one.

mod common;

use common::ccsd::Basis;
use common::{Complete, Defaults, Setting, TERM_BAR, difference};
use fb_dlpno_ccsd::dense::Block::{Occ, Vir};
use fb_dlpno_ccsd::linalg::{add, matmul, par_matmul};
use fb_dlpno_ccsd::transform_vv::transform_vv;
use fb_dlpno_ccsdt::blocks::{TripleBlocks, blocks};
use fb_dlpno_ccsdt::dense;
use fb_dlpno_mp2::eri3::Eri3;
use fb_dlpno_mp2::linalg::cholesky_solve;
use fb_dlpno_mp2::local_fit::metric_block;
use rayon::prelude::*;

const BAR: f64 = 1e-10;

/// `xᵀ y` over the fitting functions.
fn fitted(x: &[f64], y: &[f64], naux: usize) -> Vec<f64> {
    par_matmul(x, (naux, x.len() / naux), true, y, (naux, y.len() / naux))
}

/// Every block, `vv` cut to five of its last index from `at` when paired
/// with itself.
fn names(b: &TripleBlocks) -> [(&'static str, &[f64]); 5] {
    [
        ("ov", &b.ov),
        ("oo", &b.oo),
        ("eo", &b.eo),
        ("vo", &b.vo),
        ("vv", &b.vv),
    ]
}

#[test]
fn the_blocks_are_the_oracles_in_random_complete_bases() {
    let complete = Complete::new("h2o_dimer", Basis::Random(6241));
    let (case, x) = (&complete.case, complete.overlaps());
    let (v, naux) = (case.dense.v, case.dense.naux);
    let errors: Vec<(f64, f64)> = (0..x.spaces.len())
        .into_par_iter()
        .map(|t| {
            let fock = &case.orbitals.lmos.fock;
            let (got, f) = blocks(&case.source(), &x, t, fock).unwrap();
            let (want, f_want) = complete.oracle_blocks(&case.dense, t);
            assert_eq!(
                (got.pair, got.ends, &got.occ, &got.aux, got.n),
                (want.pair, want.ends, &want.occ, &want.aux, want.n)
            );
            let (a, b) = (names(&got), names(&want));
            let mut integrals = 0.0;
            for p in 0..5 {
                for q in p..5 {
                    let cut = if p == 4 {
                        let size = naux * v;
                        size * (t % (v - 5))..size * (t % (v - 5) + 5)
                    } else {
                        0..a[q].1.len()
                    };
                    let ours = fitted(a[p].1, &a[q].1[cut.clone()], naux);
                    let oracles = fitted(b[p].1, &b[q].1[cut], naux);
                    integrals = f64::max(integrals, difference(&ours, &oracles));
                }
            }
            let fock = [
                (&f.oo, &f_want.oo),
                (&f.ov, &f_want.ov),
                (&f.vv, &f_want.vv),
                (&f.vo, &f_want.vo),
            ];
            let fock = fock.map(|(a, b)| difference(a, b));
            (integrals, fock.into_iter().fold(0.0, f64::max))
        })
        .collect();
    let integrals = errors.iter().fold(0.0, |m, e| f64::max(m, e.0));
    let fock = errors.iter().fold(0.0, |m, e| f64::max(m, e.1));
    println!(
        "h2o_dimer, {} triples: |Δ| integrals {integrals:.2e}, Fock {fock:.2e}, bar {BAR:e}",
        errors.len()
    );
    assert!(integrals <= BAR && fock <= BAR);
}

#[test]
fn the_defaults_are_a_direct_fit() {
    let defaults = Defaults::new("butane");
    let (orbitals, x) = (&defaults.orbitals, defaults.overlaps());
    let like = transform_vv(orbitals, &defaults.pairs.domains);
    let source = defaults.source(&like);

    // Every list of every triple is covered.
    let maps = &defaults.pairs.domains;
    for triple in &x.triples.triples {
        let within = |all: &[usize], some: &[usize]| {
            assert!(some.iter().all(|s| all.binary_search(s).is_ok()));
        };
        for &k in &triple.aux {
            within(like.pao.members(k), &triple.paos);
            within(like.lmo.members(k), &triple.lmos);
        }
        for l in triple.lmos {
            within(maps.ext_pao.row(l), &triple.paos);
            within(maps.ext_aux.row(l), &triple.aux);
        }
    }

    let nao = orbitals.nao();
    let ao = Eri3::new(&orbitals.basis, &orbitals.aux).dense();
    let kinds = [[true, false], [false, true], [false, false]].map(|kind| {
        let mut all = x.triples.triples.iter();
        let of = |t: [usize; 3]| [t[0] == t[1], t[1] == t[2]];
        all.position(|t| of(t.lmos) == kind).unwrap()
    });
    for t in kinds {
        let triple = &x.triples.triples[t];
        let space = &x.spaces[t];
        let (got, _) = blocks(&source, &x, t, &orbitals.lmos.fock).unwrap();
        let (n, nk, no) = (space.len(), triple.aux.len(), x.occ[t].len());
        assert_eq!((got.n, got.naux(), &got.occ), (n, nk, &x.occ[t]));

        // The list's LMOs, then the TNOs, over the AOs.
        let c = &orbitals.lmos.coefficients;
        let lmos = x.occ[t].iter().flat_map(|&l| &c[nao * l..][..nao]);
        let mut all: Vec<f64> = lmos.copied().collect();
        let paos = &orbitals.paos.coefficients;
        let columns = space.paos.iter().flat_map(|&p| &paos[nao * p..][..nao]);
        let columns: Vec<f64> = columns.copied().collect();
        let d = (space.paos.len(), n);
        all.extend(matmul(&columns, (nao, d.0), false, &space.q, d, false));
        // (K|pq) at K + nk (p + m q).
        let m = no + n;
        let mut raw = vec![0.0; nk * m * m];
        for (at, &k) in triple.aux.iter().enumerate() {
            let slab = &ao[nao * nao * k..][..nao * nao];
            let half = matmul(slab, (nao, nao), false, &all, (nao, m), false);
            let block = matmul(&all, (nao, m), true, &half, (nao, m), false);
            for (pq, x) in block.iter().enumerate() {
                raw[at + nk * pq] = *x;
            }
        }
        let cut = |p: &[usize], q: &[usize]| -> Vec<f64> {
            let at = q.iter().flat_map(|q| p.iter().map(move |p| p + m * q));
            at.flat_map(|at| &raw[nk * at..][..nk]).copied().collect()
        };
        let (occ, vir): (Vec<usize>, Vec<usize>) = ((0..no).collect(), (no..m).collect());
        // `oo` and `eo` are the same undressed, and so are `vo` and `ov`'s
        // ends.
        let ends = x.ends[t];
        let direct = [
            cut(&vir, &occ),
            cut(&occ, &ends),
            cut(&occ, &ends),
            cut(&vir, &ends),
            cut(&vir, &vir),
        ];
        let metric = metric_block(&orbitals.metric, &triple.aux);
        let error = names(&got)
            .iter()
            .zip(&direct)
            .fold(0.0, |worst, ((_, q), raw_q)| {
                let columns = raw_q.len() / nk;
                let solved = cholesky_solve(&metric, nk, raw_q, columns).unwrap();
                names(&got)
                    .iter()
                    .zip(&direct)
                    .filter(|(p, _)| p.0 != "vv")
                    .fold(worst, |worst, ((_, p), raw_p)| {
                        let want = fitted(raw_p, &solved, nk);
                        f64::max(worst, difference(&fitted(p, q, nk), &want))
                    })
            });
        println!(
            "butane, {:?}: {nk} functions, {n} TNOs, {no} orbitals, |Δ| {error:.2e}, bar {BAR:e}",
            triple.lmos
        );
        assert!(error <= BAR);
    }

    // What the blocks of every triple would hold, counted.
    let bytes: Vec<usize> = (0..x.spaces.len())
        .map(|t| {
            let (nk, n) = (x.triples.triples[t].aux.len(), x.spaces[t].len());
            let no = x.occ[t].len();
            8 * nk * (nk + n * no + 2 * 3 * no + n * n + 3 * n)
        })
        .collect();
    println!(
        "butane: a triple's blocks and metric factor, mean {:.1} MB, most {:.1} MB",
        bytes.iter().sum::<usize>() as f64 / bytes.len() as f64 / 1e6,
        *bytes.iter().max().unwrap() as f64 / 1e6
    );
}

/// `Σ_d F̃_ad t_ijk^dbc − Σ_l F̃_li t_ljk^abc` of every stored triple, from
/// what a module reads.
fn one_index(s: &Setting) -> Vec<Vec<f64>> {
    let x = s.overlaps();
    s.each(|t, blocks, fock| {
        let (n, no) = (blocks.n, blocks.occ.len());
        let [_, j, k] = blocks.pair;
        let to = x.target(t);
        let mut out = matmul(&fock.vv, (n, n), false, &s.t3[t], (n, n * n), false);
        for (at, u) in x.one_replaced(t, 0) {
            let t_ljk = x.carried3(&s.t3, [blocks.occ[at], j, k], &to).unwrap();
            assert_eq!(x.ordered(&s.t3, [blocks.occ[at], j, k]).unwrap().0, u);
            add(&mut out, -fock.oo[at], &t_ljk);
        }
        assert_eq!(fock.oo.len(), 3 * no);
        out
    })
}

#[test]
fn a_setting_is_the_oracles_in_every_basis() {
    for (name, basis) in [
        ("h2o", Basis::Same),
        ("h2o", Basis::Random(1)),
        ("h2o_dimer", Basis::Random(2)),
    ] {
        let s = Setting::new(name, basis);
        let (o, v) = (s.t.o, s.t.v);
        let (f_vv, f_oo) = (
            s.dressed.fock_block(Vir, Vir),
            s.dressed.fock_block(Occ, Occ),
        );
        let mut want = dense::Triples::zeros(o, v);
        for triple in &s.triples.triples {
            let [i, j, k] = triple.lmos;
            let t_ijk = s.t_dense.block(i, j, k);
            let mut block = matmul(&f_vv, (v, v), false, t_ijk, (v, v * v), false);
            for l in 0..o {
                add(&mut block, -f_oo[l + o * i], s.t_dense.block(l, j, k));
            }
            let at = v.pow(3) * (i + o * (j + o * k));
            want.t3[at..at + v.pow(3)].copy_from_slice(&block);
        }
        let got = one_index(&s);
        let error = s.triples_error(&got, &want);
        println!("{name}, {basis:?}: {error:.2e} relative, bar {TERM_BAR:e}");
        assert!(error <= TERM_BAR);
        assert!(s.triples_error(&s.t3, &want) > 0.01, "an error is seen");

        if basis == Basis::Same {
            let singles = s.t.t1.chunks_exact(v).zip(&s.t1);
            let doubles = s.bases.pairs.iter().zip(&s.t2);
            let errors = singles
                .map(|(a, b)| difference(a, b))
                .chain(doubles.map(|(&[i, j], b)| difference(s.t.pair(i, j), b)));
            assert!(errors.fold(0.0, f64::max) <= 1e-12);
            assert!(s.doubles_error(&s.t2, &s.t.t2) <= 1e-12);
            assert!(s.singles_error(&s.t1, &s.t.t1) <= 1e-12);
        }
    }
}
