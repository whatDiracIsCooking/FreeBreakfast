//! A pair's blocks and the overlaps (#5736) against the dense oracle's
//! integrals, each pair in its own seeded random orthonormal basis of the
//! whole virtual space, so no overlap is an identity.
//!
//! - `Bᵀ B` over each block, in the pair's basis, to [`INTEGRAL_BAR`]
//!   absolute: the integrals are O(1), and a fit through the Cholesky factor
//!   of a metric of condition about 1e6 rounds at 1e-10 or below;
//! - `S^{p,q}` against the bases' coefficients through the AO overlap, and
//!   `S^{p,q} S^{q,p} = 1`, to [`OVERLAP_BAR`]: products of orthogonal
//!   matrices;
//! - the singles spaces at the default thresholds.
//!
//! `(ac|bd)` is compared for five d of each pair: all of them are 63 million
//! numbers a pair on butane. There every seventh pair is taken.

mod common;

use common::{Basis, Case, last_index, max_abs, swapped};
use fb_dlpno_ccsd::dense::Block::{Occ, Vir};
use fb_dlpno_ccsd::linalg::{matmul, par_matmul};
use fb_dlpno_ccsd::pairs::classify;
use fb_dlpno_ccsd::pno_integrals::singles_space;
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_mp2::{energy, molecules};

const INTEGRAL_BAR: f64 = 1e-10;
const OVERLAP_BAR: f64 = 1e-12;
const FOCK_BAR: f64 = 1e-10;

fn difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    max_abs(&a.iter().zip(b).map(|(a, b)| a - b).collect::<Vec<_>>())
}

/// `xᵀ y` over the fitting functions.
fn fitted(x: &[f64], y: &[f64], naux: usize) -> Vec<f64> {
    par_matmul(x, (naux, x.len() / naux), true, y, (naux, y.len() / naux))
}

fn blocks_match(name: &str, stride: usize) {
    let case = Case::new(name);
    let bases = case.bases(Basis::Random(5736));
    let (v, no, naux) = (case.dense.v, case.dense.o, case.dense.naux);
    let (b_oo, b_ov) = (case.dense.b_block(Occ, Occ), case.dense.b_block(Occ, Vir));
    let b_vv = case.dense.b_block(Vir, Vir);
    let mut worst = [0.0_f64; 4];
    for p in (0..bases.pairs.len()).step_by(stride) {
        let blocks = case.blocks(&bases, p);
        let u = case.in_canonical(&bases.pair[p]);
        assert_eq!(blocks.occ, (0..no).collect::<Vec<_>>());
        let ends: Vec<f64> = bases.pairs[p]
            .iter()
            .flat_map(|e| &b_oo[naux * no * e..][..naux * no])
            .copied()
            .collect();
        let ov = swapped(&last_index(&b_ov, &u, v), naux, no, v);
        let vv = last_index(&b_vv, &u, v);
        let vv = last_index(&swapped(&vv, naux, v, v), &u, v);
        let five = naux * v * 5;
        let at = naux * v * (p % (v - 5));
        let vo: Vec<f64> = bases.pairs[p]
            .iter()
            .flat_map(|e| &ov[naux * v * e..][..naux * v])
            .copied()
            .collect();
        for (worst, (got, want)) in worst.iter_mut().zip([
            (
                fitted(&blocks.oo, &blocks.oo, naux),
                fitted(&ends, &ends, naux),
            ),
            (fitted(&blocks.ov, &blocks.ov, naux), fitted(&ov, &ov, naux)),
            (
                fitted(&blocks.vv, &blocks.vv[at..at + five], naux),
                fitted(&vv, &vv[at..at + five], naux),
            ),
            // Across blocks: one factor for all of them.
            (fitted(&blocks.vv, &blocks.vo, naux), fitted(&vv, &vo, naux)),
        ]) {
            *worst = worst.max(difference(&got, &want));
        }
        assert_eq!(blocks.eo, blocks.oo);
    }
    println!(
        "{name}: |Δ| (oo|oo) {:.2e}, (ov|ov) {:.2e}, (vv|vv) {:.2e}, (vv|vo) {:.2e}, bar {INTEGRAL_BAR:e}",
        worst[0], worst[1], worst[2], worst[3]
    );
    assert!(worst.iter().all(|&w| w <= INTEGRAL_BAR));
}

#[test]
fn the_blocks_are_the_oracles_on_the_dimer() {
    blocks_match("h2o_dimer", 1);
}

#[test]
fn the_blocks_are_the_oracles_on_butane() {
    blocks_match("butane", 7);
}

#[test]
fn the_overlaps_connect_the_bases() {
    for name in ["h2o_dimer", "butane"] {
        let case = Case::new(name);
        let bases = case.bases(Basis::Random(1));
        let v = case.dense.v;
        let in_canonical =
            |s: &[_]| -> Vec<Vec<f64>> { s.iter().map(|space| case.in_canonical(space)).collect() };
        let (pair, single) = (in_canonical(&bases.pair), in_canonical(&bases.single));
        let product = |a: &[f64], b: &[f64]| matmul(a, (v, v), true, b, (v, v), false);
        let one = common::diagonal(&vec![1.0; v]);
        let (mut error, mut unitarity) = (0.0_f64, 0.0_f64);
        for (p, u_p) in pair.iter().enumerate() {
            assert_eq!(bases.neighbours(p).len(), pair.len());
            for (q, u_q) in pair.iter().enumerate().step_by(3) {
                let s = bases.overlap(p, q);
                error = error.max(difference(&s, &product(u_p, u_q)));
                let back = bases.carried(p, q, &bases.overlap(q, p), v);
                unitarity = unitarity.max(difference(&back, &one));
            }
            for (i, u_i) in single.iter().enumerate() {
                error = error.max(difference(bases.single_overlap(i, p), &product(u_i, u_p)));
            }
        }
        println!("{name}: overlaps |Δ| {error:.2e}, S Sᵀ − 1 {unitarity:.2e}, bar {OVERLAP_BAR:e}");
        assert!(error <= OVERLAP_BAR && unitarity <= OVERLAP_BAR);
    }
}

#[test]
fn a_singles_space_holds_more_than_the_diagonal_pairs_pnos() {
    let orbitals = energy::orbitals(&molecules::load("butane").unwrap()).unwrap();
    let thresholds = CcsdThresholds::default();
    let pairs = classify(&orbitals, &thresholds).unwrap();
    let cut = thresholds.singles_pno_scale * thresholds.mp2.t_cut_pno;
    let mut worst = 0.0_f64;
    for state in pairs.states.iter().filter(|s| s.pair[0] == s.pair[1]) {
        let space = singles_space(&orbitals, state, cut).unwrap();
        let (n, pnos) = (space.len(), state.pno.pnos.len());
        assert!(n >= pnos, "LMO {}: {n} singles, {pnos} PNOs", state.pair[0]);
        for (at, f) in space.fock.iter().enumerate() {
            if at % (n + 1) != 0 {
                worst = worst.max(f.abs());
            }
        }
        println!("LMO {}: {n} singles orbitals, {pnos} PNOs", state.pair[0]);
    }
    println!("the singles' Fock off-diagonal {worst:.2e}, bar {FOCK_BAR:e}");
    assert!(worst <= FOCK_BAR);
}
