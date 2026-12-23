//! A pair's dressed blocks and Fock blocks (#5737) against the oracle's
//! `dense::dress`, at seeded random singles, each pair and each LMO's
//! singles in its own seeded random complete basis.
//!
//! `Bᵀ B` over the dressed blocks and every Fock block agree to [`BAR`]
//! absolute: as `tests/pno_integrals.rs`, with the singles' contractions,
//! O(1) sums, on top. `(ac|bd)` is compared for five d of each pair, and
//! butane's pairs are thinned, as there.

mod common;

use common::{Basis, Case, amplitudes, in_bases, max_abs, oracle_blocks, rng};
use fb_dlpno_ccsd::dense;
use fb_dlpno_ccsd::dress::{FockBlocks, coulomb, dress, singles_slabs};
use fb_dlpno_ccsd::linalg::par_matmul;

const BAR: f64 = 1e-10;

fn difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    max_abs(&a.iter().zip(b).map(|(a, b)| a - b).collect::<Vec<_>>())
}

/// `xᵀ y` over the fitting functions.
fn fitted((x, y): (&[f64], &[f64]), naux: usize) -> Vec<f64> {
    par_matmul(x, (naux, x.len() / naux), true, y, (naux, y.len() / naux))
}

fn matches_the_oracle(name: &str, stride: usize) {
    let case = Case::new(name);
    let bases = case.bases(Basis::Random(5737));
    let (o, v, naux) = (case.dense.o, case.dense.v, case.dense.naux);
    let t = amplitudes(&mut rng(1), o, v);
    let dressed = dense::dress(&case.dense, &t.t1);
    let (t1, _) = in_bases(&case, &bases, &t);
    let slabs = singles_slabs(&case.source(), &bases);
    let x = coulomb(&slabs, &t1, naux);
    let none: Vec<Vec<f64>> = t1.iter().map(|t| vec![0.0; t.len()]).collect();
    let (mut integrals, mut fock) = (0.0_f64, 0.0_f64);
    for p in (0..bases.pairs.len()).step_by(stride) {
        let blocks = case.blocks(&bases, p);
        let scf = FockBlocks::scf(&blocks, &bases.pair[p], &case.orbitals.lmos.fock);
        let (got, f) = dress(&blocks, &scf, &bases.singles_in_pair(p, &t1), &x);
        let (want, f_want) = oracle_blocks(&case, &bases, &dressed, p);
        let at = naux * v * (p % (v - 5));
        let five = at..at + naux * v * 5;
        for (got, want) in [
            ((&got.oo[..], &got.oo[..]), (&want.oo[..], &want.oo[..])),
            ((&got.eo, &got.eo), (&want.eo, &want.eo)),
            ((&got.ov, &got.ov), (&want.ov, &want.ov)),
            ((&got.vo, &got.vo), (&want.vo, &want.vo)),
            ((&got.vv, &got.vv[five.clone()]), (&want.vv, &want.vv[five])),
        ] {
            integrals = integrals.max(difference(&fitted(got, naux), &fitted(want, naux)));
        }
        for (got, want) in [
            (&f.oo, &f_want.oo),
            (&f.ov, &f_want.ov),
            (&f.vv, &f_want.vv),
            (&f.vo, &f_want.vo),
        ] {
            fock = fock.max(difference(got, want));
        }
        // No singles: nothing changes.
        let zero = coulomb(&slabs, &none, naux);
        let (same, same_f) = dress(&blocks, &scf, &bases.singles_in_pair(p, &none), &zero);
        assert!(
            same == blocks && same_f == scf,
            "{name}, pair {p}: changed by no singles"
        );
    }
    println!("{name}: |Δ| integrals {integrals:.2e}, Fock {fock:.2e}, bar {BAR:e}");
    assert!(integrals <= BAR && fock <= BAR);
}

#[test]
fn the_dressing_is_the_oracles_on_the_dimer() {
    matches_the_oracle("h2o_dimer", 1);
}

#[test]
fn the_dressing_is_the_oracles_on_butane() {
    matches_the_oracle("butane", 7);
}
