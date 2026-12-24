//! A triple's dressed blocks (#6244) against the oracle's `dense::dress`, on
//! `h2o_dimer` at zero thresholds and seeded random singles, each triple and
//! each LMO's singles in its own seeded random complete basis.
//!
//! `Bᵀ B` over the dressed blocks and every Fock block agree to [`BAR`]
//! relative to the oracle's norm. `(ac|bd)` is compared for five d of each
//! triple. Zero singles change no bit.

mod common;

use common::Setting;
use common::ccsd::{Basis, relative};
use fb_dlpno_ccsd::dress::{coulomb, singles_slabs};
use fb_dlpno_ccsd::linalg::par_matmul;
use fb_dlpno_ccsdt::blocks::blocks;
use fb_dlpno_ccsdt::dress::dress;

const BAR: f64 = 1e-10;

/// `xᵀ y` over the fitting functions.
fn fitted(x: &[f64], y: &[f64], naux: usize) -> Vec<f64> {
    par_matmul(x, (naux, x.len() / naux), true, y, (naux, y.len() / naux))
}

#[test]
fn the_dressing_is_the_oracles_on_the_dimer() {
    let setting = Setting::new("h2o_dimer", Basis::Random(6244));
    let (case, overlaps) = (&setting.case, setting.overlaps());
    let (v, naux) = (case.dense.v, case.dense.naux);
    let source = case.source();
    let slabs = singles_slabs(&source, &setting.bases);
    let x = coulomb(&slabs, &setting.t1, naux);
    let none: Vec<Vec<f64>> = setting.t1.iter().map(|t| vec![0.0; t.len()]).collect();
    let zero = coulomb(&slabs, &none, naux);
    let errors = setting.each(|t, want, f_want| {
        let lmo_fock = &case.orbitals.lmos.fock;
        let (plain, scf) = blocks(&source, &overlaps, t, lmo_fock).unwrap();
        let to = overlaps.target(t);
        let (got, f) = dress(&overlaps, t, &to, &plain, &scf, &setting.t1, &x);
        let at = naux * v * (t % (v - 5));
        let five = at..at + naux * v * 5;
        let integrals = [
            (&got.oo[..], &got.oo[..], &want.oo[..], &want.oo[..]),
            (&got.eo, &got.eo, &want.eo, &want.eo),
            (&got.ov, &got.ov, &want.ov, &want.ov),
            (&got.vo, &got.vo, &want.vo, &want.vo),
            // One factor for all of them.
            (&got.vv, &got.vo, &want.vv, &want.vo),
            (
                &got.vv,
                &got.vv[five.clone()],
                &want.vv,
                &want.vv[five.clone()],
            ),
        ]
        .map(|(a, b, p, q)| relative(&fitted(a, b, naux), &fitted(p, q, naux)));
        let fock = [
            relative(&f.oo, &f_want.oo),
            relative(&f.ov, &f_want.ov),
            relative(&f.vv, &f_want.vv),
            relative(&f.vo, &f_want.vo),
        ];
        // No singles: nothing changes.
        let (same, same_f) = dress(&overlaps, t, &to, &plain, &scf, &none, &zero);
        assert!(same == plain && same_f == scf, "changed by no singles");
        let worst = |x: &[f64]| x.iter().copied().fold(0.0, f64::max);
        [worst(&integrals), worst(&fock)]
    });
    let worst = |at: usize| errors.iter().fold(0.0, |m, e| f64::max(m, e[at]));
    println!(
        "h2o_dimer, {} triples: relative |Δ| integrals {:.2e}, Fock {:.2e}, bar {BAR:e}",
        errors.len(),
        worst(0),
        worst(1)
    );
    assert!(worst(0) <= BAR && worst(1) <= BAR);
}
