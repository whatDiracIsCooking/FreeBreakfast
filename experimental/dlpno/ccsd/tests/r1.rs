//! The singles residual in the PNO spaces (#5741) against the oracle's
//! `dense::singles_residual`: seeded random singles and doubles, the blocks
//! cut from the oracle's dressed integrals, every pair and every LMO's
//! singles in a basis of its own.

mod common;

use common::{check_term, relative};
use fb_dlpno_ccsd::dense;
use fb_dlpno_ccsd::dense::Block::{Occ, Vir};
use fb_dlpno_ccsd::linalg::matmul;
use fb_dlpno_ccsd::r1::{parts, singles_residual};

#[test]
fn the_residual_is_the_oracles() {
    check_term("r1", |s| {
        let v = s.t.v;
        let parts = s.each(|_, blocks, fock, t| parts(blocks, fock, t));
        let want = dense::singles_residual(&s.dressed, &s.t);
        let f_vo = s.dressed.fock_block(Vir, Occ);
        (0..s.bases.n_lmo).fold(0.0, |worst, i| {
            let u = s.case.in_canonical(&s.bases.single[i]);
            let here = |x: &[f64]| matmul(&u, (v, v), true, &x[v * i..][..v], (v, 1), false);
            let got = singles_residual(&s.bases, i, &parts, &here(&f_vo));
            f64::max(worst, relative(&got, &here(&want)))
        })
    });
}
