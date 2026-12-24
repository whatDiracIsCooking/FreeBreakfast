//! `CcsdtThresholds`: the defaults are the README's table, and `zero()`
//! cuts nothing (#6233).

use fb_dlpno_ccsdt::thresholds::{CcsdThresholds, CcsdtThresholds};

#[test]
fn the_defaults_are_the_tables() {
    let want = CcsdtThresholds {
        ccsd: CcsdThresholds::default(),
        t_cut_do_triples: 1e-2,
        t_cut_mkn_triples: 1e-2,
        t_cut_tno_pre: 1e-7,
        t_cut_triples: 1e-7,
        t_cut_tno: 1e-9,
        strong_fraction: 0.9,
        tno_strong_scale: 10.0,
        tno_weak_scale: 100.0,
    };
    assert_eq!(CcsdtThresholds::default(), want);
}

#[test]
fn zero_cuts_nothing_and_keeps_the_scales() {
    let want = CcsdtThresholds {
        ccsd: CcsdThresholds::zero(),
        t_cut_do_triples: 0.0,
        t_cut_mkn_triples: 0.0,
        t_cut_tno_pre: 0.0,
        t_cut_triples: 0.0,
        t_cut_tno: 0.0,
        strong_fraction: 0.9,
        tno_strong_scale: 10.0,
        tno_weak_scale: 100.0,
    };
    assert_eq!(CcsdtThresholds::zero(), want);
}
