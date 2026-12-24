//! `MrThresholds`: the defaults are the README's table, and `zero()` cuts
//! nothing but the metric (#6310).

use fb_dlpno_ic_mr_ccsd::thresholds::{CcsdThresholds, MrThresholds, Thresholds};

#[test]
fn the_defaults_are_the_tables() {
    let ccsd = CcsdThresholds::default();
    let want = MrThresholds {
        ccsd: CcsdThresholds {
            mp2: Thresholds {
                t_cut_pno: 1e-7,
                ..ccsd.mp2
            },
            singles_pno_scale: 0.03,
            ..ccsd
        },
        t_cut_active: 1e-4,
        eta: 1e-4,
    };
    assert_eq!(MrThresholds::default(), want);
}

#[test]
fn zero_cuts_nothing_but_the_metric() {
    let want = MrThresholds {
        ccsd: CcsdThresholds::zero(),
        t_cut_active: 0.0,
        eta: 1e-4,
    };
    assert_eq!(MrThresholds::zero(), want);
    // The local cutoffs themselves, which `CcsdThresholds::zero` owns.
    let CcsdThresholds {
        mp2,
        t_cut_pairs,
        t_cut_pairs_mp2,
        ..
    } = MrThresholds::zero().ccsd;
    let cutoffs = [
        mp2.t_cut_pno,
        mp2.t_cut_do,
        mp2.t_cut_mkn,
        mp2.t_cut_c,
        mp2.t_cut_pre,
        mp2.t_cut_do_ij,
        mp2.t_cut_do_pre,
        mp2.f_cut,
        t_cut_pairs,
        t_cut_pairs_mp2,
    ];
    assert_eq!(cutoffs, [0.0; 10]);
}
