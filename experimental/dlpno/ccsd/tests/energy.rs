//! The pipeline end to end against the goldens' canonical frozen-core
//! DF-CCSD over the same cc-pVDZ-JKFIT (#5742):
//!
//! - **zero thresholds** on H2O, the equilibrium water dimer and butane:
//!   the correlation energy equals the golden to [`EQUALITY_BAR`], every
//!   pair strong and every correction zero. Nothing is truncated and CCSD is
//!   invariant to the occupied rotation, so this is equality: the bar is
//!   the solver's 1e-9 residual, over a gap of 0.5 hartree and first order
//!   in the energy, with both SCFs' 1e-9.
//! - **defaults** on n-octane: between [`RECOVERY_FLOOR`] and
//!   [`RECOVERY_CEILING`] of the golden. The band is an estimate, no
//!   analysis: paper II reports 99.91% on average at its defaults.
//! - **the 60-bohr dimer at defaults**: `E(dimer_60) − 2 E(h2o)` is the
//!   canonical gap to [`GAP_BAR`]. Both runs truncate the same
//!   intramolecular pairs, so their truncation error cancels up to what the
//!   far monomer's dipole field changes in it.
//! - **the parts**: `Energy`'s sums are its pairs', and the counts cover
//!   every pair.

use fb_dlpno_ccsd::energy::{Energy, dlpno_ccsd};
use fb_dlpno_ccsd::goldens;
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_mp2::molecules;

/// Zero thresholds against the golden, hartree.
const EQUALITY_BAR: f64 = 1e-8;

/// The separated dimer's gap against the canonical one, hartree.
const GAP_BAR: f64 = 1e-7;

const RECOVERY_FLOOR: f64 = 0.997;
const RECOVERY_CEILING: f64 = 1.001;

fn run(name: &str, thresholds: &CcsdThresholds) -> (Energy, f64) {
    let golden = goldens::load(name).unwrap();
    let e = dlpno_ccsd(&molecules::load(name).unwrap(), thresholds).unwrap();
    report(name, &e, golden.e_corr);
    let n = golden.n_valence;
    assert_eq!(
        e.pairs.len() + e.pairs_dropped + e.pairs_prescreened,
        n * (n + 1) / 2,
        "{name}: a pair is in no class"
    );
    let sum = |strong: bool| -> f64 {
        let of = e.pairs.iter().filter(|p| p.strong == strong);
        of.map(|p| p.energy).sum()
    };
    assert!((sum(true) - e.e_strong).abs() < 1e-14, "{name}: E_strong");
    assert!((sum(false) - e.e_weak).abs() < 1e-14, "{name}: E_weak");
    (e, golden.e_corr)
}

fn report(name: &str, e: &Energy, golden: f64) {
    let t = &e.timings;
    eprintln!(
        "{name}: E {:.10}, golden {golden:.10}, Δ {:.3e}, recovery {:.4}%\n  \
         strong {:.10}, weak {:.3e}, ΔE_PNO {:.3e}, ΔE_crude {:.3e}, ΔE_DIP {:.3e}\n  \
         pairs: {} strong ({:.1} PNOs), {} weak ({:.1}), {} dropped, {} prescreened; \
         singles {:.1}; {} iterations, residual {:.1e}\n  \
         times (s): scf {:.2} | orbitals {:.2}, pairs {:.2}, transform {:.2}, blocks {:.2}, \
         iterations {:.2}; total {:.2}",
        e.correlation(),
        e.correlation() - golden,
        100.0 * e.correlation() / golden,
        e.e_strong,
        e.e_weak,
        e.delta_e_pno,
        e.delta_e_crude,
        e.delta_e_dip,
        e.count(true),
        e.mean_pnos(true),
        e.count(false),
        e.mean_pnos(false),
        e.pairs_dropped,
        e.pairs_prescreened,
        e.mean_singles,
        e.iterations,
        e.residual,
        t.scf.as_secs_f64(),
        t.orbitals.as_secs_f64(),
        t.pairs.as_secs_f64(),
        t.transform.as_secs_f64(),
        t.blocks.as_secs_f64(),
        t.iterations.as_secs_f64(),
        t.total().as_secs_f64(),
    );
}

fn zero_thresholds_equal_canonical(name: &str) {
    let (e, golden) = run(name, &CcsdThresholds::zero());
    assert_eq!(e.count(true), e.pairs.len(), "{name}: every pair is strong");
    assert_eq!(e.pairs_dropped + e.pairs_prescreened, 0, "{name}");
    assert_eq!([e.e_weak, e.delta_e_crude, e.delta_e_dip], [0.0; 3]);
    assert!(
        e.delta_e_pno.abs() < 1e-12,
        "{name}: ΔE_PNO {:e}",
        e.delta_e_pno
    );
    let error = (e.correlation() - golden).abs();
    assert!(
        error < EQUALITY_BAR,
        "{name}: |E − golden| {error:e}, bar {EQUALITY_BAR:e}"
    );
}

#[test]
fn zero_thresholds_h2o() {
    zero_thresholds_equal_canonical("h2o");
}

#[test]
fn zero_thresholds_h2o_dimer() {
    zero_thresholds_equal_canonical("h2o_dimer");
}

#[test]
fn zero_thresholds_butane() {
    zero_thresholds_equal_canonical("butane");
}

#[test]
fn defaults_recover_octane() {
    let (e, golden) = run("octane", &CcsdThresholds::default());
    let recovery = e.correlation() / golden;
    assert!(
        (RECOVERY_FLOOR..=RECOVERY_CEILING).contains(&recovery),
        "octane: recovery {:.4}%, bar [{:.1}%, {:.1}%]",
        100.0 * recovery,
        100.0 * RECOVERY_FLOOR,
        100.0 * RECOVERY_CEILING
    );
}

#[test]
fn the_separated_dimer_has_the_canonical_gap() {
    let defaults = CcsdThresholds::default();
    let (monomer, golden_monomer) = run("h2o", &defaults);
    let (dimer, golden_dimer) = run("h2o_dimer_60", &defaults);
    let gap = dimer.correlation() - 2.0 * monomer.correlation();
    let canonical = golden_dimer - 2.0 * golden_monomer;
    let error = (gap - canonical).abs();
    eprintln!("dimer_60: gap {gap:.4e}, canonical {canonical:.4e}, |Δ| {error:.2e}");
    assert!(error < GAP_BAR, "|Δ| {error:e}, bar {GAP_BAR:e}");
}
