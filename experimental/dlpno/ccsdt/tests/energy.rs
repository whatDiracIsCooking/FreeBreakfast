//! The pipeline end to end against the goldens' canonical frozen-core
//! DF-CCSDT over the same cc-pVDZ-JKFIT (#6254):
//!
//! - **zero thresholds** on H2O and the equilibrium water dimer: the
//!   correlation energy equals the golden to [`EQUALITY_BAR`]. Nothing is
//!   truncated and CCSDT is invariant to the occupied rotation, so this is
//!   equality; the bar is the solver's 1e-9 and 1e-8 residuals over gaps of
//!   0.5 hartree and more, with both SCFs' 1e-9.
//! - **no triples**: with every triple dropped the energy is
//!   `dlpno_ccsd`'s.
//! - **the 60-bohr dimer at defaults**: `E(dimer_60) − 2 E(h2o)` is the
//!   canonical gap to [`GAP_BAR`]. Both runs truncate the same
//!   intramolecular pairs and triples.
//! - **defaults on propane**: between [`RECOVERY_FLOOR`] and
//!   [`RECOVERY_CEILING`] of the golden. The band is `../ccsd`'s, an
//!   estimate and no analysis.
//! - **triples with no TNO** are skipped, their (T0) energy in `ΔE_TNO`.
//! - **the limit**: a run whose blocks would pass it is an error.

use fb_dlpno_ccsd::energy::dlpno_ccsd;
use fb_dlpno_ccsdt::energy::{Energy, Limits, TERMS, correlate, dlpno_ccsdt};
use fb_dlpno_ccsdt::goldens;
use fb_dlpno_ccsdt::thresholds::CcsdtThresholds;
use fb_dlpno_mp2::energy::orbitals;

/// Zero thresholds against the golden, hartree.
const EQUALITY_BAR: f64 = 1e-8;

/// No triples against `dlpno_ccsd`, hartree.
const CCSD_BAR: f64 = 1e-10;

/// The separated dimer's gap against the canonical one, hartree.
const GAP_BAR: f64 = 1e-7;

const RECOVERY_FLOOR: f64 = 0.997;
const RECOVERY_CEILING: f64 = 1.001;

fn run(name: &str, thresholds: &CcsdtThresholds) -> (Energy, f64) {
    let golden = goldens::load(name).unwrap().e_corr;
    let e = dlpno_ccsdt(&goldens::molecule(name).unwrap(), thresholds).unwrap();
    report(name, &e, golden);
    let left_out: f64 = e.triples.iter().map(|t| t.accurate - t.iterated).sum();
    assert!((left_out - e.delta_e_tno).abs() < 1e-14, "{name}: ΔE_TNO");
    (e, golden)
}

fn report(name: &str, e: &Energy, golden: f64) {
    let (t, s) = (&e.timings, &e.timings.steps);
    eprintln!(
        "{name}: E {:.11}, golden {golden:.11}, Δ {:.3e}, recovery {:.4}%\n  \
         strong {:.10}, weak {:.3e}, ΔE_PNO {:.3e}, ΔE_crude {:.3e}, ΔE_DIP {:.3e}, \
         ΔE_TNO {:.3e}, ΔE_screened {:.3e}\n  E(CCSD) {:.10}, E(T0) {:.6e}\n  \
         triples: {} strong ({:.1} TNOs), {} weak ({:.1}), {} empty, {} dropped; \
         {} iterations, residuals {:.1e} {:.1e}",
        e.correlation(),
        e.correlation() - golden,
        100.0 * e.correlation() / golden,
        e.e_strong,
        e.e_weak,
        e.delta_e_pno,
        e.delta_e_crude,
        e.delta_e_dip,
        e.delta_e_tno,
        e.delta_e_screened,
        e.ccsd.correlation(),
        e.e_t0,
        e.count(true),
        e.mean_tnos(true),
        e.count(false),
        e.mean_tnos(false),
        e.triples.iter().filter(|t| t.tnos == 0).count(),
        e.triples_dropped,
        e.iterations,
        e.residual[0],
        e.residual[1],
    );
    eprintln!(
        "  wall (s): ccsd {:.2} | t0 {:.2}, blocks {:.2}, iterations {:.2}: \
         singles and doubles {:.2}, pairs {:.2}, intermediates {:.2}, triples {:.2}, update {:.2}",
        e.ccsd.timings.total().as_secs_f64(),
        t.t0.as_secs_f64(),
        t.blocks.as_secs_f64(),
        t.iterations.as_secs_f64(),
        s.singles_doubles.as_secs_f64(),
        s.pairs.as_secs_f64(),
        s.intermediates.as_secs_f64(),
        s.triples.as_secs_f64(),
        s.update.as_secs_f64(),
    );
    let terms = TERMS.iter().zip(&s.terms);
    let terms: Vec<_> = terms
        .map(|(name, time)| format!("{name} {:.2}", time.as_secs_f64()))
        .collect();
    let mb = |x: usize| x as f64 / 1e6;
    eprintln!(
        "  threads (s): {}\n  MB: blocks {:.1}, metrics {:.1}, t3 {:.1}, history {:.1}",
        terms.join(", "),
        mb(e.storage.blocks),
        mb(e.storage.metrics),
        mb(e.storage.t3),
        mb(e.storage.history),
    );
}

fn zero_thresholds_equal_canonical(name: &str) {
    let (e, golden) = run(name, &CcsdtThresholds::zero());
    assert_eq!(e.triples_dropped, 0, "{name}");
    let parts = [e.e_weak, e.delta_e_crude, e.delta_e_dip, e.delta_e_screened];
    assert_eq!(parts, [0.0; 4], "{name}");
    for (part, value) in [("ΔE_PNO", e.delta_e_pno), ("ΔE_TNO", e.delta_e_tno)] {
        assert!(value.abs() < 1e-12, "{name}: {part} {value:e}");
    }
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
fn without_triples_it_is_ccsd() {
    let thresholds = CcsdtThresholds {
        t_cut_triples: f64::INFINITY,
        ..CcsdtThresholds::default()
    };
    let molecule = goldens::molecule("h2o_dimer").unwrap();
    let e = dlpno_ccsdt(&molecule, &thresholds).unwrap();
    assert!(e.triples.is_empty() && e.triples_dropped > 0);
    let ccsd = dlpno_ccsd(&molecule, &thresholds.ccsd).unwrap();
    let error = (e.correlation() - e.delta_e_screened - ccsd.correlation()).abs();
    eprintln!("no triples: |Δ| {error:.2e}, bar {CCSD_BAR:.0e}");
    assert!(error < CCSD_BAR, "|Δ| {error:e}, bar {CCSD_BAR:e}");
}

#[test]
fn a_triple_without_tnos_is_skipped() {
    let thresholds = CcsdtThresholds {
        tno_weak_scale: 1e10,
        ..CcsdtThresholds::default()
    };
    let (e, _) = run("h2o", &thresholds);
    assert!(e.count(false) > 0 && e.count(true) > 0);
    for t in &e.triples {
        assert_eq!(t.tnos == 0, !t.strong, "{:?}", t.lmos);
    }
    let weak = e.triples.iter().filter(|t| !t.strong);
    let weak: f64 = weak.map(|t| t.accurate).sum();
    assert!((weak - e.delta_e_tno).abs() < 1e-12, "{weak:e}");
}

#[test]
fn defaults_recover_propane() {
    let (e, golden) = run("propane", &CcsdtThresholds::default());
    let recovery = e.correlation() / golden;
    assert!(
        (RECOVERY_FLOOR..=RECOVERY_CEILING).contains(&recovery),
        "propane: recovery {:.4}%, bar [{:.1}%, {:.1}%]",
        100.0 * recovery,
        100.0 * RECOVERY_FLOOR,
        100.0 * RECOVERY_CEILING
    );
}

#[test]
fn the_separated_dimer_has_the_canonical_gap() {
    let defaults = CcsdtThresholds::default();
    let (monomer, golden_monomer) = run("h2o", &defaults);
    let (dimer, golden_dimer) = run("h2o_dimer_60", &defaults);
    let gap = dimer.correlation() - 2.0 * monomer.correlation();
    let canonical = golden_dimer - 2.0 * golden_monomer;
    let error = (gap - canonical).abs();
    eprintln!("dimer_60: gap {gap:.4e}, canonical {canonical:.4e}, |Δ| {error:.2e}");
    assert!(error < GAP_BAR, "|Δ| {error:e}, bar {GAP_BAR:e}");
}

#[test]
fn a_run_past_the_limit_names_the_issue() {
    let orbitals = orbitals(&goldens::molecule("h2o").unwrap()).unwrap();
    let limits = Limits { blocks: 1000 };
    let error = correlate(&orbitals, &CcsdtThresholds::default(), &limits).unwrap_err();
    assert!(error.to_string().contains("#6255"), "{error}");
}
