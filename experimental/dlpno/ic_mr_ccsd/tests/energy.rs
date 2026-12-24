//! The pipeline end to end (#6327) against `reference/dense.py`, the same
//! method without a local cut:
//!
//! - **zero thresholds** on `h2o_sym`, `h2o_str` and `ethylene_90`: the
//!   relaxed energy to [`DENSE_BAR`], the two solvers' tolerance, equal kept
//!   counts, the first-order energies, and no correction;
//! - **a cutoff near zero** on `h2o_sym` and `h2o_str`: the same energy;
//! - **no active orbitals**, `h2o_cas00`: `fb_dlpno_ccsd`'s own pipeline, its
//!   DF-RHF and all, at zero thresholds and at the defaults;
//! - **ethylene and water 60 bohr apart** at the defaults, less each alone:
//!   the dense method's same difference;
//! - **`butadiene`** at the defaults: the share of the dense correlation
//!   energy. The band is an estimate (`notes/energy.md`).

use fb_dlpno_ccsd::energy::dlpno_ccsd;
use fb_dlpno_ic_mr_ccsd::energy::{Energy, dlpno_ic_mr_ccsd};
use fb_dlpno_ic_mr_ccsd::goldens::{dense, load};
use fb_dlpno_ic_mr_ccsd::plan::Class;
use fb_dlpno_ic_mr_ccsd::thresholds::MrThresholds;

/// Zero thresholds against the dense energy, hartree.
const DENSE_BAR: f64 = 1e-8;
/// Without active orbitals against `dlpno_ccsd`'s, hartree.
const CLOSED_BAR: f64 = 1e-9;
/// The separated molecules' difference against the dense one, hartree.
const GAP_BAR: f64 = 1e-7;
/// The first-order energies of a class against the dense ones, hartree.
const FIRST_BAR: f64 = 1e-9;
/// A correction of a cut that is off, hartree.
const NO_CUT: f64 = 1e-12;
/// The share of the dense correlation energy at the defaults.
const RECOVERY: std::ops::RangeInclusive<f64> = 0.997..=1.001;

fn run(name: &str, thresholds: &MrThresholds) -> (Energy, f64) {
    let e = dlpno_ic_mr_ccsd(&load(name).unwrap(), thresholds).unwrap();
    let golden = dense(name).unwrap()["relaxed"]["energy"].as_f64().unwrap();
    report(name, &e, golden);
    let c = &e.counts;
    assert_eq!(
        c.strong + c.weak + c.dropped + c.prescreened,
        c.lmos * (c.lmos + 1) / 2,
        "{name}: a pair is in no class"
    );
    let sum: f64 = e.delta_e_pno.values().sum();
    assert_eq!(sum, e.parts.corrections.delta_e_pno, "{name}: ΔE_PNO");
    (e, golden)
}

fn report(name: &str, e: &Energy, golden: f64) {
    let (p, c, t) = (&e.parts, &e.counts, &e.timings);
    println!(
        "{name}: E {:.10}, {:+.3e} off the dense, E_corr {:.10} ({:.4}%), E(first order) {:.10}\n  \
         E_ref {:.10}, E_CCSD {:.10}, E_active {:.10}\n  {:?}\n  ΔE_PNO {:?}\n  first order {:?}",
        p.total(),
        p.total() - golden,
        p.correlation(),
        100.0 * p.correlation() / (golden - p.e_ref),
        e.first_order_sum(),
        p.e_ref,
        p.e_ccsd,
        p.e_active,
        p.corrections,
        e.delta_e_pno,
        e.first_order,
    );
    println!(
        "  pairs {} strong, {} weak, {} dropped, {} prescreened; {} of {} LMOs in the region, \
         {} virtuals, {} fitting functions",
        c.strong,
        c.weak,
        c.dropped,
        c.prescreened,
        e.region.len(),
        c.lmos,
        c.region_virtuals,
        c.region_aux
    );
    for (space, x) in &c.spaces {
        println!(
            "    {space:14} {:3} of {:5.1} ({} to {})",
            x.count, x.mean, x.least, x.most
        );
    }
    for (class, x) in &c.kept {
        println!(
            "    {:6} {:6} kept, the cut between {:.2e} and {:.2e}",
            class.name(),
            x.count,
            x.below.unwrap_or(f64::NAN),
            x.above.unwrap_or(f64::NAN)
        );
    }
    println!(
        "  ⟨c|c⁰⟩ {:.8}, {} updates in {} macro-iterations, {} evaluations, residual {:.1e}\n  \
         {:.2?} in all, {t:.2?}\n  {:?}",
        e.overlap,
        e.iterations,
        e.macros.len(),
        e.evaluations,
        e.residual,
        t.total(),
        e.storage
    );
}

#[test]
fn zero_thresholds_are_the_dense_method() {
    for name in ["h2o_sym", "h2o_str", "ethylene_90"] {
        let (e, golden) = run(name, &MrThresholds::zero());
        let off = e.parts.total() - golden;
        assert!(off.abs() < DENSE_BAR, "{name}: {off:e} hartree");
        let golden = dense(name).unwrap();
        for class in Class::ALL {
            let kept = e.counts.kept.get(&class).map_or(0, |x| x.count);
            let want = golden["relaxed"]["kept"][class.name()].as_u64().unwrap();
            assert_eq!(kept as u64, want, "{name}: {class:?} kept");
            let first = e.first_order.get(&class).copied().unwrap_or(0.0);
            let off = first - golden["first_order"][class.name()].as_f64().unwrap();
            assert!(
                off.abs() < FIRST_BAR,
                "{name}: {class:?}'s first order {off:e}"
            );
        }
        assert!(e.parts.corrections.sum().abs() < NO_CUT, "{name}");
        assert_eq!(e.region.len(), e.counts.lmos, "{name}");
        assert_eq!(e.counts.strong, e.counts.lmos * (e.counts.lmos + 1) / 2);
        let off = e.overlap - golden["relaxed"]["overlap"].as_f64().unwrap();
        assert!(off.abs() < 1e-8, "{name}: ⟨c|c⁰⟩ {off:e}");
    }
}

/// The energy has to go to the dense one with the cutoff, not only be it at
/// zero. At 1e-14 every space of these two is its whole domain, so nothing is
/// cut and the bar is that of zero thresholds (`notes/spaces.md`).
#[test]
fn a_cutoff_near_zero_is_near_the_dense_method() {
    let mut thresholds = MrThresholds::zero();
    thresholds.ccsd.mp2.t_cut_pno = 1e-14;
    for name in ["h2o_sym", "h2o_str"] {
        let (e, golden) = run(name, &thresholds);
        for (space, sizes) in &e.counts.spaces {
            let whole = sizes.count == 0 || sizes.least == e.counts.region_virtuals;
            assert!(whole, "{name}: {space} is {sizes:?}");
        }
        let off = e.parts.total() - golden;
        println!("{name}: {off:+.1e} hartree off the dense energy at 1e-14");
        assert!(off.abs() < DENSE_BAR, "{name}: {off:e} hartree");
    }
}

#[test]
fn without_active_orbitals_it_is_dlpno_ccsd() {
    let molecule = load("h2o_cas00").unwrap().molecule;
    for thresholds in [MrThresholds::zero(), MrThresholds::default()] {
        let (e, _) = run("h2o_cas00", &thresholds);
        let ccsd = dlpno_ccsd(&molecule, &thresholds.ccsd).unwrap();
        let off = e.parts.correlation() - ccsd.correlation();
        println!("h2o_cas00: {off:+.2e} hartree off dlpno_ccsd's");
        assert!(off.abs() < CLOSED_BAR, "{off:e} hartree");
        assert_eq!(e.counts.strong, ccsd.count(true));
    }
}

#[test]
fn far_molecules_have_the_dense_difference() {
    let defaults = MrThresholds::default();
    let [both, ethylene, water] =
        ["ethylene_h2o_60", "ethylene", "h2o_cas00"].map(|name| run(name, &defaults));
    let gap = both.0.parts.total() - ethylene.0.parts.total() - water.0.parts.total();
    let want = both.1 - ethylene.1 - water.1;
    let off = gap - want;
    println!("ethylene and water: {gap:.4e} hartree, the dense {want:.4e}, {off:+.2e} apart");
    assert!(off.abs() < GAP_BAR, "{off:e} hartree");
    assert_eq!(both.0.region.len(), ethylene.0.region.len());
}

#[test]
fn the_defaults_recover_butadiene() {
    let (e, golden) = run("butadiene", &MrThresholds::default());
    let recovery = e.parts.correlation() / (golden - e.parts.e_ref);
    assert!(
        RECOVERY.contains(&recovery),
        "{:.4}% recovered",
        100.0 * recovery
    );
}
