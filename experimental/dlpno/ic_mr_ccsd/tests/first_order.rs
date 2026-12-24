//! The first-order amplitudes and the region (#6322):
//!
//! - **at zero thresholds** the energy of each class is the dense one,
//!   `reference/dense.py`'s over the same LMOs, and the raw amplitudes and
//!   residual have it too;
//! - **the region** of `hexene` at three thresholds is nested, and at the
//!   default as large as `butene`'s; what is in it and `ΔE_active` add up to
//!   the energy with every LMO in it;
//! - **the prescreen** drops no LMO of `hexene` that matters, held to the
//!   computed energies;
//! - an empty region is an error, and without active orbitals there is none.

use fb_dlpno_ic_mr_ccsd::basis::Metric;
use fb_dlpno_ic_mr_ccsd::first_order::{FirstOrder, PairEnergy};
use fb_dlpno_ic_mr_ccsd::goldens::{Reference, dense, load};
use fb_dlpno_ic_mr_ccsd::plan::{self, Class, Plan};
use fb_dlpno_ic_mr_ccsd::reference::Casscf;
use fb_dlpno_ic_mr_ccsd::region::Regions;
use fb_dlpno_ic_mr_ccsd::thresholds::MrThresholds;

/// A class's energy against the dense one, hartree.
const DENSE_BAR: f64 = 1e-9;
/// Sums over the same numbers, hartree.
const SUM_BAR: f64 = 1e-12;

struct Case {
    golden: Reference,
    casscf: Casscf,
    plan: Plan,
}

impl Case {
    fn new(name: &str) -> Case {
        let golden = load(name).unwrap();
        Case {
            casscf: Casscf::new(&golden).unwrap(),
            plan: plan::committed().unwrap(),
            golden,
        }
    }

    /// One a threshold `t_cut_active`, the others `thresholds`'.
    fn at(&self, thresholds: MrThresholds, cuts: &[f64]) -> Vec<FirstOrder> {
        let (casscf, molecule) = (&self.casscf, &self.golden.molecule.molecule);
        let basis = Metric::new(&self.plan, &casscf.space)
            .basis(&casscf.ci, &casscf.active_fock(), thresholds.eta)
            .unwrap();
        let regions = Regions::new(casscf, molecule, &thresholds.ccsd.mp2).unwrap();
        let run = |&t_cut_active: &f64| {
            let thresholds = MrThresholds {
                t_cut_active,
                ..thresholds
            };
            FirstOrder::new(&self.plan, &regions, &basis, &thresholds).unwrap()
        };
        cuts.iter().map(run).collect()
    }
}

fn total(x: &FirstOrder) -> f64 {
    x.energies().values().sum()
}

#[test]
fn at_zero_thresholds_the_energies_are_the_dense_ones() {
    for name in ["h2o_sym", "ethylene_90"] {
        let case = Case::new(name);
        let made = case.at(MrThresholds::zero(), &[0.0]).remove(0);
        let every: Vec<usize> = (0..case.golden.n_core).collect();
        assert_eq!(made.region, every, "{name}");
        assert_eq!(made.delta_e_active, 0.0, "{name}");

        let golden = &dense(name).unwrap()["first_order"];
        let energies = made.energies();
        for class in Class::ALL.into_iter().filter(|x| *x != Class::Sijrs) {
            let (here, there) = (energies[&class], golden[class.name()].as_f64().unwrap());
            println!(
                "{name:12} {:5} {here:.12} {:.1e}",
                class.name(),
                here - there
            );
            assert!((here - there).abs() < DENSE_BAR, "{name}, {}", class.name());
        }
        for part in &made.parts {
            let pairs = part
                .amplitudes
                .iter()
                .flatten()
                .zip(part.residual.iter().flatten());
            let raw: f64 = pairs.map(|(t, r)| t * r).sum();
            assert!(
                (raw - part.energy()).abs() < SUM_BAR,
                "{name}, {:?}",
                part.key
            );
        }
    }
}

#[test]
fn the_region_stops_growing_and_the_prescreen_drops_nothing() {
    let cuts = [0.0, 1e-5, 1e-4, 1e-3];
    let hexene = Case::new("hexene").at(MrThresholds::default(), &cuts);
    let butene = Case::new("butene").at(MrThresholds::default(), &[1e-4]);
    let sizes: Vec<usize> = hexene.iter().map(|x| x.region.len()).collect();
    println!("hexene {sizes:?}, butene {}", butene[0].region.len());
    for (large, small) in hexene.iter().zip(&hexene[1..]) {
        assert!(small.region.iter().all(|i| large.region.contains(i)));
    }
    assert!(sizes.is_sorted_by(|a, b| a > b), "{sizes:?}");
    assert!(sizes[2].abs_diff(butene[0].region.len()) <= 1);

    let whole = &hexene[0];
    let mut estimated = 0;
    for (x, cut) in hexene.iter().zip(cuts).skip(1) {
        // What the pairs of an LMO that is not computed would have added.
        let mut unseen = 0.0;
        for (i, energy) in x.pair_energies.iter().enumerate() {
            let PairEnergy::Computed(exact) = whole.pair_energies[i] else {
                panic!("LMO {i} is not computed at t_cut_active = 0");
            };
            match *energy {
                PairEnergy::Computed(energy) => assert_eq!(energy, exact, "{cut:e}, LMO {i}"),
                PairEnergy::Estimated(energy) => {
                    let pairs = whole
                        .parts
                        .iter()
                        .filter(|part| part.lmos.contains(&i) && part.key.family().cores() == 2);
                    let pairs: f64 = pairs.map(|part| part.energy()).sum();
                    println!("{cut:e}, LMO {i}: {energy:.2e} for {exact:.2e}, pairs {pairs:.1e}");
                    assert!(exact.abs() < 0.1 * cut && pairs.abs() < 0.1 * cut);
                    assert!((energy / exact - 1.0).abs() < 0.5);
                    unseen += (energy - exact).abs() + pairs.abs();
                    estimated += 1;
                }
            }
        }
        let error = total(x) + x.delta_e_active - total(whole);
        println!(
            "{cut:e}: ΔE_active {:.3e}, off {error:.1e}",
            x.delta_e_active
        );
        assert!(error.abs() < SUM_BAR + unseen, "{cut:e}: {error:e}");
    }
    assert!(estimated > 0, "no LMO was prescreened");
}

#[test]
fn an_empty_region_is_refused() {
    let case = Case::new("h2o_sym");
    let casscf = &case.casscf;
    let thresholds = MrThresholds {
        t_cut_active: 1.0,
        ..MrThresholds::default()
    };
    let basis = Metric::new(&case.plan, &casscf.space)
        .basis(&casscf.ci, &casscf.active_fock(), thresholds.eta)
        .unwrap();
    let molecule = &case.golden.molecule.molecule;
    let regions = Regions::new(casscf, molecule, &thresholds.ccsd.mp2).unwrap();
    let error = FirstOrder::new(&case.plan, &regions, &basis, &thresholds).unwrap_err();
    assert!(error.to_string().contains("t_cut_active"), "{error}");
}

#[test]
fn without_active_orbitals_there_is_nothing() {
    let made = Case::new("h2o_cas00")
        .at(MrThresholds::default(), &[1e-4])
        .remove(0);
    assert!(made.region.is_empty() && made.parts.is_empty());
    assert_eq!(made.delta_e_active, 0.0);
}
