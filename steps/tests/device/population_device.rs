//! The `population` step on a card (tier 4), each case its SCF loaded
//! from its run directory under `tests/data/runs` (`common::loaded`),
//! converged there to a commutator of 1e-10, but the round trip's, which
//! runs its chain to write its files.
//!
//! **The open shells' charges**: H₂O⁺ (a doublet) and CH₂ (a triplet)
//! against `tests/data/localization_rohf.json`'s `iao_charges`, PySCF's
//! over MINAO of the same SCF, at the C++ step's bar, 1e-7: the charges
//! are linear in the density, which the fixtures' commutator 1e-10 and
//! PySCF's `conv_tol_grad` 1e-9 move by less.
//!
//! **High-spin [FeCl₆]³⁻** at the probe's point: each atom's α and β
//! populations and spin population against `tests/data/fecl6_rohf.json`
//! at its `population_bar`, which `fecl6_rohf_reference.py` writes beside
//! them (`m r / Δ`, its docstring's analysis); the charges summed to the
//! molecule's −3 and the spin populations to its five unpaired electrons
//! within 1e-10, the round-off of 69 × 68 squares.
//!
//! **The round trip** through `common::round_trip` on H₂O⁺: everything
//! the loaded `Output` holds is `population.json`'s, serde_json writing
//! each double in its shortest round-trip form and reading it back
//! exactly, so bitwise.

use crate::common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{PopulationStep, run};
use serde_json::Value;

/// The C++ step's bar on the IAO charges.
const CHARGE_BAR: f64 = 1e-7;

/// The round-off bar on the sums over the atoms.
const SUM_BAR: f64 = 1e-10;

/// A JSON file of `tests/data`.
fn data(file: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(common::data(file)).unwrap()).unwrap()
}

/// The doubles of `v`.
fn floats(v: &Value) -> Vec<f64> {
    (v.as_array().unwrap().iter())
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// The populations' run of the fixture `case`, read by `read`.
fn populations<T>(case: &str, read: impl Fn(&fb_steps::PopulationOutput) -> T) -> T {
    let run = run(common::loaded(case, "[scf.population]\n"), Backing::Real).expect("the run");
    read(&run.plan.output(PopulationStep))
}

/// H₂O⁺'s and CH₂'s IAO charges against PySCF's at the C++ bar, then
/// [FeCl₆]³⁻'s populations at its reference's bar and its sums at
/// round-off: the step's one chain run, over each fixture. Catches β
/// taken over the wrong columns (the singly occupied block counted twice
/// or not at all), a charge off `Z − α − β`, the IAOs built over fewer
/// than every occupied column (the singly occupied d shell lost from α),
/// and the spins' signs. Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_populations_match_pyscf() {
    the_open_shells_charges_match();
    the_iron_complexs_populations_match();
}

/// The open shells' half of [`the_populations_match_pyscf`].
fn the_open_shells_charges_match() {
    let reference = data("localization_rohf.json");
    for case in reference["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let want = floats(&case["iao_charges"]);
        let charges = populations(name, |out| out.charges().to_vec());
        let miss = common::max_abs_difference(&charges, &want);
        println!("{name}: IAO charges {charges:?}, |dq| {miss:.1e}");
        assert!(
            miss <= CHARGE_BAR,
            "{name}: charges {charges:?} vs {want:?}"
        );
    }
}

/// The iron complex's half of [`the_populations_match_pyscf`].
fn the_iron_complexs_populations_match() {
    let reference = data("fecl6_rohf.json");
    let bar = reference["population_bar"].as_f64().unwrap();
    let _card = common::hold_the_card();
    let [alpha, beta, charges, spin] = populations("fecl6_ccpvdz_accd", |out| {
        [
            out.alpha_populations().to_vec(),
            out.beta_populations().to_vec(),
            out.charges().to_vec(),
            out.spin_populations().to_vec(),
        ]
    });
    for (key, ours) in [
        ("alpha_populations", &alpha),
        ("beta_populations", &beta),
        ("spin_populations", &spin),
    ] {
        let want = floats(&reference[key]);
        let miss = common::max_abs_difference(ours, &want);
        println!("fecl6: {key} {ours:?}, |d| {miss:.1e}, bar {bar:.1e}");
        assert!(miss <= bar, "{key}: {ours:?} vs {want:?}");
    }
    let (q, s) = (charges.iter().sum::<f64>(), spin.iter().sum::<f64>());
    println!("fecl6: sum of charges {q:.12}, of spin populations {s:.12}");
    assert!((q + 3.0).abs() <= SUM_BAR, "the charges sum to {q}");
    assert!(
        (s - 5.0).abs() <= SUM_BAR,
        "the spin populations sum to {s}"
    );
}

/// H₂O⁺'s populations written, then loaded: the loaded `Output` the run's
/// bitwise, array for array. Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, which runs the chain to write its files.
fn the_population_files_round_trip() {
    let text = concat!(
        "[molecule]\nxyz = \"../../steps/tests/data/runs/h2o_cation_ccpvdz.xyz\"\n",
        "charge = 1\nmultiplicity = 2\n[basis]\nname = \"cc-pvdz\"\n",
        "[eri]\naux_basis = \"cc-pvdz-jkfit\"\n[resources]\nnan_fill = true\n",
        "[scf.population]\n",
    );
    let (ran, loaded) = common::round_trip::<PopulationStep>(
        text,
        Backing::Real,
        "population_files_device",
        &["population.json"],
    );
    let (a, b) = (
        ran.plan.output(PopulationStep),
        loaded.plan.output(PopulationStep),
    );
    let bits = |x: &[f64]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for (name, x, y) in [
        ("alpha", a.alpha_populations(), b.alpha_populations()),
        ("beta", a.beta_populations(), b.beta_populations()),
        ("charges", a.charges(), b.charges()),
        ("spin", a.spin_populations(), b.spin_populations()),
    ] {
        assert_eq!(bits(x), bits(y), "the loaded {name}");
    }
    assert_eq!(a.charges().len(), ran.plan.bus().shared().dims.n_atom);
}
