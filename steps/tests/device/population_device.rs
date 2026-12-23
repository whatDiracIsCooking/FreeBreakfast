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
//! **Fe's d block** at the same point, `d_block_atoms = [0]`: its ten
//! eigenvalues against the reference's `fe_d_block` at its
//! `eigenvalue_bar` (`5 r / Δ`, the same docstring's), compared sorted,
//! which the d shell's functions' order and sign cannot move; and Knizia
//! 2013's Table 2 integer count exactly, five α and no β above 0.8,
//! oxidation state +3. **Zn's**, a closed shell's (`znh2_ccpvtz_accd`):
//! its α eigenvalues β's bitwise, one gemm's operands, and every one
//! above 0.8, Zn²⁺'s d¹⁰, so oxidation state +2.
//!
//! **The round trip** through `common::round_trip` on H₂O⁺, then on
//! [FeCl₆]³⁻ with its d block: everything the loaded `Output` holds is
//! `population.json`'s, serde_json writing each double in its shortest
//! round-trip form and reading it back exactly, so bitwise.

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
///
/// Slow (`docs/testing.md`, "Slow cases"): four runs, three over the iron
/// complex's and the zinc hydride's larger sets, so the nightly runs it;
/// `the_population_files_round_trip` is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_populations_match_pyscf() {
    if common::fast_tests() {
        return;
    }
    the_open_shells_charges_match();
    the_iron_complexs_populations_match();
    the_iron_d_block_matches();
    the_zinc_d_block_is_closed();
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
        assert!(out.d_blocks().is_empty(), "no d_block_atoms, no d block");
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

/// The iron complex's d block, a half of [`the_populations_match_pyscf`].
fn the_iron_d_block_matches() {
    let reference = data("fecl6_rohf.json");
    let bar = reference["eigenvalue_bar"].as_f64().unwrap();
    let config = common::loaded(
        "fecl6_ccpvdz_accd",
        "[scf.population]\nd_block_atoms = [0]\n",
    );
    let run = run(config, Backing::Real).expect("the run");
    let out = run.plan.output(PopulationStep);
    let [fe] = out.d_blocks() else {
        panic!("one d block: {:?}", out.d_blocks());
    };
    println!("fecl6: Fe's d block {fe:?}");
    for (key, ours) in [
        ("alpha", fe.alpha_occupations),
        ("beta", fe.beta_occupations),
    ] {
        let mut want = floats(&reference["fe_d_block"][key]);
        want.sort_by(f64::total_cmp);
        let miss = common::max_abs_difference(&ours, &want);
        println!("fecl6: {key} d occupations |d| {miss:.1e}, bar {bar:.1e}");
        assert!(miss <= bar, "{key}: {ours:?} vs {want:?}");
    }
    let counts = (
        fe.alpha_count,
        fe.beta_count,
        fe.d_count,
        fe.oxidation_state,
    );
    assert_eq!(
        (fe.atom, counts),
        (0, (5, 0, 5, 3)),
        "Knizia 2013's Table 2"
    );
}

/// The zinc hydride's closed-shell d block, a half of
/// [`the_populations_match_pyscf`].
fn the_zinc_d_block_is_closed() {
    let config = common::loaded(
        "znh2_ccpvtz_accd",
        "[scf.population]\nd_block_atoms = [0]\n",
    );
    let run = run(config, Backing::Real).expect("the run");
    let out = run.plan.output(PopulationStep);
    let [zn] = out.d_blocks() else {
        panic!("one d block: {:?}", out.d_blocks());
    };
    println!("znh2: Zn's d block {zn:?}");
    let bits = |w: [f64; 5]| w.map(f64::to_bits);
    assert_eq!(bits(zn.alpha_occupations), bits(zn.beta_occupations));
    assert!(zn.alpha_occupations.iter().all(|&w| w > 0.8), "{zn:?}");
    assert_eq!((zn.d_count, zn.oxidation_state), (10, 2), "{zn:?}");
}

/// H₂O⁺'s populations written, then loaded: the loaded `Output` the run's
/// bitwise, array for array; its `population.json` holding the default
/// `d_threshold` and no d block. Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, which runs the chain to write its files.
fn the_population_files_round_trip() {
    let water = concat!(
        "[molecule]\nxyz = \"../../steps/tests/data/runs/h2o_cation_ccpvdz.xyz\"\n",
        "charge = 1\nmultiplicity = 2\n[basis]\nname = \"cc-pvdz\"\n",
        "[eri]\naux_basis = \"cc-pvdz-jkfit\"\n[resources]\nnan_fill = true\n",
        "[scf.population]\n",
    );
    let record = round_trip(water, "population_files_device");
    assert_eq!(record["d_threshold"].as_f64(), Some(0.8), "{record}");
    let blocks = record["d_blocks"].as_array().map(Vec::len);
    assert_eq!(blocks, Some(0), "{record}");
}

/// [FeCl₆]³⁻'s populations with Fe's d block written, then loaded: the
/// loaded `Output` the run's bitwise, array for array and d block for d
/// block. Needs a GPU.
///
/// Slow (`docs/testing.md`, "Slow cases"): a sextet iron complex's SCF;
/// `the_population_files_round_trip` is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, which runs the chain to write its files.
fn the_iron_d_block_population_files_round_trip() {
    if common::fast_tests() {
        return;
    }
    let iron = concat!(
        "[molecule]\nxyz = \"../../steps/tests/data/runs/fecl6_ccpvdz_accd.xyz\"\n",
        "charge = -3\nmultiplicity = 6\n[basis]\nname = \"cc-pvdz\"\n",
        "[eri]\naux_basis = \"cc-pvdz-accd-6-6\"\n[scf]\nmax_iterations = 300\n",
        "[resources]\nnan_fill = true\n[scf.population]\nd_block_atoms = [0]\n",
    );
    let record = round_trip(iron, "population_d_block_files_device");
    assert_eq!(record["d_blocks"][0]["oxidation_state"], 3, "{record}");
}

/// The round trip of `text` under `name`, its loaded `Output` the run's
/// bitwise; the written `population.json`.
fn round_trip(text: &str, name: &str) -> Value {
    let (ran, loaded) =
        common::round_trip::<PopulationStep>(text, Backing::Real, name, &["population.json"]);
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
    let blocks = |out: &fb_steps::PopulationOutput| {
        (out.d_blocks().iter())
            .map(|d| {
                let w = [d.alpha_occupations, d.beta_occupations].concat();
                let counts = (d.alpha_count, d.beta_count, d.d_count, d.oxidation_state);
                (d.atom, bits(&w), counts)
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(blocks(&a), blocks(&b), "the loaded d blocks");
    let dir = ran
        .plan
        .bus()
        .shared()
        .config
        .output
        .clone()
        .expect("the run's output");
    serde_json::from_str(&std::fs::read_to_string(dir.join("population.json")).unwrap()).unwrap()
}
