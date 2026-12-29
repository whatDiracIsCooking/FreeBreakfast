//! The end-to-end level (`docs/testing.md`, "Levels"): every config of
//! `examples/` run through the `free-breakfast` binary, its products
//! read back; and the binary's refusals and a failed run, each its kind's
//! exit code and `completed: 1 errors`, with no panic.
//!
//! The push gate runs two examples, [`rhf_example`], the binary end to end
//! through the DF-RHF's chain, and [`qd_nevpt2_dw_nac_example`], the
//! dynamically weighted CASSCF's and QD-NEVPT2's response and coupling
//! chains, beside the refusals and the binary's other cases; every other
//! example is a slow case, the nightly's
//! (`docs/testing.md`, "Slow cases"), each naming its fast
//! representative, the device case that holds its chain's numbers.
//!
//! Each example runs in a copy of `examples/`, a directory of its own
//! under cargo's `CARGO_TARGET_TMPDIR`, its products in the copy's
//! `fbf_output` (`docs/step_files.md`, "Config"), so no run writes into
//! the tree.
//!
//! **The bars, by analysis, one run, each the steps' own test's**, on
//! each case's doc comment. The DF-RHF's, which most cases hold their SCF
//! to: `|E - E_ref| <= 1e-9` hartree against `chain_device.rs`'s recorded
//! water energy, its bar and its analysis; `scf.json` writes E in its
//! shortest round-trip form, so the file adds nothing to the miss.

use crate::common;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use fb_core::error_handling::ErrorKind;

use common::{ENERGY_BAR, WATER_ENERGY, data, max_abs_difference};
use fb_core::primitives::max_abs;

/// The bar on S, relative to its largest element, against the first Rust
/// path's recorded S of the same water (`tests/data/old_path_h2o_s.npy`,
/// `recorded_device.rs`'s bar: the same integrals, a few ulps of the
/// largest).
const MATRIX_BAR: f64 = 1e-12;

/// The bar on an ROHF orbital energy, hartree (`rohf_device.rs`).
const EPSILON_BAR: f64 = 1e-6;

/// The most a Hessian's symmetrizing moves an element, a fraction of its
/// `asymmetry`, so the most its `terms` can sum away from `hessian.npy`
/// beside their reassociation. The step sums its terms into H, takes
/// `asymmetry = max |H_rc − H_cr|`, then sets each pair to its mean
/// (`fb_integrals_host::df_hessian::symmetrize`); each term is written as
/// summed, none symmetrized on its own, so the terms sum to the raw
/// `H_rc`, and `|H_rc − (H_rc + H_cr) / 2| = |H_rc − H_cr| / 2`, at most
/// half the asymmetry, which the pair that sets it reaches.
const PAIR_MEAN: f64 = 0.5;

/// The most a cubic's symmetrizing moves an element, a fraction of its
/// `asymmetry`, so the most its groups can sum away from `cubic.npy`
/// beside their reassociation. The step sums its groups into E, takes
/// the largest spread `hi − lo` within an orbit of the index
/// permutations, then sets each orbit to its six orderings' mean
/// (`fb_recipes::harmonic::cubic::symmetrize`); each group is written as
/// summed, none symmetrized on its own, so the groups sum to the raw
/// element v. The mean m of six values in `[lo, hi]`, v among them, is at
/// most `(5 hi + v) / 6`, so `m − v ≤ 5 (hi − v) / 6 ≤ 5 (hi − lo) / 6`,
/// and `v − m` likewise: five sixths, which three distinct indices reach
/// with v alone at one end. Two equal indices hold three values twice
/// each, two thirds; three, none.
const ORBIT_MEAN: f64 = 5.0 / 6.0;

/// Every config of `examples/`, by file name: [`the_examples_are_listed`]
/// fails on one missing here.
const EXAMPLES: [&str; 81] = [
    "overlap.toml",
    "guess.toml",
    "rhf.toml",
    "mixed.toml",
    "rohf.toml",
    "conventional_rhf.toml",
    "conventional_rohf.toml",
    "localization.toml",
    "population.toml",
    "stability.toml",
    "gradient.toml",
    "hessian.toml",
    "cubic.toml",
    "mp2.toml",
    "mp2_gradient.toml",
    "mp2_hessian.toml",
    "ccsd.toml",
    "ccsd_gradient.toml",
    "ccsd_hessian.toml",
    "eom_ccsd.toml",
    "eom_ccsd_properties.toml",
    "resources.toml",
    "two_gpus.toml",
    "multipoles.toml",
    "casci.toml",
    "casscf.toml",
    "casscf_sa.toml",
    "casscf_dw.toml",
    "casscf_gradient.toml",
    "casscf_sa_gradient.toml",
    "casscf_dw_gradient.toml",
    "casscf_nac.toml",
    "casscf_dw_nac.toml",
    "casscf_hessian.toml",
    "casscf_sa_hessian.toml",
    "casscf_dw_hessian.toml",
    "casscf_cubic.toml",
    "casscf_sa_cubic.toml",
    "casscf_sa_equal_cubic.toml",
    "casscf_dw_cubic.toml",
    "nevpt2.toml",
    "caspt2.toml",
    "caspt2_casci.toml",
    "xms_caspt2.toml",
    "xdw_caspt2_dw.toml",
    "caspt2_doublet.toml",
    "raspt2.toml",
    "xms_raspt2.toml",
    "nevpt2_gradient.toml",
    "nevpt2_casci.toml",
    "nevpt2_open_shell.toml",
    "qd_nevpt2.toml",
    "qd_nevpt2_dw.toml",
    "qd_nevpt2_gradient.toml",
    "qd_nevpt2_dw_gradient.toml",
    "qd_nevpt2_nac.toml",
    "qd_nevpt2_gradient_nac.toml",
    "qd_nevpt2_roots_nac.toml",
    "qd_nevpt2_dw_nac.toml",
    "qd_nevpt2_hessian.toml",
    "qd_nevpt2_dw_hessian.toml",
    "qd_nevpt2_uniform.toml",
    "qd_nevpt2_uniform_gradient.toml",
    "qd_nevpt2_uniform_nac.toml",
    "qd_nevpt2_uniform_hessian.toml",
    "qd_nevpt2_dw_uniform.toml",
    "nevpt2_hessian.toml",
    "nevpt2_cubic.toml",
    "nevpt2_pc_cubic.toml",
    "qd_nevpt2_cubic.toml",
    "qd_nevpt2_equal_cubic.toml",
    "qd_nevpt2_dw_cubic.toml",
    "qd_nevpt2_pc_cubic.toml",
    "qd_nevpt2_pc_dw_cubic.toml",
    "qd_nevpt2_pc_equal_cubic.toml",
    "rasci.toml",
    "rasscf.toml",
    "rasscf_sa.toml",
    "rasscf_dw.toml",
    "hexs_ground.toml",
    "hexs.toml",
];

/// `examples/<file>`.
fn example(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../examples")
        .join(file)
}

/// A fresh, empty working directory named `name`.
fn workdir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A fresh copy of `examples/`' files in a working directory named `name`.
fn examples_copy(name: &str) -> PathBuf {
    let cwd = workdir(name);
    for entry in std::fs::read_dir(example("")).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), cwd.join(entry.file_name())).unwrap();
    }
    cwd
}

/// `free-breakfast <config>` run in `cwd`, its output printed.
fn free_breakfast(cwd: &Path, config: &Path) -> Output {
    let out = Command::new(env!("CARGO_BIN_EXE_free-breakfast"))
        .arg(config)
        .current_dir(cwd)
        .output()
        .expect("free-breakfast starts");
    println!("{}", String::from_utf8_lossy(&out.stdout));
    eprintln!("{}", String::from_utf8_lossy(&out.stderr));
    out
}

/// The example `file` through the binary in a fresh copy of `examples/`
/// named `name`: [`ran_in`].
pub(crate) fn ran(name: &str, file: &str) -> PathBuf {
    let cwd = examples_copy(name);
    ran_in(name, &cwd, &cwd.join(file)).0
}

/// `config` through the binary in `cwd`: exit 0, no error logged, the
/// record written into `fbf_output` beside it, `budget.txt`'s unbudgeted
/// row the execute's heap growth, measured by the binary's allocation
/// record, and `timing.json`'s `cards` the runtime's names of the cards,
/// gpu0's among them (`fb_core_gpu::device::name`). Returns that
/// directory and the run's output.
fn ran_in(name: &str, cwd: &Path, config: &Path) -> (PathBuf, Output) {
    let out = free_breakfast(cwd, config);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "{name} exits 0");
    assert!(stdout.contains("completed: 0 errors"), "{name}: {stdout}");
    let dir = config.parent().unwrap().join("fbf_output");
    for file in ["budget.txt", "timing.json", "config.toml"] {
        assert!(dir.join(file).exists(), "{name}: {file} is written");
    }
    let table = std::fs::read_to_string(dir.join("budget.txt")).unwrap();
    assert!(
        table.contains("heap, unbudgeted: the last execute's peak growth"),
        "{name}: {table}"
    );
    let timing: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("timing.json")).unwrap()).unwrap();
    let cards: Vec<&str> = timing["cards"]
        .as_array()
        .unwrap_or_else(|| panic!("{name}: timing.json has no cards"))
        .iter()
        .map(|c| c.as_str().unwrap_or_default())
        .collect();
    let gpu0 = fb_core_gpu::device::name(0).unwrap();
    assert!(
        cards.iter().all(|c| !c.is_empty()) && cards.contains(&gpu0.as_str()),
        "{name}: timing.json's cards {cards:?}, and gpu0 is {gpu0}"
    );
    (dir, out)
}

/// The line of `out`'s stdout that times the overlap step.
fn overlap_line(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .find(|l| l.trim_start().starts_with("overlap ") && l.contains(" began "))
        .expect("the overlap's line of times")
        .to_owned()
}

/// The overlap example: S against the recorded S, at the bar, and nothing
/// of the SCF written; and stdout says the step `ran`.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `recorded_device.rs`' `waters_s_h_and_metric_match_the_old_paths` is its
/// fast representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn overlap_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let cwd = examples_copy("example_overlap");
    let (dir, out) = ran_in("example_overlap", &cwd, &cwd.join("overlap.toml"));
    let line = overlap_line(&out);
    assert!(line.contains(" ran ") && !line.contains("loaded"), "{line}");
    let s = fb_io::npy::read_npy(&dir.join("overlap.npy")).unwrap();
    let want = fb_io::npy::read_npy(&data("old_path_h2o_s.npy")).unwrap();
    assert_eq!(s.shape, want.shape, "the AO count");
    let largest = max_abs(&want.data);
    let worst = max_abs_difference(&s.data, &want.data);
    println!(
        "max |S - S_ref| = {worst:e}, bar {:e}",
        MATRIX_BAR * largest
    );
    assert!(largest > 0.1 && worst <= MATRIX_BAR * largest, "{worst:e}");
    assert!(!dir.join("scf.json").exists() && !dir.join("d.npy").exists());
}

/// stdout says of each step whether it ran or loaded: a config loading
/// the overlap example's water's recorded S as `input`, the step `loaded`,
/// its output holding the input's bytes (`docs/step_files.md`, "What is
/// written"); [`rhf_example`] holds the line of a step that `ran`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_binary_says_whether_a_step_ran_or_loaded() {
    let cwd = examples_copy("example_overlap_ran_or_loaded");
    let input = cwd.join("recorded");
    std::fs::create_dir(&input).unwrap();
    std::fs::copy(data("old_path_h2o_s.npy"), input.join("overlap.npy")).unwrap();

    let load = cwd.join("load.toml");
    std::fs::write(
        &load,
        "input = \"recorded\"\noutput = \"loaded\"\n\
         [molecule]\nxyz = \"water.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
         [overlap]\nload = true\n",
    )
    .unwrap();
    let out = free_breakfast(&cwd, &load);
    assert_eq!(out.status.code(), Some(0));
    let line = overlap_line(&out);
    assert!(line.contains(" loaded "), "{line}");
    assert_eq!(
        std::fs::read(cwd.join("loaded/overlap.npy")).unwrap(),
        std::fs::read(input.join("overlap.npy")).unwrap(),
        "the loaded step writes the input's bytes"
    );
}

/// The guess example: `guess.npy` `fb-stamps`' serial SAD density bitwise
/// (the same stamps placed in the same order); then a run loading it,
/// `[guess] load = true` with the first run's output as `input`, writes
/// the same bytes, since a `.npy` read and written back is its bytes.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `guess_device.rs`' `waters_loaded_guess_gives_the_same_energy` is its
/// fast representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn guess_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_guess", "guess.toml");
    let written = dir.join("guess.npy");
    let d = fb_io::npy::read_npy(&written).unwrap();
    let molecule = fb_io::xyz::read_xyz(&example("water.xyz"), 0, 1).unwrap();
    let basis = fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(&molecule)
        .unwrap();
    let want = fb_stamps::sad_density(
        &basis,
        molecule.atoms(),
        Some(fb_io::sad::builtin_sad_density),
    )
    .unwrap();
    let n = basis.nao_sphe() as usize;
    assert_eq!(d.shape, [n, n], "nao_sphe square");
    let differ = d
        .data
        .iter()
        .zip(&want)
        .filter(|(g, w)| g.to_bits() != w.to_bits())
        .count();
    println!("n_ao {n}, elements differing from the serial density: {differ}");
    assert_eq!(differ, 0, "guess.npy is the serial SAD density bitwise");
    assert!(!dir.join("overlap.npy").exists());

    let cwd = workdir("example_guess_input");
    std::fs::copy(example("water.xyz"), cwd.join("water.xyz")).unwrap();
    let loaded = cwd.join("load.toml");
    std::fs::write(
        &loaded,
        format!(
            "input = \"{}\"\n[molecule]\nxyz = \"water.xyz\"\n\
             [basis]\nname = \"cc-pvdz\"\n[guess]\nload = true\n",
            dir.display()
        ),
    )
    .unwrap();
    let (again, _) = ran_in("example_guess_loaded", &cwd, &loaded);
    assert!(
        std::fs::read(again.join("guess.npy")).unwrap() == std::fs::read(&written).unwrap(),
        "the loaded run writes the same bytes"
    );
}

/// What a DF-RHF run wrote into `dir`: `scf.json` parsed, its residual
/// under the default tolerance, `orbital_energies.npy` ascending, one per
/// AO, and `orbitals.npy` water's 24 AOs square.
fn scf_json(dir: &Path) -> serde_json::Value {
    let text = std::fs::read_to_string(dir.join("scf.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("scf.json parses");
    assert!(json["residual"].as_f64().unwrap() < 1e-7, "{text}");
    let epsilon = fb_io::npy::read_npy(&dir.join("orbital_energies.npy")).unwrap();
    assert_eq!(epsilon.shape, [24], "one orbital energy per AO");
    assert!(epsilon.data.is_sorted(), "ascending: {:?}", epsilon.data);
    let c = fb_io::npy::read_npy(&dir.join("orbitals.npy")).unwrap();
    assert_eq!(c.shape, [24, 24], "orbitals.npy: water's cc-pVDZ AOs");
    json
}

/// `scf.json`'s energy in `dir` within the bar of `want`.
fn energy_at_bar(dir: &Path, want: f64) -> serde_json::Value {
    let json = scf_json(dir);
    let energy = json["energy"].as_f64().unwrap();
    let miss = (energy - want).abs();
    println!(
        "E = {energy:.12} against {want:.12}, |dE| = {miss:e}, {} iterations",
        json["iterations"]
    );
    assert!(miss <= ENERGY_BAR, "|dE| = {miss:e} over {ENERGY_BAR:e}");
    json
}

/// The DF-RHF example: its energy at the bar of the recorded one, and
/// stdout says its overlap step `ran`.
///
/// On the gate, beside [`qd_nevpt2_dw_nac_example`]: the binary end
/// to end through a real chain, the overlap, the guess, the fitted ERI and
/// the SCF to a recorded energy, from the config that carries every key at
/// its default (`README.md`), in under a second. Every other example is a
/// slow case, the nightly's (`docs/testing.md`, "Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn rhf_example() {
    let cwd = examples_copy("example_rhf");
    let (dir, out) = ran_in("example_rhf", &cwd, &cwd.join("rhf.toml"));
    let line = overlap_line(&out);
    assert!(line.contains(" ran ") && !line.contains("loaded"), "{line}");
    energy_at_bar(&dir, WATER_ENERGY);
}

/// The mixed-precision example: the recorded energy at the same bar, its
/// first iterations by fp32 passes and its last by fp64.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `chain_device.rs`' `the_mixed_loop_gives_the_fp64_loops_energy` is its
/// fast representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn mixed_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_mixed", "mixed.toml");
    let json = energy_at_bar(&dir, WATER_ENERGY);
    let (fp32, all) = (
        json["fp32_iterations"].as_u64().unwrap(),
        json["iterations"].as_u64().unwrap(),
    );
    assert!(0 < fp32 && fp32 < all, "{fp32} fp32 of {all} iterations");
}

/// The resources example, the DF-RHF under written caps and a 256 MiB ERI
/// buffer: the same energy at the same bar.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `chain_device.rs`' `the_worker_count_does_not_move_waters_energy` is its
/// fast representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn resources_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_resources", "resources.toml");
    energy_at_bar(&dir, WATER_ENERGY);
}

/// The DF-ROHF example: the cation's energy at the DF-RHF's bar and its
/// orbital energies at [`EPSILON_BAR`] against the C++ tree's PySCF
/// reference (`tests/data/df_rohf.json`, `rohf_device.rs`'s), its
/// occupations 5 and 4.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `rohf_device.rs`' `the_water_cations_doublet_matches_pyscfs` is its fast
/// representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn rohf_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_rohf", "rohf.toml");
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(data("df_rohf.json")).unwrap()).unwrap();
    let case = reference["df_rohf"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "h2o_cation_ccpvdz")
        .expect("the water cation is in the reference");
    let json = energy_at_bar(&dir, case["energy"].as_f64().unwrap());
    assert_eq!(
        (json["n_alpha"].as_u64(), json["n_beta"].as_u64()),
        (Some(5), Some(4)),
        "the doublet's occupations"
    );
    let numbers = |v: &serde_json::Value| -> Vec<f64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    let epsilon = fb_io::npy::read_npy(&dir.join("orbital_energies.npy")).unwrap();
    let worst = max_abs_difference(&epsilon.data, &numbers(&case["mo_energies"]));
    println!("max |d epsilon| = {worst:e}");
    assert!(worst <= EPSILON_BAR, "max |d epsilon| = {worst:e}");
}

/// `tests/data/conventional_scf.json`'s case `name`, PySCF's exact SCF.
fn conventional_case(name: &str) -> serde_json::Value {
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(data("conventional_scf.json")).unwrap())
            .unwrap();
    json["scf"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("{name} is in the reference"))
        .clone()
}

/// The conventional RHF example: water's energy at the bar of PySCF's
/// exact RHF (`conventional_device.rs`' reference and bar).
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `conventional_device.rs`' `water_rhf_is_pyscfs_exact_rhf` is its fast
/// representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn conventional_rhf_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_conventional_rhf", "conventional_rhf.toml");
    let case = conventional_case("h2o_ccpvdz");
    energy_at_bar(&dir, case["energy"].as_f64().unwrap());
}

/// The conventional ROHF example: the cation's energy at the bar of
/// PySCF's exact ROHF, its occupations 5 and 4.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `conventional_device.rs`' `the_water_cations_rohf_is_pyscfs_exact_rohf`
/// is its fast representative, and [`rhf_example`] the gate's run of an
/// example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn conventional_rohf_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_conventional_rohf", "conventional_rohf.toml");
    let case = conventional_case("h2o_cation_ccpvdz");
    let json = energy_at_bar(&dir, case["energy"].as_f64().unwrap());
    assert_eq!(
        (json["n_alpha"].as_u64(), json["n_beta"].as_u64()),
        (Some(5), Some(4)),
        "the doublet's occupations"
    );
}

/// The localization example: the SCF's products at the DF-RHF's bar, then
/// `localization.json` (L rising, the sweeps within the bound) and
/// `localized_orbitals.npy`, water's 24 AOs by its five occupied orbitals.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `localization_device.rs`'
/// `waters_localized_orbitals_are_written_in_fock_order` is its fast
/// representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn localization_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_localization", "localization.toml");
    energy_at_bar(&dir, WATER_ENERGY);
    let text = std::fs::read_to_string(dir.join("localization.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("localization.json parses");
    let before = json["functional_before"].as_f64().unwrap();
    let after = json["functional_after"].as_f64().unwrap();
    let sweeps = json["sweeps"].as_u64().unwrap();
    assert!(before < after, "{text}");
    assert!((1..=64).contains(&sweeps), "{text}");
    let c_local = fb_io::npy::read_npy(&dir.join("localized_orbitals.npy")).unwrap();
    assert_eq!(c_local.shape, [24, 5], "water's AOs by its occupied");
}

/// The populations example: high-spin [FeCl₆]³⁻'s ROHF from SAD at the
/// energy of the fixture it shares a config with
/// (`tests/data/runs/fecl6_ccpvdz_accd`) within the DF-RHF's bar, then
/// `population.json`: the charges summing to −3, and Fe's d block five α
/// and no β above 0.8, oxidation state +3 (Knizia 2013, Table 2).
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `population_device.rs`' `the_population_files_round_trip` is its fast
/// representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn population_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_population", "population.toml");
    let json = |path: &Path| -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    };
    let want = json(&data("runs/fecl6_ccpvdz_accd/scf.json"))["energy"].as_f64();
    let energy = json(&dir.join("scf.json"))["energy"].as_f64();
    let miss = (energy.unwrap() - want.unwrap()).abs();
    println!("E = {energy:?} against the fixture's {want:?}, |dE| = {miss:e}");
    assert!(miss <= ENERGY_BAR, "|dE| = {miss:e} over {ENERGY_BAR:e}");
    let text = std::fs::read_to_string(dir.join("population.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("population.json parses");
    let charge: f64 = (json["charges"].as_array().unwrap().iter())
        .map(|q| q.as_f64().unwrap())
        .sum();
    assert!((charge + 3.0).abs() <= 1e-10, "{text}");
    let fe = &json["d_blocks"][0];
    let counts = [
        "atom",
        "alpha_count",
        "beta_count",
        "d_count",
        "oxidation_state",
    ]
    .map(|key| fe[key].as_i64().unwrap());
    assert_eq!(counts, [0, 5, 0, 5, 3], "{text}");
}

/// The stability example: the SCF's products at the DF-RHF's bar, then
/// `stability.json` at the example's `kind = "both"`: water's lowest
/// singlet and triplet orbital Hessian eigenvalues (the default one root
/// each), positive, their residuals within the tolerance, and the solution
/// stable in both.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `stability_device.rs`' `waters_lowest_eigenvalues_match_pyscf` is its
/// fast representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn stability_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_stability", "stability.toml");
    energy_at_bar(&dir, WATER_ENERGY);
    let text = std::fs::read_to_string(dir.join("stability.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("stability.json parses");
    assert_eq!(json["kind"], "both", "{text}");
    let tolerance = json["tolerance"].as_f64().unwrap();
    for kind in ["singlet", "triplet"] {
        let check = &json[kind];
        let values: Vec<f64> = (check["eigenvalues"].as_array().unwrap().iter())
            .map(|e| e.as_f64().unwrap())
            .collect();
        assert_eq!(values.len(), 1, "{kind}: {text}");
        assert!(values[0] > 0.0, "{kind}: {text}");
        assert!(
            (check["residuals"].as_array().unwrap().iter())
                .all(|r| r.as_f64().unwrap() <= tolerance),
            "{kind}: {text}"
        );
        assert_eq!(check["stable"], true, "{kind}: {text}");
    }
    assert_eq!(json["stable"], true, "{text}");
}

/// The multipoles example: the SCF's products at the DF-RHF's bar, then
/// `multipoles.json` at the example's origin and orders: each order's
/// components named, the total each component's electronic part plus its
/// nuclear one as the step summed them (serde_json's shortest round-trip
/// form read back), and the nuclear part of a component odd in x exactly
/// zero, every nucleus and the origin on x = 0. The values are held to
/// PySCF's by `multipoles_device.rs`.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `multipoles_device.rs`' `waters_moments_match_pyscfs_df_rhf` is its fast
/// representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn multipoles_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_multipoles", "multipoles.toml");
    energy_at_bar(&dir, WATER_ENERGY);
    let text = std::fs::read_to_string(dir.join("multipoles.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("multipoles.json parses");
    let origin: Vec<f64> = (json["origin"].as_array().unwrap().iter())
        .map(|x| x.as_f64().unwrap())
        .collect();
    assert_eq!(origin, [0.0, 0.0, 0.5], "{text}");
    assert_eq!(json["max_order"], 3, "{text}");
    let numbers = |v: &serde_json::Value| -> Vec<f64> {
        (v.as_array().unwrap().iter())
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    for (name, count) in [("dipole", 3), ("quadrupole", 6), ("octupole", 10)] {
        let order = &json["scf"][name];
        let labels = order["components"].as_array().unwrap();
        assert_eq!(labels.len(), count, "{name}: {text}");
        let (e, n, t) = (
            numbers(&order["electronic"]),
            numbers(&order["nuclear"]),
            numbers(&order["total"]),
        );
        for c in 0..count {
            assert_eq!(e[c] + n[c], t[c], "{name} {}: the sum", labels[c]);
            let x = labels[c].as_str().unwrap().matches('x').count();
            if x % 2 == 1 {
                assert_eq!(n[c], 0.0, "{name} {}: odd in x", labels[c]);
            }
        }
    }
    assert_eq!(numbers(&json["scf"]["traceless_quadrupole"]).len(), 6);
}

/// The gradient example: the SCF's products at the DF-RHF's bar, then
/// `gradient.npy`, water's three atoms by three axes, the sum of
/// `gradient.json`'s six terms, bitwise apart from the sum's
/// reassociation, at 1e-12 hartree/bohr, its per-axis sum over the atoms and
/// largest component the file's own, and the commutator the SCF's.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `gradient_device.rs`' `water_in_cc_pvdz_matches_pyscf` is its fast
/// representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn gradient_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_gradient", "gradient.toml");
    let scf = energy_at_bar(&dir, WATER_ENERGY);
    let g = fb_io::npy::read_npy(&dir.join("gradient.npy")).unwrap();
    assert_eq!(g.shape, [3, 3], "water's atoms by the axes");
    let text = std::fs::read_to_string(dir.join("gradient.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("gradient.json parses");
    let rows = |v: &serde_json::Value| -> Vec<f64> {
        v.as_array()
            .unwrap()
            .iter()
            .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
            .collect()
    };
    let terms = json["terms"].as_object().expect("terms = true writes them");
    assert_eq!(terms.len(), 6, "{text}");
    // `.npy` is Fortran order: atom a's axis k at a + 3 k.
    let at = |a: usize, k: usize| g.data[a + 3 * k];
    let mut summed = [0.0; 9];
    for term in terms.values() {
        for (s, v) in summed.iter_mut().zip(rows(term)) {
            *s += v;
        }
    }
    let worst = (0..9).fold(0.0_f64, |m, i| m.max((summed[i] - at(i / 3, i % 3)).abs()));
    println!("gradient.json: {text}; max |Σ terms - gradient.npy| = {worst:e}");
    assert!(worst <= 1e-12, "{worst:e}");
    for k in 0..3 {
        let sum = json["sum_over_atoms"][k].as_f64().unwrap();
        assert_eq!(sum, (0..3).map(|a| at(a, k)).sum::<f64>(), "axis {k}");
    }
    assert_eq!(json["max_abs"].as_f64().unwrap(), max_abs(&g.data));
    assert!(json["max_abs"].as_f64().unwrap() > 1e-3, "{text}");
    assert_eq!(json["residual"], scf["residual"]);
}

/// The MP2 example: the SCF's products at the DF-RHF's bar, then
/// `mp2.json`, its E_os + E_ss its E_corr and its total the SCF's energy
/// plus that, oxygen's 1s frozen, and `pair_energies.npy`, the four active
/// occupied orbitals' pairs in two spin parts, each summing to its energy
/// within 1e-12 hartree, the reassociation of sixteen pair energies.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `mp2_device.rs`' `the_steps_round_trip_through_their_files` is its fast
/// representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn mp2_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_mp2", "mp2.toml");
    let scf = energy_at_bar(&dir, WATER_ENERGY);
    let text = std::fs::read_to_string(dir.join("mp2.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("mp2.json parses");
    let number = |key: &str| {
        json[key]
            .as_f64()
            .unwrap_or_else(|| panic!("{key}: {text}"))
    };
    let (e_os, e_ss) = (number("opposite_spin_energy"), number("same_spin_energy"));
    let e_corr = number("correlation_energy");
    println!("mp2.json: {text}");
    assert_eq!(e_os + e_ss, e_corr, "E_os + E_ss is E_corr");
    assert!(e_os < -0.1 && e_ss < -0.01, "{text}");
    assert_eq!(number("scf_energy") + e_corr, number("energy"), "{text}");
    assert_eq!(json["scf_energy"], scf["energy"], "the SCF's energy");
    assert_eq!(json["frozen_orbitals"], 1, "oxygen's 1s");
    assert_eq!(json["active_occupied_orbitals"], 4, "{text}");
    let pairs = fb_io::npy::read_npy(&dir.join("pair_energies.npy")).unwrap();
    assert_eq!(pairs.shape, [4, 4, 2], "the active pairs, two spin parts");
    for (spin, want) in [(0, e_os), (1, e_ss)] {
        let sum: f64 = pairs.data[16 * spin..16 * (spin + 1)].iter().sum();
        assert!(
            (sum - want).abs() <= 1e-12,
            "spin part {spin}: {sum} against {want}"
        );
    }
    assert!(!dir.join("b_occupied_virtual.npy").exists(), "B_ia is off");
}

/// The CCSD example: its SCF energy at the DF-RHF's bar, then
/// `ccsd.json`, its total the SCF's energy plus its correlation energy, the
/// same double sum, oxygen's 1s frozen, and the amplitudes `write = true`
/// asks for, `ccsd_t1.npy` and `ccsd_t2.npy` at the four active occupied
/// and 19 virtual orbitals. Its energies are held to PySCF's by
/// `ccsd_device.rs`.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `ccsd_device.rs`' `water_with_all_electrons_matches_pyscf` is its fast
/// representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ccsd_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_ccsd", "ccsd.toml");
    let scf = energy_at_bar(&dir, WATER_ENERGY);
    let text = std::fs::read_to_string(dir.join("ccsd.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("ccsd.json parses");
    println!("ccsd.json: {text}");
    let number = |key: &str| {
        json[key]
            .as_f64()
            .unwrap_or_else(|| panic!("{key}: {text}"))
    };
    let e_corr = number("correlation_energy");
    assert_eq!(number("scf_energy") + e_corr, number("energy"), "{text}");
    assert_eq!(json["scf_energy"], scf["energy"], "the SCF's energy");
    assert!(
        e_corr < number("mp2_correlation_energy") && e_corr < -0.2,
        "{text}"
    );
    assert_eq!(json["frozen_orbitals"], 1, "oxygen's 1s");
    assert_eq!(json["active_occupied_orbitals"], 4, "{text}");
    let t1 = fb_io::npy::read_npy(&dir.join("ccsd_t1.npy")).unwrap();
    let t2 = fb_io::npy::read_npy(&dir.join("ccsd_t2.npy")).unwrap();
    assert_eq!(
        (&t1.shape[..], &t2.shape[..]),
        (&[4, 19][..], &[4, 4, 19, 19][..])
    );
}

/// The EOM-CCSD example: its SCF energy at the DF-RHF's bar, `ccsd.json`
/// written by default, then `eom.json` holding the four roots asked for,
/// ω ascending, each `omega_ev` its `omega` in electronvolts and each
/// residual under the example's tolerance, and the vectors `write = true`
/// asks for, `eom_r1.npy` and `eom_r2.npy` at the four active occupied
/// and 19 virtual orbitals. Its ω are held to PySCF's by `eom_device.rs`.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `eom_device.rs`' `water_with_all_electrons_matches_pyscf` is its fast
/// representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn eom_ccsd_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_eom_ccsd", "eom_ccsd.toml");
    energy_at_bar(&dir, WATER_ENERGY);
    assert!(dir.join("ccsd.json").exists(), "ccsd.json is on by default");
    let text = std::fs::read_to_string(dir.join("eom.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("eom.json parses");
    println!("eom.json: {text}");
    let roots = json["roots"].as_array().expect("the roots");
    assert_eq!(roots.len(), 4, "{text}");
    let number = |root: &serde_json::Value, key: &str| root[key].as_f64().unwrap();
    for pair in roots.windows(2) {
        assert!(
            number(&pair[0], "omega") <= number(&pair[1], "omega"),
            "{text}"
        );
    }
    for root in roots {
        let omega = number(root, "omega");
        assert!(omega > 0.0, "{text}");
        assert!((number(root, "omega_ev") / omega - 27.211386245988).abs() <= 1e-12);
        assert!(number(root, "residual_norm") <= 1e-6, "{text}");
    }
    let r1 = fb_io::npy::read_npy(&dir.join("eom_r1.npy")).unwrap();
    let r2 = fb_io::npy::read_npy(&dir.join("eom_r2.npy")).unwrap();
    assert_eq!(
        (&r1.shape[..], &r2.shape[..]),
        (&[4, 4, 19][..], &[4, 4, 4, 19, 19][..])
    );
}

/// The EOM-CCSD properties' example: its SCF energy at the DF-RHF's bar,
/// then `eom_transition.json` holding the four roots, each its ω, both
/// transition dipoles, its oscillator strength, `(2/3) ω Σ_x M_0k M_k0`
/// of them, and r0. Its strengths are held to the reference by
/// `eom_transition_device.rs`.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `eom_transition_device.rs`' `water_strengths_match_the_dense_hbar` is
/// its fast representative, and [`rhf_example`] the gate's run of an
/// example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn eom_ccsd_properties_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_eom_ccsd_properties", "eom_ccsd_properties.toml");
    energy_at_bar(&dir, WATER_ENERGY);
    assert!(dir.join("eom.json").exists(), "eom.json is on by default");
    assert!(
        !dir.join("eom_left.json").exists(),
        "[eom_left] write = false"
    );
    let text = std::fs::read_to_string(dir.join("eom_transition.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("eom_transition.json parses");
    println!("eom_transition.json: {text}");
    let roots = json["roots"].as_array().expect("the roots");
    assert_eq!(roots.len(), 4, "{text}");
    for root in roots {
        let omega = root["omega"].as_f64().unwrap();
        let moment = |key: &str| -> Vec<f64> {
            (root[key].as_array().unwrap().iter())
                .map(|x| x.as_f64().unwrap())
                .collect()
        };
        let (m0k, mk0) = (moment("m0k"), moment("mk0"));
        let dot: f64 = m0k.iter().zip(&mk0).map(|(a, b)| a * b).sum();
        let f = root["oscillator_strength"].as_f64().unwrap();
        assert!(omega > 0.0 && m0k.len() == 3, "{text}");
        assert!((f - 2.0 / 3.0 * omega * dot).abs() <= 1e-15, "{text}");
    }
}

/// The CCSD gradient's example, the whole chain: its SCF energy at the
/// DF-RHF's bar, `ccsd.json` written by default and `ccsd_lambda.json` and
/// the multipliers `write = true` asks for, at the four active occupied
/// and 19 virtual orbitals, the record's last update under its tolerance;
/// and both of the gradient's files, `gradient.npy`, water's three atoms
/// by three axes, and `gradient.json`, its sum over the atoms under 1e-8
/// an axis (`docs/ccsd_gradient.md`, "The bars"), Λ's last update and the
/// Z-vector's residual beside the SCF's. λ is held to PySCF's by
/// `ccsd_lambda_device.rs`, the gradient to the reference by
/// `ccsd_gradient_device.rs`.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `ccsd_gradient_device.rs`' `waters_gradient_matches_the_reference` is
/// its fast representative, and [`rhf_example`] the gate's run of an
/// example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ccsd_gradient_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_ccsd_gradient", "ccsd_gradient.toml");
    energy_at_bar(&dir, WATER_ENERGY);
    assert!(dir.join("ccsd.json").exists(), "ccsd.json is on by default");
    let text = std::fs::read_to_string(dir.join("ccsd_lambda.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("ccsd_lambda.json parses");
    println!("ccsd_lambda.json: {text}");
    assert_eq!(json["active_occupied_orbitals"], 4, "{text}");
    assert!(json["update"].as_f64().unwrap() < 1e-9, "{text}");
    let l1 = fb_io::npy::read_npy(&dir.join("ccsd_lambda_l1.npy")).unwrap();
    let l2 = fb_io::npy::read_npy(&dir.join("ccsd_lambda_l2.npy")).unwrap();
    assert_eq!(
        (&l1.shape[..], &l2.shape[..]),
        (&[4, 19][..], &[4, 4, 19, 19][..])
    );
    let g = fb_io::npy::read_npy(&dir.join("gradient.npy")).unwrap();
    assert_eq!(g.shape, [3, 3], "water's atoms by axes");
    let text = std::fs::read_to_string(dir.join("gradient.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("gradient.json parses");
    println!("gradient.json: {text}");
    for k in 0..3 {
        let sum = json["sum_over_atoms"][k].as_f64().unwrap();
        assert!(sum.abs() < 1e-8, "the sum over atoms: {text}");
    }
    let lambda = json["lambda_update"].as_f64().unwrap();
    let response = json["response_residual"].as_f64().unwrap();
    assert!(
        lambda < 1e-9 && response < 1e-9 && json["residual"].is_number(),
        "{text}"
    );
}

/// The DF-CCSD Hessian's example writes the gradient's files and both its
/// own: `hessian.npy`, water's nine coordinates square, symmetric bitwise,
/// and `hessian.json`, its three parts by name summing to the file within
/// half its `asymmetry` ([`PAIR_MEAN`]; plus 1e-12 of the sum's
/// reassociation), its `sum_rule` under 1e-8 (`docs/ccsd_hessian.md`, "The
/// bars"), the CPHF's residual under the chain's request of 1e-10, Λ's
/// and the first-order amplitudes' last updates under their 1e-9, the
/// Z-vector's residual under its 1e-10, and three frequencies ascending.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `ccsd_hessian_device.rs`' `ccsd_hessian_matches_the_richardson_references`
/// is its representative, and [`rhf_example`] the gate's run of an
/// example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ccsd_hessian_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_ccsd_hessian", "ccsd_hessian.toml");
    energy_at_bar(&dir, WATER_ENERGY);
    for file in ["gradient.npy", "gradient.json", "ccsd.json"] {
        assert!(dir.join(file).exists(), "{file} is written");
    }
    let h = fb_io::npy::read_npy(&dir.join("hessian.npy")).unwrap();
    assert_eq!(h.shape, [9, 9], "water's coordinates square");
    let at = |r: usize, c: usize| h.data[r + 9 * c];
    for r in 0..9 {
        for c in 0..9 {
            assert_eq!(at(r, c).to_bits(), at(c, r).to_bits(), "({r}, {c})");
        }
    }
    let text = std::fs::read_to_string(dir.join("hessian.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("hessian.json parses");
    println!("hessian.json: {text}");
    let terms = json["terms"].as_object().expect("terms = true writes them");
    let names: BTreeSet<&str> = terms.keys().map(String::as_str).collect();
    assert_eq!(
        names,
        BTreeSet::from(["amplitudes", "explicit", "response"]),
        "{text}"
    );
    let mut summed = [0.0; 81];
    for term in terms.values() {
        for (r, row) in term.as_array().unwrap().iter().enumerate() {
            for (c, v) in row.as_array().unwrap().iter().enumerate() {
                summed[9 * r + c] += v.as_f64().unwrap();
            }
        }
    }
    let asymmetry = json["asymmetry"].as_f64().unwrap();
    let worst = (0..81).fold(0.0_f64, |m, i| m.max((summed[i] - at(i / 9, i % 9)).abs()));
    assert!(worst <= PAIR_MEAN * asymmetry + 1e-12, "{worst:e}");
    assert!(json["sum_rule"].as_f64().unwrap() < 1e-8, "{text}");
    let number = |key: &str| json[key].as_f64().unwrap_or(f64::NAN);
    assert!(
        json["cphf"]["residual"].as_f64().unwrap() <= 1e-10
            && number("lambda_update") < 1e-9
            && number("response_residual") <= 1e-10
            && number("first_order_update") < 1e-9,
        "{text}"
    );
    let frequencies: Vec<f64> = json["frequencies"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f.as_f64().unwrap())
        .collect();
    assert_eq!(frequencies.len(), 3, "{text}");
    assert!(frequencies.windows(2).all(|w| w[0] <= w[1]), "{text}");
}

/// The CASCI example: its SCF energy at the DF-RHF's bar, `casci.json`'s
/// roots `fb-mcscf`'s `casci.json` reference's at its bar, and `casci_rdm1.npy`
/// the three roots' 1-RDMs, each of trace `nelecas` within 1e-12, the sum
/// of four diagonal elements.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `casci_device.rs`' `a_start_from_a_casscf_runs_orbitals_gives_its_roots`
/// is its fast representative, and [`rhf_example`] the gate's run of an
/// example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn casci_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_casci", "casci.toml");
    energy_at_bar(&dir, WATER_ENERGY);
    let text = std::fs::read_to_string(dir.join("casci.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("casci.json parses");
    println!("casci.json: {text}");
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../mcscf/gpu/tests/data/casci.json");
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = (reference["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == "h2o_ccpvdz")
        .expect("the example's water is in the reference");
    let roots = case["roots"].as_array().unwrap();
    let energies = json["energies"].as_array().unwrap();
    assert_eq!(energies.len(), roots.len(), "{text}");
    for (got, want) in energies.iter().zip(roots) {
        let miss = (got.as_f64().unwrap() - want["energy"].as_f64().unwrap()).abs();
        assert!(miss <= 1e-8, "|dE| = {miss:e}: {text}");
    }
    let rdm1 = fb_io::npy::read_npy(&dir.join("casci_rdm1.npy")).unwrap();
    assert_eq!(rdm1.shape, [3, 4, 4], "three roots of CAS(4,4)");
    // Read in Fortran order: (k, t, t) at k + 3 t + 12 t.
    for k in 0..3 {
        let trace: f64 = (0..4).map(|t| rdm1.data[k + 15 * t]).sum();
        assert!((trace - 4.0).abs() <= 1e-12, "root {k}: tr γ = {trace}");
    }
}

/// The RASCI example: its SCF energy the reference's at the DF-RHF's bar,
/// `rasci.json`'s
/// two roots `fb-mcscf`'s `rasscf_df.json` RASCI roots of the same water
/// and space (its two-root case's) at the CASCI's bar, 1e-8 hartree, with
/// the spec beside the space, and `rasci_rdm1.npy` the two roots' 1-RDMs,
/// each of trace `nelecas` within 1e-12.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `rasci_device.rs`' `the_rasci_gives_the_references_roots` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn rasci_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../mcscf/gpu/tests/data/rasscf_df.json");
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = (reference["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == "h2o_631g_ras222_sa2")
        .expect("the example's water is in the reference");
    let dir = ran("example_rasci", "rasci.toml");
    // `energy_at_bar` reads cc-pVDZ's 24 AOs; this water is 6-31G's 13.
    let scf: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("scf.json")).unwrap()).unwrap();
    let miss = (scf["energy"].as_f64().unwrap() - case["scf_energy"].as_f64().unwrap()).abs();
    assert!(miss <= ENERGY_BAR, "the SCF's |dE| = {miss:e}");
    let text = std::fs::read_to_string(dir.join("rasci.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("rasci.json parses");
    println!("rasci.json: {text}");
    let ras: Vec<u64> = (json["ras"].as_array().unwrap().iter())
        .map(|n| n.as_u64().unwrap())
        .collect();
    assert_eq!(ras, [2, 2, 2], "{text}");
    assert_eq!(
        (json["max_holes"].as_u64(), json["max_electrons"].as_u64()),
        (Some(2), Some(2))
    );
    let roots = case["rasci"]["roots"].as_array().unwrap();
    let energies = json["energies"].as_array().unwrap();
    assert_eq!(energies.len(), roots.len(), "{text}");
    for (got, want) in energies.iter().zip(roots) {
        let miss = (got.as_f64().unwrap() - want["energy"].as_f64().unwrap()).abs();
        assert!(miss <= 1e-8, "|dE| = {miss:e}: {text}");
    }
    let rdm1 = fb_io::npy::read_npy(&dir.join("rasci_rdm1.npy")).unwrap();
    assert_eq!(rdm1.shape, [2, 6, 6], "two roots over six orbitals");
    // Read in Fortran order: (k, t, t) at k + 2 t + 12 t.
    for k in 0..2 {
        let trace: f64 = (0..6).map(|t| rdm1.data[k + 14 * t]).sum();
        assert!((trace - 6.0).abs() <= 1e-12, "root {k}: tr γ = {trace}");
    }
}

/// The core-excited chain, `hexs_ground.toml` and then `hexs.toml` over its
/// output: the ground state `hexs.json`'s at 1e-8 hartree, the four roots
/// at 1e-6 and each dipole component at 1e-6 a.u., a root's sign free
/// (`docs/rasscf.md`, "The bars"), with `min_holes` in both records. Then,
/// from the ground state's files over other limits and roots and so
/// without their CI, the RASSCF of the four roots at equal weights, each at
/// 1e-8 hartree of the reference's minimum.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `rasci_device.rs`' `ammonias_core_excited_states_follow_its_ground_state`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn hexs_examples() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let cwd = examples_copy("example_hexs");
    let read = |config: &str, dir: &str, file: &str| -> serde_json::Value {
        let out = free_breakfast(&cwd, &cwd.join(config));
        assert_eq!(out.status.code(), Some(0), "{config} exits 0");
        let text = std::fs::read_to_string(cwd.join(dir).join(file)).unwrap();
        println!("{config}: {text}");
        serde_json::from_str(&text).unwrap()
    };
    let ground = read("hexs_ground.toml", "hexs_ground", "rasscf.json");
    assert_eq!(ground["min_holes"].as_u64(), Some(0));
    let off = crate::rasci_device::ground_off(ground["energies"][0].as_f64().unwrap());
    assert!(off <= 1e-8, "the ground state is off by {off:e}");
    let roots = read("hexs.toml", "fbf_output", "rasci.json");
    assert_eq!(roots["min_holes"].as_u64(), Some(1));
    crate::rasci_device::check_core_excited(&roots);

    let mut text = std::fs::read_to_string(cwd.join("hexs_ground.toml")).unwrap();
    for (from, to) in [
        (
            "output = \"hexs_ground\"",
            "input = \"hexs_ground\"\noutput = \"minimum\"",
        ),
        ("min_holes = 0", "min_holes = 1"),
        ("active = [0, 3, 4, 5, 6]", "nroots = 4\nstart = \"input\""),
    ] {
        assert_eq!(text.matches(from).count(), 1, "{from}");
        text = text.replace(from, to);
    }
    std::fs::write(cwd.join("minimum.toml"), text).unwrap();
    let minimum = read("minimum.toml", "minimum", "rasscf.json");
    let want = crate::rasci_device::hexs_energies("nh3_str2_631g_hexs114_sa4");
    for (k, want) in want.iter().enumerate() {
        let off = (minimum["energies"][k].as_f64().unwrap() - want).abs();
        println!("root {k} of the minimum is off by {off:.1e}");
        assert!(off <= 1e-8, "root {k} of the minimum is off by {off:e}");
    }
}

/// The RASSCF examples, state-specific, state-averaged and dynamically
/// weighted: each SCF energy the reference's at the DF-RHF's bar, and
/// `rasscf.json`'s roots `fb-mcscf`'s `rasscf_df.json` minima of the same
/// ammonia and space (`nh3_str2_631g_ras121` and
/// `nh3_str2_631g_ras121_sa2`), or at β = 3 `dw_rasscf_df.json`'s fixed
/// point, at the RASSCF's bar, 1e-8 hartree a root at `conv_tol_grad`
/// 1e-9, and the dynamic weights the fixed point's at 1e-6
/// (`docs/rasscf.md`, "The bars"), with the spec beside the space and ‖g‖
/// under 1e-9;
/// `rasscf_ci.npy` a unit vector a root over the space's determinants
/// within 1e-10, and `rasscf_rdm1.npy` of trace `nelecas` a root within
/// 1e-10.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `rasscf_device.rs`' `the_rasscf_from_the_references_minimum_holds_its_roots_and_restarts_from_its_files`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn rasscf_examples() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../mcscf/gpu/tests/data/rasscf_df.json");
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../mcscf/gpu/tests/data/dw_rasscf_df.json");
    let dynamic: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let floats = |v: &serde_json::Value| -> Vec<f64> {
        (v.as_array().unwrap().iter())
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    for (file, name, beta) in [
        ("rasscf.toml", "nh3_str2_631g_ras121", None),
        ("rasscf_sa.toml", "nh3_str2_631g_ras121_sa2", None),
        ("rasscf_dw.toml", "nh3_str2_631g_ras121_sa2", Some(3.0)),
    ] {
        let case = (reference["cases"].as_array().unwrap().iter())
            .find(|c| c["name"] == name)
            .expect("the example's ammonia is in the reference");
        // The roots' energies and weights: the minimum's at fixed weights,
        // the fixed point's at β.
        let (want, weights) = match beta {
            None => (
                (case["minimum"]["roots"].as_array().unwrap().iter())
                    .map(|r| r["energy"].as_f64().unwrap())
                    .collect(),
                floats(&case["weights"]),
            ),
            Some(beta) => {
                assert_eq!(dynamic["case"], name);
                let point = (dynamic["cases"].as_array().unwrap().iter())
                    .find(|c| c["beta"].as_f64() == Some(beta))
                    .expect("the example's beta is in the reference");
                (floats(&point["energies"]), floats(&point["weights"]))
            }
        };
        let dir = ran(&format!("example_{file}"), file);
        let scf: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("scf.json")).unwrap()).unwrap();
        let miss = (scf["energy"].as_f64().unwrap() - case["scf_energy"].as_f64().unwrap()).abs();
        assert!(miss <= ENERGY_BAR, "{file}: the SCF's |dE| = {miss:e}");
        let text = std::fs::read_to_string(dir.join("rasscf.json")).unwrap();
        let json: serde_json::Value = serde_json::from_str(&text).expect("rasscf.json parses");
        println!("{file}: rasscf.json: {text}");
        let ras: Vec<u64> = (json["ras"].as_array().unwrap().iter())
            .map(|n| n.as_u64().unwrap())
            .collect();
        assert_eq!(ras, [1, 2, 1], "{text}");
        assert_eq!(
            (json["max_holes"].as_u64(), json["max_electrons"].as_u64()),
            (Some(1), Some(1))
        );
        assert!(json["gradient_norm"].as_f64().unwrap() < 1e-9, "{text}");
        let energies = floats(&json["energies"]);
        assert_eq!(energies.len(), want.len(), "{text}");
        for (got, want) in energies.iter().zip(&want) {
            let miss = (got - want).abs();
            println!("{file}: |dE| = {miss:.1e}");
            assert!(miss <= 1e-8, "{file}: |dE| = {miss:e}: {text}");
        }
        for (got, want) in floats(&json["weights"]).iter().zip(&weights) {
            assert!((got - want).abs() <= 1e-6, "{file}: weights: {text}");
        }
        let n = want.len();
        let ci = fb_io::npy::read_npy(&dir.join("rasscf_ci.npy")).unwrap();
        let dim = ci.shape[0];
        assert_eq!(ci.shape, [dim, n]);
        for root in ci.data.chunks(dim) {
            let norm: f64 = root.iter().map(|x| x * x).sum();
            assert!((norm - 1.0).abs() <= 1e-10, "|c|² = {norm}");
        }
        let rdm1 = fb_io::npy::read_npy(&dir.join("rasscf_rdm1.npy")).unwrap();
        assert_eq!(rdm1.shape, [n, 4, 4]);
        for k in 0..n {
            let trace: f64 = (0..4).map(|t| rdm1.data[k + n * 5 * t]).sum();
            assert!((trace - 4.0).abs() <= 1e-10, "root {k}: tr γ = {trace}");
        }
    }
}

/// The CASSCF examples, state-specific, state-averaged and dynamically
/// weighted: each SCF
/// energy at the DF-RHF's bar, `casscf.json`'s weighted energy the
/// weights' sum of its roots' (1e-12, rounding), the lowest root under
/// the SCF's energy, ‖g‖ under the default `conv_tol_grad`; `casscf_orbitals.npy` square,
/// `casscf_orbital_energies.npy` ascending over the core and over the
/// virtuals (the canonical orbitals'), `casscf_ci.npy` a unit vector a
/// root within 1e-10 (the CI's residual), and `casscf_rdm1.npy` of trace
/// `nelecas` a root within 1e-10.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `casscf_device.rs`' `a_start_from_its_own_files_reaches_its_energy` is
/// its fast representative, and [`rhf_example`] the gate's run of an
/// example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn casscf_examples() {
    if fb_core::testing::fast_tests() {
        return;
    }
    for (file, roots) in [
        ("casscf.toml", 1),
        ("casscf_sa.toml", 2),
        ("casscf_dw.toml", 2),
    ] {
        let dir = ran(&format!("example_{file}"), file);
        energy_at_bar(&dir, WATER_ENERGY);
        let text = std::fs::read_to_string(dir.join("casscf.json")).unwrap();
        let json: serde_json::Value = serde_json::from_str(&text).expect("casscf.json parses");
        println!("{file}: casscf.json: {text}");
        let numbers = |key: &str| -> Vec<f64> {
            (json[key].as_array().unwrap().iter())
                .map(|x| x.as_f64().unwrap())
                .collect()
        };
        let (energies, weights) = (numbers("energies"), numbers("weights"));
        assert_eq!(energies.len(), roots, "{text}");
        let energy = json["energy"].as_f64().unwrap();
        let sum: f64 = energies.iter().zip(&weights).map(|(e, w)| e * w).sum();
        assert!((energy - sum).abs() <= 1e-12, "{text}");
        assert!(
            energies[0] < WATER_ENERGY,
            "the ground state under the RHF: {text}"
        );
        assert!(json["gradient_norm"].as_f64().unwrap() < 1e-6, "{text}");
        let c = fb_io::npy::read_npy(&dir.join("casscf_orbitals.npy")).unwrap();
        assert_eq!(c.shape, [24, 24]);
        let e = fb_io::npy::read_npy(&dir.join("casscf_orbital_energies.npy")).unwrap();
        // CAS(4,4) over a core of 3: the core [0, 3), the virtuals [7, 24).
        for block in [&e.data[..3], &e.data[7..]] {
            assert!(block.windows(2).all(|w| w[0] <= w[1]), "{:?}", e.data);
        }
        let ci = fb_io::npy::read_npy(&dir.join("casscf_ci.npy")).unwrap();
        assert_eq!(ci.shape, [36, roots], "C(4,2)² determinants a root");
        for root in ci.data.chunks(36) {
            let norm: f64 = root.iter().map(|x| x * x).sum();
            assert!((norm - 1.0).abs() <= 1e-10, "|c|² = {norm}");
        }
        let rdm1 = fb_io::npy::read_npy(&dir.join("casscf_rdm1.npy")).unwrap();
        assert_eq!(rdm1.shape, [roots, 4, 4]);
        for k in 0..roots {
            let trace: f64 = (0..4).map(|t| rdm1.data[k + roots * 5 * t]).sum();
            assert!((trace - 4.0).abs() <= 1e-10, "root {k}: tr γ = {trace}");
        }
    }
}

/// The CASPT2 example through the binary: its SCF energy at the DF-RHF's
/// bar, and `caspt2.json`'s one root, unshifted, all-electron: its eight
/// classes in PySCF's order, none positive (a closed shell's ground
/// state), summing to E_shift (1e-12, the reassociation), E2 E_shift
/// itself (no shift to remove), its total the reference's plus E2
/// (1e-12), the reference's energy under the SCF's, its weight
/// 1 / (1 + ⟨Ψ1|Ψ1⟩) in (0, 1) and its solve stopped under its 1e-8
/// residual. The values are `fb-mcscf`'s `caspt2_state_device.rs`'s to
/// check: no chain reaches an oracle's reference, whose CASSCF is
/// PySCF's under C2v, another stationary point.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `fb-mcscf`'s `caspt2_state_device.rs`
/// `state_specific_totals_match_the_goldens` is its fast representative,
/// and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn caspt2_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_caspt2", "caspt2.toml");
    energy_at_bar(&dir, WATER_ENERGY);
    let text = std::fs::read_to_string(dir.join("caspt2.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("caspt2.json parses");
    println!("caspt2.json: {text}");
    let number = |v: &serde_json::Value| v.as_f64().unwrap();
    for key in ["shift", "imaginary_shift", "ipea"] {
        assert_eq!(number(&json[key]), 0.0, "{key}: {text}");
    }
    assert_eq!(json["frozen_core"], 0, "{text}");
    let roots = json["roots"].as_array().unwrap();
    assert_eq!(roots.len(), 1, "{text}");
    let root = &roots[0];
    let classes = root["classes"].as_array().unwrap();
    let names: Vec<&str> = (classes.iter())
        .map(|c| c["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        ["Sr", "Si", "Sijrs", "Sijr", "Srsi", "Srs", "Sij", "Sir"],
        "{text}"
    );
    assert!(
        classes.iter().all(|c| number(&c["energy"]) <= 0.0),
        "{text}"
    );
    let (e_shift, e2) = (number(&root["e_shift"]), number(&root["e2"]));
    let sum: f64 = classes.iter().map(|c| number(&c["energy"])).sum();
    assert!((sum - e_shift).abs() <= 1e-12, "{text}");
    assert_eq!(e_shift, e2, "unshifted, E2 is E_shift: {text}");
    let reference = number(&root["reference_energy"]);
    assert!(reference < WATER_ENERGY, "the CASSCF under the RHF: {text}");
    assert!(
        (number(&root["energy"]) - reference - e2).abs() <= 1e-12,
        "{text}"
    );
    let weight = number(&root["weight"]);
    assert!(0.0 < weight && weight < 1.0, "{text}");
    assert!(number(&root["residual"]) <= 1e-8, "{text}");
}

/// The CASPT2 example over a `[casci]`: its SCF energy at the DF-RHF's
/// bar, `casci.json`'s three roots, and `caspt2.json`'s three, unshifted,
/// O's 1s frozen: each root's reference energy `casci.json`'s, its eight
/// classes summing to E_shift (1e-12, the reassociation), E2 E_shift
/// itself, its total the reference's plus E2 (1e-12), its weight in
/// (0, 1) and its solve stopped under its 1e-8 residual. The values are
/// `caspt2_casci_device.rs`'s to check.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `caspt2_casci_device.rs`' `over_the_casci_the_chain_is_the_oracles` is
/// its fast representative, and [`rhf_example`] the gate's run of an
/// example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn caspt2_casci_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_caspt2_casci", "caspt2_casci.toml");
    energy_at_bar(&dir, WATER_ENERGY);
    let read = |file: &str| -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(dir.join(file)).unwrap()).unwrap()
    };
    let (casci, json) = (read("casci.json"), read("caspt2.json"));
    println!("caspt2.json: {json}");
    assert_eq!(json["frozen_core"], 1, "{json}");
    let roots = json["roots"].as_array().unwrap();
    let energies = casci["energies"].as_array().unwrap();
    assert_eq!((roots.len(), energies.len()), (3, 3), "{json}");
    let number = |v: &serde_json::Value| v.as_f64().unwrap();
    for (root, energy) in roots.iter().zip(energies) {
        let reference = number(&root["reference_energy"]);
        assert_eq!(reference, number(energy), "{json}");
        let classes = root["classes"].as_array().unwrap();
        let (e_shift, e2) = (number(&root["e_shift"]), number(&root["e2"]));
        let sum: f64 = classes.iter().map(|c| number(&c["energy"])).sum();
        assert!((sum - e_shift).abs() <= 1e-12, "{json}");
        assert_eq!(e_shift, e2, "unshifted, E2 is E_shift: {json}");
        assert!(
            (number(&root["energy"]) - reference - e2).abs() <= 1e-12,
            "{json}"
        );
        let weight = number(&root["weight"]);
        assert!(0.0 < weight && weight < 1.0, "{json}");
        assert!(number(&root["residual"]) <= 1e-8, "{json}");
    }
}

/// A multistate CASPT2 example's `caspt2.json` at `dir` of `form`: two
/// rotated states, each its reference energy plus E2 (1e-12), U
/// orthogonal (1e-12), H_eff symmetric, its eigenvalues ascending and
/// each H_eff's own over its vector (1e-10, one 2 × 2 eigensolve), and
/// with `zeta` ω's rows each summing to 1 (1e-15). The values are
/// `caspt2_xms_device.rs`' and `caspt2_xdw_device.rs`' to check.
fn multistate_record(dir: &Path, form: &str, zeta: Option<f64>) {
    let text = std::fs::read_to_string(dir.join("caspt2.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("caspt2.json parses");
    println!("caspt2.json: {text}");
    let number = |v: &serde_json::Value| v.as_f64().unwrap();
    let matrix = |v: &serde_json::Value| -> Vec<Vec<f64>> {
        (v.as_array().unwrap().iter())
            .map(|r| r.as_array().unwrap().iter().map(number).collect())
            .collect()
    };
    let roots = json["roots"].as_array().unwrap();
    assert_eq!(roots.len(), 2, "{text}");
    for root in roots {
        let (e, reference) = (number(&root["energy"]), number(&root["reference_energy"]));
        assert!(
            (e - reference - number(&root["e2"])).abs() <= 1e-12,
            "{text}"
        );
    }
    let m = &json["multistate"];
    assert_eq!(m["form"], form, "{text}");
    assert_eq!(m["zeta"].as_f64(), zeta, "{text}");
    let u = matrix(&m["rotation"]);
    for i in 0..2 {
        for j in 0..2 {
            let dot: f64 = (0..2).map(|k| u[k][i] * u[k][j]).sum();
            let want = f64::from(u8::from(i == j));
            assert!((dot - want).abs() <= 1e-12, "UᵀU: {text}");
        }
    }
    let (heff, energies) = (matrix(&m["heff"]), m["energies"].as_array().unwrap());
    let vectors = matrix(&m["vectors"]);
    assert_eq!(heff[0][1], heff[1][0], "H_eff is symmetric: {text}");
    assert!(number(&energies[0]) < number(&energies[1]), "{text}");
    for (k, e) in energies.iter().enumerate() {
        for i in 0..2 {
            let hv: f64 = (0..2).map(|j| heff[i][j] * vectors[j][k]).sum();
            assert!((hv - number(e) * vectors[i][k]).abs() <= 1e-10, "{text}");
        }
    }
    match zeta {
        Some(_) => {
            for row in matrix(&m["omega"]) {
                assert!((row.iter().sum::<f64>() - 1.0).abs() <= 1e-15, "{text}");
            }
        }
        None => assert!(m["omega"].is_null(), "{text}"),
    }
}

/// The XMS-CASPT2 example: its SCF energy at the DF-RHF's bar, and
/// `caspt2.json`'s two rotated states and H_eff ([`multistate_record`]).
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `caspt2_xms_device.rs`' `xms_over_the_casscf_is_the_oracles` is
/// its fast representative, and [`rhf_example`] the gate's run of an
/// example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn xms_caspt2_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_xms_caspt2", "xms_caspt2.toml");
    energy_at_bar(&dir, WATER_ENERGY);
    multistate_record(&dir, "xms", None);
}

/// The XDW-CASPT2 example over the dynamically weighted CASSCF: its SCF
/// energy at the DF-RHF's bar, and `caspt2.json`'s two rotated states,
/// H_eff and ω at ζ = 50 ([`multistate_record`]).
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `caspt2_xdw_device.rs`' `xdw_over_the_dynamic_casscf_is_the_oracles`
/// is its fast representative, and [`rhf_example`] the gate's run of an
/// example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn xdw_caspt2_dw_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_xdw_caspt2_dw", "xdw_caspt2_dw.toml");
    energy_at_bar(&dir, WATER_ENERGY);
    multistate_record(&dir, "xdw", Some(50.0));
}

/// The open-shell CASPT2 example, XMS over the LiH cation's two lowest
/// doublets: `caspt2.json`'s two rotated states and H_eff
/// ([`multistate_record`]). The values are `caspt2_doublet_device.rs`' to
/// check, over this example.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `caspt2_doublet_device.rs`' `the_doublet_example_is_the_oracles` is its
/// fast representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn caspt2_doublet_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_caspt2_doublet", "caspt2_doublet.toml");
    multistate_record(&dir, "xms", None);
}

/// The RASPT2 example over the state-specific `[rasscf]`: its SCF energy
/// `rasscf_df.json`'s at the DF-RHF's bar, and `caspt2.json`'s one root,
/// unshifted, all-electron: its reference energy `rasscf.json`'s, its
/// eight classes in PySCF's order summing to E_shift (1e-12, the
/// reassociation), E2 E_shift itself, its total the reference's plus E2
/// (1e-12), its weight in (0, 1) and its solve stopped under its 1e-8
/// residual. The values are `caspt2_ras_device.rs`' to check, over this
/// example.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `caspt2_ras_device.rs`' `the_raspt2_example_is_the_goldens` is its
/// fast representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn raspt2_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../mcscf/gpu/tests/data/rasscf_df.json");
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = (reference["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == "nh3_str2_631g_ras121")
        .expect("the example's ammonia is in the reference");
    let dir = ran("example_raspt2", "raspt2.toml");
    let read = |file: &str| -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(dir.join(file)).unwrap()).unwrap()
    };
    let (scf, rasscf, json) = (read("scf.json"), read("rasscf.json"), read("caspt2.json"));
    println!("caspt2.json: {json}");
    let number = |v: &serde_json::Value| v.as_f64().unwrap();
    let miss = (number(&scf["energy"]) - number(&case["scf_energy"])).abs();
    assert!(miss <= ENERGY_BAR, "the SCF's |dE| = {miss:e}");
    assert_eq!(json["frozen_core"], 0, "{json}");
    let roots = json["roots"].as_array().unwrap();
    let energies = rasscf["energies"].as_array().unwrap();
    assert_eq!((roots.len(), energies.len()), (1, 1), "{json}");
    let root = &roots[0];
    let reference = number(&root["reference_energy"]);
    assert_eq!(reference, number(&energies[0]), "{json}");
    let classes = root["classes"].as_array().unwrap();
    let names: Vec<&str> = (classes.iter())
        .map(|c| c["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        ["Sr", "Si", "Sijrs", "Sijr", "Srsi", "Srs", "Sij", "Sir"],
        "{json}"
    );
    let (e_shift, e2) = (number(&root["e_shift"]), number(&root["e2"]));
    let sum: f64 = classes.iter().map(|c| number(&c["energy"])).sum();
    assert!((sum - e_shift).abs() <= 1e-12, "{json}");
    assert_eq!(e_shift, e2, "unshifted, E2 is E_shift: {json}");
    assert!(
        (number(&root["energy"]) - reference - e2).abs() <= 1e-12,
        "{json}"
    );
    let weight = number(&root["weight"]);
    assert!(0.0 < weight && weight < 1.0, "{json}");
    assert!(number(&root["residual"]) <= 1e-8, "{json}");
}

/// The XMS-RASPT2 example over the state-averaged `[rasscf]`: its SCF
/// energy `rasscf_df.json`'s at the DF-RHF's bar, `rasscf.json`'s two
/// roots, and `caspt2.json`'s two rotated states and H_eff
/// ([`multistate_record`]). The values are `caspt2_ras_xms_device.rs`' to
/// check, over this example.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `caspt2_ras_xms_start_device.rs`'
/// `the_xms_raspt2_example_from_the_references_minimum_is_the_goldens` is
/// its fast representative, and [`rhf_example`] the gate's run of an
/// example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn xms_raspt2_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../mcscf/gpu/tests/data/rasscf_df.json");
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = (reference["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == "nh3_str2_631g_ras121_sa2")
        .expect("the example's ammonia is in the reference");
    let dir = ran("example_xms_raspt2", "xms_raspt2.toml");
    let read = |file: &str| -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(dir.join(file)).unwrap()).unwrap()
    };
    let (scf, rasscf) = (read("scf.json"), read("rasscf.json"));
    let miss = (scf["energy"].as_f64().unwrap() - case["scf_energy"].as_f64().unwrap()).abs();
    assert!(miss <= ENERGY_BAR, "the SCF's |dE| = {miss:e}");
    assert_eq!(rasscf["energies"].as_array().unwrap().len(), 2, "{rasscf}");
    multistate_record(&dir, "xms", None);
}

/// The NEVPT2 example: its SCF energy at the DF-RHF's bar, and
/// `nevpt2.json`'s one root, PC over the CASSCF: its eight classes in
/// PySCF's order, none positive (a closed shell's ground state), their
/// sum its correlation energy and the reference's plus that its total
/// (1e-12, the reassociation), and the reference's energy under the
/// SCF's. The values are `nevpt2_device.rs`'s to check: the example's
/// water is not a reference's geometry to the digits a 1e-7 bar reads.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `nevpt2_device.rs`' `over_the_casci_sc_is_pyscfs_and_pc_block2s` is its
/// fast representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn nevpt2_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_nevpt2", "nevpt2.toml");
    energy_at_bar(&dir, WATER_ENERGY);
    let text = std::fs::read_to_string(dir.join("nevpt2.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("nevpt2.json parses");
    println!("nevpt2.json: {text}");
    assert_eq!(json["contraction"], "pc", "{text}");
    assert_eq!(json["frozen_core"], 0, "{text}");
    let roots = json["roots"].as_array().unwrap();
    assert_eq!(roots.len(), 1, "{text}");
    let root = &roots[0];
    let number = |v: &serde_json::Value| v.as_f64().unwrap();
    let classes = root["classes"].as_array().unwrap();
    let names: Vec<&str> = classes
        .iter()
        .map(|c| c["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        ["Sr", "Si", "Sijrs", "Sijr", "Srsi", "Srs", "Sij", "Sir"],
        "{text}"
    );
    assert!(
        classes.iter().all(|c| number(&c["energy"]) <= 0.0),
        "{text}"
    );
    let correlation = number(&root["correlation_energy"]);
    let sum: f64 = classes.iter().map(|c| number(&c["energy"])).sum();
    assert!((sum - correlation).abs() <= 1e-12, "{text}");
    let reference = number(&root["reference_energy"]);
    assert!(reference < WATER_ENERGY, "the CASSCF under the RHF: {text}");
    assert!(
        (number(&root["energy"]) - reference - correlation).abs() <= 1e-12,
        "{text}"
    );
}

/// The open-shell NEVPT2 example, the water cation's doublet: its DF-ROHF
/// energy at the DF-RHF's bar against `df_rohf.json`'s, as
/// [`rohf_example`]'s, and `nevpt2.json`'s one root, PC over the CASSCF:
/// its classes' sum its correlation energy and the reference's plus that
/// its total (1e-12, the reassociation), the reference's energy under
/// the SCF's. The values are `fb-mcscf`'s `nevpt2_open_shell_device.rs`'s
/// to check.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `fb-mcscf`'s `nevpt2_open_shell_device.rs`'
/// `the_doublets_sc_and_pc_are_pyscfs_and_block2s` is its fast
/// representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn nevpt2_open_shell_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_nevpt2_open_shell", "nevpt2_open_shell.toml");
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(data("df_rohf.json")).unwrap()).unwrap();
    let case = (reference["df_rohf"].as_array().unwrap().iter())
        .find(|c| c["name"] == "h2o_cation_ccpvdz")
        .expect("the water cation is in the reference");
    let scf = case["energy"].as_f64().unwrap();
    energy_at_bar(&dir, scf);
    let text = std::fs::read_to_string(dir.join("nevpt2.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("nevpt2.json parses");
    println!("nevpt2.json: {text}");
    assert_eq!(json["contraction"], "pc", "{text}");
    let roots = json["roots"].as_array().unwrap();
    assert_eq!(roots.len(), 1, "{text}");
    let number = |v: &serde_json::Value| v.as_f64().unwrap();
    let root = &roots[0];
    let classes = root["classes"].as_array().unwrap();
    assert_eq!(classes.len(), 8, "{text}");
    let correlation = number(&root["correlation_energy"]);
    let sum: f64 = classes.iter().map(|c| number(&c["energy"])).sum();
    assert!((sum - correlation).abs() <= 1e-12, "{text}");
    let reference = number(&root["reference_energy"]);
    assert!(reference < scf, "the CASSCF under the ROHF: {text}");
    assert!(
        (number(&root["energy"]) - reference - correlation).abs() <= 1e-12,
        "{text}"
    );
}

/// The NEVPT2 example over a `[casci]`: its SCF energy at the DF-RHF's
/// bar, `casci.json`'s three roots, and `nevpt2.json`'s three: SC, each
/// root's reference energy `casci.json`'s, its classes' sum its
/// correlation energy and the two its total (1e-12, the reassociation).
/// The values are `nevpt2_device.rs`'s to check.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `nevpt2_device.rs`' `over_the_casci_sc_is_pyscfs_and_pc_block2s` is its
/// fast representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn nevpt2_casci_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_nevpt2_casci", "nevpt2_casci.toml");
    energy_at_bar(&dir, WATER_ENERGY);
    let read = |file: &str| -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(dir.join(file)).unwrap()).unwrap()
    };
    let (casci, json) = (read("casci.json"), read("nevpt2.json"));
    println!("nevpt2.json: {json}");
    assert_eq!(json["contraction"], "sc", "{json}");
    let roots = json["roots"].as_array().unwrap();
    let energies = casci["energies"].as_array().unwrap();
    assert_eq!((roots.len(), energies.len()), (3, 3), "{json}");
    let number = |v: &serde_json::Value| v.as_f64().unwrap();
    for (root, energy) in roots.iter().zip(energies) {
        assert_eq!(number(&root["reference_energy"]), number(energy), "{json}");
        let classes = root["classes"].as_array().unwrap();
        assert!(
            classes.iter().all(|c| number(&c["energy"]) <= 0.0),
            "{json}"
        );
        let sum: f64 = classes.iter().map(|c| number(&c["energy"])).sum();
        let correlation = number(&root["correlation_energy"]);
        assert!((sum - correlation).abs() <= 1e-12, "{json}");
        let total = number(&root["reference_energy"]) + correlation;
        assert!((number(&root["energy"]) - total).abs() <= 1e-12, "{json}");
    }
}

/// The QD-NEVPT2 examples, fixed and dynamic weights, the second also
/// over the uniform perturber space (`"perturbers": "uniform"` in its
/// record alone): each SCF energy at
/// the DF-RHF's bar, and `nevpt2.json`'s effective Hamiltonian over the two
/// roots: symmetric exactly (it is ½ (C + Cᵀ) plus the diagonal), its
/// eigenvalues ascending and their sum its trace (1e-12, the
/// eigensolve's rounding), its eigenvectors unit columns (1e-12), each
/// with its largest-magnitude component positive; the roots' diagonal
/// classes beside it, their sum each root's correlation energy (1e-12).
/// The values are `nevpt2_qd_device.rs`'s to check.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `fb-mcscf`'s `nevpt2_qd_device.rs`'
/// `the_skew_formaldehydes_qd_energies_and_states_are_the_goldens` is its
/// fast representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn qd_nevpt2_examples() {
    if fb_core::testing::fast_tests() {
        return;
    }
    for (file, contraction, frozen, perturbers) in [
        ("qd_nevpt2.toml", "sc", 1, None),
        ("qd_nevpt2_dw.toml", "pc", 0, None),
        ("qd_nevpt2_dw_uniform.toml", "pc", 0, Some("uniform")),
    ] {
        let dir = ran(&format!("example_{file}"), file);
        energy_at_bar(&dir, WATER_ENERGY);
        let text = std::fs::read_to_string(dir.join("nevpt2.json")).unwrap();
        let json: serde_json::Value = serde_json::from_str(&text).expect("nevpt2.json parses");
        println!("{file}: nevpt2.json: {text}");
        assert_eq!(json["contraction"], contraction, "{text}");
        assert_eq!(json["frozen_core"], frozen, "{text}");
        assert_eq!(json["perturbers"].as_str(), perturbers, "{text}");
        let number = |v: &serde_json::Value| v.as_f64().unwrap();
        let rows = |key: &str| -> Vec<Vec<f64>> {
            (json["quasi_degenerate"][key].as_array().unwrap().iter())
                .map(|r| r.as_array().unwrap().iter().map(number).collect())
                .collect()
        };
        let (h, vectors) = (rows("effective_hamiltonian"), rows("vectors"));
        let energies: Vec<f64> = (json["quasi_degenerate"]["energies"].as_array().unwrap())
            .iter()
            .map(number)
            .collect();
        assert_eq!(
            (h.len(), energies.len(), vectors.len()),
            (2, 2, 2),
            "{text}"
        );
        assert_eq!(h[0][1], h[1][0], "{text}");
        assert!(energies[0] <= energies[1], "{text}");
        let trace = h[0][0] + h[1][1];
        assert!((energies[0] + energies[1] - trace).abs() <= 1e-12, "{text}");
        for v in &vectors {
            let norm: f64 = v.iter().map(|x| x * x).sum();
            assert!((norm - 1.0).abs() <= 1e-12, "{text}");
            let largest = v
                .iter()
                .copied()
                .fold(0.0_f64, |l, x| if x.abs() > l.abs() { x } else { l });
            assert!(largest > 0.0, "{text}");
        }
        for root in json["roots"].as_array().unwrap() {
            let sum: f64 = (root["classes"].as_array().unwrap().iter())
                .map(|c| number(&c["energy"]))
                .sum();
            assert!(
                (sum - number(&root["correlation_energy"])).abs() <= 1e-12,
                "{text}"
            );
        }
    }
}

/// The uniform PC-QD-NEVPT2's QD energies at PSB3's point, hartree: the
/// prototype's, `experimental/invariant_nevpt2/results/rotation.csv`'s
/// row at θ = 0, from its own PySCF DF-SA3-CASSCF.
const PSB3_UNIFORM: [f64; 3] = [-248.924710918015, -248.875800221523, -248.744268736366];

/// The uniform QD energies' bar against the prototype's, hartree
/// (`docs/nevpt2.md`, "The bars"): two SA-CASSCF convergences at
/// `conv_tol_grad` 1e-8, each energy's error second order in its orbital
/// gradient, and the pair's mixing at a 3e-7 gap, which the uniform
/// energies are invariant to.
const UNIFORM_BAR: f64 = 1e-6;

/// The uniform PC-QD-NEVPT2 example at PSB3's S1/S0 intersection:
/// `nevpt2.json` PC, QD and `"perturbers": "uniform"`; its three QD
/// energies the prototype's within [`UNIFORM_BAR`]; H_eff symmetric
/// exactly and its eigenvalues' sum its trace (1e-10, the eigensolve's
/// rounding at 250 hartree); each root's classes summing to its
/// correlation energy (1e-12).
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"): `fb-mcscf`'s
/// `nevpt2_qd_device.rs`' `the_uniform_heff_is_the_generators` is its
/// fast representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn qd_nevpt2_uniform_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_qd_nevpt2_uniform", "qd_nevpt2_uniform.toml");
    let text = std::fs::read_to_string(dir.join("nevpt2.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("nevpt2.json parses");
    println!("nevpt2.json: {text}");
    assert_eq!(json["contraction"], "pc", "{text}");
    assert_eq!(json["perturbers"], "uniform", "{text}");
    let number = |v: &serde_json::Value| v.as_f64().unwrap();
    let qd = &json["quasi_degenerate"];
    let energies: Vec<f64> = (qd["energies"].as_array().unwrap().iter())
        .map(number)
        .collect();
    let h: Vec<Vec<f64>> = (qd["effective_hamiltonian"].as_array().unwrap().iter())
        .map(|r| r.as_array().unwrap().iter().map(number).collect())
        .collect();
    assert_eq!((energies.len(), h.len()), (3, 3), "{text}");
    let mut worst: f64 = 0.0;
    for (k, (got, want)) in energies.iter().zip(PSB3_UNIFORM).enumerate() {
        let miss = (got - want).abs();
        worst = worst.max(miss);
        assert!(
            miss <= UNIFORM_BAR,
            "QD state {k}: {got:.9} against the prototype's {want:.9}, |dE| = {miss:e}"
        );
    }
    println!("the uniform QD energies within {worst:.1e} of the prototype's");
    for (i, j) in [(1, 0), (2, 0), (2, 1)] {
        assert_eq!(h[i][j], h[j][i], "{text}");
    }
    let trace: f64 = (0..3).map(|k| h[k][k]).sum();
    let sum: f64 = energies.iter().sum();
    assert!((sum - trace).abs() <= 1e-10, "{text}");
    for root in json["roots"].as_array().unwrap() {
        let sum: f64 = (root["classes"].as_array().unwrap().iter())
            .map(|c| number(&c["energy"]))
            .sum();
        assert!(
            (sum - number(&root["correlation_energy"])).abs() <= 1e-12,
            "{text}"
        );
    }
}

/// The uniform PC-QD-NEVPT2 gradient's example at PSB3's S1/S0
/// intersection, end to end from the config: `nevpt2_response.json` PC
/// and `"perturbers": "uniform"`, each state's max |τ| in it; the
/// CASSCF's roots the `equal` case's of `fb-mcscf`'s
/// `qd_nevpt2_uniform_gradient/psb3_meci_ccpvdz_sa3.json` within 1e-6
/// hartree (two convergences at `conv_tol_grad` 1e-8, and the pair's
/// mixing at a 5e-7 gap, which the uniform space is invariant to); and
/// each state's `gradient.npy` slab along the case's direction within
/// max(1e-6, twice its error estimate), `docs/nevpt2_gradient.md`'s
/// "The bars" QD row, its sums over the atoms within 1e-8.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `qd_nevpt2_uniform_gradient_device.rs`'
/// `the_uniform_states_gradients_are_the_references_and_load_back` is its
/// fast representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn qd_nevpt2_uniform_gradient_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let doubles = |v: &serde_json::Value| -> Vec<f64> {
        (v.as_array().unwrap().iter())
            .flat_map(|x| match x.as_array() {
                Some(row) => row.iter().map(|y| y.as_f64().unwrap()).collect(),
                None => Vec::from([x.as_f64().unwrap()]),
            })
            .collect()
    };
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data/qd_nevpt2_uniform_gradient/psb3_meci_ccpvdz_sa3.json");
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = (json["cases"].as_array().unwrap().iter())
        .find(|c| c["variant"] == "equal")
        .expect("the equal-weight case");
    let dir = ran(
        "example_qd_nevpt2_uniform_gradient",
        "qd_nevpt2_uniform_gradient.toml",
    );
    let text = std::fs::read_to_string(dir.join("nevpt2_response.json")).unwrap();
    let record: serde_json::Value = serde_json::from_str(&text).expect("nevpt2_response.json");
    println!("nevpt2_response.json: {text}");
    assert_eq!(
        (&record["contraction"], &record["perturbers"]),
        (&"pc".into(), &"uniform".into())
    );
    let states: Vec<u64> = (record["states"].as_array().unwrap().iter())
        .map(|s| s.as_u64().unwrap())
        .collect();
    assert_eq!(states, [0, 1, 2], "{text}");
    let tau = doubles(&record["quasi_degenerate"]["tau"]);
    assert_eq!(tau.len(), 3, "{text}");
    let text = std::fs::read_to_string(dir.join("casscf.json")).unwrap();
    let casscf: serde_json::Value = serde_json::from_str(&text).expect("casscf.json");
    let roots = doubles(&casscf["energies"]);
    for (got, want) in roots.iter().zip(doubles(&case["casscf_energies"])) {
        println!("a CASSCF root {got:.10} against {want:.10}");
        assert!(
            (got - want).abs() <= 1e-6,
            "a CASSCF root at {got}, not {want}"
        );
    }
    let g = fb_io::npy::read_npy(&dir.join("gradient.npy")).unwrap();
    let atoms = json["atoms"].as_array().unwrap().len();
    assert_eq!(g.shape, [3, atoms, 3], "the states by atoms by axes");
    let direction = doubles(&json["direction"]);
    let at = |k: usize, atom: usize, axis: usize| g.data[k + 3 * (atom + atoms * axis)];
    for (k, reference) in case["pc"]["gradient"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let got: f64 = (0..atoms)
            .flat_map(|a| (0..3).map(move |x| (a, x)))
            .map(|(a, x)| at(k, a, x) * direction[3 * a + x])
            .sum();
        let want = reference["directional"].as_f64().unwrap();
        let bar = 1e-6_f64.max(2.0 * reference["error_estimate"].as_f64().unwrap());
        let miss = (got - want).abs();
        println!("state {k}: d · ∇E {got:.10} against {want:.10}, |d| {miss:.1e} (bar {bar:.1e})");
        assert!(miss <= bar, "state {k}: d · ∇E misses by {miss:e}");
        for axis in 0..3 {
            let sum: f64 = (0..atoms).map(|a| at(k, a, axis)).sum();
            assert!(sum.abs() <= 1e-8, "state {k}, axis {axis}: {sum:e}");
        }
    }
}

/// The uniform PC-QD-NEVPT2 coupling's example, skew formaldehyde's
/// states 0 and 2 over a CASSCF at β = 3, end to end from the config:
/// `nevpt2_response.json` PC and `"perturbers": "uniform"`; `nac.json`
/// with `pieces`, its weights the `beta3` case's of `fb-mcscf`'s
/// `qd_nevpt2_uniform_gradient/h2co_skew_ccpvdz_sa3.json` within 1e-6
/// (two convergences at `conv_tol_grad` 1e-8), each solve's residual under
/// `[casscf] response_tolerance`'s default 1e-10; and up to the sign
/// s_P s_Q, read off the latter, d · h_PQ against the case's
/// `heff_coupling` and d · (d^NEV + d^CAS) against its `overlap_coupling`,
/// each within max(1e-6, twice its error estimate), `docs/nevpt2_gradient.md`'s
/// "The bars" coupling row.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `fb-mcscf`'s `nevpt2_qd_uniform_gradient_device.rs`'
/// `the_water_cation_couples_as_the_reference` is its fast representative, and
/// [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn qd_nevpt2_uniform_nac_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let doubles = |v: &serde_json::Value| -> Vec<f64> {
        (v.as_array().unwrap().iter())
            .flat_map(|x| match x.as_array() {
                Some(row) => row.iter().map(|y| y.as_f64().unwrap()).collect(),
                None => Vec::from([x.as_f64().unwrap()]),
            })
            .collect()
    };
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data/qd_nevpt2_uniform_gradient/h2co_skew_ccpvdz_sa3.json");
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = (json["cases"].as_array().unwrap().iter())
        .find(|c| c["variant"] == "beta3")
        .expect("the β = 3 case");
    let dir = ran(
        "example_qd_nevpt2_uniform_nac",
        "qd_nevpt2_uniform_nac.toml",
    );
    let read = |file: &str| -> serde_json::Value {
        let text = std::fs::read_to_string(dir.join(file)).unwrap();
        println!("{file}: {text}");
        serde_json::from_str(&text).expect(file)
    };
    let (response, nac) = (read("nevpt2_response.json"), read("nac.json"));
    assert_eq!(
        (&response["contraction"], &response["perturbers"]),
        (&"pc".into(), &"uniform".into())
    );
    assert_eq!(doubles(&nac["states"]), [0.0, 2.0]);
    for (got, want) in doubles(&nac["weights"])
        .iter()
        .zip(doubles(&case["weights"]))
    {
        println!("a weight {got:.10} against {want:.10}");
        assert!((got - want).abs() <= 1e-6, "a weight {got}, not {want}");
    }
    assert!(doubles(&nac["residuals"]).iter().all(|r| *r <= 1e-10));
    let direction = doubles(&json["direction"]);
    let along = |piece: &str| -> f64 {
        (doubles(&nac[piece]).iter().zip(&direction))
            .map(|(x, d)| x * d)
            .sum()
    };
    let ediff = nac["ediff"].as_f64().unwrap();
    let reference = |family: &str| -> (f64, f64) {
        let at = (case["pc"][family].as_array().unwrap().iter())
            .find(|r| r["bra"] == 0 && r["ket"] == 2)
            .expect("the pair");
        let bar = 1e-6_f64.max(2.0 * at["error_estimate"].as_f64().unwrap());
        (at["directional"].as_f64().unwrap(), bar)
    };
    let zeroth = along("numerator") / ediff + along("cas");
    let (want, bar) = reference("overlap_coupling");
    let sign = (zeroth * want).signum();
    println!("s_P s_Q = {sign}");
    let h = sign * along("numerator");
    for (label, got, (want, bar)) in [
        ("d^NEV + d^CAS", sign * zeroth, (want, bar)),
        ("h_PQ", h, reference("heff_coupling")),
    ] {
        let miss = (got - want).abs();
        println!("{label}: {got:.10} against {want:.10}, |d| {miss:.1e} (bar {bar:.1e})");
        assert!(miss <= bar, "{label}: |d| = {miss:e} past {bar:e}");
    }
}

/// The NEVPT2 gradient's example: its SCF energy at the DF-RHF's bar;
/// `nevpt2_response.json`: SC, the Z-vector's residual under `[casscf]
/// response_tolerance`'s default 1e-10, the gate's six blocks under 1e-8,
/// and the classes' sum its E_corr (1e-12, the reassociation); and
/// `gradient.json`, its energy E_CASSCF + E_corr and the response's record,
/// `gradient.npy` summing to zero over the atoms within 1e-8. The values
/// are `nevpt2_gradient_device.rs`'s to check.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `nevpt2_gradient_device.rs`'
/// `the_lagrangian_solves_passes_its_gate_and_its_energy_is_nevpt2s` is its
/// fast representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn nevpt2_gradient_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_nevpt2_gradient", "nevpt2_gradient.toml");
    energy_at_bar(&dir, WATER_ENERGY);
    let text = std::fs::read_to_string(dir.join("nevpt2_response.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("nevpt2_response.json");
    println!("nevpt2_response.json: {text}");
    assert_eq!(json["contraction"], "sc", "{text}");
    let number = |v: &serde_json::Value| v.as_f64().unwrap();
    assert!(number(&json["residual"]) <= 1e-10, "{text}");
    for block in json["asymmetry"].as_array().unwrap() {
        assert!(number(block) < 1e-8, "{text}");
    }
    let sum: f64 = (json["classes"].as_array().unwrap().iter())
        .map(|c| number(&c["energy"]))
        .sum();
    assert!((sum - number(&json["e_corr"])).abs() <= 1e-12, "{text}");
    for file in ["nevpt2_z_orbital.npy", "nevpt2_adjoint_lambda.npy"] {
        assert!(dir.join(file).is_file(), "{file}");
    }
    // gradient.json: the NEVPT2 energy and the response's record beside
    // the CASSCF gradient's, gradient.npy its total, summing to zero over
    // the atoms within the translation bar, 1e-8.
    let text = std::fs::read_to_string(dir.join("gradient.json")).unwrap();
    let record: serde_json::Value = serde_json::from_str(&text).expect("gradient.json");
    println!("gradient.json: {text}");
    assert_eq!(record["contraction"], "sc", "{text}");
    let energy = number(&record["e_casscf"]) + number(&record["e_corr"]);
    assert!(
        (number(&record["energy"]) - energy).abs() <= 1e-12,
        "{text}"
    );
    assert_eq!(number(&record["e_corr"]), number(&json["e_corr"]), "{text}");
    assert_eq!(record["asymmetry"], json["asymmetry"], "{text}");
    let g = fb_io::npy::read_npy(&dir.join("gradient.npy")).unwrap();
    assert_eq!(g.shape, [3, 3], "water's atoms by axes");
    for axis in 0..3 {
        let sum: f64 = (0..3).map(|atom| g.data[atom + 3 * axis]).sum();
        assert!(sum.abs() <= 1e-8, "axis {axis}: {sum:e}");
    }
}

/// The QD-NEVPT2 gradient's example, over the Cs water (`water_cs.xyz`,
/// no RHF reference of its own): its SCF converged; `nevpt2_response.json`: SC, frozen core 1, QD state 1 of three, the
/// Z-vector's residual under `[casscf] response_tolerance`'s default
/// 1e-10 and the gate's six blocks under 1e-8, the mix summing to 1
/// (1e-12, ρ = diag u uᵀ); and `gradient.json`: the state, its energy
/// H_eff's second eigenvalue and e_casscf + e_corr (1e-10, the classes'
/// sum against the eigensolve), `gradient.npy` summing to zero over the
/// atoms within 1e-8. The values are `qd_nevpt2_gradient_device.rs`'s to
/// check.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `qd_nevpt2_uniform_gradient_device.rs`'
/// `the_uniform_states_gradients_are_the_references_and_load_back` is its fast
/// representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn qd_nevpt2_gradient_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_qd_nevpt2_gradient", "qd_nevpt2_gradient.toml");
    scf_json(&dir);
    let text = std::fs::read_to_string(dir.join("nevpt2_response.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("nevpt2_response.json");
    println!("nevpt2_response.json: {text}");
    assert_eq!(
        (&json["contraction"], &json["frozen_core"]),
        (&"sc".into(), &1.into())
    );
    let number = |v: &serde_json::Value| v.as_f64().unwrap();
    assert!(number(&json["residual"]) <= 1e-10, "{text}");
    for block in json["asymmetry"].as_array().unwrap() {
        assert!(number(block) < 1e-8, "{text}");
    }
    let qd = &json["quasi_degenerate"];
    assert_eq!(qd["state"], 1, "{text}");
    let mix: f64 = qd["mix"].as_array().unwrap().iter().map(number).sum();
    assert!((mix - 1.0).abs() <= 1e-12, "{text}");
    let text = std::fs::read_to_string(dir.join("gradient.json")).unwrap();
    let record: serde_json::Value = serde_json::from_str(&text).expect("gradient.json");
    println!("gradient.json: {text}");
    assert_eq!((&record["state"], &record["root"]), (&1.into(), &1.into()));
    let energy = number(&record["energy"]);
    assert!(
        (energy - number(&record["eigenvalues"][1])).abs() <= 1e-10,
        "{text}"
    );
    let sum = number(&record["e_casscf"]) + number(&record["e_corr"]);
    assert!((energy - sum).abs() <= 1e-10, "{text}");
    let g = fb_io::npy::read_npy(&dir.join("gradient.npy")).unwrap();
    assert_eq!(g.shape, [3, 3], "water's atoms by axes");
    for axis in 0..3 {
        let sum: f64 = (0..3).map(|atom| g.data[atom + 3 * axis]).sum();
        assert!(sum.abs() <= 1e-8, "axis {axis}: {sum:e}");
    }
}

/// Both properties of a dynamics step in one run, over the Cs
/// water: its SCF converged; `gradient.json` QD state 1's, its energy
/// H_eff's second eigenvalue (1e-10) and `gradient.npy` summing to zero
/// over the atoms within 1e-8, as alone; `nac.json` states [0, 1], PC,
/// its eigenvalues `gradient.json`'s (one run's H_eff, copied into both),
/// each of its three solves' residuals under 1e-10, and `nac.npy` water's
/// atoms by axes; `nevpt2_response.json`'s top level the state's (its
/// residual under 1e-10 and its gate under 1e-8) and h_PQ's gate in its
/// `coupling` record under 1e-8. The values are
/// `qd_nevpt2_gradient_and_nac_device.rs`'s to check, against the runs
/// apart.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// [`qd_nevpt2_dw_nac_example`] is its fast representative, and [`rhf_example`]
/// the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn qd_nevpt2_gradient_nac_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran(
        "example_qd_nevpt2_gradient_nac",
        "qd_nevpt2_gradient_nac.toml",
    );
    scf_json(&dir);
    let read = |file: &str| -> serde_json::Value {
        let text = std::fs::read_to_string(dir.join(file)).unwrap();
        println!("{file}: {text}");
        serde_json::from_str(&text).expect(file)
    };
    let (response, gradient, nac) = (
        read("nevpt2_response.json"),
        read("gradient.json"),
        read("nac.json"),
    );
    let number = |v: &serde_json::Value| v.as_f64().unwrap();
    assert_eq!(response["quasi_degenerate"]["state"], 1, "{response}");
    assert!(number(&response["residual"]) <= 1e-10, "{response}");
    for block in (response["asymmetry"].as_array().unwrap().iter())
        .chain(response["coupling"]["asymmetry"].as_array().unwrap())
    {
        assert!(number(block) < 1e-8, "{response}");
    }
    assert_eq!(
        (&gradient["state"], &gradient["root"]),
        (&1.into(), &1.into())
    );
    let energy = number(&gradient["energy"]);
    assert!(
        (energy - number(&gradient["eigenvalues"][1])).abs() <= 1e-10,
        "{gradient}"
    );
    let g = fb_io::npy::read_npy(&dir.join("gradient.npy")).unwrap();
    assert_eq!(g.shape, [3, 3], "water's atoms by axes");
    for axis in 0..3 {
        let sum: f64 = (0..3).map(|atom| g.data[atom + 3 * axis]).sum();
        assert!(sum.abs() <= 1e-8, "axis {axis}: {sum:e}");
    }
    let states = (nac["states"][0].as_u64(), nac["states"][1].as_u64());
    assert_eq!(states, (Some(0), Some(1)), "{nac}");
    assert_eq!(
        (&nac["contraction"], &nac["pieces"]),
        (&"pc".into(), &false.into())
    );
    assert_eq!(
        nac["eigenvalues"], gradient["eigenvalues"],
        "H_eff's eigenvalues"
    );
    for residual in nac["residuals"].as_array().unwrap() {
        assert!(number(residual) <= 1e-10, "{nac}");
    }
    let d = fb_io::npy::read_npy(&dir.join("nac.npy")).unwrap();
    assert_eq!(d.shape, [3, 3], "water's atoms by axes");
}

/// Every property of a dynamics step in one run, over the Cs water: its
/// SCF converged; `gradient.json` the states [0, 1] in `roots`, `state`
/// and `root`, each `energy` H_eff's eigenvalue of its state (1e-10), and
/// `gradient.npy` two states by water's atoms by axes, each state's
/// summing to zero over the atoms within 1e-8; `nac.json` states [0, 1],
/// its eigenvalues `gradient.json`'s, each solve's residual under 1e-10.
/// The values are `qd_nevpt2_roots_sum_device.rs`'s to check, against the
/// joint runs.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"): that file's
/// `a_roots_plans_gradient_json_loads_back_byte_for_byte` is its fast
/// representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn qd_nevpt2_roots_nac_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_qd_nevpt2_roots_nac", "qd_nevpt2_roots_nac.toml");
    scf_json(&dir);
    let read = |file: &str| -> serde_json::Value {
        let text = std::fs::read_to_string(dir.join(file)).unwrap();
        println!("{file}: {text}");
        serde_json::from_str(&text).expect(file)
    };
    let (gradient, nac) = (read("gradient.json"), read("nac.json"));
    let number = |v: &serde_json::Value| v.as_f64().unwrap();
    let states = |v: &serde_json::Value| -> Option<Vec<u64>> {
        v.as_array()
            .map(|a| a.iter().filter_map(serde_json::Value::as_u64).collect())
    };
    for key in ["roots", "state", "root"] {
        assert_eq!(
            states(&gradient[key]),
            Some(Vec::from([0, 1])),
            "{key}: {gradient}"
        );
    }
    for k in 0..2 {
        let energy = number(&gradient["energy"][k]);
        let eigenvalue = number(&gradient["eigenvalues"][k]);
        assert!((energy - eigenvalue).abs() <= 1e-10, "{gradient}");
    }
    let g = fb_io::npy::read_npy(&dir.join("gradient.npy")).unwrap();
    assert_eq!(g.shape, [2, 3, 3], "two states by water's atoms by axes");
    // Column-major as read: (state, atom, axis) at state + 2 (atom + 3 axis).
    for (state, axis) in (0..2).flat_map(|s| (0..3).map(move |x| (s, x))) {
        let sum: f64 = (0..3)
            .map(|atom| g.data[state + 2 * (atom + 3 * axis)])
            .sum();
        assert!(sum.abs() <= 1e-8, "state {state}, axis {axis}: {sum:e}");
    }
    assert_eq!(states(&nac["states"]), Some(Vec::from([0, 1])), "{nac}");
    assert_eq!(
        nac["eigenvalues"], gradient["eigenvalues"],
        "H_eff's eigenvalues"
    );
    for residual in nac["residuals"].as_array().unwrap() {
        assert!(number(residual) <= 1e-10, "{nac}");
    }
}

/// The QD-NEVPT2 coupling's example, over the Cs water: its SCF converged;
/// `nac.json`: states [0, 1], PC, `pieces`, its eigenvalues
/// `nevpt2_response.json`'s, H_eff's, bitwise (one run's numbers, copied),
/// `ediff` their difference E_1 − E_0 (1e-15 Eh, the one subtraction), each
/// solve's residual under `[casscf] response_tolerance`'s default 1e-10;
/// and `nac.npy` its pieces' sum h_PQ / ΔE + d^CAS + d^PT2 within 1e-12 of
/// the largest term (the total is formed as (h_PQ + ΔE (d^CAS + d^PT2)) / ΔE
/// plus the CSF terms: a reassociation). The values are
/// `fb-mcscf`'s `nevpt2_coupling_device.rs`'s to check.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `fb-mcscf`'s `nevpt2_coupling_device.rs`'
/// `h8_ring_pc_coupling_is_the_brute_force_and_the_differences` is its fast
/// representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn qd_nevpt2_nac_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_qd_nevpt2_nac", "qd_nevpt2_nac.toml");
    scf_json(&dir);
    let read = |file: &str| -> serde_json::Value {
        let text = std::fs::read_to_string(dir.join(file)).unwrap();
        println!("{file}: {text}");
        serde_json::from_str(&text).expect(file)
    };
    let (response, json) = (read("nevpt2_response.json"), read("nac.json"));
    let number = |v: &serde_json::Value| v.as_f64().unwrap();
    let states = (json["states"][0].as_u64(), json["states"][1].as_u64());
    assert_eq!(states, (Some(0), Some(1)), "{json}");
    assert_eq!(
        (&json["contraction"], &json["pieces"]),
        (&"pc".into(), &true.into())
    );
    let eigenvalues = json["eigenvalues"].as_array().expect("the eigenvalues");
    assert_eq!(
        json["eigenvalues"], response["quasi_degenerate"]["eigenvalues"],
        "H_eff's eigenvalues"
    );
    let ediff = number(&eigenvalues[1]) - number(&eigenvalues[0]);
    assert!((number(&json["ediff"]) - ediff).abs() <= 1e-15, "{json}");
    for residual in json["residuals"].as_array().unwrap() {
        assert!(number(residual) <= 1e-10, "{json}");
    }
    let d = fb_io::npy::read_npy(&dir.join("nac.npy")).unwrap();
    assert_eq!(d.shape, [3, 3], "water's atoms by axes");
    let term = |piece: &str, a: usize, k: usize| number(&json[piece][a][k]);
    let mut largest = 0.0_f64;
    let mut misses = Vec::new();
    for a in 0..3 {
        for k in 0..3 {
            let terms = [
                term("numerator", a, k) / ediff,
                term("cas", a, k),
                term("pt2", a, k),
            ];
            largest = terms.iter().fold(largest, |m, x| m.max(x.abs()));
            // `.npy` reads in Fortran order: atom a's axis k at a + 3 k.
            misses.push((terms.iter().sum::<f64>() - d.data[a + 3 * k]).abs());
        }
    }
    for (at, miss) in misses.iter().enumerate() {
        assert!(*miss <= 1e-12 * largest, "component {at}: {miss:e}");
    }
}

/// The dynamically weighted QD-NEVPT2 gradient's example: its SCF
/// converged; `nevpt2_response.json`: PC, QD state 0 of two, each root's
/// Z-vector's and the Lagrangian's residual under `[casscf]
/// response_tolerance`'s default 1e-10, the gate's six blocks under 1e-8,
/// the mix ρ + q + u summing to 1 (1e-12, q and u each summing to 0); and
/// `gradient.json`: `dynamic_weights_beta` 3, the two converged weights
/// summing to 1, the response's mix and residuals, the energy H_eff's
/// first eigenvalue, `gradient.npy` summing to zero over the atoms within
/// 1e-8. The values are `qd_nevpt2_gradient_device.rs`'s to check.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// [`qd_nevpt2_dw_nac_example`] is its fast representative, and
/// [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn qd_nevpt2_dw_gradient_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran(
        "example_qd_nevpt2_dw_gradient",
        "qd_nevpt2_dw_gradient.toml",
    );
    scf_json(&dir);
    let text = std::fs::read_to_string(dir.join("nevpt2_response.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("nevpt2_response.json");
    println!("nevpt2_response.json: {text}");
    assert_eq!(json["contraction"], "pc", "{text}");
    let number = |v: &serde_json::Value| v.as_f64().unwrap();
    let numbers =
        |v: &serde_json::Value| -> Vec<f64> { v.as_array().unwrap().iter().map(number).collect() };
    assert!(number(&json["residual"]) <= 1e-10, "{text}");
    let residuals = numbers(&json["response_residuals"]);
    assert_eq!(residuals.len(), 2, "{text}");
    assert!(residuals.iter().all(|r| *r <= 1e-10), "{text}");
    for block in json["asymmetry"].as_array().unwrap() {
        assert!(number(block) < 1e-8, "{text}");
    }
    let qd = &json["quasi_degenerate"];
    assert_eq!(qd["state"], 0, "{text}");
    let mix = numbers(&qd["mix"]);
    assert!((mix.iter().sum::<f64>() - 1.0).abs() <= 1e-12, "{text}");
    let text = std::fs::read_to_string(dir.join("gradient.json")).unwrap();
    let record: serde_json::Value = serde_json::from_str(&text).expect("gradient.json");
    println!("gradient.json: {text}");
    assert_eq!(number(&record["dynamic_weights_beta"]), 3.0, "{text}");
    let weights = numbers(&record["weights"]);
    assert_eq!(weights.len(), 2, "{text}");
    assert!((weights.iter().sum::<f64>() - 1.0).abs() <= 1e-12, "{text}");
    assert_eq!(numbers(&record["mix"]), mix, "{text}");
    assert_eq!(numbers(&record["response_residuals"]), residuals, "{text}");
    let energy = number(&record["energy"]);
    assert!(
        (energy - number(&record["eigenvalues"][0])).abs() <= 1e-10,
        "{text}"
    );
    let g = fb_io::npy::read_npy(&dir.join("gradient.npy")).unwrap();
    assert_eq!(g.shape, [3, 3], "water's atoms by axes");
    for axis in 0..3 {
        let sum: f64 = (0..3).map(|atom| g.data[atom + 3 * axis]).sum();
        assert!(sum.abs() <= 1e-8, "axis {axis}: {sum:e}");
    }
}

/// The dynamically weighted QD-NEVPT2 coupling's example: its SCF
/// converged; `nac.json`: PC, states [0, 1] with `pieces`,
/// `dynamic_weights_beta` 3, the two converged weights summing to 1 and
/// three mixes (h_PQ's ρ^PQ + q + u, d^CAS's and d^PT2's u) each summing
/// to 0 at 1e-12, the three solves' residuals under `[casscf]
/// response_tolerance`'s default 1e-10, and four pieces of water's three
/// atoms; `nac.npy` water's atoms by axes. The values are
/// `fb-mcscf`'s `nevpt2_coupling_device.rs`'s to check.
///
/// On the gate, beside [`rhf_example`]: the one example that runs
/// the DW CASSCF's gradient and coupling chains, the QD coupling's and the
/// DW QD gradient's and coupling's through the binary, in about 2.4 s.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn qd_nevpt2_dw_nac_example() {
    let dir = ran("example_qd_nevpt2_dw_nac", "qd_nevpt2_dw_nac.toml");
    scf_json(&dir);
    let text = std::fs::read_to_string(dir.join("nac.json")).unwrap();
    let record: serde_json::Value = serde_json::from_str(&text).expect("nac.json");
    println!("nac.json: {text}");
    let number = |v: &serde_json::Value| v.as_f64().unwrap();
    let numbers =
        |v: &serde_json::Value| -> Vec<f64> { v.as_array().unwrap().iter().map(number).collect() };
    assert_eq!(record["contraction"], "pc", "{text}");
    assert_eq!(numbers(&record["states"]), [0.0, 1.0], "{text}");
    assert_eq!(number(&record["dynamic_weights_beta"]), 3.0, "{text}");
    let weights = numbers(&record["weights"]);
    assert_eq!(weights.len(), 2, "{text}");
    assert!((weights.iter().sum::<f64>() - 1.0).abs() <= 1e-12, "{text}");
    let mixes = record["mix"].as_array().unwrap();
    assert_eq!(mixes.len(), 3, "{text}");
    for mix in mixes {
        assert!(numbers(mix).iter().sum::<f64>().abs() <= 1e-12, "{text}");
    }
    assert!(
        numbers(&record["residuals"]).iter().all(|r| *r <= 1e-10),
        "{text}"
    );
    for piece in ["numerator", "cas", "pt2", "csf"] {
        assert_eq!(
            record[piece].as_array().map(Vec::len),
            Some(3),
            "{piece}: {text}"
        );
    }
    let d = fb_io::npy::read_npy(&dir.join("nac.npy")).unwrap();
    assert_eq!(d.shape, [3, 3], "water's atoms by axes");
}

/// The SC-QD-NEVPT2 Hessian's example, QD state 1 of H4 over a
/// state average at 0.4/0.4/0.2, writes `hessian.npy`, the four atoms'
/// twelve coordinates square, symmetric bitwise; `hessian.json`, the state,
/// ρ summing to 1 and W = R_P R_Pᵀ's diagonal within 1e-12, three
/// eigenvalues ascending, the maxima and term (ii)'s share finite, six
/// frequencies; and `nevpt2_eigenvector_response`'s three files, its state,
/// its pairs' Z-vector residuals under `[casscf] response_tolerance`'s
/// default 1e-10, term (ii) twelve square and the three pairs' couplings.
/// The values are `nevpt2_hessian_device.rs`'s to check (an unequal
/// weights' QD Hessian against its golden on formaldehyde).
/// Slow: `nevpt2_hessian_device.rs`'
/// `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn qd_nevpt2_hessian_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_qd_nevpt2_hessian", "qd_nevpt2_hessian.toml");
    let h = fb_io::npy::read_npy(&dir.join("hessian.npy")).unwrap();
    assert_eq!(h.shape, [12, 12], "H4's coordinates square");
    for r in 0..12 {
        for c in 0..12 {
            let (a, b) = (h.data[r + 12 * c], h.data[c + 12 * r]);
            assert_eq!(a.to_bits(), b.to_bits(), "({r}, {c})");
        }
    }
    let text = std::fs::read_to_string(dir.join("hessian.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("hessian.json parses");
    println!("hessian.json: {text}");
    let numbers = |v: &serde_json::Value| -> Vec<f64> {
        (v.as_array().unwrap().iter())
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    assert_eq!(json["state"], 1, "{text}");
    assert_eq!(json["contraction"], "sc", "{text}");
    let (w, rho, eigenvalues) = (
        numbers(&json["w"]),
        numbers(&json["rho"]),
        numbers(&json["eigenvalues"]),
    );
    assert_eq!((w.len(), rho.len(), eigenvalues.len()), (9, 3, 3), "{text}");
    assert!((rho.iter().sum::<f64>() - 1.0).abs() <= 1e-12, "{text}");
    for (r, value) in rho.iter().enumerate() {
        assert!((w[4 * r] - value).abs() <= 1e-12, "ρ is diag W: {text}");
    }
    assert!(eigenvalues.is_sorted(), "{text}");
    for key in [
        "max_theta",
        "max_kappa_oo",
        "max_zeta",
        "max_zc",
        "term_ii_share",
    ] {
        assert!(
            json[key].as_f64().is_some_and(f64::is_finite),
            "{key}: {text}"
        );
    }
    assert_eq!(numbers(&json["frequencies"]).len(), 6, "H4's modes: {text}");
    let text = std::fs::read_to_string(dir.join("nevpt2_eigenvector_response.json")).unwrap();
    let record: serde_json::Value = serde_json::from_str(&text).expect("its record parses");
    println!("nevpt2_eigenvector_response.json: {text}");
    assert_eq!(record["state"], 1, "{text}");
    let residuals = numbers(&record["residuals"]);
    assert!(
        residuals.len() == 3 && residuals.iter().all(|r| *r <= 1e-10),
        "{text}"
    );
    let term = fb_io::npy::read_npy(&dir.join("nevpt2_eigenvector_response.npy")).unwrap();
    assert_eq!(term.shape, [12, 12], "term (ii)");
    let couplings = fb_io::npy::read_npy(&dir.join("nevpt2_couplings.npy")).unwrap();
    assert_eq!(couplings.shape, [3, 4, 3], "the pairs' couplings");
}

/// The uniform PC-QD-NEVPT2 Hessian's example, QD state 1 of skew
/// formaldehyde over its SA-3, writes `hessian.npy`, the four atoms' twelve
/// coordinates square, symmetric bitwise; `hessian.json`, PC, the state,
/// three eigenvalues ascending, the stacked metric's `lift_step`, none
/// under 1e-3 bohr, one `ket_lift_step` entry, the maxima and term (ii)'s
/// share finite, six frequencies; and `nevpt2_eigenvector_response`'s
/// files, `"perturbers": "uniform"`, its pairs' Z-vector residuals under
/// 1e-10, term (ii) twelve square. The values are
/// `qd_nevpt2_uniform_hessian_device.rs`'s to check (every state against
/// `nevpt2_hessian_uniform/`'s differences).
/// Slow: `nevpt2_hessian_device.rs`'
/// `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn qd_nevpt2_uniform_hessian_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran(
        "example_qd_nevpt2_uniform_hessian",
        "qd_nevpt2_uniform_hessian.toml",
    );
    let h = fb_io::npy::read_npy(&dir.join("hessian.npy")).unwrap();
    assert_eq!(h.shape, [12, 12], "formaldehyde's coordinates square");
    for r in 0..12 {
        for c in 0..12 {
            let (a, b) = (h.data[r + 12 * c], h.data[c + 12 * r]);
            assert_eq!(a.to_bits(), b.to_bits(), "({r}, {c})");
        }
    }
    let read = |name: &str| -> (serde_json::Value, String) {
        let text = std::fs::read_to_string(dir.join(name)).unwrap();
        println!("{name}: {text}");
        (
            serde_json::from_str(&text).expect("the record parses"),
            text,
        )
    };
    let (json, text) = read("hessian.json");
    assert_eq!(json["state"], 1, "{text}");
    assert_eq!(json["contraction"], "pc", "{text}");
    let eigenvalues: Vec<f64> = (json["eigenvalues"].as_array().unwrap().iter())
        .map(|x| x.as_f64().unwrap())
        .collect();
    assert!(eigenvalues.len() == 3 && eigenvalues.is_sorted(), "{text}");
    let steps = json["lift_step"].as_array().expect("lift_step by class");
    assert_eq!(steps.len(), 8, "{text}");
    for step in steps.iter().filter_map(serde_json::Value::as_f64) {
        assert!(step >= 1e-3, "t* {step}: {text}");
    }
    let stacked = json["ket_lift_step"].as_array().expect("the stack's");
    assert_eq!(stacked.len(), 1, "one stacked metric: {text}");
    for key in [
        "max_theta",
        "max_kappa_oo",
        "max_zeta",
        "max_zc",
        "term_ii_share",
    ] {
        assert!(
            json[key].as_f64().is_some_and(f64::is_finite),
            "{key}: {text}"
        );
    }
    assert_eq!(json["frequencies"].as_array().unwrap().len(), 6, "{text}");
    let (record, text) = read("nevpt2_eigenvector_response.json");
    assert_eq!(record["perturbers"], "uniform", "{text}");
    assert_eq!(record["state"], 1, "{text}");
    let residuals = record["residuals"].as_array().unwrap();
    assert!(
        residuals.len() == 3 && residuals.iter().all(|r| r.as_f64().unwrap() <= 1e-10),
        "{text}"
    );
    let term = fb_io::npy::read_npy(&dir.join("nevpt2_eigenvector_response.npy")).unwrap();
    assert_eq!(term.shape, [12, 12], "term (ii)");
}

/// The dynamically weighted PC-QD-NEVPT2 Hessian's example, QD
/// state 0 of H4 over a state average at β = 3, writes `hessian.npy`, the
/// four atoms' twelve coordinates square, symmetric bitwise;
/// `hessian.json`, PC, the state, `dynamic_weights_beta` 3, two converged
/// weights, distinct, the mix and ρ each summing to 1 within 1e-12, ρ
/// W = R_P R_Pᵀ's diagonal within 1e-12, two eigenvalues ascending, the
/// maxima and term (ii)'s share finite, PC's `kept`, six frequencies; and
/// `nevpt2_eigenvector_response`'s files, term (ii) twelve square. The
/// values are `nevpt2_dw_hessian_device.rs`'s to check (formaldehyde's
/// against `h2co_skew_ccpvdz_sa3_dw.json`'s differences).
/// Slow: `nevpt2_hessian_device.rs`'
/// `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn qd_nevpt2_dw_hessian_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_qd_nevpt2_dw_hessian", "qd_nevpt2_dw_hessian.toml");
    let h = fb_io::npy::read_npy(&dir.join("hessian.npy")).unwrap();
    assert_eq!(h.shape, [12, 12], "H4's coordinates square");
    for r in 0..12 {
        for c in 0..12 {
            let (a, b) = (h.data[r + 12 * c], h.data[c + 12 * r]);
            assert_eq!(a.to_bits(), b.to_bits(), "({r}, {c})");
        }
    }
    let text = std::fs::read_to_string(dir.join("hessian.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("hessian.json parses");
    println!("hessian.json: {text}");
    let numbers = |v: &serde_json::Value| -> Vec<f64> {
        (v.as_array().unwrap().iter())
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    assert_eq!(json["state"], 0, "{text}");
    assert_eq!(json["contraction"], "pc", "{text}");
    assert_eq!(json["dynamic_weights_beta"].as_f64(), Some(3.0), "{text}");
    let (weights, mix, w, rho, eigenvalues) = (
        numbers(&json["weights"]),
        numbers(&json["mix"]),
        numbers(&json["w"]),
        numbers(&json["rho"]),
        numbers(&json["eigenvalues"]),
    );
    let lens = (weights.len(), mix.len(), w.len(), rho.len());
    assert_eq!((lens, eigenvalues.len()), ((2, 2, 4, 2), 2), "{text}");
    for sums in [&weights, &mix, &rho] {
        assert!((sums.iter().sum::<f64>() - 1.0).abs() <= 1e-12, "{text}");
    }
    assert!(weights[0] != weights[1], "the weights are distinct: {text}");
    for (r, value) in rho.iter().enumerate() {
        assert!((w[3 * r] - value).abs() <= 1e-12, "ρ is diag W: {text}");
    }
    assert!(eigenvalues.is_sorted(), "{text}");
    for key in ["max_theta", "max_kappa_oo", "max_zc", "term_ii_share"] {
        assert!(
            json[key].as_f64().is_some_and(f64::is_finite),
            "{key}: {text}"
        );
    }
    assert!(json.get("kept").is_some(), "PC's kept: {text}");
    assert_eq!(numbers(&json["frequencies"]).len(), 6, "H4's modes: {text}");
    let term = fb_io::npy::read_npy(&dir.join("nevpt2_eigenvector_response.npy")).unwrap();
    assert_eq!(term.shape, [12, 12], "term (ii)");
}

/// The SC-NEVPT2 Hessian's example, HCN in its symmetry-adapted
/// coordinates, writes `hessian.npy`, the three atoms' nine coordinates
/// square, symmetric bitwise; `hessian.json`, SC, its `coordinates` the
/// key's rows exactly, its terms and the linear molecule's four
/// frequencies; `nevpt2_hessian_parts.npy`, the eleven parts nine square;
/// and `nevpt2_hessian_skeleton.npy`, nine square. The values are
/// `nevpt2_hessian_device.rs`'s to check (`hcn_sto3g` in the same
/// coordinates against its reference).
/// Slow: `nevpt2_hessian_device.rs`'
/// `the_sc_hessian_of_skew_formaldehyde_in_turned_coordinates_matches_the_reference`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn nevpt2_hessian_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_nevpt2_hessian", "nevpt2_hessian.toml");
    let h = fb_io::npy::read_npy(&dir.join("hessian.npy")).unwrap();
    assert_eq!(h.shape, [9, 9], "HCN's coordinates square");
    for r in 0..9 {
        for c in 0..9 {
            let (a, b) = (h.data[r + 9 * c], h.data[c + 9 * r]);
            assert_eq!(a.to_bits(), b.to_bits(), "({r}, {c})");
        }
    }
    let text = std::fs::read_to_string(dir.join("hessian.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("hessian.json parses");
    println!("hessian.json: {text}");
    assert_eq!(json["contraction"], "sc", "{text}");
    let config: toml::Table =
        toml::from_str(&std::fs::read_to_string(example("nevpt2_hessian.toml")).unwrap()).unwrap();
    let key = config["hessian"]["coordinates"].as_array().unwrap();
    let rows = json["coordinates"].as_array().expect("the key's rows");
    assert_eq!(rows.len(), 9, "{text}");
    for (row, want) in rows.iter().zip(key) {
        let (row, want) = (row.as_array().unwrap(), want.as_array().unwrap());
        assert!(
            row.iter()
                .zip(want)
                .all(|(a, b)| a.as_f64() == b.as_float()),
            "{text}"
        );
    }
    assert!(json["terms"]["skeleton"].is_array(), "{text}");
    let frequencies = json["frequencies"].as_array().unwrap();
    assert_eq!(frequencies.len(), 4, "the linear molecule's modes: {text}");
    let parts = fb_io::npy::read_npy(&dir.join("nevpt2_hessian_parts.npy")).unwrap();
    assert_eq!(
        parts.shape,
        [13, 9, 9],
        "the parts: PARTS, dynamic_first and dynamic_second included (#4158)"
    );
    let skeleton = fb_io::npy::read_npy(&dir.join("nevpt2_hessian_skeleton.npy")).unwrap();
    assert_eq!(skeleton.shape, [9, 9], "the skeleton");
    assert!(dir.join("nevpt2_hessian_response.json").is_file());
}

/// The CASSCF gradient's example writes both its files: `gradient.npy`,
/// water's three atoms by three axes, and `gradient.json`, its five terms
/// summing to `gradient.npy` within 1e-12 of its largest element (the
/// reassociation), its sum over the atoms under 1e-8 an axis (the
/// CASSCF's ‖g‖ under its 1e-8), and the root's energy and ‖g‖ beside
/// them; the values are `casscf_gradient_device.rs`'s.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `casscf_gradient_device.rs`' `h2o_gradient_matches_pyscfs_df_casscf` is
/// its fast representative, and [`rhf_example`] the gate's run of an
/// example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn casscf_gradient_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_casscf_gradient", "casscf_gradient.toml");
    let g = fb_io::npy::read_npy(&dir.join("gradient.npy")).unwrap();
    assert_eq!(g.shape, [3, 3], "water's atoms by axes");
    let text = std::fs::read_to_string(dir.join("gradient.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("gradient.json parses");
    println!("gradient.json: {text}");
    let terms = json["terms"].as_object().expect("the terms");
    assert_eq!(terms.len(), 5, "{text}");
    let largest = max_abs(&g.data);
    for a in 0..3 {
        for k in 0..3 {
            let sum: f64 = (terms.values()).map(|t| t[a][k].as_f64().unwrap()).sum();
            // `.npy` reads in Fortran order: atom a's axis k at a + 3 k.
            let miss = (sum - g.data[a + 3 * k]).abs();
            assert!(miss <= 1e-12 * largest, "atom {a}, axis {k}: {miss:e}");
        }
    }
    for k in 0..3 {
        let sum = json["sum_over_atoms"][k].as_f64().unwrap();
        assert!(sum.abs() < 1e-8, "the sum over atoms: {text}");
    }
    assert!(json["energy"].as_f64().unwrap() < 0.0, "{text}");
    assert!(json["gradient_norm"].as_f64().unwrap() < 1e-8, "{text}");
    assert!(dir.join("casscf.json").exists(), "the CASSCF's files too");
    assert!(
        !dir.join("casscf_densities.npy").exists(),
        "the pass's files are off"
    );
}

/// The state-averaged CASSCF gradient's example writes `gradient.npy`,
/// water's three atoms by three axes, and `gradient.json`, its sum over the
/// atoms under 1e-8 an axis (the CASSCF's ‖g‖ under its 1e-8), root 1 at
/// the weights (0.7, 0.3), and the Z-vector's true residual under its
/// `response_tolerance` beside its products; the values are
/// `casscf_gradient_device.rs`'s.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `casscf_gradient_device.rs`'
/// `formaldehyde_sa2_roots_match_pyscfs_sacasscf` is its fast
/// representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn casscf_sa_gradient_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_casscf_sa_gradient", "casscf_sa_gradient.toml");
    let g = fb_io::npy::read_npy(&dir.join("gradient.npy")).unwrap();
    assert_eq!(g.shape, [3, 3], "water's atoms by axes");
    let text = std::fs::read_to_string(dir.join("gradient.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("gradient.json parses");
    println!("gradient.json: {text}");
    for k in 0..3 {
        let sum = json["sum_over_atoms"][k].as_f64().unwrap();
        assert!(sum.abs() < 1e-8, "the sum over atoms: {text}");
    }
    assert_eq!(json["root"], 1, "{text}");
    let weights = json["weights"].as_array().expect("the weights");
    let weights: Vec<f64> = weights.iter().map(|w| w.as_f64().unwrap()).collect();
    assert_eq!(weights, [0.7, 0.3], "{text}");
    assert!(
        json["response_residual"].as_f64().unwrap() <= 1e-10,
        "{text}"
    );
    assert!(json["response_products"].as_u64().unwrap() > 0, "{text}");
    assert!(
        !dir.join("casscf_z_orbital.npy").exists(),
        "the response's files are off"
    );
}

/// The CASSCF Hessian's example writes both its files: `hessian.npy`,
/// water's nine coordinates square, symmetric bitwise, and
/// `hessian.json`, its three parts by name summing to the file within half
/// its `asymmetry` ([`PAIR_MEAN`]) plus 1e-12 of the sum's reassociation,
/// the root's energy and ‖g‖, the CP columns' record, three frequencies,
/// the dipole derivative and an intensity a frequency; the values are
/// `casscf_hessian_device.rs`'s.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `casscf_hessian_device.rs`'
/// `the_stretched_waters_hessian_matches_the_fixture` is its fast
/// representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn casscf_hessian_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_casscf_hessian", "casscf_hessian.toml");
    let h = fb_io::npy::read_npy(&dir.join("hessian.npy")).unwrap();
    assert_eq!(h.shape, [9, 9], "water's coordinates square");
    let at = |r: usize, c: usize| h.data[r + 9 * c];
    for r in 0..9 {
        for c in 0..9 {
            assert_eq!(at(r, c).to_bits(), at(c, r).to_bits(), "({r}, {c})");
        }
    }
    let text = std::fs::read_to_string(dir.join("hessian.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("hessian.json parses");
    println!("hessian.json: {text}");
    let terms = json["terms"].as_object().expect("terms = true writes them");
    let names: BTreeSet<&str> = terms.keys().map(String::as_str).collect();
    assert_eq!(
        names,
        BTreeSet::from(["connection", "explicit", "response"]),
        "{text}"
    );
    let mut summed = [0.0; 81];
    for term in terms.values() {
        for (r, row) in term.as_array().unwrap().iter().enumerate() {
            for (c, v) in row.as_array().unwrap().iter().enumerate() {
                summed[9 * r + c] += v.as_f64().unwrap();
            }
        }
    }
    let asymmetry = json["asymmetry"].as_f64().unwrap();
    let largest = max_abs(&h.data);
    let worst = (0..81).fold(0.0_f64, |m, i| m.max((summed[i] - at(i / 9, i % 9)).abs()));
    assert!(
        worst <= PAIR_MEAN * asymmetry + 1e-12 * largest,
        "{worst:e}, asymmetry {asymmetry:e}"
    );
    assert!(json["energy"].as_f64().unwrap() < 0.0, "{text}");
    assert!(json["gradient_norm"].as_f64().unwrap() < 1e-8, "{text}");
    assert!(json["cp"]["products"].as_u64().unwrap() > 0, "{text}");
    assert!(json["cp"]["residual"].as_f64().unwrap() < 1e-6, "{text}");
    let frequencies = json["frequencies"].as_array().expect("the frequencies");
    assert_eq!(frequencies.len(), 3, "water's three modes: {text}");
    casscf_dipole_and_intensities(&json, &text);
    assert!(dir.join("casscf.json").exists(), "the CASSCF's files too");
    assert!(
        !dir.join("casscf_lambda_orbital.npy").exists(),
        "the response's files are off"
    );
}

/// The state-averaged CASSCF Hessian's example writes both its files:
/// `hessian.npy`, water's nine coordinates square, symmetric bitwise, and
/// `hessian.json`, root 1 at the weights (0.7, 0.3), its five parts by
/// name summing, `lxlambda_lambda` with its transpose, to the file within
/// half its `asymmetry` ([`PAIR_MEAN`]) plus 1e-12 of the sum's
/// reassociation, the Z-vector's true residual under its
/// `response_tolerance` beside its products, the CP columns' record, three
/// frequencies, the dipole derivative and an intensity a frequency; the
/// values are `casscf_hessian_device.rs`'s.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `casscf_hessian_device.rs`'
/// `the_stretched_waters_hessian_matches_the_fixture` is its representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn casscf_sa_hessian_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_casscf_sa_hessian", "casscf_sa_hessian.toml");
    let h = fb_io::npy::read_npy(&dir.join("hessian.npy")).unwrap();
    assert_eq!(h.shape, [9, 9], "water's coordinates square");
    let at = |r: usize, c: usize| h.data[r + 9 * c];
    for r in 0..9 {
        for c in 0..9 {
            assert_eq!(at(r, c).to_bits(), at(c, r).to_bits(), "({r}, {c})");
        }
    }
    let text = std::fs::read_to_string(dir.join("hessian.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("hessian.json parses");
    println!("hessian.json: {text}");
    assert_eq!(json["root"], 1, "{text}");
    let weights = json["weights"].as_array().expect("the weights");
    let weights: Vec<f64> = weights.iter().map(|w| w.as_f64().unwrap()).collect();
    assert_eq!(weights, [0.7, 0.3], "{text}");
    let terms = json["terms"].as_object().expect("terms = true writes them");
    let names: BTreeSet<&str> = terms.keys().map(String::as_str).collect();
    assert_eq!(
        names,
        BTreeSet::from([
            "exy",
            "lxlambda_lambda",
            "root_hessian",
            "third",
            "rotation"
        ]),
        "{text}"
    );
    let mut summed = [0.0; 81];
    for (name, term) in terms {
        for (r, row) in term.as_array().unwrap().iter().enumerate() {
            for (c, v) in row.as_array().unwrap().iter().enumerate() {
                let v = v.as_f64().unwrap();
                summed[9 * r + c] += v;
                if name == "lxlambda_lambda" {
                    summed[9 * c + r] += v;
                }
            }
        }
    }
    let asymmetry = json["asymmetry"].as_f64().unwrap();
    let largest = max_abs(&h.data);
    let worst = (0..81).fold(0.0_f64, |m, i| m.max((summed[i] - at(i / 9, i % 9)).abs()));
    assert!(
        worst <= PAIR_MEAN * asymmetry + 1e-12 * largest,
        "{worst:e}, asymmetry {asymmetry:e}"
    );
    assert!(json["energy"].as_f64().unwrap() < 0.0, "{text}");
    assert!(json["gradient_norm"].as_f64().unwrap() < 1e-8, "{text}");
    assert!(json["z"]["residual"].as_f64().unwrap() <= 1e-10, "{text}");
    assert!(json["z"]["products"].as_u64().unwrap() > 0, "{text}");
    assert!(json["cp"]["products"].as_u64().unwrap() > 0, "{text}");
    assert!(json["cp"]["residual"].as_f64().unwrap() < 1e-6, "{text}");
    let frequencies = json["frequencies"].as_array().expect("the frequencies");
    assert_eq!(frequencies.len(), 3, "water's three modes: {text}");
    casscf_dipole_and_intensities(&json, &text);
}

/// A CASSCF `hessian.json`'s `dipole_derivative`, water's nine rows of
/// three, summing over the atoms to the charge times the identity, zero
/// for the neutral water, within 1e-7 e an element, and its
/// `intensities`, one a frequency, none negative; no `notice`.
fn casscf_dipole_and_intensities(json: &serde_json::Value, text: &str) {
    let rows = json["dipole_derivative"]
        .as_array()
        .expect("dipole_derivative");
    assert_eq!(rows.len(), 9, "{text}");
    let mut sums = [0.0_f64; 9];
    for (x, row) in rows.iter().enumerate() {
        let row = row.as_array().unwrap();
        assert_eq!(row.len(), 3, "{text}");
        for (c, v) in row.iter().enumerate() {
            sums[3 * (x % 3) + c] += v.as_f64().unwrap();
        }
    }
    assert!(
        sums.iter().all(|s| s.abs() < 1e-7),
        "dipole sums {sums:?}: {text}"
    );
    let intensities = json["intensities"].as_array().expect("intensities");
    assert_eq!(intensities.len(), 3, "an intensity a frequency: {text}");
    assert!(
        intensities
            .iter()
            .all(|i| i.as_f64().is_some_and(|i| i >= 0.0)),
        "{text}"
    );
    assert!(json.get("notice").is_none(), "{text}");
}

/// The dynamically weighted CASSCF Hessian's example writes
/// `hessian.npy`, water's coordinates square and exactly symmetric, and
/// `hessian.json`: root 0, β, the converged weights summing to 1, v of a
/// weight a root summing to 1 at 1e-12, its seven terms, which with
/// `lxlambda_lambda`'s transpose sum to the total within half the
/// asymmetry ([`PAIR_MEAN`]), every root's Z-vector and the CP columns'
/// records, and three frequencies, with its dipole derivative and
/// intensities as the fixed-weight examples'
/// (`casscf_dipole_and_intensities`); the values are
/// `casscf_dw_hessian_device.rs`'s.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `fb-mcscf`'s `casscf_hessian_roots_device.rs`'
/// `a_state_averages_root_matches_the_fixture` is its fast representative,
/// and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn casscf_dw_hessian_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_casscf_dw_hessian", "casscf_dw_hessian.toml");
    let h = fb_io::npy::read_npy(&dir.join("hessian.npy")).unwrap();
    assert_eq!(h.shape, [9, 9], "water's coordinates square");
    let at = |r: usize, c: usize| h.data[r + 9 * c];
    for r in 0..9 {
        for c in 0..9 {
            assert_eq!(at(r, c).to_bits(), at(c, r).to_bits(), "({r}, {c})");
        }
    }
    let text = std::fs::read_to_string(dir.join("hessian.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("hessian.json parses");
    println!("hessian.json: {text}");
    assert_eq!(json["root"], 0, "{text}");
    assert_eq!(json["dynamic_weights_beta"], 3.0, "{text}");
    let sum = |key: &str| -> f64 {
        let values = json[key]
            .as_array()
            .unwrap_or_else(|| panic!("{key}: {text}"));
        assert_eq!(values.len(), 2, "{key} a root: {text}");
        values.iter().map(|w| w.as_f64().unwrap()).sum()
    };
    assert!((sum("weights") - 1.0).abs() < 1e-12, "{text}");
    assert!((sum("mix") - 1.0).abs() < 1e-12, "{text}");
    let terms = json["terms"].as_object().expect("terms = true writes them");
    let names: BTreeSet<&str> = terms.keys().map(String::as_str).collect();
    assert_eq!(
        names,
        BTreeSet::from([
            "exy",
            "lxlambda_lambda",
            "root_hessian",
            "third",
            "rotation",
            "dynamic_first",
            "dynamic_second"
        ]),
        "{text}"
    );
    let mut summed = [0.0; 81];
    for (name, term) in terms {
        for (r, row) in term.as_array().unwrap().iter().enumerate() {
            for (c, v) in row.as_array().unwrap().iter().enumerate() {
                let v = v.as_f64().unwrap();
                summed[9 * r + c] += v;
                if name == "lxlambda_lambda" {
                    summed[9 * c + r] += v;
                }
            }
        }
    }
    let asymmetry = json["asymmetry"].as_f64().unwrap();
    let largest = max_abs(&h.data);
    let worst = (0..81).fold(0.0_f64, |m, i| m.max((summed[i] - at(i / 9, i % 9)).abs()));
    assert!(
        worst <= PAIR_MEAN * asymmetry + 1e-12 * largest,
        "{worst:e}, asymmetry {asymmetry:e}"
    );
    assert!(json["energy"].as_f64().unwrap() < 0.0, "{text}");
    assert!(json["gradient_norm"].as_f64().unwrap() < 1e-8, "{text}");
    assert!(json["z"]["residual"].as_f64().unwrap() <= 1e-10, "{text}");
    assert!(json["cp"]["products"].as_u64().unwrap() > 0, "{text}");
    assert!(json["cp"]["residual"].as_f64().unwrap() < 1e-6, "{text}");
    let frequencies = json["frequencies"].as_array().expect("the frequencies");
    assert_eq!(frequencies.len(), 3, "water's three modes: {text}");
    casscf_dipole_and_intensities(&json, &text);
}

/// The dynamically weighted CASSCF gradient's example writes
/// `gradient.npy`, water's three atoms by three axes, and `gradient.json`:
/// its sum over the atoms under 1e-8 an axis (the CASSCF's ‖g‖ under its
/// 1e-8), root 0, β, the converged weights summing to 1 and decreasing
/// with the energy, v of a weight a root summing to 1 at 1e-12, and each
/// root's Z-vector true residual under its `response_tolerance`; the values
/// are `casscf_dw_gradient_device.rs`'s.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `fb-mcscf`'s `dynamic_response_device.rs`'
/// `stretched_water_dynamic_weights_correction` is its fast representative,
/// and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn casscf_dw_gradient_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_casscf_dw_gradient", "casscf_dw_gradient.toml");
    let g = fb_io::npy::read_npy(&dir.join("gradient.npy")).unwrap();
    assert_eq!(g.shape, [3, 3], "water's atoms by axes");
    let text = std::fs::read_to_string(dir.join("gradient.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("gradient.json parses");
    println!("gradient.json: {text}");
    for k in 0..3 {
        let sum = json["sum_over_atoms"][k].as_f64().unwrap();
        assert!(sum.abs() < 1e-8, "the sum over atoms: {text}");
    }
    assert_eq!(json["root"], 0, "{text}");
    assert_eq!(json["dynamic_weights_beta"].as_f64(), Some(3.0), "{text}");
    let numbers = |key: &str| -> Vec<f64> {
        (json[key].as_array().expect(key).iter())
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    let (weights, mix) = (numbers("weights"), numbers("mix"));
    assert!((weights.iter().sum::<f64>() - 1.0).abs() <= 1e-12, "{text}");
    assert!(weights[0] > weights[1], "{text}");
    assert_eq!(mix.len(), 2, "{text}");
    assert!((mix.iter().sum::<f64>() - 1.0).abs() <= 1e-12, "{text}");
    let residuals = numbers("response_residuals");
    assert_eq!(residuals.len(), 2, "{text}");
    assert!(residuals.iter().all(|r| *r <= 1e-10), "{text}");
}

/// The dynamically weighted coupling's example writes `nac.npy`, water's
/// three atoms by three axes, and `nac.json`: the pair (0, 1), β, the
/// converged weights summing to 1 and decreasing with the energy, u of a
/// weight a root summing to 0 at 1e-12, the numerator's sum over the atoms
/// under 1e-8 an axis, and the largest true residual under the
/// gap-scaled 1e-10; the values are `casscf_dw_gradient_device.rs`'s.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `fb-mcscf`'s `dynamic_response_device.rs`'
/// `stretched_water_dynamic_weights_correction` is its fast representative,
/// and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn casscf_dw_nac_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_casscf_dw_nac", "casscf_dw_nac.toml");
    let d = fb_io::npy::read_npy(&dir.join("nac.npy")).unwrap();
    assert_eq!(d.shape, [3, 3], "water's atoms by axes");
    let text = std::fs::read_to_string(dir.join("nac.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("nac.json parses");
    println!("nac.json: {text}");
    let states = (json["states"][0].as_u64(), json["states"][1].as_u64());
    assert_eq!(states, (Some(0), Some(1)), "{text}");
    assert_eq!(json["dynamic_weights_beta"].as_f64(), Some(3.0), "{text}");
    let numbers = |key: &str| -> Vec<f64> {
        (json[key].as_array().expect(key).iter())
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    let (weights, u) = (numbers("weights"), numbers("mix"));
    assert!((weights.iter().sum::<f64>() - 1.0).abs() <= 1e-12, "{text}");
    assert!(weights[0] > weights[1], "{text}");
    assert_eq!(u.len(), 2, "{text}");
    assert!(u.iter().sum::<f64>().abs() <= 1e-12, "{text}");
    for k in 0..3 {
        let sum: f64 = (0..3)
            .map(|a| json["numerator"][a][k].as_f64().unwrap())
            .sum();
        assert!(sum.abs() < 1e-8, "the numerator's sum over atoms: {text}");
    }
    let gap = json["gap"].as_f64().unwrap();
    let tolerance = 1e-10 * gap.abs().clamp(1e-2, 1.0);
    assert!(
        json["response_residual"].as_f64().unwrap() <= tolerance,
        "{text}"
    );
}

/// The coupling's example writes `nac.npy`, water's three atoms by three
/// axes, and `nac.json`: the pair (0, 1), E_1 − E_0 its gap, the default
/// options, the total h_IJ / gap + d^CSF of the record's numerator and CSF
/// term to 1e-12 of its largest, the numerator's sum over the atoms under
/// 1e-8 an axis (h_IJ is translation-invariant, at the CASSCF's ‖g‖ under
/// 1e-8), and the Z-vector's true residual under the gap-scaled 1e-10;
/// the values are `casscf_nac_device.rs`'s.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `casscf_nac_device.rs`'
/// `skew_formaldehyde_coupling_matches_pyscfs_and_is_antisymmetric` is its
/// fast representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn casscf_nac_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_casscf_nac", "casscf_nac.toml");
    let d = fb_io::npy::read_npy(&dir.join("nac.npy")).unwrap();
    assert_eq!(d.shape, [3, 3], "water's atoms by axes");
    let text = std::fs::read_to_string(dir.join("nac.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("nac.json parses");
    println!("nac.json: {text}");
    assert_eq!(
        (json["states"][0].as_u64(), json["states"][1].as_u64()),
        (Some(0), Some(1)),
        "{text}"
    );
    assert_eq!(json["mult_ediff"], false, "{text}");
    assert_eq!(json["use_etfs"], false, "{text}");
    let energies = json["energies"].as_array().expect("the energies");
    let (e0, e1) = (energies[0].as_f64().unwrap(), energies[1].as_f64().unwrap());
    let gap = json["gap"].as_f64().unwrap();
    assert!(e1 > e0 && (gap - (e1 - e0)).abs() <= 1e-15, "{text}");
    let largest = max_abs(&d.data);
    for a in 0..3 {
        for k in 0..3 {
            let h = json["numerator"][a][k].as_f64().unwrap();
            let csf = json["csf"][a][k].as_f64().unwrap();
            // `.npy` reads in Fortran order: atom a's axis k at a + 3 k.
            let miss = (h / gap + csf - d.data[a + 3 * k]).abs();
            assert!(miss <= 1e-12 * largest, "atom {a}, axis {k}: {miss:e}");
        }
    }
    for k in 0..3 {
        let sum: f64 = (0..3)
            .map(|a| json["numerator"][a][k].as_f64().unwrap())
            .sum();
        assert!(sum.abs() < 1e-8, "the numerator's sum over atoms: {text}");
    }
    let tolerance = 1e-10 * gap.abs().clamp(1e-2, 1.0);
    let residual = json["response_residual"].as_f64().unwrap();
    assert!(residual <= tolerance, "{text}");
    assert!(json["response_products"].as_u64().unwrap() > 0, "{text}");
    assert!(
        !dir.join("casscf_csf_matrix.npy").exists(),
        "the pass's files are off"
    );
}

/// The DF-MP2 gradient's example writes both its files: `gradient.npy`,
/// water's three atoms by three axes, and `gradient.json`, its sum over
/// the atoms under 1e-8 an axis (`docs/mp2_gradient.md`, "The bars") and
/// the Z-vector's residual beside the SCF's.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `mp2_gradient_device.rs`' `waters_gradient_matches_the_reference` is its
/// fast representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn mp2_gradient_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_mp2_gradient", "mp2_gradient.toml");
    let g = fb_io::npy::read_npy(&dir.join("gradient.npy")).unwrap();
    assert_eq!(g.shape, [3, 3], "water's atoms by axes");
    let text = std::fs::read_to_string(dir.join("gradient.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("gradient.json parses");
    println!("gradient.json: {text}");
    for k in 0..3 {
        let sum = json["sum_over_atoms"][k].as_f64().unwrap();
        assert!(sum.abs() < 1e-8, "the sum over atoms: {text}");
    }
    let response = json["response_residual"].as_f64().unwrap();
    assert!(response < 1e-9 && json["residual"].is_number(), "{text}");
    assert!(dir.join("mp2.json").exists(), "the energy's files too");
    assert!(
        !dir.join("mp2_fitted_store.npy").exists(),
        "the store is off"
    );
}

/// The cubic's example (`docs/cubic.md`, "The bars"): the Hessian's
/// files beside its own; `cubic.npy`, water's nine coordinates cubed,
/// symmetric bitwise under every permutation; its `asymmetry` and
/// `sum_rule` each under 1e-7 of its largest element, the asymmetry the
/// rounding of the groups' sums and the sum rule the CPHF's first-order
/// term over the atoms, `n_atom · 12 τ ‖B^yz‖ / λ_min` at τ = 1e-10, and the
/// sum rule the file's own, recomputed; `terms` holding the four groups,
/// each group's file summing to the tensor within five sixths of its
/// asymmetry ([`ORBIT_MEAN`]) and 1e-12 of its largest element (the
/// reassociation); and the normal modes' three frequencies, the
/// Hessian's, with `phi` three cubed.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `cubic_device.rs`' `the_skew_water_matches_the_hessians_difference` is
/// its fast representative, and [`rhf_example`] the gate's run of an
/// example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn cubic_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_cubic", "cubic.toml");
    energy_at_bar(&dir, WATER_ENERGY);
    for file in ["gradient.npy", "hessian.npy", "hessian.json"] {
        assert!(dir.join(file).exists(), "{file} is written");
    }
    let e = fb_io::npy::read_npy(&dir.join("cubic.npy")).unwrap();
    assert_eq!(e.shape, [9, 9, 9], "water's coordinates cubed");
    // Symmetric, so its Fortran order reads as its C order.
    let at = |a: usize, b: usize, c: usize| e.data[(a * 9 + b) * 9 + c];
    for a in 0..9 {
        for b in 0..9 {
            for c in 0..9 {
                let v = at(a, b, c).to_bits();
                for w in [
                    at(a, c, b),
                    at(b, a, c),
                    at(b, c, a),
                    at(c, a, b),
                    at(c, b, a),
                ] {
                    assert_eq!(v, w.to_bits(), "({a}, {b}, {c})");
                }
            }
        }
    }
    let largest = max_abs(&e.data);
    let text = std::fs::read_to_string(dir.join("cubic.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("cubic.json parses");
    println!("cubic.json: {text}");
    let (asymmetry, sum_rule) = (
        json["asymmetry"].as_f64().unwrap(),
        json["sum_rule"].as_f64().unwrap(),
    );
    println!(
        "max |E| = {largest:e}, asymmetry {asymmetry:e}, sum rule {sum_rule:e}, bar {:e}",
        1e-7 * largest
    );
    assert!(asymmetry <= 1e-7 * largest, "asymmetry {asymmetry:e}");
    assert!(sum_rule <= 1e-7 * largest, "sum rule {sum_rule:e}");
    let recomputed = (0..3)
        .flat_map(|k| (0..81).map(move |yz| (k, yz)))
        .map(|(k, yz)| {
            (0..3)
                .map(|a| e.data[(3 * a + k) * 81 + yz])
                .sum::<f64>()
                .abs()
        })
        .fold(0.0, f64::max);
    assert_eq!(sum_rule, recomputed);
    let terms = json["terms"].as_object().expect("terms = true writes them");
    let names: BTreeSet<&str> = terms.keys().map(String::as_str).collect();
    assert_eq!(names, BTreeSet::from(["e0", "e1", "e2", "e3"]), "{text}");
    let mut summed = [0.0; 729];
    for name in &names {
        let group = fb_io::npy::read_npy(&dir.join(format!("cubic_{name}.npy"))).unwrap();
        assert_eq!(group.shape, [9, 9, 9], "{name}");
        for (s, g) in summed.iter_mut().zip(&group.data) {
            *s += g;
        }
    }
    let worst = max_abs_difference(&summed, &e.data);
    assert!(
        worst <= ORBIT_MEAN * asymmetry + 1e-12 * largest,
        "max |Σ groups − cubic.npy| = {worst:e}"
    );
    let modes = &json["normal_modes"];
    assert_eq!(modes["frequencies"].as_array().unwrap().len(), 3, "{text}");
    assert_eq!(modes["phi"].as_array().unwrap().len(), 3, "{text}");
    assert_eq!(modes["phi_cm"].as_array().unwrap().len(), 3, "{text}");
    assert_eq!(modes["modes"].as_array().unwrap().len(), 9, "{text}");
}

/// The state-specific CASSCF cubic's example (`docs/casscf_cubic.md`,
/// "The bars"), check (a): `cubic.npy` against the total the chain
/// committed at the same config (`tests/data/casscf_cubic_example.npy`)
/// within 1e-9 of its largest element, two independently converged solves
/// at `conv_tol_grad` 1e-10 and τ 1e-11; symmetric bitwise; `cubic.json`'s
/// `root` 0, `response_residual` within `[casscf] response_tolerance`,
/// and its asymmetry and sum rule under `residual_estimate`, S of "The
/// residuals", which bounds each to first order in the solves; the four
/// groups summing to it within five sixths of its asymmetry
/// ([`ORBIT_MEAN`]) and 1e-12 of its largest element; three modes.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `casscf_cubic_device.rs`' `the_planned_cubic_is_the_harnesss_and_round_trips`
/// is its fast representative, and [`rhf_example`] the gate's run of an
/// example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn casscf_cubic_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_casscf_cubic", "casscf_cubic.toml");
    let e = fb_io::npy::read_npy(&dir.join("cubic.npy")).unwrap();
    assert_eq!(e.shape, [9, 9, 9], "water's coordinates cubed");
    let want = fb_io::npy::read_npy(&data("casscf_cubic_example.npy")).unwrap();
    let largest = max_abs(&want.data);
    let worst = max_abs_difference(&e.data, &want.data);
    println!("cubic.npy against the committed total: {worst:e} of {largest:e}");
    assert!(
        largest > 0.0 && worst <= 1e-9 * largest,
        "check (a): {worst:e}"
    );
    let at = |a: usize, b: usize, c: usize| e.data[(a * 9 + b) * 9 + c];
    for (a, b, c) in (0..729).map(|i| (i / 81, (i / 9) % 9, i % 9)) {
        for w in [
            at(a, c, b),
            at(b, a, c),
            at(b, c, a),
            at(c, a, b),
            at(c, b, a),
        ] {
            assert_eq!(at(a, b, c).to_bits(), w.to_bits(), "({a}, {b}, {c})");
        }
    }
    let text = std::fs::read_to_string(dir.join("cubic.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("cubic.json parses");
    println!("cubic.json: {text}");
    let number = |key: &str| {
        json[key]
            .as_f64()
            .unwrap_or_else(|| panic!("{key}: {text}"))
    };
    assert_eq!(json["root"], 0, "{text}");
    let residual = number("response_residual");
    assert!(residual > 0.0 && residual <= 1e-11, "{text}");
    let (asymmetry, s) = (number("asymmetry"), number("residual_estimate"));
    assert!(asymmetry <= s && number("sum_rule") <= s, "{text}");
    let mut summed = [0.0; 729];
    for name in ["e3", "e2", "e1", "e0"] {
        let group = fb_io::npy::read_npy(&dir.join(format!("cubic_{name}.npy"))).unwrap();
        for (s, g) in summed.iter_mut().zip(&group.data) {
            *s += g;
        }
    }
    let worst = max_abs_difference(&summed, &e.data);
    assert!(
        worst <= ORBIT_MEAN * asymmetry + 1e-12 * largest,
        "max |Σ groups − cubic.npy| = {worst:e}"
    );
    let modes = &json["normal_modes"];
    assert_eq!(modes["frequencies"].as_array().unwrap().len(), 3, "{text}");
    for file in ["casscf.json", "hessian.npy", "hessian.json"] {
        assert!(dir.join(file).exists(), "{file} is written");
    }
}

/// The SC-NEVPT2 cubic's example (`docs/nevpt2_cubic.md`, "The bars"),
/// [`nevpt2_cubic_examples`]'s checks.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `nevpt2_cubic_response_device.rs`'
/// `every_coordinate_that_populates_an_empty_perturber_is_named` is its
/// fast representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn nevpt2_cubic_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    nevpt2_cubic_examples("nevpt2_cubic", "sc");
}

/// The PC-NEVPT2 cubic's example (`docs/nevpt2_cubic.md`, "The bars"),
/// [`nevpt2_cubic_examples`]'s checks, `cubic.json`'s `pc_floor` 1e-10 and
/// each class's `kept`.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `nevpt2_cubic_host.rs`'
/// `one_roots_sc_and_pc_cubics_plan_their_steps_after_the_hessians` is its
/// fast representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn nevpt2_pc_cubic_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    nevpt2_cubic_examples("nevpt2_pc_cubic", "pc");
}

/// The one-root NEVPT2 cubic's example `examples/<name>.toml` under
/// `contraction`: `cubic.npy` against the total the chain committed at
/// the same config (`tests/data/<name>_example.npy`) within 1e-9 of its
/// largest element (two independently converged solves); symmetric
/// bitwise; its sum over the atoms on each index under 1e-7 hartree/bohr³
/// (translational invariance at the device bar); `cubic.json`'s
/// `contraction`, `response_residual` within `[casscf]
/// response_tolerance`, and its asymmetry under `residual_estimate`; the
/// ten terms summing to it within five sixths of its asymmetry
/// ([`ORBIT_MEAN`]) and 1e-12 of its largest element; three modes.
fn nevpt2_cubic_examples(name: &str, contraction: &str) {
    let dir = ran(&format!("example_{name}"), &format!("{name}.toml"));
    let e = fb_io::npy::read_npy(&dir.join("cubic.npy")).unwrap();
    assert_eq!(e.shape, [9, 9, 9], "water's coordinates cubed");
    let want = fb_io::npy::read_npy(&data(&format!("{name}_example.npy"))).unwrap();
    let largest = max_abs(&want.data);
    let worst = max_abs_difference(&e.data, &want.data);
    println!("cubic.npy against the committed total: {worst:e} of {largest:e}");
    assert!(
        largest > 0.0 && worst <= 1e-9 * largest,
        "check (a): {worst:e}"
    );
    let at = |a: usize, b: usize, c: usize| e.data[(a * 9 + b) * 9 + c];
    for (a, b, c) in (0..729).map(|i| (i / 81, (i / 9) % 9, i % 9)) {
        for w in [at(a, c, b), at(b, a, c), at(c, a, b)] {
            assert_eq!(at(a, b, c).to_bits(), w.to_bits(), "({a}, {b}, {c})");
        }
    }
    let mut sum_rule = 0.0_f64;
    for (k, b, c) in (0..243).map(|i| (i / 81, (i / 9) % 9, i % 9)) {
        let over: f64 = (0..3).map(|atom| at(3 * atom + k, b, c)).sum();
        sum_rule = sum_rule.max(over.abs());
    }
    assert!(sum_rule <= 1e-7, "the sum over the atoms {sum_rule:e}");
    let text = std::fs::read_to_string(dir.join("cubic.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("cubic.json parses");
    println!("cubic.json: {text}");
    let number = |key: &str| {
        json[key]
            .as_f64()
            .unwrap_or_else(|| panic!("{key}: {text}"))
    };
    assert_eq!(json["contraction"], contraction, "{text}");
    if contraction == "pc" {
        assert_eq!(json["pc_floor"].as_f64(), Some(1e-10), "{text}");
        let kept = json["kept"].as_array().expect("each class's kept");
        assert_eq!(kept.len(), 8, "{text}");
    }
    let residual = number("response_residual");
    assert!(residual > 0.0 && residual <= 1e-10, "{text}");
    let asymmetry = number("asymmetry");
    assert!(asymmetry <= number("residual_estimate"), "{text}");
    let mut summed = [0.0; 729];
    let terms = [
        "e3",
        "skeleton",
        "cas",
        "z_terms",
        "skeleton_second",
        "rotation",
        "product",
        "koo_rows",
        "multiplier_z",
        "multiplier_zc",
    ];
    for name in terms {
        let term = fb_io::npy::read_npy(&dir.join(format!("cubic_{name}.npy"))).unwrap();
        for (s, t) in summed.iter_mut().zip(&term.data) {
            *s += t;
        }
        assert!(json["terms"][name]["norm"].is_number(), "{name}: {text}");
    }
    let worst = max_abs_difference(&summed, &e.data);
    assert!(
        worst <= ORBIT_MEAN * asymmetry + 1e-12 * largest,
        "max |Σ terms − cubic.npy| = {worst:e}"
    );
    let modes = &json["normal_modes"];
    assert_eq!(modes["frequencies"].as_array().unwrap().len(), 3, "{text}");
    for file in ["casscf.json", "hessian.npy", "hessian.json"] {
        assert!(dir.join(file).exists(), "{file} is written");
    }
}

/// A state average's CASSCF cubic's example (`docs/casscf_cubic.md`,
/// "The bars"), check (a): `cubic.npy` against the total the chain
/// committed at the same config (`tests/data/casscf_sa_cubic_example.npy`)
/// within 1e-9 of its largest element; symmetric bitwise; `cubic.json`'s
/// `root` 1 and `weights` (0.7, 0.3), `response_residual`, the CP
/// columns' and z^x's largest, within `[casscf] response_tolerance`, and
/// its asymmetry and sum rule under `residual_estimate`.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `casscf_cubic_device.rs`' `the_planned_cubic_is_the_harnesss_and_round_trips`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn casscf_sa_cubic_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_casscf_sa_cubic", "casscf_sa_cubic.toml");
    let e = fb_io::npy::read_npy(&dir.join("cubic.npy")).unwrap();
    assert_eq!(e.shape, [9, 9, 9], "water's coordinates cubed");
    let want = fb_io::npy::read_npy(&data("casscf_sa_cubic_example.npy")).unwrap();
    let largest = max_abs(&want.data);
    let worst = max_abs_difference(&e.data, &want.data);
    println!("cubic.npy against the committed total: {worst:e} of {largest:e}");
    assert!(
        largest > 0.0 && worst <= 1e-9 * largest,
        "check (a): {worst:e}"
    );
    let at = |a: usize, b: usize, c: usize| e.data[(a * 9 + b) * 9 + c];
    for (a, b, c) in (0..729).map(|i| (i / 81, (i / 9) % 9, i % 9)) {
        for w in [
            at(a, c, b),
            at(b, a, c),
            at(b, c, a),
            at(c, a, b),
            at(c, b, a),
        ] {
            assert_eq!(at(a, b, c).to_bits(), w.to_bits(), "({a}, {b}, {c})");
        }
    }
    let text = std::fs::read_to_string(dir.join("cubic.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("cubic.json parses");
    println!("cubic.json: {text}");
    let number = |key: &str| {
        json[key]
            .as_f64()
            .unwrap_or_else(|| panic!("{key}: {text}"))
    };
    assert_eq!(json["root"], 1, "{text}");
    let weights: Vec<f64> = serde_json::from_value(json["weights"].clone()).unwrap();
    assert_eq!(weights, [0.7, 0.3], "{text}");
    let residual = number("response_residual");
    assert!(residual > 0.0 && residual <= 1e-11, "{text}");
    let s = number("residual_estimate");
    assert!(
        number("asymmetry") <= s && number("sum_rule") <= s,
        "{text}"
    );
}

/// A dynamically weighted CASSCF cubic's example (`docs/casscf_cubic.md`,
/// "Dynamic weights", "The bars"), check (a): `cubic.npy` against the
/// total the chain committed at the same config
/// (`tests/data/casscf_dw_cubic_example.npy`) within 1e-9 of its largest
/// element; `cubic.json`'s `root` 0, `beta` 3 and the converged weights,
/// distinct and summing to 1, `response_residual` within `[casscf]
/// response_tolerance`, and its asymmetry and sum rule under
/// `residual_estimate`.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `casscf_cubic_host.rs`' `at_dynamic_weights_alone_cubic_reads_each_roots_third`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn casscf_dw_cubic_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let started = std::time::Instant::now();
    let dir = ran("example_casscf_dw_cubic", "casscf_dw_cubic.toml");
    println!("the example in {:.1} s", started.elapsed().as_secs_f64());
    let e = fb_io::npy::read_npy(&dir.join("cubic.npy")).unwrap();
    assert_eq!(e.shape, [9, 9, 9], "water's coordinates cubed");
    let want = fb_io::npy::read_npy(&data("casscf_dw_cubic_example.npy")).unwrap();
    let largest = max_abs(&want.data);
    let worst = max_abs_difference(&e.data, &want.data);
    println!("cubic.npy against the committed total: {worst:e} of {largest:e}");
    assert!(
        largest > 0.0 && worst <= 1e-9 * largest,
        "check (a): {worst:e}"
    );
    let text = std::fs::read_to_string(dir.join("cubic.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("cubic.json parses");
    println!("cubic.json: {text}");
    let number = |key: &str| {
        json[key]
            .as_f64()
            .unwrap_or_else(|| panic!("{key}: {text}"))
    };
    assert_eq!(json["root"], 0, "{text}");
    assert_eq!(number("beta"), 3.0, "{text}");
    let weights: Vec<f64> = serde_json::from_value(json["weights"].clone()).unwrap();
    assert!(
        weights.len() == 2
            && weights[0] != weights[1]
            && (weights[0] + weights[1] - 1.0).abs() < 1e-12,
        "{text}"
    );
    let residual = number("response_residual");
    assert!(residual > 0.0 && residual <= 1e-11, "{text}");
    let s = number("residual_estimate");
    assert!(
        number("asymmetry") <= s && number("sum_rule") <= s,
        "{text}"
    );
}

/// The equal-weight CASSCF cubic's example (`docs/casscf_cubic.md`,
/// "The bars"), check (a): `cubic.npy` against the total the chain
/// committed at the same config
/// (`tests/data/casscf_sa_equal_cubic_example.npy`) within 1e-9 of its
/// largest element; `cubic.json`'s `root` 0 in the eliminated pair of
/// (0.4, 0.4, 0.2), `response_residual` within `[casscf]
/// response_tolerance`, z^x's `response_products`, the pair's `phi`
/// within the cubic's 1 per bohr and its `chi`.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `casscf_cubic_device.rs`' `the_planned_cubic_is_the_harnesss_and_round_trips`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn casscf_sa_equal_cubic_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran(
        "example_casscf_sa_equal_cubic",
        "casscf_sa_equal_cubic.toml",
    );
    let e = fb_io::npy::read_npy(&dir.join("cubic.npy")).unwrap();
    assert_eq!(e.shape, [9, 9, 9], "water's coordinates cubed");
    let want = fb_io::npy::read_npy(&data("casscf_sa_equal_cubic_example.npy")).unwrap();
    let largest = max_abs(&want.data);
    let worst = max_abs_difference(&e.data, &want.data);
    println!("cubic.npy against the committed total: {worst:e} of {largest:e}");
    assert!(
        largest > 0.0 && worst <= 1e-9 * largest,
        "check (a): {worst:e}"
    );
    let text = std::fs::read_to_string(dir.join("cubic.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("cubic.json parses");
    println!("cubic.json: {text}");
    let number = |key: &str| {
        json[key]
            .as_f64()
            .unwrap_or_else(|| panic!("{key}: {text}"))
    };
    assert_eq!(json["root"], 0, "{text}");
    let weights: Vec<f64> = serde_json::from_value(json["weights"].clone()).unwrap();
    assert_eq!(weights, [0.4, 0.4, 0.2], "{text}");
    let residual = number("response_residual");
    assert!(residual > 0.0 && residual <= 1e-11, "{text}");
    assert!(number("response_products") > 0.0, "{text}");
    let phi = number("phi");
    assert!(phi > 0.0 && phi <= 1.0, "{text}");
    assert!(number("chi") > 0.0, "{text}");
}

/// The DF-MP2 Hessian's example writes the gradient's files and both its
/// own: `hessian.npy`, water's nine coordinates square, symmetric bitwise,
/// and `hessian.json`, its three parts by name summing to the file within
/// half its `asymmetry` ([`PAIR_MEAN`]; plus 1e-12 of the sum's
/// reassociation), its `sum_rule` under 1e-8 (`docs/mp2_hessian.md`, "The
/// bars"), the CPHF's and the Z-vector's residuals and three frequencies
/// ascending.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `mp2_hessian_device.rs`' `waters_hessian_matches_the_reference` is its
/// fast representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn mp2_hessian_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let dir = ran("example_mp2_hessian", "mp2_hessian.toml");
    for file in ["gradient.npy", "gradient.json", "mp2.json"] {
        assert!(dir.join(file).exists(), "{file} is written");
    }
    let h = fb_io::npy::read_npy(&dir.join("hessian.npy")).unwrap();
    assert_eq!(h.shape, [9, 9], "water's coordinates square");
    let at = |r: usize, c: usize| h.data[r + 9 * c];
    for r in 0..9 {
        for c in 0..9 {
            assert_eq!(at(r, c).to_bits(), at(c, r).to_bits(), "({r}, {c})");
        }
    }
    let text = std::fs::read_to_string(dir.join("hessian.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("hessian.json parses");
    println!("hessian.json: {text}");
    let terms = json["terms"].as_object().expect("terms = true writes them");
    let names: BTreeSet<&str> = terms.keys().map(String::as_str).collect();
    assert_eq!(
        names,
        BTreeSet::from(["amplitudes", "explicit", "response"]),
        "{text}"
    );
    let mut summed = [0.0; 81];
    for term in terms.values() {
        for (r, row) in term.as_array().unwrap().iter().enumerate() {
            for (c, v) in row.as_array().unwrap().iter().enumerate() {
                summed[9 * r + c] += v.as_f64().unwrap();
            }
        }
    }
    let asymmetry = json["asymmetry"].as_f64().unwrap();
    let worst = (0..81).fold(0.0_f64, |m, i| m.max((summed[i] - at(i / 9, i % 9)).abs()));
    assert!(worst <= PAIR_MEAN * asymmetry + 1e-12, "{worst:e}");
    assert!(json["sum_rule"].as_f64().unwrap() < 1e-8, "{text}");
    assert!(
        json["cphf"]["residual"].as_f64().unwrap() <= 1e-10,
        "{text}"
    );
    assert!(
        json["z_vector"]["residual"].as_f64().unwrap() < 1e-9,
        "{text}"
    );
    let frequencies: Vec<f64> = json["frequencies"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f.as_f64().unwrap())
        .collect();
    assert_eq!(frequencies.len(), 3, "{text}");
    assert!(frequencies.windows(2).all(|w| w[0] <= w[1]), "{text}");
    // An intensity a frequency, and the dipole derivative's 3 n_atom rows
    // of three, the neutral water's summing to zero over the atoms.
    let intensities = json["intensities"].as_array().expect("intensities");
    assert_eq!(intensities.len(), 3, "{text}");
    assert!(
        intensities
            .iter()
            .all(|i| i.as_f64().is_some_and(|i| i >= 0.0)),
        "{text}"
    );
    let rows = json["dipole_derivative"]
        .as_array()
        .expect("dipole_derivative");
    assert_eq!(rows.len(), 9, "{text}");
    let mut sums = [0.0_f64; 9];
    for (x, row) in rows.iter().enumerate() {
        for (c, v) in row.as_array().unwrap().iter().enumerate() {
            sums[3 * (x % 3) + c] += v.as_f64().unwrap();
        }
    }
    assert!(
        sums.iter().all(|s| s.abs() < 1e-8),
        "dipole sums {sums:?}: {text}"
    );
}

/// `timing.json`'s scopes of the Hessian example: each Hessian step's
/// rows, each step's top-level rows summing to no more than its `run`, and
/// the response's nested to the CPHF of each batch
/// (`docs/diagnostics.md`, "Scopes").
fn hessian_scopes(dir: &Path) {
    let text = std::fs::read_to_string(dir.join("timing.json")).unwrap();
    let timing: serde_json::Value = serde_json::from_str(&text).expect("timing.json parses");
    let steps = timing["steps"].as_array().expect("steps");
    let step = |name: &str| {
        steps
            .iter()
            .find(|s| s["name"] == name)
            .unwrap_or_else(|| panic!("no step '{name}': {text}"))
    };
    for name in [
        "one_electron_hessian",
        "df_hessian",
        "hessian_response",
        "hessian",
    ] {
        let s = step(name);
        let top = s["scopes"].as_array().expect("scopes");
        assert!(!top.is_empty(), "step '{name}' has scopes: {text}");
        let sum: u64 = top.iter().map(|r| r["total"].as_u64().unwrap()).sum();
        assert!(sum <= s["run"].as_u64().unwrap(), "step '{name}': {text}");
    }
    let response = step("hessian_response")["scopes"].as_array().unwrap();
    let phase = response
        .iter()
        .find(|r| r["name"] == "response" && r["level"] == "info")
        .expect("the response phase");
    let batch = phase["scopes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["name"] == "batch" && r["level"] == "trace")
        .expect("a batch under it");
    let batches = batch["count"].as_u64().unwrap();
    assert!(batches > 0, "{text}");
    let cphf = batch["scopes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["name"] == "cphf")
        .expect("a CPHF under each batch");
    assert_eq!(cphf["count"].as_u64().unwrap(), batches, "{text}");
}

/// The Hessian example: the SCF's products at the DF-RHF's bar and the
/// gradient's written beside it; then `hessian.npy`, water's nine
/// coordinates square, symmetric bitwise, `hessian.json`'s five terms
/// summed within half its `asymmetry` ([`PAIR_MEAN`]; plus 1e-12
/// hartree/bohr² of the sum's reassociation) of it, its `sum_rule` the
/// file's own, its CPHF record, its three frequencies ascending, and its
/// `gradient_max_abs` `gradient.json`'s `max_abs`; the example's water is
/// not at its minimum, so the run warns that the frequencies are not
/// those of a stationary point.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `hessian_device.rs`' `the_skew_water_in_cc_pvdz_matches_pyscf` is its
/// fast representative, and [`rhf_example`] the gate's run of an example.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn hessian_example() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let cwd = examples_copy("example_hessian");
    let out = free_breakfast(&cwd, &cwd.join("hessian.toml"));
    let log = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.status.code(), Some(0), "exits 0: {log}");
    assert!(log.contains("completed: 0 errors"), "{log}");
    let dir = cwd.join("fbf_output");
    energy_at_bar(&dir, WATER_ENERGY);
    for file in ["gradient.npy", "gradient.json", "budget.txt", "timing.json"] {
        assert!(dir.join(file).exists(), "{file} is written");
    }
    let h = fb_io::npy::read_npy(&dir.join("hessian.npy")).unwrap();
    assert_eq!(h.shape, [9, 9], "water's coordinates square");
    let at = |r: usize, c: usize| h.data[r + 9 * c];
    for r in 0..9 {
        for c in 0..9 {
            assert_eq!(at(r, c).to_bits(), at(c, r).to_bits(), "({r}, {c})");
        }
    }
    let text = std::fs::read_to_string(dir.join("hessian.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).expect("hessian.json parses");
    let terms = json["terms"].as_object().expect("terms = true writes them");
    let names: BTreeSet<&str> = terms.keys().map(String::as_str).collect();
    assert_eq!(
        names,
        BTreeSet::from([
            "coulomb",
            "exchange",
            "nuclear_repulsion",
            "one_electron",
            "response"
        ]),
        "{text}"
    );
    let mut summed = [0.0; 81];
    for term in terms.values() {
        let rows = term.as_array().unwrap();
        assert_eq!(rows.len(), 9, "{text}");
        for (r, row) in rows.iter().enumerate() {
            for (c, v) in row.as_array().unwrap().iter().enumerate() {
                summed[9 * r + c] += v.as_f64().unwrap();
            }
        }
    }
    let asymmetry = json["asymmetry"].as_f64().unwrap();
    let worst = (0..81).fold(0.0_f64, |m, i| m.max((summed[i] - at(i / 9, i % 9)).abs()));
    println!("hessian.json: {text}; max |Σ terms - hessian.npy| = {worst:e}");
    assert!(worst <= PAIR_MEAN * asymmetry + 1e-12, "{worst:e}");
    hessian_scopes(&dir);
    let sum_rule = (0..3)
        .flat_map(|k| (0..9).map(move |c| (k, c)))
        .map(|(k, c)| (0..3).map(|a| at(3 * a + k, c)).sum::<f64>().abs())
        .fold(0.0, f64::max);
    assert_eq!(json["sum_rule"].as_f64().unwrap(), sum_rule);
    let cphf = &json["cphf"];
    assert!(cphf["sweeps"].as_u64().unwrap() > 0, "{text}");
    // `[scf.response] mo_store_product`, the default: the products are the MO
    // store's, no J/K call.
    assert_eq!(cphf["passes"].as_u64().unwrap(), 0, "{text}");
    // The example's `[scf.response] tolerance`, the default 1e-6.
    assert!(cphf["residual"].as_f64().unwrap() <= 1e-6, "{text}");
    let frequencies: Vec<f64> = json["frequencies"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f.as_f64().unwrap())
        .collect();
    assert_eq!(frequencies.len(), 3, "{text}");
    assert!(frequencies.is_sorted(), "{text}");
    // One IR intensity a frequency, none negative, and the dipole
    // derivative's 3 n_atom rows of three, summing over the atoms to zero
    // for the neutral water: the sum of the stationary `μ·U + Z·r` over
    // the atoms is `δZ·Σ r`, second order in the CPHF's tolerance.
    let intensities = json["intensities"].as_array().unwrap();
    assert_eq!(intensities.len(), 3, "{text}");
    assert!(
        intensities.iter().all(|i| i.as_f64().unwrap() >= 0.0),
        "{text}"
    );
    let dmu: Vec<Vec<f64>> = serde_json::from_value(json["dipole_derivative"].clone()).unwrap();
    assert_eq!((dmu.len(), dmu[0].len()), (9, 3), "{text}");
    for (k, c) in (0..3).flat_map(|k| (0..3).map(move |c| (k, c))) {
        let sum: f64 = (0..3).map(|a| dmu[3 * a + k][c]).sum();
        assert!(sum.abs() <= 1e-8, "{text}");
    }
    let gradient: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("gradient.json")).unwrap()).unwrap();
    let largest = json["gradient_max_abs"].as_f64().unwrap();
    assert_eq!(largest, gradient["max_abs"].as_f64().unwrap());
    assert!(largest > 1e-4, "{text}");
    assert!(
        log.contains("not those of a stationary point"),
        "the run warns: {log}"
    );
}

/// The two-GPU example: the DF-RHF over devices 0 and 1 at the one-GPU
/// energy's bar. Tier 5: it needs a second device (`docs/testing.md`,
/// "Selecting GPU tiers in cargo").
#[test]
#[ignore = "tier 5: needs two GPUs"]
fn tier5_two_gpus_example() {
    let dir = ran("example_two_gpus", "two_gpus.toml");
    energy_at_bar(&dir, WATER_ENERGY);
}

/// A config the binary refuses or fails, written into a working directory
/// of its own beside the water: exit code `kind`'s, no panic, `completed:
/// 1 errors`, the log naming every one of `named`. Returns the directory.
fn refused(name: &str, config: &str, kind: ErrorKind, named: &[&str]) -> PathBuf {
    let cwd = workdir(name);
    std::fs::copy(example("water.xyz"), cwd.join("water.xyz")).unwrap();
    let path = cwd.join("config.toml");
    std::fs::write(&path, config).unwrap();
    let out = free_breakfast(&cwd, &path);
    let (stdout, stderr) = (
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    assert!(!stderr.contains("panicked"), "{name}: a panic: {stderr}");
    assert_eq!(
        out.status.code(),
        Some(kind.exit_code()),
        "{name}: {kind:?}'s code"
    );
    assert!(stdout.contains("completed: 1 errors"), "{name}: {stdout}");
    let log = format!("{stdout}{stderr}");
    for n in named {
        assert!(log.contains(n), "{name}: names '{n}': {log}");
    }
    cwd
}

/// A config refused as it is read or set up: [`refused`], `InvalidConfig`,
/// and no output directory made.
fn refused_on_reading(name: &str, config: &str, named: &[&str]) {
    let cwd = refused(name, config, ErrorKind::InvalidConfig, named);
    assert!(
        !cwd.join("fbf_output").exists(),
        "{name}: refused before the output"
    );
}

/// The old keys are gone, not aliased: the old binary's `[basis_set]`,
/// `num_gpus` and `[memory]`, and `[resources]`' `threads` and
/// `host_threads` (now `host_task_threads` and `host_compute_threads`),
/// and `[scf]`'s `replicated` (removed, the turn is gpu0's:
/// `docs/programming_model.md`, "The MainBus and its steps"), are each an
/// unknown key, refused naming it, the file and its line.
#[test]
fn the_old_keys_are_unknown() {
    let molecule = "[molecule]\nxyz = \"water.xyz\"\n";
    for (name, config, key, line) in [
        (
            "refused_basis_set",
            format!("{molecule}[basis_set]\nbasis = \"sto-3g\"\n"),
            "basis_set",
            3,
        ),
        (
            "refused_num_gpus",
            format!("num_gpus = 2\n{molecule}[basis]\nname = \"sto-3g\"\n"),
            "num_gpus",
            1,
        ),
        (
            "refused_memory",
            format!(
                "{molecule}[basis]\nname = \"sto-3g\"\n[memory]\n\
                 max_host_mem = \"32GiB\"\n"
            ),
            "memory",
            5,
        ),
        (
            "refused_threads",
            format!(
                "{molecule}[basis]\nname = \"sto-3g\"\n[resources]\n\
                 threads = 4\n"
            ),
            "threads",
            6,
        ),
        (
            "refused_host_threads",
            format!(
                "{molecule}[basis]\nname = \"sto-3g\"\n[resources]\n\
                 host_threads = 2\n"
            ),
            "host_threads",
            6,
        ),
        (
            "refused_replicated",
            format!(
                "{molecule}[basis]\nname = \"sto-3g\"\n[scf]\n\
                 replicated = true\n"
            ),
            "replicated",
            6,
        ),
    ] {
        refused_on_reading(
            name,
            &config,
            &[
                &format!("unknown field `{key}`"),
                &format!("config.toml:{line}:"),
            ],
        );
    }
}

/// `log_level` is the run's verbosity: a level it does not have is refused
/// as it is read, naming the key, its value, the file and the line, and
/// the levels it takes.
#[test]
fn an_unknown_log_level_is_refused() {
    refused_on_reading(
        "refused_log_level",
        "log_level = \"verbose\"\n[molecule]\nxyz = \"water.xyz\"\n\
         [basis]\nname = \"sto-3g\"\n",
        &[
            "config.toml:1: log_level = \"verbose\" is not a level: \"trace\", \"debug\"",
            "\"off\"",
        ],
    );
}

/// `log_level = "trace"` reaches the run: each scope writes its line as it
/// drops (`docs/diagnostics.md`, "Scopes"), the Hessian's response
/// batch and each batch's CPHF among them, in STO-3G for speed.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_trace_run_writes_each_scope_as_it_drops() {
    // FULL CHAIN: the examples' level, the binary on a whole config.
    let cwd = workdir("trace_scopes");
    std::fs::copy(example("water.xyz"), cwd.join("water.xyz")).unwrap();
    let path = cwd.join("config.toml");
    std::fs::write(
        &path,
        "log_level = \"trace\"\n[molecule]\nxyz = \"water.xyz\"\n\
         [basis]\nname = \"sto-3g\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n[hessian]\n",
    )
    .unwrap();
    let out = free_breakfast(&cwd, &path);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "exits 0");
    assert!(stdout.contains("completed: 0 errors"), "{stdout}");
    for scope in ["batch", "cphf", "response"] {
        let line = format!("step 'hessian_response': scope '{scope}' closed after ");
        assert!(stdout.contains(&line), "'{line}' is written: {stdout}");
    }
}

/// The usage line, `src/main.rs`'s `USAGE`: the whole command line.
const USAGE: &str = "usage: free-breakfast <config.toml> [--budget-only]";

/// The command line is the config and `--budget-only`
/// (`docs/programming_model.md`, "The MainBus and its steps"): the flags
/// that once overrode a key, `--output` among them (now the config's
/// `output`, `docs/step_files.md`, "Config"), an unknown flag and a second
/// path are each refused with the usage line, `InvalidConfig`, before or
/// after the config, and nothing is read or written.
///
/// Slow (`docs/testing.md`, "Slow cases"): the binary run once for each refused
/// line; `budget_only_with_a_card_visible_reads_it` is its family's
/// representative.
#[test]
fn the_command_line_is_the_config_and_budget_only() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let cwd = workdir("refused_arguments");
    for extra in [
        &["--devices", "0,1"][..],
        &["--threads", "4"],
        &["--mem-per-gpu-mib", "512"],
        &["--stage-sync"],
        &["--output", "out"],
        &["--no-such-flag"],
        &["second.toml"],
    ] {
        for config_first in [true, false] {
            let config = ["config.toml"];
            let args = if config_first {
                [&config[..], extra]
            } else {
                [extra, &config[..]]
            };
            let out = Command::new(env!("CARGO_BIN_EXE_free-breakfast"))
                .args(args.concat())
                .current_dir(&cwd)
                .output()
                .expect("free-breakfast starts");
            let log = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            println!("{args:?}: {log}");
            assert!(!log.contains("panicked"), "{args:?}: a panic: {log}");
            assert_eq!(
                out.status.code(),
                Some(ErrorKind::InvalidConfig.exit_code()),
                "{args:?}: InvalidConfig's code"
            );
            assert!(log.contains(USAGE), "{args:?}: the usage line: {log}");
            assert!(!log.contains(&format!("{USAGE} ")), "{args:?}: {log}");
            assert!(log.contains("completed: 1 errors"), "{args:?}: {log}");
            assert!(
                !cwd.join("out").exists() && !cwd.join("fbf_output").exists(),
                "{args:?}: nothing written"
            );
        }
    }
}

/// `--budget-only` with no card visible (each runtime's visible devices
/// set to none) still budgets the RHF example and prints its table, which
/// says it read no card: a defaulted device cap `none`
/// (`docs/memory.md`, "Finish"). It writes nothing to disk, so it
/// runs twice in a row against the one config, as a real run could then
/// follow it (`docs/step_files.md`, "Config").
#[test]
fn budget_only_with_no_card_visible_reads_none() {
    let cwd = examples_copy("budget_only_no_card");
    for turn in 0..2 {
        let out = Command::new(env!("CARGO_BIN_EXE_free-breakfast"))
            .arg(cwd.join("rhf.toml"))
            .arg("--budget-only")
            .env("CUDA_VISIBLE_DEVICES", "-1")
            .env("HIP_VISIBLE_DEVICES", "-1")
            .current_dir(&cwd)
            .output()
            .expect("free-breakfast starts");
        let stdout = String::from_utf8_lossy(&out.stdout);
        println!("{stdout}");
        eprintln!("{}", String::from_utf8_lossy(&out.stderr));
        assert_eq!(out.status.code(), Some(0), "turn {turn} exits 0");
        assert!(stdout.contains("completed: 0 errors"), "{stdout}");
        assert!(stdout.contains("memory budget: accepted\n"), "{stdout}");
        assert!(stdout.contains("\ncards: none read,"), "{stdout}");
        let cap_used = stdout.lines().find(|l| l.starts_with("cap used")).unwrap();
        assert!(cap_used.contains("none"), "{cap_used}");
        assert!(!stdout.contains("wrote "), "{stdout}");
        assert!(
            !cwd.join("fbf_output").exists(),
            "turn {turn}: --budget-only wrote the output directory"
        );
    }
}

/// `--budget-only` with the card visible reads it: the binary picks
/// [`Backing::DryOnCards`](fb_core_gpu::budget::Backing::DryOnCards) when the runtime
/// counts a device, and the table says the cards were read, with nothing
/// run or written. It alone catches the binary's choice of backing going
/// wrong where a card is seen (a dry table printed as though no card were
/// there, or a real run started), which the no-card case above cannot
/// see. Budget mode alone, well under a second.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn budget_only_with_a_card_visible_reads_it() {
    let cwd = examples_copy("budget_only_card");
    let out = Command::new(env!("CARGO_BIN_EXE_free-breakfast"))
        .arg(cwd.join("rhf.toml"))
        .arg("--budget-only")
        .current_dir(&cwd)
        .output()
        .expect("free-breakfast starts");
    let stdout = String::from_utf8_lossy(&out.stdout);
    println!("{stdout}");
    eprintln!("{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(out.status.code(), Some(0), "exits 0");
    assert!(stdout.contains("completed: 0 errors"), "{stdout}");
    assert!(stdout.contains("\ncards: read,"), "{stdout}");
    assert!(!stdout.contains("execute mode"), "{stdout}");
    assert!(!cwd.join("fbf_output").exists(), "nothing written");
}

/// A config refused in setup, after it was read, makes no output
/// directory: water's ten electrons are no doublet.
#[test]
fn a_failed_setup_writes_nothing() {
    refused_on_reading(
        "refused_spin",
        "[overlap]\n[molecule]\nxyz = \"water.xyz\"\nmultiplicity = 2\n\
         [basis]\nname = \"sto-3g\"\n",
        &["multiplicity = 2 is impossible for 10 electrons"],
    );
}

/// No test's run wrote into the tree: `examples/` holds files alone and
/// the shared geometries' directory no `fbf_output`, since every example
/// runs in a copy and every config a test builds unsets `output`
/// (`common::config`).
#[test]
fn no_run_writes_into_the_tree() {
    for entry in std::fs::read_dir(example("")).unwrap() {
        let path = entry.unwrap().path();
        assert!(path.is_file(), "{} in examples/", path.display());
    }
    assert!(!common::geometry("fbf_output").exists());
    assert!(!data("fbf_output").exists());
}

/// The retired `calculation` key is refused as the binary reads it, at
/// its line, naming the tables that replace its value (`docs/step.md`,
/// "Tables").
#[test]
fn the_calculation_key_is_refused() {
    let base = "[molecule]\nxyz = \"water.xyz\"\n[basis]\nname = \"sto-3g\"\n";
    refused_on_reading(
        "refused_calculation",
        &format!("\ncalculation = \"gradient\"\n{base}"),
        &["config.toml:2: calculation is no key: the run is its tables, [scf] and [gradient] here"],
    );
}

/// Two Fock builds are not enough from the SAD guess: the run fails in
/// execute mode, `MaxIterationsExceeded`, the boundary logging it once,
/// and its output directory holds what was written when budget mode
/// ended, `budget.txt` and the copies, and no product and no
/// `timing.json` (`docs/step_files.md`, "Config", "What is written").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn too_few_iterations_exits_max_iterations_exceeded() {
    let cwd = refused(
        "failed_max_iterations",
        "[molecule]\nxyz = \"water.xyz\"\n[basis]\nname = \"sto-3g\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\nmax_iterations = 2\n",
        ErrorKind::MaxIterationsExceeded,
        &["2 iterations"],
    );
    let dir = cwd.join("fbf_output");
    for file in ["budget.txt", "config.toml", "water.xyz"] {
        assert!(dir.join(file).exists(), "{file} of a failed run");
    }
    let table = std::fs::read_to_string(dir.join("budget.txt")).unwrap();
    assert!(table.starts_with("memory budget: accepted\n"), "{table}");
    for file in ["scf.json", "timing.json"] {
        assert!(!dir.join(file).exists(), "{file} of a failed run");
    }
}

/// `examples/` holds exactly [`EXAMPLES`]' configs, so a new example
/// is run here or this fails.
#[test]
fn the_examples_are_listed() {
    let on_disk: BTreeSet<String> = std::fs::read_dir(example(""))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|f| f.ends_with(".toml"))
        .collect();
    let listed: BTreeSet<String> = EXAMPLES.iter().map(|f| f.to_string()).collect();
    assert_eq!(on_disk, listed);
}

/// The keys `fb_steps::Config` accepts, as dotted paths
/// (`scf.diis_history`), read from `Config::parse`'s own refusal of an
/// unknown key: serde's `deny_unknown_fields` lists every field it
/// expected, and at the top the steps' tables the registry parses. A
/// field that refuses a table of its own is a key; one that takes one is a
/// table, whose keys are read the same way.
fn accepted_keys() -> BTreeSet<String> {
    /// The fields the refusal of `text` lists, `None` when it refuses
    /// something other than the unknown key.
    fn expected(text: &str) -> Option<Vec<String>> {
        let error = fb_steps::Config::parse(text, Path::new(".")).expect_err(text);
        let (_, message) = error.message.split_once(": ")?;
        let list = message.strip_prefix("unknown field `zz_unknown`, expected ")?;
        Some(
            list.split('`')
                .skip(1)
                .step_by(2)
                .map(str::to_string)
                .collect(),
        )
    }
    let mut keys = BTreeSet::new();
    for field in expected("zz_unknown = 1\n").expect("the root refuses an unknown key") {
        match expected(&format!("[{field}]\nzz_unknown = 1\n")) {
            Some(inner) => keys.extend(inner.into_iter().map(|k| format!("{field}.{k}"))),
            None => {
                keys.insert(field);
            }
        }
    }
    keys
}

/// The keys `table` sets, as dotted paths.
fn set_keys(prefix: &str, table: &toml::Table, keys: &mut BTreeSet<String>) {
    for (key, value) in table {
        match value {
            toml::Value::Table(inner) => set_keys(&format!("{prefix}{key}."), inner, keys),
            _ => {
                keys.insert(format!("{prefix}{key}"));
            }
        }
    }
}

/// The keys no example sets, each shown in a comment instead: `[casscf]
/// earlier_input`, a run's directory before `input`'s; `[hessian]
/// pc_floor`, PC's, which neither NEVPT2 Hessian's example, both SC, sets.
const SHOWN_IN_A_COMMENT: [&str; 2] = ["casscf.earlier_input", "hessian.pc_floor"];

/// The keys whose example a named issue adds, each set by none until it
/// does, when its entry is dropped: `[casscf_cubic_roots]`', planned
/// beside `[cubic]` at dynamic weights alone, which `[cubic]` refuses
/// until eq. dw's sum lands with its example; `[nevpt2_cubic_skeleton]`'s
/// and `[nevpt2_cubic_response]`'s, planned by no config until the NEVPT2
/// cubic's sum, which setup refuses before the response.
// The issues that land them: #4755, #5248.
const EXAMPLE_TO_COME: [&str; 6] = [
    "casscf_cubic_roots.load",
    "casscf_cubic_roots.write",
    "nevpt2_cubic_skeleton.load",
    "nevpt2_cubic_skeleton.write",
    "nevpt2_cubic_response.load",
    "nevpt2_cubic_response.write",
];

/// Every key the config accepts is set by an example
/// (`docs/documentation.md`, "Configuration: the reference is emitted
/// from the type"), the keys read from the type itself, so a key added to
/// `Config` or to one of its tables fails here until an example sets it. A
/// key that excludes one an example sets is listed in
/// [`SHOWN_IN_A_COMMENT`], and must then appear as `key =` in an example's
/// comment; a key whose example a named issue adds is in
/// [`EXAMPLE_TO_COME`], set by none.
#[test]
fn every_key_is_set_by_an_example() {
    let accepted = accepted_keys();
    assert!(
        accepted.contains("log_level")
            && accepted.contains("scf.diis_history")
            && accepted.contains("resources.devices"),
        "{accepted:?}"
    );
    println!("{} keys: {accepted:?}", accepted.len());
    let mut set = BTreeSet::new();
    let mut comments = String::new();
    for file in EXAMPLES {
        let text = std::fs::read_to_string(example(file)).unwrap();
        set_keys("", &toml::from_str(&text).unwrap(), &mut set);
        for line in text.lines() {
            if let Some((_, comment)) = line.split_once('#') {
                comments.push_str(comment);
                comments.push('\n');
            }
        }
    }
    for key in &accepted {
        let leaf = key.rsplit('.').next().unwrap();
        if EXAMPLE_TO_COME.contains(&key.as_str()) {
            assert!(!set.contains(key), "{key} is set: drop it from the list");
        } else if SHOWN_IN_A_COMMENT.contains(&key.as_str()) {
            assert!(!set.contains(key), "{key} is set: drop it from the list");
            assert!(
                comments.contains(&format!("{leaf} =")),
                "{key} is shown in no example's comment"
            );
        } else {
            assert!(set.contains(key), "{key} is set by no example");
        }
    }
    let unknown: Vec<_> = set.difference(&accepted).collect();
    assert!(unknown.is_empty(), "set but not accepted: {unknown:?}");
}
