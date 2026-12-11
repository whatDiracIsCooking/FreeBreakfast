//! The localization's files on a card (tier 4): its round trip through
//! `common::round_trip` (`docs/step_files.md`, "The round-trip tests"),
//! water's DF-RHF in cc-pVDZ over cc-pVDZ-JKFIT under
//! `[scf.localization]`, under the NaN fill and the allocation
//! record every test binary of the steps installs (`tests/common`).
//!
//! **The bar, by analysis, one run: bitwise.** Everything the loaded
//! `Output` holds is read from a file: `C_local` is the bytes
//! `localized_orbitals.npy` holds, and L before and after, the sweeps and
//! the orbital energies are `localization.json`'s, serde_json writing each
//! double in its shortest round-trip form and reading it back exactly,
//! with no arithmetic between them. Nothing reads the localization, so
//! there is no downstream product: the round trip is the whole test.
//! `localization.molden`, a report built from that `Output`, the SCF's
//! virtuals and the run's atoms and basis, is so the same bytes from the
//! loaded step through the localized orbitals, then the loading run's own
//! SCF's virtuals (its SCF runs again, so no bitwise bar across the two
//! runs: each file is held to the writer's text of its own run's
//! columns); each is the writer's (`fb_io::molden::write`) of the localized
//! orbitals then the SCF's canonical virtuals at occupation 0, its
//! localized part the bytes of the localized orbitals' file alone (the
//! file before #3006); the energies, written to 16 significant digits, are
//! the `Output`'s and the SCF's within `1e-15` relative, the format's
//! half-unit in the last digit; never read back, it is no file a load
//! needs. The LIVVOs (`livvo = true`) are the
//! record's `livvo` object, their coefficients, the virtuals' valence
//! characters and the LIVVOs' populations among its doubles, so
//! bitwise too, and `localization_livvo.molden` the same bytes.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's host checks, outside any step's body"
)]

use crate::common;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{Config, LocalizationStep, ScfStep, run};

/// Water's localization, its table last.
const LOCALIZATION: &str = concat!(
    "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n",
    "[eri]\naux_basis = \"cc-pvdz-jkfit\"\n[resources]\nnan_fill = true\n",
    // FULL CHAIN: a round trip, which runs the chain to write its files.
    "[scf.localization]\nlivvo = true\n",
);

/// Whether `a` and `b` hold the same bits.
fn bitwise(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Water's localization written, then loaded: `localized_orbitals.npy`
/// the host copy `n_ao × n_alpha`, no `c_local.npy`; the loaded `Output`
/// the run's bitwise, field for field, and `Run::write` writing none of
/// the step's files, so those the helper read back were written by its
/// `run`. `localization.molden` holds the `n_alpha` localized orbitals at
/// occupation 2 and their energies, then the SCF's virtuals at 0 and
/// theirs, the writer's text of those columns, and the loaded step writes
/// the localized orbitals' bytes, then its own SCF's virtuals;
/// a load without it passes a dry setup. Then a `localization.json` that
/// is not the record is refused at a dry setup, naming the table and the
/// file.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, which runs the chain to write its files.
fn waters_localization_round_trips_through_its_files() {
    let (ran, loaded) = common::round_trip::<LocalizationStep>(
        LOCALIZATION,
        Backing::Real,
        "localization_files_device",
        &["localization.json", "localized_orbitals.npy"],
    );
    let (a, b) = (
        ran.plan.output(LocalizationStep),
        loaded.plan.output(LocalizationStep),
    );
    let dims = &ran.plan.bus().shared().dims;
    let dir = ran.plan.bus().shared().config.output.clone().unwrap();
    let file = fb_io::npy::read_npy(&dir.join("localized_orbitals.npy")).unwrap();
    assert_eq!(file.shape, [dims.n_ao, dims.n_alpha], "C_local's shape");
    assert!(bitwise(&file.data, a.c()), "the file is the host copy");
    assert!(!dir.join("c_local.npy").exists(), "the old name is gone");
    assert!(bitwise(b.c(), a.c()), "the loaded C_local");
    assert_eq!(b.n_cols(), a.n_cols(), "the columns");
    assert_eq!(
        b.functional_before().to_bits(),
        a.functional_before().to_bits(),
        "L before"
    );
    assert_eq!(
        b.functional_after().to_bits(),
        a.functional_after().to_bits(),
        "L after"
    );
    assert_eq!(b.sweeps(), a.sweeps(), "the sweeps");
    assert!(
        bitwise(b.orbital_energies(), a.orbital_energies()),
        "the loaded orbital energies"
    );
    let (xa, xb) = (a.livvo().unwrap(), b.livvo().unwrap());
    assert!(
        bitwise(xb.valence_character(), xa.valence_character())
            && bitwise(xb.populations(), xa.populations()),
        "the loaded valence characters and LIVVO populations"
    );
    let (la, lb) = (xa.orbitals(), xb.orbitals());
    assert!(
        bitwise(lb.c(), la.c()) && bitwise(lb.orbital_energies(), la.orbital_energies()),
        "the loaded LIVVOs"
    );
    assert_eq!(
        (lb.functional_after().to_bits(), lb.sweeps()),
        (la.functional_after().to_bits(), la.sweeps()),
        "the LIVVOs' L after and sweeps"
    );

    let molden = std::fs::read_to_string(dir.join("localization.molden")).unwrap();
    let loaded_dir = loaded.plan.bus().shared().config.output.clone().unwrap();
    let livvo_molden =
        |d: &std::path::Path| std::fs::read_to_string(d.join("localization_livvo.molden")).unwrap();
    assert_eq!(
        livvo_molden(&loaded_dir),
        livvo_molden(&dir),
        "the LIVVOs' Molden"
    );
    let field = |key: &str| -> Vec<f64> {
        (molden.lines())
            .filter_map(|l| l.trim().strip_prefix(key))
            .map(|v| v.trim().parse().unwrap())
            .collect()
    };
    let (n, k) = (dims.n_ao, dims.n_alpha);
    let scf = ran.plan.output(ScfStep);
    let want = [a.orbital_energies(), &scf.epsilon()[k..]].concat();
    let energies = field("Ene=");
    assert_eq!(
        energies.len(),
        n,
        "an orbital a localized or virtual column"
    );
    for (e, want) in energies.iter().zip(&want) {
        assert!((e - want).abs() <= 1e-15 * want.abs(), "{e} against {want}");
    }
    assert!(want.is_sorted(), "a closed shell's ascend");
    let occupations: Vec<f64> = (0..n).map(|j| if j < k { 2.0 } else { 0.0 }).collect();
    assert_eq!(
        field("Occup="),
        occupations,
        "doubly occupied, then virtual"
    );
    assert!(
        molden.starts_with("[Molden Format]\n[Atoms] AU\nO ")
            && molden.contains("[5D7F]\n[9G]\n[MO]\n"),
        "the sections"
    );
    let rows = molden.lines().skip_while(|l| *l != "[MO]").count() - 1;
    assert_eq!(rows, n * (4 + n), "the [MO] section");
    let shared = ran.plan.bus().shared();
    let text = |c: &[f64], e: &[f64], o: &[f64]| {
        let mut text = Vec::new();
        let atoms = shared.molecule.atoms();
        fb_io::molden::write(&mut text, atoms, &shared.basis, c, e, o).unwrap();
        String::from_utf8(text).unwrap()
    };
    let c = [a.c(), &scf.c()[n * k..]].concat();
    assert_eq!(molden, text(&c, &want, &occupations), "the writer's text");
    let localized = text(a.c(), a.orbital_energies(), &occupations[..k]);
    assert!(
        molden.starts_with(&localized),
        "the localized orbitals' text is the file of them alone"
    );
    // The loading run's SCF ran again, so its virtuals are its own: the
    // localized orbitals' bytes, then the writer's text of those.
    let loaded_scf = loaded.plan.output(ScfStep);
    let c = [b.c(), &loaded_scf.c()[n * k..]].concat();
    let e = [b.orbital_energies(), &loaded_scf.epsilon()[k..]].concat();
    let reloaded = std::fs::read_to_string(loaded_dir.join("localization.molden")).unwrap();
    assert_eq!(
        reloaded,
        text(&c, &e, &occupations),
        "the loaded step's localization.molden"
    );
    assert!(
        reloaded.starts_with(&localized),
        "the loaded step writes the localized orbitals' bytes"
    );

    let input = common::fresh_output("localization_files_device_molden");
    std::fs::create_dir(&input).unwrap();
    for file in ["localization.json", "localized_orbitals.npy"] {
        std::fs::copy(dir.join(file), input.join(file)).unwrap();
    }
    let mut config = Config::parse(
        &format!("{LOCALIZATION}load = true\n"),
        &common::geometry(""),
    )
    .unwrap();
    (config.output, config.input) = (None, Some(input.clone()));
    run(config, Backing::Dry).expect("a load without localization.molden");
    std::fs::remove_dir_all(&input).unwrap();
    println!(
        "water: loaded L {:.12} -> {:.12} in {} sweeps, C_local {} × {} bitwise",
        b.functional_before(),
        b.functional_after(),
        b.sweeps(),
        dims.n_ao,
        b.n_cols()
    );

    let input = common::fresh_output("localization_files_device_record");
    std::fs::create_dir(&input).unwrap();
    std::fs::copy(
        dir.join("localized_orbitals.npy"),
        input.join("localized_orbitals.npy"),
    )
    .unwrap();
    std::fs::write(input.join("localization.json"), "{ \"sweeps\": 1 }\n").unwrap();
    let mut config = Config::parse(
        &format!("{LOCALIZATION}load = true\n"),
        &common::geometry(""),
    )
    .unwrap();
    config.output = None;
    config.input = Some(input.clone());
    let Err(error) = run(config, Backing::Dry) else {
        panic!("a localization.json that is not the record is refused");
    };
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{}", error.message);
    assert!(
        error.message.starts_with("[scf.localization] load = true")
            && error.message.contains("localization.json"),
        "{}",
        error.message
    );
    std::fs::remove_dir_all(&input).unwrap();
}
