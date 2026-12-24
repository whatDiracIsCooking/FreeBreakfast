//! The references (#6312): every case loads, its counts are its molecule's
//! and its sets', its orbitals are orthonormal in the overlap of
//! `fb-integrals-host`, which also proves the AO order in 6-31G, and its CI
//! vector is normalised.

use fb_dlpno_ic_mr_ccsd::goldens::{Reference, load, load_in, names, reference_dir};
use fb_dlpno_mp2::linalg::{matmul, unpack_lower};
use fb_dlpno_mp2::molecules::names_in;
use fb_integrals_host::s_overlap::overlap;

const ORTHONORMAL_BAR: f64 = 1e-10;
const NORM_BAR: f64 = 1e-12;

fn all() -> Vec<Reference> {
    names()
        .unwrap()
        .iter()
        .map(|name| load(name).unwrap())
        .collect()
}

/// (frozen, core, active, virtual) and the active electrons of each case.
#[test]
fn the_cases_are_the_milestones() {
    let expected = [
        ("h2o_sym", "6-31g", (1, 2, 4, 6), 4),
        ("h2o_str", "6-31g", (1, 2, 4, 6), 4),
        ("h2o_cas00", "6-31g", (1, 4, 0, 8), 0),
        ("ethylene_90", "cc-pVDZ", (2, 5, 2, 39), 2),
        ("butadiene", "cc-pVDZ", (4, 9, 4, 69), 4),
        ("butene", "6-31g", (4, 11, 2, 35), 2),
        ("hexene", "6-31g", (6, 17, 2, 53), 2),
        ("ethylene_h2o_60", "6-31g", (3, 9, 2, 25), 2),
        ("ethylene", "6-31g", (2, 5, 2, 17), 2),
    ];
    let cases = all();
    assert_eq!(cases.len(), expected.len());
    for (r, (name, basis, spaces, electrons)) in cases.iter().zip(expected) {
        assert_eq!(r.molecule.name, name);
        assert_eq!(r.molecule.basis_name, basis, "{name}");
        assert_eq!(r.molecule.aux_basis_name, "cc-pVDZ-JKFIT", "{name}");
        let got = (r.n_frozen, r.n_core, r.n_active, r.n_virtual);
        assert_eq!((got, r.n_active_electrons), (spaces, electrons), "{name}");
    }
}

#[test]
fn every_header_is_its_molecules() {
    for r in all() {
        let name = &r.molecule.name;
        assert_eq!(r.nao, r.molecule.basis().unwrap().nao_sphe() as usize);
        assert_eq!(r.naux, r.molecule.aux_basis().unwrap().nao_sphe() as usize);
        let electrons = usize::try_from(r.molecule.molecule.electron_count()).unwrap();
        let occupied = 2 * (r.n_frozen + r.n_core) + r.n_active_electrons;
        assert_eq!(occupied, electrons, "{name}");
        // The four blocks lie in the stated order and cover C.
        let blocks = [r.frozen(), r.core(), r.active(), r.virtuals()].concat();
        assert_eq!(blocks, r.c, "{name}");
        assert_eq!([r.internal(), r.virtuals()].concat(), r.c, "{name}");
        let repulsion = fb_basis::molecule::nuclear_repulsion_energy(&r.molecule.molecule);
        assert!((repulsion - r.e_nuc).abs() < 1e-10, "{name}: {repulsion}");
    }
}

#[test]
fn orbitals_are_orthonormal() {
    for r in all() {
        let (n, m) = (r.nao, r.nmo);
        let s = unpack_lower(n, &overlap(&r.molecule.basis().unwrap()));
        let sc = matmul(&s, (n, n), false, &r.c, (n, m), false);
        let error = matmul(&r.c, (n, m), true, &sc, (n, m), false)
            .iter()
            .enumerate()
            .fold(0.0_f64, |worst, (at, x)| {
                worst.max((x - f64::from(at % (m + 1) == 0)).abs())
            });
        println!("{:16} max |CᵀSC - 1| {error:.1e}", r.molecule.name);
        assert!(error < ORTHONORMAL_BAR, "{}: {error:e}", r.molecule.name);
    }
}

#[test]
fn ci_vectors_are_normalised_singlets() {
    for r in all() {
        let (name, n) = (&r.molecule.name, r.n_strings());
        let error = (r.ci.iter().map(|x| x * x).sum::<f64>() - 1.0).abs();
        // c(alpha, beta) = c(beta, alpha) for an even spin.
        let asymmetry = (0..n * n).fold(0.0_f64, |worst, at| {
            worst.max((r.ci[at] - r.ci[at / n + n * (at % n)]).abs())
        });
        println!("{name:16} |<c|c> - 1| {error:.1e}, asymmetry {asymmetry:.1e}");
        assert!(error < NORM_BAR, "{name}: {error:e}");
        assert!(asymmetry < NORM_BAR, "{name}: {asymmetry:e}");
    }
}

/// A header that disagrees with its array, or with itself, is refused.
#[test]
fn a_wrong_header_is_refused() {
    let dir = std::env::temp_dir().join(format!("issue6312-{}", std::process::id()));
    let case = dir.join("h2o_sym");
    std::fs::create_dir_all(&case).unwrap();
    let from = reference_dir();
    for file in ["molecules.json", "h2o_sym/c.npy", "h2o_sym/ci.npy"] {
        std::fs::copy(from.join(file), dir.join(file)).unwrap();
    }
    let header = std::fs::read_to_string(from.join("h2o_sym/reference.json")).unwrap();
    let read = |text: &str| {
        std::fs::write(case.join("reference.json"), text).unwrap();
        load_in(&dir, "h2o_sym").map_err(|e| e.to_string())
    };
    assert!(read(&header).is_ok());
    for (old, new, says) in [
        ("\"n_virtual\": 6", "\"n_virtual\": 5", "add up"),
        (
            "\"n_active_electrons\": 4",
            "\"n_active_electrons\": 3",
            "singlet",
        ),
        (
            "\"n_active_electrons\": 4",
            "\"n_active_electrons\": 2",
            "ci.npy",
        ),
        ("\"nao\": 13", "\"nao\": 12", "c.npy"),
        ("\"e_ref\"", "\"e_other\"", "no e_ref"),
    ] {
        assert!(header.contains(old), "{old}");
        let error = read(&header.replace(old, new)).unwrap_err();
        assert!(error.contains(says), "{new}: {error}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The points of the two curves (#6329); a dense energy is of one of them and
/// below its CASSCF's.
#[test]
fn the_curves_are_whole() {
    let dir = reference_dir().join("curves");
    let text = std::fs::read_to_string(dir.join("dense.json")).unwrap();
    let dense: serde_json::Value = serde_json::from_str(&text).unwrap();
    let names = names_in(&dir).unwrap();
    let of = |curve: &str| names.iter().filter(|x| x.starts_with(curve)).count();
    assert_eq!((of("ethylene_twist_"), of("butene_stretch_")), (10, 9));
    for name in &names {
        let r = load_in(&dir, name).unwrap();
        assert_eq!((r.n_active, r.n_active_electrons), (2, 2), "{name}");
        if let Some(energy) = dense[name]["energy"].as_f64() {
            assert!(energy < r.e_ref, "{name}: {energy}");
        }
    }
    let dense = dense.as_object().unwrap();
    assert!(dense.keys().all(|x| names.contains(x)));
}
