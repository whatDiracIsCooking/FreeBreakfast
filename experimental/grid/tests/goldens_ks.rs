//! Every Kohn-Sham golden of `tests/data/` (`ks*`, written by
//! `tools/grid/reference_ks.py`) loads, and each array's dimensions are the
//! ones its JSON header, `ks.json`, states: the shells tiling the AOs, the
//! density matrix and each V_xc `nao × nao`, the AO values `10 × points ×
//! nao`, the density table one row per point and one column per named
//! column, and each gradient one row per atom. `tests/data/README.md`
//! ("`ks`") is the layout.

use std::path::{Path, PathBuf};

use serde_json::Value;

fn data(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file)
}

fn header() -> Value {
    let text = std::fs::read_to_string(data("ks.json")).expect("the header reads");
    serde_json::from_str(&text).expect("the header is JSON")
}

fn npy(file: &Value) -> fb_io::npy::NpyArray {
    let name = file.as_str().expect("a file name");
    fb_io::npy::read_npy(Path::new(&data(name))).expect("the golden reads")
}

fn usize_of(v: &Value) -> usize {
    v.as_u64().expect("a count") as usize
}

fn shape_of(v: &Value) -> Vec<usize> {
    v.as_array()
        .expect("a shape")
        .iter()
        .map(usize_of)
        .collect()
}

fn list<'a>(v: &'a Value, key: &str) -> &'a Vec<Value> {
    v[key]
        .as_array()
        .unwrap_or_else(|| panic!("{key} is a list"))
}

/// The array `case[file]` has the shape `case[shape]` states, and `want`.
fn array(case: &Value, file: &str, shape: &str, want: &[usize]) -> fb_io::npy::NpyArray {
    let a = npy(&case[file]);
    assert_eq!(a.shape, shape_of(&case[shape]), "{file}");
    assert_eq!(a.shape, want, "{file}");
    a
}

#[test]
fn header_names_the_scheme_and_the_cases() {
    let h = header();
    assert_eq!(h["becke_scheme"], "gen_grid.stratmann");
    assert_eq!(h["gradient_scheme"], "gen_grid.stratmann");
    assert_eq!(list(&h, "derivatives").len(), 10);
    assert_eq!(shape_of(&h["xc_levels"]), [1, 3]);
    let functionals = h["functionals"].as_object().expect("functionals");
    assert_eq!(
        functionals.keys().map(String::as_str).collect::<Vec<_>>(),
        ["lda_vwn", "pbe"]
    );
    let names: Vec<&str> = list(&h, "cases")
        .iter()
        .map(|c| c["name"].as_str().expect("a name"))
        .collect();
    assert_eq!(names, ["water", "formaldehyde"]);
}

#[test]
fn every_case_matches_its_header() {
    let h = header();
    let n_rho = list(&h, "rho_columns").len();
    let n_grad = list(&h, "grad_columns").len();
    let levels = shape_of(&h["xc_levels"]);
    let functionals = h["functionals"].as_object().expect("functionals");
    for case in list(&h, "cases") {
        let natm = list(case, "z").len();
        let coords = list(case, "coords_bohr");
        assert_eq!(coords.len(), natm);
        assert!(coords.iter().all(|r| r.as_array().expect("xyz").len() == 3));

        // The shells tile the AOs, atom by atom, each 2l + 1 wide.
        let nao = usize_of(&case["nao"]);
        let mut next = 0;
        let mut atom = 0;
        for shell in list(case, "shells") {
            assert_eq!(usize_of(&shell["first_ao"]), next, "{shell}");
            assert!(usize_of(&shell["atom"]) >= atom, "atoms in order");
            atom = usize_of(&shell["atom"]);
            next += 2 * usize_of(&shell["l"]) + 1;
        }
        assert_eq!(next, nao);
        assert_eq!(atom + 1, natm);

        let dm = array(case, "dm_file", "dm_shape", &[nao, nao]);
        for i in 0..nao {
            for j in 0..i {
                assert_eq!(dm.data[i + nao * j], dm.data[j + nao * i], "D is symmetric");
            }
        }
        let points = array(case, "points_file", "points_shape", &[200, 3]);
        let n = points.shape[0];
        array(case, "ao_file", "ao_shape", &[10, n, nao]);
        let rho = array(case, "rho_file", "rho_shape", &[n, n_rho]);
        // sigma is |grad rho|^2 of the same row.
        assert_eq!(case.get("tau_file").is_some(), case["name"] == "water");
        if case.get("tau_file").is_some() {
            array(case, "tau_file", "tau_shape", &[n]);
        }
        for p in 0..n {
            let grad: f64 = (1..4).map(|c| rho.data[p + n * c].powi(2)).sum();
            let sigma = rho.data[p + n * 4];
            assert!((grad - sigma).abs() <= 1e-14 * sigma.max(f64::MIN_POSITIVE));
        }

        // Each functional at each level, functional outermost.
        let energies = list(case, "energies");
        assert_eq!(energies.len(), functionals.len() * levels.len());
        for (i, e) in energies.iter().enumerate() {
            let name = functionals.keys().nth(i / levels.len()).expect("a name");
            assert_eq!(e["functional"], name.as_str());
            assert_eq!(usize_of(&e["level"]), levels[i % levels.len()]);
            array(e, "file", "shape", &[nao, nao]);
        }
        let gradients = list(case, "gradients");
        assert_eq!(gradients.len(), functionals.len());
        for g in gradients {
            assert_eq!(g["level"], h["grad_level"]);
            let table = array(g, "file", "shape", &[natm, n_grad]);
            // The total's columns, xc_x to xc_z, sum to zero over the atoms
            // to the header's `translation`.
            for c in 3..6 {
                let sum: f64 = (0..natm).map(|a| table.data[a + natm * c]).sum();
                assert!(sum.abs() <= h["bars"]["translation"].as_f64().expect("a bar"));
            }
        }
    }
}
