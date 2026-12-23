//! Every golden of `tests/data/` (written by `tools/grid/reference.py`) loads,
//! and each array's dimensions are the ones its own JSON header states:
//! the header's `shape`, its `cases`' offsets and counts tiling the rows,
//! and the per-case sizes the scheme implies. `tests/data/README.md` is the
//! layout.

use std::path::{Path, PathBuf};

use serde_json::Value;

fn data(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file)
}

fn header(file: &str) -> Value {
    let text = std::fs::read_to_string(data(file)).expect("the header reads");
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

fn cases(h: &Value) -> &Vec<Value> {
    h["cases"].as_array().expect("cases")
}

/// A table of rows: the array has the header's shape, one column per named
/// column, and the cases' `offset`s tile its rows with `len(case)` each.
fn check_table(h: &Value, len: impl Fn(&Value) -> usize) -> fb_io::npy::NpyArray {
    let array = npy(&h["file"]);
    let shape = shape_of(&h["shape"]);
    assert_eq!(array.shape, shape);
    assert_eq!(shape[1], h["columns"].as_array().expect("columns").len());
    let mut next = 0;
    for case in cases(h) {
        assert_eq!(usize_of(&case["offset"]), next, "{case}");
        next += len(case);
    }
    assert_eq!(next, shape[0], "the cases tile the rows");
    array
}

fn geometry(case: &Value) -> usize {
    let z = case["z"].as_array().expect("charges");
    let coords = case["coords_bohr"].as_array().expect("coordinates");
    assert_eq!(z.len(), coords.len());
    for r in coords {
        assert_eq!(r.as_array().expect("a position").len(), 3);
    }
    z.len()
}

#[test]
fn index_names_every_golden() {
    let index = header("index.json");
    let names: Vec<&str> = index["goldens"]
        .as_array()
        .expect("goldens")
        .iter()
        .map(|v| v.as_str().expect("a name"))
        .collect();
    assert_eq!(
        names,
        [
            "radial",
            "atomic_shells",
            "atomic_points",
            "becke",
            "molecular",
            "errors",
            "ssf"
        ]
    );
    for name in names {
        assert!(data(&format!("{name}.json")).exists(), "{name}.json");
    }
}

#[test]
fn radial() {
    let h = header("radial.json");
    let array = check_table(&h, |c| usize_of(&c["n_rad"]));
    assert_eq!(cases(&h).len(), 6 * 3);
    // Radii are positive and weights too.
    assert!(array.data.iter().all(|&x| x > 0.0));
}

#[test]
fn atomic_shells() {
    let h = header("atomic_shells.json");
    let array = check_table(&h, |c| usize_of(&c["n_rad"]));
    assert_eq!(cases(&h).len(), 36 * 3, "H to Kr at three levels");
    let rows = array.shape[0];
    for case in cases(&h) {
        let (offset, n_rad) = (usize_of(&case["offset"]), usize_of(&case["n_rad"]));
        let counts: Vec<usize> = (offset..offset + n_rad)
            .map(|i| array.data[2 * rows + i] as usize)
            .collect();
        assert_eq!(counts.iter().sum::<usize>(), usize_of(&case["n_points"]));
        // The largest pruned count is the unpruned one, but for PySCF's
        // 50-point rule (H and He at level 0), whose NWChem table reaches
        // 74 points (tests/data/README.md, "atomic_shells").
        let n_ang = usize_of(&case["n_ang"]);
        let largest = if n_ang == 50 { 74 } else { n_ang };
        assert_eq!(counts.iter().max(), Some(&largest), "{case}");
    }
}

#[test]
fn atomic_points() {
    let h = header("atomic_points.json");
    check_table(&h, |c| usize_of(&c["n_points"]));
    let shells = header("atomic_shells.json");
    // A level-3 case's point count is the shell table's.
    for case in cases(&h).iter().filter(|c| c["level"] == 3) {
        let row = cases(&shells)
            .iter()
            .find(|s| s["z"] == case["z"] && s["level"] == 3)
            .expect("the shell table has it");
        assert_eq!(case["n_points"], row["n_points"]);
    }
}

#[test]
fn becke() {
    let h = header("becke.json");
    let names: Vec<&str> = cases(&h)
        .iter()
        .map(|c| c["name"].as_str().expect("a name"))
        .collect();
    assert_eq!(names, ["water", "formaldehyde", "random4"]);
    let box_points = usize_of(&h["box_points"]);
    let cloud = usize_of(&h["cloud_points_per_atom"]);
    for case in cases(&h) {
        let natm = geometry(case);
        let points = npy(&case["points_file"]);
        let weights = npy(&case["weights_file"]);
        let n = box_points + cloud * natm;
        assert_eq!(points.shape, [n, 3]);
        assert_eq!(shape_of(&case["points_shape"]), [n, 3]);
        assert_eq!(weights.shape, [n, natm]);
        assert_eq!(shape_of(&case["weights_shape"]), [n, natm]);
    }
}

#[test]
fn molecular() {
    let h = header("molecular.json");
    assert_eq!(h["columns"].as_array().expect("columns").len(), 4);
    for case in cases(&h) {
        let natm = geometry(case);
        let array = npy(&case["file"]);
        assert_eq!(array.shape, shape_of(&case["shape"]));
        let counts = shape_of(&case["atom_counts"]);
        let offsets = shape_of(&case["atom_offsets"]);
        assert_eq!(counts.len(), natm);
        assert_eq!(offsets.len(), natm);
        let mut next = 0;
        for (count, offset) in counts.iter().zip(&offsets) {
            assert_eq!(*offset, next);
            next += count;
        }
        assert_eq!(array.shape, [next, 4]);
    }
}

#[test]
fn errors() {
    let h = header("errors.json");
    let levels = shape_of(&h["levels"]);
    assert_eq!(levels, [1, 3, 5]);
    let missing = shape_of(&h["missing"]);
    let atoms = h["atoms"].as_array().expect("atoms");
    assert_eq!(atoms.len() + missing.len(), 36, "H to Kr");
    for atom in atoms {
        let z = usize_of(&atom["z"]);
        assert!(!missing.contains(&z));
        let rows = atom["levels"].as_array().expect("levels");
        assert_eq!(
            rows.iter()
                .map(|r| usize_of(&r["level"]))
                .collect::<Vec<_>>(),
            levels
        );
        for row in rows {
            let integral = row["integral"].as_f64().expect("an integral");
            let error = row["error"].as_f64().expect("an error");
            assert_eq!(integral - z as f64, error);
        }
    }
    for molecule in h["molecules"].as_array().expect("molecules") {
        geometry(molecule);
        let rows = molecule["levels"].as_array().expect("levels");
        assert_eq!(rows.len(), levels.len());
    }
}

#[test]
fn ssf() {
    let h = header("ssf.json");
    assert_eq!(h["becke_scheme"], "gen_grid.stratmann");
    // The `becke` cases, their points reused: each weights array is the
    // points' rows by the case's atoms, and the case is `becke.json`'s.
    let becke = header("becke.json");
    let ssf_becke = cases(&h["becke"]);
    assert_eq!(ssf_becke.len(), cases(&becke).len());
    for (case, original) in ssf_becke.iter().zip(cases(&becke)) {
        for key in [
            "name",
            "z",
            "coords_bohr",
            "seed",
            "points_file",
            "points_shape",
        ] {
            assert_eq!(case[key], original[key], "{key}");
        }
        let natm = geometry(case);
        let n = npy(&case["points_file"]).shape[0];
        let weights = npy(&case["weights_file"]);
        assert_eq!(weights.shape, [n, natm]);
        assert_eq!(shape_of(&case["weights_shape"]), [n, natm]);
    }
    // The molecular grids of `molecular.json`'s molecules at `errors.json`'s
    // levels, weights alone: one per point, the atoms' blocks tiling them.
    let molecular = &h["molecular"];
    let levels = shape_of(&molecular["levels"]);
    assert_eq!(levels, shape_of(&header("errors.json")["levels"]));
    let originals = header("molecular.json");
    let names: Vec<&Value> = cases(&originals).iter().map(|c| &c["name"]).collect();
    let grids = cases(molecular);
    assert_eq!(grids.len(), names.len() * levels.len());
    for (i, case) in grids.iter().enumerate() {
        assert_eq!(&case["name"], names[i / levels.len()]);
        assert_eq!(usize_of(&case["level"]), levels[i % levels.len()]);
        let natm = geometry(case);
        let weights = npy(&case["file"]);
        assert_eq!(weights.shape, shape_of(&case["shape"]));
        let counts = shape_of(&case["atom_counts"]);
        let offsets = shape_of(&case["atom_offsets"]);
        assert_eq!(counts.len(), natm);
        assert_eq!(offsets.len(), natm);
        let mut next = 0;
        for (count, offset) in counts.iter().zip(&offsets) {
            assert_eq!(*offset, next);
            next += count;
        }
        assert_eq!(weights.shape, [next]);
        // At the `molecular` golden's level its points are these.
        let original = cases(&originals)
            .iter()
            .find(|c| c["name"] == case["name"])
            .expect("molecular.json has it");
        if case["level"] == original["level"] {
            assert_eq!(case["atom_counts"], original["atom_counts"]);
            assert_eq!(shape_of(&original["shape"]), [next, 4]);
        }
        let integral = case["integral"].as_f64().expect("an integral");
        let error = case["error"].as_f64().expect("an error");
        assert_eq!(integral - usize_of(&case["electrons"]) as f64, error);
    }
}
