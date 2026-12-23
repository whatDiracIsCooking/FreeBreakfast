//! Every golden of `tests/data/` (written by `tools/grid/reference.py`) loads,
//! and each array's dimensions are the ones its own JSON header states:
//! the header's `shape`, its `cases`' offsets and counts tiling the rows,
//! and the per-case sizes the scheme implies. `tests/data/README.md` is the
//! layout. The self-consistent Kohn-Sham goldens (`ks_scf*`, written by
//! `tools/grid/reference_ks_scf.py`) are here too, through the loader their
//! users share, `common/ks_scf.rs`.

use std::path::{Path, PathBuf};

use serde_json::Value;

#[path = "common/ks_scf.rs"]
mod ks_scf;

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

/// The `ks_scf` goldens: the header's lists are the loader's, each molecule
/// is `fb_host_scf::molecules`' in its two bases, and each SCF's and
/// gradient's array has the dimensions its header states, `nao × nao` and
/// `natm × 6`.
#[test]
fn ks_scf_goldens() {
    let h = ks_scf::header();
    assert_eq!(h["becke_scheme"], "gen_grid.stratmann");
    assert_eq!(h["gradient_scheme"], "gen_grid.stratmann");
    assert_eq!(shape_of(&h["levels"]), ks_scf::LEVELS);
    assert_eq!(usize_of(&h["grad_level"]), ks_scf::GRAD_LEVEL);
    assert_eq!(
        h["grad_columns"].as_array().expect("columns").len(),
        6,
        "the total and the xc part"
    );
    assert_eq!(
        h["functionals"].as_object().expect("functionals").len(),
        ks_scf::FUNCTIONALS.len()
    );
    let names: Vec<&Value> = cases(&h).iter().map(|c| &c["name"]).collect();
    assert_eq!(names, ks_scf::MOLECULES);
    let translation = h["bars"]["translation"].as_f64().expect("a bar");
    let fd = h["bars"]["fd"].as_f64().expect("a bar");
    let trace = h["bars"]["trace_ds"].as_f64().expect("a bar");

    for name in ks_scf::MOLECULES {
        let case = ks_scf::case(&h, name);
        let natm = geometry(&case);
        let tree = fb_host_scf::molecules::load(name).expect("the molecule loads");
        let atoms = tree.molecule.atoms();
        assert_eq!(atoms.len(), natm);
        for (a, atom) in atoms.iter().enumerate() {
            let r = [atom.position.x, atom.position.y, atom.position.z];
            assert_eq!(case["z"][a], atom.element as u64, "{name} atom {a}");
            assert_eq!(case["coords_bohr"][a], serde_json::json!(r), "{name}");
        }
        let nao = usize_of(&case["nao"]);
        assert_eq!(tree.basis().expect("the basis").nao_sphe() as usize, nao);
        assert_eq!(
            tree.aux().expect("the fitting set").nao_sphe() as usize,
            usize_of(&case["naux"])
        );
        let mut next = 0;
        for shell in case["shells"].as_array().expect("shells") {
            assert_eq!(usize_of(&shell["first_ao"]), next, "{shell}");
            next += 2 * usize_of(&shell["l"]) + 1;
        }
        assert_eq!(next, nao, "the shells tile the AOs");

        // Each functional at each level, functional outermost.
        let rows = case["scf"].as_array().expect("SCFs");
        let order = ks_scf::FUNCTIONALS
            .iter()
            .flat_map(|f| ks_scf::LEVELS.map(|level| (*f, level)));
        assert_eq!(rows.len(), order.clone().count());
        let electrons: usize = shape_of(&case["z"]).iter().sum();
        for (row, (functional, level)) in rows.iter().zip(order) {
            assert_eq!(row["functional"], functional);
            assert_eq!(usize_of(&row["level"]), level);
            let trace_ds = row["trace_ds"].as_f64().expect("a trace");
            assert!((trace_ds - electrons as f64).abs() <= trace, "{row}");
            // The loader holds the array to the header's shape and nao × nao.
            let d = ks_scf::scf(name, functional, level).density;
            for i in 0..nao {
                for j in 0..i {
                    assert_eq!(d[i + nao * j], d[j + nao * i], "D is symmetric");
                }
            }
        }

        let gradients = case["gradients"].as_array().expect("gradients");
        assert_eq!(gradients.len(), ks_scf::FUNCTIONALS.len());
        for (row, functional) in gradients.iter().zip(ks_scf::FUNCTIONALS) {
            assert_eq!(row["functional"], functional);
            assert!(row["fd_error"].as_f64().expect("an error").abs() <= fd);
            let g = ks_scf::gradient(name, functional);
            for part in [&g.total, &g.xc] {
                assert_eq!(part.len(), natm);
                for k in 0..3 {
                    let sum: f64 = part.iter().map(|r| r[k]).sum();
                    assert!(sum.abs() <= translation, "{name} {functional}: {sum:e}");
                }
            }
        }
    }
}
