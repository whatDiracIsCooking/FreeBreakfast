//! Every pointwise XC golden of `tests/data/` (written by
//! `tools/grid/reference_xc.py`) loads, and each array's dimensions are the
//! ones `xc.json` states: its `shape` and `columns`, `n_rho` × `n_s` rows,
//! each kept density past twice the functional's threshold, in the ladder's
//! order. `tests/data/README.md` is the layout.

use std::path::PathBuf;

use serde_json::Value;

fn data(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file)
}

fn usize_of(v: &Value) -> usize {
    v.as_u64().expect("a count") as usize
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("a list")
        .iter()
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

#[test]
fn every_functional_matches_its_header() {
    let text = std::fs::read_to_string(data("xc.json")).expect("the header reads");
    let h: Value = serde_json::from_str(&text).expect("the header is JSON");
    assert_eq!(h["spin"], 0);
    assert_eq!(h["deriv"], 1);
    let rho_ladder = floats(&h["rho_ladder"]);
    let s_ladder = floats(&h["s_ladder"]);
    let functionals = h["functionals"].as_array().expect("functionals");
    let codes: Vec<&str> = functionals
        .iter()
        .map(|f| f["code"].as_str().expect("a code"))
        .collect();
    assert_eq!(
        codes,
        [
            "LDA_X",
            "LDA_C_VWN",
            "LDA_C_PW",
            "GGA_X_PBE",
            "GGA_C_PBE",
            "GGA_X_B88",
            "GGA_C_LYP",
            "LDA_C_VWN_RPA",
            "B3LYP",
        ]
    );
    for f in functionals {
        let family = f["family"].as_str().expect("a family");
        let (columns, n_s) = match family {
            "lda" => (vec!["rho", "e", "vrho"], 1),
            "gga" => (vec!["rho", "sigma", "e", "vrho", "vsigma"], s_ladder.len()),
            other => panic!("unknown family {other}"),
        };
        let named: Vec<&str> = f["columns"]
            .as_array()
            .expect("columns")
            .iter()
            .map(|c| c.as_str().expect("a column"))
            .collect();
        assert_eq!(named, columns, "{f}");
        assert_eq!(usize_of(&f["n_s"]), n_s);
        let threshold = f["dens_threshold"].as_f64().expect("a threshold");
        let kept: Vec<f64> = rho_ladder
            .iter()
            .copied()
            .filter(|&r| r > 2.0 * threshold)
            .collect();
        let n_rho = usize_of(&f["n_rho"]);
        assert_eq!(n_rho, kept.len(), "{f}");

        let name = f["file"].as_str().expect("a file name");
        let array = fb_io::npy::read_npy(&data(name)).expect("the golden reads");
        let rows = n_rho * n_s;
        assert_eq!(array.shape, [rows, columns.len()], "{name}");
        let header_shape: Vec<usize> = f["shape"]
            .as_array()
            .expect("a shape")
            .iter()
            .map(usize_of)
            .collect();
        assert_eq!(array.shape, header_shape, "{name}");
        // `read_npy` is first axis fastest: column c is data[c * rows..].
        for (i, &rho) in array.data[..rows].iter().enumerate() {
            assert_eq!(rho, kept[i / n_s], "{name} row {i}");
        }
        assert!(array.data.iter().all(|x| x.is_finite()), "{name}");
    }
}
