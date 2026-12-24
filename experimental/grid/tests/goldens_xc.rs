//! Every pointwise XC golden of `tests/data/` (written by
//! `tools/grid/reference_xc.py`) loads, and each array's dimensions are the
//! ones its header, `xc.json` (the first partials) or `xc2.json` (the second),
//! states: its `shape` and `columns`, `n_rho` × `n_s` rows,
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

fn header(file: &str) -> Value {
    let text = std::fs::read_to_string(data(file)).expect("the header reads");
    serde_json::from_str(&text).expect("the header is JSON")
}

#[test]
fn every_functional_matches_its_header() {
    check(
        "xc.json",
        1,
        &["rho", "e", "vrho"],
        &["rho", "sigma", "e", "vrho", "vsigma"],
    );
}

#[test]
fn every_functional_s_second_partials_match_their_header() {
    check(
        "xc2.json",
        2,
        &["rho", "v2rho2"],
        &["rho", "sigma", "v2rho2", "v2rhosigma", "v2sigma2"],
    );
}

/// The second partials' rows are the first's: the same `rho` and `sigma`,
/// to the bit.
#[test]
fn the_second_partials_are_at_the_first_s_points() {
    let (first, second) = (header("xc.json"), header("xc2.json"));
    let cases = |h: &Value| h["functionals"].as_array().expect("functionals").clone();
    for (a, b) in cases(&first).iter().zip(&cases(&second)) {
        let points = |f: &Value| {
            let name = f["file"].as_str().expect("a file name");
            let array = fb_io::npy::read_npy(&data(name)).expect("the golden reads");
            let n = if f["family"] == "gga" { 2 } else { 1 };
            array.data[..n * array.shape[0]].to_vec()
        };
        assert_eq!(a["code"], b["code"]);
        assert_eq!(points(a), points(b), "{}", a["code"]);
    }
}

/// Each case of the header `file` at `deriv`, whose arrays' columns are
/// `lda` or `gga` by family.
fn check(file: &str, deriv: u64, lda: &[&str], gga: &[&str]) {
    let h = header(file);
    assert_eq!(h["spin"], 0);
    assert_eq!(h["deriv"], deriv);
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
            "lda" => (lda, 1),
            "gga" => (gga, s_ladder.len()),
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
