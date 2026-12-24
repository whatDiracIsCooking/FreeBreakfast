//! Every pointwise XC golden of `tests/data/` (written by
//! `tools/grid/reference_xc.py`) loads, and each array's dimensions are the
//! ones its header, `xc.json` (the first partials), `xc2.json` (the second) or
//! `xc3.json` (the third), states: its `shape` and `columns`, `n_rho` × `n_s` rows,
//! each kept density past twice the functional's threshold, in the ladder's
//! order. `xc.json`'s two further sections, the meta-GGAs' and the
//! range-separated hybrids', are held to their own ladders. The polarised arrays' header is `xc_spin.json`, and every row's
//! densities and gradients are the ones its rule gives. `tests/data/README.md`
//! is the layout.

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

fn strings(v: &Value) -> Vec<&str> {
    v.as_array()
        .expect("a list")
        .iter()
        .map(|x| x.as_str().expect("a string"))
        .collect()
}

fn codes(functionals: &[Value]) -> Vec<&str> {
    functionals
        .iter()
        .map(|f| f["code"].as_str().expect("a code"))
        .collect()
}

/// The functionals of every header, in order.
const CODES: [&str; 9] = [
    "LDA_X",
    "LDA_C_VWN",
    "LDA_C_PW",
    "GGA_X_PBE",
    "GGA_C_PBE",
    "GGA_X_B88",
    "GGA_C_LYP",
    "LDA_C_VWN_RPA",
    "B3LYP",
];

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

#[test]
fn every_functional_s_third_partials_match_their_header() {
    check(
        "xc3.json",
        3,
        &["rho", "v3rho3"],
        &[
            "rho",
            "sigma",
            "v3rho3",
            "v3rho2sigma",
            "v3rhosigma2",
            "v3sigma3",
        ],
    );
}

/// The second and third partials' rows are the first's: the same `rho` and
/// `sigma`, to the bit.
#[test]
fn the_higher_partials_are_at_the_first_s_points() {
    let first = header("xc.json");
    let cases = |h: &Value| h["functionals"].as_array().expect("functionals").clone();
    let higher = ["xc2.json", "xc3.json"].map(|h| cases(&header(h)));
    let pairs = higher.iter().flat_map(|h| cases(&first).into_iter().zip(h));
    for (a, b) in pairs {
        let points = |f: &Value| {
            let name = f["file"].as_str().expect("a file name");
            let array = fb_io::npy::read_npy(&data(name)).expect("the golden reads");
            let n = if f["family"] == "gga" { 2 } else { 1 };
            array.data[..n * array.shape[0]].to_vec()
        };
        assert_eq!(a["code"], b["code"]);
        assert_eq!(points(&a), points(b), "{}", a["code"]);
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
    assert_eq!(codes(functionals), CODES);
    for f in functionals {
        let family = f["family"].as_str().expect("a family");
        let (columns, n_s) = match family {
            "lda" => (lda, 1),
            "gga" => (gga, s_ladder.len()),
            other => panic!("unknown family {other}"),
        };
        let named = strings(&f["columns"]);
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

/// A case's array, held to its header's `shape` and to `columns`, every value
/// finite; first axis fastest, column `c` at `c * rows`.
fn table(f: &Value, columns: &[&str]) -> (usize, Vec<f64>) {
    let name = f["file"].as_str().expect("a file name");
    let array = fb_io::npy::read_npy(&data(name)).expect("the golden reads");
    let shape: Vec<usize> = f["shape"]
        .as_array()
        .expect("a shape")
        .iter()
        .map(usize_of)
        .collect();
    assert_eq!(array.shape, shape, "{name}");
    assert_eq!(shape[1], columns.len(), "{name}");
    assert_eq!(strings(&f["columns"]), columns, "{name}");
    assert!(array.data.iter().all(|x| x.is_finite()), "{name}");
    (shape[0], array.data)
}

/// The meta-GGAs' rows are ρ × s × α without (s, α) = (0, 0): ρ to the bit, σ
/// and τ to 1e-14, and τ above the von Weizsäcker bound `σ/(8ρ)`.
#[test]
fn every_meta_gga_matches_its_header() {
    let h = header("xc.json");
    let ladder = floats(&h["rho_ladder"]);
    let section = &h["mgga"];
    let functionals = section["functionals"].as_array().expect("functionals");
    assert_eq!(
        codes(functionals),
        [
            "MGGA_X_TPSS",
            "MGGA_C_TPSS",
            "MGGA_X_R2SCAN",
            "MGGA_C_R2SCAN"
        ]
    );
    let rho = floats(&section["rho"]);
    assert!(rho.iter().eq(ladder.iter().step_by(2)));
    let (s, alpha) = (floats(&section["s"]), floats(&section["alpha"]));
    assert_eq!((s[0], alpha[0], alpha[7]), (0.0, 0.0, 5.0));
    assert!(alpha.contains(&1.0));
    let mut points = Vec::new();
    for &r in &rho {
        for &s in &s {
            let of_s = alpha.iter().filter(|&&a| s > 0.0 || a > 0.0);
            points.extend(of_s.map(|&a| (r, s, a)));
        }
    }
    let k_f2 = (3.0 * std::f64::consts::PI.powi(2)).powf(2.0 / 3.0);
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-14 * b.abs();
    for f in functionals {
        assert_eq!(f["family"], "mgga");
        assert!(rho[0] > 2.0 * f["dens_threshold"].as_f64().expect("a threshold"));
        let (rows, data) = table(f, &["rho", "sigma", "tau", "e", "vrho", "vsigma", "vtau"]);
        assert_eq!(rows, points.len());
        for (i, &(r, s, a)) in points.iter().enumerate() {
            let [got_rho, sigma, tau] = [0, 1, 2].map(|c| data[c * rows + i]);
            assert_eq!(got_rho, r);
            let bound = sigma / (8.0 * r);
            assert!(close(sigma, 4.0 * k_f2 * (r.powf(4.0 / 3.0) * s).powi(2)));
            assert!(close(tau, bound + a * 0.3 * k_f2 * r.powf(5.0 / 3.0)));
            assert!(tau > bound, "{} row {i}", f["code"]);
        }
    }
}

/// The range-separated hybrids' semilocal parts, and CAM-B3LYP's attenuated
/// B88 alone, are at the GGAs' rows, to the bit, with their (ω, α, β).
#[test]
fn every_range_separated_hybrid_matches_its_header() {
    let h = header("xc.json");
    let functionals = h["rsh"]["functionals"].as_array().expect("functionals");
    assert_eq!(
        codes(functionals),
        ["HYB_GGA_XC_CAM_B3LYP", "HYB_GGA_XC_WB97X", "GGA_X_ITYH"]
    );
    let gga = fb_io::npy::read_npy(&data("xc_gga_x_b88.npy")).expect("the golden reads");
    for f in functionals {
        assert_eq!(f["family"], "gga");
        let (rows, data) = table(f, &["rho", "sigma", "e", "vrho", "vsigma"]);
        assert_eq!(data[..2 * rows], gga.data[..2 * gga.shape[0]]);
    }
    let split = |f: &Value| ["omega", "alpha", "beta"].map(|k| f[k].as_f64().expect(k));
    let [cam, wb97x, ityh] = [0, 1, 2].map(|i| &functionals[i]);
    assert_eq!(split(cam), [0.33, 0.65, -0.46]);
    assert_eq!(split(wb97x), [0.3, 1.0, -0.842294]);
    assert_eq!(ityh["omega"], cam["omega"]);
    let components: Vec<(f64, &str)> = cam["components"]
        .as_array()
        .expect("components")
        .iter()
        .map(|c| {
            (
                c[0].as_f64().expect("a weight"),
                c[1].as_str().expect("a code"),
            )
        })
        .collect();
    assert_eq!(
        components,
        [
            (0.35, "GGA_X_B88"),
            (0.46, "GGA_X_ITYH"),
            (0.19, "LDA_C_VWN"),
            (0.81, "GGA_C_LYP")
        ]
    );
}

/// A polarised GGA golden's columns, libxc's component order; an LDA's are
/// those without `sigma`.
const SPIN_COLUMNS: [&str; 26] = [
    "rho_a",
    "rho_b",
    "sigma_aa",
    "sigma_ab",
    "sigma_bb",
    "e",
    "vrho_a",
    "vrho_b",
    "vsigma_aa",
    "vsigma_ab",
    "vsigma_bb",
    "v2rho2_aa",
    "v2rho2_ab",
    "v2rho2_bb",
    "v2rhosigma_a_aa",
    "v2rhosigma_a_ab",
    "v2rhosigma_a_bb",
    "v2rhosigma_b_aa",
    "v2rhosigma_b_ab",
    "v2rhosigma_b_bb",
    "v2sigma2_aa_aa",
    "v2sigma2_aa_ab",
    "v2sigma2_aa_bb",
    "v2sigma2_ab_ab",
    "v2sigma2_ab_bb",
    "v2sigma2_bb_bb",
];

/// Each polarised array has its header's shape and columns, and its rows are
/// total density × ζ × s × the gradients' cosine (one at ζ = 1), as
/// `tests/data/README.md` states the rule: the densities to the bit, and σ to
/// 1e-14, a few roundings of the powers it is made of.
#[test]
fn every_polarised_functional_matches_its_header() {
    let h = header("xc_spin.json");
    assert_eq!(h["spin"], 1);
    assert_eq!(h["deriv"], 2);
    let ladder = floats(&header("xc.json")["rho_ladder"]);
    let s_ladder = floats(&h["s_ladder"]);
    let zetas = floats(&h["zetas"]);
    let cosines = floats(&h["cosines"]);
    assert_eq!(zetas, [0.0, 0.3, 0.9, 1.0]);
    assert_eq!(cosines, [1.0, 0.0, -1.0]);
    let functionals = h["functionals"].as_array().expect("functionals");
    assert_eq!(codes(functionals), CODES);
    for f in functionals {
        let gga = match f["family"].as_str().expect("a family") {
            "lda" => false,
            "gga" => true,
            other => panic!("unknown family {other}"),
        };
        let columns: Vec<&str> = SPIN_COLUMNS
            .into_iter()
            .filter(|c| gga || !c.contains("sigma"))
            .collect();
        assert_eq!(strings(&f["columns"]), columns, "{f}");
        for list in [
            "limit_columns_at_s0",
            "limit_columns_at_zeta1",
            "dropped_columns_at_zeta1",
        ] {
            assert!(strings(&f[list]).iter().all(|c| columns.contains(c)), "{f}");
        }
        let threshold = f["dens_threshold"].as_f64().expect("a threshold");
        let kept: Vec<f64> = ladder
            .iter()
            .copied()
            .step_by(if gga { 2 } else { 1 })
            .filter(|&r| r * 0.05 > 2.0 * threshold)
            .collect();
        assert_eq!(floats(&f["rho"]), kept, "{f}");
        assert_eq!(usize_of(&f["n_s"]), if gga { s_ladder.len() } else { 1 });

        let name = f["file"].as_str().expect("a file name");
        let array = fb_io::npy::read_npy(&data(name)).expect("the golden reads");
        let shape: Vec<usize> = f["shape"]
            .as_array()
            .expect("a shape")
            .iter()
            .map(usize_of)
            .collect();
        assert_eq!(array.shape, shape, "{name}");
        assert_eq!(shape[1], columns.len(), "{name}");
        assert!(array.data.iter().all(|x| x.is_finite()), "{name}");

        let rows = shape[0];
        // First axis fastest: column c is data[c * rows..].
        let at = |c: usize, row: usize| array.data[c * rows + row];
        let gradient = |rho: f64, s: f64| {
            2.0 * (6.0 * std::f64::consts::PI.powi(2)).cbrt() * rho.powf(4.0 / 3.0) * s
        };
        let mut row = 0;
        for &rho in &kept {
            for &zeta in &zetas {
                let (a, b) = (rho * (1.0 + zeta) / 2.0, rho * (1.0 - zeta) / 2.0);
                for &s in if gga { &s_ladder[..] } else { &[0.0] } {
                    let angles = if gga && zeta < 1.0 { 3 } else { 1 };
                    for &cosine in &cosines[..angles] {
                        assert_eq!([at(0, row), at(1, row)], [a, b], "{name} row {row}");
                        if gga {
                            let (ga, gb) = (gradient(a, s), gradient(b, s));
                            for (c, want) in [(2, ga * ga), (3, cosine * ga * gb), (4, gb * gb)] {
                                let got = at(c, row);
                                assert!(
                                    (got - want).abs() <= 1e-14 * want.abs(),
                                    "{name} row {row}, {}: {got} vs {want}",
                                    columns[c]
                                );
                            }
                        }
                        row += 1;
                    }
                }
            }
        }
        assert_eq!(row, rows, "{name}");
    }
}
