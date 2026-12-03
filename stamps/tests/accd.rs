//! `fb_stamps::accd` against `tools/atomic_cd`, the Python tool it ports:
//! the uncontracted acCD shells of C in cc-pVTZ and Fe in cc-pVDZ at the
//! Python `--no-contract` default threshold (1e-4) and at 1e-7, over the
//! compiled-in `data/basis/` sets the reference was generated from
//! (`tests/data/accd_selection.json`; its README there has the command).
//!
//! The bar, fixed by analysis: the same pivots per target l, and each
//! exponent within 1e-14 relative of Python's. An exponent is a closed-form
//! product of input exponents (a sum times a rational scale), so only a few
//! ulps of rounding separate the two. Most of them are Python's: its scale
//! `s²` goes through `exp(2 (lgamma … − lgamma …))`, which is off the exact
//! rational by at most 9.3e-15 relative over every (l, L ≤ 6) these cases
//! reach (f × f), against 6.7e-16 for the finite product here. One run.

use std::path::PathBuf;

use fb_io::basis::resolve_basis;
use fb_stamps::accd::uncontracted_shells;
use serde_json::Value;

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): an atomic SCF or an acCD contraction"
)]
fn uncontracted_shells_match_atomic_cd() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/accd_selection.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let reference: Value = serde_json::from_str(&text).unwrap();
    let cases = reference["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 4, "C/cc-pVTZ and Fe/cc-pVDZ at two thresholds");
    for case in cases {
        let basis = case["basis"].as_str().unwrap();
        let element = case["element"].as_str().unwrap();
        let threshold = case["threshold"].as_f64().unwrap();
        let z = match element {
            "C" => 6,
            "Fe" => 26,
            other => panic!("no Z for {other}"),
        };
        let stamp = resolve_basis(basis).expect("a compiled-in set");
        let got = uncontracted_shells(z, stamp.shells_for(z).unwrap(), threshold, None, None);
        let by_l = case["by_l"].as_array().unwrap();
        let top = by_l.iter().map(|b| b["l"].as_i64().unwrap()).max().unwrap();
        assert!(
            got.iter().all(|s| i64::from(s.angular_momentum()) <= top),
            "{element}/{basis} at {threshold}: a shell past l = {top}"
        );
        for entry in by_l {
            let l = i32::try_from(entry["l"].as_i64().unwrap()).unwrap();
            let want: Vec<f64> = entry["pivots"]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| e.as_str().unwrap().parse().unwrap())
                .collect();
            let mine: Vec<f64> = got
                .iter()
                .filter(|s| s.angular_momentum() == l)
                .map(|s| {
                    assert_eq!(s.primitives().len(), 1, "uncontracted");
                    assert_eq!(s.primitives()[0].coefficient, 1.0);
                    s.primitives()[0].exponent
                })
                .collect();
            let case = format!("{element}/{basis} at {threshold}, l = {l}");
            assert_eq!(mine.len(), want.len(), "{case}: pivot count");
            for (a, b) in mine.iter().zip(&want) {
                assert!(
                    (a - b).abs() <= 1e-14 * b,
                    "{case}: exponent {a:e} against {b:e}"
                );
            }
        }
    }
}
