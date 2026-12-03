use super::*;

/// At `l = L` the exponent is the sum, exactly; g × g → s is the
/// Python docstring's ≈ 0.1375.
#[test]
fn effective_exponent_is_the_sum_at_the_top_and_shrinks_below() {
    assert_eq!(effective_exponent(3, 3, 2.5), 2.5);
    let s = effective_exponent(0, 8, 1.0);
    assert!((s - 0.1375).abs() < 1e-3, "{s}");
}

/// Eq. 9's l_occ ranges, at their edges.
#[test]
fn pruning_takes_l_occ_from_z() {
    assert_eq!(pruned_max_l(2, 1, 1), 2);
    assert_eq!(pruned_max_l(18, 2, 1), 4);
    assert_eq!(pruned_max_l(26, 3, 0), 5);
    assert_eq!(pruned_max_l(55, 0, 0), 6);
}

/// Two far-apart exponents are nearly orthogonal and both kept; two
/// equal ones are one pivot.
#[test]
fn the_cholesky_keeps_what_is_independent() {
    assert_eq!(pivots(&metric(0, &[1e-3, 1e3]), 1e-4).0.len(), 2);
    assert_eq!(pivots(&[1.0, 1.0, 1.0, 1.0], 1e-4).0, [0]);
}

/// The test data's directory.
fn data(name: &str) -> serde_json::Value {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

/// Parses a list of Python `repr` strings.
fn floats(value: &serde_json::Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e.as_str().unwrap().parse().unwrap())
        .collect()
}

/// `shells` of momentum `l`.
fn at_l(shells: &[ShellStamp], l: i32) -> Vec<&ShellStamp> {
    shells
        .iter()
        .filter(|s| s.angular_momentum() == l)
        .collect()
}

/// The coefficients against `tools/emit/accd_contraction_reference.py`'s,
/// `contract.py`'s method with the metric scaled to unit diagonal (`tests/
/// data/README.md`), for C, Fe and Zn in cc-pVTZ, aug-cc-pVTZ and def2-TZVP
/// at the `-6-6` settings: the same pivots (exponents within 1e-12
/// relative), the same function count per l, and each function within 1e-8
/// of the reference's in the Coulomb norm `√(δᵀ V δ)`, in which each is a
/// unit vector.
///
/// The bar, from analysis (#2140): both sides orthonormalize under the
/// unit-diagonal metric and decompose over integrals good to 1e-12
/// relative (#2138), and a kept function moves by that error over the
/// SVD's conditioning above the `s² = ε` cut, which these blocks keep well
/// inside 1e-8. One run.
#[test]
fn contraction_matches_the_scaled_reference() {
    let reference = data("accd_contraction.json");
    let threshold = reference["threshold"].as_f64().unwrap();
    let contraction_threshold = reference["contraction_threshold"].as_f64().unwrap();
    let max_l = i32::try_from(reference["max_l"].as_i64().unwrap()).unwrap();
    let cases = reference["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 9, "C, Fe and Zn in three sets");
    let mut worst: f64 = 0.0;
    for case in cases {
        let basis = case["basis"].as_str().unwrap();
        let element = case["element"].as_str().unwrap();
        let z = match element {
            "C" => 6,
            "Fe" => 26,
            "Zn" => 30,
            other => panic!("no Z for {other}"),
        };
        let stamp = fb_io::basis::resolve_basis(basis).expect("a compiled-in set");
        let shells = stamp.shells_for(z).unwrap();
        let (pivots, _) = selection(z, shells, threshold, Some(max_l), None);
        let (got, _) = contraction(shells, &pivots, contraction_threshold);
        let by_l = case["by_l"].as_array().unwrap();
        let want_ls: Vec<i64> = by_l.iter().map(|b| b["l"].as_i64().unwrap()).collect();
        let mut got_ls: Vec<i64> = got
            .iter()
            .map(|s| i64::from(s.angular_momentum()))
            .collect();
        got_ls.dedup();
        assert_eq!(got_ls, want_ls, "{element}/{basis}: the momenta kept");
        for entry in by_l {
            let l = i32::try_from(entry["l"].as_i64().unwrap()).unwrap();
            let name = format!("{element}/{basis}, l = {l}");
            let exponents = floats(&entry["exponents"]);
            let functions: Vec<Vec<f64>> = entry["coefficients"]
                .as_array()
                .unwrap()
                .iter()
                .map(floats)
                .collect();
            let mine = at_l(&got, l);
            assert_eq!(mine.len(), functions.len(), "{name}: function count");
            let v = first_component_metric(&pivot_shells(l, &exponents));
            let k = exponents.len();
            for (shell, want) in mine.iter().zip(&functions) {
                let primitives = shell.primitives();
                assert_eq!(primitives.len(), k, "{name}: primitive count");
                for (p, e) in primitives.iter().zip(&exponents) {
                    assert!(
                        (p.exponent - e).abs() <= 1e-12 * e,
                        "{name}: exponent {:e} against {e:e}",
                        p.exponent
                    );
                }
                let delta: Vec<f64> = primitives
                    .iter()
                    .zip(want)
                    .map(|(p, w)| p.coefficient - w)
                    .collect();
                let mut norm2 = 0.0;
                for q in 0..k {
                    for p in 0..k {
                        norm2 += delta[p] * v[p + (k * q)] * delta[q];
                    }
                }
                let norm = norm2.max(0.0).sqrt();
                worst = worst.max(norm);
                assert!(norm <= 1e-8, "{name}: Coulomb-norm difference {norm:e}");
            }
        }
    }
    eprintln!("largest Coulomb-norm difference: {worst:e}");
}

/// Whether the gates' fast mode is on: `FREE_BREAKFAST_FAST_TESTS` set,
/// non-empty and not starting with `0`, as `FBF_SKIP_IF_FAST_TESTS` reads it.
fn fast_tests() -> bool {
    std::env::var("FREE_BREAKFAST_FAST_TESTS").is_ok_and(|v| !v.is_empty() && !v.starts_with('0'))
}

/// Each committed acCD set, `data/aux_basis/README.md`'s commands: its
/// name, its orbital set, the Cholesky and contraction thresholds and
/// `max_l`.
const COMMITTED_SETS: [(&str, &str, f64, f64, i32); 8] = [
    ("cc-pVDZ-acCD", "cc-pVDZ", 1e-7, 1e-5, 4),
    ("cc-pVDZ-acCD-6-6", "cc-pVDZ", 1e-6, 1e-6, 6),
    ("cc-pVTZ-acCD-6-6", "cc-pVTZ", 1e-6, 1e-6, 6),
    ("aug-cc-pVDZ-acCD-6-6", "aug-cc-pVDZ", 1e-6, 1e-6, 6),
    ("aug-cc-pVTZ-acCD-6-6", "aug-cc-pVTZ", 1e-6, 1e-6, 6),
    ("def2-SVP-acCD-6-6", "def2-SVP", 1e-6, 1e-6, 6),
    ("def2-TZVP-acCD-6-6", "def2-TZVP", 1e-6, 1e-6, 6),
    ("6-31G**-acCD-6-6", "6-31G**", 1e-6, 1e-6, 6),
];

/// Every element of every committed acCD set regenerated at its settings:
/// per (element, l) the committed function count, and every exponent within
/// 1e-12 relative of the committed one. A count that differs passes only
/// when the element's smallest margin (a pivot residual's or an `s²`'s,
/// relative to its threshold) is within 1e-10, the integrals' 1e-12 moved
/// across the cut. The coefficients are not compared here: the committed
/// ones carry `contract.py`'s unscaled metric (good to about 1e-3 in the
/// Coulomb norm); [`contraction_matches_the_scaled_reference`] holds them.
/// Each set's smallest margins are printed.
#[test]
fn contraction_matches_every_committed_set() {
    // Slow: every element of eight sets, a few hundred contractions;
    // contraction_matches_the_scaled_reference is its fast representative.
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for (name, orbital, threshold, contraction_threshold, max_l) in COMMITTED_SETS {
        let committed = fb_io::basis::resolve_aux_basis(name).expect("a compiled-in aux set");
        let orbital = fb_io::basis::resolve_basis(orbital).expect("a compiled-in set");
        let (mut cholesky_margin, mut contraction_margin) = (f64::INFINITY, f64::INFINITY);
        for (&z, want) in committed.element_shells() {
            let shells = orbital.shells_for(z).unwrap();
            let (pivots, selected) = selection(z, shells, threshold, Some(max_l), None);
            let (got, contracted) = contraction(shells, &pivots, contraction_threshold);
            cholesky_margin = cholesky_margin.min(selected);
            contraction_margin = contraction_margin.min(contracted);
            let top = want
                .iter()
                .chain(&got)
                .map(ShellStamp::angular_momentum)
                .max()
                .unwrap();
            for l in 0..=top {
                let case = format!("{name} Z={z}, l = {l}");
                let (mine, theirs) = (at_l(&got, l), at_l(want, l));
                if mine.len() != theirs.len() {
                    assert!(
                        selected.min(contracted) <= 1e-10,
                        "{case}: {} functions against {}, margins {selected:e} / {contracted:e}",
                        mine.len(),
                        theirs.len()
                    );
                    continue;
                }
                for (a, b) in mine.iter().zip(&theirs) {
                    assert_eq!(a.nprimitives(), b.nprimitives(), "{case}: primitives");
                    for (p, q) in a.primitives().iter().zip(b.primitives()) {
                        assert!(
                            (p.exponent - q.exponent).abs() <= 1e-12 * q.exponent,
                            "{case}: exponent {:e} against {:e}",
                            p.exponent,
                            q.exponent
                        );
                    }
                }
            }
        }
        eprintln!("| {name} | {cholesky_margin:.1e} | {contraction_margin:.1e} |");
    }
}
