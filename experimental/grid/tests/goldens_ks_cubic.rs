//! Every reference of the cubic contraction (`tests/data/ks_cubic.json` and
//! `host_scf`'s `reference/data/rhf_cubic/`, written by
//! `grid_ks_cubic_reference`) loads by `common/ks_cubic.rs` and is what
//! `tests/data/README.md` ("`ks_cubic`") says of it: the header's step,
//! seeds and bar; unit directions and a difference of `3N` each; the
//! error estimates within their bars, the difference's sum over the atoms
//! among them; and each pair's directions the same under every functional.

use fb_host_scf::molecules;
use serde_json::{Value, json};

#[path = "common/ks_cubic.rs"]
mod golden;

use golden::{FRACTIONS, FUNCTIONALS, LEVEL, MOLECULES, Pair, cubic, exchange_cubic};

/// Hartree/bohr³: what `ks_scf::cubic` and `rhf_cubic` are held to.
const BAR: f64 = 1e-7;
/// A fifth of it: a difference's own error.
const ACCURACY: f64 = 2e-8;
const SEEDS: [u64; 2] = [6515, 6516];

fn check_header(h: &Value, step: f64) {
    assert_eq!(h["step"], step);
    assert_eq!(h["seeds"], json!(SEEDS));
    assert_eq!(h["bar"], BAR);
    assert_eq!(h["accuracy"], ACCURACY);
}

fn keys(list: &Value, key: &str) -> Vec<Value> {
    let list = list.as_array().expect("a list");
    list.iter().map(|v| v[key].clone()).collect()
}

fn check(what: &str, natm: usize, pairs: &[Pair]) {
    assert_eq!(pairs.iter().map(|p| p.seed).collect::<Vec<_>>(), SEEDS);
    for p in pairs {
        for v in [&p.a, &p.b, &p.difference] {
            assert_eq!(v.len(), 3 * natm, "{what}");
        }
        for unit in [&p.a, &p.b] {
            let norm = unit.iter().map(|x| x * x).sum::<f64>().sqrt();
            assert!((norm - 1.0).abs() < 1e-14, "{what}: {norm}");
        }
        assert!(p.error <= BAR, "{what}: {:e}", p.error);
        assert!(p.step_error <= ACCURACY, "{what}: {:e}", p.step_error);
        let largest = p.difference.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        assert!(largest > 0.1, "{what}: {largest}");
        let sum = |k: usize| p.difference.iter().skip(k).step_by(3).sum::<f64>();
        let translation = (0..3).map(|k| sum(k).abs()).fold(0.0, f64::max);
        assert!(translation <= ACCURACY, "{what}: {translation:e}");
        assert_eq!(translation, p.translation, "{what}");
    }
}

#[test]
fn every_kohn_sham_difference_is_what_it_says() {
    let h = golden::header();
    check_header(&h, 1e-4);
    assert_eq!(h["level"], LEVEL);
    assert_eq!(keys(&h["cases"], "name"), MOLECULES);
    for (name, case) in MOLECULES.iter().zip(h["cases"].as_array().unwrap()) {
        assert_eq!(keys(&case["cubics"], "functional"), FUNCTIONALS);
        let natm = molecules::load(name).unwrap().molecule.atoms().len();
        for functional in FUNCTIONALS {
            let pairs = cubic(name, functional);
            check(&format!("{name} {functional}"), natm, &pairs);
            for (p, q) in pairs.iter().zip(exchange_cubic(name, 1.0)) {
                assert_eq!((&p.a, &p.b), (&q.a, &q.b), "{name} {functional}");
            }
        }
    }
}

#[test]
fn every_difference_with_no_functional_is_what_it_says() {
    for name in MOLECULES {
        let h = golden::exchange_header(name);
        check_header(&h, 3e-4);
        assert_eq!(keys(&h["fractions"], "exchange"), FRACTIONS);
        let natm = molecules::load(name).unwrap().molecule.atoms().len();
        for x in FRACTIONS {
            check(&format!("{name} x = {x}"), natm, &exchange_cubic(name, x));
        }
    }
}
