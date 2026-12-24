//! Every golden of the functionals and the dispersion past B3LYP
//! (`tests/data/ks_breadth*` and `d3.json`, written by
//! `tools/grid/reference_ks_breadth.py`) loads by `common/ks_breadth.rs` and
//! `common/d3.rs` and is what `tests/data/README.md` says of it: the header's
//! lists, each array the shape its row states, D symmetric, a gradient that
//! sums to zero over the atoms and, on water, is PySCF's own energy's
//! difference; D3's C6 symmetric and its gradient's sum zero.

use fb_host_scf::molecules;
use serde_json::{Value, json};

#[path = "common/d3.rs"]
mod d3;
#[path = "common/ks_breadth.rs"]
mod golden;

use golden::{FUNCTIONALS, GRAD_LEVEL, LEVELS, MOLECULES};

fn rows(v: &Value) -> &[Value] {
    v.as_array().expect("a list")
}

/// The largest `|Σ_A v_A|`.
fn sum(v: &[[f64; 3]]) -> f64 {
    let component = |k: usize| v.iter().map(|r| r[k]).sum::<f64>().abs();
    (0..3).map(component).fold(0.0, f64::max)
}

#[test]
fn the_self_consistent_goldens_are_what_they_say() {
    let h = golden::header();
    assert_eq!(h["pyscf_version"], "2.14.0");
    assert_eq!(h["becke_scheme"], "gen_grid.stratmann");
    assert_eq!(h["levels"], json!(LEVELS));
    assert_eq!(h["grad_level"], GRAD_LEVEL);
    let functionals = h["functionals"].as_object().expect("functionals");
    assert_eq!(functionals.len(), FUNCTIONALS.len());
    assert!(FUNCTIONALS.iter().all(|f| functionals.contains_key(*f)));
    // The published attenuations: CAM-B3LYP's 0.19 to 0.65, wB97X's
    // 0.157706 to 1.
    for (functional, x, long) in [
        ("tpss", 0.0, None),
        ("r2scan", 0.0, None),
        ("camb3lyp", 0.19, Some((0.33, 0.65))),
        ("wb97x", 0.157_706, Some((0.3, 1.0))),
    ] {
        assert_eq!(h["exact_exchange"][functional], x);
        let got = golden::long_range(functional);
        assert_eq!(got.is_some(), long.is_some(), "{functional}");
        if let (Some(got), Some((omega, at_infinity))) = (got, long) {
            assert_eq!(got.omega, omega);
            assert!(
                (x + got.fraction - at_infinity).abs() < 1e-15,
                "{functional}"
            );
            assert_eq!(got.metric_cutoff, 1e-7);
        }
    }
    let bar = |key: &str| h["bars"][key].as_f64().expect("a bar");
    assert_eq!((bar("fd"), bar("translation")), (1e-7, 1e-8));

    let names: Vec<&Value> = rows(&h["cases"]).iter().map(|c| &c["name"]).collect();
    assert_eq!(names, MOLECULES);
    for (name, case) in MOLECULES.iter().zip(rows(&h["cases"])) {
        let system = molecules::load(name).expect("the molecule loads");
        let atoms = system.molecule.atoms();
        for (a, atom) in atoms.iter().enumerate() {
            let r = [atom.position.x, atom.position.y, atom.position.z];
            assert_eq!(case["z"][a], atom.element as u64, "{name} atom {a}");
            assert_eq!(case["coords_bohr"][a], json!(r), "{name} atom {a}");
        }
        let electrons: f64 = atoms.iter().map(|a| f64::from(a.element as u32)).sum();
        let nao = system.basis().expect("the basis").nao_sphe() as usize;
        assert_eq!(rows(&case["scf"]).len(), FUNCTIONALS.len() * LEVELS.len());
        for row in rows(&case["scf"]) {
            let trace = row["trace_ds"].as_f64().expect("a trace");
            assert!((trace - electrons).abs() <= bar("trace_ds"), "{row}");
        }
        assert_eq!(rows(&case["gradients"]).len(), FUNCTIONALS.len());
        for (functional, row) in FUNCTIONALS.iter().zip(rows(&case["gradients"])) {
            assert_eq!(row["functional"], *functional);
            for level in LEVELS {
                let d = golden::scf(name, functional, level).density;
                assert_eq!(d.len(), nao * nao);
                assert!((0..nao * nao).all(|i| d[i] == d[i % nao * nao + i / nao]));
            }
            let g = golden::gradient(name, functional);
            for part in [&g.total, &g.xc] {
                assert_eq!(part.len(), atoms.len());
                assert!(sum(part) <= bar("translation"), "{name} {functional}");
            }
            let fd = row["fd_error"].as_f64();
            assert_eq!(fd.is_some(), *name == "water", "{name} {functional}");
            assert!(fd.is_none_or(|e| e <= bar("fd")), "{name} {functional}");
        }
    }
}

#[test]
fn the_dispersion_goldens_are_what_they_say() {
    let h = d3::header();
    assert_eq!(h["dftd3_version"], "1.7.0");
    let bar = |key: &str| h["bars"][key].as_f64().expect("a bar");
    let cases = d3::cases();
    assert_eq!(cases.len(), d3::SYSTEMS.len());
    for ((case, row), system) in (cases.iter().zip(rows(&h["cases"]))).zip(d3::SYSTEMS) {
        assert_eq!(case.name, system);
        let n = case.charges.len();
        assert_eq!(case.nuclei.len(), n);
        assert_eq!(case.coordination_numbers.len(), n);
        assert_eq!(case.c6.len(), n * n);
        for a in 0..n {
            for b in 0..n {
                let (ab, ba) = (case.c6[a * n + b], case.c6[b * n + a]);
                assert!(ab > 0.0 && (ab / ba - 1.0).abs() <= bar("c6"), "{system}");
            }
        }
        assert!(row["c6_error"].as_f64().expect("an error") <= bar("c6"));
        let methods: Vec<&str> = case.dispersion.iter().map(|d| &*d.method).collect();
        assert_eq!(methods, d3::METHODS);
        for (d, row) in case.dispersion.iter().zip(rows(&row["dispersion"])) {
            assert!(d.energy < 0.0, "{system}");
            assert_eq!(d.gradient.len(), n);
            assert!(sum(&d.gradient) <= bar("translation"), "{system}");
            assert!(row["fd_error"].as_f64().expect("an error") <= bar("fd"));
        }
    }
    assert_eq!(cases[3].charges.len(), 12);
}
