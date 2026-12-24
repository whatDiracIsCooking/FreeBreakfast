//! The excited-state goldens (`tests/data/ks_excited.json`, written by
//! `tools/grid/reference_ks_excited.py`) load by `common/ks_excited.rs` and
//! are what `tests/data/README.md` ("`ks_excited`") says of them: the
//! header's lists; unit directions of `3N`; two states a kind, kept or
//! dropped by name; each difference the stored energies' and good to 1e-7
//! hartree/bohr; at level 1 the excitation energies `ks_response`'s to 1e-10.

use serde_json::{Value, json};

#[path = "common/ks_excited.rs"]
mod golden;
#[path = "common/ks_response.rs"]
mod ks_response;
#[path = "common/ks_scf.rs"]
mod ks_scf;

use golden::{FUNCTIONALS, LEVELS, MOLECULES, State};

/// Hartree/bohr: each difference's own error, three- against five-point.
const DIFFERENCE_BAR: f64 = 1e-7;
/// Hartree: the excitation energies, and the ground states' relative.
const RESPONSE_BAR: f64 = 1e-10;
const ENERGY_BAR: f64 = 1e-12;
const STEP: f64 = 2.5e-4;

fn list(v: &Value) -> &[Value] {
    v.as_array().expect("a list")
}

/// What `--nocapture` shows: how far PySCF's analytic gradient, which holds
/// the grid and takes exact derivative integrals for the fitted ones, is from
/// the difference, by level. Printed, not held: the file's own `analytic_gap`.
#[test]
fn the_analytic_gradients_gaps() {
    println!("hartree/bohr; level   tda 1     tda 3     tddft 1   tddft 3");
    for name in MOLECULES {
        for functional in FUNCTIONALS {
            let [one, three] = LEVELS.map(|level| golden::excited(name, functional, level));
            let gap = |states: &[State]| states.iter().map(|s| s.analytic_gap).fold(0.0, f64::max);
            let row = [&one.tda, &three.tda, &one.tddft, &three.tddft].map(|s| gap(s));
            assert!(row.iter().all(|gap| gap.is_finite()));
            let row = row.map(|gap| format!("{gap:.1e}")).join("   ");
            println!("{name:12} {functional:8} {row}");
        }
    }
}

#[test]
fn every_state_is_what_it_says() {
    let h = golden::header();
    assert_eq!(h["pyscf_version"], "2.14.0");
    assert_eq!(h["levels"], json!(LEVELS));
    assert_eq!(h["states"], 2);
    assert_eq!(h["step"], STEP);
    assert_eq!(h["offsets"], json!([-2, -1, 1, 2]));
    assert_eq!(h["bars"]["difference"], DIFFERENCE_BAR);
    assert_eq!(h["bars"]["response"], RESPONSE_BAR);
    let names: Vec<&Value> = list(&h["cases"]).iter().map(|c| &c["name"]).collect();
    assert_eq!(names, MOLECULES);
    for (name, case) in MOLECULES.iter().zip(list(&h["cases"])) {
        let n3 = 3 * list(&case["z"]).len();
        let directions = golden::directions(name);
        assert_eq!(directions.len(), 3);
        for d in &directions {
            assert_eq!(d.len(), n3);
            assert!((d.iter().map(|x| x * x).sum::<f64>() - 1.0).abs() < 1e-14);
        }
        let mut rows = list(&case["excited"]).iter();
        for functional in FUNCTIONALS {
            for level in LEVELS {
                let what = format!("{name} {functional} level {level}");
                let row = rows.next().expect("a row a functional and level");
                assert_eq!(
                    (&row["functional"], &row["level"]),
                    (&json!(functional), &json!(level))
                );
                let states = golden::excited(name, functional, level);
                let ground = ks_scf::scf(name, functional, level).energy;
                assert!((states.energy / ground - 1.0).abs() <= ENERGY_BAR, "{what}");
                let known = (level == ks_response::LEVEL)
                    .then(|| ks_response::response(name, functional))
                    .map(|r| [r.tda, r.tddft]);
                for (i, (kind, states)) in [("tda", &states.tda), ("tddft", &states.tddft)]
                    .into_iter()
                    .enumerate()
                {
                    check(&format!("{what} {kind}"), &row[kind], states);
                    for s in states {
                        if let Some(known) = &known {
                            let error = (s.excitation_energy - known[i][s.state]).abs();
                            assert!(error <= RESPONSE_BAR, "{what} {kind}: {error:e}");
                        }
                    }
                }
            }
        }
        assert!(rows.next().is_none());
    }
}

/// One kind's two states, kept or dropped, and each kept one's differences.
fn check(what: &str, row: &Value, states: &[State]) {
    let dropped = list(&row["dropped"]);
    let mut places: Vec<u64> = dropped
        .iter()
        .map(|d| d["state"].as_u64().unwrap())
        .collect();
    places.extend(states.iter().map(|s| s.state as u64));
    places.sort_unstable();
    assert_eq!(places, [0, 1], "{what}");
    assert!(dropped.iter().all(|d| d["why"].is_string()), "{what}");
    for (s, stored) in states.iter().zip(list(&row["states"])) {
        assert_eq!((s.difference.len(), s.error.len()), (3, 3), "{what}");
        assert_eq!(list(&stored["energies"]).len(), 3, "{what}");
        for ((d, e), energies) in (s.difference.iter().zip(&s.error)).zip(list(&stored["energies"]))
        {
            let e4 = |k: usize| energies[k].as_f64().expect("an energy");
            let three = (e4(2) - e4(1)) / (2.0 * STEP);
            let five = (8.0 * (e4(2) - e4(1)) - (e4(3) - e4(0))) / (12.0 * STEP);
            // The subtractions' rounding, an ulp of 400 hartree over the step.
            assert!((d - five).abs() <= 1e-9, "{what}: {:e}", d - five);
            assert!(((five - three).abs() - e).abs() <= 1e-9, "{what}");
            assert!(*e <= DIFFERENCE_BAR, "{what}: {e:e}");
        }
    }
}
