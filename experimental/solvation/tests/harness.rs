//! The reference harness (#5665): the solvents and each molecule's surface
//! summary are readable and are the milestone's set. The surface itself is
//! `tests/surface.rs`'s.

use fb_host_scf::molecules;
use fb_solvation::reference;

#[test]
fn the_references_are_the_milestone_set() {
    let solvents = reference::solvents().unwrap();
    let listed: Vec<(&str, f64)> = solvents
        .iter()
        .map(|s| (s.name.as_str(), s.epsilon))
        .collect();
    assert_eq!(listed, [("water", 78.3553), ("toluene", 2.3741)]);

    let table = reference::read_json("harness.json").unwrap();
    for test in molecules::all().unwrap() {
        let entry = &table[&test.name];
        let points = entry["points"].as_u64().unwrap();
        let area = entry["area"].as_f64().unwrap();
        println!("{:13} {points} points, {area:.6} bohr²", test.name);
        // 302 points a sphere, some of them inside another sphere.
        assert!(points > 302 && points < 302 * u64::from(test.molecule.natoms()));
        assert!(area > 0.0);
    }
}
