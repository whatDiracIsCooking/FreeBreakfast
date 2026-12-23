//! `[caspt2]` on a card (tier 4), the step as a wrapper (`docs/step.md`,
//! "What the steps crate tests"): `caspt2.json`'s round trip over a
//! `[casscf]` (`docs/step_files.md`, "The round-trip tests"), and
//! `frozen_core`'s count reaching the body. The numbers, frozen or not,
//! are `fb-mcscf`'s `caspt2_state_device.rs`', over the oracle's committed
//! references; the example's run through the binary is `examples.rs`'
//! `caspt2_example`.

use crate::common;

use std::path::Path;

use fb_core_gpu::budget::Backing;
use fb_steps::{Caspt2Step, Config};

/// Water's CAS(4,4) in 6-31G over cc-pVDZ-JKFIT, `[caspt2]` last.
// FULL CHAIN: its SCF and CASSCF in 6-31G are under 0.4 s a run, the
// round trip's two and the frozen core's three.
const WATER: &str = "[casscf]\nncas = 4\nnelecas = 4\n[molecule]\nxyz = \"h2o.xyz\"\n\
                     [basis]\nname = \"6-31g\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n[caspt2]\n";

/// `caspt2.json` through [`common::round_trip`] on water's CAS(4,4) in
/// 6-31G at a real shift: the loading run's results the writing run's,
/// bitwise, since the record holds each number in its shortest round-trip
/// form.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, its first run writing what the second reads.
fn caspt2_json_round_trips() {
    let text = format!("{WATER}shift = 0.2\n");
    let (ran, loaded) =
        common::round_trip::<Caspt2Step>(&text, Backing::Real, "caspt2", &["caspt2.json"]);
    let (a, b) = (ran.plan.output(Caspt2Step), loaded.plan.output(Caspt2Step));
    assert_eq!(a.results().len(), 1);
    assert_eq!(a.results(), b.results());
}

/// `frozen_core` through the wrapper on [`WATER`], unshifted: `true` is
/// the chemical core, O's 1s, which `caspt2.json` records as 1, its root
/// `frozen_core = 1`'s within 1e-10 hartree (`docs/caspt2.md`, "The
/// bars": the wrapper adds nothing), and its E2 above the all-electron
/// run's, the same Hylleraas functional minimized over fewer functions.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the count reaches the body only through the chain's config.
fn the_frozen_core_reaches_the_body() {
    // A run's one root: E0, E2 and the total.
    let root = |keys: &str, output: Option<&Path>| -> [f64; 3] {
        let text = format!("{WATER}{keys}");
        let mut config = Config::parse(&text, &common::geometry("")).unwrap();
        config.output = output.map(Path::to_path_buf);
        let run = common::converged(config);
        if output.is_some() {
            run.write().unwrap();
        }
        let out = run.plan.output(Caspt2Step);
        let results = out.results();
        assert_eq!(results.len(), 1, "{keys}");
        println!("{keys}: {:?}", results[0]);
        let r = &results[0];
        [r.e0, r.e2, r.total]
    };
    let dir = common::fresh_output("caspt2_frozen_core");
    let (chemical, one, all) = (
        root("frozen_core = true\n", Some(&dir)),
        root("frozen_core = 1\n", None),
        root("", None),
    );
    let text = std::fs::read_to_string(dir.join("caspt2.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(json["frozen_core"], 1, "O's 1s: {text}");
    for ((what, a), b) in ["E0", "E2", "the total"].iter().zip(chemical).zip(one) {
        assert!((a - b).abs() <= 1e-10, "{what}: {a} against {b}");
    }
    assert!(
        chemical[1] > all[1],
        "frozen {} against all-electron {}",
        chemical[1],
        all[1]
    );
}
