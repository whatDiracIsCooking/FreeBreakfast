//! `[caspt2]` on a card (tier 4), the step as a wrapper (`docs/step.md`,
//! "What the steps crate tests"): `caspt2.json`'s round trip over a
//! `[casscf]` (`docs/step_files.md`, "The round-trip tests"). The numbers
//! are `fb-mcscf`'s `caspt2_state_device.rs`', over the oracle's committed
//! references; the example's run through the binary is `examples.rs`'
//! `caspt2_example`.

use crate::common;

use fb_core_gpu::budget::Backing;
use fb_steps::Caspt2Step;

/// `caspt2.json` through [`common::round_trip`] on water's CAS(4,4) in
/// 6-31G at a real shift: the loading run's results the writing run's,
/// bitwise, since the record holds each number in its shortest round-trip
/// form.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, its first run writing what the second reads.
fn caspt2_json_round_trips() {
    let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"6-31g\"\n\
                [eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                [casscf]\nncas = 4\nnelecas = 4\n\
                [caspt2]\nshift = 0.2\n";
    let (ran, loaded) =
        common::round_trip::<Caspt2Step>(text, Backing::Real, "caspt2", &["caspt2.json"]);
    let (a, b) = (ran.plan.output(Caspt2Step), loaded.plan.output(Caspt2Step));
    assert_eq!(a.results().len(), 1);
    assert_eq!(a.results(), b.results());
}
