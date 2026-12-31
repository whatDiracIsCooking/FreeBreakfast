//! The guess's file with no device (tier 3): its round trip through
//! `common::round_trip` on a host-backed plan, `guess.npy` written at the
//! step's end, and `[guess]`'s refusals (`docs/step_files.md`, "The
//! guess's paths").
//!
//! The bar is bitwise by analysis: the loaded D is the bytes the first run
//! wrote, read back with no arithmetic between them.

use fb_core::error_handling::ErrorKind;
use fb_core::testing::bits;
use fb_core_gpu::budget::{Backing, Kind};
use fb_core_gpu::flow::Bus;
use fb_steps::{Config, GuessStep, run};

use crate::common;

/// Water in cc-pVDZ, the guess alone, its table last.
const GUESS: &str = "[molecule]\nxyz = \"h2o.xyz\"\n\
                     [basis]\nname = \"cc-pvdz\"\n[guess]\n";

/// Whether `a` and `b` hold the same bits.
fn bitwise(a: &[f64], b: &[f64]) -> bool {
    bits(a) == bits(b)
}

/// The guess's round trip: `guess.npy` written, D square `n_ao × n_ao`;
/// loaded in a fresh plan, D's host copy the first run's bitwise, and the
/// loaded run's `guess.npy` the input's bytes (the helper); the two plans
/// budgeted alike.
#[test]
fn the_guess_round_trips_through_guess_npy() {
    let (ran, loaded) =
        common::round_trip::<GuessStep>(GUESS, Backing::Host, "guess_files_host", &["guess.npy"]);
    let n = ran.plan.bus().shared().dims.n_ao;
    let dir = ran.plan.bus().shared().config.output.clone().unwrap();
    let file = fb_io::npy::read_npy(&dir.join("guess.npy")).unwrap();
    assert_eq!(file.shape, [n, n], "D square, n_ao × n_ao");
    let want = ran.plan.output(GuessStep).d_host().unwrap().to_vec();
    assert!(bitwise(&file.data, &want), "guess.npy is D's host copy");
    let got = loaded.plan.output(GuessStep).d_host().unwrap().to_vec();
    assert!(bitwise(&got, &want), "the loaded D is the run's bitwise");
    let (a, b) = (ran.plan.bus().ledger(), loaded.plan.bus().ledger());
    assert_eq!(a.device_total(0), b.device_total(0), "gpu0's budget");
    assert_eq!(a.heap_total(), b.heap_total(), "the heap's budget");
}

/// The guess writes `guess.npy` at its own end, in execute mode: after
/// [`run`] and before [`Run::write`](fb_steps::Run::write), the file is
/// there and `timing.json`, the run's end, is not; no temporary is left
/// beside it, and no `d.npy`, its old name. The run took no card, and
/// `timing.json`'s `cards` is empty.
#[test]
fn guess_npy_is_written_at_the_steps_end() {
    let dir = common::fresh_output("guess_files_host_end");
    let mut config = Config::parse(GUESS, &common::geometry("")).unwrap();
    config.output = Some(dir.clone());
    let ran = run(config, Backing::Host).unwrap();
    assert!(dir.join("guess.npy").is_file(), "written by the step");
    assert!(!dir.join("timing.json").exists(), "before the run's end");
    assert!(!dir.join("guess.npy.tmp").exists(), "renamed");
    ran.write().unwrap();
    let text = std::fs::read_to_string(dir.join("timing.json")).unwrap();
    let record: serde_json::Value = serde_json::from_str(&text).unwrap();
    let cards = record["cards"].as_array().unwrap();
    assert!(cards.is_empty(), "no card taken: {cards:?}");
    assert!(!dir.join("d.npy").exists(), "the old name");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `load = true` beside a spelled `type` is a config error at setup, under
/// a dry budget, at the table's line, though the input holds a
/// `guess.npy` of the right shape; and `from`, gone, is refused at parse
/// as any unknown key is, at its line.
#[test]
fn a_load_beside_type_and_a_from_key_are_config_errors() {
    let input = common::fresh_output("guess_files_host_type");
    std::fs::create_dir(&input).unwrap();
    fb_io::npy::write_npy(&input.join("guess.npy"), &[24, 24], &[0.0; 24 * 24]).unwrap();
    let mut config = Config::parse(
        &format!("{GUESS}type = \"sad\"\nload = true\n"),
        &common::geometry(""),
    )
    .unwrap();
    config.output = None;
    config.input = Some(input.clone());
    let Err(error) = run(config, Backing::Dry) else {
        panic!("load = true beside type is refused");
    };
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{}", error.message);
    assert!(
        error
            .message
            .starts_with("config:5: [guess] load = true beside type"),
        "{}",
        error.message
    );
    std::fs::remove_dir_all(&input).unwrap();

    let error = Config::parse(
        &format!("{GUESS}from = \"guess.npy\"\n"),
        &common::geometry(""),
    )
    .unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{}", error.message);
    assert!(
        error.message.starts_with("config:6: unknown field `from`"),
        "{}",
        error.message
    );
}

/// `[guess] type = "orbitals"` at setup, under a dry budget: with no
/// `input`, with `orbitals.npy` missing from it, and with one a row longer
/// than `n_ao × n_ao`, each a config error naming the table and its key;
/// with the right shape it is budgeted, the guess's device scratch on gpu0
/// holding at least C, where the SAD guess has none (its budget depends on
/// `type`).
#[test]
fn an_orbitals_guess_without_its_file_is_a_config_error() {
    let input = common::fresh_output("guess_files_host_orbitals");
    std::fs::create_dir(&input).unwrap();
    let n = 24;
    let dry = |input: Option<&std::path::Path>, kind: &str| {
        let mut config = Config::parse(
            &format!("{GUESS}type = \"{kind}\"\n"),
            &common::geometry(""),
        )
        .unwrap();
        config.output = None;
        config.input = input.map(std::path::Path::to_owned);
        run(config, Backing::Dry)
    };
    let refused = |input: Option<&std::path::Path>, why: &str| {
        let Err(error) = dry(input, "orbitals") else {
            panic!("refused: {why}");
        };
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{}", error.message);
        assert!(
            error.message.starts_with("[guess] type = \"orbitals\": ")
                && error.message.contains(why),
            "{}",
            error.message
        );
    };
    refused(None, "no input is set");
    refused(Some(&input), "is missing");
    let file = input.join("orbitals.npy");
    fb_io::npy::write_npy(&file, &[n + 1, n], &[0.0; 25 * 24]).unwrap();
    refused(Some(&input), "has shape [25, 24], not [24, 24]");

    fb_io::npy::write_npy(&file, &[n, n], &[0.0; 24 * 24]).unwrap();
    let device_scratch = |run: &fb_steps::Run| -> u64 {
        let regions = run.plan.bus().ledger().regions();
        regions
            .iter()
            .filter(|r| r.step == "guess" && r.gpu == 0 && r.kind == Kind::Device)
            .map(|r| r.bytes)
            .sum()
    };
    let orbitals = dry(Some(&input), "orbitals").expect("the right shape is budgeted");
    let sad = dry(None, "sad").expect("the SAD guess is budgeted");
    assert!(
        device_scratch(&orbitals) >= (n * n * 8) as u64,
        "C's device copy"
    );
    assert_eq!(device_scratch(&sad), 0, "the SAD guess's device scratch");
    std::fs::remove_dir_all(&input).unwrap();
}
