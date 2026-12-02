//! A step's files with no device (tier 3): the overlap's round trip
//! through `common::round_trip` on a host-backed plan, its host steps
//! running into heap "device" buffers, and the mechanism's rules beside it
//! (`docs/step_files.md`).
//!
//! The bar is bitwise by analysis: the loaded S is the bytes the first run
//! wrote, read back with no arithmetic between them, and its packed
//! triangle is the build's own, S being exactly symmetric.

mod common;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{Config, OverlapStep, run};

/// Water in cc-pVDZ, the overlap alone, its table last.
const OVERLAP: &str = "calculation = \"overlap\"\n[molecule]\nxyz = \"h2o.xyz\"\n\
                       [basis]\nname = \"cc-pvdz\"\n[overlap]\n";

/// Whether `a` and `b` hold the same bits.
fn bitwise(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The overlap's round trip: `overlap.npy` written at the step's end, S
/// square `n_ao × n_ao`; loaded in a fresh plan, S's host copy the first
/// run's bitwise, and the loaded run's `overlap.npy` the input's bytes
/// (the helper); the two plans budgeted alike. Then a replay of the loaded
/// plan runs the step: a step loads on the first execute alone.
#[test]
fn the_overlap_round_trips_through_overlap_npy() {
    let (ran, mut loaded) = common::round_trip::<OverlapStep>(
        OVERLAP,
        Backing::Host,
        "step_files_host_overlap",
        &["overlap.npy"],
    );
    let n = ran.plan.bus().shared().dims.n_ao;
    let dir = ran.plan.bus().shared().config.output.clone().unwrap();
    let file = fb_io::npy::read_npy(&dir.join("overlap.npy")).unwrap();
    assert_eq!(file.shape, [n, n], "S square, n_ao × n_ao");
    let want = ran.plan.output(OverlapStep).s_host().unwrap().to_vec();
    assert!(bitwise(&file.data, &want), "overlap.npy is S's host copy");
    let got = loaded.plan.output(OverlapStep).s_host().unwrap().to_vec();
    assert!(bitwise(&got, &want), "the loaded S is the run's bitwise");
    let (a, b) = (ran.plan.bus().ledger(), loaded.plan.bus().ledger());
    assert_eq!(a.device_total(0), b.device_total(0), "gpu0's budget");
    assert_eq!(a.heap_total(), b.heap_total(), "the heap's budget");

    loaded.replay().unwrap();
    assert!(!loaded.loaded("overlap"), "a replay runs the step");
    let again = loaded.plan.output(OverlapStep).s_host().unwrap().to_vec();
    assert!(bitwise(&again, &want), "the replay builds the same S");
}

/// A step that names no files yet (every step but the overlap) is refused
/// at setup with `load = true`, input or no input, under a dry budget:
/// a config error naming its table, not a panic.
#[test]
fn a_load_of_a_step_with_no_files_is_a_config_error() {
    let input = common::fresh_output("step_files_host_no_files");
    std::fs::create_dir(&input).unwrap();
    let text = "calculation = \"rhf\"\n[molecule]\nxyz = \"h2o.xyz\"\n\
                [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                [orthogonalizer]\nload = true\n";
    let mut config = Config::parse(text, &common::geometry("")).unwrap();
    config.output = None;
    config.input = Some(input.clone());
    let Err(error) = run(config, Backing::Dry) else {
        panic!("the orthogonalizer has no files to load");
    };
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{}", error.message);
    assert!(
        error
            .message
            .starts_with("[orthogonalizer] load = true: the orthogonalizer step has no files"),
        "{}",
        error.message
    );
    std::fs::remove_dir_all(&input).unwrap();
}

/// With `[overlap] write = false`, the overlap keeps no host copy and
/// writes no file, under the calculation that would write it by default;
/// with `[overlap] write = true` in a calculation that would not, it keeps
/// one: `host_copy`'s condition is that the step writes.
#[test]
fn the_host_copy_is_kept_when_the_step_writes() {
    for (text, writes) in [
        (format!("{OVERLAP}write = false\n"), false),
        (
            "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n[overlap]\nwrite = true\n"
                .to_owned(),
            true,
        ),
        (
            "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n".to_owned(),
            false,
        ),
    ] {
        let mut config = Config::parse(&text, &common::geometry("")).unwrap();
        config.output = None;
        let dry = run(config, Backing::Dry).unwrap();
        assert_eq!(
            dry.plan.output(OverlapStep).s_host().is_some(),
            writes,
            "{text}"
        );
    }
}

/// The overlap writes `overlap.npy` at its own end, in execute mode:
/// after [`run`] and before [`Run::write`](fb_steps::Run::write), the file
/// is there and `timing.json`, the run's end, is not; and no temporary is
/// left beside it.
#[test]
fn overlap_npy_is_written_at_the_steps_end() {
    let dir = common::fresh_output("step_files_host_end");
    let mut config = Config::parse(OVERLAP, &common::geometry("")).unwrap();
    config.output = Some(dir.clone());
    let ran = run(config, Backing::Host).unwrap();
    assert!(dir.join("overlap.npy").is_file(), "written by the step");
    assert!(!dir.join("timing.json").exists(), "before the run's end");
    assert!(!dir.join("overlap.npy.tmp").exists(), "renamed");
    assert!(!ran.loaded("overlap"));
    std::fs::remove_dir_all(&dir).unwrap();
}
