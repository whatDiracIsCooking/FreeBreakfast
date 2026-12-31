//! A step's files with no device (tier 3): the overlap's round trip
//! through `common::round_trip` on a host-backed plan, its host steps
//! running into heap "device" buffers, and the mechanism's rules beside it
//! (`docs/step_files.md`).
//!
//! The bar is bitwise by analysis: the loaded S is the bytes the first run
//! wrote, read back with no arithmetic between them, and its packed
//! triangle is the build's own, S being exactly symmetric.

use fb_core::error_handling::{Error, ErrorKind};
use fb_core::testing::bits;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{Config, CoreHamiltonianStep, OverlapStep, run};

use crate::common;

/// Water in cc-pVDZ, the overlap alone, its table last.
const OVERLAP: &str = "[molecule]\nxyz = \"h2o.xyz\"\n\
                       [basis]\nname = \"cc-pvdz\"\n[overlap]\n";

/// Whether `a` and `b` hold the same bits.
fn bitwise(a: &[f64], b: &[f64]) -> bool {
    bits(a) == bits(b)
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

/// With `[overlap] write = false`, the overlap keeps no host copy and
/// writes no file, where it is the request and would write by default;
/// with `[overlap] write = true` it keeps one, and under `[scf]`, whose
/// closure plans it, it keeps none: `host_copy`'s condition is that the
/// step writes.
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
            "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
             [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n"
                .to_owned(),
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

/// A load that does not write holds no host copy: under
/// `[<step>] load = true, write = false` the overlap, the core
/// Hamiltonian and the metric each read their square file's lower
/// triangle straight into the staging the build fills, so the heap's dry
/// budget is exactly that of the step that neither loads nor writes; with
/// `write = true` the load reads into the host copy, and the heap is
/// exactly one `order²` copy of doubles more (`host_copy`'s condition is
/// that the step writes). Water's DF chain in cc-pVDZ, the files zeros of
/// the right shapes: a dry budget reads their headers alone.
#[test]
fn a_load_that_does_not_write_holds_no_host_copy() {
    let dry = |extra: &str, input: Option<&std::path::Path>| {
        let mut config = common::chain_with("h2o.xyz", extra);
        config.input = input.map(std::path::Path::to_path_buf);
        run(config, Backing::Dry).unwrap()
    };
    let base = dry("", None);
    let dims = &base.plan.bus().shared().dims;
    let (n, q) = (dims.n_ao, dims.eri.n_aux);
    let input = common::fresh_output("step_files_host_load_no_write");
    std::fs::create_dir(&input).unwrap();
    for (file, order) in [
        ("overlap.npy", n),
        ("core_hamiltonian.npy", n),
        ("metric.npy", q),
    ] {
        let zeros: Vec<f64> = std::iter::repeat_n(0.0, order * order).collect();
        fb_io::npy::write_npy(&input.join(file), &[order, order], &zeros).unwrap();
    }
    let heap = base.plan.bus().ledger().heap_total();
    for (step, order) in [("overlap", n), ("core_hamiltonian", n), ("metric", q)] {
        let copy = u64::try_from(order * order * size_of::<f64>()).unwrap();
        let loads = |write: bool| {
            dry(
                &format!("[{step}]\nload = true\nwrite = {write}\n"),
                Some(&input),
            )
        };
        let (read, kept) = (loads(false), loads(true));
        assert_eq!(
            read.plan.bus().ledger().heap_total(),
            heap,
            "[{step}] load, no write: no host copy"
        );
        assert_eq!(
            kept.plan.bus().ledger().heap_total(),
            heap + copy,
            "[{step}] load and write: the {order}² host copy, {copy} bytes"
        );
        assert_eq!(
            read.plan.bus().ledger().device_total(0),
            kept.plan.bus().ledger().device_total(0),
            "[{step}]: gpu0's budget"
        );
        if step == "overlap" {
            assert!(read.plan.output(OverlapStep).s_host().is_none());
            assert!(kept.plan.output(OverlapStep).s_host().is_some());
        }
        if step == "core_hamiltonian" {
            assert!(read.plan.output(CoreHamiltonianStep).h_host().is_none());
            assert!(kept.plan.output(CoreHamiltonianStep).h_host().is_some());
        }
    }
    std::fs::remove_dir_all(&input).unwrap();
}

/// Water's tables over its fitted ERI in cc-pVDZ, `tables` after them.
fn water(tables: &str) -> Config {
    let text = format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \
         \"cc-pvdz-jkfit\"\n{tables}"
    );
    let mut config = Config::parse(&text, &common::geometry("")).unwrap();
    config.output = None;
    config
}

/// Setup's refusal of `tables` on a dry budget with no `input`.
fn refused(tables: &str) -> Error {
    let Err(error) = run(water(tables), Backing::Dry) else {
        panic!("{tables} is refused");
    };
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{tables}{error}");
    error
}

const MP2: &str = "[mp2]\n[gradient]\n";
const MP2_HESSIAN: &str = "[mp2]\n[hessian]\n";
const CCSD: &str = "[ccsd]\n[gradient]\n";
const CCSD_HESSIAN: &str = "[ccsd]\n[hessian]\n";
const CASSCF: &str = "[casscf]\nncas = 4\nnelecas = 4\n";
/// Two roots at unequal weights, for the QD plans.
const SA2: &str = "[casscf]\nncas = 4\nnelecas = 4\nnroots = 2\nweights = [0.6, 0.4]\n";
const QD: &str = "[nevpt2]\nquasi_degenerate = true\ncontraction = \"sc\"\n";
const NAC: &str = "[nac]\nstates = [0, 1]\n";

/// The load of a step whose files are in the signs of another step's
/// solve, beside that step solved again: `InvalidConfig` naming both
/// tables, before a file is looked for, in every plan that reads the two
/// together. Rule: a step's files load beside the solve they were made at.
/// Each row is the plan, the table that loads and the table it needs.
#[test]
fn a_load_in_another_solves_signs_is_refused_naming_both_tables() {
    let store = "[hessian]\n[scf.response]\nexplicit_orbital_hessian = true\n";
    let rows: [(&[&str], &str, &str); 26] = [
        (&[MP2_HESSIAN], "scf.response", "scf"),
        (&[CCSD_HESSIAN], "scf.response", "scf"),
        (&["[scf]\n[cubic]\n"], "scf.response", "scf"),
        (&["[scf]\n[hessian]\n"], "df_gradient", "scf"),
        (&["[scf]\n[cubic]\n"], "df_gradient", "scf"),
        (&["[scf]\n", store], "mo_store", "scf"),
        (&["[mp2]\n"], "mp2_pairs", "scf"),
        (&[MP2], "mp2_density", "scf"),
        (&[MP2], "mp2_lagrangian", "scf"),
        (&[MP2_HESSIAN], "mp2_hessian_amplitudes", "scf"),
        (&["[ccsd]\n"], "ccsd", "scf"),
        (&[CCSD], "ccsd_lambda", "scf"),
        (&[CCSD], "ccsd_density", "scf"),
        (&[CCSD], "ccsd_response", "scf"),
        (&[CCSD_HESSIAN], "ccsd_hessian_amplitudes", "scf"),
        (&["[eom]\nroots = 2\n"], "eom", "scf"),
        (
            &["[eom]\nroots = 2\nproperties = true\n"],
            "eom_left",
            "scf",
        ),
        (&[CASSCF, "[hessian]\n"], "df_hessian", "casscf"),
        (
            &[CASSCF, "[hessian]\n"],
            "casscf_hessian_response",
            "casscf",
        ),
        (&[SA2, "[gradient]\n"], "casscf_response", "casscf"),
        (
            &[CASSCF, "[nevpt2]\n[gradient]\n"],
            "nevpt2_response",
            "casscf",
        ),
        (
            &[CASSCF, "[caspt2]\n[gradient]\n"],
            "caspt2_response",
            "casscf",
        ),
        (
            &[SA2, QD, "[hessian]\n"],
            "nevpt2_eigenvector_response",
            "casscf",
        ),
        (&[SA2, QD, NAC], "df_gradient", "casscf"),
        (
            &[SA2, QD, "[gradient]\n", NAC],
            "one_electron_gradient",
            "casscf",
        ),
        (&[SA2, QD, "[cubic]\n"], "nevpt2_hessian_skeleton", "casscf"),
    ];
    for (plan, table, upstream) in rows {
        let plan = plan.concat();
        // The table's own keys where the plan has it.
        let text = match plan.contains(&format!("[{table}]\n")) {
            true => plan.replace(
                &format!("[{table}]\n"),
                &format!("[{table}]\nload = true\n"),
            ),
            false => format!("{plan}[{table}]\nload = true\n"),
        };
        let message = refused(&text).message;
        let start = format!("[{table}] load = true beside a [{upstream}] that does not load");
        let fix = format!("set [{upstream}] load = true");
        assert!(message.starts_with(&start), "{text}{message}");
        assert!(message.contains(&fix), "{text}{message}");
    }
}

/// `[eom_left] load` needs `[eom] load` beside `[scf]`'s, L being
/// biorthonormal to that run's R: with the SCF's files there and loaded,
/// `InvalidConfig` naming `[eom]`.
#[test]
fn an_eom_left_load_needs_the_eoms_too() {
    let input = common::water_scf_input("step_files_host_eom_left");
    let mut config =
        water("[scf]\nload = true\n[eom]\nroots = 2\nproperties = true\n[eom_left]\nload = true\n");
    assert_eq!(config.gauge("eom_left"), ["scf", "eom"]);
    config.input = Some(input);
    let Err(error) = run(config, Backing::Dry) else {
        panic!("L beside another run's R is refused");
    };
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    let start = "[eom_left] load = true beside a [eom] that does not load";
    assert!(error.message.starts_with(start), "{error}");
}

/// Where no step of the plan reads a file's arrays beside the solve they
/// are in, the load alone is taken as far as its missing `input`; the
/// SCF's two are refused again where they write, which would leave them
/// beside another solve's orbitals.
#[test]
fn a_load_no_step_reads_in_its_signs_is_taken_alone() {
    let cphf = ["[scf]\n[hessian]\n[scf.response]\n"];
    let pass = ["[scf]\n[gradient]\n[df_gradient]\n"];
    let casscf = [CASSCF, "[gradient]\n[df_gradient]\n"];
    let coupling = [SA2, NAC, "[df_gradient]\n"];
    let swept = [SA2, QD, "[gradient]\n[one_electron_gradient]\n"];
    let skeleton = [SA2, QD, "[hessian]\n[nevpt2_hessian_skeleton]\n"];
    for plan in [&cphf[..], &pass, &casscf, &coupling, &swept, &skeleton] {
        let text = format!("{}load = true\n", plan.concat());
        let message = refused(&text).message;
        assert!(message.contains("no input is set"), "{text}{message}");
    }
    for plan in [cphf, pass] {
        let text = format!("{}load = true\nwrite = true\n", plan.concat());
        let message = refused(&text).message;
        assert!(message.contains("set [scf] load = true"), "{text}{message}");
    }
}
