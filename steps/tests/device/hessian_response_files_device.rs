//! `hessian_response`'s files on a card (tier 4): its round trip through
//! `common::round_trip` (`docs/step_files.md`, "The round-trip tests"),
//! water's DF-RHF Hessian in cc-pVDZ over cc-pVDZ-JKFIT under
//! `[scf]` with `[hessian]`, under the NaN fill and the allocation record
//! every test binary of the steps installs (`tests/common`).
//!
//! **The bars, by analysis, one run.** What a load reads from a file is
//! bitwise: U and the residuals are the bytes the first run wrote, read back with no arithmetic between them,
//! `hessian_response.json`'s `sweeps` and `passes` are integers, and its
//! moments' response terms and residuals, the dipole's, the quadrupole's
//! and the octupole's under `[scf.response] moment_derivatives = 3`, are
//! doubles written in their shortest round-tripping form and read back
//! exactly (`float_roundtrip`). The MO
//! stacks, B and `B̃` have no public accessor: the helper holds the loaded
//! run's files, written from the `Output` it read, to the first run's
//! bytes, which the first run wrote from its own. The Hessian after the
//! loaded step is held to `hessian_device.rs`'s bar of one run against
//! another of the tree, 1e-10 of its largest element, not bitwise: the
//! loading run makes the SCF, the gradient and the explicit pass again on
//! the card, and `response_hessian` forms H_resp from the loaded stacks
//! and `B̃`.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's host checks, outside any step's body"
)]

use crate::common;
use std::marker::PhantomData;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{Config, Hessian, HessianResponseStep, Run, Scf, run};

use common::max_abs_difference;
use fb_core::primitives::max_abs;
use fb_core::testing::bits;

/// The bar of one run's Hessian against another's, of its largest element:
/// `hessian_device.rs`'s `SAME_BAR`.
const SAME_BAR: f64 = 1e-10;

/// Water's Hessian calculation, every table but the step's.
// FULL CHAIN: a round trip, which runs the chain to write its files.
const WATER: &str = "[scf]\n[molecule]\nxyz = \"h2o.xyz\"\n\
                     [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                     [resources]\nnan_fill = true\n";

/// The step's table, with the key that adds the quadrupole's and the
/// octupole's columns.
const OCTUPOLE: &str = "[scf.response]\nmoment_derivatives = 3\n";

/// The step's files.
const FILES: [&str; 8] = [
    "hessian_response.json",
    "orbital_response.npy",
    "cphf_residuals.npy",
    "overlap_derivative_mo.npy",
    "fock_derivative_mo.npy",
    "overlap_density_two_electron_mo.npy",
    "cphf_right_hand_side.npy",
    "cphf_stationary_right_hand_side.npy",
];

/// Whether `a` and `b` hold the same bits.
fn bitwise(a: &[f64], b: &[f64]) -> bool {
    bits(a) == bits(b)
}

/// `file` of `run`'s output is of `shape` and holds `data` in C order,
/// bitwise.
fn file_holds(run: &Run, file: &str, shape: &[usize], data: &[f64]) {
    let dir = run.plan.bus().shared().config.output.clone().unwrap();
    let mut read = vec![f64::NAN; data.len()];
    fb_io::npy::read_npy_c_into(&dir.join(file), shape, &mut read).unwrap();
    assert!(bitwise(&read, data), "{file} holds the Output's bytes");
}

/// Water's response written, then loaded, its moments' columns through
/// the octupole's: each file the `Output`'s bytes in C order; the loaded
/// U, residuals, the moments' response terms and
/// residuals, sweeps and passes bitwise; the Hessian after it at its bar.
/// A `hessian_response.json` that is not the record, or that holds no
/// octupole's response term, is refused at a dry setup.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "every load reads the files the first run wrote, so they are one chain"
)]
// FULL CHAIN: a round trip, which runs the chain to write its files.
/// Slow: `hessian_files_device.rs`' `waters_hessian_round_trips_through_its_files` is its fast representative.
fn waters_loaded_hessian_response_gives_the_same_hessian() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let (ran, loaded) = common::round_trip::<HessianResponseStep>(
        &format!("{WATER}[hessian]\n{OCTUPOLE}"),
        Backing::Real,
        "hessian_response_files_device",
        &FILES,
    );
    let dims = &ran.plan.bus().shared().dims;
    let (n, o, x) = (dims.n_ao, dims.n_beta, 3 * dims.n_atom);
    let (a, b) = (
        ran.plan.output(HessianResponseStep),
        loaded.plan.output(HessianResponseStep),
    );
    file_holds(&ran, FILES[1], &[x, o, n - o], a.u());
    file_holds(&ran, FILES[2], &[x], a.residuals());
    for (what, got, want) in [
        ("U", b.u(), a.u()),
        ("residuals", b.residuals(), a.residuals()),
    ] {
        assert!(bitwise(got, want), "the loaded {what}");
    }
    for order in 1..=3 {
        let nc = (order + 1) * (order + 2) / 2;
        assert_eq!(a.moment_response(order).len(), x * nc, "order {order}");
        assert_eq!(a.moment_residuals(order).len(), nc, "order {order}");
        for (what, got, want) in [
            (
                "residuals",
                b.moment_residuals(order),
                a.moment_residuals(order),
            ),
            (
                "response",
                b.moment_response(order),
                a.moment_response(order),
            ),
        ] {
            assert!(bitwise(got, want), "the loaded order {order}'s {what}");
        }
    }
    assert_eq!(
        (b.sweeps(), b.passes(), b.atoms()),
        (a.sweeps(), a.passes(), a.atoms()),
        "the CPHF's record and the batch"
    );
    println!(
        "water: the loaded U, residuals and moments' response bitwise; {} \
         sweeps, {} passes",
        b.sweeps(),
        b.passes()
    );

    let h = |run: &Run| {
        run.plan
            .output(Hessian::<Scf>(PhantomData))
            .total()
            .to_vec()
    };
    let largest = max_abs(&h(&ran));
    let off = max_abs_difference(&h(&loaded), &h(&ran));
    println!(
        "water, response loaded: max |H_loaded - H| = {off:.2e} of max |H| {largest:.4} \
         (bar {SAME_BAR:e} of it)"
    );
    assert!(!off.is_nan() && off <= SAME_BAR * largest, "{off:e}");
    let dir = ran.plan.bus().shared().config.output.clone().unwrap();
    let cphf = |run: &Run| {
        let dir = run.plan.bus().shared().config.output.clone().unwrap();
        let record: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("hessian.json")).unwrap())
                .unwrap();
        record["cphf"].clone()
    };
    assert_eq!(
        cphf(&loaded),
        cphf(&ran),
        "the Hessian takes the loaded CPHF's record"
    );

    let input = common::fresh_output("hessian_response_files_device_record");
    std::fs::create_dir(&input).unwrap();
    for file in &FILES[1..] {
        std::fs::copy(dir.join(file), input.join(file)).unwrap();
    }
    std::fs::write(input.join(FILES[0]), "{ \"sweeps\": 3 }\n").unwrap();
    let mut config = Config::parse(
        &format!("{WATER}[hessian]\n[scf.response]\nload = true\n"),
        &common::geometry(""),
    )
    .unwrap();
    config.output = None;
    config.input = Some(input.clone());
    let Err(error) = run(config, Backing::Dry) else {
        panic!("a hessian_response.json that is not the record is refused at setup");
    };
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{}", error.message);
    assert!(
        error.message.starts_with("[scf.response] load = true") && error.message.contains(FILES[0]),
        "{}",
        error.message
    );

    // A record written below the octupole: its octupole's term missing.
    let mut record: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join(FILES[0])).unwrap()).unwrap();
    record.as_object_mut().unwrap().remove("octupole_response");
    std::fs::write(input.join(FILES[0]), record.to_string()).unwrap();
    let mut config = Config::parse(
        &format!("{WATER}[hessian]\n{OCTUPOLE}load = true\n"),
        &common::geometry(""),
    )
    .unwrap();
    config.output = None;
    config.input = Some(input.clone());
    let Err(error) = run(config, Backing::Dry) else {
        panic!("a record with no octupole's response term is refused at order 3");
    };
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{}", error.message);
    assert!(
        error.message.contains("octupole_response holds 0 values"),
        "{}",
        error.message
    );
    std::fs::remove_dir_all(&input).unwrap();
}
