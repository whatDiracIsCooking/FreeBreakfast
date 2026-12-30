//! One rule of the register (`docs/rules.md`) that a read of the crates'
//! `tests/` directories holds:
//!
//! - **A crate's tier 4 is a few test binaries** (`docs/testing.md`,
//!   "Running on a card: the process model"): a process per binary pays
//!   the device's context start, and every binary is a link of the whole
//!   workspace and its GPU libraries. So each crate of [`BINARIES`] keeps
//!   exactly the binaries listed there, each with why it is a process of
//!   its own, and a new case goes into one of them as a module.
//!
//! A binary is what cargo finds under `tests/`: a top-level `.rs` file,
//! or a directory holding `main.rs`. A directory without one (`common/`,
//! `data/`) is no binary. An unlisted binary fails, and so does a listed
//! one that is gone, so the list is edited in the PR that adds or drops
//! one. Tier 3: it reads directory listings and nothing else.

#![expect(
    clippy::unwrap_used,
    clippy::let_underscore_must_use,
    reason = "a test binary"
)]
#![forbid(unsafe_code)]

use std::path::Path;

use fb_doc_check::workspace_root;

/// Each crate held, its directory from the root, with the binaries of its
/// `tests/` and why each is a process of its own.
const BINARIES: &[(&str, &[(&str, &str)])] = &[
    (
        "integrals/gpu",
        &[
            (
                "device",
                "the device cases, a module per former file: one context start",
            ),
            ("host", "the host cases, a module per former file"),
        ],
    ),
    (
        "integrals/host",
        &[("host", "the host cases, a module per former file")],
    ),
    (
        "integrals/sys",
        &[
            (
                "device",
                "the device cases, a module per former file: one context start",
            ),
            ("host", "the host cases, a module per former file"),
        ],
    ),
    (
        "mcscf/gpu",
        &[
            (
                "device",
                "the device cases, a module per former file: one context start",
            ),
            ("host", "the host cases, a module per former file"),
        ],
    ),
    (
        "mrpt/gpu",
        &[
            (
                "device",
                "the device cases, a module per former file: one context start",
            ),
            ("host", "the host cases, a module per former file"),
            (
                "nevpt2_cubic_assembly",
                "the NEVPT2 cubic's one-root assembly and functional side: beside device's \
                 cases, the HIP card's nightly run passes a binary's deadline",
            ),
            (
                "nevpt2_cubic_one_root",
                "the NEVPT2 cubic's one-root body: beside device's or another one-root binary's \
                 cases, the HIP card's nightly run nears a binary's deadline",
            ),
            (
                "nevpt2_cubic_one_root_casscf",
                "the NEVPT2 cubic's one-root CASSCF side: beside device's or another one-root \
                 binary's cases, the HIP card's nightly run nears a binary's deadline",
            ),
            (
                "nevpt2_cubic_parts",
                "the NEVPT2 cubic's one-root parts: beside device's cases, the HIP card's \
                 nightly run passes a binary's deadline",
            ),
            (
                "nevpt2_cubic_qd_body",
                "the QD body cubic's dynamic-weight and k = 3 cases: beside device's or another of \
                 the body's cases, the HIP card's nightly run passes a binary's deadline",
            ),
            (
                "nevpt2_cubic_qd_body_casscf",
                "the QD body cubic's CASSCF side: beside device's or the parts binary's \
                 cases, the HIP card's nightly run passes a binary's deadline",
            ),
            (
                "nevpt2_cubic_qd_body_casscf_parts",
                "the QD body cubic's CASSCF side in three groups: beside device's or the \
                 side's binary's cases, the HIP card's nightly run passes a binary's deadline",
            ),
            (
                "nevpt2_cubic_qd_body_equal_pc",
                "the QD body cubic at equal weights under PC: beside device's or another of \
                 the body's cases, the HIP card's nightly run passes a binary's deadline",
            ),
            (
                "nevpt2_cubic_qd_body_equal_sc",
                "the QD body cubic at equal weights under SC: beside device's or another of \
                 the body's cases, the HIP card's nightly run passes a binary's deadline",
            ),
            (
                "nevpt2_cubic_qd_body_functional",
                "the QD body cubic's functional side: beside device's cases, the HIP card's \
                 nightly run passes a binary's deadline",
            ),
            (
                "nevpt2_cubic_qd_body_unequal_pc",
                "the QD body cubic at unequal weights under PC: beside device's or another of \
                 the body's cases, the HIP card's nightly run passes a binary's deadline",
            ),
            (
                "nevpt2_cubic_qd_body_unequal_sc",
                "the QD body cubic at unequal weights under SC: beside device's or another of \
                 the body's cases, the HIP card's nightly run passes a binary's deadline",
            ),
        ],
    ),
    (
        "recipes/gpu",
        &[
            (
                "device",
                "the device cases, a module per former file: one context start",
            ),
            (
                "planted_leak.rs",
                "the weekly ASan leg's self-check, built only under `planted-asan`: \
                 LeakSanitizer reports its leak at this process's exit",
            ),
            (
                "planted_oob.rs",
                "the weekly memcheck leg's self-check, built only under `planted-oob`: \
                 memcheck fails this process",
            ),
            (
                "planted_overflow.rs",
                "the weekly ASan leg's self-check, built only under `planted-asan`: \
                 AddressSanitizer fails this process",
            ),
        ],
    ),
    (
        "steps",
        &[
            (
                "budgeted_peak.rs",
                "reads this process's peak of budgeted device bytes against one run's charge",
            ),
            (
                "chain_vram.rs",
                "reads this process's device memory against what its budget allocated",
            ),
            (
                "clique_threads.rs",
                "counts this process's threads against a baseline",
            ),
            (
                "cubic_directional",
                "the cubics held to a directional difference, the averaged and dynamically \
                 weighted CASSCF's and the NEVPT2 response's: beside device's cases, the \
                 nightly run passes a binary's deadline on both cards",
            ),
            (
                "device",
                "the device cases, a module per former file: one context start",
            ),
            ("host", "the host cases, a module per former file"),
            (
                "leak_device.rs",
                "reads this process's device memory and resident set over whole runs",
            ),
            (
                "nevpt2_dw_cubic",
                "the QD-NEVPT2 cubic at dynamic weights, SC's example and PC's refusals, and one \
                 root's NEVPT2 cubic: beside device's cases, the nightly run passes a binary's \
                 deadline on both cards",
            ),
            (
                "nevpt2_dw_cubic_control",
                "the dynamic QD-NEVPT2 cubic's control at no weight corrections: its two chains \
                 beside another slow case pass a binary's nightly deadline on the slower card",
            ),
            (
                "nevpt2_dw_cubic_pc",
                "the PC-QD-NEVPT2 cubic's example at dynamic weights: its chain beside another \
                 slow case passes a binary's nightly deadline on the slower card",
            ),
            (
                "nevpt2_open_shell_cubic",
                "the open-shell NEVPT2 cubic: beside device's cases, the nightly run passes a \
                 binary's deadline on both cards, and one of its two cases has finished on no \
                 night",
            ),
            (
                "qd_nevpt2_cubic",
                "the SC-QD-NEVPT2 cubic's examples at fixed weights and PC's refusals in a \
                 cubic's run: beside device's cases, the nightly run passes a binary's deadline \
                 on both cards",
            ),
            (
                "qd_nevpt2_cubic_pc",
                "the PC-QD-NEVPT2 cubic's example at unequal weights: its chain beside another \
                 slow case passes a binary's nightly deadline on the slower card",
            ),
            (
                "qd_nevpt2_cubic_pc_equal",
                "the PC-QD-NEVPT2 cubic's example at equal weights: its chain beside another \
                 slow case passes a binary's nightly deadline on the slower card",
            ),
            (
                "stability",
                "the stability check: beside device's cases, the nightly run passes a binary's \
                 deadline on both cards",
            ),
            (
                "steps_threads.rs",
                "harness = false: counts this process's threads, libtest's would be counted",
            ),
        ],
    ),
];

/// The binaries of the `tests/` directory `dir`, sorted: each top-level
/// `.rs` file and each directory holding `main.rs`, by its name.
fn binaries(dir: &Path) -> Vec<String> {
    let mut out: Vec<String> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|e| e.unwrap().path())
        .filter(|p| {
            if p.is_dir() {
                p.join("main.rs").is_file()
            } else {
                p.extension().is_some_and(|x| x == "rs")
            }
        })
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    out.sort();
    out
}

/// Each departure of `found`, a crate's binaries, from `listed`.
fn failures(krate: &str, found: &[String], listed: &[(&str, &str)]) -> Vec<String> {
    let mut out = Vec::new();
    for f in found {
        if !listed.iter().any(|(l, _)| l == f) {
            out.push(format!(
                "{krate}/tests/{f} is a test binary {BINARIES_PATH} does not list: put its cases \
                 in one of the listed binaries as a module, or list it with why it is a process \
                 of its own (docs/testing.md, \"Running on a card: the process model\")"
            ));
        }
    }
    for (l, _) in listed {
        if !found.iter().any(|f| f == l) {
            out.push(format!(
                "{krate}/tests/{l} is listed in {BINARIES_PATH} but is gone: drop its entry"
            ));
        }
    }
    out
}

/// This file, as the failures name it.
const BINARIES_PATH: &str = "doc_check/tests/test_binaries.rs";

#[test]
fn each_crates_tests_are_its_listed_binaries() {
    let root = workspace_root();
    let mut out = Vec::new();
    for (krate, listed) in BINARIES {
        out.extend(failures(
            krate,
            &binaries(&root.join(krate).join("tests")),
            listed,
        ));
    }
    assert!(out.is_empty(), "{}", out.join("\n"));
}

#[test]
fn an_unlisted_binary_or_a_gone_one_fails() {
    let listed: &[(&str, &str)] = &[("device", "why"), ("old.rs", "why")];
    let found = ["device".to_owned(), "new_device.rs".to_owned()];
    let out = failures("steps", &found, listed);
    assert_eq!(out.len(), 2, "{out:?}");
    assert!(
        out[0].starts_with("steps/tests/new_device.rs is a test binary"),
        "{out:?}"
    );
    assert!(
        out[1].starts_with("steps/tests/old.rs is listed"),
        "{out:?}"
    );
}

#[test]
fn a_directory_without_main_is_no_binary() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("test_binaries");
    let _ = std::fs::remove_dir_all(&dir);
    for d in ["common", "device"] {
        std::fs::create_dir_all(dir.join(d)).unwrap();
    }
    std::fs::write(dir.join("common/mod.rs"), "").unwrap();
    std::fs::write(dir.join("device/main.rs"), "").unwrap();
    std::fs::write(dir.join("alone.rs"), "").unwrap();
    std::fs::write(dir.join("README.md"), "").unwrap();
    let found = binaries(&dir);
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(found, ["alone.rs", "device"]);
}
