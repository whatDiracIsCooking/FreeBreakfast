//! `[cubic]` beside `[nevpt2]` with no device (tier 3,
//! `docs/nevpt2_cubic.md`, "Config"): the config's refusals, each an
//! `Error` value from setup at `[cubic]`'s line, naming its keys.
//!
//! - Refused, `InvalidConfig`: a `[casci]` reference; `frozen_core` other
//!   than `false` or 0; a state average's root without
//!   `quasi_degenerate`; `[cubic] root` other than 0 without it; with it a
//!   `root` past the QD states or other than a `[hessian] root` or
//!   `[gradient] root` beside it; the uniform perturbers.
//! - Past every refusal, a one-root SC or PC table and a QD state's are
//!   `Unsupported` at `[cubic]`'s line, the NEVPT2 cubic's steps past
//!   `nevpt2_cubic_skeleton` not built;
//!   an open shell is `Unsupported` at `[molecule]`'s spin line.

use fb_core::error_handling::{Error, ErrorKind};
use fb_core_gpu::budget::Backing;
use fb_steps::{Config, run};

use crate::common;

/// One root's CAS(4,4) of water.
const CASSCF: &str = "[casscf]\nncas = 4\nnelecas = 4\n";
/// Its two roots' state average.
const SA2: &str = "[casscf]\nncas = 4\nnelecas = 4\nnroots = 2\n";
/// SC-NEVPT2 of one root.
const SC: &str = "[nevpt2]\ncontraction = \"sc\"\n";
/// PC-QD-NEVPT2.
const QD: &str = "[nevpt2]\nquasi_degenerate = true\n";

/// The error of water's dry run in cc-pVDZ, `molecule` its `[molecule]`
/// table's further lines, with `tables` after `[eri]`, refused as `kind`
/// at the line `table`, naming each of `names`.
fn refused(molecule: &str, tables: &str, kind: ErrorKind, table: &str, names: &[&str]) -> Error {
    let text = format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n{molecule}[basis]\nname = \"cc-pvdz\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n{tables}"
    );
    let line = text.lines().position(|l| l == table).expect("the table") + 1;
    let mut config = Config::parse(&text, &common::geometry("")).expect("the config parses");
    config.output = None;
    let Err(error) = run(config, Backing::Dry) else {
        panic!("{tables} is refused");
    };
    println!("{error}");
    assert_eq!(error.kind, kind, "{error}");
    let at = format!("config:{line}: ");
    assert!(error.message.starts_with(&at), "{at}: {error}");
    for name in names {
        assert!(error.message.contains(name), "{name}: {error}");
    }
    error
}

/// Each refusal of `[cubic]` beside `[nevpt2]` as the config is read,
/// `InvalidConfig` at `[cubic]`'s line naming its keys.
#[test]
fn each_refusal_names_its_keys_at_the_cubics_line() {
    let casci = "[casci]\nncas = 4\nnelecas = 4\n";
    let uniform = "[nevpt2]\nquasi_degenerate = true\nperturbers = \"uniform\"\n";
    let cases: [(String, &[&str]); 9] = [
        (format!("{casci}{SC}[cubic]\n"), &["[casci]", "[casscf]"]),
        (
            format!("{CASSCF}{SC}frozen_core = true\n[cubic]\n"),
            &["[nevpt2] frozen_core = true", "frozen_core = false"],
        ),
        (
            format!("{CASSCF}[nevpt2]\nfrozen_core = 1\n[cubic]\n"),
            &["[nevpt2] frozen_core = 1"],
        ),
        (
            format!("{SA2}{SC}[cubic]\n"),
            &["[casscf] nroots = 2", "quasi_degenerate"],
        ),
        (
            format!("{CASSCF}{SC}[cubic]\nroot = 1\n"),
            &["[cubic] root = 1", "quasi_degenerate"],
        ),
        (
            format!("{SA2}{QD}[cubic]\nroot = 2\n"),
            &["[cubic] root = 2", "past the last"],
        ),
        (
            format!("{SA2}{QD}[gradient]\nroot = 0\n[cubic]\nroot = 1\n"),
            &["[cubic] root = 1", "[gradient] root = 0"],
        ),
        (
            format!("{SA2}{QD}[hessian]\nroot = 1\n[cubic]\n"),
            &["[cubic] root = 0", "[hessian] root = 1"],
        ),
        (
            format!("{SA2}{uniform}[cubic]\n"),
            &["[nevpt2] perturbers = \"uniform\""],
        ),
    ];
    for (tables, names) in cases {
        refused("", &tables, ErrorKind::InvalidConfig, "[cubic]", names);
    }
}

/// Past every refusal a valid table reaches the one `Unsupported` line:
/// one root's SC and PC cubic, a QD state's beside its Hessian's root;
/// a doublet's at `[molecule]`'s spin line.
#[test]
fn a_valid_table_is_unsupported_until_its_steps_are_built() {
    for tables in [
        format!("{CASSCF}{SC}[cubic]\n"),
        format!("{CASSCF}[nevpt2]\nfrozen_core = 0\n[cubic]\nterms = true\n"),
        format!("{SA2}{QD}[hessian]\nroot = 1\n[cubic]\nroot = 1\n"),
    ] {
        let names = [
            "[cubic] beside [nevpt2]",
            "the NEVPT2 cubic's steps past nevpt2_cubic_skeleton",
            "nevpt2_cubic_response and the sum cubic, are not built",
        ];
        refused("", &tables, ErrorKind::Unsupported, "[cubic]", &names);
    }
    let doublet = "charge = 1\nmultiplicity = 2\n";
    let tables = format!("[casscf]\nncas = 4\nnelecas = 5\n{SC}[cubic]\n");
    let names = ["[cubic]: nevpt2 at multiplicity = 2 has no third derivative"];
    refused(
        doublet,
        &tables,
        ErrorKind::Unsupported,
        "multiplicity = 2",
        &names,
    );
}
