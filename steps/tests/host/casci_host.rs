//! `[casci]` with no device (tier 3, `docs/casscf.md`, "Config"): the
//! plan and the config's and the plan's refusals, each an `Error` value
//! from setup or a dry budget.
//!
//! - Water's CAS(4,4) plans the chain to the SCF and `casci`, the run's
//!   method, and budgets dry.
//! - A `nelecas` and multiplicity that do not fit `ncas`, `InvalidConfig`
//!   naming `[casci] nelecas`, at setup, before anything is allocated.
//! - `nroots` outside the space, a `nelecas` past the electrons, an
//!   `ncas` past the orbitals and an `active` not `ncas` long, each
//!   `InvalidConfig` naming its key at the table's line.
//! - `[eri] mode = "conventional"`, `Unsupported` naming the key.
//! - A property table under `[casci]`, which implements none,
//!   `InvalidConfig` naming the property and the method.
//! - `start = "input"` with no `input`, beside `load` and with its file
//!   missing, each `InvalidConfig` naming the key.
//! - At a fixed active space what the step holds, its declared scratch,
//!   is quadratic in the molecule.

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::{Backing, Kind};
use fb_core_gpu::flow::Bus;
use fb_steps::{CasciStep, Config, Run, run};

use crate::common;

/// Water in cc-pVDZ, `molecule` appended to `[molecule]`, `eri` the
/// `[eri]` table's keys and `tables` after them.
fn text(molecule: &str, eri: &str, tables: &str) -> String {
    format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n{molecule}[basis]\nname = \"cc-pvdz\"\n[eri]\n{eri}\
         {tables}"
    )
}

/// `text`'s run on a dry budget.
fn dry(molecule: &str, eri: &str, tables: &str) -> Result<Run> {
    let mut config = Config::parse(&text(molecule, eri, tables), &common::geometry(""))?;
    config.output = None;
    run(config, Backing::Dry)
}

/// The error of `result`, which is refused.
fn refused(what: &str, result: Result<Run>) -> Error {
    let Err(error) = result else {
        panic!("{what} is refused");
    };
    println!("{what}: {error}");
    error
}

const FITTED: &str = "aux_basis = \"cc-pvdz-jkfit\"\n";

/// The example's CAS(4,4) plans `casci` after the SCF and budgets dry.
#[test]
fn waters_casci_plans_and_budgets() {
    let run = dry("", FITTED, "[casci]\nncas = 4\nnelecas = 4\nnroots = 3\n").unwrap();
    for step in ["scf", "eri", "casci"] {
        assert!(run.table.contains(step), "{step}: {}", run.table);
    }
    // A dry budget allocates nothing: the roots are charged, not made.
    assert_eq!(run.plan.output(CasciStep).energies(), [] as [f64; 0]);
}

/// A `nelecas` and multiplicity that do not fit `ncas` are refused at
/// setup, naming the key: an odd count at a singlet, two unpaired
/// electrons over one, and N_alpha past `ncas`.
#[test]
fn a_nelecas_that_does_not_fit_is_refused_naming_the_key() {
    let cases = [
        ("", "ncas = 4\nnelecas = 3\n"),
        ("multiplicity = 3\n", "ncas = 4\nnelecas = 0\n"),
        ("multiplicity = 5\n", "ncas = 3\nnelecas = 4\n"),
    ];
    for (molecule, keys) in cases {
        let error = refused(keys, dry(molecule, FITTED, &format!("[casci]\n{keys}")));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert!(error.message.contains("[casci] nelecas"), "{error}");
        assert!(
            error.message.contains("config:"),
            "at the table's line: {error}"
        );
    }
    let error = refused("no ncas", dry("", FITTED, "[casci]\nnelecas = 4\n"));
    assert!(
        error.message.contains("[casci] ncas: is required"),
        "{error}"
    );
}

/// Roots outside the space, a core that is not whole, an active space past
/// the orbitals and an `active` list not `ncas` long are refused at setup,
/// each `InvalidConfig` naming its key at the table's line: water's ten
/// electrons in cc-pVDZ's 24 orbitals, whose CAS(4,4) has 21 distinct
/// determinant pairs.
#[test]
fn the_roots_and_a_space_past_the_molecule_are_refused_naming_the_key() {
    let cases = [
        ("ncas = 4\nnelecas = 4\nnroots = 0\n", "[casci] nroots = 0"),
        (
            "ncas = 4\nnelecas = 4\nnroots = 22\n",
            "[casci] nroots = 22",
        ),
        ("ncas = 12\nnelecas = 12\n", "[casci] nelecas"),
        ("ncas = 30\nnelecas = 4\n", "[casci] ncas"),
        (
            "ncas = 4\nnelecas = 4\nactive = [3, 4, 5]\n",
            "[casci] active",
        ),
    ];
    for (keys, names) in cases {
        let error = refused(keys, dry("", FITTED, &format!("[casci]\n{keys}")));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert!(error.message.contains(names), "{names}: {error}");
        assert!(
            error.message.contains("config:"),
            "at the table's line: {error}"
        );
    }
}

/// `[eri] mode = "conventional"` is refused, `Unsupported` naming the key
/// (`docs/casscf.md`, "The decisions").
#[test]
fn the_conventional_eri_is_refused_naming_the_key() {
    let casci = "[casci]\nncas = 4\nnelecas = 4\n";
    let error = refused("conventional", dry("", "mode = \"conventional\"\n", casci));
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(
        error.message.contains("[eri] mode = \"conventional\""),
        "{error}"
    );
}

/// The CASCI implements no property, so a property table beside it is
/// refused naming the property and the method.
#[test]
fn a_property_of_the_casci_is_refused() {
    let tables = "[casci]\nncas = 4\nnelecas = 4\n[gradient]\n";
    let error = refused("[gradient]", dry("", FITTED, tables));
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(
        error.message.contains("[gradient]") && error.message.contains("casci"),
        "{error}"
    );
}

/// `start = "input"` is refused with no `input`, beside `load`, and with
/// `casscf_orbitals.npy` missing, each naming the key.
#[test]
fn a_start_from_input_is_refused_without_its_file() {
    let start = "[casci]\nncas = 4\nnelecas = 4\nstart = \"input\"\n";
    let error = refused("no input", dry("", FITTED, start));
    assert!(error.message.contains("no input is set"), "{error}");
    let error = refused(
        "beside load",
        dry("", FITTED, &format!("{start}load = true\n")),
    );
    assert!(error.message.contains("beside load"), "{error}");
    let empty = common::fresh_output("casci_start_empty");
    std::fs::create_dir(&empty).unwrap();
    let mut config = Config::parse(&text("", FITTED, start), &common::geometry("")).unwrap();
    (config.output, config.input) = (None, Some(empty));
    let error = refused("no file", run(config, Backing::Dry));
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(
        error.message.contains("[casci] start = \"input\"")
            && error.message.contains("casscf_orbitals.npy")
            && error.message.contains("missing"),
        "{error}"
    );
}

/// The bytes of the third difference's bar: the step's layout has fewer
/// than 128 tenants, each padded to 64 bytes, its region is aligned to a
/// 4 KiB page, and the padding enters the third difference of four sizes
/// with weights 1, 3, 3 and 1.
const PADDING_BAR: i64 = 8 * (128 * 64 + 4096);

/// What `[casci]` holds at a fixed CAS(4,4), its device and pinned
/// scratch on gpu0 as its dry budget declares them, is quadratic in the
/// molecule: over clusters of one to four waters 10 Å apart, the aux
/// count `n_aux` is a fixed multiple of `n_ao`, so each tenant is a
/// polynomial in the count `k` of degree at most two (`n_ao²`,
/// `n_ao n_mo`, `n_aux n_act n_mo`, the active space's own sizes
/// constant), up to its padding to 64 bytes; the third difference
/// `S(4) − 3 S(3) + 3 S(2) − S(1)` is then the padding's alone, under
/// [`PADDING_BAR`], 96 KiB. A cubic term, one `n_ao³` of doubles (24
/// functions a water), would move it by `6 · 8 · 24³` bytes, about
/// 660 KiB.
#[test]
fn what_it_holds_at_a_fixed_space_is_quadratic_in_the_molecule() {
    let water = std::fs::read_to_string(common::geometry("h2o.xyz")).unwrap();
    let atoms: Vec<&str> = water
        .lines()
        .skip(2)
        .filter(|l| !l.trim().is_empty())
        .collect();
    let dir = common::fresh_output("casci_waters");
    std::fs::create_dir(&dir).unwrap();
    let held = |k: usize| -> [i64; 2] {
        let mut xyz = format!("{}\n{k} waters, Angstrom\n", 3 * k);
        for w in 0..k {
            for atom in &atoms {
                let f: Vec<&str> = atom.split_whitespace().collect();
                let x: f64 = f[1].parse::<f64>().unwrap() + 10.0 * w as f64;
                xyz.push_str(&format!("{} {x} {} {}\n", f[0], f[2], f[3]));
            }
        }
        let path = dir.join(format!("waters{k}.xyz"));
        std::fs::write(&path, xyz).unwrap();
        let text = format!(
            "[molecule]\nxyz = {:?}\n[basis]\nname = \"cc-pvdz\"\n[eri]\n{FITTED}\
             [casci]\nncas = 4\nnelecas = 4\n",
            path.display().to_string()
        );
        let mut config = Config::parse(&text, &dir).unwrap();
        config.output = None;
        let run = run(config, Backing::Dry).unwrap();
        let regions = run.plan.bus().ledger().regions();
        [Kind::Device, Kind::Pinned].map(|kind| {
            let region = regions
                .iter()
                .find(|r| r.step == "casci" && r.gpu == 0 && r.kind == kind)
                .expect("casci declares its scratch");
            i64::try_from(region.bytes).unwrap()
        })
    };
    let sizes: Vec<[i64; 2]> = (1..=4).map(held).collect();
    for (j, kind) in ["device", "pinned"].into_iter().enumerate() {
        let s: Vec<i64> = sizes.iter().map(|b| b[j]).collect();
        let third = s[3] - 3 * s[2] + 3 * s[1] - s[0];
        println!("{kind}: {s:?}, third difference {third} B");
        assert!(s[3] > s[0], "{kind}: the scratch grows with the molecule");
        assert!(
            third.abs() <= PADDING_BAR,
            "{kind}: third difference {third} B over {PADDING_BAR} B"
        );
    }
}
