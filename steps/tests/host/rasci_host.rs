//! `[rasci]` with no device (tier 3, `docs/rasscf.md`, "Config"): the
//! plan, the config's and the plan's refusals, each an `Error` value from
//! setup or a dry budget, and what the step declares.
//!
//! - The example's water `ras = [2, 2, 2]` plans the chain to the SCF and
//!   `rasci`, the run's method, and budgets dry.
//! - Each of `fb_mcscf::ras`'s refusals, `InvalidConfig` naming its key at
//!   the table's line; `ras` missing, and `ncas`, a key `[rasci]` has not.
//! - `nroots` past the space's determinants, `InvalidConfig` naming it.
//! - `[eri] mode = "conventional"`, `Unsupported` naming the key.
//! - `[rasci]` beside `[casci]`, `[casscf]`, `[gradient]`, `[nac]`,
//!   `[hessian]` or `[nevpt2]`, `InvalidConfig` naming both tables.
//! - `start = "input"` with no `input`, naming the key.
//! - At the example's fixed space what the step declares, its scratch on
//!   gpu0, is quadratic in the molecule; its bytes are the example's dry
//!   golden's (`tests/data/dry/rasci.budget.txt`).

use crate::common;

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::{Backing, Kind};
use fb_core_gpu::flow::Bus;
use fb_steps::{Config, RasciStep, Run, run};

/// Water in 6-31G over cc-pVDZ-JKFIT, `eri` the `[eri]` table's keys and
/// `tables` after them.
fn text(eri: &str, tables: &str) -> String {
    format!("[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"6-31g\"\n[eri]\n{eri}{tables}")
}

/// `text`'s run on a dry budget.
fn dry(eri: &str, tables: &str) -> Result<Run> {
    let mut config = Config::parse(&text(eri, tables), &common::geometry(""))?;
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

/// The example's space: six electrons in RAS1, RAS2 and RAS3 of two
/// orbitals each, at most two holes and two electrons.
const RASCI: &str = "[rasci]\nras = [2, 2, 2]\nnelecas = 6\nmax_holes = 2\nmax_electrons = 2\n";

/// The example's RASCI plans `rasci` after the SCF and budgets dry.
#[test]
fn waters_rasci_plans_and_budgets() {
    let run = dry(FITTED, &format!("{RASCI}nroots = 2\n")).unwrap();
    for step in ["scf", "eri", "rasci"] {
        assert!(run.table.contains(step), "{step}: {}", run.table);
    }
    assert!(!run.table.contains("casci"), "{}", run.table);
    // A dry budget allocates nothing: the roots are charged, not made.
    assert!(run.plan.output(RasciStep).energies().is_empty());
}

/// Each of the spec's refusals (`docs/rasscf.md`, "The refusals") at
/// setup, `InvalidConfig` naming its key at the table's line: a zero
/// limit, a limit at the most its subspace holds (two holes a spin in
/// RAS1, two electrons a spin in RAS3), a CAS, a limit given for an empty
/// subspace or missing for a full one, and a space with no determinant
/// (three electrons a spin in `[1, 1, 2]` put one a spin in RAS3); and
/// `ras` missing, and `ncas`, which is not a key.
#[test]
fn each_refusal_of_the_spec_names_its_key() {
    let cases = [
        (
            "ras = [2, 2, 2]\nmax_holes = 0\nmax_electrons = 2\n",
            "max_holes = 0",
        ),
        (
            "ras = [2, 2, 2]\nmax_holes = 2\nmax_electrons = 0\n",
            "max_electrons = 0",
        ),
        (
            "ras = [2, 2, 2]\nmax_holes = 4\nmax_electrons = 2\n",
            "max_holes = 4",
        ),
        (
            "ras = [2, 2, 2]\nmax_holes = 2\nmax_electrons = 4\n",
            "max_electrons = 4",
        ),
        ("ras = [0, 6, 0]\n", "ras = [0, 6, 0]"),
        (
            "ras = [0, 4, 2]\nmax_holes = 1\nmax_electrons = 2\n",
            "max_holes = 1",
        ),
        (
            "ras = [2, 2, 2]\nmax_holes = 2\n",
            "max_electrons is required",
        ),
        (
            "ras = [1, 1, 2]\nmax_holes = 1\nmax_electrons = 1\n",
            "no determinant",
        ),
        ("max_holes = 2\nmax_electrons = 2\n", "ras: is required"),
    ];
    for (keys, names) in cases {
        let tables = format!("[rasci]\nnelecas = 6\n{keys}");
        let error = refused(keys, dry(FITTED, &tables));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert!(
            error.message.contains("[rasci]") && error.message.contains(names),
            "{names}: {error}"
        );
        assert!(
            error.message.contains("config:"),
            "at the table's line: {error}"
        );
    }
    let error = refused("ncas", dry(FITTED, &format!("{RASCI}ncas = 6\n")));
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(error.message.contains("ncas"), "{error}");
}

/// Roots past the space's determinants are refused naming `nroots`: the
/// example's space holds 236.
#[test]
fn roots_past_the_space_are_refused() {
    assert!(dry(FITTED, &format!("{RASCI}nroots = 236\n")).is_ok());
    let error = refused("237 roots", dry(FITTED, &format!("{RASCI}nroots = 237\n")));
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(
        error.message.contains("[rasci] nroots = 237") && error.message.contains("236"),
        "{error}"
    );
}

/// `[eri] mode = "conventional"` is refused, `Unsupported` naming the key.
#[test]
fn the_conventional_eri_is_refused_naming_the_key() {
    let error = refused("conventional", dry("mode = \"conventional\"\n", RASCI));
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(
        error.message.contains("[eri] mode = \"conventional\""),
        "{error}"
    );
}

/// `[rasci]` beside another CI, or a table that reads a CASCI's or a
/// CASSCF's result, is refused at setup, naming both tables.
#[test]
fn a_table_beside_it_is_refused_naming_both() {
    let space = "ncas = 4\nnelecas = 4\n";
    for (other, keys) in [
        ("casci", space),
        ("casscf", space),
        ("gradient", ""),
        ("nac", ""),
        ("hessian", ""),
        ("nevpt2", ""),
    ] {
        let tables = format!("{RASCI}[{other}]\n{keys}");
        let error = refused(other, dry(FITTED, &tables));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert!(
            error.message.contains("[rasci]") && error.message.contains(&format!("[{other}]")),
            "{other}: {error}"
        );
    }
}

/// `start = "input"` with no `input` is refused naming the key.
#[test]
fn a_start_from_input_is_refused_without_its_input() {
    let error = refused(
        "no input",
        dry(FITTED, &format!("{RASCI}start = \"input\"\n")),
    );
    assert!(
        error.message.contains("[rasci] start = \"input\"")
            && error.message.contains("no input is set"),
        "{error}"
    );
}

/// The bytes of the third difference's bar: the step's layout has fewer
/// than 128 tenants, each padded to 64 bytes, its region is aligned to a
/// 4 KiB page, and the padding enters the third difference of four sizes
/// with weights 1, 3, 3 and 1 (`casci_host.rs`' bar).
const PADDING_BAR: i64 = 8 * (128 * 64 + 4096);

/// What `[rasci]` declares at the example's fixed space, its device and
/// pinned scratch on gpu0 in its dry budget, is quadratic in the
/// molecule, as `[casci]`'s is: over clusters of one to four waters 10 Å
/// apart in 6-31G, each tenant is a polynomial of degree at most two in
/// the count `k` (`n_ao²`, `n_ao n_mo`, `n_aux n_act n_mo`), and the
/// space's own (the extended space's strings and the α copy's tables, the
/// space's vectors, G and D over the extended rows) constant, so the
/// third difference is the padding's alone, under [`PADDING_BAR`]. A
/// cubic term, one `n_ao³` of doubles (13 functions a water), would move
/// it by `6 · 8 · 13³` bytes, about 105 KiB.
#[test]
fn what_the_example_declares_is_quadratic_in_the_molecule() {
    let water = std::fs::read_to_string(common::geometry("h2o.xyz")).unwrap();
    let atoms: Vec<&str> = (water.lines().skip(2))
        .filter(|l| !l.trim().is_empty())
        .collect();
    let dir = common::fresh_output("rasci_waters");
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
            "[molecule]\nxyz = {:?}\n[basis]\nname = \"6-31g\"\n[eri]\n{FITTED}{RASCI}nroots = 2\n",
            path.display().to_string()
        );
        let mut config = Config::parse(&text, &dir).unwrap();
        config.output = None;
        let run = run(config, Backing::Dry).unwrap();
        let regions = run.plan.bus().ledger().regions();
        [Kind::Device, Kind::Pinned].map(|kind| {
            let region = (regions.iter())
                .find(|r| r.step == "rasci" && r.gpu == 0 && r.kind == kind)
                .expect("rasci declares its scratch");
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
