//! `[eri] mode = "conventional"` with no device (tier 3,
//! `docs/conventional_eri.md`, "What refuses the mode"): the key's
//! refusals at setup, the derivative steps' at planning, and the dry
//! budget of the mode's closed and open shells, which plans `metric` with
//! nothing to hold, with `[eri] fp32_copy` and without. Its files (`docs/step_files.md`, "The conventional
//! slabs' layout"): a load's `g.npy` and `x.npy` checked at setup, each
//! `n_pp (n_pp + 1) / 2` long, missing or of the wrong length a config
//! error naming the file, `x.npy` asked of an open shell alone; and with
//! `[eri] write` or `load` the slabs whole on the host, on one GPU and
//! two.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's small host arrays, outside any step's body"
)]

use crate::common;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{Config, MainBus, run};

/// The config of water, or its cation, in cc-pVDZ with the request
/// `tables` and `[eri]`'s `eri` keys.
fn water(tables: &str, cation: bool, eri: &str) -> Config {
    let spin = if cation {
        "charge = 1\nmultiplicity = 2\n"
    } else {
        ""
    };
    let text = format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n{spin}\
         [basis]\nname = \"cc-pvdz\"\n[eri]\n{eri}\n{tables}"
    );
    let mut config = Config::parse(&text, &common::geometry("")).unwrap();
    config.output = None;
    config
}

/// Setup refuses an aux basis beside the mode and none without it, each
/// `InvalidConfig` naming the key.
#[test]
fn the_key_is_refused_beside_an_aux_basis() {
    let refused = |eri: &str| {
        let config = water("[scf]\n", false, eri);
        MainBus::setup(config, Backing::Dry).err().expect("refused")
    };
    let e = refused("mode = \"conventional\"\naux_basis = \"cc-pvdz-jkfit\"");
    assert_eq!(e.kind, ErrorKind::InvalidConfig, "{}", e.message);
    assert!(e.message.contains("aux_basis"), "{}", e.message);
    let e = refused("ring = 2");
    assert_eq!(e.kind, ErrorKind::InvalidConfig, "{}", e.message);
    assert!(e.message.contains("no aux_basis"), "{}", e.message);
}

/// `[eri] fp32_copy` beside the mode is kept, not refused: a closed and an
/// open shell with it are budgeted dry, and the plan without it is the
/// one it was, the table text for text but the host cap read at the call,
/// while with it `eri`'s rows grow by the copies.
#[test]
fn the_fp32_copy_is_kept_beside_the_mode() {
    for cation in [false, true] {
        let table = |eri: &str| {
            let config = water("[scf]\n", cation, eri);
            let table = run(config, Backing::Dry).expect("budgeted").table;
            // Every line but the host's, whose cap is the free memory read
            // at the call.
            (table.lines())
                .filter(|l| !l.starts_with("host:"))
                .collect::<Vec<_>>()
                .join("\n")
        };
        let plain = table("mode = \"conventional\"");
        let off = table("mode = \"conventional\"\nfp32_copy = false");
        let on = table("mode = \"conventional\"\nfp32_copy = true");
        println!("{on}");
        assert_eq!(plain, off, "the key off is the plan without it");
        assert_ne!(plain, on, "the copies are charged");
    }
}

/// A plan with the gradient or the Hessian beside the mode is refused at
/// planning, in budget mode, `Unsupported` naming the first step that
/// needs the fitted derivatives, whose `mem_budget` refuses the mode
/// (`docs/rules/steps.md`, "The step contract", the conventional refusal's row).
#[test]
fn the_gradient_and_the_hessian_are_refused_at_planning() {
    for tables in ["[scf]\n[gradient]\n", "[scf]\n[hessian]\n"] {
        let config = water(tables, false, "mode = \"conventional\"");
        let e = run(config, Backing::Dry).err().expect("refused");
        println!("{tables}: {}", e.message);
        assert_eq!(e.kind, ErrorKind::Unsupported);
        assert!(
            e.message.starts_with("the df_gradient step"),
            "{}",
            e.message
        );
        assert!(e.message.contains("conventional"), "{}", e.message);
    }
}

/// The mode's closed and open shells are budgeted dry: `eri`'s rows in
/// the table, and `metric` planned, with nothing to hold, so no row.
#[test]
fn the_closed_and_open_shells_are_budgeted() {
    for cation in [false, true] {
        let config = water("[scf]\n", cation, "mode = \"conventional\"");
        let run = run(config, Backing::Dry).expect("budgeted");
        assert!(run.table.contains("eri"), "{}", run.table);
        let steps: Vec<&str> = run.plan.edges().into_iter().map(|(n, _)| n).collect();
        assert!(steps.contains(&"metric"), "{steps:?}");
    }
}

/// A slab's file length for water in cc-pVDZ: `n_pp (n_pp + 1) / 2`,
/// `n_pp = 24 · 25 / 2`.
const LEN: usize = 300 * 301 / 2;

/// A load's files are checked at setup under a dry budget, each
/// `InvalidConfig` naming `[eri]` and the file: the closed shell asks for
/// `g.npy` alone, refused missing and one element longer and accepted at
/// its length; the open shell asks for `x.npy` beside it, refused from a
/// directory without it and accepted with it.
#[test]
fn a_loads_g_npy_and_x_npy_are_the_basis_shape() {
    let input = common::fresh_output("conventional_host_load_shape");
    std::fs::create_dir(&input).unwrap();
    let load = |cation: bool| {
        let mut config = water("[scf]\n", cation, "mode = \"conventional\"\nload = true");
        config.input = Some(input.clone());
        run(config, Backing::Dry).map(|_| ())
    };
    let refused = |cation: bool, file: &str, why: &str| {
        let e = load(cation).expect_err(why);
        println!("{why}: {}", e.message);
        assert_eq!(e.kind, ErrorKind::InvalidConfig, "{why}: {}", e.message);
        assert!(
            e.message.starts_with("[eri] load = true") && e.message.contains(file),
            "{why}: {}",
            e.message
        );
    };
    let write = |file: &str, len: usize| {
        fb_io::npy::write_npy_c(&input.join(file), &[len], &vec![0.0; len]).unwrap();
    };
    refused(false, "g.npy", "g.npy missing");
    write("g.npy", LEN + 1);
    refused(false, "g.npy", "g.npy one element longer");
    write("g.npy", LEN);
    load(false).unwrap_or_else(|e| panic!("the closed shell's g.npy: {}", e.message));
    refused(true, "x.npy", "an open shell with no x.npy");
    write("x.npy", LEN);
    load(true).unwrap_or_else(|e| panic!("the open shell's two files: {}", e.message));
    std::fs::remove_dir_all(&input).unwrap();
}

/// With `[eri] write` or `load` the slabs are whole on the host, by dry
/// budgets of the open shell's two slabs at the default limit, which
/// keeps every row resident: on one GPU and on two logical GPUs alike the
/// heap is larger than the plan with neither key's by exactly both slabs'
/// packed rows, which that plan never charges, its table naming each
/// slab's rows held on a device, and no plan gives anything back.
#[test]
fn with_the_slabs_on_disk_they_are_whole_on_the_host() {
    let input = common::fresh_output("conventional_host_whole");
    std::fs::create_dir(&input).unwrap();
    for file in ["g.npy", "x.npy"] {
        fb_io::npy::write_npy_c(&input.join(file), &[LEN], &vec![0.0; LEN]).unwrap();
    }
    let both = 2 * 8 * LEN as u64;
    for devices in [vec![0], vec![0, 0]] {
        let heap = |keys: &str| {
            let mut config = water("[scf]\n", true, &format!("mode = \"conventional\"\n{keys}"));
            config.resources.devices = devices.clone();
            if keys.contains("load") {
                config.input = Some(input.clone());
            }
            let run = run(config, Backing::Dry).expect("budgeted");
            let ledger = run.plan.bus().ledger();
            (
                ledger.heap_total(),
                ledger.given_back("eri"),
                ledger.table(),
            )
        };
        let (plain, plain_given, table) = heap("");
        assert_eq!(plain_given, 0, "neither key: nothing given back");
        // Each slab's resident rows are the GPUs' runs end to end, every row.
        let held = format!(
            "heap of eri: 0 bytes, 0 B, held of a slab of {}, its first {LEN} rows on a device",
            8 * LEN
        );
        assert_eq!(table.matches(&held).count(), 2, "{table}");
        for keys in ["write = true", "load = true"] {
            let (whole, given, _) = heap(keys);
            println!(
                "{} GPU(s), {keys}: heap {whole} B, given back {given} B; with neither key \
                 {plain} B, {plain_given} B",
                devices.len()
            );
            assert_eq!(given, 0, "{keys}: nothing given back");
            assert_eq!(whole, plain + both, "{keys}: both slabs on the heap");
        }
    }
    std::fs::remove_dir_all(&input).unwrap();
}
