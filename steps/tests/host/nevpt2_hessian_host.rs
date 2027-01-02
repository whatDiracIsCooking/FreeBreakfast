//! `[hessian]` beside `[nevpt2]` with no device (tier 3,
//! `docs/nevpt2_hessian.md`, "Config"): the config's refusals, each an
//! `Error` value from setup at `[hessian]`'s line, naming its keys.
//!
//! - Refused, `InvalidConfig`: a `[casci]` reference; `frozen_core` other
//!   than `false` or 0; `[hessian] pc_floor` negative, not finite or
//!   under `contraction = "sc"`; a state
//!   average's root without `quasi_degenerate`; `[hessian] root` other
//!   than 0 without it; with it a `root` past the QD states or other than
//!   a `[gradient] root` beside it; `coordinates` or `pc_floor` beside
//!   `[casscf]` alone or `[scf]`.
//! - The coordinates' validation: a key of no rows or past `3 n_atom`
//!   of them, a row of a length other than `3 n_atom`, holding a non-finite entry or not orthonormal to 1e-10 is
//!   refused `InvalidConfig` naming what failed; the Cartesians, a rotation
//!   of them and `nh3_cs_sto3g`'s symmetry-adapted set are accepted, and
//!   plan the chain.
//! - Past every refusal, a PC-QD state's Hessian without `pc_floor`, at
//!   0 and at 1e-10, or an SC-QD state's at equal
//!   weights, under `terms` and in
//!   coordinates too, and at 0.4/0.2/0.4, plans the sum,
//!   `Hessian<Casscf>`'s `hessian` behind `nevpt2_response`, with
//!   `nevpt2_eigenvector_response` and `nevpt2_hessian_response`. A
//!   one-root SC Hessian, in Cartesians or in coordinates, plans the
//!   chain's sum. Neither plans a `nevpt2` energy step (their runs are `nevpt2_hessian_device`'s), and the generic miss
//!   names `nevpt2` among the Hessian's implementers.
//! - An open shell beside `[nevpt2]` taken: a doublet's one-root SC and
//!   PC Hessians and its SA-3's QD states plan the sum; beside `[casscf]`
//!   alone it is refused `Unsupported`.
//! - The product's charge: its batch of directions the widest whose
//!   scratch `[eri] mem_per_gpu` holds (unset, `DEFAULT_MEM_PER_GPU`),
//!   from one direction and its partner to every coordinate's, each
//!   dropped direction one set fewer on gpu0; under the least
//!   `Unsupported`.

use std::path::Path;

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::{Backing, Kind};
use fb_core_gpu::flow::Bus;
use fb_steps::{Config, Nevpt2HessianResponseStep, Run, run};

use crate::common;

/// One root's CAS(4,4) of water.
const CASSCF: &str = "[casscf]\nncas = 4\nnelecas = 4\n";
/// Its two roots' state average.
const SA2: &str = "[casscf]\nncas = 4\nnelecas = 4\nnroots = 2\n";
/// SC-NEVPT2 of one root.
const SC: &str = "[nevpt2]\ncontraction = \"sc\"\n";
/// SC-QD-NEVPT2.
const QD: &str = "[nevpt2]\ncontraction = \"sc\"\nquasi_degenerate = true\n";

/// The config of `xyz` in `basis` with `tables` after `[eri]`, and its
/// `[hessian]` line, 1-based.
fn text_of(xyz: &str, basis: &str, tables: &str) -> (String, usize) {
    let text = format!(
        "[molecule]\nxyz = \"{xyz}\"\n[basis]\nname = \"{basis}\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n{tables}"
    );
    let line = text
        .lines()
        .position(|l| l == "[hessian]")
        .expect("[hessian]")
        + 1;
    (text, line)
}

/// [`text_of`]'s run at setup in `dir`, dry.
fn dry_in(dir: &Path, (text, _): &(String, usize)) -> Result<Run> {
    let mut config = Config::parse(text, dir)?;
    config.output = None;
    run(config, Backing::Dry)
}

/// The error of water's run in cc-pVDZ with `tables`, which is refused at
/// `[hessian]`'s line as `kind`, naming each of `names`.
fn refused(tables: &str, kind: ErrorKind, names: &[&str]) -> Error {
    let config = text_of("h2o.xyz", "cc-pvdz", tables);
    let Err(error) = dry_in(&common::geometry(""), &config) else {
        panic!("{tables} is refused");
    };
    println!("{error}");
    assert_eq!(error.kind, kind, "{error}");
    let at = format!("config:{}: ", config.1);
    assert!(error.message.starts_with(&at), "{at}: {error}");
    for name in names {
        assert!(error.message.contains(name), "{name}: {error}");
    }
    error
}

/// `coordinates = q` as a TOML line.
fn key(q: &[Vec<f64>]) -> String {
    let rows: Vec<String> = q
        .iter()
        .map(|row| {
            let r = row.iter().map(|v| match v.is_nan() {
                true => "nan".to_owned(),
                false => format!("{v:?}"),
            });
            let r: Vec<String> = r.collect();
            format!("[{}]", r.join(", "))
        })
        .collect();
    format!("coordinates = [{}]\n", rows.join(", "))
}

/// The identity of side `n`.
fn identity(n: usize) -> Vec<Vec<f64>> {
    (0..n)
        .map(|i| (0..n).map(|j| f64::from(u8::from(i == j))).collect())
        .collect()
}

/// Each refusal of `[hessian]` beside `[nevpt2]` but the coordinates',
/// `InvalidConfig` at `[hessian]`'s line naming its keys.
#[test]
fn each_refusal_names_its_key_at_the_hessians_line() {
    let casci = "[casci]\nncas = 4\nnelecas = 4\n";
    let cases: [(String, &[&str]); 13] = [
        (format!("{casci}{SC}[hessian]\n"), &["[casci]", "[casscf]"]),
        (
            format!("{CASSCF}{SC}frozen_core = true\n[hessian]\n"),
            &["[nevpt2] frozen_core", "all-electron"],
        ),
        (
            format!("{CASSCF}{SC}frozen_core = 1\n[hessian]\n"),
            &["[nevpt2] frozen_core"],
        ),
        (
            format!("{CASSCF}[nevpt2]\n[hessian]\npc_floor = -1e-10\n"),
            &["[hessian] pc_floor = -0.0000000001", "0 or more"],
        ),
        (
            format!("{CASSCF}[nevpt2]\n[hessian]\npc_floor = nan\n"),
            &["[hessian] pc_floor = NaN", "finite"],
        ),
        (
            format!("{CASSCF}{SC}[hessian]\npc_floor = 1e-10\n"),
            &[
                "[hessian] pc_floor = 0.0000000001",
                "contraction = \"pc\" alone",
            ],
        ),
        (
            format!("{SA2}{SC}[hessian]\n"),
            &["[casscf] nroots = 2", "quasi_degenerate"],
        ),
        (
            format!("{SA2}{SC}[hessian]\nroot = 1\n"),
            &["[casscf] nroots = 2", "quasi_degenerate"],
        ),
        (
            format!("{CASSCF}{SC}[hessian]\nroot = 1\n"),
            &["[hessian] root = 1", "past the last"],
        ),
        (
            format!("{SA2}{QD}[hessian]\nroot = 2\n"),
            &["[hessian] root = 2", "past the last"],
        ),
        (
            format!("{SA2}{QD}[gradient]\nroot = 0\n[hessian]\nroot = 1\n"),
            &["[hessian] root = 1", "[gradient] root = 0"],
        ),
        (
            format!("{CASSCF}[hessian]\n{}", key(&identity(9))),
            &["[hessian] coordinates", "[nevpt2]"],
        ),
        (
            format!("{CASSCF}[hessian]\npc_floor = 0.0\n"),
            &["[hessian] pc_floor", "[nevpt2]"],
        ),
    ];
    for (tables, names) in cases {
        refused(&tables, ErrorKind::InvalidConfig, names);
    }
    let error = refused(
        &format!("[scf]\n[hessian]\n{}", key(&identity(9))),
        ErrorKind::InvalidConfig,
        &["[hessian] coordinates", "[nevpt2]"],
    );
    assert!(!error.message.contains("has no Hessian"), "{error}");
}

/// A key with a row short, no rows, more rows than water's 9, holding a
/// NaN, and a rotation that is not orthonormal by 1e-6 are each refused
/// naming what failed; the Cartesians, an exact rotation of them and a
/// subset of three of their rows plan the chain.
#[test]
fn the_coordinates_are_refused_unless_orthonormal_rows_of_three_n_atom() {
    let mut short = identity(9);
    short[4].pop();
    let mut tall = identity(9);
    tall.push(identity(9)[0].clone());
    let mut nan = identity(9);
    nan[2][7] = f64::NAN;
    let mut skew = identity(9);
    skew[1][0] = 1e-6;
    for (q, names) in [
        (short, &["row 4 is of 8", "3 n_atom = 9"][..]),
        (Vec::new(), &["has 0 rows", "from 1 to 3 n_atom = 9"]),
        (tall, &["has 10 rows", "from 1 to 3 n_atom = 9"]),
        (nan, &["[2][7] = NaN", "not finite"]),
        (skew, &["not orthonormal", "element is 1.000e-6"]),
    ] {
        let tables = format!("{CASSCF}{SC}[hessian]\n{}", key(&q));
        refused(&tables, ErrorKind::InvalidConfig, names);
    }
    // A rotation by a quarter turn about z of each atom: exact in binary.
    let mut turn: Vec<Vec<f64>> = (0..9).map(|_| [0.0; 9].to_vec()).collect();
    for a in 0..3 {
        let x = 3 * a;
        (turn[x][x + 1], turn[x + 1][x], turn[x + 2][x + 2]) = (1.0, -1.0, 1.0);
    }
    let subset = turn[3..6].to_vec();
    for q in [identity(9), turn, subset] {
        let tables = format!("{CASSCF}{SC}[hessian]\n{}", key(&q));
        let config = text_of("h2o.xyz", "cc-pvdz", &tables);
        let ran = dry_in(&common::geometry(""), &config).expect("the chain plans");
        assert!(ran.plan.edges().iter().any(|(name, _)| *name == "hessian"));
    }
}

/// `nh3_cs_sto3g`'s symmetry-adapted coordinates, its A′ and A″ rows over
/// the C_s ammonia, are accepted: the chain plans in them.
#[test]
fn nh3_cs_sto3gs_symmetry_adapted_coordinates_are_accepted() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data/nevpt2_hessian/nh3_cs_sto3g.json");
    let case: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let rows = |v: &serde_json::Value| -> Vec<f64> {
        (v.as_array().unwrap().iter())
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    let q: Vec<Vec<f64>> = (case["coordinates"]["vectors"].as_array().unwrap().iter())
        .map(rows)
        .collect();
    assert_eq!(q.len(), 12, "ammonia's 3 n_atom");
    let atoms = case["atoms"].as_array().unwrap();
    let mut xyz = format!("{}\nnh3_cs_sto3g, Angstrom\n", atoms.len());
    for atom in atoms {
        let r: Vec<String> = (rows(&atom["coord"]).into_iter())
            .map(|x| format!("{:.17e}", x * common::ANGSTROM_PER_BOHR))
            .collect();
        xyz += &format!("{} {}\n", atom["symbol"].as_str().unwrap(), r.join(" "));
    }
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("nevpt2_hessian_host");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("nh3_cs_sto3g.xyz"), xyz).unwrap();
    let tables = format!(
        "[casscf]\nncas = 2\nnelecas = 2\n{SC}[hessian]\n{}",
        key(&q)
    );
    let config = text_of("nh3_cs_sto3g.xyz", "sto-3g", &tables);
    let ran = dry_in(&dir, &config).expect("the chain plans in the coordinates");
    assert!(ran.plan.edges().iter().any(|(name, _)| *name == "hessian"));
}

/// Past every refusal a PC-QD state's Hessian without `pc_floor`, at 0
/// or at 1e-10, plans its sum; at equal weights and at 0.4/0.2/0.4 a QD
/// state's Hessian plans
/// the sum, `Hessian<Casscf>`'s `hessian` behind `nevpt2_response`, with
/// `nevpt2_eigenvector_response`, `nevpt2_hessian_response` and
/// `nevpt2_hessian_skeleton`, under `[hessian] terms`, in coordinates and
/// beside a `[gradient]` too; a one-root SC or PC Hessian plans the
/// chain's sum, beside a `[gradient]` too; neither plans a `nevpt2` energy
/// step; and the generic miss's implementers name `nevpt2`.
#[test]
fn the_chain_plans_its_sum_at_fixed_weights() {
    let sa3 = "[casscf]\nncas = 4\nnelecas = 4\nnroots = 3\nweights = [0.4, 0.2, 0.4]\n";
    let pc = "[nevpt2]\nquasi_degenerate = true\n";
    for tables in [
        format!("{SA2}{pc}[hessian]\nroot = 1\n"),
        format!("{SA2}{pc}[hessian]\nroot = 1\npc_floor = 0\n"),
        format!("{SA2}{pc}[hessian]\nroot = 1\npc_floor = 1e-10\n"),
        format!("{SA2}{QD}[hessian]\nroot = 1\n"),
        format!("{SA2}{QD}[hessian]\nroot = 1\nterms = true\n"),
        format!("{SA2}{QD}[hessian]\nroot = 1\n{}", key(&identity(9))),
        format!("{SA2}{QD}[gradient]\nroot = 1\n[hessian]\nroot = 1\nterms = true\n"),
        format!("{sa3}{QD}[hessian]\nroot = 1\n"),
    ] {
        let config = text_of("h2o.xyz", "cc-pvdz", &tables);
        let ran = dry_in(&common::geometry(""), &config).expect("a QD state plans its sum");
        let steps: Vec<&str> = ran.plan.edges().into_iter().map(|(name, _)| name).collect();
        for present in [
            "nevpt2_eigenvector_response",
            "nevpt2_hessian_response",
            "nevpt2_hessian_skeleton",
            "hessian",
        ] {
            assert!(steps.contains(&present), "{present}: {steps:?}");
        }
        assert!(!steps.contains(&"nevpt2"), "{steps:?}");
    }
    for tables in [
        format!("{CASSCF}{SC}[hessian]\n"),
        format!("{CASSCF}{SC}[gradient]\n[hessian]\nterms = true\n"),
        format!("{CASSCF}[nevpt2]\n[hessian]\n"),
        format!("{CASSCF}[nevpt2]\n[gradient]\n[hessian]\npc_floor = 0.0\n"),
    ] {
        let config = text_of("h2o.xyz", "cc-pvdz", &tables);
        let ran = dry_in(&common::geometry(""), &config).expect("the chain plans");
        let steps: Vec<&str> = ran.plan.edges().into_iter().map(|(name, _)| name).collect();
        for present in [
            "nevpt2_hessian_response",
            "nevpt2_hessian_skeleton",
            "hessian",
        ] {
            assert!(steps.contains(&present), "{present}: {steps:?}");
        }
        assert!(!steps.contains(&"nevpt2"), "{steps:?}");
    }
    let config = text_of(
        "h2o.xyz",
        "cc-pvdz",
        "[casci]\nncas = 4\nnelecas = 4\n[hessian]\n",
    );
    let Err(error) = dry_in(&common::geometry(""), &config) else {
        panic!("[casci] has no Hessian");
    };
    assert!(
        error.message.contains(
            "[hessian]: casci has no Hessian (implemented by: scf, mp2, ccsd, casscf, nevpt2)"
        ),
        "{error}"
    );
}

/// An open shell beside `[nevpt2]` is taken (`docs/nevpt2_hessian.md`,
/// "Open shells"): the water cation's doublet, CAS(5,4) at
/// N_α = 3, N_β = 2, plans the chain's sum at one root, SC and PC, and a
/// QD state's of its SA-3; beside `[casscf]` alone the same doublet is
/// still refused `Unsupported` at `[molecule]`'s spin line.
#[test]
fn a_doublet_beside_nevpt2_plans_its_sum_and_beside_casscf_is_refused() {
    let text = |tables: &str| {
        format!(
            "[molecule]\nxyz = \"h2o.xyz\"\ncharge = 1\nmultiplicity = 2\n\
             [basis]\nname = \"sto-3g\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n{tables}"
        )
    };
    let one = "[casscf]\nncas = 4\nnelecas = 5\n";
    let sa3 = "[casscf]\nncas = 4\nnelecas = 5\nnroots = 3\n";
    for tables in [
        format!("{one}{SC}[hessian]\n"),
        format!("{one}[nevpt2]\n[hessian]\n"),
        format!("{sa3}{QD}[hessian]\nroot = 1\n"),
        format!("{sa3}[nevpt2]\nquasi_degenerate = true\n[hessian]\nroot = 2\n"),
    ] {
        let ran = dry_in(&common::geometry(""), &(text(&tables), 0))
            .unwrap_or_else(|e| panic!("{tables}: the doublet plans: {e}"));
        let steps: Vec<&str> = ran.plan.edges().into_iter().map(|(name, _)| name).collect();
        assert!(steps.contains(&"hessian"), "{steps:?}");
    }
    let Err(error) = dry_in(
        &common::geometry(""),
        &(text(&format!("{one}[hessian]\n")), 0),
    ) else {
        panic!("a doublet's CASSCF Hessian is refused");
    };
    println!("{error}");
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(
        (error.message).starts_with("config:4: [hessian]: casscf at multiplicity = 2 has no"),
        "{error}"
    );
}

/// The product's charge (`docs/nevpt2_hessian.md`, "What it holds"):
/// water's Hessian of a CAS(4,4) under `nevpt2`'s table over its 9
/// coordinates, dry. Each limit's directions a batch and `nevpt2_hessian_response`'s gpu0
/// device and pinned regions.
fn product_charge(nevpt2: &str, limit: Option<u64>) -> Result<(usize, u64, u64)> {
    let key = limit.map(|l| format!("mem_per_gpu = {l}\n"));
    let tables = format!("{}{CASSCF}{nevpt2}[hessian]\n", key.unwrap_or_default());
    let config = text_of("h2o.xyz", "cc-pvdz", &tables);
    let ran = dry_in(&common::geometry(""), &config)?;
    let directions = ran.plan.output(Nevpt2HessianResponseStep).directions();
    let regions = ran.plan.bus().ledger().regions();
    let region = |kind: Kind| -> u64 {
        (regions.iter())
            .filter(|r| r.step == "nevpt2_hessian_response" && r.gpu == 0 && r.kind == kind)
            .map(|r| r.bytes)
            .sum()
    };
    Ok((directions, region(Kind::Device), region(Kind::Pinned)))
}

/// The product's batch of directions is the widest whose scratch the
/// limit holds, from one direction and its SC partner, two sets, to every
/// coordinate's at the default; each direction it drops is one set fewer
/// charged on gpu0, nothing else moving; and under the least, `[eri]
/// mem_per_gpu` refuses the step `Unsupported`, naming the key, its value
/// and the least's bytes. Water's 9 coordinates in cc-pVDZ, dry: a set is
/// about 320 kB, the least about 4.6 MB.
#[test]
fn the_products_batch_is_the_widest_the_limit_holds_and_none_is_refused() {
    let (every, top, pinned) = product_charge(SC, None).expect("the default budgets");
    assert_eq!(every, 9, "every coordinate's in one chunk at the default");
    let charges: Vec<(usize, u64, u64)> = [4_700_000, 5_242_880, 6_000_000]
        .into_iter()
        .map(|limit| product_charge(SC, Some(limit)).expect("the limit holds a chunk"))
        .collect();
    let directions: Vec<usize> = charges.iter().map(|c| c.0).collect();
    println!("directions {directions:?} beside {every}");
    assert_eq!(directions[0], 2, "one direction and its partner");
    assert!(
        directions.is_sorted_by(|a, b| a < b) && directions[2] < every,
        "{directions:?}"
    );
    let set = (charges[1].1 - charges[0].1) / (directions[1] - directions[0]) as u64;
    assert!(set > 0, "a direction's set is charged");
    for &(d, device, held) in charges.iter().chain([&(every, top, pinned)]) {
        assert_eq!(
            device,
            charges[0].1 + set * (d - 2) as u64,
            "{d} directions"
        );
        assert_eq!(
            held, pinned,
            "the pinned staging does not move with the width"
        );
    }
    let Err(error) = product_charge(SC, Some(4_194_304)) else {
        panic!("4 MiB holds no chunk");
    };
    println!("{error}");
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    for name in [
        "nevpt2_hessian_response",
        "one direction and its partner",
        "[eri] mem_per_gpu = 4194304",
    ] {
        assert!(error.message.contains(name), "{name}: {error}");
    }
}

/// One root's PC batch is the widest whose Ḃ, products and scratch the
/// limit holds, from one direction to every coordinate's at the default,
/// each direction it drops leaving gpu0's device region smaller; a set
/// `[eri] mem_per_gpu` under one direction's bytes refuses the step
/// `Unsupported`, naming the key, its value and those bytes, and one at
/// them holds one direction. Water's 9 coordinates in cc-pVDZ, dry.
#[test]
fn the_pc_products_batch_is_the_widest_the_limit_holds_and_a_key_under_one_is_refused() {
    let pc = "[nevpt2]\n";
    let (every, top, _) = product_charge(pc, None).expect("the default budgets");
    assert_eq!(every, 9, "every coordinate's in one batch at the default");
    let Err(error) = product_charge(pc, Some(1 << 22)) else {
        panic!("4 MiB holds no direction");
    };
    println!("{error}");
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    for name in [
        "nevpt2_hessian_response",
        "one direction",
        "[eri] mem_per_gpu = 4194304",
    ] {
        assert!(error.message.contains(name), "{name}: {error}");
    }
    let least = (error.message.split(" is ").nth(1))
        .and_then(|t| t.split(' ').next())
        .and_then(|bytes| bytes.parse::<u64>().ok())
        .expect("the least's device bytes");
    let charges: Vec<(usize, u64, u64)> = [least, 2 * least, 3 * least]
        .into_iter()
        .map(|limit| product_charge(pc, Some(limit)).expect("the limit holds a direction"))
        .collect();
    println!("least {least} B: {charges:?} beside ({every}, {top})");
    assert_eq!(charges[0].0, 1, "one direction at its own bytes");
    assert!(
        charges.is_sorted_by(|a, b| a.0 < b.0 && a.1 < b.1),
        "{charges:?}"
    );
    assert!(charges[2].0 <= every && charges[2].1 <= top, "{charges:?}");
    assert!(product_charge(pc, Some(least - 1)).is_err(), "under it");
}
