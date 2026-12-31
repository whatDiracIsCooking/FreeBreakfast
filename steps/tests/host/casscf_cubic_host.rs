//! `[cubic]` beside `[casscf]` with no device (tier 3,
//! `docs/casscf_cubic.md`, "Steps", "Config"): the plan and each refusal,
//! an `Error` value from setup or a dry budget.
//!
//! - Water's CAS(4,4) with `[cubic]` plans the Hessian's steps, then
//!   `df_cubic`, `casscf_cubic_response` and `cubic`, `Cubic<Casscf>`
//!   reading the three, and no `casscf_response`; `[casscf]
//!   response_tolerance` unset is the cubic's ceiling, 1e-10, and a set one
//!   is kept. At two roots of weights that differ, equal or with an
//!   equal-weight block, `casscf_response` too, whose z `df_cubic` and
//!   `casscf_cubic_response` read. At dynamic weights the two part steps
//!   budget root I's term: `casscf_response` and `df_hessian` planned for
//!   them, no refusal of their own; and `casscf_cubic_roots`, after
//!   `casscf_hessian_response` and so after `df_hessian`, which `cubic`
//!   reads, its heap each root's `(3 n_atom)³` and its scratch on gpu0's
//!   rows, at two roots and at three. At fixed weights it is not planned.
//! - Refused, each by its message: a `root` past the last, other than a
//!   `[hessian]` or `[gradient] root` beside it, or beside `[scf]`,
//!   `InvalidConfig` at `[cubic]`'s line; a multiplicity above 1,
//!   `Unsupported`; `[rasscf]`, which
//!   implements no cubic, `InvalidConfig` in the one shape (`[nevpt2]`'s
//!   are `nevpt2_cubic_host`'s); an aux shell
//!   past the cubic kernels' l = 8, `Unsupported` naming the momentum; and
//!   at dynamic weights the two loads that would leave an array a later
//!   step reads unfilled, `InvalidConfig` naming the key.

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_steps::{CasscfStep, Config, Run, run};

use crate::common;

/// Water in cc-pVDZ over cc-pVDZ-JKFIT, `molecule` appended to
/// `[molecule]` and `tables` after `[eri]`.
fn text(molecule: &str, tables: &str) -> String {
    format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n{molecule}[basis]\nname = \"cc-pvdz\"\n[eri]\n\
         aux_basis = \"cc-pvdz-jkfit\"\n{tables}"
    )
}

/// `text`'s run on a dry budget.
fn dry(molecule: &str, tables: &str) -> Result<Run> {
    let mut config = Config::parse(&text(molecule, tables), &common::geometry(""))?;
    config.output = None;
    run(config, Backing::Dry)
}

/// The error of `tables`' dry run, which is refused.
fn refused(molecule: &str, tables: &str) -> Error {
    let Err(error) = dry(molecule, tables) else {
        panic!("{tables} is refused");
    };
    println!("{tables}: {error}");
    error
}

const CASSCF: &str = "[casscf]\nncas = 4\nnelecas = 4\n";

/// The plan, its reads and the response tolerance (the module's first
/// item).
#[test]
fn the_casscf_cubic_plans_its_three_steps_after_the_hessians() {
    let run = dry("", &format!("{CASSCF}[cubic]\n")).unwrap();
    let edges = run.plan.edges();
    let steps: Vec<&str> = edges.iter().map(|(n, _)| *n).collect();
    for step in [
        "casscf",
        "df_hessian",
        "casscf_hessian_response",
        "hessian",
        "df_cubic",
        "casscf_cubic_response",
        "cubic",
    ] {
        assert!(steps.contains(&step), "{step} in {steps:?}");
    }
    assert!(!steps.contains(&"casscf_response"), "{steps:?}");
    let (_, reads) = (edges.iter().find(|(n, _)| *n == "cubic")).expect("the cubic");
    assert_eq!(
        reads,
        &[
            "casscf",
            "casscf_hessian_response",
            "hessian",
            "df_cubic",
            "casscf_cubic_response"
        ]
    );
    let shared = fb_core_gpu::flow::Bus::shared(&**run.plan.bus());
    let tolerance = shared.config.options::<CasscfStep>().response_tolerance;
    assert_eq!(tolerance, 1e-10, "unset: the cubic's ceiling");
    let tables = format!("{CASSCF}response_tolerance = 1e-8\n[cubic]\n");
    let config = Config::parse(&text("", &tables), &common::geometry("")).unwrap();
    let tolerance = config.options::<CasscfStep>().response_tolerance;
    assert_eq!(tolerance, 1e-8, "set: as given");
}

/// A state average at fixed weights plans `casscf_response`, and the
/// cubic's two part steps read its z, at `[cubic] root = 1` with no
/// `[hessian]` table written: weights that differ, the default equal
/// ones, and an equal-weight block beside a rotating root.
#[test]
fn a_state_averages_cubic_plans_the_gradients_z_for_its_two_part_steps() {
    let averages = [
        "nroots = 2\nweights = [0.7, 0.3]\n",
        "nroots = 2\n",
        "nroots = 3\nweights = [0.4, 0.4, 0.2]\n",
    ];
    for average in averages {
        let run = dry("", &format!("{CASSCF}{average}[cubic]\nroot = 1\n")).unwrap();
        let edges = run.plan.edges();
        let reads = |step: &str| {
            let (_, reads) = (edges.iter().find(|(n, _)| *n == step)).expect(step);
            reads.clone()
        };
        for step in ["df_cubic", "casscf_cubic_response"] {
            assert!(
                reads(step).contains(&"casscf_response"),
                "{average}{step}: {:?}",
                reads(step)
            );
        }
        assert!(
            reads("casscf_cubic_response").contains(&"df_hessian"),
            "{average}: z^x's solve reads the Hessian's stacks"
        );
    }
}

/// At dynamic weights the plan budgets: the
/// two part steps take the dynamic weights, reading `casscf_response`'s z
/// of the mix and `df_hessian`'s stacks.
#[test]
fn at_dynamic_weights_the_two_part_steps_budget_root_is_term() {
    let tables = format!("{CASSCF}nroots = 2\ndynamic_weights_beta = 3.0\n[cubic]\n");
    let run = dry("", &tables).unwrap();
    let edges = run.plan.edges();
    let reads = |step: &str| {
        let (_, reads) = (edges.iter().find(|(n, _)| *n == step)).expect(step);
        reads.clone()
    };
    for step in ["df_cubic", "casscf_cubic_response"] {
        for read in ["casscf_response", "df_hessian"] {
            assert!(reads(step).contains(&read), "{step}: {:?}", reads(step));
        }
    }
}

/// At dynamic weights `cubic` reads `casscf_cubic_roots`, planned past
/// `casscf_hessian_response` (and so `df_hessian`), its heap
/// `nroots (3 n_atom)³` doubles and the scalars, and its scratch on gpu0's
/// rows, at two roots and at three; at fixed
/// weights, of two roots or one, it is not planned.
#[test]
fn at_dynamic_weights_alone_cubic_reads_each_roots_third() {
    let tables = format!("{CASSCF}nroots = 2\ndynamic_weights_beta = 3.0\n[cubic]\n");
    let run = dry("", &tables).unwrap();
    let edges = run.plan.edges();
    let at = |step: &str| edges.iter().position(|(n, _)| *n == step).expect(step);
    let (_, reads) = &edges[at("casscf_cubic_roots")];
    assert!(reads.contains(&"casscf_hessian_response"), "{reads:?}");
    assert!(at("df_hessian") < at("casscf_cubic_roots"));
    assert!(edges[at("cubic")].1.contains(&"casscf_cubic_roots"));
    // Two roots of water's (3 · 3)³ doubles, then D_x E_s, D_xy E_s, a_s,
    // a_{s,x} and a_{s,xy}: 2 (729 + 9 + 81 + 1 + 9 + 81) doubles, 14.22 KiB.
    let rows: Vec<&str> = (run.table.lines())
        .filter(|l| l.trim_start().starts_with("casscf_cubic_roots"))
        .collect();
    println!("{}", rows.join("\n"));
    assert!(rows[0].ends_with("14.22 KiB"), "{rows:?}");
    assert!(
        rows.iter().any(|l| l.contains("at offset")),
        "its scratch on gpu0: {rows:?}"
    );
    // Three roots: 3 (729 + 9 + 81 + 1 + 9 + 81) doubles, 21.33 KiB.
    let tables = format!("{CASSCF}nroots = 3\ndynamic_weights_beta = 3.0\n[cubic]\n");
    let run = dry("", &tables).unwrap();
    let three = (run.table.lines())
        .find(|l| l.trim_start().starts_with("casscf_cubic_roots"))
        .expect("casscf_cubic_roots at three roots");
    assert!(three.ends_with("21.33 KiB"), "{three}");
    for fixed in ["nroots = 2\n", ""] {
        let run = dry("", &format!("{CASSCF}{fixed}[cubic]\n")).unwrap();
        let edges = run.plan.edges();
        assert!(
            edges.iter().all(|(n, _)| *n != "casscf_cubic_roots"),
            "{fixed}"
        );
    }
}

/// The refusals of `[cubic] root`, each `InvalidConfig` at `[cubic]`'s
/// line.
#[test]
fn a_root_past_the_last_or_another_than_the_hessians_is_refused() {
    let cases = [
        (
            format!("{CASSCF}[cubic]\nroot = 1\n"),
            "config:10: [cubic] root = 1: past the last of [casscf]'s 1 roots, 0-based",
        ),
        (
            format!("{CASSCF}[hessian]\nroot = 1\n[cubic]\n"),
            "config:12: [cubic] root = 0 beside [hessian] root = 1: the cubic is of the \
             Hessian's root, so the two are one root",
        ),
        (
            format!("{CASSCF}[gradient]\nroot = 1\n[cubic]\n"),
            "config:12: [cubic] root = 0 beside [gradient] root = 1: the cubic is of the \
             Hessian's root, so the two are one root",
        ),
        (
            "[scf]\n[cubic]\nroot = 0\n".to_owned(),
            "config:8: [cubic] root = 0: a root is the CASSCF's, and the run's method is not \
             [casscf]; remove the key",
        ),
    ];
    for (tables, want) in cases {
        let error = refused("", &tables);
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert_eq!(error.message, want);
    }
}

/// An open shell, `Unsupported` in the one shape (`docs/derivatives.md`,
/// "The refusal"); a method with no cubic,
/// `InvalidConfig` in the one shape.
#[test]
fn what_the_casscf_cubic_does_not_take_is_refused_in_the_one_shape() {
    let error = refused("multiplicity = 3\n", &format!("{CASSCF}[cubic]\n"));
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(
        error.message.ends_with(
            "[cubic]: casscf at multiplicity = 3 has no third derivative (implemented by: \
             casscf at multiplicity = 1)"
        ),
        "{error}"
    );
    let rasscf = "[rasscf]\nras = [1, 2, 1]\nnelecas = 4\nmax_holes = 1\nmax_electrons = 1\n";
    let error = refused("", &format!("{rasscf}[cubic]\n"));
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(
        error.message.ends_with(
            "[cubic]: rasscf has no third derivative (implemented by: scf, casscf, nevpt2)"
        ),
        "{error}"
    );
}

/// A basis past `EriManager::cubic_reach` is refused when planned,
/// `Unsupported` naming the cubic's momentum at `[cubic]`'s line, and the
/// energy alone is planned: ZnH2's CAS(2,2) in cc-pVDZ over
/// `def2-universal-jkfit-l8.json` with Zn's top aux shell raised to l = 9,
/// written beside the configs.
#[test]
fn a_basis_past_the_cubic_kernels_reach_is_refused() {
    let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let mut doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data.join("def2-universal-jkfit-l8.json")).unwrap(),
    )
    .unwrap();
    let zinc = doc["elements"]["30"]["electron_shells"]
        .as_array_mut()
        .unwrap();
    let top = &mut zinc.last_mut().unwrap()["angular_momentum"][0];
    assert_eq!(top.as_u64(), Some(8), "l8's top shell");
    *top = 9.into();
    let l9 = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("def2-universal-jkfit-l9-casscf-cubic.json");
    std::fs::write(&l9, serde_json::to_string(&doc).unwrap()).unwrap();
    let text = |tables: &str| {
        format!(
            "[molecule]\nxyz = \"znh2.xyz\"\n[basis]\nname = \"cc-pvdz\"\n[eri]\n\
             aux_basis = \"{}\"\n[casscf]\nncas = 2\nnelecas = 2\n{tables}",
            l9.display()
        )
    };
    let dry = |tables: &str| {
        let mut config = Config::parse(&text(tables), &common::geometry("")).unwrap();
        config.output = None;
        run(config, Backing::Dry)
    };
    dry("").expect("the energy's plan");
    let Err(error) = dry("[cubic]\n") else {
        panic!("a cubic plan past the cubic kernels");
    };
    println!("{error}");
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(
        error
            .to_string()
            .contains("cubic force constants have kernels for aux shells up to l = 8, and the aux basis has one of l = 9"),
        "{error}"
    );
    assert!(error.to_string().ends_with("[cubic]]"), "{error}");
}

/// At dynamic weights `[casscf_cubic_roots] load`, a step with no files,
/// and `[casscf_cubic_response] load`, whose z^x `casscf_cubic_roots`
/// reads and no file holds, each `InvalidConfig` naming its key, the
/// files the second has all there; at fixed weights the second is taken,
/// and without its record, where `cubic`'s residuals are, refused.
/// Water's arrays are zeros of the right shapes, whose headers alone a dry
/// budget reads.
#[test]
fn a_load_that_would_leave_an_array_unfilled_is_refused_at_dynamic_weights() {
    let input = common::fresh_output("casscf_cubic_host_unfilled");
    std::fs::create_dir(&input).unwrap();
    for group in ["e2", "e1", "e0"] {
        let file = input.join(format!("casscf_cubic_response_{group}.npy"));
        fb_io::npy::write_npy_c(&file, &[9; 3], &[0.0; 729]).unwrap();
    }
    let record = input.join("casscf_cubic_response.json");
    std::fs::write(&record, "{}").unwrap();
    let dry = |weights: &str, table: &str| {
        let tables = format!("{CASSCF}nroots = 2\n{weights}[cubic]\n[{table}]\nload = true\n");
        let mut config = Config::parse(&text("", &tables), &common::geometry("")).unwrap();
        (config.output, config.input) = (None, Some(input.clone()));
        run(config, Backing::Dry)
    };
    for table in ["casscf_cubic_roots", "casscf_cubic_response"] {
        let Err(error) = dry("dynamic_weights_beta = 3.0\n", table) else {
            panic!("[{table}] load is refused");
        };
        println!("{error}");
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        let start = format!("[{table}] load = true: ");
        assert!(error.message.starts_with(&start), "{error}");
    }
    let fixed = || dry("weights = [0.6, 0.4]\n", "casscf_cubic_response");
    fixed().expect("fixed weights take the load");
    std::fs::remove_file(&record).unwrap();
    let Err(error) = fixed() else {
        panic!("the record's absence is refused");
    };
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    let missing = error.message.contains("casscf_cubic_response.json");
    assert!(missing, "{error}");
}
