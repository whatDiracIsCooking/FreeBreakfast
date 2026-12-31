//! `[gradient]` beside `[nevpt2]` with no device (tier 3,
//! `docs/nevpt2_gradient.md`, "Steps", "Config"): the plan and the
//! config's refusals, each an `Error` value from setup.
//!
//! - Water's one-root CAS(4,4) plans `casscf`, `nevpt2_response`,
//!   the CASSCF's `df_gradient` and `gradient`, and neither the `nevpt2`
//!   energy step nor `casscf_response`, at either contraction, every
//!   electron and with `frozen_core = true`, and budgets dry; `[eri] mem_per_gpu` under the widened pass's least is refused,
//!   naming the key, where the CASSCF's own gradient fits.
//! - A QD state's: water's SA2 with `quasi_degenerate` and
//!   `[gradient] root = 1` plans the same steps and budgets dry, at either
//!   contraction and with the core frozen.
//! - Refused at setup, each `InvalidConfig` naming its key: a `[casci]`
//!   reference; without `quasi_degenerate` a `[casscf]` of two roots and
//!   `[gradient] root` other than 0; with it one root, and a `[gradient]
//!   root` past the roots.
//! - A doublet's: the water cation's CAS(3,4), one root and a QD
//!   state of its SA2, plans the same steps and budgets dry, either
//!   contraction.
//! - The QD coupling's: water's SA2 with `quasi_degenerate` and
//!   `[nac] states = [0, 1]` plans `nevpt2_response`, the CASSCF's `df_gradient`
//!   and `nac`, `Nac<Nevpt2>`, not `nevpt2`, `casscf_response` or `Nac<Casscf>`, and
//!   budgets dry, either contraction and `pieces`, at fixed and dynamic
//!   weights, and a doublet's, the water cation's CAS(3,4), the
//!   same; refused, `InvalidConfig` naming the key, with
//!   `frozen_core`, `[nac] pieces` under `[casscf]` alone, and over a
//!   `[casci]`, without `quasi_degenerate`, over one root, `[nac] states`
//!   missing, equal or past the QD states, and beside `[gradient]`.

use std::marker::PhantomData;

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_steps::{Casscf, Config, DfGradient, Nac, Nevpt2, Run, run};

use crate::common;

/// Water in cc-pVDZ with `tables` after `[eri]`.
fn dry(tables: &str) -> Result<Run> {
    dry_eri("", tables)
}

/// [`dry`] with `eri` among `[eri]`'s keys.
fn dry_eri(eri: &str, tables: &str) -> Result<Run> {
    dry_molecule("", eri, tables)
}

/// [`dry_eri`] with `molecule` among `[molecule]`'s keys.
fn dry_molecule(molecule: &str, eri: &str, tables: &str) -> Result<Run> {
    let text = format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n{molecule}[basis]\nname = \"cc-pvdz\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n{eri}{tables}"
    );
    let mut config = Config::parse(&text, &common::geometry(""))?;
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

const CASSCF: &str = "[casscf]\nncas = 4\nnelecas = 4\n";

/// The plan: `casscf`, then `nevpt2_response` and the CASSCF's
/// `df_gradient`, `densities` and `gradient`, `[gradient]`'s target, and
/// no `nevpt2` or `casscf_response`; with the core frozen too.
#[test]
fn the_gradient_beside_nevpt2_plans_nevpt2_response_and_the_derivative_pass() {
    for (contraction, frozen) in [("sc", false), ("pc", false), ("sc", true), ("pc", true)] {
        let tables = format!(
            "{CASSCF}[nevpt2]\ncontraction = \"{contraction}\"\nfrozen_core = {frozen}\n\
             [gradient]\n"
        );
        let run = dry(&tables).unwrap();
        let steps: Vec<&str> = (run.plan.edges().into_iter())
            .map(|(name, _)| name)
            .collect();
        for step in [
            "scf",
            "eri",
            "casscf",
            "nevpt2_response",
            "df_gradient",
            "densities",
            "gradient",
        ] {
            assert!(steps.contains(&step), "{step}: {steps:?}");
        }
        for step in ["nevpt2", "casscf_response"] {
            assert!(!steps.contains(&step), "{step}: {steps:?}");
        }
    }
}

/// A QD state's gradient over water's SA2 plans `nevpt2_response`,
/// the CASSCF's `df_gradient` and `gradient` after `casscf`, and neither
/// `nevpt2` nor `casscf_response`, and budgets dry, at either contraction
/// and with the core frozen.
#[test]
fn a_qd_states_gradient_plans_nevpt2_response_and_the_derivative_pass() {
    for (contraction, frozen) in [("sc", false), ("pc", false), ("sc", true)] {
        let tables = format!(
            "[casscf]\nncas = 4\nnelecas = 4\nnroots = 2\n[nevpt2]\nquasi_degenerate = true\n\
             contraction = \"{contraction}\"\nfrozen_core = {frozen}\n[gradient]\nroot = 1\n"
        );
        let run = dry(&tables).unwrap();
        let steps: Vec<&str> = (run.plan.edges().into_iter())
            .map(|(name, _)| name)
            .collect();
        for step in [
            "casscf",
            "nevpt2_response",
            "df_gradient",
            "densities",
            "gradient",
        ] {
            assert!(steps.contains(&step), "{step}: {steps:?}");
        }
        for step in ["nevpt2", "casscf_response"] {
            assert!(!steps.contains(&step), "{step}: {steps:?}");
        }
    }
}

/// The QD-NEVPT2 coupling: `[nac]` beside `[nevpt2]
/// quasi_degenerate` over water's SA2 plans `nevpt2_response`,
/// the CASSCF's `df_gradient` and `nac` after `casscf`, `Nac<Nevpt2>`, and
/// neither `nevpt2`, `casscf_response` nor `Nac<Casscf>`, and budgets dry, at either
/// contraction and either `[nac] pieces`, and with `[casscf]
/// dynamic_weights_beta`; and so does a doublet's, the
/// water cation's CAS(3,4) from its ROHF. With `[gradient] root = 1`
/// beside it one plan holds both, `gradient` and `nac` over the one
/// `nevpt2_response`, its `df_gradient` the state's pass and then the
/// coupling's, one or three.
#[test]
fn a_qd_coupling_plans_nevpt2_response_the_passes_and_nevpt2_nac() {
    let cases = [("sc", false), ("pc", false), ("sc", true), ("pc", true)];
    let shells = [("", 4), ("charge = 1\nmultiplicity = 2\n", 3)];
    for ((((contraction, pieces), beta), (molecule, nelecas)), gradient) in (cases.into_iter())
        .map(|c| (c, ""))
        .chain(cases.map(|c| (c, "dynamic_weights_beta = 3.0\n")))
        .flat_map(|c| shells.map(|shell| (c, shell)))
        .flat_map(|c| [(c, false), (c, true)])
    {
        let tables = format!(
            "[casscf]\nncas = 4\nnelecas = {nelecas}\nnroots = 2\n{beta}[nevpt2]\n\
             quasi_degenerate = true\ncontraction = \"{contraction}\"\n[nac]\nstates = [0, 1]\n\
             pieces = {pieces}\n{}",
            if gradient {
                "[gradient]\nroot = 1\n"
            } else {
                ""
            }
        );
        let run = dry_molecule(molecule, "", &tables).unwrap();
        let steps: Vec<&str> = (run.plan.edges().into_iter())
            .map(|(name, _)| name)
            .collect();
        for step in ["casscf", "nevpt2_response", "df_gradient", "nac"] {
            assert!(steps.contains(&step), "{step}: {steps:?}");
        }
        assert_eq!(steps.contains(&"gradient"), gradient, "{steps:?}");
        for step in ["nevpt2", "casscf_response"] {
            assert!(!steps.contains(&step), "{step}: {steps:?}");
        }
        let passes = run.plan.output(DfGradient::<Casscf>(PhantomData)).passes();
        let want = usize::from(gradient) + if pieces { 3 } else { 1 };
        assert_eq!(passes, want, "{tables}");
        let nac = run.plan.output(Nac::<Nevpt2>(PhantomData));
        assert!(
            nac.nevpt2().is_some() && nac.casscf().is_none(),
            "Nac<Nevpt2>"
        );
    }
}

/// The QD coupling's refusals (`docs/nevpt2_gradient.md`, "Config"), each
/// `InvalidConfig` at setup naming its key: `[nac]` with `[nevpt2]
/// frozen_core` (the coupling is all-electron); `[nac] pieces` under
/// `[casscf]` alone; `[nac]` over a `[casci]` and without `quasi_degenerate`;
/// one root, the energy's own refusal naming `[casscf] nroots`; `[nac]
/// states` missing, equal and past the QD states. `[gradient]` beside it is
/// planned (`a_qd_coupling_plans_nevpt2_response_the_passes_and_nevpt2_nac`).
#[test]
fn a_qd_couplings_refusals_name_their_keys() {
    let sa2 = "[casscf]\nncas = 4\nnelecas = 4\nnroots = 2\n";
    let nac = "[nac]\nstates = [0, 1]\n";
    for (tables, names) in [
        (
            format!("{sa2}[nevpt2]\nquasi_degenerate = true\nfrozen_core = true\n{nac}"),
            ["[nac]", "frozen_core"],
        ),
        (
            format!("{sa2}{nac}pieces = true\n"),
            ["[nac] pieces", "[nevpt2]"],
        ),
        (
            format!("[casci]\nncas = 4\nnelecas = 4\nnroots = 2\n[nevpt2]\n{nac}"),
            ["[nac] beside [nevpt2] over a [casci]", "[casscf]"],
        ),
        (
            format!("{sa2}[nevpt2]\n{nac}"),
            ["[nac]", "[nevpt2] quasi_degenerate"],
        ),
        (
            format!("{CASSCF}[nevpt2]\nquasi_degenerate = true\n{nac}"),
            ["quasi_degenerate", "[casscf] nroots"],
        ),
        (
            format!("{sa2}[nevpt2]\nquasi_degenerate = true\n[nac]\n"),
            ["[nac] states is required", "QD states"],
        ),
        (
            format!("{sa2}[nevpt2]\nquasi_degenerate = true\n[nac]\nstates = [1, 1]\n"),
            ["[nac] states = [1, 1]", "one state"],
        ),
        (
            format!("{sa2}[nevpt2]\nquasi_degenerate = true\n[nac]\nstates = [0, 2]\n"),
            ["[nac] states = [0, 2]", "past the last of the 2 QD states"],
        ),
    ] {
        let error = refused(&tables, dry(&tables));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        for name in names {
            assert!(error.message.contains(name), "{name}: {error}");
        }
    }
}

/// Each refusal of `[nevpt2_response]`'s check, naming its key.
#[test]
fn each_refusal_names_its_key() {
    let casci = "[casci]\nncas = 4\nnelecas = 4\n";
    let sa2 = "[casscf]\nncas = 4\nnelecas = 4\nnroots = 2\n";
    for (tables, names) in [
        (
            format!("{casci}[nevpt2]\n[gradient]\n"),
            ["[casci]", "[gradient]"],
        ),
        (
            format!("{CASSCF}[nevpt2]\nquasi_degenerate = true\n[gradient]\n"),
            ["quasi_degenerate", "nroots"],
        ),
        (
            format!("{sa2}[nevpt2]\nquasi_degenerate = true\n[gradient]\nroot = 2\n"),
            ["[gradient] root", "roots"],
        ),
        (
            format!("{sa2}[nevpt2]\n[gradient]\n"),
            ["[casscf] nroots", "[gradient]"],
        ),
        (
            format!("{sa2}[nevpt2]\n[gradient]\nroot = 1\n"),
            ["[casscf] nroots", "[gradient]"],
        ),
        (
            format!("{CASSCF}[nevpt2]\n[gradient]\nroot = 1\n"),
            ["[gradient] root", "root"],
        ),
        (
            format!("{CASSCF}[nevpt2]\n[gradient]\n[nevpt2_response]\nload = true\n"),
            ["[nevpt2_response] load", "[casscf] load"],
        ),
        (
            format!(
                "{sa2}[nevpt2]\nquasi_degenerate = true\n[nac]\nstates = [0, 1]\n\
                 [nevpt2_response]\nload = true\n"
            ),
            ["[nevpt2_response] load", "[casscf] load"],
        ),
    ] {
        let error = refused(&tables, dry(&tables));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        for name in names {
            assert!(error.message.contains(name), "{name}: {error}");
        }
    }
}

/// A doublet's gradient, the water cation's CAS(3,4) from its
/// ROHF: one root's and a QD state's of the SA2 plan `nevpt2_response`,
/// the CASSCF's `df_gradient` and `gradient` after `casscf`, and neither
/// `nevpt2` nor `casscf_response`, and budget dry, at either contraction.
#[test]
fn a_doublets_gradient_plans_nevpt2_response_and_the_derivative_pass() {
    let doublet = "charge = 1\nmultiplicity = 2\n";
    for contraction in ["sc", "pc"] {
        for tables in [
            format!(
                "[casscf]\nncas = 4\nnelecas = 3\n[nevpt2]\ncontraction = \"{contraction}\"\n\
                 [gradient]\n"
            ),
            format!(
                "[casscf]\nncas = 4\nnelecas = 3\nnroots = 2\n[nevpt2]\nquasi_degenerate = true\n\
                 contraction = \"{contraction}\"\n[gradient]\nroot = 1\n"
            ),
        ] {
            let run = dry_molecule(doublet, "", &tables).unwrap();
            let steps: Vec<&str> = (run.plan.edges().into_iter())
                .map(|(name, _)| name)
                .collect();
            for step in [
                "casscf",
                "nevpt2_response",
                "df_gradient",
                "densities",
                "gradient",
            ] {
                assert!(steps.contains(&step), "{tables}{step}: {steps:?}");
            }
            for step in ["nevpt2", "casscf_response"] {
                assert!(!steps.contains(&step), "{tables}{step}: {steps:?}");
            }
        }
    }
}

/// `[eri] mem_per_gpu` under the derivative pass's least with the extra
/// adjoint, its store over every orbital pair, is refused at the budget,
/// before the SCF runs, naming the key; the same bytes plan the CASSCF's
/// own gradient, whose store is over the occupied orbitals alone.
#[test]
fn a_mem_per_gpu_under_the_widened_pass_is_refused_naming_the_key() {
    use fb_integrals::df_eri::EriDims;
    let molecule = fb_io::xyz::parse_xyz(
        &std::fs::read_to_string(common::geometry("h2o.xyz")).unwrap(),
        0,
        1,
    )
    .unwrap();
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let dims = EriDims::count(&basis, Some(&aux));
    let (o, m) = (5, dims.n_ao);
    let widened = fb_mcscf::gradient::adjoint_least(&dims, &aux, (o, m), 1).0;
    let plain = fb_mcscf::gradient::least(&dims, &aux, o, 1).0;
    println!("the pass's least: {plain} bytes over the occupied store, {widened} over every pair");
    assert!(widened > plain, "the widened store takes more");
    let limit = widened - 1;
    let eri = format!("mem_per_gpu = {limit}\n");
    let tables = format!("{CASSCF}[nevpt2]\n[gradient]\n");
    let error = refused("the widened pass", dry_eri(&eri, &tables));
    assert!(error.message.contains("[eri] mem_per_gpu"), "{error}");
    assert!(
        matches!(
            error.kind,
            ErrorKind::InvalidConfig | ErrorKind::Unsupported
        ),
        "{error}"
    );
    dry_eri(&eri, &format!("{CASSCF}[gradient]\n")).unwrap();
}

/// `[nevpt2] tile_mib`: zero refused as the config is parsed, naming the
/// key; a plan past gpu0's device cap names the key and its value, the
/// 256 MiB default unset and the set value otherwise.
#[test]
fn a_plan_past_the_device_cap_names_tile_mib_and_zero_is_refused() {
    let tables =
        |key: &str, resources: &str| format!("{CASSCF}[nevpt2]\n{key}[gradient]\n{resources}");
    let error = refused("tile_mib = 0", dry(&tables("tile_mib = 0\n", "")));
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(error.message.contains("tile_mib"), "{error}");
    let cap = "[resources]\ndevice_cap_mib = 8\n";
    for (key, named) in [
        ("", "[nevpt2] tile_mib = 256 (unset, the default):"),
        ("tile_mib = 64\n", "[nevpt2] tile_mib = 64:"),
    ] {
        let error = refused("past the device cap", dry(&tables(key, cap)));
        assert_eq!(error.kind, ErrorKind::Allocation, "{error}");
        assert!(error.context.iter().any(|c| c.contains(named)), "{error}");
    }
}

/// `[nevpt2_response] load = true` from an `input` without Λ's files, as
/// a run with `write_lambda = false` leaves it (`docs/step_files.md`,
/// "The idea", "Loading"), is refused at setup, `InvalidConfig` naming
/// the missing file and `write_lambda`: an empty `input` names h_PQ's
/// Λ, one holding it the state's. `write_lambda = false` beside `load`
/// is refused naming both keys; beside `write = false` it is taken.
#[test]
fn a_load_without_lambda_is_refused_naming_write_lambda() {
    let dir = common::fresh_output("nevpt2_response_write_lambda_host");
    std::fs::create_dir_all(&dir).unwrap();
    let tables = |response: &str| {
        format!(
            "[casscf]\nncas = 4\nnelecas = 4\nnroots = 2\n[nevpt2]\nquasi_degenerate = true\n\
             [gradient]\nroot = 1\n[nac]\nstates = [0, 1]\n[nevpt2_response]\n{response}"
        )
    };
    let loading = |response: &str| {
        let text = format!(
            "input = \"{}\"\n[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
             [eri]\naux_basis = \"cc-pvdz-jkfit\"\n{}",
            dir.display(),
            tables(response)
        );
        let mut config = Config::parse(&text, &common::geometry("")).unwrap();
        config.output = None;
        run(config, Backing::Dry)
    };
    for (present, missing) in [
        (None, "nevpt2_hpq_adjoint_lambda.npy"),
        (
            Some("nevpt2_hpq_adjoint_lambda.npy"),
            "nevpt2_adjoint_lambda.npy",
        ),
    ] {
        if let Some(file) = present {
            std::fs::write(dir.join(file), b"").unwrap();
        }
        let error = refused(missing, loading("load = true\n"));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        let file = dir.join(missing).display().to_string();
        for name in [
            "[nevpt2_response] load = true",
            &file,
            "write_lambda = false",
        ] {
            assert!(error.message.contains(name), "{name}: {error}");
        }
    }
    let error = refused(
        "beside load",
        loading("load = true\nwrite_lambda = false\n"),
    );
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    for name in ["write_lambda = false", "load = true"] {
        assert!(error.message.contains(name), "{name}: {error}");
    }
    dry(&tables("write = false\nwrite_lambda = false\n")).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}
