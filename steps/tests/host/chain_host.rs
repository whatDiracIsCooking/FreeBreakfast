//! The chain with no device: the whole plan budgeted dry through
//! [`fb_steps::run`], with the SCF's row, locks and edges; the SCF refused
//! without the ERI it reads, and its options out of range; EDIIS's,
//! GDM's, TRAH's and the instability follow's state budgeted only with
//! their options; and the run as the layer's one maker of an executor.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's file lists, outside any step's body"
)]

use crate::common;

use std::path::Path;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::{Backing, Kind};
use fb_core_gpu::flow::Bus;
use fb_orbital_opt::gdm::Algorithm;
use fb_scf::Accelerator;
use fb_steps::{EriMode, EriStep, MainBus, ScfStep, ScfTable, plan, run};

/// The dry budget on two GPUs is accepted, its table has every step's row and
/// the SCF's locks, and the SCF reads exactly the five steps it declares.
#[test]
fn a_dry_budget_covers_the_whole_chain() {
    let mut config = common::chain("h2o.xyz");
    config.resources.devices = [0, 1].into();
    let run = run(config, Backing::Dry).expect("the plan is accepted");
    for row in [
        "overlap",
        "core_hamiltonian",
        "metric",
        "guess",
        "orthogonalizer",
        "eri",
        "scf",
        "scf: Manager(Eri)",
        "scf: Gpu(1)",
    ] {
        assert!(run.table.contains(row), "no '{row}':\n{}", run.table);
    }
    let edges = run.plan.edges();
    let mut scf = edges.iter().find(|(s, _)| *s == "scf").unwrap().1.clone();
    scf.sort_unstable();
    assert_eq!(
        scf,
        [
            "core_hamiltonian",
            "eri",
            "guess",
            "orthogonalizer",
            "overlap"
        ]
    );
    assert!(run.steps.is_empty(), "a dry budget executes nothing");
}

/// `[scf]` without `[eri]` is refused at the plan, naming both steps.
#[test]
fn the_scf_without_the_eri_is_refused() {
    let mut config = common::config("h2o.xyz", "cc-pvdz", None);
    config.set_table("scf", "").unwrap();
    let refused = plan(MainBus::setup(config, Backing::Dry).unwrap())
        .err()
        .expect("scf reads eri")
        .to_string();
    assert!(
        refused.contains("'scf'") && refused.contains("'eri'"),
        "{refused}"
    );
}

/// Each `[scf]` key out of range is refused at setup, naming it, and
/// `accelerator = "ediis+cdiis"` past a history of 16; GDM and TRAH beside
/// `[eri] fp32_copy` (`"gdm"` and `"trah"`, not `"diis+gdm"` or
/// `"diis+trah"`, which end the fp32 passes at their switch) and at a
/// triplet, `Unsupported`, naming the key and the multiplicity's line.
#[test]
fn scf_options_out_of_range_are_refused() {
    type Set = fn(&mut ScfTable);
    let cases: [(Set, &str); 13] = [
        (|t| t.switch_below = 0.0, "switch_below = 0"),
        (|t| t.switch_below = f64::INFINITY, "switch_below = inf"),
        (|t| t.max_diis_iterations = 0, "max_diis_iterations"),
        (|t| t.max_iterations = 0, "max_iterations"),
        (|t| t.energy_tolerance = 0.0, "energy_tolerance"),
        (|t| t.diis_history = 0, "diis_history"),
        (|t| t.diis_history = 65, "diis_history is 65"),
        (|t| t.fp32_until = 0.0, "fp32_until = 0"),
        (|t| t.fp32_until = f64::NAN, "fp32_until = NaN"),
        (|t| t.max_fp32_iterations = 0, "max_fp32_iterations"),
        (
            |t| {
                t.accelerator = Accelerator::EdiisCdiis;
                t.diis_history = 17;
            },
            "diis_history is 17, past 16",
        ),
        (|t| t.cdiis_below = 0.0, "cdiis_below = 0"),
        (
            |t| t.cdiis_below = 2.0,
            "cdiis_below = 2 and ediis_above = 1",
        ),
    ];
    for (set, key) in cases {
        let mut config = common::chain("h2o.xyz");
        set(config.options_mut::<ScfStep>());
        let error = run(config, Backing::Dry).err().expect("refused");
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert!(error.to_string().contains(key), "{key}: {error}");
    }
    for (algorithm, fp32, triplet, key) in [
        (
            Algorithm::Gdm,
            true,
            false,
            "algorithm = \"gdm\" beside [eri] fp32_copy",
        ),
        (
            Algorithm::Gdm,
            false,
            true,
            "multiplicity = 3: [scf] algorithm = \"gdm\"",
        ),
        (
            Algorithm::DiisGdm,
            false,
            true,
            "multiplicity = 3: [scf] algorithm = \"diis+gdm\"",
        ),
        (
            Algorithm::Trah,
            true,
            false,
            "algorithm = \"trah\" beside [eri] fp32_copy",
        ),
        (
            Algorithm::Trah,
            false,
            true,
            "multiplicity = 3: [scf] algorithm = \"trah\"",
        ),
        (
            Algorithm::DiisTrah,
            false,
            true,
            "multiplicity = 3: [scf] algorithm = \"diis+trah\"",
        ),
    ] {
        let mut config = common::chain("h2o.xyz");
        config.options_mut::<EriStep>().fp32_copy = fp32;
        if triplet {
            config.molecule.multiplicity = 3;
        }
        config.options_mut::<ScfStep>().algorithm = algorithm;
        let error = run(config, Backing::Dry).err().expect("refused");
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
        assert!(error.to_string().contains(key), "{key}: {error}");
    }
    for algorithm in [Algorithm::DiisGdm, Algorithm::DiisTrah] {
        let mut config = common::chain("h2o.xyz");
        config.options_mut::<EriStep>().fp32_copy = true;
        config.options_mut::<ScfStep>().algorithm = algorithm;
        run(config, Backing::Dry).expect("the DIIS phase's fp32 passes are accepted");
    }
}

/// TRAH applies the orbital Hessian through the fitted ERI: `"trah"` and
/// `"diis+trah"` beside `[eri] mode = "conventional"` are refused
/// `Unsupported`, naming the key and the mode.
#[test]
fn trah_is_refused_beside_the_conventional_eri() {
    for (algorithm, name) in [
        (Algorithm::Trah, "trah"),
        (Algorithm::DiisTrah, "diis+trah"),
    ] {
        let mut config = common::chain("h2o.xyz");
        let eri = config.options_mut::<EriStep>();
        (eri.mode, eri.aux_basis) = (EriMode::Conventional, None);
        config.options_mut::<ScfStep>().algorithm = algorithm;
        let error = run(config, Backing::Dry).err().expect("refused");
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
        let key =
            format!("algorithm = \"{name}\" applies the orbital Hessian through the fitted ERI");
        assert!(error.to_string().contains(&key), "{key}: {error}");
    }
}

/// GDM's state is in the SCF's scratch only with `algorithm` other than
/// `"diis"`: water's dry budget (24 AOs, 5 occupied, 19 virtual) under
/// `"gdm"` and `"diis+gdm"` declares gpu0's device scratch larger than the
/// default loop's by GDM's tenants (two `n²` orbital sets, `U_o` and `U_v`,
/// the orbital energies, the gradient and its product, the two history
/// rings of 18 `n_vir × n_occ` matrices and their product, the
/// preconditioner, the rotation's `o²` Gram, λ, `n + 33` constants, two
/// `3o` turns, four `o²` matrices and three flags), and the pinned
/// scratch by its host ends (the two rings' copies, the
/// gradient, three `n` vectors, the constants and the flags), each at its
/// layout's 64-byte boundary, within the region's 256-byte rounding; the
/// work buffer is the loop's, every GDM order under n. `"trah"` and
/// `"diis+trah"` add TRAH's to GDM's (whose rotation TRAH takes): the
/// Davidson's at one root over the `n_vir n_occ + 1` augmented vector in
/// a subspace of 16 (V and AV, X's products, the residuals and the
/// corrections, the projection's, G with V's head row, G's eigenvectors,
/// the scalars, Z and a 1.0), the eigenvector, the gaps, the preconditioner, the product's
/// left factor and `G C_o` block, `n n_occ` each, and its `n²` sum; and
/// pinned, the Davidson's scalars (G and V's head row, the larger of its
/// two reads), Z and 1.0, the eigenvalue, the pass's two weights and three
/// flags.
#[test]
fn the_gdm_state_is_budgeted_only_with_the_option() {
    let scratch = |algorithm| {
        let mut config = common::chain("h2o.xyz");
        config.options_mut::<ScfStep>().algorithm = algorithm;
        let run = run(config, Backing::Dry).expect("the plan is accepted");
        let dims = &run.plan.bus().shared().dims;
        let (n, o) = (dims.n_ao, dims.n_beta);
        let regions = run.plan.bus().ledger().regions();
        let bytes = |kind| -> u64 {
            (regions.iter())
                .filter(|r| r.step == "scf" && r.gpu == 0 && r.kind == kind)
                .map(|r| r.bytes)
                .sum()
        };
        ((n, o), bytes(Kind::Device), bytes(Kind::Pinned))
    };
    let at_64 = |doubles: usize| (doubles * 8).next_multiple_of(64) as u64;
    let ((n, o), device, pinned) = scratch(Algorithm::Diis);
    let v = n - o;
    let (n2, o2, vo, constants) = (n * n, o * o, v * o, n + 33);
    let device_state = 2 * at_64(n2)
        + at_64(o2)
        + at_64(v * v)
        + at_64(n)
        + 2 * at_64(vo)
        + 3 * at_64(18 * vo)
        + at_64(vo)
        + at_64(o2)
        + at_64(o)
        + at_64(constants)
        + 2 * at_64(3 * o)
        + 4 * at_64(o2)
        + 64;
    let pinned_state = 2 * at_64(18 * vo) + at_64(vo) + 3 * at_64(n) + at_64(constants) + 64;
    let (order, s) = (vo + 1, 16);
    let projected = s * s + s;
    let trah_device = 2 * at_64(order * s)
        + 3 * at_64(order)
        + at_64(s)
        + at_64(projected)
        + at_64(s * s)
        + at_64(2 + 1 + s)
        + 2 * at_64(1)
        + 2 * at_64(order)
        // The product's diagonal: the gaps and their floored inverse,
        // TRAH's preconditioner's tail.
        + 2 * at_64(vo)
        + 2 * at_64(n * o)
        + at_64(n2);
    let trah_pinned = at_64(projected) + 3 * at_64(1) + at_64(2) + 64;
    for algorithm in [
        Algorithm::Gdm,
        Algorithm::DiisGdm,
        Algorithm::Trah,
        Algorithm::DiisTrah,
    ] {
        let (_, gdm_device, gdm_pinned) = scratch(algorithm);
        let trah = u64::from(algorithm.trah());
        for (kind, more, state) in [
            (
                "device",
                gdm_device - device,
                device_state + trah * trah_device,
            ),
            (
                "pinned",
                gdm_pinned - pinned,
                pinned_state + trah * trah_pinned,
            ),
        ] {
            assert!(
                (state - 255..state + 256).contains(&more),
                "{algorithm:?}, {kind}: {more} bytes more, GDM's and TRAH's {state}"
            );
        }
    }
}

/// `[scf] follow_instability` is the closed shell's, through the fitted
/// ERI: refused `Unsupported` at a triplet, naming the key and the
/// multiplicity's line, and beside `[eri] mode = "conventional"`, naming
/// the mode; water's singlet over the fitted ERI is accepted.
#[test]
fn the_follow_is_refused_at_a_triplet_and_beside_the_conventional_eri() {
    let follow = |triplet: bool, conventional: bool| {
        let mut config = common::chain("h2o.xyz");
        if triplet {
            config.molecule.multiplicity = 3;
        }
        if conventional {
            let eri = config.options_mut::<EriStep>();
            (eri.mode, eri.aux_basis) = (EriMode::Conventional, None);
        }
        config.options_mut::<ScfStep>().follow_instability = true;
        run(config, Backing::Dry)
    };
    for (triplet, conventional, key) in [
        (true, false, "multiplicity = 3: [scf] follow_instability"),
        (
            false,
            true,
            "follow_instability applies the orbital Hessian through the fitted ERI",
        ),
    ] {
        let error = follow(triplet, conventional).err().expect("refused");
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
        assert!(error.to_string().contains(key), "{key}: {error}");
    }
    follow(false, false).expect("the singlet over the fitted ERI is accepted");
}

/// The follow's state is in the SCF's scratch only with `[scf]
/// follow_instability`: water's dry budget (24 AOs, 5 occupied, 19
/// virtual) with it declares gpu0's device scratch larger than the default
/// loop's by GDM's tenants (the rotation's, as
/// `the_gdm_state_is_budgeted_only_with_the_option` counts them) and the
/// follow's: the Davidson's at one root, a block of four (three unit
/// vectors and the all-pairs one) and a subspace of 24 (V and AV,
/// `n_vir n_occ × 24` each, X's products, the residuals and the
/// corrections, `n_vir n_occ × 4` each, the projection's `24 × 4`, G
/// with V's head row, G's eigenvectors, the scalars, Z and a 1.0; under
/// the 64 where syevd's work buffer and flag join them), the gaps and the preconditioner,
/// the product's left factor and `G C_o` block, `n n_occ` each, its one
/// `n²` sum and the block's Ritz vectors; and the pinned scratch by GDM's host
/// ends and the follow's (the Davidson's scalars, Z and 1.0, ε,
/// the gaps, the eigenvalue, the residual and the pass's `2 × 1²` weights),
/// each at its layout's 64-byte boundary, within the region's 256-byte
/// rounding.
#[test]
fn the_follow_state_is_budgeted_only_with_the_option() {
    let scratch = |follow: bool| {
        let mut config = common::chain("h2o.xyz");
        config.options_mut::<ScfStep>().follow_instability = follow;
        let run = run(config, Backing::Dry).expect("the plan is accepted");
        let dims = &run.plan.bus().shared().dims;
        let (n, o) = (dims.n_ao, dims.n_beta);
        let regions = run.plan.bus().ledger().regions();
        let bytes = |kind| -> u64 {
            (regions.iter())
                .filter(|r| r.step == "scf" && r.gpu == 0 && r.kind == kind)
                .map(|r| r.bytes)
                .sum()
        };
        ((n, o), bytes(Kind::Device), bytes(Kind::Pinned))
    };
    let at_64 = |doubles: usize| (doubles * 8).next_multiple_of(64) as u64;
    let ((n, o), device, pinned) = scratch(false);
    let v = n - o;
    let (n2, o2, vo, constants) = (n * n, o * o, v * o, n + 33);
    let gdm_device = 2 * at_64(n2)
        + at_64(o2)
        + at_64(v * v)
        + at_64(n)
        + 2 * at_64(vo)
        + 3 * at_64(18 * vo)
        + at_64(vo)
        + at_64(o2)
        + at_64(o)
        + at_64(constants)
        + 2 * at_64(3 * o)
        + 4 * at_64(o2)
        + 64;
    let gdm_pinned = 2 * at_64(18 * vo) + at_64(vo) + 3 * at_64(n) + at_64(constants) + 64;
    let (k, s, w) = (4, 24, 1);
    let projected = s * s + s;
    let davidson_device = 2 * at_64(vo * s)
        + 3 * at_64(vo * k)
        + at_64(s * k)
        + at_64(projected)
        + at_64(s * s)
        + at_64(2 * k + k * k + s)
        + at_64(k * k)
        + at_64(1);
    let davidson_pinned = at_64(projected) + at_64(k * k) + at_64(1);
    let follow_device = davidson_device
        + at_64(2 * vo)
        + 2 * at_64(n * o * w)
        + w as u64 * at_64(n2)
        + at_64(vo * k);
    let follow_pinned =
        davidson_pinned + at_64(n) + at_64(2 * vo) + 2 * at_64(1) + at_64(2 * w * w);
    let (_, more_device, more_pinned) = scratch(true);
    for (kind, more, state) in [
        ("device", more_device - device, gdm_device + follow_device),
        ("pinned", more_pinned - pinned, gdm_pinned + follow_pinned),
    ] {
        assert!(
            (state - 255..state + 256).contains(&more),
            "{kind}: {more} bytes more, the follow's {state}"
        );
    }
}

/// EDIIS's energy half is in the SCF's scratch only with `accelerator =
/// "ediis+cdiis"`: water's dry budget at histories of 2, 8 (the default)
/// and 16 (the ceiling), and the water cation's (ROHF), declares gpu0's
/// device scratch larger than the default loop's by the half's tenants,
/// the `cap` densities of `n²` per spin, an open shell's `cap` spin Fock
/// matrices of `2n²`, the `cap` energies, the `cap × cap` traces, the
/// `cap` coefficients and the model energy, each at its layout's 64-byte
/// boundary: the region rounds the whole layout up to 256 bytes, so the
/// two regions differ by that half to within 256 bytes either way, and the
/// pinned scratch is the same.
#[test]
fn the_ediis_state_is_budgeted_only_with_the_option() {
    let scratch = |accelerator, cap, open: bool| {
        let mut config = common::chain("h2o.xyz");
        if open {
            (config.molecule.charge, config.molecule.multiplicity) = (1, 2);
        }
        let scf = config.options_mut::<ScfStep>();
        (scf.accelerator, scf.diis_history) = (accelerator, cap);
        let run = run(config, Backing::Dry).expect("the plan is accepted");
        let n = run.plan.bus().shared().dims.n_ao;
        let regions = run.plan.bus().ledger().regions();
        let bytes = |kind| -> u64 {
            (regions.iter())
                .filter(|r| r.step == "scf" && r.gpu == 0 && r.kind == kind)
                .map(|r| r.bytes)
                .sum()
        };
        (n, bytes(Kind::Device), bytes(Kind::Pinned))
    };
    let at_64 = |doubles: usize| (doubles * 8).next_multiple_of(64) as u64;
    for (cap, open) in [(2, false), (8, false), (16, false), (2, true), (16, true)] {
        let (n, device, pinned) = scratch(Accelerator::Cdiis, cap, open);
        let (_, ediis_device, ediis_pinned) = scratch(Accelerator::EdiisCdiis, cap, open);
        let spins = if open { 2 } else { 1 };
        let focks = if open { at_64(2 * cap * n * n) } else { 0 };
        let half = at_64(spins * cap * n * n)
            + focks
            + at_64(cap)
            + at_64(cap * cap)
            + at_64(cap)
            + at_64(1);
        let more = ediis_device - device;
        assert!(
            (half - 255..half + 256).contains(&more),
            "a history of {cap}, open {open}: {more} bytes more, the half's {half}"
        );
        assert_eq!(
            ediis_pinned, pinned,
            "a history of {cap}, open {open}: the pinned scratch"
        );
    }
}

/// The layer's executor is the run's: in `fb-steps`' sources and its
/// example, `Executor::new` is called once, in `run`, from `[resources]
/// host_task_threads` (`docs/programming_model.md`, "CPU workers"), outside a
/// `#[cfg(test)]` module, a file whose head carries `#![cfg(test)]` among
/// them. A second maker, or one sized otherwise, fails here; so does the
/// scan if it skips a planted maker in a file that is not test-only.
#[test]
fn the_run_makes_the_layers_one_executor() {
    let planted = "//! Not a test.\n\n#![allow(dead_code)]\n\nfn f() {\n    \
                   let executor = Executor::new(4);\n}\n";
    assert_eq!(makers(planted), ["let executor = Executor::new(4);"]);
    let test_only = format!(
        "//! Tests.\n\n#![allow(\n    clippy::unwrap_used,\n    reason = \"a test\"\n)]\n\
         #![cfg(test)]\n{}",
        planted.replace("//! Not a test.\n\n#![allow(dead_code)]\n", "")
    );
    assert!(makers(&test_only).is_empty(), "a test-only file makes none");
    let late = format!("{planted}\nmod tests {{\n    #![cfg(test)]\n}}\n");
    assert_eq!(
        makers(&late).len(),
        1,
        "an inner cfg past the head is a module's, not the file's"
    );

    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    let mut dirs = vec![root.join("src"), root.join("examples")];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                dirs.push(path);
            } else if path.extension().is_some_and(|e| e == "rs") {
                files.push(path);
            }
        }
    }
    let makers: Vec<(String, String)> = files
        .iter()
        .flat_map(|file| {
            let text = std::fs::read_to_string(file).unwrap();
            let name = file.strip_prefix(root).unwrap().display().to_string();
            makers(&text)
                .into_iter()
                .map(|line| (name.clone(), line))
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(
        makers,
        [(
            "src/lib.rs".to_owned(),
            "let executor = Executor::new(config.resources.host_task_threads + gpus);".to_owned()
        )],
        "the executor is made once, in run"
    );
}

/// The lines of a source file that make an executor outside test code. A
/// unit test's executor is the harness's, not the layer's: a file whose
/// head (its blank, comment and inner-attribute lines) carries
/// `#![cfg(test)]` has none, and in any other only the text before its
/// first `#[cfg(test)]` is read.
fn makers(text: &str) -> Vec<String> {
    let mut lines = text.lines().map(str::trim);
    let mut in_attribute = false;
    let test_only = loop {
        let Some(line) = lines.next() else {
            break false;
        };
        if line == "#![cfg(test)]" {
            break true;
        }
        if in_attribute || line.starts_with("#![") {
            in_attribute = !line.ends_with(']');
        } else if !(line.is_empty() || line.starts_with("//")) {
            break false;
        }
    };
    if test_only {
        return Vec::new();
    }
    text.split("#[cfg(test)]")
        .next()
        .unwrap_or_default()
        .lines()
        .map(str::trim)
        .filter(|line| line.contains("Executor::new(") && !line.starts_with("//"))
        .map(str::to_owned)
        .collect()
}
