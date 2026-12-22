//! The MainBus and the steps' budget with no device (tier 3): setup's
//! counts on gly10 in cc-pVDZ / cc-pVDZ-JKFIT as measured
//! (`docs/measured/df_rhf.md`, "The glycine chains on 1, 2 and 4 GPUs"), the dry
//! budget's exact bytes from them, the orthogonalizer's scratch
//! apart from every step unordered with it, the config's refusals (an
//! unknown key, an impossible multiplicity and a value of an optional
//! table out of range naming the file and the
//! line), `[resources] fp64_emulation_bits` off when absent and 0 refused, a relative basis path read against the config's directory,
//! `[eri] aux_basis = "acCD"` generated from a path-read cc-pVDZ, never
//! read as a path, and the committed cc-pVDZ-acCD-6-6 shell for shell, an
//! open shell set up and its SCF's budget exact, a closed-shell
//! ion's budget the neutral's, a localization's budget exact in the
//! occupied block, the allocation record failing a step that allocates on the plain heap in its
//! body, the `one_electron_gradient` step a host step with W's scratch
//! alone, refusing an open shell, and the `one_electron_hessian` step the
//! same, `[scf]` with `[gradient]`'s plan, its
//! scratch and its refusals (an open shell, an unknown `[gradient]` key,
//! an ERI buffer that holds no gradient batch, when budgeted, an aux shell
//! past l = 8, for the gradient and the Hessian alike),
//! `[scf]` with `[hessian]`'s plan, its scratch, its heap and its
//! refusals, `[hessian] terms` turning on the gradient's,
//! and the four host steps passing it: each builds its triangle in
//! its pinned staging, so no body allocates one of its own
//! (`docs/memory.md`, "The budget"), past 1 MiB from about 360 AOs; and
//! the parse of amdgpu's fdinfo behind `chain_vram.rs`'s readings; and
//! `hessian_response`'s whole MO stacks, charged only under
//! `[mp2]` with `[hessian]`; and the plan's refusals of a stability
//! check it cannot run or load, of a load no file can serve, of
//! `[hessian]` values out of range, and of
//! helium in STO-3G, which has no virtual orbital, under MP2 and the MO
//! store; each loading MP2 step naming the file an empty `input` lacks,
//! and a loaded `mp2_response` under `"mp2_hessian"`.

use crate::common;

use std::marker::PhantomData;
use std::sync::Arc;

use fb_basis::{Shell, ShellStamp};
use fb_core::error_handling::{ErrorKind, Result, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Cap, Caps, Kind, Layout, Lease, Ledger, RECORD_THRESHOLD,
};
use fb_core_gpu::device::HANDLE_WORKSPACE_BYTES;
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};

use common::fast_tests;
use fb_stamps::accd::coulomb_distance;
use fb_steps::{
    CoreHamiltonianStep, DEFAULT_MEM_PER_GPU, Densities, DfHessian, EriManager, EriStep, Gradient,
    GuessStep, Hessian, HessianResponseStep, HessianShellStep, MainBus, MetricStep,
    OneElectronGradient, OneElectronHessian, OrthogonalizerStep, OverlapStep, Scf, ScfStep, plan,
};

const ALIGN: u64 = 256;

fn aligned(bytes: usize) -> u64 {
    (bytes as u64).div_ceil(ALIGN) * ALIGN
}

/// The metric on four GPUs, dry: one pinned staging, gpu0's, of the
/// packed triangle's `n_aux (n_aux + 1) / 2` doubles, uploaded to every GPU
/// under one `Pending`, and none on the others; the triangle's device end
/// in each GPU's scratch, and (P|Q) on each GPU's device side.
#[test]
fn the_metric_stages_once_for_every_gpu() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
    let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[resources]\ndevices = [0, 1, 2, 3]\n";
    let config = fb_steps::Config::parse(text, &dir).unwrap();
    let plan = plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap();
    plan.budget(&Executor::new(2)).unwrap();
    let q = plan.bus().shared().dims.eri.n_aux;
    let ledger = plan.bus().ledger();
    let pinned: Vec<(usize, u64)> = ledger
        .regions()
        .iter()
        .filter(|r| r.step == "metric" && r.kind == Kind::Pinned)
        .map(|r| (r.gpu, r.bytes))
        .collect();
    let triangle = aligned(q * (q + 1) / 2 * 8);
    assert_eq!(pinned, [(0, triangle)]);
    let device: Vec<(usize, u64)> = ledger
        .regions()
        .iter()
        .filter(|r| r.step == "metric" && r.kind == Kind::Device)
        .map(|r| (r.gpu, r.bytes))
        .collect();
    assert_eq!(
        device,
        (0..4).map(|gpu| (gpu, triangle)).collect::<Vec<_>>()
    );
    for gpu in 1..4 {
        assert!(ledger.device_total(gpu) >= (q * q * 8) as u64, "gpu {gpu}");
    }
}

/// `--budget-only` on gly10: every length a count, exact with no device;
/// syevd's work buffer zero.
#[test]
fn a_dry_budget_of_gly10_is_exact() {
    let config = common::config("gly10.xyz", "cc-pvdz", Some("cc-pvdz-jkfit"));
    let plan = plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap();
    let dims = plan.bus().shared().dims.clone();
    // gly10 as measured (`docs/measured/df_rhf.md`, "The glycine chains
    // on 1, 2 and 4 GPUs"; `docs/memory.md`, "Batched only").
    assert_eq!((dims.n_ao, dims.eri.n_aux), (734, 3606));
    assert_eq!(dims.n_ao, dims.eri.n_ao, "one count");
    assert_eq!(dims.eri.n_col, 270_497);
    assert_eq!(
        dims.eri.n_shell_pair,
        dims.eri.n_shell * (dims.eri.n_shell + 1) / 2
    );
    assert_eq!(
        dims.eri.classes.iter().map(|c| c.n_pair).sum::<usize>(),
        dims.eri.n_shell_pair
    );
    plan.budget(&Executor::new(2)).unwrap();
    let ledger = plan.bus().ledger();
    assert_eq!(ledger.allocations(), 0, "a dry budget allocates nothing");
    let (n, q) = (dims.n_ao, dims.eri.n_aux);
    let square = |m: usize| aligned(m * m * 8);
    // The orthogonalizer's device scratch at a work buffer of zero.
    let mut l = Layout::new();
    let _ = (
        l.span::<f64>(n * n),
        l.span::<f64>(n),
        l.span::<f64>(n * n),
        l.span::<f64>(0),
        l.span::<i32>(1),
    );
    let regions = ledger.regions();
    let region = |step: &str, kind: Kind| {
        regions
            .iter()
            .find(|r| r.gpu == 0 && r.kind == kind && r.step == step)
            .map(|r| r.bytes)
    };
    assert_eq!(
        region("orthogonalizer", Kind::Device),
        Some(aligned(l.bytes()))
    );
    assert_eq!(region("orthogonalizer", Kind::Pinned), Some(ALIGN));
    let triangle = |m: usize| aligned(m * (m + 1) / 2 * 8);
    assert_eq!(region("guess", Kind::Pinned), Some(square(n)));
    // The packed triangle, staged on the host and its device end in each
    // GPU's scratch; T's and V's side by side in the core Hamiltonian's.
    assert_eq!(region("overlap", Kind::Pinned), Some(triangle(n)));
    assert_eq!(
        region("core_hamiltonian", Kind::Pinned),
        Some(aligned((n * n + n) * 8))
    );
    assert_eq!(region("metric", Kind::Pinned), Some(triangle(q)));
    for (step, m) in [("overlap", n), ("core_hamiltonian", n), ("metric", q)] {
        assert_eq!(region(step, Kind::Device), Some(triangle(m)), "{step}");
    }
    // Four n × n outputs, the metric's q × q and L's, the packed device
    // scratch (the orthogonalizer's and the ERI's share bytes under gpu0's
    // lock: the slab's last end), the handle workspace, the remainder
    // (with no key and no cap, every row of B), and the ERI buffer: within
    // its default limit and at least the least that holds a batch.
    let packed = regions
        .iter()
        .filter(|r| r.gpu == 0 && r.kind == Kind::Device)
        .map(|r| r.offset + r.bytes)
        .max()
        .expect("gpu0's device scratch");
    assert!(packed >= region("eri", Kind::Device).expect("the ERI's scratch"));
    assert_eq!(ledger.remainder(0), (dims.eri.n_col * q * 8) as u64);
    let rest = (4 * n * n * 8 + 2 * q * q * 8) as u64
        + packed
        + HANDLE_WORKSPACE_BYTES as u64
        + ledger.remainder(0);
    let buffer = ledger.device_total(0) - rest;
    assert!(
        EriStep::least_mem_per_gpu(&dims, 2) <= buffer && buffer <= DEFAULT_MEM_PER_GPU,
        "the ERI buffer: {buffer} bytes"
    );
    // B on the host heap: none of it, every row resident on the one GPU.
    assert_eq!(ledger.heap_total(), 0);
    assert!(ledger.table().starts_with("memory budget: accepted"));
    // Pinned: the guess, H and the metric. Device: H's and the metric's
    // triangles. The ERI holds gpu0's lock with it, and may share.
    assert_eq!(common::orthogonalizer_scratch_is_its_own(ledger), 5);
}

#[test]
fn a_run_of_no_gpu_or_no_host_thread_and_a_table_of_no_step_here_are_refused() {
    let mut config = common::config("h2o.xyz", "cc-pvdz", None);
    config.resources.devices.clear();
    let Err(error) = MainBus::setup(config, Backing::Dry) else {
        panic!("a run of no GPU");
    };
    assert_eq!(error.kind, ErrorKind::InvalidConfig);
    let mut config = common::config("h2o.xyz", "cc-pvdz", None);
    config.resources.host_compute_threads = Some(0);
    let Err(error) = MainBus::setup(config, Backing::Dry) else {
        panic!("a host pool of no thread");
    };
    assert_eq!(error.kind, ErrorKind::InvalidConfig);
    let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n[polarizability]\n";
    let error = fb_steps::Config::parse(text, std::path::Path::new(".")).unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{}", error.message);
}

/// `[resources] fp64_emulation_bits`: absent, off; a count of bits taken,
/// and a dry setup, which touches no GPU, sets it up; 0 refused,
/// `InvalidConfig` naming the line.
#[test]
fn fp64_emulation_bits_is_off_absent_taken_and_refused_at_zero() {
    let parse = |extra: &str| {
        let text = format!(
            "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n[resources]\n{extra}"
        );
        fb_steps::Config::parse(&text, &common::geometry(""))
    };
    assert_eq!(parse("").unwrap().resources.fp64_emulation_bits, None);
    let config = parse("fp64_emulation_bits = 53\n").unwrap();
    let bits = config.resources.fp64_emulation_bits.map(|b| b.get());
    assert_eq!(bits, Some(53));
    assert!(MainBus::setup(config, Backing::Dry).is_ok());
    let error = parse("fp64_emulation_bits = 0\n").unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{}", error.message);
    assert!(
        error.message.starts_with("config:6: ") && error.message.contains("nonzero"),
        "{}",
        error.message
    );
}

/// `text` written to `name` in the target's scratch directory, `@data`
/// replaced by the workspace's `tests/data`, and read back as the file it is.
fn read_config(
    name: &str,
    text: &str,
) -> (
    std::path::PathBuf,
    fb_core::error_handling::Result<fb_steps::Config>,
) {
    let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::write(&path, text.replace("@data", &data.display().to_string())).unwrap();
    let config = fb_steps::Config::read(&path);
    (path, config)
}

/// The water cation's doublet counts five alpha and four beta electrons
/// and is set up, an open shell the SCF runs as ROHF.
#[test]
fn the_water_cations_doublet_is_five_alpha_and_four_beta() {
    let text = "[molecule]\nxyz = \"@data/h2o.xyz\"\ncharge = 1\nmultiplicity = 2\n\
                [basis]\nname = \"cc-pvdz\"\n";
    let (_, config) = read_config("h2o_cation.toml", text);
    let config = config.unwrap();
    let spin = &config.molecule;
    let molecule = fb_io::xyz::read_xyz(&spin.xyz, spin.charge, spin.multiplicity).unwrap();
    assert_eq!(spin.occupations(molecule.electron_count()).unwrap(), (5, 4));
    let bus = MainBus::setup(config, Backing::Dry).expect("an open shell is set up");
    let dims = &bus.shared().dims;
    assert_eq!((dims.n_alpha, dims.n_beta), (5, 4));
}

/// A relative basis and aux-basis path is read against the config's
/// directory, as `xyz` is, not the working directory: a config in the
/// target's scratch directory names its BSE JSON copies of sto-3g and
/// cc-pVDZ-JKFIT by relative path, and its dry setup counts what the
/// carried names count. A carried name is not joined: beside a garbage file
/// called `sto-3g` in the same directory, `sto-3g` still resolves from the
/// binary.
#[test]
fn a_relative_basis_path_is_read_against_the_configs_directory() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../data");
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("relative_basis");
    std::fs::create_dir_all(dir.join("sets")).unwrap();
    std::fs::copy(common::geometry("h2o.xyz"), dir.join("h2o.xyz")).unwrap();
    std::fs::copy(
        root.join("basis/sto-3g.json"),
        dir.join("sets/orbital.json"),
    )
    .unwrap();
    std::fs::copy(
        root.join("aux_basis/cc-pVDZ-JKFIT.json"),
        dir.join("sets/fitting.json"),
    )
    .unwrap();
    std::fs::write(dir.join("sto-3g"), "not a basis").unwrap();
    std::fs::write(dir.join("cc-pvdz-jkfit"), "not a basis").unwrap();
    assert!(
        !std::path::Path::new("sets/orbital.json").exists(),
        "the working directory is not the config's"
    );
    let dims = |name: &str, basis: &str, aux: &str| {
        let path = dir.join(name);
        let text = format!(
            "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"{basis}\"\n\
             [eri]\naux_basis = \"{aux}\"\n"
        );
        std::fs::write(&path, text).unwrap();
        let config = fb_steps::Config::read(&path).unwrap();
        let bus = MainBus::setup(config, Backing::Dry).unwrap_or_else(|e| panic!("{name}: {e}"));
        let dims = &bus.shared().dims;
        (dims.n_ao, dims.eri.n_aux)
    };
    let carried = dims("carried.toml", "sto-3g", "cc-pvdz-jkfit");
    assert_eq!(carried.0, 7, "water in sto-3g");
    let paths = dims("paths.toml", "sets/orbital.json", "sets/fitting.json");
    assert_eq!(paths, carried);
}

/// `[eri] aux_basis = "acCD"` beside cc-pVDZ read by relative path is the
/// set setup generates, never a file: a garbage file named `acCD` beside
/// the config is not read, and the aux basis setup places is the committed
/// cc-pVDZ-acCD-6-6's, shell for shell, unnamed. The bar, one run: each
/// exponent within 1e-12 relative of the committed one's, and each
/// contracted function within 1e-8 of the committed one in the Coulomb norm
/// (`fb_stamps::accd::coulomb_distance`), the bar
/// `every_committed_set_is_the_generator_at_its_defaults` holds every
/// element of the seven carried sets to, by #2140's analysis. On the machine
/// that wrote the set the two are the same bytes; elsewhere the libm's
/// rounding moves them, and the ill-conditioned contraction moves a
/// coefficient by more than its function (2e-9 relative in O's first s on
/// aarch64, #2373), so coefficients are not compared one by one.
#[test]
fn accd_is_generated_from_a_path_read_basis_and_never_read_as_a_path() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../data");
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("accd");
    std::fs::create_dir_all(dir.join("sets")).unwrap();
    std::fs::copy(common::geometry("h2o.xyz"), dir.join("h2o.xyz")).unwrap();
    std::fs::copy(
        root.join("basis/cc-pVDZ.json"),
        dir.join("sets/orbital.json"),
    )
    .unwrap();
    std::fs::write(dir.join("acCD"), "not a basis").unwrap();
    let path = dir.join("accd.toml");
    std::fs::write(
        &path,
        "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"sets/orbital.json\"\n\
         [eri]\naux_basis = \"acCD\"\n",
    )
    .unwrap();
    let config = fb_steps::Config::read(&path).unwrap();
    assert_eq!(
        config.options::<EriStep>().aux_basis.as_deref(),
        Some("acCD"),
        "passed on, not joined"
    );
    let bus = MainBus::setup(config, Backing::Dry).expect("acCD is generated");
    let aux = bus.shared().aux.as_ref().unwrap();
    assert_eq!(aux.name(), "", "a generated set is unnamed");
    let committed = fb_io::basis::resolve_aux_basis("cc-pvdz-acCD-6-6")
        .unwrap()
        .primitive_normalized()
        .place(&bus.shared().molecule)
        .unwrap();
    assert_eq!(aux.nshells(), committed.nshells(), "shell count");
    let mut worst: f64 = 0.0;
    for (k, (mine, theirs)) in aux.shells().iter().zip(committed.shells()).enumerate() {
        assert_eq!(
            mine.angular_momentum(),
            theirs.angular_momentum(),
            "shell {k}: l"
        );
        assert_eq!(mine.center(), theirs.center(), "shell {k}: centre");
        assert_eq!(
            mine.nprimitives(),
            theirs.nprimitives(),
            "shell {k}: primitives"
        );
        for (p, q) in mine.primitives().iter().zip(theirs.primitives()) {
            assert!(
                (p.exponent - q.exponent).abs() <= 1e-12 * q.exponent,
                "shell {k}: exponent {:e} against {:e}",
                p.exponent,
                q.exponent
            );
        }
        let distance = coulomb_distance(&over_normalized(mine), &over_normalized(theirs));
        worst = worst.max(distance);
        assert!(
            distance <= 1e-8,
            "shell {k}: Coulomb-norm difference {distance:e}"
        );
    }
    println!("water, acCD against cc-pVDZ-acCD-6-6: largest Coulomb-norm difference {worst:.1e}");
}

/// `shell`'s contraction over normalized primitives, as a basis file gives
/// it: each coefficient over its primitive's `primitive_normalized` scale.
fn over_normalized(shell: &Shell) -> ShellStamp {
    let l = shell.angular_momentum();
    let (exponents, coefficients): (Vec<f64>, Vec<f64>) = shell
        .primitives()
        .iter()
        .map(|p| {
            let scale = ShellStamp::zipped(l, &[p.exponent], &[1.0]).primitive_normalized();
            (
                p.exponent,
                p.coefficient / scale.primitives()[0].coefficient,
            )
        })
        .unzip();
    ShellStamp::zipped(l, &exponents, &coefficients)
}

/// The SCF's scratch, dry, as its layout places it: the closed shell's
/// tenants, then an open shell's after them at `m` singly occupied
/// orbitals; syevd's work buffer zero.
fn scf_scratch(n: usize, cap: usize, m: Option<usize>) -> (u64, u64) {
    let (mut dev, mut pin) = (Layout::new(), Layout::new());
    for _ in 0..8 {
        let _ = dev.span::<f64>(n * n);
    }
    let _ = (dev.span::<f64>(2), dev.span::<i32>(1));
    let _ = (dev.span::<f64>(n * n * cap), dev.span::<f64>(n * n * cap));
    let _ = (dev.span::<f64>(cap * cap), dev.span::<f64>(cap));
    let _ = (dev.span::<i32>(1), dev.span::<f64>(0));
    let _ = (pin.span::<f64>(2), pin.span::<i32>(1), pin.span::<i32>(1));
    let _ = (pin.span::<f64>(n * n), pin.span::<f64>(n));
    let _ = (pin.span::<f64>(n * n), pin.span::<f64>(n));
    if let Some(m) = m {
        // Fa, Fb, Da, Db, the second density's J and K, the identity.
        for _ in 0..7 {
            let _ = dev.span::<f64>(n * n);
        }
        let _ = (dev.span::<f64>(n * m), dev.span::<f64>(n * m));
        let _ = (
            dev.span::<f64>(m * m),
            dev.span::<f64>(m),
            dev.span::<i32>(1),
        );
        let _ = (pin.span::<f64>(n * n), pin.span::<i32>(1));
        // The Fock matrix's host end: the SCF writes its files by default.
        let _ = pin.span::<f64>(n * n);
    }
    (aligned(dev.bytes()), aligned(pin.bytes()))
}

/// The dry budget of an open shell is exact: the SCF scratch of the
/// water cation's doublet and of its dication's triplet is the closed
/// shell's layout with the open shell's tenants after it, and its outputs
/// add the effective Fock matrix; the neutral water's is the closed
/// shell's alone.
#[test]
fn an_open_shells_dry_budget_is_exact() {
    for (charge, multiplicity, m) in [(0, 1, None), (1, 2, Some(1)), (2, 3, Some(2))] {
        let text = format!(
            "[molecule]\nxyz = \"h2o.xyz\"\ncharge = {charge}\nmultiplicity = {multiplicity}\n\
             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n"
        );
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
        let config = fb_steps::Config::parse(&text, &dir).unwrap();
        let plan = plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap();
        plan.budget(&Executor::new(2)).unwrap();
        let n = plan.bus().shared().dims.n_ao;
        let ledger = plan.bus().ledger();
        let region = |kind: Kind| {
            ledger
                .regions()
                .iter()
                .find(|r| r.gpu == 0 && r.kind == kind && r.step == "scf")
                .map(|r| r.bytes)
        };
        let (device, pinned) = scf_scratch(n, 8, m);
        assert_eq!(region(Kind::Device), Some(device), "charge {charge}");
        assert_eq!(region(Kind::Pinned), Some(pinned), "charge {charge}");
        assert_eq!(
            plan.output(ScfStep).fock().is_some(),
            m.is_some(),
            "charge {charge}: the effective Fock matrix"
        );
        assert!(ledger.table().starts_with("memory budget: accepted"));
    }
}

/// A multiplicity the electron count cannot have, and an unknown key, are
/// each refused `InvalidConfig` naming the file and the line.
#[test]
fn an_impossible_multiplicity_and_an_unknown_key_name_the_file_and_line() {
    for (name, text, line) in [
        (
            "h2o_triplet_cation.toml",
            "[molecule]\nxyz = \"@data/h2o.xyz\"\ncharge = 1\nmultiplicity = 3\n\
             [basis]\nname = \"cc-pvdz\"\n",
            4,
        ),
        (
            "h2o_cation_singlet.toml",
            "[basis]\nname = \"cc-pvdz\"\n[molecule]\nxyz = \"@data/h2o.xyz\"\ncharge = 1\n",
            5,
        ),
        (
            "h2o_neutral_doublet.toml",
            "[basis]\nname = \"cc-pvdz\"\n\n[molecule]\nxyz = \"@data/h2o.xyz\"\n\
             multiplicity = 2\n",
            6,
        ),
    ] {
        let (path, config) = read_config(name, text);
        let Err(error) = MainBus::setup(config.unwrap(), Backing::Dry) else {
            panic!("{name}: an impossible multiplicity");
        };
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{}", error.message);
        let at = format!("{}:{line}: [molecule] multiplicity = ", path.display());
        assert!(error.message.starts_with(&at), "{name}: {}", error.message);
        assert!(
            error.message.contains("is impossible for"),
            "{}",
            error.message
        );
    }
    let text = "[molecule]\nxyz = \"@data/h2o.xyz\"\nspin = 2\n[basis]\nname = \"cc-pvdz\"\n";
    let (path, config) = read_config("h2o_spin.toml", text);
    let error = config.unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidConfig);
    let at = format!("{}:3: unknown field `spin`", path.display());
    assert!(error.message.starts_with(&at), "{}", error.message);
}

/// Setup refuses a value of `[eri]`, `[scf]`, `[scf.localization]` or
/// `[hessian]` out of range, each refusal naming the file and its table's
/// line, whatever line the key is on; and `[metric] write` beside the
/// conventional mode, whose metric holds nothing, naming `[eri]`'s line.
/// The rows past the first three each alone catch a check dropped from
/// setup: a localization of no sweep, a negative localization tolerance, a
/// CPHF of no iteration, and a conventional run asked to write a metric
/// file it never fills, each set up rather than refused.
#[test]
fn an_optional_tables_refusal_names_the_file_and_the_tables_line() {
    let water = "[molecule]\nxyz = \"@data/h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n";
    let eri = "[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
    for (name, tables, line, kind, needle) in [
        (
            "eri_ring.toml",
            format!("{eri}ring = 3\n"),
            5,
            ErrorKind::InvalidConfig,
            "[eri] ring = 3",
        ),
        (
            "scf_iterations.toml",
            format!("{eri}[scf]\n\nmax_iterations = 0\n"),
            7,
            ErrorKind::InvalidConfig,
            "[scf] max_iterations is at least 1",
        ),
        (
            "localization_exponent.toml",
            format!("{eri}[scf]\n[scf.localization]\nmax_sweeps = 9\nexponent = 3\n"),
            8,
            ErrorKind::InvalidConfig,
            "[scf.localization] exponent is 3",
        ),
        (
            "localization_sweeps.toml",
            format!("{eri}[scf]\n[scf.localization]\nmax_sweeps = 0\n"),
            8,
            ErrorKind::InvalidConfig,
            "[scf.localization] max_sweeps is at least 1",
        ),
        (
            "localization_tolerance.toml",
            format!("{eri}[scf]\n[scf.localization]\nfunctional_tolerance = -1e-8\n"),
            8,
            ErrorKind::InvalidConfig,
            "[scf.localization] functional_tolerance and rotation_gain_threshold",
        ),
        (
            "hessian_iterations.toml",
            format!("{eri}[scf]\n[scf.response]\nmax_iterations = 0\n[hessian]\n"),
            8,
            ErrorKind::InvalidConfig,
            "[scf.response] max_iterations is at least 1",
        ),
        (
            "metric_conventional.toml",
            "[eri]\nmode = \"conventional\"\n[scf]\n[metric]\nwrite = true\n".to_owned(),
            5,
            ErrorKind::InvalidConfig,
            "[metric] load or write beside [eri] mode = \"conventional\"",
        ),
    ] {
        let (path, config) = read_config(name, &format!("{water}{tables}"));
        let Err(error) = MainBus::setup(config.unwrap(), Backing::Dry) else {
            panic!("{name}: refused");
        };
        assert_eq!(error.kind, kind, "{name}: {}", error.message);
        let at = format!("{}:{line}: {needle}", path.display());
        assert!(error.message.starts_with(&at), "{name}: {}", error.message);
    }
}

/// A closed-shell ion, water's dication, is budgeted exactly as the
/// neutral: its dimensions differ in the occupations alone, and no step's
/// budget reads them but for whether the shell is open, so the table is
/// the same text, but for the host's available memory read at setup.
#[test]
fn a_closed_shell_ions_dry_budget_is_the_neutrals() {
    let budget = |charge: i32| {
        let text = format!(
            "[molecule]\nxyz = \"h2o.xyz\"\ncharge = {charge}\n[basis]\nname = \"cc-pvdz\"\n\
             [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n"
        );
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
        let config = fb_steps::Config::parse(&text, &dir).unwrap();
        let plan = plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap();
        plan.budget(&Executor::new(2)).unwrap();
        let dims = plan.bus().shared().dims.clone();
        // The host's line reads its available memory at setup, which
        // moves between the two runs on a shared machine.
        let table: Vec<String> = plan
            .bus()
            .ledger()
            .table()
            .lines()
            .filter(|l| !l.starts_with("host: "))
            .map(str::to_owned)
            .collect();
        (dims, table)
    };
    let (neutral, neutral_table) = budget(0);
    let (ion, ion_table) = budget(2);
    assert_eq!((neutral.n_alpha, neutral.n_beta), (5, 5));
    assert_eq!((ion.n_alpha, ion.n_beta), (4, 4));
    let occupied_as_the_neutral = fb_steps::Dims {
        n_alpha: 5,
        n_beta: 5,
        ..ion
    };
    assert_eq!(occupied_as_the_neutral, neutral);
    assert_eq!(ion_table, neutral_table);
}

/// The chain to the SCF and the `densities` and `one_electron_gradient`
/// steps after it, the SCF's, alone of `"gradient"`'s DAG, over water at
/// `charge` and `multiplicity`, set up dry.
fn one_electron_gradient_plan(charge: i32, multiplicity: i32) -> fb_core_gpu::flow::Plan<MainBus> {
    let text = format!(
        "[molecule]\nxyz = \"h2o.xyz\"\ncharge = {charge}\nmultiplicity = {multiplicity}\n\
         [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n"
    );
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
    let config = fb_steps::Config::parse(&text, &dir).unwrap();
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(Densities::<Scf>(PhantomData))
        .add(OneElectronGradient::<Scf>(PhantomData));
    dag.build(MainBus::setup(config, Backing::Dry).unwrap())
        .unwrap()
}

/// The SCF's `one_electron_gradient` step, dry: a host step with no
/// scratch, reading `densities`, a gpu0 step whose one scratch region is
/// D's and W's `n_ao²` doubles each, their staging, pinned beside gpu0,
/// and none on the device; an open shell refused `Unsupported` in the
/// SCF's `densities`' `mem_budget`, naming the step.
#[test]
fn the_one_electron_gradient_is_a_host_step_and_densities_stages_d_and_w() {
    let plan = one_electron_gradient_plan(0, 1);
    let shared = plan.bus().shared();
    assert_eq!(
        <OneElectronGradient<Scf> as Step<MainBus>>::placement(shared),
        Placement::Host
    );
    assert_eq!(
        <Densities<Scf> as Step<MainBus>>::placement(shared),
        Placement::Gpu0
    );
    plan.budget(&Executor::new(2)).unwrap();
    let n = plan.bus().shared().dims.n_ao;
    let mut staging = Layout::new();
    staging.span::<f64>(n * n);
    staging.span::<f64>(n * n);
    let regions = |step: &str| -> Vec<_> {
        (plan.bus().ledger().regions().into_iter())
            .filter(|r| r.step == step)
            .map(|r| (r.gpu, r.kind, r.bytes))
            .collect()
    };
    assert_eq!(regions("one_electron_gradient"), []);
    assert_eq!(
        regions("densities"),
        [(0, Kind::Pinned, aligned(staging.bytes()))]
    );

    let error = one_electron_gradient_plan(1, 2)
        .budget(&Executor::new(2))
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported, "{}", error.message);
    assert!(error.message.contains("densities"), "{}", error.message);
}

/// `[scf]` with `[gradient]` over water at `multiplicity`, with the
/// TOML `extra` appended, read from a file named `name`.
fn gradient_config(
    name: &str,
    multiplicity: i32,
    extra: &str,
) -> (
    std::path::PathBuf,
    fb_core::error_handling::Result<fb_steps::Config>,
) {
    let charge = i32::from(multiplicity == 2);
    // The request after `extra`, but a table `extra` spells.
    let request: String = ["[scf]\n", "[gradient]\n"]
        .into_iter()
        .filter(|h| !extra.contains(h))
        .collect();
    read_config(
        name,
        &format!(
            "[molecule]\nxyz = \"@data/h2o.xyz\"\ncharge = {charge}\n\
             multiplicity = {multiplicity}\n[basis]\nname = \"cc-pvdz\"\n\
             [eri]\naux_basis = \"cc-pvdz-jkfit\"\n{extra}{request}"
        ),
    )
}

/// `[scf]` with `[gradient]`, dry: the chain to the SCF and the three
/// gradient steps after it, `[scf]` and `[eri]` at the defaults `"rhf"`
/// gives them, `[gradient]` filled at its own; `df_gradient`'s scratch
/// the manager's `gradient_scratch` on every GPU (here one), and `gradient` a host step
/// with none; `mo_store`, which `df_gradient` reads, planned with no region
/// (`docs/gradient.md`, "Steps").
#[test]
fn the_gradient_calculation_is_the_chain_then_three_steps() {
    let (_, config) = gradient_config("h2o_gradient.toml", 1, "");
    let config = config.unwrap();
    let gradient = config.options::<fb_steps::Gradient<fb_steps::Scf>>();
    assert!(!gradient.terms);
    let eri = config.options::<EriStep>();
    assert_eq!((eri.mem_per_gpu, eri.ring), (None, 2));
    assert_eq!(eri.schwarz_threshold, 1e-12);
    let scf = config.options::<ScfStep>();
    assert_eq!((scf.max_iterations, scf.commutator_tolerance), (100, 1e-7));
    let plan = plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap();
    let edges = plan.edges();
    let steps: Vec<_> = edges.iter().map(|(name, _)| *name).collect();
    for step in [
        "scf",
        "densities",
        "one_electron_gradient",
        "df_gradient",
        "gradient",
    ] {
        assert!(steps.contains(&step), "{step} in {steps:?}");
    }
    // `df_gradient` reads `mo_store` optionally, and a gradient alone does
    // not plan it: no edge, and pass one runs.
    let reads = |step: &str| {
        edges
            .iter()
            .find(|(name, _)| *name == step)
            .unwrap()
            .1
            .clone()
    };
    assert_eq!(reads("df_gradient"), ["eri", "scf"]);
    assert!(!steps.contains(&"mo_store"), "{steps:?}");
    // Nor `hessian_shell`, which the gradient's two host steps read
    // optionally: they contract their own integrals.
    assert!(!steps.contains(&"hessian_shell"), "{steps:?}");
    assert_eq!(reads("densities"), ["scf"]);
    assert_eq!(reads("one_electron_gradient"), ["densities"]);
    assert_eq!(
        reads("gradient"),
        ["scf", "one_electron_gradient", "df_gradient"]
    );
    assert!(!steps.contains(&"localization"), "{steps:?}");
    let shared = plan.bus().shared();
    assert_eq!(
        <Gradient<Scf> as Step<MainBus>>::placement(shared),
        Placement::Host
    );
    plan.budget(&Executor::new(2)).unwrap();
    let dims = &plan.bus().shared().dims;
    let (device, pinned) = EriManager::gradient_scratch(&dims.eri, dims.n_atom);
    let regions = |step: &str| -> Vec<_> {
        plan.bus()
            .ledger()
            .regions()
            .into_iter()
            .filter(|r| r.step == step)
            .map(|r| (r.gpu, r.kind, r.bytes))
            .collect()
    };
    assert_eq!(
        regions("df_gradient"),
        [
            (0, Kind::Device, aligned(device)),
            (0, Kind::Pinned, aligned(pinned))
        ]
    );
    assert_eq!(regions("gradient"), []);
}

/// The gradient's refusals, each naming the file and the line: an open
/// shell `Unsupported` in setup, at `[molecule]`'s spin line, before
/// anything is allocated, and an unknown `[gradient]` key `InvalidConfig`
/// as it is read.
#[test]
fn an_open_shell_and_an_unknown_gradient_key_are_refused() {
    let (path, config) = gradient_config("h2o_cation_gradient.toml", 2, "");
    let Err(error) = MainBus::setup(config.unwrap(), Backing::Dry) else {
        panic!("an open shell's gradient");
    };
    assert_eq!(error.kind, ErrorKind::Unsupported, "{}", error.message);
    let at = format!(
        "{}:4: [gradient]: scf at multiplicity = 2 has no gradient (implemented by: scf at \
         multiplicity = 1)",
        path.display()
    );
    assert!(error.message.starts_with(&at), "{}", error.message);

    let (path, config) = gradient_config(
        "h2o_gradient_key.toml",
        1,
        "[gradient]\nterms = true\nfused = 1\n",
    );
    let error = config.unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidConfig);
    let at = format!("{}:11: unknown field `fused`", path.display());
    assert!(error.message.starts_with(&at), "{}", error.message);
}

/// A gradient plan whose ERI buffer holds no gradient batch of one aux
/// shell, refused by the dry plan (`--budget-only`'s path) when
/// `df_gradient` is budgeted, `Unsupported` naming `[eri] mem_per_gpu`
/// and its value, before anything runs: water at a ring of one and the
/// least limit, which holds the SCF, whose plan the same `[eri]` budgets.
#[test]
fn a_gradient_buffer_with_no_one_shell_batch_is_refused_when_budgeted() {
    let (_, config) = gradient_config("h2o_gradient_dims.toml", 1, "");
    let dims = MainBus::setup(config.unwrap(), Backing::Dry)
        .unwrap()
        .shared()
        .dims
        .clone();
    let least = EriStep::least_mem_per_gpu(&dims, 1);
    let eri = format!("mem_per_gpu = {least}\nring = 1\n");

    let (_, config) = gradient_config("h2o_gradient_least.toml", 1, &eri);
    let Err(error) = fb_steps::run(config.unwrap(), Backing::Dry) else {
        panic!("a gradient plan at {least} bytes, whose buffer holds no gradient batch");
    };
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    let text = error.to_string();
    assert!(
        text.contains(&format!("[eri] mem_per_gpu = {least}: no gradient batch"))
            && text.contains("df_gradient"),
        "{text}"
    );

    let (_, config) = read_config(
        "h2o_rhf_least.toml",
        &format!(
            "[scf]\n[molecule]\nxyz = \"@data/h2o.xyz\"\n[basis]\n\
             name = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n{eri}"
        ),
    );
    fb_steps::run(config.unwrap(), Backing::Dry).expect("the SCF's plan at the same [eri]");
}

/// A gradient or a Hessian reaches as far as the energy: ZnH2 in cc-pVTZ,
/// whose Zn has a g shell, over def2-universal-JKFIT, and in cc-pVDZ over
/// `def2-universal-jkfit-l8.json`, whose Zn has an aux shell of l = 8, are
/// planned by the dry run. Past the derivative kernels' momenta it is
/// refused before anything runs, `Unsupported` naming the momentum: the same
/// aux set with that shell raised to l = 9, written beside the configs,
/// whose energy's plan is still accepted (its kernels refuse it at launch).
#[test]
fn a_derivative_past_its_kernels_momenta_is_refused_when_planned() {
    let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let l8 = data.join("def2-universal-jkfit-l8.json");
    let mut doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&l8).unwrap()).unwrap();
    let zinc = doc["elements"]["30"]["electron_shells"]
        .as_array_mut()
        .unwrap();
    let top = &mut zinc.last_mut().unwrap()["angular_momentum"][0];
    assert_eq!(top.as_u64(), Some(8), "l8's top shell");
    *top = 9.into();
    let l9 = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("def2-universal-jkfit-l9.json");
    std::fs::write(&l9, serde_json::to_string(&doc).unwrap()).unwrap();
    let body = |basis: &str, aux: &str| {
        format!(
            "[molecule]\nxyz = \"@data/znh2.xyz\"\n[basis]\nname = \"{basis}\"\n\
             [eri]\naux_basis = \"{aux}\"\n"
        )
    };
    for (basis, aux) in [
        ("cc-pvtz", "def2-universal-jkfit".to_owned()),
        ("cc-pvdz", l8.display().to_string()),
    ] {
        for calculation in ["gradient", "hessian"] {
            let (_, config) = read_config(
                &format!("znh2_{basis}_{calculation}.toml"),
                &format!("{}[scf]\n[{calculation}]\n", body(basis, &aux)),
            );
            fb_steps::run(config.unwrap(), Backing::Dry)
                .unwrap_or_else(|e| panic!("{basis}, {calculation}: {e}"));
        }
    }
    let past = body("cc-pvdz", &l9.display().to_string());
    for calculation in ["gradient", "hessian"] {
        let (_, config) = read_config(
            &format!("znh2_l9_{calculation}.toml"),
            &format!("{past}[scf]\n[{calculation}]\n"),
        );
        let Err(error) = fb_steps::run(config.unwrap(), Backing::Dry) else {
            panic!("a {calculation} plan past the derivative kernels");
        };
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
        assert!(
            error
                .to_string()
                .contains("aux shells up to l = 8, and the aux basis has one of l = 9"),
            "{calculation}: {error}"
        );
    }
    let (_, config) = read_config("znh2_l9_rhf.toml", &format!("{past}[scf]\n"));
    fb_steps::run(config.unwrap(), Backing::Dry).expect("the energy's plan");
}

/// The localization's scratch at `n` AOs, `n_atom` atoms and blocks of
/// `widths` orbitals, `(device, pinned)` bytes: each block's in turn,
/// `S C`, the population tensor and its pong, U and its pong, the angles,
/// the offsets, the schedule, `diag(ε) U`, `[L, G]` and `C U` on the
/// device; the offsets, the schedule, `[L, G]`, `C U` and the order
/// pinned. C and ε are the SCF's on gpu0, read in place.
fn localization_scratch(n: usize, n_atom: usize, widths: &[usize]) -> (u64, u64) {
    let (mut dev, mut pin) = (Layout::new(), Layout::new());
    for &m in widths {
        block_scratch(&mut dev, &mut pin, n, n_atom, m);
    }
    (aligned(dev.bytes()), aligned(pin.bytes()))
}

/// One block's tenants of [`localization_scratch`].
fn block_scratch(dev: &mut Layout, pin: &mut Layout, n: usize, n_atom: usize, m: usize) {
    let (nm, m2, tensor) = (n * m, m * m, n_atom * m * m);
    let pad = m + m % 2;
    let schedule = (pad - 1) * pad;
    let _ = (
        dev.span::<f64>(nm),
        dev.span::<f64>(tensor),
        dev.span::<f64>(tensor),
    );
    let _ = (dev.span::<f64>(m2), dev.span::<f64>(m2));
    let _ = (dev.span::<f64>(m), dev.span::<f64>(m), dev.span::<i32>(m));
    let _ = (dev.span::<i32>(n_atom + 1), dev.span::<i32>(schedule));
    let _ = (
        dev.span::<f64>(m2),
        dev.span::<f64>(1 + m2),
        dev.span::<f64>(nm),
    );
    let _ = (pin.span::<i32>(n_atom + 1), pin.span::<i32>(schedule));
    let _ = (
        pin.span::<f64>(1 + m2),
        pin.span::<f64>(nm),
        pin.span::<i32>(m),
    );
}

/// A `"localization"` run's dry budget is exact, its arrays sized by the
/// occupied blocks: water's five doubly occupied orbitals and its
/// dication's four, each step's scratch the formula's, `C_local`
/// `n_ao × n_beta` and its `n_beta` orbital energies on the host under
/// `write = false` (a writing step holds every column, the Molden file's
/// virtuals among them); and every other step's region
/// the same for the two, since only the localization's budget reads more
/// of the occupations than whether the shell is open
/// (`docs/programming_model.md`, "The MainBus and its steps"). The water
/// cation's doublet is budgeted as its two blocks, four doubly occupied
/// columns then one singly, one after the other, and `C_local` as
/// `n_ao × n_alpha`.
#[test]
fn a_localizations_dry_budget_is_exact_in_the_occupied_block() {
    let budget = |charge: i32, multiplicity: i32| {
        let text = format!(
            "[molecule]\nxyz = \"h2o.xyz\"\ncharge = {charge}\nmultiplicity = {multiplicity}\n\
             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n\
             [scf.localization]\nwrite = false\n"
        );
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
        let config = fb_steps::Config::parse(&text, &dir).unwrap();
        let plan = plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap();
        let budgeted = plan.budget(&Executor::new(2));
        (plan, budgeted)
    };
    let mut regions = Vec::new();
    let mut heap = Vec::new();
    for (charge, m) in [(0, 5), (2, 4)] {
        let (plan, budgeted) = budget(charge, 1);
        budgeted.unwrap();
        let dims = plan.bus().shared().dims.clone();
        assert_eq!((dims.n_atom, dims.n_beta), (3, m), "charge {charge}");
        let ledger = plan.bus().ledger();
        let region = |kind: Kind| {
            ledger
                .regions()
                .iter()
                .find(|r| r.gpu == 0 && r.kind == kind && r.step == "localization")
                .map(|r| r.bytes)
        };
        let (device, pinned) = localization_scratch(dims.n_ao, dims.n_atom, &[m]);
        assert_eq!(region(Kind::Device), Some(device), "charge {charge}");
        assert_eq!(region(Kind::Pinned), Some(pinned), "charge {charge}");
        assert_eq!(ledger.allocations(), 0, "a dry budget allocates nothing");
        assert!(ledger.table().starts_with("memory budget: accepted"));
        let mut others: Vec<(&str, Kind, u64)> = ledger
            .regions()
            .iter()
            .filter(|r| r.step != "localization")
            .map(|r| (r.step, r.kind, r.bytes))
            .collect();
        others.sort_by_key(|r| (r.0, r.2));
        regions.push(others);
        heap.push((ledger.heap_total(), dims.n_ao));
    }
    assert_eq!(regions[0], regions[1], "the other steps' scratch");
    // C_local's host copy, n_ao × n_beta, and its columns' ⟨i|F|i⟩, n_beta,
    // the one heap difference: a column and a double.
    assert_eq!(heap[0].0 - heap[1].0, (heap[0].1 * 8 + 8) as u64);

    let (plan, budgeted) = budget(1, 2);
    budgeted.unwrap();
    let dims = plan.bus().shared().dims.clone();
    assert_eq!((dims.n_alpha, dims.n_beta), (5, 4));
    let ledger = plan.bus().ledger();
    let region = |kind: Kind| {
        ledger
            .regions()
            .iter()
            .find(|r| r.gpu == 0 && r.kind == kind && r.step == "localization")
            .map(|r| r.bytes)
    };
    let (device, pinned) = localization_scratch(dims.n_ao, dims.n_atom, &[4, 1]);
    assert_eq!(region(Kind::Device), Some(device), "the cation");
    assert_eq!(region(Kind::Pinned), Some(pinned), "the cation");
    let local = plan.output(fb_steps::LocalizationStep);
    assert_eq!(local.n_cols(), 5);
}

/// A bus of one step that allocates `BYTES` on the plain heap in its body.
struct HeapBus {
    ledger: Ledger,
    locks: Locks,
    out: Slot<usize>,
}

impl Bus for HeapBus {
    type Shared = ();
    fn shared(&self) -> &() {
        &()
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
}

#[derive(Clone, Copy)]
struct Heap<const BYTES: usize>;

impl<const BYTES: usize> Step<HeapBus> for Heap<BYTES> {
    const NAME: &'static str = "heap_in_run";
    type Output = usize;
    type Reads = ();
    type Request = ();
    fn slot(bus: &HeapBus) -> &Slot<usize> {
        &bus.out
    }
    fn mem_budget(_: &(), _: &Budget<'_>) -> Result<usize> {
        Ok(0)
    }
    #[allow(
        clippy::disallowed_macros,
        reason = "the record's own test: a run that allocates on the plain heap"
    )]
    fn compute(
        out: &mut usize,
        _: &View<'_, HeapBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        *out = std::hint::black_box(vec![1u8; BYTES]).len();
        Ok(())
    }
    fn load(
        _: &mut Self::Output,
        _: &View<'_, HeapBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, HeapBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// `Heap<BYTES>` budgeted and executed once on a host-backed plan.
#[allow(
    clippy::disallowed_macros,
    reason = "a test's ledger, one cap and one device, outside any step's body"
)]
fn execute_heap<const BYTES: usize>() -> (Result<()>, Arc<HeapBus>) {
    let cap = Cap {
        written: None,
        used: 1 << 30,
        reading: None,
    };
    let bus = Arc::new(HeapBus {
        ledger: Ledger::new(
            Caps {
                device: vec![cap],
                host: cap,
            },
            Backing::Host,
            vec![0],
            false,
        ),
        locks: Locks::new(&[]),
        out: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(Heap::<BYTES>);
    let plan = dag.build(Arc::clone(&bus)).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    (plan.execute(&executor).map(drop), bus)
}

/// A step whose body makes one 2 MiB allocation on the plain heap fails
/// the execute, named; one at the threshold itself, 1 MiB, runs, and the
/// table's unbudgeted row then has the execute's peak heap growth, at
/// least that allocation. The bar is exact, not a margin: the growth is
/// the largest rise of the heap above the least it was before that
/// rise, and an allocation's rise is taken from the heap's size just
/// before it, so it is never under that allocation's size, whatever the
/// other tests of this binary allocate or free meanwhile.
#[test]
fn a_step_allocating_2_mib_on_the_heap_in_run_fails_named() {
    let (ran, _) = execute_heap::<{ 2 << 20 }>();
    let error = ran.expect_err("a 2 MiB allocation in run");
    assert_eq!(error.kind, ErrorKind::InvalidConfig);
    assert!(
        error.message.starts_with(
            "step 'heap_in_run' made one allocation of 2.00 MiB on the plain heap in its body \
             or its write, past the allocation record's 1.00 MiB"
        ),
        "{}",
        error.message
    );

    let (ran, bus) = execute_heap::<RECORD_THRESHOLD>();
    ran.unwrap();
    let grown = bus.ledger().heap_growth().expect("the record is installed");
    assert!(grown >= RECORD_THRESHOLD as u64, "{grown}");
    assert!(
        bus.ledger()
            .table()
            .contains("heap, unbudgeted: the last execute's peak growth"),
        "{}",
        bus.ledger().table()
    );
}

/// `xyz`'s four host steps in cc-pVDZ / cc-pVDZ-JKFIT, budgeted and
/// executed once on a host-backed plan under the allocation record: no
/// step's body makes an allocation past its threshold on the thread that
/// runs it. The record does not watch the pool's threads, so each host
/// integral is then run again in the pool into a buffer of the test's own,
/// watched on the thread that `install` runs it on, where its unshared
/// work is: none past the threshold either.
#[allow(
    clippy::disallowed_macros,
    reason = "a test's buffer for the host integrals, outside any step's body"
)]
fn host_steps_pass_the_record(xyz: &str) {
    let config = common::config(xyz, "cc-pvdz", Some("cc-pvdz-jkfit"));
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(MetricStep);
    let plan = dag
        .build(MainBus::setup(config, Backing::Host).unwrap())
        .unwrap();
    let executor = Executor::new(plan.bus().shared().config.resources.host_task_threads);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();

    let shared = plan.bus().shared();
    let (n, q) = (shared.dims.n_ao, shared.dims.eri.n_aux);
    let aux = shared.aux.as_ref().unwrap();
    let charges = fb_integrals_host::v_potential_en::point_charges(&shared.molecule);
    let mut s = vec![0.0; n * (n + 1) / 2];
    let mut m = vec![0.0; q * (q + 1) / 2];
    let ((), largest) = shared.host_pool().install(|| {
        fb_core_gpu::budget::AllocationRecord::watch(|| {
            fb_integrals_host::s_overlap::overlap_into(&shared.basis, &mut s);
            fb_integrals_host::t_kinetic::kinetic_into(&shared.basis, &mut s);
            fb_integrals_host::v_potential_en::potential_en_into(&shared.basis, &charges, &mut s);
            fb_integrals_host::df_metric::metric_into(aux, &mut m);
        })
    });
    assert_eq!(largest, None, "{xyz}: a host integral's largest allocation");
    println!(
        "{xyz}: n_ao {n}, n_aux {q}: the host steps and their integrals pass the record (packed S {:.2} MiB, (P|Q) {:.2} MiB)",
        (s.len() * 8) as f64 / f64::from(1 << 20),
        (m.len() * 8) as f64 / f64::from(1 << 20)
    );
}

/// Benzene, 114 AOs: the family's representative, its triangles under the
/// record's threshold even had they been returned.
#[test]
fn benzenes_host_steps_pass_the_allocation_record() {
    host_steps_pass_the_record("benzene.xyz");
}

/// gly10, 734 AOs and 3606 aux functions: every triangle past the
/// threshold (S's 2.06 MiB, (P|Q)'s 49.6 MiB), so a step that returned
/// one from its library would fail. Slow: the metric's host build.
#[test]
fn gly10s_host_steps_pass_the_allocation_record() {
    if fast_tests() {
        return;
    }
    host_steps_pass_the_record("gly10.xyz");
}

/// amdgpu's lines, as kernel 6.8 writes them for one render node.
fn fdinfo(id: u32, vram_kib: u64) -> String {
    format!(
        "pos:\t0\nflags:\t02100002\nmnt_id:\t26\nino:\t1033\ndrm-driver:\tamdgpu\n\
         drm-pdev:\t0000:03:00.0\ndrm-client-id:\t{id}\npasid:\t32790\n\
         drm-memory-vram:\t{vram_kib} KiB\ndrm-memory-gtt: \t2048 KiB\n\
         drm-memory-cpu: \t0 KiB\n"
    )
}

/// Two clients summed, a client's second descriptor counted once, and
/// every other file passed over.
#[test]
fn sums_each_amdgpu_client_once() {
    let other = "pos:\t0\nflags:\t02\ndrm-driver:\tnvidia\ndrm-client-id:\t3\n".to_owned();
    let files = [
        fdinfo(7, 100),
        fdinfo(7, 100),
        fdinfo(9, 28),
        other,
        "pos:\t0\n".to_owned(),
    ];
    assert_eq!(common::amdgpu_vram(files), Some(128 << 10));
}

/// No amdgpu file: no reading, not zero.
#[test]
fn no_amdgpu_file_is_none() {
    assert_eq!(common::amdgpu_vram(["pos:\t0\n".to_owned()]), None);
}

/// Each unit, and a bare count.
#[test]
fn drm_memory_units() {
    assert_eq!(common::bytes_of("5"), 5);
    assert_eq!(common::bytes_of("5 KiB"), 5 << 10);
    assert_eq!(common::bytes_of("5 MiB"), 5 << 20);
    assert_eq!(common::bytes_of("5 GiB"), 5 << 30);
}

/// The chain to the SCF and the `one_electron_hessian` step after it,
/// the step alone of `"hessian"`'s DAG, over water at `charge` and
/// `multiplicity`, set up dry.
fn one_electron_hessian_plan(charge: i32, multiplicity: i32) -> fb_core_gpu::flow::Plan<MainBus> {
    let text = format!(
        "[molecule]\nxyz = \"h2o.xyz\"\ncharge = {charge}\nmultiplicity = {multiplicity}\n\
         [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n"
    );
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
    let config = fb_steps::Config::parse(&text, &dir).unwrap();
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(HessianShellStep)
        .add(Densities::<Scf>(PhantomData))
        .add(OneElectronHessian::<Scf>(PhantomData));
    dag.build(MainBus::setup(config, Backing::Dry).unwrap())
        .unwrap()
}

/// The `one_electron_hessian` step, dry: a host step with no scratch,
/// `densities`' D and W read in place of W's pinned `n_ao²`; an open
/// shell refused `Unsupported` in `densities`' `mem_budget`, which it
/// reads.
#[test]
fn the_one_electron_hessian_is_a_host_step_with_no_scratch() {
    let plan = one_electron_hessian_plan(0, 1);
    let shared = plan.bus().shared();
    assert_eq!(
        <OneElectronHessian<Scf> as Step<MainBus>>::placement(shared),
        Placement::Host
    );
    plan.budget(&Executor::new(2)).unwrap();
    let regions: Vec<_> = plan
        .bus()
        .ledger()
        .regions()
        .into_iter()
        .filter(|r| r.step == "one_electron_hessian")
        .map(|r| (r.gpu, r.kind, r.bytes))
        .collect();
    assert_eq!(regions, []);

    let error = one_electron_hessian_plan(1, 2)
        .budget(&Executor::new(2))
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported, "{}", error.message);
    assert!(error.message.contains("densities"), "{}", error.message);
}

/// The `hessian_shell` step alone over `xyz` in cc-pVDZ at `extra`'s
/// resources, set up dry: it reads nothing.
fn hessian_shell_plan(xyz: &str, extra: &str) -> fb_core_gpu::flow::Plan<MainBus> {
    let text = format!("[molecule]\nxyz = \"{xyz}\"\n[basis]\nname = \"cc-pvdz\"\n{extra}");
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
    let config = fb_steps::Config::parse(&text, &dir).unwrap();
    let mut dag = Dag::new();
    dag.add(HessianShellStep);
    dag.build(MainBus::setup(config, Backing::Dry).unwrap())
        .unwrap()
}

/// The `hessian_shell` step, dry: a host step with no scratch, its store
/// on the heap, S's and T's `invariant_len` doubles each and V's
/// `potential_len`, then their first derivatives' `first_len` each and
/// `potential_first_len`, the lengths setup counted ([`fb_steps::Dims`])
/// those of the layout at the run's threshold, and with `[eri]` `M¹`'s
/// `metric_first_len` over its aux basis, none without; benzene's under a
/// cap its first derivatives fit, they alone on the heap (the path past
/// the host cap), under a 1 MiB cap nothing on the heap, `M¹` alone with
/// `[eri]` under a cap it fits (`hessian_response` builds S^x, T^x and
/// V^x), and under a 1 MiB cap `M¹` refused `Unsupported` in its
/// `mem_budget`, naming the step and `M¹`; and a step holding no second
/// derivative refused a `write`.
#[test]
fn the_hessian_shell_store_is_its_layouts_bytes_on_the_heap() {
    use fb_integrals_host::hessian_store::{HessianLayout, POTENTIAL_PAIR_BOUND};
    let plan = hessian_shell_plan("h2o.xyz", "");
    let shared = plan.bus().shared();
    assert_eq!(
        <HessianShellStep as Step<MainBus>>::placement(shared),
        Placement::Host
    );
    let layout = HessianLayout::new(
        &shared.basis,
        &fb_integrals_host::v_potential_en::point_charges(&shared.molecule),
        POTENTIAL_PAIR_BOUND,
    );
    let [st, v] = shared.dims.hessian_shell;
    assert_eq!([st, v], [layout.invariant_len(), layout.potential_len()]);
    assert!(st > 0 && v > 0);
    let [st1, v1, m1] = shared.dims.hessian_shell_first;
    assert_eq!(
        [st1, v1, m1],
        [layout.first_len(), layout.potential_first_len(), 0]
    );
    assert!(st1 > 0 && v1 > 0);
    plan.budget(&Executor::new(2)).unwrap();
    let ledger = plan.bus().ledger();
    assert_eq!(
        ledger.heap_total(),
        ((2 * st + v + 2 * st1 + v1) * size_of::<f64>()) as u64
    );
    assert!(ledger.regions().iter().all(|r| r.step != "hessian_shell"));

    // With [eri], M¹ by aux shell pair joins it.
    let plan = hessian_shell_plan("h2o.xyz", "[eri]\naux_basis = \"cc-pvdz-jkfit\"\n");
    let shared = plan.bus().shared();
    let m1 = fb_integrals_host::df_metric_hessian::metric_first_len(
        shared.aux.as_ref().expect("[eri]'s aux basis"),
    );
    assert_eq!(shared.dims.hessian_shell_first[2], m1);
    assert!(m1 > 0);
    plan.budget(&Executor::new(2)).unwrap();
    assert_eq!(
        plan.bus().ledger().heap_total(),
        ((2 * st + v + 2 * st1 + v1 + m1) * size_of::<f64>()) as u64
    );

    // Benzene's store, about 13 MB, past a cap its first derivatives fit:
    // they alone on the heap, the second built by one_electron_hessian.
    let plan = hessian_shell_plan("benzene.xyz", "");
    let [st, v] = plan.bus().shared().dims.hessian_shell;
    let [st1, v1, m1] = plan.bus().shared().dims.hessian_shell_first;
    let (second, first) = ((2 * st + v) * 8, (2 * st1 + v1 + m1) * 8);
    let mib = first.div_ceil(1 << 20);
    assert!(mib << 20 < first + second, "{first} and {second} bytes");
    let plan = hessian_shell_plan(
        "benzene.xyz",
        &format!("[resources]\nhost_cap_mib = {mib}\n"),
    );
    plan.budget(&Executor::new(2)).unwrap();
    assert_eq!(plan.bus().ledger().heap_total(), first as u64);
    let shell = plan.output(HessianShellStep);
    assert!(shell.overlap().is_empty() && shell.potential().is_empty());

    // Its first derivatives past a 1 MiB cap: no store, and with [eri] M¹
    // alone, the response building S^x, T^x and V^x.
    let plan = hessian_shell_plan("benzene.xyz", "[resources]\nhost_cap_mib = 1\n");
    plan.budget(&Executor::new(2)).unwrap();
    assert_eq!(plan.bus().ledger().heap_total(), 0);
    let shell = plan.output(HessianShellStep);
    assert!(shell.overlap_first().is_empty() && shell.potential_first().is_empty());
    let eri = "[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
    let m1 = hessian_shell_plan("benzene.xyz", eri)
        .bus()
        .shared()
        .dims
        .hessian_shell_first[2]
        * 8;
    assert!(m1 > 1 << 20, "M¹'s {m1} bytes");
    let mib = m1.div_ceil(1 << 20);
    assert!(mib << 20 < first + m1, "{first} and {m1} bytes");
    let plan = hessian_shell_plan(
        "benzene.xyz",
        &format!("{eri}[resources]\nhost_cap_mib = {mib}\n"),
    );
    plan.budget(&Executor::new(2)).unwrap();
    assert_eq!(plan.bus().ledger().heap_total(), m1 as u64);

    // M¹ past a 1 MiB cap.
    let error = hessian_shell_plan(
        "benzene.xyz",
        &format!("{eri}[resources]\nhost_cap_mib = 1\n"),
    )
    .budget(&Executor::new(2))
    .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported, "{}", error.message);
    assert!(
        error.message.contains("hessian_shell") && error.message.contains("M¹"),
        "{}",
        error.message
    );

    // A store not held whole has no files to write.
    let error = hessian_shell_plan(
        "benzene.xyz",
        "[eri]\naux_basis = \"cc-pvdz-jkfit\"\n[hessian]\n[hessian_shell]\n\
         one_electron_bytes = 0\nwrite = true\n",
    )
    .budget(&Executor::new(2))
    .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported, "{}", error.message);
    assert!(error.message.contains("load or write"), "{}", error.message);
}

/// `[scf]` with `[hessian]` with `[hessian_shell] one_electron_bytes = 0`,
/// dry, the path past the host cap the key forces on the water: an atom
/// a run (`HessianLayout::batches`), `hessian_shell`'s heap short of the
/// second derivatives' `2 invariant_len + potential_len` doubles and S's,
/// T's and V's first derivatives' `2 first_len + potential_first_len`,
/// `M¹` alone held (its bytes not among the difference),
/// `one_electron_hessian`'s pinned scratch the largest atom's S or V
/// run, where the whole store's plan has no scratch of it, and `hessian_response`'s batch line saying it
/// builds S^x, T^x and V^x a batch at a time, where the whole store's
/// says nothing of them.
#[test]
fn past_the_cap_one_electron_hessian_builds_the_second_derivatives_a_run_at_a_time() {
    use fb_integrals_host::hessian_store::{HessianLayout, POTENTIAL_PAIR_BOUND};
    let budgeted = |extra: &str| {
        let (_, config) = hessian_config("h2o_hessian_runs.toml", 1, extra);
        let plan = plan(MainBus::setup(config.unwrap(), Backing::Dry).unwrap()).unwrap();
        plan.budget(&Executor::new(2)).unwrap();
        plan
    };
    let whole = budgeted("");
    let runs = budgeted("[hessian_shell]\none_electron_bytes = 0\n");
    let shared = runs.bus().shared();
    let layout = HessianLayout::new(
        &shared.basis,
        &fb_integrals_host::v_potential_en::point_charges(&shared.molecule),
        POTENTIAL_PAIR_BOUND,
    );
    let natom = shared.dims.n_atom;
    assert_eq!(
        layout.batches(0),
        (0..natom).map(|a| a..a + 1).collect::<Vec<_>>()
    );
    let space = (0..natom)
        .map(|a| {
            layout
                .invariant_run(a..a + 1)
                .len()
                .max(layout.potential_run(a..a + 1).len())
        })
        .max()
        .unwrap();
    let [st, v] = shared.dims.hessian_shell;
    let [st1, v1, _] = shared.dims.hessian_shell_first;
    assert_eq!(
        whole.bus().ledger().heap_total() - runs.bus().ledger().heap_total(),
        ((2 * st + v + 2 * st1 + v1) * 8) as u64
    );
    let built = "S^x, T^x and V^x built a batch at a time";
    assert!(
        runs.output(HessianResponseStep).batch().contains(built),
        "{}",
        runs.output(HessianResponseStep).batch()
    );
    assert!(!whole.output(HessianResponseStep).batch().contains(built));
    assert_eq!(regions_of(&whole, "one_electron_hessian"), []);
    let mut pinned = Layout::new();
    pinned.span::<f64>(space);
    assert_eq!(
        regions_of(&runs, "one_electron_hessian"),
        [(0, Kind::Pinned, aligned(pinned.bytes()))]
    );
}

/// `[scf]` with `[hessian]` over the water in cc-pVDZ / cc-pVDZ-JKFIT at
/// `multiplicity`, with the TOML `extra` appended, written to `name`.
fn hessian_config(
    name: &str,
    multiplicity: i32,
    extra: &str,
) -> (
    std::path::PathBuf,
    fb_core::error_handling::Result<fb_steps::Config>,
) {
    let charge = i32::from(multiplicity == 2);
    // The request after `extra`, but a table `extra` spells.
    let request: String = ["[scf]\n", "[hessian]\n"]
        .into_iter()
        .filter(|h| !extra.contains(h))
        .collect();
    read_config(
        name,
        &format!(
            "[molecule]\nxyz = \"@data/h2o.xyz\"\ncharge = {charge}\n\
             multiplicity = {multiplicity}\n[basis]\nname = \"cc-pvdz\"\n\
             [eri]\naux_basis = \"cc-pvdz-jkfit\"\n{extra}{request}"
        ),
    )
}

/// The regions of `step` in `plan`'s ledger, `(gpu, kind, bytes)`.
fn regions_of(plan: &fb_core_gpu::flow::Plan<MainBus>, step: &str) -> Vec<(usize, Kind, u64)> {
    plan.bus()
        .ledger()
        .regions()
        .into_iter()
        .filter(|r| r.step == step)
        .map(|r| (r.gpu, r.kind, r.bytes))
        .collect()
}

/// `[scf]` with `[hessian]`, dry: the gradient's chain, then
/// `one_electron_hessian`, `df_hessian`, `hessian_response` and `hessian`,
/// `[gradient]` and `[hessian]` filled at their defaults; `df_hessian` and
/// `hessian_response` on every GPU (here one) under the manager's lock and
/// `hessian` on gpu0. Their scratch: `df_hessian`'s the manager's
/// `hessian_scratch` on every GPU, then M¹, its host end and d's on gpu0;
/// `hessian_response`'s on gpu0 alone, the derivative J/K's records first
/// (`EriManager::gradient_scratch`), then at least its batch's two AO
/// stacks on the device and three pinned beside M¹; `hessian`'s the
/// harmonic analysis's on gpu0, at least the mass-weighted Hessian and its
/// host end. Their heap, over `[scf]` with `[gradient]`'s, exactly the
/// steps' `Output`s: the one-electron store and terms, the explicit pass's term
/// and two cross terms, the response part, U, B and `B + r`, the residuals
/// with the dipole's three, the three MO stacks over every coordinate, the
/// dipole's response term and the pass's weights, and the Hessian,
/// its frequencies, its IR intensities and the dipole derivative.
#[test]
fn the_hessian_calculation_is_the_gradient_then_four_steps() {
    let (_, config) = hessian_config("h2o_hessian.toml", 1, "");
    let config = config.unwrap();
    let table = config.options::<fb_steps::HessianResponseStep>();
    assert_eq!((table.tolerance, table.max_iterations), (None, 100));
    assert!(!config.options::<fb_steps::Hessian<fb_steps::Scf>>().terms);
    assert!(!config.options::<fb_steps::Gradient<fb_steps::Scf>>().terms);
    let plan = plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap();
    // The gradient's two host steps read the store the plan holds.
    for (step, reads) in plan.edges() {
        if ["one_electron_gradient", "gradient"].contains(&step) {
            assert!(reads.contains(&"hessian_shell"), "{step} reads {reads:?}");
        }
    }
    let steps: Vec<_> = plan.edges().into_iter().map(|(name, _)| name).collect();
    for step in [
        "scf",
        "one_electron_gradient",
        "df_gradient",
        "gradient",
        "hessian_shell",
        "one_electron_hessian",
        "df_hessian",
        "hessian_response",
        "hessian",
    ] {
        assert!(steps.contains(&step), "{step} in {steps:?}");
    }
    let shared = plan.bus().shared();
    for (placement, want) in [
        (
            <DfHessian<Scf> as Step<MainBus>>::placement(shared),
            Placement::AllGpus,
        ),
        (
            <HessianResponseStep as Step<MainBus>>::placement(shared),
            Placement::AllGpus,
        ),
        (
            <Hessian<Scf> as Step<MainBus>>::placement(shared),
            Placement::Gpu0,
        ),
    ] {
        assert_eq!(placement, want);
    }
    plan.budget(&Executor::new(2)).unwrap();
    let with = plan.bus().ledger().heap_total();
    let dims = plan.bus().shared().dims.clone();
    let q = dims.eri.n_aux;
    let (n, o, x) = (dims.n_ao, dims.n_beta, 3 * dims.n_atom);
    let vo = (n - o) * o;
    let atoms = plan.output(HessianResponseStep).atoms();
    assert!((1..=dims.n_atom).contains(&atoms), "{atoms}");
    let w = 3 * atoms;

    let (device, pinned) = EriManager::hessian_scratch(&dims.eri, dims.n_atom, 1, (0, 0));
    let (mut dev, mut pin) = (Layout::new(), Layout::new());
    dev.span::<u8>(device);
    pin.span::<u8>(pinned);
    dev.span::<f64>(3 * q * q);
    pin.span::<f64>(3 * q * q);
    pin.span::<f64>(q);
    assert_eq!(
        regions_of(&plan, "df_hessian"),
        [
            (0, Kind::Device, aligned(dev.bytes())),
            (0, Kind::Pinned, aligned(pin.bytes()))
        ]
    );

    let (records, h_records) = EriManager::gradient_scratch(&dims.eri, dims.n_atom);
    let regions = regions_of(&plan, "hessian_response");
    assert_eq!(regions.len(), 2, "{regions:?}");
    for (gpu, kind, bytes) in regions {
        assert_eq!(gpu, 0);
        let least = match kind {
            Kind::Device => records + 8 * (3 * q * q + 2 * w * n * n),
            _ => h_records + 8 * (3 * q * q + 3 * w * n * n),
        };
        assert!(bytes >= least as u64, "{kind:?}: {bytes} under {least}");
    }
    let regions = regions_of(&plan, "hessian");
    assert_eq!(regions.len(), 2, "{regions:?}");
    for (gpu, _, bytes) in regions {
        assert_eq!(gpu, 0);
        assert!(bytes >= 8 * (x * x) as u64, "{bytes} under H_m");
    }

    let (_, config) = gradient_config("h2o_hessians_gradient.toml", 1, "");
    let bare = fb_steps::plan(MainBus::setup(config.unwrap(), Backing::Dry).unwrap()).unwrap();
    bare.budget(&Executor::new(2)).unwrap();
    let without = bare.bus().ledger().heap_total();
    // H_resp, U and B, B̃, the residuals and the dipole's three, the MO
    // stacks, the dipole's response term, and a pass's weights at its
    // `3 s` coordinates and the dipole's three columns.
    let response = x * x + 3 * vo * x + x + 3 + 3 * n * o * x + 3 * x + 2 * (w + 3) * (w + 3);
    let [st, v] = dims.hessian_shell;
    let [st1, v1, m1] = dims.hessian_shell_first;
    let store = 2 * st + v + 2 * st1 + v1 + m1;
    // The MO store's blocks and its build's chunk, `[scf.response]
    // mo_store_product`'s by default, and the explicit orbital Hessian's
    // triangle built from them, `explicit_orbital_hessian`'s unset default
    // where the host holds both.
    let mo_store: usize = EriManager::mo_store_lens(q, (o, n - o)).map_or(0, |l| l.iter().sum());
    let triangle = vo * (vo + 1) / 2;
    let heap =
        4 * x * x + 3 * x * x + response + x * x + x + x + 3 * x + store + mo_store + triangle;
    assert_eq!(with - without, 8 * heap as u64);
}

/// `[hessian] terms`, dry: the `hessian` step requests both passes'
/// terms apart, so the explicit pass's exchange term and the Hessian's
/// five terms join the heap, `6 (3 n_atom)²` doubles over the plain run's,
/// and the gradient pass's split, `n_atom × 3` and `n_aux²` of
/// exchange's; `[gradient] terms` stays off, the gradient's own six terms
/// not formed. Without a calculation, `[hessian]` beside `[scf]` and no
/// `[gradient]` plans the gradient's steps by closure, as `df_hessian` and
/// `hessian` read them (`docs/step.md`, "The four rules").
#[test]
fn hessian_terms_split_the_gradient_and_a_hessian_reads_the_gradient() {
    let heap = |name: &str, extra: &str| {
        let (_, config) = hessian_config(name, 1, extra);
        let config = config.unwrap();
        let plan = plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap();
        plan.budget(&Executor::new(2)).unwrap();
        let dims = plan.bus().shared().dims.clone();
        (plan.bus().ledger().heap_total(), dims)
    };
    let (_, config) = hessian_config("h2o_hessian_terms.toml", 1, "[hessian]\nterms = true\n");
    assert!(
        !config
            .unwrap()
            .options::<fb_steps::Gradient<fb_steps::Scf>>()
            .terms
    );
    let (plain, dims) = heap("h2o_hessian_plain.toml", "");
    let (split, _) = heap("h2o_hessian_split.toml", "[hessian]\nterms = true\n");
    let (x, q) = (3 * dims.n_atom, dims.eri.n_aux);
    let gradient = x + q * q;
    assert_eq!(split - plain, 8 * (6 * x * x + gradient) as u64);

    let (_, config) = read_config(
        "h2o_hessian_no_gradient.toml",
        "[molecule]\nxyz = \"@data/h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n[hessian]\n",
    );
    let plan = plan(MainBus::setup(config.unwrap(), Backing::Dry).unwrap()).unwrap();
    let steps: Vec<&str> = plan.edges().into_iter().map(|(n, _)| n).collect();
    for step in [
        "one_electron_gradient",
        "df_gradient",
        "gradient",
        "hessian",
    ] {
        assert!(steps.contains(&step), "{step}: {steps:?}");
    }
}

/// `[scf]` with `[cubic]` at an open shell: `Unsupported` in setup at
/// `[molecule]`'s spin line, in the one shape of `docs/derivatives.md`, "The
/// refusal", the cubic's table check under `Cubic<Scf>`'s method.
#[test]
fn the_cubics_open_shell_is_refused_in_the_one_shape() {
    let (path, config) = read_config(
        "h2o_cation_cubic.toml",
        "[molecule]\nxyz = \"@data/h2o.xyz\"\ncharge = 1\nmultiplicity = 2\n\
         [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n[cubic]\n",
    );
    let Err(error) = MainBus::setup(config.unwrap(), Backing::Dry) else {
        panic!("an open shell's cubic");
    };
    assert_eq!(error.kind, ErrorKind::Unsupported, "{}", error.message);
    let want = format!(
        "{}:4: [cubic]: scf at multiplicity = 2 has no third derivative (implemented by: scf \
         at multiplicity = 1)",
        path.display()
    );
    assert_eq!(error.message, want);
}

/// `[scf]` with `[hessian]`'s refusals: an open shell `Unsupported` in
/// setup at `[molecule]`'s spin line, in the one shape of
/// `docs/derivatives.md`, "The refusal"; an
/// unknown `[hessian]` key and a tolerance of 0 `InvalidConfig` naming the
/// key and the line; and, when budgeted, an `[eri] mem_per_gpu` whose ERI
/// buffer holds no batch of one atom, `Unsupported` naming the key and its
/// value: water at the least limit the SCF takes, under a derivative J/K
/// run of one atom. Two GPUs are budgeted, not refused.
#[test]
fn the_hessians_refusals() {
    let (path, config) = hessian_config("h2o_cation_hessian.toml", 2, "");
    let Err(error) = MainBus::setup(config.unwrap(), Backing::Dry) else {
        panic!("an open shell's Hessian");
    };
    assert_eq!(error.kind, ErrorKind::Unsupported, "{}", error.message);
    let at = format!(
        "{}:4: [hessian]: scf at multiplicity = 2 has no Hessian (implemented by: scf at \
         multiplicity = 1)",
        path.display()
    );
    assert!(error.message.starts_with(&at), "{}", error.message);

    let (path, config) = hessian_config("h2o_hessian_key.toml", 1, "[hessian]\nterm = 1\n");
    let error = config.unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidConfig);
    let at = format!("{}:10: unknown field `term`", path.display());
    assert!(error.message.starts_with(&at), "{}", error.message);

    let (path, config) = hessian_config(
        "h2o_hessian_zero.toml",
        1,
        "[scf.response]\ntolerance = 0.0\n",
    );
    let Err(error) = MainBus::setup(config.unwrap(), Backing::Dry) else {
        panic!("a tolerance of 0");
    };
    assert_eq!(error.kind, ErrorKind::InvalidConfig);
    let at = format!("{}:9: [scf.response] tolerance = 0", path.display());
    assert!(error.message.starts_with(&at), "{}", error.message);

    let (_, config) = hessian_config("h2o_hessian_two.toml", 1, "[resources]\ndevices = [0, 0]\n");
    fb_steps::run(config.unwrap(), Backing::Dry).expect("a Hessian on two GPUs is budgeted");

    let (_, config) = hessian_config("h2o_hessian_dims.toml", 1, "");
    let bus = MainBus::setup(config.unwrap(), Backing::Dry).unwrap();
    let shared = bus.shared();
    let least = EriStep::least_mem_per_gpu(&shared.dims, 2);
    let run = EriManager::jk_derivative_least(
        &shared.dims.eri,
        shared.aux.as_ref().unwrap(),
        shared.dims.n_beta,
        1,
    );
    assert!(
        least < run.0 as u64,
        "{least} holds a run of one atom, {run:?}"
    );
    let (_, config) = hessian_config(
        "h2o_hessian_least.toml",
        1,
        &format!("mem_per_gpu = {least}\n"),
    );
    let Err(error) = fb_steps::run(config.unwrap(), Backing::Dry) else {
        panic!("a Hessian plan at {least} bytes");
    };
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    let text = error.to_string();
    assert!(
        text.contains(&format!("[eri] mem_per_gpu = {least}: the ERI buffer"))
            && (text.contains("hessian_response") || text.contains("df_hessian")),
        "{text}"
    );
}

/// `hessian_response` under `[mp2]` with `[hessian]`, dry, over the
/// chain to it alone:
/// water's heap over the same plan under `[scf]` with `[hessian]` is
/// exactly the three whole MO stacks, `n_ao² × 3 n_atom` each, U's
/// frozen-active block at the oxygen's 1s, `n_act × 3 n_atom`, and the
/// field's U^F, μ and G(D^F), `n_ao² × 3` each; its pinned
/// scratch is the plain plan's, byte for byte, and its device scratch the
/// plain plan's and the CPHF's `k − 1` more sums of `n_ao²`, `k = 3 s + 3`:
/// the kept plan's G(D^x) is a fitted J/K pass of the batch's densities,
/// and the plain plan, its products from the MO store, makes none and
/// keeps one sum (`docs/hessian.md`, "What it holds"). The plain plan
/// charges no stack of them (`the_hessian_calculation_is_the_gradient_then_four_steps`
/// holds its heap exactly).
#[test]
fn hessian_responses_whole_stacks_are_charged_under_mp2_hessian_alone() {
    let budgeted = |mp2: bool| {
        let (_, config) = hessian_config("h2o_hessian_response_stacks.toml", 1, "");
        let mut config = config.unwrap();
        if mp2 {
            if !config.written::<fb_steps::Mp2Step>() {
                config.set_table("mp2", "").unwrap();
            }
            config.set_table("hessian", "").unwrap();
        }
        // The stacks alone: unset, either chain takes the explicit orbital
        // Hessian's triangle too (`docs/hessian.md`, "The explicit orbital
        // Hessian").
        config
            .options_mut::<fb_steps::HessianResponseStep>()
            .explicit_orbital_hessian = Some(false);
        let mut dag = Dag::new();
        dag.add(OverlapStep)
            .add(CoreHamiltonianStep)
            .add(GuessStep)
            .add(OrthogonalizerStep)
            .add(MetricStep)
            .add(EriStep)
            .add(ScfStep)
            .add(fb_steps::MoStoreStep)
            .add(HessianShellStep)
            .add(HessianResponseStep);
        if mp2 {
            // What the chain's amplitudes and response ask of it.
            let stacks = fb_steps::ResponseRequest {
                stacks: true,
                ..Default::default()
            };
            dag.request(HessianResponseStep, stacks);
        }
        let plan = dag
            .build(MainBus::setup(config, Backing::Dry).unwrap())
            .unwrap();
        plan.budget(&Executor::new(2)).map(|()| plan)
    };
    let plain = budgeted(false).unwrap();
    let kept = budgeted(true).unwrap();
    let dims = plain.bus().shared().dims.clone();
    let (n, o, x) = (dims.n_ao, dims.n_beta, 3 * dims.n_atom);
    let nf = fb_steps::Mp2Table::default().frozen(&dims);
    assert_eq!(nf, 1);
    let heap = |plan: &fb_core_gpu::flow::Plan<MainBus>| plan.bus().ledger().heap_total();
    assert_eq!(
        heap(&kept) - heap(&plain),
        // The stacks, the frozen-active block, and the field's U^F, μ and
        // G(D^F), n² × 3 each.
        8 * (3 * n * n * x + nf * (o - nf) * x + 9 * n * n) as u64
    );
    let atoms = plain.output(HessianResponseStep).atoms();
    assert_eq!(kept.output(HessianResponseStep).atoms(), atoms);
    let sums = 8 * (3 * atoms + 3 - 1) * n * n;
    let grown: Vec<_> = regions_of(&plain, "hessian_response")
        .into_iter()
        .map(|(gpu, kind, bytes)| match kind {
            Kind::Device => (gpu, kind, bytes + sums as u64),
            _ => (gpu, kind, bytes),
        })
        .collect();
    assert_eq!(regions_of(&kept, "hessian_response"), grown);
    let out = plain.output(HessianResponseStep);
    assert!(
        out.stacks().iter().all(|s| s.is_empty())
            && out.frozen_active().is_empty()
            && out.field().iter().all(|s| s.is_empty())
    );
}

/// A config of the water in cc-pVDZ / cc-pVDZ-JKFIT with the tables
/// `request` but those `extra` spells, and the TOML `extra` appended,
/// written to `name`, its `input` the directory `input` when given.
fn water_config(
    name: &str,
    request: &str,
    input: Option<&std::path::Path>,
    extra: &str,
) -> fb_steps::Config {
    let input = input.map_or_else(String::new, |dir| {
        format!("input = {:?}\n", dir.display().to_string())
    });
    let request: String = (request.split_inclusive('\n'))
        .filter(|h| !extra.contains(h))
        .collect();
    let (_, config) = read_config(
        name,
        &format!(
            "{input}{request}[molecule]\nxyz = \"@data/h2o.xyz\"\n\
             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n{extra}"
        ),
    );
    config.unwrap()
}

/// A fresh directory `name` in the target's scratch directory, the
/// `input` of a load, holding each of `files`: a `.npy` of zeros of its
/// shape, else its text.
fn input_dir(name: &str, files: &[(&str, &[usize], &str)]) -> std::path::PathBuf {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for &(file, shape, text) in files {
        if file.ends_with(".npy") {
            let len = shape.iter().product();
            let zeros: Vec<f64> = std::iter::repeat_n(0.0, len).collect();
            fb_io::npy::write_npy(&dir.join(file), shape, &zeros).unwrap();
        } else {
            std::fs::write(dir.join(file), text).unwrap();
        }
    }
    dir
}

/// The dry run of `config` refused with `kind`, its message holding each
/// of `names`.
fn refused_naming(what: &str, config: fb_steps::Config, kind: ErrorKind, names: &[&str]) {
    let Err(error) = fb_steps::run(config, Backing::Dry) else {
        panic!("{what}: the dry run is accepted");
    };
    assert_eq!(error.kind, kind, "{what}: {}", error.message);
    for name in names {
        assert!(
            error.message.contains(name),
            "{what}: no {name:?} in {}",
            error.message
        );
    }
}

/// The stability check's refusals, each when its plan is budgeted:
/// beside `[eri] mode = "conventional"`, whose ERI fits nothing,
/// `Unsupported`; and a loaded `stability.json` of another kind than
/// `[scf.stability] kind`, or holding other than `roots` eigenvalues,
/// `InvalidConfig` naming `[scf.stability]`, the file and what differs.
#[test]
fn the_stability_checks_refusals_when_planned() {
    let (_, config) = read_config(
        "h2o_stability_conventional.toml",
        "[scf]\n[molecule]\nxyz = \"@data/h2o.xyz\"\n[basis]\n\
         name = \"cc-pvdz\"\n[eri]\nmode = \"conventional\"\n[scf.stability]\n",
    );
    refused_naming(
        "conventional",
        config.unwrap(),
        ErrorKind::Unsupported,
        &["stability", "[eri] mode = \"conventional\""],
    );

    let check = |n: usize| {
        let values = ["-0.1"].repeat(n).join(", ");
        format!(
            "{{\"eigenvalues\": [{values}], \"residuals\": [{values}], \"iterations\": 3, \
             \"passes\": 3}}"
        )
    };
    for (what, record, differs) in [
        (
            "another kind",
            format!(
                "{{\"kind\": \"triplet\", \"singlet\": null, \"triplet\": {}}}",
                check(1)
            ),
            "kind = \"triplet\", not \"singlet\"",
        ),
        (
            "two roots",
            format!(
                "{{\"kind\": \"singlet\", \"singlet\": {}, \"triplet\": null}}",
                check(2)
            ),
            "2 singlet eigenvalues and 2 residuals, not roots = 1",
        ),
    ] {
        let input = input_dir(
            &format!("stability_load_{}", what.replace(' ', "_")),
            &[("stability.json", &[], &record)],
        );
        let config = water_config(
            "h2o_stability_load.toml",
            "[scf]\n",
            Some(&input),
            "[scf.stability]\nload = true\n",
        );
        refused_naming(
            what,
            config,
            ErrorKind::InvalidConfig,
            &["[scf.stability] load = true", "stability.json", differs],
        );
    }
}

/// A load the plan refuses before anything runs, `InvalidConfig` naming
/// the step's table and why, each over files of the right shapes: an
/// `scf.json` of more follows than a run makes; `[cubic] load` beside
/// `[cubic] terms` and `[hessian] load` beside `[hessian] terms` under
/// MP2,
/// whose groups and parts no file holds; and `[df_gradient] load`
/// under `"mp2_hessian"` without `[df_hessian] load`, whose sides for
/// the Hessian no file holds.
#[test]
fn a_load_no_file_can_serve_is_refused_when_planned() {
    let follows = ["{\"eigenvalue\": -0.1, \"energy_drop\": 0.01}"]
        .repeat(4)
        .join(", ");
    let scf = format!(
        "{{\"energy\": -76.0, \"residual\": 1e-8, \"iterations\": 10, \"converged\": true, \
         \"fp32_iterations\": 0, \"guess_rank\": 5, \"n_alpha\": 5, \"n_beta\": 5, \
         \"follows\": [{follows}]}}"
    );
    let input = input_dir(
        "scf_load_follows",
        &[
            ("orbitals.npy", &[24, 24], ""),
            ("orbital_energies.npy", &[24], ""),
            ("scf.json", &[], &scf),
        ],
    );
    let config = water_config(
        "h2o_scf_follows.toml",
        "[scf]\n",
        Some(&input),
        "[scf]\nload = true\n",
    );
    refused_naming(
        "four follows",
        config,
        ErrorKind::InvalidConfig,
        &["[scf] load = true", "scf.json' has 4 follows"],
    );

    let input = input_dir(
        "cubic_load_terms",
        &[("cubic.npy", &[9, 9, 9], ""), ("cubic.json", &[], "{}")],
    );
    let config = water_config(
        "h2o_cubic_load_terms.toml",
        "[scf]\n[cubic]\n",
        Some(&input),
        "[cubic]\nload = true\nterms = true\n",
    );
    refused_naming(
        "the cubic's terms",
        config,
        ErrorKind::InvalidConfig,
        &["[cubic] load = true: [cubic] terms = true"],
    );

    let input = input_dir(
        "mp2_hessian_load_terms",
        &[("hessian.npy", &[9, 9], ""), ("hessian.json", &[], "{}")],
    );
    let config = water_config(
        "h2o_mp2_hessian_load_terms.toml",
        "[mp2]\n[hessian]\n",
        Some(&input),
        "[hessian]\nterms = true\nload = true\n",
    );
    refused_naming(
        "the MP2 Hessian's terms",
        config,
        ErrorKind::InvalidConfig,
        &["[hessian] load = true: [hessian] terms = true"],
    );

    let input = input_dir(
        "mp2_df_gradient_load",
        &[
            ("mp2_df_gradient.json", &[], "{\"aux_batch_width\": 10}"),
            ("mp2_three_center_gradient.npy", &[3, 3], ""),
            ("mp2_metric_weight.npy", &[116, 116], ""),
            ("mp2_fitted_store.npy", &[116, 5, 24], ""),
        ],
    );
    let config = water_config(
        "h2o_mp2_df_gradient_load.toml",
        "[mp2]\n[hessian]\n",
        Some(&input),
        "[df_gradient]\nload = true\n",
    );
    refused_naming(
        "the MP2 gradient's sides",
        config,
        ErrorKind::InvalidConfig,
        &["[df_gradient] load = true beside [df_hessian]"],
    );
}

/// The Hessian's values refused at their line: a `[df_hessian]
/// cross_pair_threshold` not positive and a `[scf.response]
/// moment_derivatives` past the octupole `InvalidConfig`; and a
/// `[df_hessian] cross_pair_threshold` beside `[mp2]`, whose cross terms
/// take every pair, `InvalidConfig`.
#[test]
fn hessian_values_out_of_range_or_beside_the_mp2_hessian_are_refused() {
    for (what, calculation, key, kind, names) in [
        (
            "a negative threshold",
            "[scf]\n[hessian]\n",
            "[df_hessian]\ncross_pair_threshold = -1.0",
            ErrorKind::InvalidConfig,
            &[
                "[df_hessian] cross_pair_threshold = -1",
                "not a positive finite",
            ][..],
        ),
        (
            "the hexadecapole",
            "[scf]\n[hessian]\n",
            "[scf.response]\nmoment_derivatives = 4",
            ErrorKind::InvalidConfig,
            &["[scf.response] moment_derivatives = 4, not between 1"][..],
        ),
        (
            "a threshold under the MP2 Hessian",
            "[mp2]\n[hessian]\n",
            "[df_hessian]\ncross_pair_threshold = 1e-6",
            ErrorKind::InvalidConfig,
            &["[df_hessian] cross_pair_threshold = 0.000001 screens the SCF's occupied pairs"][..],
        ),
    ] {
        let config = water_config(
            &format!("h2o_hessian_{}.toml", what.replace(' ', "_")),
            calculation,
            None,
            &format!("{key}\n"),
        );
        refused_naming(what, config, kind, names);
    }
}

/// Helium in STO-3G, one orbital and it occupied: MP2 has no virtual
/// orbital to correlate into, refused `InvalidConfig` at `[mp2]`, and a
/// Hessian whose CPHF takes the MO store, which needs one, refused
/// `InvalidConfig` naming the step.
#[test]
fn helium_in_sto_3g_has_no_virtual_orbital_for_mp2_or_the_mo_store() {
    let xyz = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("he.xyz");
    std::fs::write(&xyz, "1\nhelium\nHe 0 0 0\n").unwrap();
    for (what, calculation, extra, names) in [
        (
            "MP2",
            "[mp2]\n",
            "",
            &["[mp2]: the basis has no virtual orbital"][..],
        ),
        (
            "the MO store",
            "[scf]\n[hessian]\n",
            "[scf.response]\nmo_store_product = true\n",
            &[
                "the mo_store step needs an occupied and a virtual orbital",
                "1 of 1",
            ][..],
        ),
    ] {
        let (_, config) = read_config(
            &format!("he_{}.toml", what.replace(' ', "_")),
            &format!(
                "{calculation}[molecule]\nxyz = {:?}\n[basis]\n\
                 name = \"sto-3g\"\n[eri]\naux_basis = \"def2-universal-jkfit\"\n{extra}",
                xyz.display().to_string()
            ),
        );
        let Err(error) = config.and_then(|c| fb_steps::run(c, Backing::Dry)) else {
            panic!("{what}: the dry run is accepted");
        };
        assert_eq!(
            error.kind,
            ErrorKind::InvalidConfig,
            "{what}: {}",
            error.message
        );
        for name in names {
            assert!(
                error.message.contains(name),
                "{what}: no {name:?} in {}",
                error.message
            );
        }
    }
}

/// Each MP2 step that loads, its `load = true` beside an empty `input`,
/// refused at setup, `InvalidConfig` naming its table and the first of its
/// files the directory lacks (`docs/step_files.md`, "Loading"): the four
/// of the MP2 gradient's chain under `[mp2]` with `[gradient]`, and the
/// three of the MP2 Hessian's under `[mp2]` with `[hessian]`.
#[test]
fn an_mp2_steps_load_from_an_empty_input_names_its_missing_file() {
    let input = input_dir("mp2_load_empty", &[]);
    for (calculation, table, file) in [
        ("[mp2]\n[gradient]\n", "mp2_density", "mp2_gamma.npy"),
        (
            "[mp2]\n[gradient]\n",
            "mp2_lagrangian",
            "mp2_lagrangian.npy",
        ),
        ("[mp2]\n[gradient]\n", "mp2_response", "mp2_response.json"),
        ("[mp2]\n[gradient]\n", "gradient", "gradient.json"),
        (
            "[mp2]\n[hessian]\n",
            "df_hessian",
            "three_center_hessian.npy",
        ),
        (
            "[mp2]\n[hessian]\n",
            "mp2_hessian_amplitudes",
            "mp2_amplitudes_hessian.npy",
        ),
        (
            "[mp2]\n[hessian]\n",
            "mp2_hessian_response",
            "mp2_response_hessian.npy",
        ),
    ] {
        let config = water_config(
            &format!("h2o_{table}_load_empty.toml"),
            calculation,
            Some(&input),
            &format!("[{table}]\nload = true\n"),
        );
        refused_naming(
            table,
            config,
            ErrorKind::InvalidConfig,
            &[
                &format!("[{table}] load = true: '"),
                &format!("{file}' is missing"),
            ],
        );
    }
}

/// `[mp2_response] load = true` under `"mp2_hessian"`, its files all
/// there: the plan refuses it, `InvalidConfig` naming the key and the
/// `mp2_hessian_response` step, which reads G(P_AO), a term a loaded
/// `mp2_response` does not keep.
#[test]
fn a_loaded_mp2_response_under_the_mp2_hessian_is_refused_when_planned() {
    // Water in cc-pVDZ: 24 AOs, 5 occupied.
    let input = input_dir(
        "mp2_response_load_hessian",
        &[
            (
                "mp2_response.json",
                &[],
                "{\"residual\": 1e-10, \"sweeps\": 3}",
            ),
            ("mp2_z_vector.npy", &[19, 5], ""),
            ("mp2_relaxed_density.npy", &[24, 24], ""),
            ("mp2_energy_weighted_density.npy", &[24, 24], ""),
        ],
    );
    let config = water_config(
        "h2o_mp2_response_load_hessian.toml",
        "[mp2]\n[hessian]\n",
        Some(&input),
        "[mp2_response]\nload = true\n",
    );
    refused_naming(
        "a loaded mp2_response",
        config,
        ErrorKind::InvalidConfig,
        &["[mp2_response] load = true: the mp2_hessian_response step reads G(P_AO)"],
    );
}
