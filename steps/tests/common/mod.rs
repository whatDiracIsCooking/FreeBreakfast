//! What the steps' tests share: a config over a geometry of the
//! workspace's `tests/data`, the chain's config, the config of a
//! PySCF reference case, a file of `tests/data` and a geometry, the chain
//! run to convergence and its energy, the recorded energies and their bar,
//! the bohr, the largest element and the largest difference, a step's
//! scope row by its name,
//! round trip through its files,
//! the gates' fast switch, the card held by one case at a time, a buffer brought back to the host, a packed
//! triangle unpacked, the check that the orthogonalizer, gpu0's lock
//! holder, shares no scratch byte with a step the DAG leaves unordered with
//! it, this process's VRAM on an AMD card, and the stretched water dimer
//! the screen's cases share ([`dimer`]); the finite-difference references
//! ([`fd`]); an example through the binary ([`examples`]); the NEVPT2
//! Hessian's fixtures ([`nevpt2_hessian`]), the cubic's harness point
//! ([`nevpt2_cubic`]) and a QD state's cubic's checks
//! ([`qd_nevpt2_cubic`]), which the cubic's binaries share; the kernels' centres' terms at a seeded Γ ([`centres`], `fb-integrals`'
//! file); and
//! the allocation record,
//! installed in every test binary of the steps, so the wrapper fails a step
//! whose body makes one allocation past its threshold on the plain heap (`docs/memory.md`, "The budget").

#![expect(
    dead_code,
    reason = "each test binary uses its own part of what the tests share"
)]
#![expect(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]
#![expect(
    clippy::disallowed_macros,
    reason = "a test's host buffers, outside any step's body"
)]

use std::path::{Path, PathBuf};

use fb_core::error_handling::ErrorKind;
use fb_core::primitives::{triangle_len, unpack_lower};
use fb_core_gpu::budget::{Backing, DeviceBuf, Kind, Ledger};
use fb_core_gpu::device::Stream;
/// The card held by one case at a time, `fb-core-gpu`'s (its feature
/// `test-support`).
#[expect(
    clippy::allow_attributes,
    clippy::useless_attribute,
    reason = "fires only in the test binaries that do not hold the card; `useless_attribute` reads any lint attribute over a `use` as useless"
)]
#[allow(
    unused_imports,
    reason = "each test binary uses its own part of what the tests share"
)]
pub(crate) use fb_core_gpu::device::hold_the_card;
use fb_core_gpu::flow::{Bus, Executor, Plan, ScopeTime, Step};
use fb_steps::{
    CasscfStart, CasscfStep, CcsdStep, Columns, Config, EomStep, EriManager, EriStep,
    HessianResponseStep, MainBus, Mp2Step, PassSize, Run, ScfStep, plan, run,
};

#[path = "../../../integrals/gpu/tests/common/centres.rs"]
pub(crate) mod centres;
pub(crate) mod dimer;
pub(crate) mod examples;
pub(crate) mod fd;
pub(crate) mod nevpt2_cubic;
pub(crate) mod nevpt2_hessian;
pub(crate) mod qd_nevpt2_cubic;
pub(crate) mod qd_water;

/// The allocation record: every body the wrapper calls in this binary is
/// watched.
#[global_allocator]
static RECORD: fb_core_gpu::budget::AllocationRecord = fb_core_gpu::budget::AllocationRecord;

/// The bar on an energy, hartree, set by the loop's own convergence:
/// `[scf] energy_tolerance` is 1e-10 between two builds and the commutator
/// 1e-7, whose square bounds a converged energy's distance from the
/// stationary point, so two runs that converge along different paths agree
/// within a few 1e-11 (`chain_device.rs`).
pub(crate) const ENERGY_BAR: f64 = 1e-9;

/// The CPHF tolerance the reference cases keep, `[scf.response] tolerance`
/// before the stationary forms loosened its default (`docs/hessian.md`,
/// "The bars"): U is held to PySCF's at first order in it, and the
/// stretched dimer's bars carry each column's residual through U.
pub(crate) const TIGHT_CPHF: f64 = 1e-10;

/// v0.0.2's recorded DF-RHF energies in cc-pVDZ over cc-pVDZ-JKFIT,
/// hartree, of `tests/data`'s `h2o.xyz`, `benzene.xyz` and
/// `ethylene_meci856.xyz`: `experimental/rust/v0.0.2/README.md` (the
/// prototype is removed; `git show b0935805:<path>` has it), each within
/// 1.2e-12 of PySCF's DF-RHF over the same documents and held to
/// [`ENERGY_BAR`] by `chain_device.rs`.
pub(crate) const WATER_ENERGY: f64 = -76.026_751_140_543;
/// Benzene's, as [`WATER_ENERGY`].
pub(crate) const BENZENE_ENERGY: f64 = -230.721_729_270_921;
/// Ethylene's, at its MECI geometry, as [`WATER_ENERGY`].
pub(crate) const ETHYLENE_ENERGY: f64 = -77.867_545_824_336;

/// Angstrom per bohr, CODATA 2018: the XYZ reader's.
pub(crate) const ANGSTROM_PER_BOHR: f64 = 0.529_177_210_903;

/// `tests/data/<file>`.
pub(crate) fn data(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file)
}

/// The config text `text` from its `[casscf]` line on: a case's tables
/// past the SCF's, which [`loaded`] reads over the run directory of the
/// same geometry and sets.
///
/// # Panics
/// If `text` spells no `[casscf]`.
pub(crate) fn from_casscf(text: &str) -> &str {
    let at = text.find("\n[casscf]").expect("a [casscf] table") + 1;
    &text[at..]
}

/// `<file>` of the workspace's `tests/data`, the geometries the
/// crates' tests share.
pub(crate) fn geometry(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../tests/data")
        .join(file)
}

/// The config of `xyz` (a [`geometry`]) in `basis`, with `[eri]` over
/// `aux` when given, on device 0, its `output` unset: a test's run writes
/// nothing unless it names a directory of its own ([`fresh_output`]). Its
/// run has no method table, so its tables are the request: the chain to
/// the SCF without it, the overlap, the core Hamiltonian, the guess, the
/// orthogonalizer and with `[eri]` the metric and the ERI, none writing.
pub(crate) fn config(xyz: &str, basis: &str, aux: Option<&str>) -> Config {
    let mut text = format!(
        "[molecule]\nxyz = \"{xyz}\"\n[basis]\nname = \"{basis}\"\n[overlap]\nwrite = false\n\
         [core_hamiltonian]\nwrite = false\n[guess]\nwrite = false\n[orthogonalizer]\n\
         write = false\n"
    );
    if let Some(aux) = aux {
        text += &format!("[eri]\naux_basis = \"{aux}\"\nwrite = false\n");
    }
    let mut config = Config::parse(&text, &geometry("")).unwrap();
    config.output = None;
    config
}

/// The chain's config of `xyz`: cc-pVDZ, `[eri]` over cc-pVDZ-JKFIT, and
/// `[scf]` at its defaults.
pub(crate) fn chain(xyz: &str) -> Config {
    chain_with(xyz, "")
}

/// The chain's config of `xyz` with the TOML tables `extra` appended, and
/// `[scf]` at its defaults when `extra` has none.
pub(crate) fn chain_with(xyz: &str, extra: &str) -> Config {
    let text = format!(
        "[molecule]\nxyz = \"{xyz}\"\n[basis]\nname = \"cc-pvdz\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n{extra}"
    );
    let mut config = Config::parse(&text, &geometry("")).unwrap();
    config.output = None;
    if !config.written::<ScfStep>() {
        config.set_table("scf", "").unwrap();
    }
    config
}

/// The chain's config of the PySCF reference case `case`: its `atoms`
/// (each a `symbol` and a `coord` in bohr) written in Angstrom, at
/// [`ANGSTROM_PER_BOHR`], to `<prefix><name>.xyz` in the target's scratch
/// directory, replaced whole; its `charge`, `multiplicity`, `basis` and `aux_basis`,
/// or with none `[eri] mode = "conventional"`;
/// `[scf]` at its defaults; NaN-filled.
pub(crate) fn reference_config(case: &serde_json::Value, prefix: &str) -> Config {
    let name = case["name"].as_str().unwrap();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let atoms = case["atoms"].as_array().unwrap();
    let mut xyz = format!("{}\n{name}, Angstrom\n", atoms.len());
    for a in atoms {
        let r: Vec<f64> = a["coord"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() * ANGSTROM_PER_BOHR)
            .collect();
        xyz += &format!(
            "{} {:.17e} {:.17e} {:.17e}\n",
            a["symbol"].as_str().unwrap(),
            r[0],
            r[1],
            r[2]
        );
    }
    let file = format!("{prefix}{name}.xyz");
    // Parallel tests of one binary write this file with the same bytes; a
    // write in place truncates it under a reader, so each writes its own
    // file, named by its process and thread, and renames it over the target,
    // which is atomic.
    let writer = (std::process::id(), std::thread::current().id());
    let own = dir.join(format!("{file}.{writer:?}.tmp"));
    std::fs::write(&own, xyz).unwrap();
    std::fs::rename(own, dir.join(&file)).unwrap();
    // A case with no aux basis is the conventional mode's.
    let eri = match case["aux_basis"].as_str() {
        Some(aux) => format!("aux_basis = \"{aux}\""),
        None => "mode = \"conventional\"".to_owned(),
    };
    let text = format!(
        "[molecule]\nxyz = \"{file}\"\ncharge = {}\nmultiplicity = {}\n\
         [basis]\nname = \"{}\"\n[eri]\n{eri}\n",
        case["charge"],
        case["multiplicity"],
        case["basis"].as_str().unwrap(),
    );
    let mut config = Config::parse(&text, dir).unwrap();
    config.set_table("scf", "").unwrap();
    config.resources.nan_fill = true;
    config.output = None;
    config
}

/// `tests/data/runs`, the committed run directories of the reference
/// cases, each `<case>/` written by the binary from `<case>.toml` beside
/// it (`provenance.json` there has the command, the card and the
/// revision).
pub(crate) fn runs() -> PathBuf {
    data("runs")
}

/// The tables a fixture's config may hold before its first downstream
/// one: the SCF's chain. A table past them (`[ccsd]`) is a downstream
/// step the run directory holds the files of too.
const UPSTREAM_TABLES: [&str; 6] = ["molecule", "basis", "eri", "scf", "guess", "resources"];

/// The fixture `case`'s config text, `runs/<case>.toml`, cut at its first
/// downstream table: the SCF's part, then the downstream steps' tables
/// (empty for a fixture that holds the SCF's files alone).
fn fixture_text(case: &str) -> (String, String) {
    let path = runs().join(format!("{case}.toml"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let downstream = |line: &str| {
        line.trim_start().strip_prefix('[').is_some_and(|rest| {
            let name = rest.split([']', '.']).next().unwrap_or_default();
            !UPSTREAM_TABLES.contains(&name)
        })
    };
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    let mut first = lines
        .iter()
        .position(|l| downstream(l))
        .unwrap_or(lines.len());
    // The comment lines directly above the first downstream table are its.
    while first > 0 && first < lines.len() && lines[first - 1].trim_start().starts_with('#') {
        first -= 1;
    }
    let at: usize = lines[..first].iter().map(|l| l.len()).sum();
    (text[..at].to_owned(), text[at..].to_owned())
}

/// The SCF's part of the fixture `case`'s config, `runs/<case>.toml` cut
/// at its first downstream table ([`fixture_text`]): the text a case that
/// builds its own config over the fixture reads, the downstream tables
/// (`[ccsd]`) the fixture's writer's alone.
pub(crate) fn fixture_scf(case: &str) -> String {
    fixture_text(case).0
}

/// The fixture `case`'s config, its SCF's part of `runs/<case>.toml`
/// ([`fixture_text`]) read with `top` (top-level keys) before its tables
/// and `tables` after them: its `output` unset, NaN-filled.
fn fixture_config(case: &str, top: &str, tables: &str) -> Config {
    let (text, _) = fixture_text(case);
    let mut config = Config::parse(&format!("{top}{text}{tables}"), &runs()).unwrap();
    config.output = None;
    config.resources.nan_fill = true;
    config
}

/// The fixture `case`'s whole config, the downstream tables its run
/// directory holds the files of included, as its writer reads it.
fn fixture_whole(case: &str) -> Config {
    let (upstream, downstream) = fixture_text(case);
    Config::parse(&format!("{upstream}{downstream}"), &runs()).unwrap()
}

/// Whether `config`, built over the fixture `case`, loads the CCSD from
/// `case`'s run directory: the directory holds the amplitudes, the config
/// plans a step that reads them (`ccsd_lambda` and the rest of the
/// gradient's chain under `[gradient]`, or `[eom]`), so the CCSD is not
/// the step tested; its `[ccsd] frozen_core` is then the fixture's, so
/// the files are of its shape.
///
/// # Panics
/// Where the directory holds the amplitudes and the config plans a step
/// that reads them at another `frozen_core`: the case would iterate a
/// CCSD whose files a fixture can hold, so it takes the fixture of its
/// frozen count (`h2o_ccpvdz_fc`'s beside `h2o_ccpvdz`'s), spelled in
/// `tables`, or runs the chain under a `FULL CHAIN` reason.
fn loads_ccsd(case: &str, config: &Config) -> bool {
    let reads =
        config.written::<fb_steps::Gradient<fb_steps::Scf>>() || config.written::<EomStep>();
    if !(config.written::<CcsdStep>() && reads && runs().join(case).join("ccsd_t1.npy").is_file()) {
        return false;
    }
    let (held, asked) = (
        fixture_whole(case).options::<CcsdStep>().frozen_core,
        config.options::<CcsdStep>().frozen_core,
    );
    assert!(
        held == asked,
        "{case}: the run directory holds the CCSD at frozen_core {held:?} and the case asks \
         {asked:?}: load the fixture of its frozen count, spelling frozen_core in the tables \
         (docs/testing.md, \"The steps' tests\")"
    );
    true
}

/// The CASSCF's shape a run directory's files are of, as a config asks
/// it.
#[derive(Debug)]
struct CasscfShape {
    ncas: Option<usize>,
    nelecas: Option<usize>,
    active: Vec<usize>,
    /// Equal ones spelled out where the table leaves them empty.
    weights: Vec<f64>,
    beta: Option<f64>,
}

impl CasscfShape {
    /// `config`'s `[casscf]` shape.
    fn of(config: &Config) -> Self {
        let table = config.options::<CasscfStep>();
        let weights = if table.weights.is_empty() {
            vec![1.0 / table.nroots as f64; table.nroots]
        } else {
            table.weights.clone()
        };
        Self {
            ncas: table.ncas,
            nelecas: table.nelecas,
            active: table.active.clone(),
            weights,
            beta: table.dynamic_weights_beta,
        }
    }

    /// Whether `other` is this shape: the weights to 1e-12, the sum's own
    /// bar (`[casscf] weights`).
    fn is(&self, other: &Self) -> bool {
        (self.ncas, self.nelecas, &self.active, self.beta)
            == (other.ncas, other.nelecas, &other.active, other.beta)
            && self.weights.len() == other.weights.len()
            && (self.weights.iter().zip(&other.weights)).all(|(a, b)| (a - b).abs() <= 1e-12)
    }
}

/// Whether `config`, built over the fixture `case`, loads the CASSCF from
/// `case`'s run directory: the directory holds its files, the config plans
/// a step that reads them (`[gradient]`, `[hessian]` or `[nac]` beside
/// `[casscf]`, or `[nevpt2]`), so the CASSCF is not the step tested; its
/// `[casscf]` then asks the fixture's shape ([`CasscfShape`]), so the
/// files are of the CASSCF it would converge to.
///
/// # Panics
/// Where the directory holds the CASSCF and the config plans a step that
/// reads it at another shape: the case takes the fixture of its active
/// space and roots, or runs the chain under a `FULL CHAIN` reason.
fn loads_casscf(case: &str, config: &Config) -> bool {
    let reads = config.written::<fb_steps::Gradient<fb_steps::Scf>>()
        || config.written::<fb_steps::Hessian<fb_steps::Scf>>()
        || config.written::<fb_steps::Nac<fb_steps::Casscf>>()
        || config.written::<fb_steps::Nevpt2Step>();
    if !(config.written::<CasscfStep>() && reads && runs().join(case).join("casscf.json").is_file())
    {
        return false;
    }
    let (held, asked) = (
        CasscfShape::of(&fixture_whole(case)),
        CasscfShape::of(config),
    );
    assert!(
        held.is(&asked),
        "{case}: the run directory holds the CASSCF at \
         {held:?} and the case asks {asked:?}: load the fixture of its shape, or run the chain \
         under a FULL CHAIN reason (docs/testing.md, \"The steps' tests\")"
    );
    true
}

/// The config of the run the TOML tables `tables` request over the
/// reference case `case` (`"[gradient]\n"`), every step upstream of the
/// one tested whose files the case's committed run directory, `runs/<case>`,
/// holds loaded from it (`docs/testing.md`, "The steps' tests"): its
/// geometry, charge, multiplicity, sets and `[eri]` the fixture's, `input`
/// the directory and `[scf] load = true`; `[ccsd] load = true` where the
/// directory holds the CCSD's amplitudes and `tables` plan a step
/// downstream of it at the fixture's `frozen_core`, which `tables` then
/// spell (a key set on the returned config is not seen); `[casscf] load =
/// true` where the directory holds the CASSCF's files and `tables` plan a
/// step that reads it at the fixture's active space, roots and weights,
/// which `tables` spell; a Hessian's CPHF at [`TIGHT_CPHF`]; `output`
/// unset, NaN-filled. The steps between
/// run, and so does the ERI, whose `b.npy` is not committed
/// (`docs/step_files.md`, "B's layout"). A downstream step's device case
/// builds its config here, or says why it runs the chain
/// (`// FULL CHAIN: <reason>`), which `fb-doc-check`'s
/// `tests/full_chain.rs` holds.
///
/// # Panics
/// If the fixture's config cannot be read or parsed with `tables`, or the
/// directory holds the CCSD at another `frozen_core`, or the CASSCF at
/// another shape, than `tables` ask of a step that reads it.
pub(crate) fn loaded(case: &str, tables: &str) -> Config {
    let mut config = fixture_config(case, &format!("input = \"{case}\"\n"), tables);
    config.options_mut::<ScfStep>().load = true;
    if loads_ccsd(case, &config) {
        config.options_mut::<CcsdStep>().load = true;
    }
    if loads_casscf(case, &config) {
        config.options_mut::<CasscfStep>().load = true;
    }
    if config.written::<fb_steps::Hessian<fb_steps::Scf>>() {
        config.options_mut::<HessianResponseStep>().tolerance = Some(TIGHT_CPHF);
    }
    config
}

/// The CCSD gradient's chain, `[ccsd]` with `[gradient]`, over the
/// fixture `case` through [`loaded`], `frozen` orbitals frozen, at the
/// CCSD cases' tolerances, `energy_tolerance` 1e-11 and
/// `amplitude_tolerance` 1e-9: the CCSD loaded where the fixture holds it
/// at `frozen`, converged tighter than these.
pub(crate) fn ccsd_gradient(case: &str, frozen: usize) -> Config {
    loaded(
        case,
        &format!(
            "[ccsd]\nfrozen_core = {frozen}\nenergy_tolerance = 1e-11\n\
             amplitude_tolerance = 1e-9\n[gradient]\n"
        ),
    )
}

/// The regeneration command of the fixture `case`.
pub(crate) fn rewrite_command(case: &str) -> String {
    format!(
        "rm -r steps/tests/data/runs/{case} && cargo run --locked -p fb-steps --release --bin \
         fbf -- steps/tests/data/runs/{case}.toml"
    )
}

/// The bar on the residual of an SCF's first build seeded from a
/// converged fixture's `orbitals.npy`, in units of the fixture's own
/// `commutator_tolerance`. The writer stopped at a build whose residual
/// was under that tolerance, and its orbitals diagonalize that build's
/// Fock matrix, so the seeded build is the density one step further on:
/// its residual is the writer's last times the step's amplification at
/// the stationary point, plus the rebuild's rounding (another summation
/// order of the J/K call, another card or revision). The amplification is
/// below 1 where the plain Roothaan step contracts and about 3.5 at
/// `fecl6_ccpvdz_accd` (a 0.022 Eh gap between its doubly and singly
/// occupied orbitals), and the rounding is far under the tolerance: at
/// 1e-10, the fixtures' seeded residuals are 2e-12 to 4e-11 and that
/// fixture's 1e-10, the writer's 4.5e-11 one step on. Ten covers both. A
/// stale fixture's orbitals are off the tree's stationary point at first
/// order: one coefficient moved by 1e-3 gives 8e-5, 8e4 bars.
pub(crate) const SEEDED_RESIDUAL_FACTOR: f64 = 10.0;

/// Why the run directory `dir`, `case`'s or a copy of it, is stale
/// against the tree, or `None` when it is not: an SCF over `case`'s config,
/// seeded from `dir`'s `orbitals.npy` (`[guess] type = "orbitals"`), has a
/// first build's residual past [`SEEDED_RESIDUAL_FACTOR`] times the
/// config's `commutator_tolerance`, or ends off `dir`'s `scf.json` energy
/// by more than [`ENERGY_BAR`]. A change to the basis sets, the integrals
/// or the SCF moves one or the other; the message names the regeneration
/// command. The seeded run's iterations are printed, not judged.
pub(crate) fn stale(case: &str, dir: &Path) -> Option<String> {
    let top = format!("input = \"{}\"\n", dir.display());
    let config = fixture_config(case, &top, "[guess]\ntype = \"orbitals\"\n");
    let tolerance = config.options::<ScfStep>().commutator_tolerance;
    let seeded = run(config, Backing::Real).expect("the seeded SCF runs");
    seeded_scf_stale(case, dir, &seeded, tolerance)
}

/// [`stale`]'s check of the seeded run `seeded`'s SCF, run at the
/// commutator tolerance `tolerance`, against `dir`'s `scf.json`.
fn seeded_scf_stale(case: &str, dir: &Path, seeded: &Run, tolerance: f64) -> Option<String> {
    let scf = seeded.plan.output(ScfStep);
    let recorded: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("scf.json")).unwrap()).unwrap();
    let recorded = recorded["energy"].as_f64().unwrap();
    let (energy, iterations, first) = (scf.energy(), scf.iterations(), scf.first_residual());
    let off = (energy - recorded).abs();
    let bar = SEEDED_RESIDUAL_FACTOR * tolerance;
    println!(
        "{case}: seeded, first build's residual {first:.1e} ({:.2} of the bar {bar:.0e}), \
         {iterations} iterations, {off:.1e} Eh off the recorded energy",
        first / bar
    );
    (first > bar || off > ENERGY_BAR).then(|| {
        format!(
            "{}: the fixture is stale: seeded from its orbitals the SCF's first build had a \
             residual of {first:.1e} (at most {bar:.0e}) and the SCF ended {off:.1e} Eh off its \
             energy (at most {ENERGY_BAR:e}); regenerate it with `{}` and record the card and \
             the revision in runs/provenance.json",
            dir.display(),
            rewrite_command(case)
        )
    })
}

/// The bar on a fixture's CCSD amplitudes against the tree's, each
/// element: both runs stop at an update of 1e-10 in 2-norm
/// ([`stale_ccsd`]'s config is the fixture's), so each is within a few
/// times that of the fixed point at the same SCF; ten times that leaves
/// rounding and the two paths' stopping points room, and a planted 1e-3
/// none.
pub(crate) const AMPLITUDE_BAR: f64 = 1e-8;

/// Why the CCSD files of the run directory `dir`, `case`'s or a copy of
/// it, are stale against the tree, or `None` when they are not: the
/// fixture's whole config ([`fixture_text`]) with its SCF loaded from
/// `dir`, the CCSD iterated afresh, ends off `dir`'s `ccsd.json` energy
/// by more than [`ENERGY_BAR`] or off its `ccsd_t1.npy` or `ccsd_t2.npy`
/// by more than [`AMPLITUDE_BAR`] in an element. A change to the CCSD, or
/// to anything upstream that keeps the SCF's guard, moves one or the
/// other; the message names the regeneration command.
///
/// # Panics
/// If the fixture's config cannot be parsed, the run fails, or a file of
/// `dir` cannot be read.
pub(crate) fn stale_ccsd(case: &str, dir: &Path) -> Option<String> {
    let (upstream, downstream) = fixture_text(case);
    let top = format!("input = \"{}\"\n", dir.display());
    let mut config = Config::parse(&format!("{top}{upstream}{downstream}"), &runs()).unwrap();
    config.output = None;
    config.resources.nan_fill = true;
    config.options_mut::<ScfStep>().load = true;
    let fresh = run(config, Backing::Real).expect("the fixture's CCSD runs");
    let out = fresh.plan.output(CcsdStep);
    let recorded: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("ccsd.json")).unwrap()).unwrap();
    let off = (out.energy() - recorded["energy"].as_f64().unwrap()).abs();
    let amplitude = |file: &str, held: &[f64]| {
        let path = dir.join(file);
        let shape = fb_io::npy::read_npy_shape(&path).unwrap();
        let mut read = vec![0.0; shape.iter().product()];
        assert_eq!(read.len(), held.len(), "{file}'s length");
        fb_io::npy::read_npy_c_into(&path, &shape, &mut read).unwrap();
        max_abs_difference(&read, held)
    };
    let (t1, t2) = (
        amplitude("ccsd_t1.npy", out.t1()),
        amplitude("ccsd_t2.npy", out.t2()),
    );
    println!(
        "{case}: the CCSD afresh, {} iterations, {off:.1e} Eh off the recorded energy, \
         amplitudes off by {t1:.1e} (t1) and {t2:.1e} (t2)",
        out.iterations()
    );
    (off > ENERGY_BAR || t1 > AMPLITUDE_BAR || t2 > AMPLITUDE_BAR).then(|| {
        format!(
            "{}: the fixture's CCSD is stale: iterated afresh from its SCF it ended {off:.1e} \
             Eh off its energy (at most {ENERGY_BAR:e}) and its amplitudes {t1:.1e} (t1) and \
             {t2:.1e} (t2) off its files' (at most {AMPLITUDE_BAR:e}); regenerate it with \
             `{}` and record the card and the revision in runs/provenance.json",
            dir.display(),
            rewrite_command(case)
        )
    })
}

/// The most macro iterations a CASSCF restarted from a converged fixture's
/// orbitals and CI takes: the first iteration's energy is the fixture's,
/// and the loop's energy test needs a second to compare it with.
pub(crate) const RESTART_MACRO_ITERATIONS: usize = 2;

/// The bar on a fixture's CI vectors against the tree's, each element, up
/// to each root's sign: the CI is first order in the CASSCF's ‖g‖, which
/// both runs hold under the fixture's `conv_tol_grad`, 1e-10, so ten
/// times that leaves the CI solver's residual and the two runs' stopping
/// points room, and a planted 1e-3 none.
pub(crate) const CI_BAR: f64 = 1e-9;

/// Why the run directory `dir`, `case`'s or a copy of it, holding the
/// CASSCF's files, is stale against the tree, or `None` when it is not: in
/// one run of the fixture's whole config ([`fixture_text`]), its SCF seeded
/// from `dir`'s `orbitals.npy` and held as [`stale`] holds it, and its
/// CASSCF restarted from `dir`'s `casscf_orbitals.npy` and `casscf_ci.npy`
/// (`[casscf] start = "input"`, the frontier `active`, which over the
/// file's columns is its own active space), the CASSCF takes more than
/// [`RESTART_MACRO_ITERATIONS`], ends off `dir`'s `casscf.json` energy by
/// more than [`ENERGY_BAR`], or writes CI vectors off `dir`'s by more than
/// [`CI_BAR`] in an element, each root up to its sign. The CI is only the
/// first solve's guess, so a moved coefficient is found by the last; a
/// change to the CASSCF, or to anything upstream that keeps the SCF's
/// check, moves one or the other. The message names the regeneration
/// command.
///
/// # Panics
/// If the fixture's config cannot be parsed, the run fails, or a file of
/// `dir` or of the run's cannot be read.
pub(crate) fn stale_casscf(case: &str, dir: &Path) -> Option<String> {
    let (upstream, downstream) = fixture_text(case);
    let top = format!("input = \"{}\"\n", dir.display());
    let mut config = Config::parse(&format!("{top}{upstream}{downstream}"), &runs()).unwrap();
    let name = dir.file_name().unwrap().to_string_lossy();
    let output = fresh_output(&format!("runs_restart_{name}"));
    config.output = Some(output.clone());
    config.resources.nan_fill = true;
    config.set_table("guess", "type = \"orbitals\"\n").unwrap();
    // The file's columns are core, active, virtual: the frontier over them
    // is its own active space, whatever columns of the SCF's it began from.
    let casscf = config.options_mut::<CasscfStep>();
    casscf.start = CasscfStart::Input;
    casscf.active.clear();
    let tolerance = config.options::<ScfStep>().commutator_tolerance;
    let restarted = run(config, Backing::Real).expect("the fixture's CASSCF runs");
    if let Some(why) = seeded_scf_stale(case, dir, &restarted, tolerance) {
        return Some(why);
    }
    let out = restarted.plan.output(CasscfStep);
    let recorded: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("casscf.json")).unwrap()).unwrap();
    let off = (out.energy() - recorded["energy"].as_f64().unwrap()).abs();
    let macros = out.macro_iterations();
    drop(out);
    drop(restarted);
    let (held, ran) = (
        fb_io::npy::read_npy(&dir.join("casscf_ci.npy")).unwrap(),
        fb_io::npy::read_npy(&output.join("casscf_ci.npy")).unwrap(),
    );
    assert_eq!(held.shape, ran.shape, "casscf_ci.npy's shape");
    let dim = held.shape[0];
    // Fortran order: root r is the column r, contiguous.
    let ci = (held.data.chunks(dim).zip(ran.data.chunks(dim)))
        .map(|(h, r)| {
            let minus: Vec<f64> = r.iter().map(|x| -x).collect();
            max_abs_difference(h, r).min(max_abs_difference(h, &minus))
        })
        .fold(0.0_f64, f64::max);
    println!(
        "{case}: the CASSCF restarted, {macros} macro iterations, {off:.1e} Eh off the recorded \
         energy, its CI off by {ci:.1e}"
    );
    (macros > RESTART_MACRO_ITERATIONS || off > ENERGY_BAR || ci > CI_BAR).then(|| {
        format!(
            "{}: the fixture's CASSCF is stale: restarted from its orbitals and CI it took \
             {macros} macro iterations (at most {RESTART_MACRO_ITERATIONS}), ended {off:.1e} Eh \
             off its energy (at most {ENERGY_BAR:e}) and its CI {ci:.1e} off its file's (at most \
             {CI_BAR:e}); regenerate it with `{}` and record the card and the revision in \
             runs/provenance.json",
            dir.display(),
            rewrite_command(case)
        )
    })
}

/// A fresh output directory `name` in the target's scratch directory, its
/// earlier run's removed, for a test that reads back what a run writes.
pub(crate) fn fresh_output(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

/// `input` for `examples/hexs.toml`: what `[rasci] start = "input"` and
/// `transition_dipoles` check at setup of `examples/hexs_ground.toml`'s
/// output, over arrays of zeros.
pub(crate) fn hexs_input() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/dry/hexs_ground")
}

/// A copy of [`hexs_input`] in a directory `name`, its `rasscf.json`
/// through `edit`.
pub(crate) fn hexs_input_with(name: &str, edit: impl FnOnce(&mut serde_json::Value)) -> PathBuf {
    let dir = fresh_output(name);
    std::fs::create_dir(&dir).unwrap();
    for file in ["rasscf_orbitals.npy", "rasscf_ci.npy"] {
        std::fs::copy(hexs_input().join(file), dir.join(file)).unwrap();
    }
    let text = std::fs::read_to_string(hexs_input().join("rasscf.json")).unwrap();
    let mut record = serde_json::from_str(&text).unwrap();
    edit(&mut record);
    std::fs::write(dir.join("rasscf.json"), record.to_string()).unwrap();
    dir
}

/// A fresh `input` ([`fresh_output`]) holding water's SCF in cc-pVDZ, 24
/// orbitals, its arrays zeros and its record empty, for a dry budget,
/// which reads the arrays' headers alone.
pub(crate) fn water_scf_input(name: &str) -> PathBuf {
    let input = fresh_output(name);
    std::fs::create_dir_all(&input).unwrap();
    std::fs::write(input.join("scf.json"), "{}").unwrap();
    for (file, shape) in [
        ("orbitals.npy", &[24, 24][..]),
        ("orbital_energies.npy", &[24]),
    ] {
        let zeros = vec![0.0; shape.iter().product()];
        fb_io::npy::write_npy(&input.join(file), shape, &zeros).unwrap();
    }
    input
}

/// The round trip of step `S` through its `files` (`docs/step_files.md`,
/// "The round-trip tests"), the helper every step's round-trip test calls.
/// `text` is a config over `tests/data`'s geometries whose last table is
/// `[<S>]`, a bound step's dotted, `[scf.<S>]` (`hessian_response`'s `[scf.response]`), spelling neither `load`
/// nor `write`.
///
/// 1. **Run** `text` on `backing` with `write = true` in `[<S>]` into a
///    fresh `<name>_ran` ([`fresh_output`]): each of `files` is there.
/// 2. **Load** in a fresh plan, `input` that directory and `load = true`
///    beside `write = true`, into a fresh `<name>_loaded`: the run says it
///    loaded `S` and no other step, in [`Run::loaded`] and in
///    `timing.json`'s `loaded`, where the first run says none did; and it
///    writes like a step that ran, each of `files` the first run's bytes.
///    The steps the load needs beside it ([`Config::gauge`]) load too, from
///    the same directory: the run says it loaded those and `S`.
/// 3. **The refusals**, each `InvalidConfig` naming `[<S>]` at setup,
///    under a dry budget: the load with no `input`, each file missing from
///    `input`, and each `.npy` of the wrong shape (one more row).
///
/// Returns the two runs, written, for the caller's comparisons: `S`'s
/// `Output` bitwise wherever it is read from a file, and one downstream
/// product at its own bar.
pub(crate) fn round_trip<S: Step<MainBus>>(
    text: &str,
    backing: Backing,
    name: &str,
    files: &[&str],
) -> (Run, Run) {
    round_trip_reporting::<S>(text, backing, name, files, &[])
}

/// [`round_trip`], with `reports` among `files` exempt from step 2's
/// bytes: a file that also holds a report the loading run recomputes on
/// the card (`hessian.json`'s CPHF record and dipole derivative), which
/// is no read of a file. The caller compares such a file's read keys.
#[expect(
    clippy::too_many_lines,
    reason = "one round trip: every later parse and run is of the files the first one wrote"
)]
pub(crate) fn round_trip_reporting<S: Step<MainBus>>(
    text: &str,
    backing: Backing,
    name: &str,
    files: &[&str],
    reports: &[&str],
) -> (Run, Run) {
    let step = S::NAME;
    let last = text.rfind("\n[").map_or(0, |i| i + 1);
    // A step bound to the SCF's solution has its table under `[scf]`,
    // `hessian_response`'s as `[scf.response]`.
    let dotted = match step {
        "hessian_response" => "[scf.response]".to_owned(),
        _ => format!("[scf.{step}]"),
    };
    let header = if text[last..].starts_with(&dotted) {
        dotted
    } else {
        format!("[{step}]")
    };
    assert!(
        text[last..].starts_with(&header),
        "the round trip's config ends in {header}: {text}"
    );
    let parse = |keys: &str| {
        let mut config = Config::parse(&format!("{text}{keys}"), &geometry("")).unwrap();
        config.output = None;
        config
    };
    let beside = parse("load = true\nwrite = true\n").gauge(step);
    let loading = |input: Option<&PathBuf>| {
        let mut config = parse("load = true\nwrite = true\n");
        config.input = input.cloned();
        for upstream in beside {
            match *upstream {
                ScfStep::NAME => config.options_mut::<ScfStep>().load = true,
                CasscfStep::NAME => config.options_mut::<CasscfStep>().load = true,
                EomStep::NAME => config.options_mut::<EomStep>().load = true,
                other => panic!("{step}'s load needs {other}'s, which no round trip sets"),
            }
        }
        config
    };

    let ran_dir = fresh_output(&format!("{name}_ran"));
    let mut config = parse("write = true\n");
    config.output = Some(ran_dir.clone());
    let ran = run(config, backing).expect("the run writing the step's files");
    ran.write().unwrap();
    for file in files {
        assert!(ran_dir.join(file).is_file(), "{file} is written");
    }

    let loaded_dir = fresh_output(&format!("{name}_loaded"));
    let mut config = loading(Some(&ran_dir));
    config.output = Some(loaded_dir.clone());
    let loaded = run(config, backing).expect("the run loading the step");
    loaded.write().unwrap();
    for (run, dir, which) in [(&ran, &ran_dir, None), (&loaded, &loaded_dir, Some(step))] {
        let timing: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("timing.json")).unwrap())
                .unwrap();
        let steps = timing["steps"].as_array().unwrap();
        assert!(steps.iter().any(|s| s["name"] == step), "{step} is timed");
        for s in steps {
            let at = s["name"].as_str().unwrap();
            let want = which.is_some_and(|w| w == at || beside.contains(&at));
            assert_eq!(s["loaded"], want, "{}: {at}'s loaded", dir.display());
            assert_eq!(run.loaded(at), want, "{}: Run::loaded({at})", dir.display());
        }
    }
    for file in files.iter().filter(|f| !reports.contains(f)) {
        assert_eq!(
            std::fs::read(loaded_dir.join(file)).unwrap(),
            std::fs::read(ran_dir.join(file)).unwrap(),
            "the loaded step writes {file}'s bytes as read"
        );
    }

    let refused = |config: Config, why: &str| {
        let Err(error) = run(config, Backing::Dry) else {
            panic!("{why} is refused at setup");
        };
        assert_eq!(
            error.kind,
            ErrorKind::InvalidConfig,
            "{why}: {}",
            error.message
        );
        error.message
    };
    let named = |message: &str, table: &str| {
        assert!(
            message.starts_with(&format!("{table} load = true")),
            "{message}"
        );
    };
    let table = (beside.first()).map_or(header.clone(), |b| format!("[{b}]"));
    named(&refused(loading(None), "a load with no input"), &table);
    let upstream: Vec<PathBuf> = (std::fs::read_dir(&ran_dir).unwrap())
        .map(|e| e.unwrap().path())
        .filter(|p| {
            let file = p.file_name().unwrap().to_string_lossy().into_owned();
            !beside.is_empty() && p.is_file() && !files.contains(&&*file)
        })
        .collect();
    for file in files {
        let input = fresh_output(&format!("{name}_without"));
        std::fs::create_dir(&input).unwrap();
        for other in files.iter().filter(|f| *f != file) {
            std::fs::copy(ran_dir.join(other), input.join(other)).unwrap();
        }
        for path in &upstream {
            std::fs::copy(path, input.join(path.file_name().unwrap())).unwrap();
        }
        let message = refused(loading(Some(&input)), &format!("{file} missing"));
        named(&message, &header);
        assert!(
            message.contains(file) && message.contains("missing"),
            "{message}"
        );
        if file.ends_with(".npy") {
            for other in files {
                std::fs::copy(ran_dir.join(other), input.join(other)).unwrap();
            }
            let mut shape = fb_io::npy::read_npy_shape(&ran_dir.join(file)).unwrap();
            shape[0] += 1;
            let count = shape.iter().product();
            fb_io::npy::write_npy(&input.join(file), &shape, &vec![0.0; count]).unwrap();
            let message = refused(loading(Some(&input)), &format!("{file} of the wrong shape"));
            named(&message, &header);
            assert!(message.contains(file), "{message}");
        }
        std::fs::remove_dir_all(&input).unwrap();
    }
    (ran, loaded)
}

/// `config` run on the card, its SCF converged.
pub(crate) fn converged(config: Config) -> Run {
    let run = run(config, Backing::Real).expect("the chain runs");
    assert!(run.plan.output(ScfStep).converged());
    run
}

/// The SCF's energy and iterations of `run`.
pub(crate) fn energy(run: &Run) -> (f64, usize) {
    let scf = run.plan.output(ScfStep);
    (scf.energy(), scf.iterations())
}

/// Step `step`'s first scope row named `name` in `run`'s last execute,
/// and its index among the step's rows; `None` for neither.
pub(crate) fn scope<'r>(run: &'r Run, step: &str, name: &str) -> Option<(usize, &'r ScopeTime)> {
    let rows = &run.steps.iter().find(|t| t.name == step)?.scopes;
    rows.iter().enumerate().find(|(_, r)| r.name == name)
}

/// The largest `|a_i - b_i|` over the pairs of `a` and `b` (the shorter's
/// length), 0 for none; a NaN is passed over, as by [`f64::max`].
// Not `fb_core::testing::max_abs_diff`: that refuses unequal lengths and counts a NaN infinite.
pub(crate) fn max_abs_difference(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |m, (x, y)| m.max((x - y).abs()))
}

/// `buf`, on `device`, brought back on a stream of the test's own into a
/// pinned buffer of a ledger of its own.
pub(crate) fn download(device: i32, buf: &DeviceBuf<f64>) -> Vec<f64> {
    let ledger = fb_core_gpu::testing::ledger(&[0]).unwrap();
    fb_core_gpu::testing::download(&ledger.budget("test"), 0, &Stream::new(device), buf).unwrap()
}

/// The full symmetric matrix of the packed lower triangle `packed`.
pub(crate) fn unpack(packed: &[f64], n: usize) -> Vec<f64> {
    let mut full = packed[..triangle_len(n)].to_vec();
    full.resize(n * n, 0.0);
    unpack_lower(n, &mut full);
    full
}

/// The steps the orthogonalizer is unordered with and holds no lock with
/// at the defaults: all but the overlap, which it reads, the ERI, which
/// holds gpu0's lock too (`docs/memory.md`, "Step scratch"), and itself.
const UNORDERED: [&str; 3] = ["core_hamiltonian", "guess", "metric"];

/// On each of gpu0's slabs the orthogonalizer's region meets no region of
/// a step unordered with it and holding no lock with it; returns how many
/// such pairs were compared.
pub(crate) fn orthogonalizer_scratch_is_its_own(ledger: &Ledger) -> usize {
    let regions = ledger.regions();
    let mut compared = 0;
    for kind in [Kind::Device, Kind::Pinned] {
        let on = |step: &str| {
            regions
                .iter()
                .find(|r| r.gpu == 0 && r.kind == kind && r.step == step)
        };
        let Some(x) = on("orthogonalizer") else {
            continue;
        };
        for other in UNORDERED.iter().filter_map(|s| on(s)) {
            let apart =
                x.offset + x.bytes <= other.offset || other.offset + other.bytes <= x.offset;
            assert!(apart, "{kind:?}: {x:?} meets {other:?}");
            compared += 1;
        }
    }
    compared
}

/// This process's device memory on AMD cards, in bytes, from amdgpu's DRM
/// fdinfo: the `drm-memory-vram` of every open file of this process whose
/// `drm-driver` is `amdgpu`, counted once per `drm-client-id` (a file
/// duplicated into two descriptors is one client). The kernel keeps it per
/// file, so it is this process's alone: no other tenant of the card moves
/// it, as one moves the device's free memory, and it counts every buffer of
/// ours in VRAM, the budget's and a library's alike. `None` when the process
/// has no amdgpu file open: on CUDA, or before the runtime opened one.
pub(crate) fn amdgpu_process_vram() -> Option<u64> {
    let dir = std::fs::read_dir("/proc/self/fdinfo").ok()?;
    amdgpu_vram(
        dir.flatten()
            .filter_map(|entry| std::fs::read_to_string(entry.path()).ok()),
    )
}

/// [`amdgpu_process_vram`] over the fdinfo texts `files`.
pub(crate) fn amdgpu_vram(files: impl IntoIterator<Item = String>) -> Option<u64> {
    let mut clients = std::collections::BTreeMap::new();
    for text in files {
        let field = |key: &str| {
            text.lines()
                .find_map(|l| l.strip_prefix(key)?.strip_prefix(':'))
                .map(str::trim)
        };
        if field("drm-driver") != Some("amdgpu") {
            continue;
        }
        let (Some(id), Some(vram)) = (field("drm-client-id"), field("drm-memory-vram")) else {
            continue;
        };
        clients.insert(id.to_owned(), bytes_of(vram));
    }
    (!clients.is_empty()).then(|| clients.values().sum())
}

/// A DRM fdinfo memory value, `<n>` with an optional ` KiB`, ` MiB` or
/// ` GiB` unit, in bytes.
///
/// # Panics
/// If the value is not a number with one of those units.
pub(crate) fn bytes_of(value: &str) -> u64 {
    let (n, unit) = value.split_once(' ').unwrap_or((value, ""));
    let n: u64 = n.parse().expect("a DRM memory value is a count");
    n * match unit {
        "" => 1,
        "KiB" => 1 << 10,
        "MiB" => 1 << 20,
        "GiB" => 1 << 30,
        _ => panic!("a DRM memory unit: {value}"),
    }
}

/// `config` with `[mp2]` and `[hessian]`, the DF-MP2 Hessian
/// (`docs/mp2_hessian.md`): `frozen` orbitals out of the correlation,
/// `[scf.response]` at [`TIGHT_CPHF`], the DF-MP2 Hessian's request, and
/// no `[gradient]`, whose `terms` alone it reads.
// FULL CHAIN: a helper over its caller's config, loaded from a run directory (`loaded`) or a reference's.
pub(crate) fn mp2_hessian(mut config: Config, frozen: usize) -> Config {
    if !config.written::<Mp2Step>() {
        config.set_table("mp2", "").unwrap();
    }
    if !config.written::<fb_steps::Hessian<fb_steps::Scf>>() {
        config.set_table("hessian", "").unwrap();
    }
    config.options_mut::<HessianResponseStep>().tolerance = Some(TIGHT_CPHF);
    config.options_mut::<Mp2Step>().frozen_core = Some(frozen);
    config
}

/// The plan of `config`'s tables, budgeted and run on the card.
// FULL CHAIN: the graph of a config its caller built, loaded from a run directory (`loaded`) or a reference's.
pub(crate) fn planned_and_run(config: Config) -> Plan<MainBus> {
    let executor = Executor::new(config.resources.host_task_threads);
    let plan = plan(MainBus::setup(config, Backing::Real).expect("setup")).expect("the plan");
    plan.budget(&executor).expect("the plan budgets");
    plan.execute(&executor).expect("the steps run");
    plan
}

/// The least `[eri] mem_per_gpu` that holds every call of
/// `[mp2]` with `[hessian]`'s plan of `config` on `gpus` GPUs, read
/// from a dry setup: the gradient's chain's, `hessian_response`'s and the
/// three parts'.
pub(crate) fn mp2_hessian_least_eri(config: &Config, gpus: usize) -> u64 {
    let bus = MainBus::setup(config.clone(), Backing::Dry).unwrap();
    let shared = bus.shared();
    let (d, aux) = (&shared.dims, shared.aux.as_ref().unwrap());
    let frozen = shared.config.options::<Mp2Step>().frozen(d);
    let (n, o) = (d.n_ao, d.n_beta);
    let (a, v) = (o - frozen, n - o);
    [
        EriManager::jk_derivative_least(&d.eri, aux, o, 1),
        EriManager::jk_derivative_least(&d.eri, aux, 2, 1),
        EriManager::lambda_derivative_least(&d.eri, aux, (a, v), 1),
        EriManager::jk_least(&d.eri, (Some(o), 1), PassSize::new(6, 2)),
        EriManager::transform_least(&d.eri, (a, v)),
        EriManager::transform_derivative_least(&d.eri, aux, (a, v)),
        EriManager::lambda_least(&d.eri, (v, a)),
        EriManager::lambda_least(&d.eri, (a, v)),
        EriManager::transform_least(&d.eri, (n, o)),
        EriManager::coulomb_vector_least(&d.eri),
        EriManager::hessian_least(&d.eri, aux, o, 2),
        EriManager::three_center_least(&d.eri, aux, Columns::new(o, n), 2, gpus),
        EriManager::three_center_least(&d.eri, aux, Columns::new(v, a), 1, gpus),
    ]
    .into_iter()
    .map(|bytes| bytes.0 as u64)
    .fold(EriStep::least_mem_per_gpu(d, 2), u64::max)
}

/// The least `[mp2] mem_per_gpu` of the DF-MP2 Hessian on `n_aux`
/// aux functions, `a` active occupied and `v` virtual orbitals: the larger
/// of the density phase's least and one atom's first-order `B_ia`, three
/// slabs, with the response phase's least.
pub(crate) fn mp2_hessian_least_mp2(q: usize, a: usize, v: usize) -> u64 {
    fb_mp2::DensityPhase::least_bytes(q, a, v)
        .max(24 * q * a * v + fb_mp2::ResponsePhase::least_bytes(q, a, v)) as u64
}
