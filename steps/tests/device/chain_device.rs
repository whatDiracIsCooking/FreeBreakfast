//! The DF-RHF chain on a card (tier 4): every step of `fb-steps` through
//! [`fb_steps::run`], cc-pVDZ over cc-pVDZ-JKFIT, and over the acCD set
//! setup generates (`[eri] aux_basis = "acCD"`).
//!
//! The energies are the ones `experimental/rust/v0.0.2/README.md` recorded
//! (the prototype is removed; `git show b0935805:<path>` has it), each within 1.2e-12 of PySCF's DF-RHF over the same documents,
//! printed beside each. The bar on an energy is 1e-9 Eh, set by the loop's own
//! convergence: `[scf] energy_tolerance` is 1e-10 between two builds and
//! the commutator 1e-7, whose square bounds the energy's distance from the
//! stationary point, so a converged energy is a few 1e-11 from it, and two
//! runs that converge in different orders (batches, rings, GPUs, workers)
//! agree within the same. B's bar is 1e-10 of its largest element
//! (`docs/testing.md`, "The steps' tests"): the same three-centre integrals and the same unique
//! Cholesky factor, its triangular solve's forward error a modest multiple
//! of `ε κ(L)` on a metric whose condition water's JKFIT keeps under 1e5.
//!
//! One run each. A slow case (`docs/testing.md`, "Slow cases") says so in
//! its own comment and returns at once under `FREE_BREAKFAST_FAST_TESTS`.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's case lists and host reference, outside any step's body"
)]

use crate::common;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::{Backing, LockId};
use fb_core_gpu::flow::Bus;
use fb_orbital_opt::gdm::Algorithm;
use fb_scf::Accelerator;
use fb_steps::{Config, EriStep, MainBus, ScfStep, StabilityStep, for_each_pair, run};

use common::{BENZENE_ENERGY, ENERGY_BAR, ETHYLENE_ENERGY, WATER_ENERGY, converged, energy};
use fb_core::primitives::{lower_index, triangle_len};
use fb_core::testing::fast_tests;

/// `(file, recorded, PySCF)`: v0.0.2's recorded energy and PySCF's DF-RHF.
const WATER: (&str, f64, f64) = ("h2o.xyz", WATER_ENERGY, -76.026_751_140_542_9);
const BENZENE: (&str, f64, f64) = ("benzene.xyz", BENZENE_ENERGY, -230.721_729_270_919_78);
const ETHYLENE: (&str, f64, f64) = (
    "ethylene_meci856.xyz",
    ETHYLENE_ENERGY,
    -77.867_545_824_336_02,
);

/// The least `[eri] mem_per_gpu` of `config`'s plan at `ring`.
fn least(config: &Config, ring: usize) -> u64 {
    let bus = MainBus::setup(config.clone(), Backing::Dry).unwrap();
    EriStep::least_mem_per_gpu(&bus.shared().dims, ring)
}

/// `case` on one GPU against its recorded energy, its J/K calls one per
/// iteration (exact).
fn against_the_record((xyz, recorded, pyscf): (&str, f64, f64)) {
    let run = converged(common::chain(xyz));
    let (e, iterations) = energy(&run);
    assert_eq!(
        run.plan.output(EriStep).fitted().unwrap().passes(),
        iterations,
        "{xyz}: one J/K call per iteration"
    );
    println!(
        "{xyz}: E = {e:.12} in {iterations} iterations, |E - recorded| = {:.1e}, \
         |E - PySCF| = {:.1e}",
        (e - recorded).abs(),
        (e - pyscf).abs()
    );
    assert!(
        (e - recorded).abs() < ENERGY_BAR,
        "{xyz}: {e} against {recorded}"
    );
}

/// The first J/K call is given the guess's factor, not its D: on water,
/// benzene and ethylene the factor's rank is below the AOs and at least
/// the occupied orbitals (the SAD guess holds every electron in its
/// atoms' occupied shells), and each converges to its recorded energy at
/// the energy bar: the dropped eigenvalues are round-off, so the factor is
/// the guess's D and the start is the same.
///
/// Water and benzene also converge in the iterations they took from D (11
/// each, `main` at c35c6c9b), within one. Their DIIS never restarts, so a
/// start moved by round-off moves every later residual by round-off, and
/// the count changes only where a residual lands that close to its
/// threshold: by one at most. Ethylene's count carries no bar. Its DIIS
/// subspace goes singular and restarts, a decision round-off flips, so its
/// count is no function of the start: from this same factor on one
/// A100, the order of the J/K sums alone (the aux batch width, one GPU or
/// two) gives 50, 51, 53 and 54 iterations, each at the same energy to
/// 1e-13, around the 51 it took from D.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_first_pass_is_the_guesss_factor() {
    for ((xyz, recorded, _), from_d) in [(WATER, Some(11)), (BENZENE, Some(11)), (ETHYLENE, None)] {
        let run = converged(common::chain(xyz));
        let dims = &run.plan.bus().shared().dims;
        let (n, n_occ) = (dims.n_ao, dims.n_beta);
        let scf = run.plan.output(ScfStep);
        let (rank, iterations, e) = (scf.guess_rank(), scf.iterations(), scf.energy());
        println!(
            "{xyz}: the guess's factor of rank {rank} of {n} AOs, {n_occ} occupied; \
             {iterations} iterations, {from_d:?} from D, |E - recorded| = {:.1e}",
            (e - recorded).abs()
        );
        assert!(
            n_occ <= rank && rank < n,
            "{xyz}: rank {rank}, {n_occ} occupied of {n}"
        );
        assert!(
            (e - recorded).abs() < ENERGY_BAR,
            "{xyz}: {e} against {recorded}"
        );
        if let Some(from_d) = from_d {
            assert!(
                iterations.abs_diff(from_d) <= 1,
                "{xyz}: {iterations} iterations against {from_d} from D"
            );
        }
    }
}

/// Water's energy, the chain's representative: every step, one GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_energy_matches_the_recorded_one() {
    against_the_record(WATER);
}

/// Water's energy with every fp64 GEMM emulated at fp64's own 53 mantissa
/// bits (`[resources] fp64_emulation_bits`), against the recorded one at
/// the same bar: the emulated products are fp64-accurate
/// (`fb-core-gpu`'s `an_emulated_syrk_is_the_native_one`), so the loop
/// converges to the same stationary point. On a backend with no emulation
/// the run is native, and this is [`waters_energy_matches_the_recorded_one`].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_energy_with_emulated_fp64_gemms_matches_the_recorded_one() {
    let config = common::chain_with(WATER.0, "[resources]\nfp64_emulation_bits = 53\n");
    let (e, iterations) = energy(&converged(config));
    println!(
        "{}: E = {e:.12} in {iterations} iterations, emulated, |E - recorded| = {:.1e}",
        WATER.0,
        (e - WATER.1).abs()
    );
    assert!((e - WATER.1).abs() < ENERGY_BAR, "{e} against {}", WATER.1);
}

/// Water's dication, a closed shell by `[molecule] charge = 2` alone,
/// eight electrons in four orbitals, against PySCF's DF-RHF over the same
/// documents (`scf_reference.py`'s molecule built again at `charge = 2`,
/// whose neutral is [`WATER`]'s to 1e-13), at the energy bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_water_dications_energy_matches_pyscfs() {
    const PYSCF: f64 = -74.596_854_781_569_2;
    let mut config = common::chain("h2o.xyz");
    config.molecule.charge = 2;
    let run = converged(config);
    assert_eq!(run.plan.bus().shared().dims.n_beta, 4);
    let (e, iterations) = energy(&run);
    println!(
        "water's dication: E = {e:.12} in {iterations} iterations, |E - PySCF| = {:.1e}",
        (e - PYSCF).abs()
    );
    assert!((e - PYSCF).abs() < ENERGY_BAR, "{e} against {PYSCF}");
}

/// `[eri] aux_basis = "acCD"` over cc-pVDZ read from a path, the aux set
/// generated in setup, gives water the energy of compiled-in cc-pVDZ over
/// the committed cc-pVDZ-acCD-6-6 within 1e-10 Eh, `[scf]
/// energy_tolerance`: the two runs fit over the same aux shells
/// (`steps_host.rs`'
/// `accd_is_generated_from_a_path_read_basis_and_never_read_as_a_path`)
/// and the same orbital ones, and differ only in the guess, the path-read
/// set's SAD computed where the named one's is baked (the two within the
/// stamps' 1e-9), so both loops converge to one stationary point, each a
/// few 1e-11 from it (the module's bar), not along different batches.
/// The generated set's run logs its metric's pivot ratio once, a finite
/// lower bound on cond(M) of at least 1 (`EriManager::metric_pivots`),
/// and the committed set's, named, does not.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_generated_aux_basis_gives_the_committed_sets_energy() {
    let log = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("chain_device_accd.log");
    let _ = std::fs::remove_file(&log);
    fb_core::log::add_file_sink(&log).expect("the test's log opens");
    let orbital =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../data/basis/cc-pVDZ.json");
    let water = |basis: &str, aux: &str| {
        let mut config = common::config("h2o.xyz", basis, Some(aux));
        config.set_table("scf", "").unwrap();
        energy(&converged(config))
    };
    let (generated, n_generated) = water(&orbital.display().to_string(), "acCD");
    let (committed, n_committed) = water("cc-pvdz", "cc-pvdz-acCD-6-6");
    println!(
        "water, acCD: E = {generated:.12} in {n_generated} iterations, cc-pVDZ-acCD-6-6 \
         {committed:.12} in {n_committed}, |dE| = {:.1e}",
        (generated - committed).abs()
    );
    assert!(
        (generated - committed).abs() < 1e-10,
        "{generated} against {committed}"
    );
    fb_core::log::flush();
    let text = std::fs::read_to_string(&log).expect("the test's log reads");
    let ratios: Vec<f64> = text
        .lines()
        .filter_map(|l| l.split_once("; their ratio "))
        .filter_map(|(_, rest)| rest.split_once(" is a lower bound on cond(M)"))
        .map(|(ratio, _)| ratio.parse().expect("the ratio is a number"))
        .collect();
    println!("water, acCD: the metric's pivot ratio {ratios:?}");
    assert_eq!(ratios.len(), 1, "logged once, by the generated set's run");
    assert!(ratios[0].is_finite() && ratios[0] >= 1.0, "{ratios:?}");
}

/// Benzene and ethylene, whose DIIS subspace goes singular and restarts.
///
/// Slow (`docs/testing.md`, "Slow cases"): two larger SCFs, one restarting its
/// DIIS; `waters_energy_matches_the_recorded_one` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn benzenes_and_ethylenes_energies_match_the_recorded_ones() {
    if fb_core::testing::fast_tests() {
        return;
    }
    against_the_record(BENZENE);
    against_the_record(ETHYLENE);
}

/// Water at the least `mem_per_gpu` (many pair batches, aux batches past
/// the ring's depth, so every ring buffer is reused), NaN-filled, then at
/// both rings' depth 1: each holds the default's energy, so a ring buffer
/// rewritten before its reader ran shows here.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn forced_batches_and_rings_of_one_give_waters_energy() {
    let default = converged(common::chain(WATER.0));
    let (e0, _) = energy(&default);
    {
        let eri = default.plan.output(EriStep);
        let eri = eri.fitted().unwrap();
        assert_eq!(eri.jk_width(), eri.n_aux(), "one aux batch by default");
    }
    drop(default);
    for ring in [2, 1] {
        let mut config = common::chain(WATER.0);
        let at = least(&config, ring);
        let eri = config.options_mut::<EriStep>();
        (eri.mem_per_gpu, eri.ring) = (Some(at), ring);
        config.resources.nan_fill = true;
        let run = converged(config);
        let (e, iterations) = energy(&run);
        let eri = run.plan.output(EriStep);
        let eri = eri.fitted().unwrap();
        println!(
            "ring {ring} at {at} B: {} pair batches of {} columns, aux batches of {} of {}; \
             E in {iterations} iterations, |E - default| = {:.1e}",
            eri.batches(),
            eri.width(),
            eri.jk_width(),
            eri.n_aux(),
            (e - e0).abs()
        );
        assert!(eri.batches() > 6, "the build is batched");
        assert!(eri.jk_width() * 4 < eri.n_aux(), "the passes are batched");
        assert!((e - e0).abs() < ENERGY_BAR, "ring {ring}: {e} against {e0}");
    }
}

/// Benzene on two GPUs (two logical ones on device 0, then every count of
/// real ones up to four), each share one aux batch and then forced
/// batches, NaN-filled, on two workers and on eight: each the energy of
/// one GPU.
///
/// Slow (`docs/testing.md`, "Slow cases"): benzene's loop on every list of GPUs
/// and forced batches;
/// `the_water_cation_on_two_gpus_and_replayed_holds_its_energy` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn several_gpus_give_benzenes_energy_on_one() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let (one, _) = energy(&converged(common::chain(BENZENE.0)));
    assert!((one - BENZENE.1).abs() < ENERGY_BAR);
    let mut lists = vec![vec![0, 0]];
    let seen = fb_core_gpu::device::device_count().unwrap();
    lists.extend((2..=seen.min(4)).map(|n| (0..n).collect::<Vec<i32>>()));
    let forced = least(&common::chain(BENZENE.0), 2) * 3 / 2;
    for devices in lists {
        for (mem_per_gpu, threads) in [(None, 8), (Some(forced), 2)] {
            let mut config = common::chain(BENZENE.0);
            config.options_mut::<EriStep>().mem_per_gpu = mem_per_gpu;
            config.resources.devices.clone_from(&devices);
            (
                config.resources.nan_fill,
                config.resources.host_task_threads,
            ) = (true, threads);
            let run = converged(config);
            let (e, iterations) = energy(&run);
            println!(
                "devices {devices:?}, mem_per_gpu {mem_per_gpu:?}, {threads} workers: E in \
                 {iterations} iterations, {} pair batches, |E - one GPU| = {:.1e}",
                run.plan.output(EriStep).fitted().unwrap().batches(),
                (e - one).abs()
            );
            assert!(
                (e - one).abs() < ENERGY_BAR,
                "{devices:?}: {e} against {one}"
            );
        }
    }
}

/// `sync_stages` times the SCF's loop by stage: water on one GPU, on two
/// logical ones, and its cation's doublet (ROHF) on those, each run's
/// `loop` scope with the turn's stages as its children, every one closed
/// once a pass or a turn and `publish` once, and the same rows in
/// `timing.json` with their host waits; the binary's line gives each
/// stage's mean. Without the switch the rows are there and the line is
/// not.
///
/// **The bar on the stages' sum.** The stages are consecutive scopes on
/// the step's thread, so they lie inside the loop's span and never
/// overlap: their sum is at most the loop's total, exactly. What the sum
/// misses is the host code between one stage's last clock read and the
/// next one's first, one gap a boundary, `Σ count + 1` of them: the closed
/// row's update and the next row's search over the step's few rows under
/// the tree's uncontended lock, a `sync_meter` read, and the loop's
/// statements between stages (the DIIS ring's advance, the pass's sums
/// formed, a `Turn` built). Tier 4 builds this case unoptimized, where
/// that is about ten microseconds a boundary, not the few of a release
/// build; [`STAGE_GAP`] a boundary is five times it. No work waits
/// between stages: every host wait of the loop, the second GPU's
/// included, lies in one of its children (`reduce` joins the GPUs'
/// fragments, the J/K call's stages end over every GPU's stream, `read`
/// takes the turn's one wait). So the gap is host code alone,
/// and what else can land in it is the thread runnable but descheduled,
/// which no wall bar bounds: on a box at a load of eight a core, one
/// gap's deschedule is several scheduler slices, and how many land in
/// gaps rather than stages is chance. So the case does not assume it but
/// reads it: the step's thread's run-queue wait, the kernel's
/// `run_delay` from `/proc/thread-self/schedstat`, read by [`Waits`] on
/// that thread as the loop's row is printed, after the loop's last gap.
/// It counts from the thread's birth, so it holds every gap's deschedule
/// and also the stages' and the earlier steps': on an idle box it is
/// microseconds, on a loaded one it loosens the bar by what the scheduler
/// took from this thread, never by less than the gaps lost. The bar is the
/// two, `STAGE_GAP · (Σ count + 1) + wait`, and holds on any load by
/// construction. What it still fails is time off the thread's core that
/// it did not wait for in a run queue: a host wait or a sleep outside
/// every stage, more than the bar. The syncs move no number: each run's
/// energy is the unmeasured run's at the energy bar.
///
/// Slow: `waters_energy_matches_the_recorded_one` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "the child process's runs and the parent's reading of its log, in one case by design"
)]
fn sync_stages_times_the_loop_by_stage() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    const STAGES: [&str; 9] = [
        "broadcast",
        "contract",
        "reduce",
        "fock",
        "diis",
        "eigensolve",
        "density",
        "read",
        "publish",
    ];
    // The process's logger is whichever is set first, and in the batch an
    // earlier case's first line sets `fb_core`'s: so the case runs in a
    // child of this binary, which sets [`WAITS`] before anything logs.
    if std::env::var_os(CHILD).is_none() {
        // Its whole libtest path: the binary holds a module a former file.
        let name = "chain_device::sync_stages_times_the_loop_by_stage";
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                name,
                "--exact",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .output()
            .expect("the case's child process starts");
        let (out, err) = (
            String::from_utf8_lossy(&child.stdout),
            String::from_utf8_lossy(&child.stderr),
        );
        for line in out.lines().filter(|l| l.starts_with("devices ")) {
            println!("{line}");
        }
        assert!(
            child.status.success(),
            "the case in its child process: {}\n{out}\n{err}",
            child.status
        );
        // A filter that matched nothing would exit 0 having run nothing.
        assert!(out.contains("running 1 test"), "{out}");
        return;
    }
    log::set_logger(&WAITS).expect("the child's first logger is the case's");
    log::set_max_level(log::LevelFilter::Debug);
    let plain = converged(common::chain(WATER.0));
    let (at, _) = common::scope(&plain, "scf", "loop").expect("the loop is a scope");
    let names = |run: &fb_steps::Run, at: usize| -> Vec<&'static str> {
        let rows = &run.steps.iter().find(|t| t.name == "scf").unwrap().scopes;
        rows.iter()
            .filter(|r| r.parent == Some(at) && r.gpu.is_none())
            .map(|r| r.name)
            .collect()
    };
    assert_eq!(names(&plain, at), STAGES, "the unmeasured loop's stages");
    let by_stage = |run: &fb_steps::Run| {
        (run.report().iter()).any(|l| l.starts_with("scf: the loop by stage"))
    };
    assert!(!by_stage(&plain), "no stage line without sync_stages");
    let (closed, _) = energy(&plain);
    let cation = |config: &mut Config| {
        (config.molecule.charge, config.molecule.multiplicity) = (1, 2);
    };
    let mut open = common::chain(WATER.0);
    cation(&mut open);
    let (open, _) = energy(&converged(open));
    for (devices, doublet) in [(vec![0], false), (vec![0, 0], false), (vec![0, 0], true)] {
        let mut config = common::chain(WATER.0);
        config.resources.devices.clone_from(&devices);
        config.sync_stages = true;
        if doublet {
            cation(&mut config);
        }
        let dir = common::fresh_output(&format!("sync_stages_{}{doublet}", devices.len()));
        config.output = Some(dir.clone());
        let run = converged(config);
        let scf = run.plan.output(ScfStep);
        let (e, expected) = (scf.energy(), if doublet { open } else { closed });
        assert!((e - expected).abs() < ENERGY_BAR, "{e} against {expected}");
        let (at, lp) = common::scope(&run, "scf", "loop").expect("the loop is a scope");
        let rows = &run.steps.iter().find(|t| t.name == "scf").unwrap().scopes;
        let stages: Vec<_> = (rows.iter())
            .filter(|r| r.parent == Some(at) && r.gpu.is_none())
            .collect();
        assert_eq!(names(&run, at), STAGES, "the stages, in the turn's order");
        let (turns, passes) = (scf.iterations() as u64, scf.jk_passes() as u64);
        for r in &stages {
            let once = match r.name {
                "publish" => 1,
                "broadcast" | "contract" | "reduce" => passes,
                _ => turns,
            };
            assert_eq!(
                r.count, once,
                "stage '{}' closes once a pass or a turn",
                r.name
            );
        }
        let sum: std::time::Duration = stages.iter().map(|r| r.total).sum();
        let boundaries = stages.iter().map(|r| r.count).sum::<u64>() + 1;
        let line = format!(
            "step 'scf': loop: {} ×, {:.3?}; {} syncs, {:.3?} blocked",
            lp.count, lp.total, lp.syncs, lp.blocked
        );
        let wait = {
            let mut waits = WAITS.0.lock().unwrap();
            let at = (waits.iter().position(|(l, _)| *l == line))
                .expect("the loop's row printed on the step's thread");
            waits.swap_remove(at).1
        };
        let bar = STAGE_GAP * u32::try_from(boundaries).unwrap() + wait;
        println!(
            "devices {devices:?}, doublet {doublet}: the loop took {:.3?} in {turns} turns, its \
             stages {sum:.3?}, {:.3?} outside them over {boundaries} boundaries (bar {bar:.3?}, \
             {wait:.3?} of it the thread's run-queue wait); {} syncs, {:.3?} blocked",
            lp.total,
            lp.total.saturating_sub(sum),
            lp.syncs,
            lp.blocked
        );
        assert!(sum <= lp.total, "the stages lie inside the loop");
        assert!(lp.total - sum <= bar, "the stages are the loop's time");
        assert!(by_stage(&run), "the binary's stage line");

        run.write().unwrap();
        let timing: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("timing.json")).unwrap())
                .unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let step = (timing["steps"].as_array().unwrap().iter())
            .find(|s| s["name"] == "scf")
            .unwrap();
        let written = (step["scopes"].as_array().unwrap().iter())
            .find(|r| r["name"] == "loop")
            .unwrap();
        assert_eq!(written["total"], lp.total.as_nanos() as u64);
        assert_eq!(written["syncs"], lp.syncs);
        let children = written["scopes"].as_array().unwrap();
        for r in &stages {
            let w = children.iter().find(|c| c["name"] == r.name).unwrap();
            assert_eq!(w["total"], r.total.as_nanos() as u64, "{}", r.name);
            assert_eq!(w["count"], r.count, "{}", r.name);
        }
    }
}

/// The time a stage boundary may take outside every stage
/// ([`sync_stages_times_the_loop_by_stage`]'s bar).
const STAGE_GAP: std::time::Duration = std::time::Duration::from_micros(50);

/// The run-queue wait of the thread that prints a step's `loop` row, by
/// the row's line ([`sync_stages_times_the_loop_by_stage`]'s bar). The
/// scope collector prints a step's rows on the step's own thread when its
/// `compute` returns, so the logger reads that thread's schedstat after
/// the loop's last gap. It reads the file for a `loop` row only, outside
/// the loop, and prints the run's lines at info and above, as `fb_core`'s
/// logger would.
struct Waits(std::sync::Mutex<Vec<(String, std::time::Duration)>>);

/// The case's logger.
static WAITS: Waits = Waits(std::sync::Mutex::new(Vec::new()));

/// Set in [`sync_stages_times_the_loop_by_stage`]'s child process, which
/// runs the case's body.
const CHILD: &str = "FB_SYNC_STAGES_CHILD";

impl log::Log for Waits {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.target() == "fb_core_gpu::flow::scope" || metadata.level() <= log::Level::Info
    }

    fn log(&self, record: &log::Record<'_>) {
        if record.level() <= log::Level::Info {
            println!("[{}] {}", record.level(), record.args());
        }
        if record.target() != "fb_core_gpu::flow::scope" {
            return;
        }
        let line = record.args().to_string();
        if !line.starts_with("step 'scf': loop: ") {
            return;
        }
        let stat = std::fs::read_to_string("/proc/thread-self/schedstat")
            .expect("the kernel's schedstat for this thread");
        // `exec_runtime run_delay timeslices`, nanoseconds for the first two.
        let delay = stat.split_whitespace().nth(1).and_then(|d| d.parse().ok());
        let delay = delay.expect("schedstat's run_delay");
        let wait = std::time::Duration::from_nanos(delay);
        self.0.lock().unwrap().push((line, wait));
    }

    fn flush(&self) {}
}

/// The executor's worker count moves no result: water on one worker and on
/// eight, NaN-filled, gives the same energy, so a step that read a slot
/// before its writer finished, or a lock taken out of order, shows here.
/// On eight workers, the lock acquisitions the execute records: every
/// step's in rank order, gpu0's three holders (the orthogonalizer, `eri`
/// and the SCF) never running at once, and no take of a lock contended,
/// the step semaphores holding each step's locks before its body.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_worker_count_does_not_move_waters_energy() {
    let at = |threads: usize| {
        let mut config = common::chain(WATER.0);
        (
            config.resources.host_task_threads,
            config.resources.nan_fill,
        ) = (threads, true);
        converged(config)
    };
    let ((one, n1), eight) = (energy(&at(1)), at(8));
    let (e8, n8) = energy(&eight);
    println!(
        "one worker: E in {n1} iterations; eight: in {n8}; |E1 - E8| = {:.1e}",
        (one - e8).abs()
    );
    assert!((one - e8).abs() < ENERGY_BAR && (one - WATER.1).abs() < ENERGY_BAR);

    let steps = &eight.steps;
    for t in steps {
        assert!(
            t.locks.windows(2).all(|w| w[0] < w[1]),
            "{}: {:?} out of rank order",
            t.name,
            t.locks
        );
        assert!(t.began <= t.held && t.held <= t.released && t.released <= t.ended);
    }
    let gpu0: Vec<_> = steps
        .iter()
        .filter(|t| t.locks.contains(&LockId::Gpu(0)))
        .collect();
    let mut names: Vec<_> = gpu0.iter().map(|t| t.name).collect();
    names.sort_unstable();
    assert_eq!(names, ["eri", "orthogonalizer", "scf"]);
    for (i, x) in gpu0.iter().enumerate() {
        for y in &gpu0[i + 1..] {
            assert!(
                x.ended <= y.began || y.ended <= x.began,
                "{} and {} ran on gpu0 at once",
                x.name,
                y.name
            );
        }
    }
    assert_eq!(
        eight.plan.bus().locks().contended_takes(),
        0,
        "a take of a lock found it held"
    );
    println!(
        "{}",
        steps
            .iter()
            .filter(|t| !t.locks.is_empty())
            .map(|t| format!(
                "{}: {:?} held {:?}..{:?}",
                t.name, t.locks, t.held, t.released
            ))
            .collect::<Vec<_>>()
            .join("; ")
    );
}

/// A replay of water at the same dimensions starts from the orbitals the
/// run left, converges to its energy again, and allocates nothing: the
/// ledger's count is unchanged, exactly. B is built again, so the passes
/// are counted again: the replay's equal its iterations, exactly. With no
/// key every row of water's B is resident, so the build placed it on the
/// card and the host never held it; the replay's build places it again.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_replay_gives_waters_energy_and_allocates_nothing() {
    let mut run = converged(common::chain(WATER.0));
    let (first, n_first) = energy(&run);
    let allocations = run.plan.bus().ledger().allocations();
    {
        let eri = run.plan.output(EriStep);
        let eri = eri.fitted().unwrap();
        assert_eq!(eri.resident_rows(), [eri.n_aux()], "every row resident");
        assert!(
            run.plan.bus().ledger().released("eri") == 0 && eri.b().is_none(),
            "the host never held B"
        );
    }
    run.replay().expect("the replay runs");
    assert!(
        run.plan.output(EriStep).fitted().unwrap().b().is_none(),
        "and again after the replay's build"
    );
    let (again, n_again) = energy(&run);
    println!(
        "first: {n_first} iterations; replay: {n_again}, |E - first| = {:.1e}; {allocations} \
         allocations",
        (again - first).abs()
    );
    assert!(run.plan.output(ScfStep).converged());
    assert!((again - first).abs() < ENERGY_BAR);
    assert!(
        n_again < n_first,
        "the replay starts from the converged orbitals"
    );
    assert_eq!(run.plan.bus().ledger().allocations(), allocations);
    assert_eq!(
        run.plan.output(EriStep).fitted().unwrap().passes(),
        n_again,
        "the replay's J/K calls, one per iteration"
    );
}

/// Water's B against PySCF's `L⁻¹ (P|mn)` over the same documents
/// (`tests/data/b_reference.py`), element for element at each pair
/// column's AOs: a column of B mapped to the wrong pair, or a fit against
/// the wrong factor, shows here and in no energy.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_b_matches_pyscf() {
    let config = common::config(WATER.0, "cc-pvdz", Some("cc-pvdz-jkfit"));
    let run = run(config, Backing::Real).unwrap();
    let shared = run.plan.bus().shared();
    let eri = run.plan.output(EriStep);
    let eri = eri.fitted().unwrap();
    let (n_aux, n_col) = (eri.n_aux(), eri.n_col());
    let reference = fb_io::npy::read_npy(&common::data("b_h2o_cc-pvdz_cc-pvdz-jkfit.npy")).unwrap();
    assert_eq!(reference.shape, [n_aux, triangle_len(shared.dims.n_ao)]);
    // Each pair column's AOs, in B's order: the classes ascending, each
    // class's pairs in the walk's order, a pair's columns bra-major.
    let classes = &shared.dims.eri.classes;
    let mut first: Vec<usize> = classes
        .iter()
        .scan(0, |at, c| {
            let here = *at;
            *at += c.n_pair * c.sph();
            Some(here)
        })
        .collect();
    let mut aos = vec![(0usize, 0usize); n_col];
    for_each_pair(&shared.basis, |la, lb, bra, ket| {
        let c = classes
            .iter()
            .position(|c| (c.la, c.lb) == (la, lb))
            .unwrap();
        let (a0, b0) = (
            shared.basis.ao_offset_sphe(bra) as usize,
            shared.basis.ao_offset_sphe(ket) as usize,
        );
        let mut col = first[c];
        for ia in 0..(2 * la + 1) as usize {
            for ib in 0..(2 * lb + 1) as usize {
                aos[col] = (a0 + ia, b0 + ib);
                col += 1;
            }
        }
        first[c] = col;
    });
    let (b, _) = eri.b_whole().unwrap();
    let (mut largest, mut worst) = (0.0f64, 0.0f64);
    for (col, &(m, n)) in aos.iter().enumerate() {
        let p = lower_index(m.max(n), m.min(n));
        for q in 0..n_aux {
            let want = reference.data[q + n_aux * p];
            largest = largest.max(want.abs());
            worst = worst.max((b[q * n_col + col] - want).abs());
        }
    }
    println!("B: {n_aux} x {n_col}, max |B| = {largest:.6}, max |B - PySCF| = {worst:.1e}");
    assert!(largest > 0.1 && !worst.is_nan() && worst <= 1e-10 * largest);
}

/// `xyz`'s chain with `[eri] fp32_copy` and `[scf] fp32_until` at `bar`
/// against the fp64 loop's, from the SAD start: the fp64 run has no fp32
/// turn and one J/K call per iteration, the loop as without the key; the
/// mixed run's first `0 < k < iterations` turns are fp32, so the switch
/// comes before convergence, and its energy is the fp64 run's within the
/// run's own `[scf] energy_tolerance`, both converged on fp64 passes to it.
/// The fp32 and fp64 iteration counts are printed, and the fp32 count and
/// `[scf] max_fp32_iterations` returned.
fn mixed_against_fp64(xyz: &str, bar: f64) -> (usize, usize) {
    let plain = converged(common::chain(xyz));
    let (e64, n64) = energy(&plain);
    let fp32_alone = plain.plan.output(ScfStep).fp32_iterations();
    assert_eq!(fp32_alone, 0, "{xyz}: no fp32 turn without the key");
    assert_eq!(
        plain.plan.output(EriStep).fitted().unwrap().passes(),
        n64,
        "{xyz}: one pass a turn"
    );
    drop(plain);
    let mut config = common::chain(xyz);
    config.options_mut::<EriStep>().fp32_copy = true;
    let scf_table = config.options_mut::<ScfStep>();
    scf_table.fp32_until = bar;
    let (tolerance, cap) = (scf_table.energy_tolerance, scf_table.max_fp32_iterations);
    let mixed = converged(config);
    let (e, n) = energy(&mixed);
    let fp32 = mixed.plan.output(ScfStep).fp32_iterations();
    println!(
        "{xyz}, fp32_until {bar:.0e}: {fp32} fp32 and {} fp64 iterations against {n64} fp64 \
         alone; |E - fp64 run| = {:.1e}",
        n - fp32,
        (e - e64).abs()
    );
    assert!(0 < fp32 && fp32 < n, "{xyz}: {fp32} fp32 turns of {n}");
    assert!(
        (e - e64).abs() < tolerance,
        "{xyz}: {e} against the fp64 run's {e64}"
    );
    (fp32, cap)
}

/// The mixed loop on water at the default bar, 1e-3, which its fp32
/// residual crosses (`docs/programming_model.md`, "The MainBus and its
/// steps"), so the bar switches before `[scf] max_fp32_iterations`:
/// [`mixed_against_fp64`].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_mixed_loop_gives_the_fp64_loops_energy() {
    let (fp32, cap) = mixed_against_fp64(WATER.0, 1e-3);
    assert!(fp32 < cap, "{fp32} fp32 turns, the cap {cap}");
}

/// The cap: benzene's fp32 residual stops falling at a few 1e-4, so a
/// bar of 1e-8 is never reached and the loop switches after its `[scf]
/// max_fp32_iterations`-th fp32 turn, the default, then converges to the
/// fp64 loop's energy: [`mixed_against_fp64`].
///
/// Slow (`docs/testing.md`, "Slow cases"): benzene's mixed and fp64 loops;
/// `the_mixed_loop_gives_the_fp64_loops_energy` is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_bar_under_the_floor_switches_at_the_cap() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let (fp32, cap) = mixed_against_fp64(BENZENE.0, 1e-8);
    assert_eq!(fp32, cap, "the switch after the cap's fp32 turn");
}

/// `[scf] accelerator = "ediis+cdiis"` against the default loop, from the
/// SAD start, on water and benzene, each alone and with `[eri]
/// fp32_copy`: every run converges, to the default fp64 loop's energy
/// within the run's own `[scf] energy_tolerance` (both converged to it on
/// fp64 passes), and the iteration counts are printed beside the
/// default's. The option's EDIIS turns are the few above `ediis_above`;
/// below `cdiis_below` the loop is CDIIS's, so a tie within a few turns
/// is what is expected (`ScfStep`'s module doc).
///
/// Slow (`docs/testing.md`, "Slow cases"): water's and benzene's loops, each
/// alone and with fp32 copies; `ediis_finds_stretched_f2s_lower_solution` is
/// its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ediis_converges_to_the_default_loops_energy() {
    if fb_core::testing::fast_tests() {
        return;
    }
    for xyz in [WATER.0, BENZENE.0] {
        let plain = converged(common::chain(xyz));
        let (e0, n0) = energy(&plain);
        drop(plain);
        for fp32 in [false, true] {
            let mut config = common::chain(xyz);
            config.options_mut::<EriStep>().fp32_copy = fp32;
            let table = config.options_mut::<ScfStep>();
            table.accelerator = Accelerator::EdiisCdiis;
            let tolerance = table.energy_tolerance;
            let run = converged(config);
            let (e, n) = energy(&run);
            println!(
                "{xyz}, ediis+cdiis, fp32_copy {fp32}: {n} iterations ({} fp32) against the \
                 default's {n0}; |E - default| = {:.1e}",
                run.plan.output(ScfStep).fp32_iterations(),
                (e - e0).abs()
            );
            assert!((e - e0).abs() < tolerance, "{xyz}: {e} against {e0}");
        }
    }
}

/// The case the option is for: F2 stretched to 3.0 Å from SAD, where the
/// default loop converges in 15 turns to an RHF solution 24 mEh above the
/// one `"ediis+cdiis"` reaches in 10 (GH200, cc-pVDZ over cc-pVDZ-JKFIT):
/// CDIIS minimises the residual, not the energy, and lands on the higher
/// stationary point. Both converge; EDIIS's is lower by more than 1e-2 Eh,
/// a gap a thousand times the loop's convergence.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ediis_finds_stretched_f2s_lower_solution() {
    let xyz = "f2_stretched.xyz";
    let (e0, n0) = energy(&converged(common::chain(xyz)));
    let mut config = common::chain(xyz);
    config.options_mut::<ScfStep>().accelerator = Accelerator::EdiisCdiis;
    let (e, n) = energy(&converged(config));
    println!("{xyz}: cdiis {e0:.10} in {n0}, ediis+cdiis {e:.10} in {n}");
    assert!(e < e0 - 1e-2, "{e} against {e0}");
}

/// `"gdm"` and `"diis+gdm"` from SAD: water and benzene converge to the
/// default loop's energy within `energy_tolerance` (the loops' two
/// stationary points are one, each converged to it), and every accepted
/// GDM turn's energy, and the converged one's, is at most its reference's
/// plus the J/K call's rounding: `√N ε |E|` over the `N = n_ao²` terms of
/// `tr D (H + F)`, `n_ao ε |E|`, 4e-13 Eh for water and 6e-12 Eh for
/// benzene. A GDM turn is one J/K call, so the calls are the iterations.
///
/// Slow (`docs/testing.md`, "Slow cases"): water's and benzene's loops under
/// two accelerators;
/// `diis_then_gdm_converges_at_meci_ethylene_and_stretched_f2` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn gdm_converges_to_the_default_loops_energy() {
    if fb_core::testing::fast_tests() {
        return;
    }
    for xyz in [WATER.0, BENZENE.0] {
        let plain = converged(common::chain(xyz));
        let (e0, n0) = energy(&plain);
        drop(plain);
        for algorithm in [Algorithm::Gdm, Algorithm::DiisGdm] {
            let mut config = common::chain(xyz);
            let table = config.options_mut::<ScfStep>();
            table.algorithm = algorithm;
            let tolerance = table.energy_tolerance;
            let run = converged(config);
            let (e, n) = energy(&run);
            let scf = run.plan.output(ScfStep);
            let n_ao = run.plan.bus().shared().dims.n_ao;
            let bar = n_ao as f64 * f64::EPSILON * e.abs();
            println!(
                "{xyz}, {algorithm:?}: {n} iterations ({} GDM) against the default's {n0}; \
                 |E - default| = {:.1e}; largest rise {:.1e} against {bar:.1e}",
                scf.gdm_iterations(),
                (e - e0).abs(),
                scf.largest_rise()
            );
            assert_eq!(
                run.plan.output(EriStep).fitted().unwrap().passes(),
                n,
                "{xyz}: one J/K call per iteration"
            );
            assert!(scf.gdm_iterations() > 0, "{xyz}: GDM turns");
            assert!((e - e0).abs() < tolerance, "{xyz}: {e} against {e0}");
            assert!(
                scf.largest_rise() <= bar,
                "{xyz}: a rise of {}",
                scf.largest_rise()
            );
        }
    }
}

/// The cases GDM is for, under `"diis+gdm"` from SAD: ethylene at its
/// MECI geometry and F2 stretched to 3.0 Å both converge; the turns, J/K
/// calls and energies are printed (no bar on which F2 solution).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn diis_then_gdm_converges_at_meci_ethylene_and_stretched_f2() {
    for xyz in [ETHYLENE.0, "f2_stretched.xyz"] {
        let mut config = common::chain(xyz);
        config.options_mut::<ScfStep>().algorithm = Algorithm::DiisGdm;
        let run = converged(config);
        let (e, n) = energy(&run);
        let scf = run.plan.output(ScfStep);
        let passes = run.plan.output(EriStep).fitted().unwrap().passes();
        println!(
            "{xyz}, diis+gdm: E = {e:.10} in {n} iterations ({} GDM), {passes} J/K calls",
            scf.gdm_iterations()
        );
        assert!(scf.converged() && scf.gdm_iterations() > 0, "{xyz}");
    }
}

/// `"trah"` and `"diis+trah"` from SAD: water and benzene converge to the
/// default loop's energy within `energy_tolerance` (one stationary point,
/// each loop converged to it), every accepted TRAH step's energy, and the
/// converged one's, is at most its reference's plus the J/K call's
/// rounding, `n_ao ε |E|` (GDM's bar, 4e-13 Eh for water and 6e-12 Eh for
/// benzene), and the passes the step counts are the ERI step's (exact).
/// The macro-iterations and J/K calls are printed beside the default's.
///
/// Slow (`docs/testing.md`, "Slow cases"): water's and benzene's loops under
/// two accelerators; `trah_reaches_a_minimum_at_meci_ethylene_and_stretched_f2`
/// is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn trah_converges_to_the_default_loops_energy() {
    if fb_core::testing::fast_tests() {
        return;
    }
    for xyz in [WATER.0, BENZENE.0] {
        let plain = converged(common::chain(xyz));
        let (e0, n0) = energy(&plain);
        drop(plain);
        for algorithm in [Algorithm::Trah, Algorithm::DiisTrah] {
            let mut config = common::chain(xyz);
            let table = config.options_mut::<ScfStep>();
            table.algorithm = algorithm;
            let tolerance = table.energy_tolerance;
            let run = converged(config);
            let (e, n) = energy(&run);
            let scf = run.plan.output(ScfStep);
            let n_ao = run.plan.bus().shared().dims.n_ao;
            let bar = n_ao as f64 * f64::EPSILON * e.abs();
            println!(
                "{xyz}, {algorithm:?}: E = {e:.12} in {n} iterations, {} macro-iterations, {} \
                 J/K calls, against the default's {n0}; |E - default| = {:.1e}; largest rise \
                 {:.1e} against {bar:.1e}",
                scf.macro_iterations(),
                scf.jk_passes(),
                (e - e0).abs(),
                scf.largest_rise()
            );
            assert_eq!(
                run.plan.output(EriStep).fitted().unwrap().passes(),
                scf.jk_passes(),
                "{xyz}: the passes counted"
            );
            assert!(scf.macro_iterations() > 0, "{xyz}: TRAH's macro-iterations");
            assert!((e - e0).abs() < tolerance, "{xyz}: {e} against {e0}");
            assert!(
                scf.largest_rise() <= bar,
                "{xyz}: a rise of {}",
                scf.largest_rise()
            );
        }
    }
}

/// The cases TRAH is for, under `"trah"` from SAD: ethylene at its
/// MECI geometry and F2 stretched to 3.0 Å converge, no accepted step
/// rises above its reference by more than the pass's rounding (as
/// `trah_converges_to_the_default_loops_energy`), and the stability check
/// at the result finds no eigenvalue of the orbital Hessian below
/// `−[scf.stability] tolerance`: TRAH reaches a minimum, where the default
/// loop's F2 is a saddle point (`stability_device.rs`). The energies,
/// macro-iterations, J/K calls and lowest eigenvalues are printed.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn trah_reaches_a_minimum_at_meci_ethylene_and_stretched_f2() {
    for xyz in [ETHYLENE.0, "f2_stretched.xyz"] {
        let config = common::chain_with(xyz, "[scf]\nalgorithm = \"trah\"\n[scf.stability]\n");
        let tolerance = config.options::<StabilityStep>().tolerance;
        let run = converged(config);
        let (e, n) = energy(&run);
        let scf = run.plan.output(ScfStep);
        let stability = run.plan.output(StabilityStep);
        let stability = stability.singlet().unwrap();
        let n_ao = run.plan.bus().shared().dims.n_ao;
        let bar = n_ao as f64 * f64::EPSILON * e.abs();
        println!(
            "{xyz}, trah: E = {e:.10} in {n} iterations, {} macro-iterations, {} J/K calls; \
             largest rise {:.1e} against {bar:.1e}; lowest eigenvalues {:?}",
            scf.macro_iterations(),
            scf.jk_passes(),
            scf.largest_rise(),
            stability.eigenvalues()
        );
        assert!(scf.macro_iterations() > 0, "{xyz}: TRAH's macro-iterations");
        assert!(
            scf.largest_rise() <= bar,
            "{xyz}: a rise of {}",
            scf.largest_rise()
        );
        assert!(
            stability.eigenvalues()[0] > -tolerance && stability.stable(),
            "{xyz}: {:?}",
            stability.eigenvalues()
        );
    }
}

/// `[scf] follow_instability`'s case: F2 stretched to 3.0 Å from SAD,
/// whose default loop converges to a saddle point 24 mEh above the
/// solution `"ediis+cdiis"` reaches (`ediis_finds_stretched_f2s_lower_solution`,
/// and `stability_device.rs`, whose check finds its negative eigenvalue).
/// With the option and the default accelerator the loop follows the
/// orbital Hessian's negative eigenvalue at least once and converges to
/// `"ediis+cdiis"`'s energy within `energy_tolerance`: one stationary
/// point, each run converged to it to the loop's own tolerance. Each
/// follow's eigenvalue (below `−[scf.stability] tolerance`) and energy drop
/// (above `energy_tolerance`, or the follows would have ended at it) are
/// printed beside the energies.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn following_stretched_f2s_instability_reaches_ediiss_energy() {
    let xyz = "f2_stretched.xyz";
    let mut config = common::chain(xyz);
    config.options_mut::<ScfStep>().accelerator = Accelerator::EdiisCdiis;
    let (ediis, n_ediis) = energy(&converged(config));
    let mut config = common::chain(xyz);
    let table = config.options_mut::<ScfStep>();
    table.follow_instability = true;
    let tolerance = table.energy_tolerance;
    let run = converged(config);
    let (e, n) = energy(&run);
    let follows = run.plan.output(ScfStep).follows().to_vec();
    println!(
        "{xyz}: follow_instability {e:.10} in {n} iterations, follows (eigenvalue, energy drop) \
         {follows:?}; ediis+cdiis {ediis:.10} in {n_ediis}; |E - ediis| = {:.1e}",
        (e - ediis).abs()
    );
    assert!(!follows.is_empty(), "no follow");
    assert!(
        follows
            .iter()
            .all(|&(l, drop)| l < -1e-5 && drop > tolerance),
        "{follows:?}"
    );
    assert!((e - ediis).abs() < tolerance, "{e} against {ediis}");
}

/// Water with `[scf] follow_instability`: its RHF solution is stable, so
/// the loop makes no follow and converges to the default loop's energy
/// within `energy_tolerance` (the same turns, the Davidson after them).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_with_the_follow_makes_none() {
    let (e0, n0) = energy(&converged(common::chain(WATER.0)));
    let mut config = common::chain(WATER.0);
    let table = config.options_mut::<ScfStep>();
    table.follow_instability = true;
    let tolerance = table.energy_tolerance;
    let run = converged(config);
    let (e, n) = energy(&run);
    let follows = run.plan.output(ScfStep).follows().len();
    println!(
        "{}: follow_instability {e:.12} in {n} iterations, {follows} follows; default \
         {e0:.12} in {n0}",
        WATER.0
    );
    assert_eq!(follows, 0, "water's solution is stable");
    assert!((e - e0).abs() < tolerance, "{e} against {e0}");
}

/// Water with `[scf] follow_instability` and a follow whose Davidson
/// cannot converge, forced by `[scf.stability] max_iterations = 2`: the loop
/// converges, the follow is skipped with a warning, and the SCF's result
/// stands, its energy the default loop's within `energy_tolerance`, no
/// follow made and `scf.json`'s `follow_unconverged` true. The run's error
/// is the `stability` step's, which `[scf.stability]` plans after the SCF and
/// whose own Davidson stops at the same cap: the check asked for, not the
/// follow inside the loop.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn an_unconverged_follow_leaves_the_converged_scf() {
    let (e0, _) = energy(&converged(common::chain(WATER.0)));
    let mut config = common::chain_with(WATER.0, "[scf.stability]\nmax_iterations = 2\n");
    let table = config.options_mut::<ScfStep>();
    table.follow_instability = true;
    let tolerance = table.energy_tolerance;
    let dir = common::fresh_output("an_unconverged_follow");
    config.output = Some(dir.clone());
    let error = run(config, Backing::Real)
        .err()
        .expect("the stability step's cap");
    let record: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("scf.json")).unwrap()).unwrap();
    println!(
        "{}: {error}; scf.json converged {}, E = {}, follow_unconverged {}; default {e0:.12}",
        WATER.0, record["converged"], record["energy"], record["follow_unconverged"]
    );
    assert_eq!(error.kind, ErrorKind::MaxIterationsExceeded, "{error}");
    assert!(
        error.context.iter().any(|c| c.contains("'stability'")),
        "{error}"
    );
    assert_eq!(record["converged"], true);
    assert_eq!(record["follow_unconverged"], true);
    assert_eq!(record["follows"].as_array().map(Vec::len), Some(0));
    let e = record["energy"].as_f64().unwrap();
    assert!((e - e0).abs() < tolerance, "{e} against {e0}");
}

/// ZnH2's DF-RHF energy in cc-pVTZ, whose Zn has a g shell, over
/// `tests/data/def2-universal-jkfit-l8.json`, def2-universal-JKFIT with one
/// shell more at each of l = 7 and l = 8 on Zn, read by path: every
/// three-center class up to `(gg|8)` and every record bound up to `(g, g)`
/// launch, and the metric is formed on the host through `(8|8)`. Against
/// PySCF's DF-RHF over the same documents
/// (`tests/data/znh2_g_reference.py`, which writes the aux set and
/// `znh2_g.json`) at [`common::ENERGY_BAR`], the loop's own convergence.
///
/// Slow (`docs/testing.md`, "Slow cases"): an SCF over cc-pVTZ and that
/// aux set; `the_water_dications_energy_matches_pyscfs` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn znh2s_g_orbital_energy_matches_pyscf() {
    if fast_tests() {
        return;
    }
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(common::data("znh2_g.json")).unwrap())
            .unwrap();
    let case = &reference["case"];
    let text = format!(
        "[molecule]\nxyz = \"znh2.xyz\"\n[basis]\nname = \"{}\"\n[eri]\naux_basis = \"{}\"\n",
        case["basis"].as_str().unwrap(),
        common::data(case["aux_basis"].as_str().unwrap()).display()
    );
    let mut config = Config::parse(&text, &common::geometry("")).unwrap();
    config.output = None;
    config.set_table("scf", "").unwrap();
    let run = converged(config);
    let dims = &run.plan.bus().shared().dims;
    let n_aux = dims.eri.n_aux;
    assert_eq!(
        (dims.n_ao, n_aux),
        (
            case["nao"].as_u64().unwrap() as usize,
            case["naux"].as_u64().unwrap() as usize
        ),
        "PySCF's functions"
    );
    assert_eq!(
        (
            dims.eri.classes.iter().map(|c| c.lb).max(),
            dims.eri.aux_shells_of_l.len()
        ),
        (Some(4), 9),
        "g orbitals and an aux shell of l = 8"
    );
    let (e, iterations) = energy(&run);
    let pyscf = case["energy"].as_f64().unwrap();
    println!(
        "znh2: E = {e:.12} in {iterations} iterations, PySCF {pyscf:.12}, |E - PySCF| = {:.1e}",
        (e - pyscf).abs()
    );
    assert!(
        (e - pyscf).abs() < common::ENERGY_BAR,
        "{e} against PySCF's {pyscf}"
    );
}

/// Water's DF-RHF energy in the core-valence cc-pCVDZ over its own
/// cc-pCVDZ-acCD-6-6, both resolved by name from the compiled-in tables
/// (hydrogen's shells cc-pVDZ's, `data/basis/README.md`), the guess from
/// the set's baked SAD stamps. Against PySCF's DF-RHF over the same two
/// documents (`tests/data/core_valence_reference.py`, which writes
/// `core_valence.json`) at [`common::ENERGY_BAR`], the loop's own
/// convergence.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_core_valence_energy_matches_pyscf() {
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(common::data("core_valence.json")).unwrap())
            .unwrap();
    let case = &reference["case"];
    let text = format!(
        "[molecule]\nxyz = \"{}\"\n[basis]\nname = \"{}\"\n[eri]\naux_basis = \"{}\"\n",
        case["xyz"].as_str().unwrap(),
        case["basis"].as_str().unwrap(),
        case["aux_basis"].as_str().unwrap()
    );
    let mut config = Config::parse(&text, &common::geometry("")).unwrap();
    config.output = None;
    config.set_table("scf", "").unwrap();
    let run = converged(config);
    let dims = &run.plan.bus().shared().dims;
    assert_eq!(
        (dims.n_ao, dims.eri.n_aux),
        (
            case["nao"].as_u64().unwrap() as usize,
            case["naux"].as_u64().unwrap() as usize
        ),
        "PySCF's functions"
    );
    let (e, iterations) = energy(&run);
    let pyscf = case["energy"].as_f64().unwrap();
    println!(
        "h2o cc-pCVDZ: E = {e:.12} in {iterations} iterations, PySCF {pyscf:.12}, \
         |E - PySCF| = {:.1e}",
        (e - pyscf).abs()
    );
    assert!(
        (e - pyscf).abs() < common::ENERGY_BAR,
        "{e} against PySCF's {pyscf}"
    );
}
