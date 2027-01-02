//! The leak cases (tier 4, device 0; `docs/testing.md`, "The steps'
//! tests"): a step chain run [`PASSES`] times in this process, each pass
//! a whole run made and torn down, and what the process holds read after
//! the first complete pass and after the last. The first pass pays for
//! what a process keeps once made (the runtime's context, the libraries'
//! code objects, a static cache), so a later pass that adds to it is a
//! leak: a buffer an `Output` forgot, a cache that keeps a run's memory.
//! Three readings, each against a bar fixed by its source:
//!
//! - **The budget's live bytes**, [`live_bytes`], on the host and on every
//!   device the run used, after the last pass against before the first:
//!   exactly equal. Every budget byte is counted as its buffer is made and
//!   dropped, so the count is exact, and a run torn down gives back
//!   everything its budget allocated.
//! - **This process's device memory**, [`process_vram`]: the last pass's
//!   at most [`GRANULARITY`] past the first's. It is amdgpu's fdinfo on an
//!   AMD card and NVML's figure for this process on an NVIDIA one, each
//!   this process's alone, so no other tenant of the card moves it; the
//!   card's free memory, which every tenant moves, is never judged
//!   (`docs/testing.md`, "Running on a card: the process model"). Where
//!   neither lists this process the reading is printed as unjudged, and
//!   the live bytes and the resident set hold the check.
//! - **This process's resident set**, `VmRSS` of `/proc/self/status`: the
//!   last pass's at most [`RETAINED`] past the first's.
//!
//! The energy's chain is the smallest that runs every step of the energy:
//! water in STO-3G, fitted over STO-3G itself (the tree's own `data/basis`
//! file, read by path), so every three-centre class is `(ss|s)` to
//! `(pp|p)`, whose kernels take no stack on the gfx1200 (`chain_vram.rs`'
//! `WATER_STACK`, rows `(0, 0)`, `(0, 1)` and `(1, 1)` at aux `s` and
//! `p`): ROCm keeps a launch's stack per hardware queue and a new plan's
//! streams land on whichever queue is least loaded, so a chain with a
//! stack could grow by a queue's staircase with no leak (`docs/memory.md`,
//! "Caps and margins").
//!
//! Three chains go past the energy over the same molecule and sets, one a
//! method family, each through [`past_the_energy`]: the gradient and the
//! Hessian of the SCF; the CASSCF, then NEVPT2's gradient; and CCSD's
//! gradient. A pass of them calls the libraries as the energy's does not
//! (the solvers of the CASSCF and of CCSD, the derivatives' contractions),
//! and what a library keeps for each call pattern is behind the budget:
//! the device's reading and the resident set are what see it grow. They
//! are slow cases, the nightly's.
//!
//! The planted leak is a test-only step on a bus of its own whose
//! `mem_budget` forgets a buffer of each kind: the same check fails it,
//! on the live bytes on any card and on this process's device memory
//! wherever that is read. Each case holds the card
//! ([`common::hold_the_card`]), and each reads its own differences, so the
//! planted case's leak, kept to the process's end, moves neither of the
//! other case's.

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::print_stderr,
    clippy::use_debug,
    clippy::float_cmp,
    clippy::let_underscore_must_use,
    reason = "a test binary"
)]
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "test sizes are literals"
)]

mod common;

use std::sync::Arc;

use fb_core::error_handling::{Result, Status};
use fb_core::testing::fast_tests;
use fb_core_gpu::budget::{Backing, Budget, Lease, Ledger, bytes, live_bytes};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Slot, Step, StepStreams, View, WriteScratch,
};
use fb_steps::{Config, ScfStep, run};

/// The passes: the first, which pays for what a process keeps, and three
/// more, so a leak of a buffer a pass is three buffers past the first
/// reading.
const PASSES: usize = 4;

/// The driver's allocation granularity, bytes: 2 MiB, amdgpu's VRAM
/// fragment at its `vm_fragment_size` default (9: 2⁹ pages of 4 KiB), and
/// `cuMemGetAllocationGranularity`'s granularity on a discrete CUDA card.
/// A process whose live allocations are the same holds the same
/// fragments, give or take the one a free left partly used.
const GRANULARITY: u64 = 2 << 20;

/// The allocator's retained-arena bound, bytes: 64 MiB, glibc's largest
/// trim threshold (`malloc.c`: twice `DEFAULT_MMAP_THRESHOLD_MAX`, 32 MiB
/// on a 64-bit target, once the dynamic mmap threshold has risen there).
/// A free below an arena's top keeps up to that much before the arena is
/// trimmed, and a block past the mmap threshold is unmapped when freed,
/// so a pass that frees what it took leaves the resident set no more than
/// one arena's retained top past where the first pass left it.
const RETAINED: u64 = 64 << 20;

/// The planted leak's device buffer, bytes: twice [`GRANULARITY`], so
/// [`PASSES`] less one of them are past the device's bar.
const PLANTED: usize = 4 << 20;

/// The planted leak's pinned buffer and heap slab, bytes each.
const PLANTED_HOST: usize = 64 << 10;

/// What the process holds: the budget's live bytes on the host and on
/// each device of `devices`, this process's VRAM where it is read, and
/// its resident set.
fn reading(devices: &[i32]) -> (Vec<u64>, Option<u64>, u64) {
    let live = std::iter::once(None)
        .chain(devices.iter().copied().map(Some))
        .map(live_bytes)
        .collect();
    (live, process_vram(), resident_set())
}

/// This process's device memory, bytes: amdgpu's fdinfo
/// ([`common::amdgpu_process_vram`]) on an AMD card, NVML's figure on an
/// NVIDIA one ([`nvidia_vram`] over `nvidia-smi`'s compute processes).
/// `None` where neither lists this process: no `nvidia-smi` to run, or a
/// container whose process ids the driver does not show.
fn process_vram() -> Option<u64> {
    common::amdgpu_process_vram().or_else(|| {
        let out = std::process::Command::new("nvidia-smi")
            .args([
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ])
            .output()
            .ok()?;
        nvidia_vram(&String::from_utf8_lossy(&out.stdout), std::process::id())
    })
}

/// The device memory of process `pid`, bytes, in `rows`, `nvidia-smi`'s
/// compute processes as `<pid>, <MiB>` lines, a line a card the process
/// holds a context on: its lines' sum. NVML counts it per process, the
/// budget's buffers and a library's alike, in whole MiB, so two readings
/// of the same allocations are equal and [`GRANULARITY`] is two of its
/// units. `None` when no line is `pid`'s, or its figure is no count (a
/// driver that reports `[N/A]`).
fn nvidia_vram(rows: &str, pid: u32) -> Option<u64> {
    let mut own = rows
        .lines()
        .filter_map(|row| row.split_once(','))
        .filter(|(id, _)| id.trim().parse() == Ok(pid))
        .map(|(_, mib)| Some(mib.trim().parse::<u64>().ok()? << 20))
        .peekable();
    own.peek()?;
    own.sum()
}

/// This process's resident set, bytes: `VmRSS` of `/proc/self/status`,
/// in KiB there.
fn resident_set() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let kib = status
        .lines()
        .find_map(|l| l.strip_prefix("VmRSS:"))
        .expect("the status has VmRSS");
    common::bytes_of(&kib.trim().replace("kB", "KiB"))
}

/// `pass` run [`PASSES`] times, each a whole run made and torn down on
/// the physical devices `devices`; each bar the passes broke, described.
fn leaks(devices: &[i32], pass: impl Fn()) -> Vec<String> {
    let (before, _, _) = reading(devices);
    pass();
    let (_, first_vram, first_rss) = reading(devices);
    for _ in 1..PASSES {
        pass();
    }
    let (after, last_vram, last_rss) = reading(devices);
    println!(
        "after the first pass and the last: the budget's live bytes {before:?} before, \
         {after:?} after; this process's VRAM {first_vram:?}, {last_vram:?} (None: unjudged, \
         nothing here lists this process's device memory); its resident set {}, {}",
        bytes(first_rss),
        bytes(last_rss)
    );
    let mut broken = Vec::new();
    let places =
        std::iter::once("the host".to_owned()).chain(devices.iter().map(|d| format!("device {d}")));
    for ((place, before), after) in places.zip(before).zip(after) {
        if after != before {
            let moved = i128::from(after) - i128::from(before);
            broken.push(format!(
                "the budget's live bytes on {place} moved {moved:+} from before the first pass to \
                 after the last"
            ));
        }
    }
    if let (Some(first), Some(last)) = (first_vram, last_vram)
        && last > first + GRANULARITY
    {
        broken.push(format!(
            "this process's VRAM grew {} from the first pass to the last, past {}",
            bytes(last - first),
            bytes(GRANULARITY)
        ));
    }
    if last_rss > first_rss + RETAINED {
        broken.push(format!(
            "this process's resident set grew {} from the first pass to the last, past {}",
            bytes(last_rss - first_rss),
            bytes(RETAINED)
        ));
    }
    broken
}

/// Water in STO-3G over STO-3G, its SCF at its defaults, on device 0.
fn config() -> Config {
    let aux = concat!(env!("CARGO_MANIFEST_DIR"), "/../data/basis/sto-3g.json");
    let mut config = common::config("h2o.xyz", "sto-3g", Some(aux));
    config.set_table("scf", "").unwrap();
    config
}

/// A repeated energy chain gives back every byte its budget allocated
/// and holds this process's device memory and resident set flat.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_repeated_chain_gives_back_its_budget_and_holds_its_memory_flat() {
    let _card = common::hold_the_card();
    let devices = config().resources.devices;
    let broken = leaks(&devices, || {
        let run = run(config(), Backing::Real).expect("the chain runs");
        assert!(run.plan.output(ScfStep).converged());
    });
    assert!(broken.is_empty(), "{broken:#?}");
}

/// A chain past the energy holds the energy chain's bars: [`config`] with
/// each of `tables` set, a table's name and its keys, run as that chain
/// is.
// FULL CHAIN: the check is of whole runs made and torn down, each step's
// buffers and library calls among them, which a loaded step does not make.
fn past_the_energy(tables: &[(&str, &str)]) {
    let _card = common::hold_the_card();
    let chain = || {
        let mut config = config();
        for (table, keys) in tables {
            config.set_table(table, keys).unwrap();
        }
        config
    };
    let devices = chain().resources.devices;
    let broken = leaks(&devices, || {
        let run = run(chain(), Backing::Real).expect("the chain runs");
        assert!(run.plan.output(ScfStep).converged());
    });
    assert!(broken.is_empty(), "{broken:#?}");
}

/// The SCF's gradient and Hessian, repeated, leak nothing. Slow: four
/// whole runs past the energy, as the two cases below are.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_repeated_gradient_and_hessian_leak_nothing() {
    if fast_tests() {
        return;
    }
    past_the_energy(&[("gradient", ""), ("hessian", "")]);
}

/// The CASSCF and NEVPT2's gradient over it, repeated, leak nothing: four
/// electrons in the four frontier orbitals, `nevpt2_gradient_device.rs`'
/// space. The family's smallest, two in two, has no minimum here: the
/// response refuses each of its stationary points as a saddle.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_repeated_casscf_and_nevpt2_gradient_leak_nothing() {
    if fast_tests() {
        return;
    }
    past_the_energy(&[
        ("casscf", "ncas = 4\nnelecas = 4\n"),
        ("nevpt2", ""),
        ("gradient", ""),
    ]);
}

/// CCSD's gradient, repeated, leaks nothing.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_repeated_ccsd_gradient_leaks_nothing() {
    if fast_tests() {
        return;
    }
    past_the_energy(&[("ccsd", ""), ("gradient", "")]);
}

/// The planted leak's bus: its ledger, the locks of device 0, and its one
/// step's slot.
struct Planted {
    ledger: Ledger,
    locks: Locks,
    leak: Slot<()>,
}

impl Bus for Planted {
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

/// The test-only step whose `mem_budget` forgets a buffer of each kind:
/// [`PLANTED`] bytes on the device, and [`PLANTED_HOST`] each of pinned
/// memory and heap.
#[derive(Clone, Copy)]
struct Leak;

impl Step<Planted> for Leak {
    const NAME: &'static str = "leak";
    type Output = ();
    type Reads = ();
    type Request = ();
    fn slot(bus: &Planted) -> &Slot<()> {
        &bus.leak
    }
    fn mem_budget(_: &(), budget: &Budget<'_>) -> Result<()> {
        std::mem::forget(budget.device::<u8>(0, PLANTED));
        fb_core_gpu::budget::planted(0, PLANTED as u64);
        std::mem::forget(budget.pinned::<u8>(0, PLANTED_HOST));
        std::mem::forget(budget.heap::<u8>(PLANTED_HOST));
        Ok(())
    }
    fn compute(
        _: &mut (),
        _: &View<'_, Planted, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
    fn load(
        _: &mut Self::Output,
        _: &View<'_, Planted, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Planted, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// A step that forgets a buffer of each kind fails the leak check: on the
/// budget's live bytes on the host and on device 0, each by what was
/// forgotten there, and on this process's device memory too, wherever it
/// is read.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_planted_leak_fails_the_check() {
    let _card = common::hold_the_card();
    let broken = leaks(&[0], || {
        let bus = Arc::new(Planted {
            ledger: fb_core_gpu::testing::ledger(&[0]).unwrap(),
            locks: Locks::new(&[0]),
            leak: Slot::new(),
        });
        let mut dag = Dag::new();
        dag.add(Leak);
        let plan = dag.build(bus).unwrap();
        let executor = Executor::new(1);
        plan.budget(&executor).unwrap();
        plan.execute(&executor).unwrap();
    });
    for (place, planted) in [("the host", 2 * PLANTED_HOST), ("device 0", PLANTED)] {
        let line = format!(
            "the budget's live bytes on {place} moved +{} ",
            planted * PASSES
        );
        assert!(
            broken.iter().any(|b| b.starts_with(&line)),
            "{line}: {broken:#?}"
        );
    }
    if process_vram().is_some() {
        let grown = "this process's VRAM grew";
        assert!(broken.iter().any(|b| b.starts_with(grown)), "{broken:#?}");
    }
}

/// A process's device memory is its own rows' sum, a card each, and
/// unread when no row is its own or its figure is no count.
#[test]
fn sums_a_process_s_own_rows_alone() {
    let rows = "41, 370\n7, 5000\n41, 2\n";
    assert_eq!(nvidia_vram(rows, 41), Some(372 << 20));
    assert_eq!(nvidia_vram(rows, 8), None);
    assert_eq!(nvidia_vram("", 41), None);
    assert_eq!(nvidia_vram("41, [N/A]\n", 41), None);
}
